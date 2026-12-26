//! Generic fitness combines — the results-determining math, in the wheel.
//!
//! Ported from Python 19/08/2026 (Luiz: "why is this in Python at all?"). The
//! fitness combine decides which genome every search KEEPS, yet it lived in the
//! editable Python layer — the same layer where the 18/08 six-site weight no-op
//! and the S16 recipe drift happened. Metrics are produced in Rust either way;
//! this module moves the combine next to them, ABI-gated and cargo-tested, so a
//! live run can no longer lazily import a half-edited selector.
//!
//! DOMAIN-BLIND by design: callers reduce their metrics to columns of f64 plus
//! an orientation flag. The controller (err²/stable/jerk/mono/steady/alt/pos)
//! and IDS (CE/acc/...) both reduce to exactly that, which is what makes this
//! ram_core substrate rather than either wheel's private code. The Python
//! calculators keep only the domain mapping (Metrics -> columns) and the
//! warn-once policy for unplumbed metrics; every number that ranks a genome is
//! computed here.
//!
//! Three combines, one rank helper, all lower-score-is-better:
//!   compute_ranks     fractional tie-aware ranks (the "1224.5" scheme)
//!   rank_combine      weighted rank mean — Harmonic (legacy) or Arithmetic
//!   zrank_combine     winsorized robust z — magnitude-aware (19/08 decision)

use crate::half_life_shape::HalfLifeShape;

/// One metric column: the raw per-candidate values plus which direction wins.
///
/// `higher_is_better` exists so callers never pre-negate values — a silent
/// negation at one call site and not another is exactly the class of drift
/// this module exists to end.
pub struct MetricColumn<'a>
{
	pub values: &'a [f64],
	pub weight: f64,
	pub higher_is_better: bool,
	/// Noise floor for the zscore scale, in this column's OWN units. The
	/// robust scale becomes max(1.4826*MAD, scale_floor), so a column whose
	/// candidates are clustered inside measurement noise cannot dominate the
	/// combine. 0.0 (the default everywhere until a floor is measured) is
	/// byte-identical legacy behaviour. Read ONLY by zrank_combine; the rank
	/// combines have no scale. See MAD_FLOOR below.
	pub scale_floor: f64,
}

/// How rank_combine aggregates the weighted per-metric ranks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RankAggregation
{
	/// WHM = Σw / Σ(w/rank). Dominated by a candidate's BEST weighted rank and
	/// nearly indifferent to its worst (rank 1 at w=.35 contributes .350 to the
	/// denominator; rank 9 at w=.15 contributes .017) — selects specialists.
	/// Kept for the legacy arm of A/Bs and for reproducing banked results.
	Harmonic,
	/// Σ(w·rank)/Σw. Every rank hurts in proportion to its weight — what a
	/// weight vector reads as promising. Stage-select default since 19/08/2026.
	Arithmetic,
}

/// 1-based fractional ranks; tied values share the AVERAGE of their positions.
///
/// Port of the ONE Python ranking helper (FitnessCalculator.compute_ranks),
/// including the 09/08/2026 tie fix: `enumerate(sorted(...))` handed tied
/// values distinct ranks by list position, silently favoring incumbent elites
/// on exactly the metric where genomes are indistinguishable (measured: 42% of
/// IDS populations carry an fpr tie; the controller's dominant tie is
/// stable_rate=100%). Ties group on EXACT value equality, matching Python.
///
/// `ascending=true` → lower value gets rank 1 (costs); `false` → higher wins.
pub fn compute_ranks(values: &[f64], ascending: bool) -> Vec<f64>
{
	let n = values.len();
	let mut order: Vec<usize> = (0..n).collect();
	// Total order: NaN would poison sort transitivity — callers must reject it
	// (validate_columns does); total_cmp keeps the sort lawful regardless.
	if ascending
	{
		order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
	}
	else
	{
		order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
	}
	let mut ranks = vec![0.0; n];
	let mut i = 0;
	while i < n
	{
		let mut j = i;
		while j + 1 < n && values[order[j + 1]] == values[order[i]]
		{
			j += 1;
		}
		let avg = (i + j) as f64 / 2.0 + 1.0; // positions i..j hold ranks i+1..j+1
		for k in i..=j
		{
			ranks[order[k]] = avg;
		}
		i = j + 1;
	}
	ranks
}

/// Shared validation: equal lengths, at least one candidate, positive total
/// weight, finite values. Returns candidate count.
fn validate_columns(columns: &[MetricColumn]) -> Result<usize, String>
{
	let Some(first) = columns.first()
	else
	{
		return Err("fitness combine: no metric columns".into());
	};
	let n = first.values.len();
	if n == 0
	{
		return Err("fitness combine: empty candidate list".into());
	}
	let mut w_sum = 0.0;
	for (ci, c) in columns.iter().enumerate()
	{
		if c.values.len() != n
		{
			return Err(format!(
				"fitness combine: column {} has {} values, expected {}",
				ci, c.values.len(), n));
		}
		if !c.weight.is_finite() || c.weight < 0.0
		{
			return Err(format!("fitness combine: column {} weight {} invalid", ci, c.weight));
		}
		w_sum += c.weight;
		if let Some(bad) = c.values.iter().find(|v| !v.is_finite())
		{
			// Refuse rather than skip: the Python adapter owns the "metric not
			// plumbed -> warn once and drop the COLUMN" policy. A non-finite
			// value reaching this far is a scorer bug, and ranking around it
			// would hide the bug inside a plausible ordering.
			return Err(format!("fitness combine: column {} contains non-finite value {}", ci, bad));
		}
	}
	if w_sum <= 0.0
	{
		return Err("fitness combine: total weight is zero".into());
	}
	Ok(n)
}

/// Weighted rank mean over the columns. Lower score = better candidate.
pub fn rank_combine(columns: &[MetricColumn], aggregation: RankAggregation)
	-> Result<Vec<f64>, String>
{
	let n = validate_columns(columns)?;
	if n == 1
	{
		return Ok(vec![1.0]);
	}
	let w_sum: f64 = columns.iter().map(|c| c.weight).sum();
	let per_col: Vec<(Vec<f64>, f64)> = columns.iter()
		.filter(|c| c.weight > 0.0)
		.map(|c| (compute_ranks(c.values, !c.higher_is_better), c.weight))
		.collect();
	let scores = (0..n).map(|i| match aggregation
	{
		RankAggregation::Harmonic =>
			w_sum / per_col.iter().map(|(r, w)| w / r[i]).sum::<f64>(),
		RankAggregation::Arithmetic =>
			per_col.iter().map(|(r, w)| w * r[i]).sum::<f64>() / w_sum,
	}).collect();
	Ok(scores)
}

/// Winsorized robust z combine — the magnitude-aware fitness (19/08/2026).
///
/// Per column: z = (x − median) / (1.4826·MAD), clamped to ±`clamp`, negated
/// for higher-is-better columns. Score = Σ(w·z)/Σw; lower = better.
///
/// Why THIS shape (over gap-interpolated ranks and log-ratios):
///   * magnitude counts — 1st by 13° is no longer worth the same as 1st by
///     0.1°, which is the whole point;
///   * median/MAD ignores the degenerate pool members every controller pool
///     contains (0% stable, −450k rewards), where min-max normalization lets
///     one degenerate compress all healthy candidates together;
///   * scale-free per column — metres never numerically compete with radians,
///     preserving the property the rank scheme was adopted for;
///   * the ±clamp is the λ_alt lesson encoded: no single dimension may capture
///     the score, however extreme the outlier.
///
/// MAD = 0 (a majority of candidates share the median) degenerates gracefully:
/// values at the median score z = 0, values off it score the full ±clamp —
/// exactly the limit of (x−med)/ε under the clamp, without the ε.
///
/// MAD FLOOR (23/09/2026). Robustness is a property about OUTLIERS, not about
/// SCALE: MAD discards the very tail that would have widened the denominator,
/// so a column whose candidates are all clustered — a SATURATED metric — gets
/// a collapsing scale and its differences are amplified without limit. Measured
/// on `_op30` s31337002's 9 stage-select candidates: stable spanned 98.6-100.0%
/// with MAD = 0.2 pp, so 1.4826*MAD = 0.2965 pp turned GRID#0's 0.4 pp edge
/// (2 episodes in 500 — inside the CRN pool noise) into +1.35 sigma and −0.337
/// of fitness at weight 0.25. That single term outweighed its losses on err²,
/// steady AND alt, and crowned it over a genome that beat it on three of four
/// columns on the test seeds. The ±clamp cannot help: it bounds the tail,
/// not the denominator. `scale_floor` bounds the denominator from below, so a
/// difference smaller than the metric's measured noise can no longer buy rank.
pub fn zrank_combine(columns: &[MetricColumn], clamp: f64) -> Result<Vec<f64>, String>
{
	if !(clamp > 0.0) || !clamp.is_finite()
	{
		return Err(format!("zrank_combine: clamp {} must be a positive finite number", clamp));
	}
	let n = validate_columns(columns)?;
	let w_sum: f64 = columns.iter().map(|c| c.weight).sum();
	let mut scores = vec![0.0; n];
	for c in columns.iter().filter(|c| c.weight > 0.0)
	{
		let med = median(c.values);
		let abs_dev: Vec<f64> = c.values.iter().map(|v| (v - med).abs()).collect();
		let floor = if c.scale_floor.is_finite() && c.scale_floor > 0.0 { c.scale_floor } else { 0.0 };
		let scale = (1.4826 * median(&abs_dev)).max(floor);
		for (i, v) in c.values.iter().enumerate()
		{
			let z = if scale > 0.0
			{
				((v - med) / scale).clamp(-clamp, clamp)
			}
			else if *v > med
			{
				clamp
			}
			else if *v < med
			{
				-clamp
			}
			else
			{
				0.0
			};
			let oriented = if c.higher_is_better { -z } else { z };
			scores[i] += c.weight * oriented;
		}
	}
	for s in scores.iter_mut()
	{
		*s /= w_sum;
	}
	Ok(scores)
}

/// Flat-argument dispatcher for the pyo3 wrappers — ONE marshalling contract
/// shared by both wheels, so `ram_accelerator` and `ram_controller` cannot
/// drift apart in how Python reaches these combines.
///
/// `values_flat` is column-major: column c's candidate i sits at c*n + i.
/// `mode` ∈ {"harmonic", "arithmetic", "zscore"}; `clamp` and `scale_floors`
/// are read only by zscore. `scale_floors` is per column, in that column's own
/// units (see MetricColumn::scale_floor); None = all zero = legacy. Errors are
/// strings for the wrappers to raise as ValueError.
pub fn combine_flat(
	values_flat: &[f64],
	num_candidates: usize,
	weights: &[f64],
	higher_is_better: &[bool],
	mode: &str,
	clamp: f64,
	scale_floors: Option<&[f64]>,
) -> Result<Vec<f64>, String>
{
	let cols = weights.len();
	if let Some(f) = scale_floors
	{
		if f.len() != cols
		{
			return Err(format!(
				"combine_flat: {} scale floors but {} columns", f.len(), cols));
		}
		if let Some(bad) = f.iter().find(|v| !v.is_finite() || **v < 0.0)
		{
			return Err(format!("combine_flat: scale floor {} must be finite and >= 0", bad));
		}
	}
	if higher_is_better.len() != cols
	{
		return Err(format!(
			"combine_flat: {} weights but {} orientation flags", cols, higher_is_better.len()));
	}
	if values_flat.len() != cols * num_candidates
	{
		return Err(format!(
			"combine_flat: {} values != {} columns x {} candidates",
			values_flat.len(), cols, num_candidates));
	}
	let columns: Vec<MetricColumn> = (0..cols).map(|c| MetricColumn {
		values: &values_flat[c * num_candidates..(c + 1) * num_candidates],
		weight: weights[c],
		higher_is_better: higher_is_better[c],
		scale_floor: scale_floors.map_or(0.0, |f| f[c]),
	}).collect();
	match mode
	{
		"harmonic" => rank_combine(&columns, RankAggregation::Harmonic),
		"arithmetic" => rank_combine(&columns, RankAggregation::Arithmetic),
		"zscore" => zrank_combine(&columns, clamp),
		other => Err(format!(
			"combine_flat: unknown mode {:?} (harmonic|arithmetic|zscore)", other)),
	}
}

/// Viability gate + base combine (21/08/2026, spec: docs/CONTROLLER_FITNESS_GATE_SPEC.md).
///
/// Splits the objective into a QUALIFYING stage and a PREFERENTIAL stage. A
/// weighted sum is compensatory by construction — arbitrarily bad performance
/// on one term can be bought back by another, which is how a tumbling genome
/// (0% stable, 86° err, jerk 0.0015, mono 0) outranked flying ones three times
/// across both aggregations. The gate makes "does it fly" non-negotiable:
///
///   feasible                       stable >= gate_stable_min AND err <= gate_err_max
///   feasible vs infeasible         feasible ALWAYS wins (Deb's rule 1)
///   feasible vs feasible           base combine, computed over the FEASIBLE
///                                  SUBSET ONLY — pool-relative normalisation
///                                  (ranks, median/MAD) must not be distorted
///                                  by members the gate has already excluded
///   infeasible vs infeasible       smaller normalised violation wins (Deb's
///                                  rule 3) — generation 0, when nothing flies,
///                                  still ranks by "how close to flying"
///
/// `gate_stable` / `gate_err` are per-candidate GATE INPUTS, not weighted
/// columns: the fitness's own columns rank reward (not err°) and may omit
/// stability entirely, so the gate reads the physical pair directly. Units are
/// the caller's — the Python adapter passes stable_rate as a FRACTION and err
/// in DEGREES, and thresholds in the same units (0.70, 8.0).
///
/// Violation = max(0, (s_min - stable)/s_min) + max(0, (err - e_max)/e_max):
/// each term is a dimensionless "fraction of the bound missed by", so a genome
/// failing one gate badly outranks nothing it shouldn't. Infeasible scores are
/// offset above the worst feasible score by 1.0 + violation, keeping the
/// combined vector totally ordered under "lower = better".
pub fn gated_combine_flat(
	values_flat: &[f64],
	num_candidates: usize,
	weights: &[f64],
	higher_is_better: &[bool],
	mode: &str,
	clamp: f64,
	scale_floors: Option<&[f64]>,
	gate_stable: &[f64],
	gate_err: &[f64],
	gate_stable_min: f64,
	gate_err_max: f64,
) -> Result<Vec<f64>, String>
{
	gated_combine_flat_bounds(
		values_flat, num_candidates, weights, higher_is_better, mode, clamp, scale_floors,
		gate_stable, gate_err, gate_stable_min, gate_err_max, &[])
}

/// One extra UPPER-bound gate input (CTRL-58, 18/11/2026): per-candidate values and the bound,
/// same units (e.g. steady° <= 1.0, pos m <= 0.40).
pub struct GateUpperBound<'a>
{
	pub values: &'a [f64],
	pub max: f64,
	pub name: &'static str,
}

/// THE viability gate — the ONE implementation (Luiz 18/11/2026: no duplicated gate code).
/// `gated_combine_flat` is this with no extra bounds; the controller's four-input refinement
/// gate (CTRL-58: stable, err, steady, pos) passes steady and pos as `extra`. Semantics as
/// documented on gated_combine_flat, extended to N bounds:
///   feasible  = stable >= S AND err <= E AND every extra value <= its bound (inclusive)
///   violation = (S-stable)+/S + (err-E)+/E + Σ (value-bound)+/bound
/// With `extra` empty every operand and every operation is the two-input gate's, in the same
/// order (an empty conjunction / sum adds nothing) — pinned bit for bit by
/// gate_two_input_golden_over_random_pools against the pre-refactor function's output.
#[allow(clippy::too_many_arguments)]
pub fn gated_combine_flat_bounds(
	values_flat: &[f64],
	num_candidates: usize,
	weights: &[f64],
	higher_is_better: &[bool],
	mode: &str,
	clamp: f64,
	scale_floors: Option<&[f64]>,
	gate_stable: &[f64],
	gate_err: &[f64],
	gate_stable_min: f64,
	gate_err_max: f64,
	extra: &[GateUpperBound],
) -> Result<Vec<f64>, String>
{
	if !(gate_stable_min > 0.0) || !gate_stable_min.is_finite()
		|| !(gate_err_max > 0.0) || !gate_err_max.is_finite()
	{
		return Err(format!(
			"gated_combine_flat: thresholds must be positive finite (stable_min={}, err_max={})",
			gate_stable_min, gate_err_max));
	}
	if gate_stable.len() != num_candidates || gate_err.len() != num_candidates
	{
		return Err(format!(
			"gated_combine_flat: gate vectors ({} stable, {} err) != {} candidates",
			gate_stable.len(), gate_err.len(), num_candidates));
	}
	if let Some(bad) = gate_stable.iter().chain(gate_err.iter()).find(|v| !v.is_finite())
	{
		return Err(format!("gated_combine_flat: non-finite gate value {}", bad));
	}
	validate_upper_bounds(extra, num_candidates)?;
	let feasible: Vec<bool> = (0..num_candidates)
		.map(|i| {
			gate_stable[i] >= gate_stable_min
				&& gate_err[i] <= gate_err_max
				&& extra.iter().all(|b| b.values[i] <= b.max)
		})
		.collect();
	let violation = |i: usize| -> f64 {
		let mut v = (gate_stable_min - gate_stable[i]).max(0.0) / gate_stable_min
			+ (gate_err[i] - gate_err_max).max(0.0) / gate_err_max;
		for b in extra
		{
			v += (b.values[i] - b.max).max(0.0) / b.max;
		}
		v
	};
	let base = |vals: &[f64], n: usize| combine_flat(vals, n, weights, higher_is_better, mode, clamp, scale_floors);
	apply_gate(values_flat, num_candidates, weights.len(), &feasible, violation, base)
}

/// Each extra UPPER bound: positive finite bound, one finite value per candidate.
fn validate_upper_bounds(extra: &[GateUpperBound], num_candidates: usize) -> Result<(), String>
{
	for b in extra
	{
		if !(b.max > 0.0) || !b.max.is_finite()
		{
			return Err(format!("gated_combine_flat: {} bound must be positive finite (got {})", b.name, b.max));
		}
		if b.values.len() != num_candidates
		{
			return Err(format!(
				"gated_combine_flat: {} gate vector has {} values for {} candidates", b.name, b.values.len(), num_candidates));
		}
		if let Some(bad) = b.values.iter().find(|v| !v.is_finite())
		{
			return Err(format!("gated_combine_flat: non-finite {} gate value {}", b.name, bad));
		}
	}
	Ok(())
}

/// Deb's rules over a precomputed feasibility mask (the one gate body): all feasible → the base
/// combine; none → the violation; else the base combine over the feasible subset (column-major
/// re-pack), and every infeasible candidate at worst-feasible + 1 + its violation.
fn apply_gate<V, B>(
	values_flat: &[f64],
	num_candidates: usize,
	cols: usize,
	feasible: &[bool],
	violation: V,
	base: B,
) -> Result<Vec<f64>, String>
where
	V: Fn(usize) -> f64,
	B: Fn(&[f64], usize) -> Result<Vec<f64>, String>,
{
	let n_feasible = feasible.iter().filter(|f| **f).count();
	if n_feasible == num_candidates
	{
		// Everything flies: the gate is inert, the base combine IS the answer.
		return base(values_flat, num_candidates);
	}
	if n_feasible == 0
	{
		// Generation-0 regime: rank purely by distance to feasibility.
		return Ok((0..num_candidates).map(violation).collect());
	}
	// Base combine over the feasible subset only.
	let idx: Vec<usize> = (0..num_candidates).filter(|i| feasible[*i]).collect();
	let mut sub_flat = Vec::with_capacity(cols * n_feasible);
	for c in 0..cols
	{
		for &i in &idx
		{
			sub_flat.push(values_flat[c * num_candidates + i]);
		}
	}
	let sub_scores = base(&sub_flat, n_feasible)?;
	let worst = sub_scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
	let mut out = vec![0.0; num_candidates];
	for (k, &i) in idx.iter().enumerate()
	{
		out[i] = sub_scores[k];
	}
	for i in 0..num_candidates
	{
		if !feasible[i]
		{
			out[i] = worst + 1.0 + violation(i);
		}
	}
	Ok(out)
}

/// The viability gate with UPPER bounds only (IDS-86 focused graft, 30/11/2026): THE gate body
/// (`apply_gate`, Deb's rules) without the controller's mandatory stable/err pair, over any base
/// combine — `base` scores a column-major `cols × n` block, lower = better (rank_combine /
/// zscore via `combine_flat`, or `desirability_combine_flat`). feasible = every value <= its bound
/// (inclusive); violation = Σ (value − bound)+ / bound. With no bounds it is the base combine.
pub fn gated_bounds_combine_flat<B>(
	values_flat: &[f64],
	num_candidates: usize,
	cols: usize,
	extra: &[GateUpperBound],
	base: B,
) -> Result<Vec<f64>, String>
where
	B: Fn(&[f64], usize) -> Result<Vec<f64>, String>,
{
	if values_flat.len() != cols * num_candidates
	{
		return Err(format!(
			"gated_bounds_combine_flat: {} values != {} columns x {} candidates", values_flat.len(), cols, num_candidates));
	}
	validate_upper_bounds(extra, num_candidates)?;
	let feasible: Vec<bool> = (0..num_candidates).map(|i| extra.iter().all(|b| b.values[i] <= b.max)).collect();
	let violation = |i: usize| -> f64 { extra.iter().fold(0.0, |v, b| v + (b.values[i] - b.max).max(0.0) / b.max) };
	apply_gate(values_flat, num_candidates, cols, &feasible, violation, base)
}

/// The parsimony rule for a searched candidate set (IDS-86 focused graft, design §3.8; the
/// one-standard-error rule, Breiman et al. 1984 / ESL §7.10). Scores are LOWER = better.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParsimonyMode
{
	/// tolerance = SD_k(f_c,k − f_b,k) / √K (paired standard error).
	OneSe,
	/// tolerance = SD_k(f_c,k − f_b,k) (≈ √K wider, more parsimonious).
	OneSd,
	/// tolerance = 0: the best candidate (ties to the earlier one in `order`). Diagnostics only.
	Argmax,
}

impl ParsimonyMode
{
	pub fn parse(mode: &str) -> Result<Self, String>
	{
		match mode
		{
			"one_se" => Ok(Self::OneSe),
			"one_sd" => Ok(Self::OneSd),
			"argmax" => Ok(Self::Argmax),
			other => Err(format!("parsimony_select: unknown mode {other:?} (one_se|one_sd|argmax)")),
		}
	}
}

/// Pick a candidate by the parsimony rule. `mean_scores[c]` is candidate c's CV-mean fitness and
/// `per_fold_scores[c * k + j]` its fitness on fold j (both lower = better); `feasible[c]` its gate
/// verdict; `order` the parsimony order (a permutation of 0..n, simplest first).
///   b   = the feasible candidate with the lowest mean (ties: earliest in `order`);
///   tol = 0 (argmax) | SD_j(f_c,j − f_b,j) [/ √k for one_se], sample SD (k − 1);
///   pick = the FIRST feasible candidate in `order` with mean_c − mean_b <= tol_c.
/// b itself always qualifies (tol_b = 0), so the pick exists whenever any candidate is feasible.
pub fn parsimony_select(
	mean_scores: &[f64],
	per_fold_scores: &[f64],
	num_folds: usize,
	feasible: &[bool],
	order: &[usize],
	mode: ParsimonyMode,
) -> Result<usize, String>
{
	check_parsimony_inputs(mean_scores, per_fold_scores, num_folds, feasible, order)?;
	let best = order.iter().copied().filter(|&c| feasible[c])
		.fold(None, |b: Option<usize>, c| match b { Some(b) if mean_scores[b] <= mean_scores[c] => Some(b), _ => Some(c) })
		.ok_or_else(|| "parsimony_select: no feasible candidate".to_string())?;
	let fold = |c: usize| &per_fold_scores[c * num_folds..(c + 1) * num_folds];
	for &c in order.iter().filter(|&&c| feasible[c])
	{
		let tol = parsimony_tolerance(fold(c), fold(best), mode);
		if mean_scores[c] - mean_scores[best] <= tol
		{
			return Ok(c);
		}
	}
	Ok(best) // unreachable: best qualifies with tol 0
}

/// tol for one candidate against the best: 0 for argmax; the sample SD of the paired per-fold
/// differences (one_sd), divided by √k (one_se). k = 1 has no spread: tol = 0.
fn parsimony_tolerance(cand: &[f64], best: &[f64], mode: ParsimonyMode) -> f64
{
	let k = cand.len();
	if mode == ParsimonyMode::Argmax || k < 2
	{
		return 0.0;
	}
	let d: Vec<f64> = cand.iter().zip(best).map(|(c, b)| c - b).collect();
	let mean = d.iter().sum::<f64>() / k as f64;
	let sd = (d.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (k - 1) as f64).sqrt();
	if mode == ParsimonyMode::OneSe { sd / (k as f64).sqrt() } else { sd }
}

fn check_parsimony_inputs(
	mean_scores: &[f64],
	per_fold_scores: &[f64],
	num_folds: usize,
	feasible: &[bool],
	order: &[usize],
) -> Result<(), String>
{
	let n = mean_scores.len();
	if num_folds == 0 || per_fold_scores.len() != n * num_folds || feasible.len() != n || order.len() != n
	{
		return Err(format!(
			"parsimony_select: {} means, {} per-fold scores ({} folds), {} feasible flags, {} order entries",
			n, per_fold_scores.len(), num_folds, feasible.len(), order.len()));
	}
	let mut seen = vec![false; n];
	for &c in order
	{
		if c >= n || std::mem::replace(&mut seen[c], true)
		{
			return Err(format!("parsimony_select: order is not a permutation of 0..{n}"));
		}
	}
	if let Some(bad) = mean_scores.iter().chain(per_fold_scores).find(|v| !v.is_finite())
	{
		return Err(format!("parsimony_select: non-finite score {bad}"));
	}
	Ok(())
}

/// Desirability combine (26/08/2026, spec: docs/DESIRABILITY_FITNESS_SHAPES.md).
///
/// Luiz's redesign of the two-regime gate: ONE continuous multiplicative
/// utility (Cobb-Douglas / Derringer-Suich) whose LIMIT behavior does the
/// gate's job. Per metric a utility u(x) in (eps, 1], 1 = ideal; fitness is
/// the product PROD u_i^w_i. The score returned is
///
/// ```text
/// -log2(fitness) = SUM w_i * h_i(x_i),   h_i = -log2(u_i)
/// ```
///
/// "weighted half-lives of desirability lost" — additive, LOWER = better
/// (matches the combine contract), no float underflow. The exchange rate
/// between metrics is (w_i/w_j)*(x_j/x_i): trading a metric away gets more
/// expensive the worse it already is, so compensation vanishes as any metric
/// approaches unacceptable. A tumbling genome (stable ~ 0) carries the capped
/// H_CAP stable half-lives and cannot be bought back by smoothness — the
/// viability gate's job, now emergent instead of a branch. The weights are
/// NEVER inert (the gated design's infeasible branch ignored them; measured
/// 0/686 feasible samples across the 32n ladder, i.e. whole searches ranked
/// without the weights ever applying).
///
/// Two shapes, chosen per column by `shapes[c]` (defined once, in half_life_shape.rs):
///   "power" — higher-is-better FRACTION in [0,1] (stable_rate, f1, recall).
///             u = x^k with k = ln(0.5)/ln(anchor)  =>  u(anchor) = 0.5.
///             h = k * (-log2(x)); x <= 0 caps at H_CAP.
///   "exp"   — lower-is-better cost >= 0 (err deg, steady deg, jerk, mono,
///             alt m, fpr, ce). u = 2^(-x/anchor)  =>  u(anchor) = 0.5.
///             h = x / anchor — the anchor IS the half-life.
///
/// eps = 2^-H_CAP floors every utility (Luiz 26/08: H_CAP = 20), keeping the
/// ordering strict and a gradient alive even among total failures (the old
/// gen-0 "distance to flying" regime falls out of the same formula).
///
/// The retained gate thresholds 0.70 / 8.0 become the half-anchors of their
/// own curves — the ABI-24 calibration survives; its role changes from cliff
/// to concern point.
pub const DESIRABILITY_H_CAP: f64 = 20.0;

pub fn desirability_combine_flat(
	values_flat: &[f64],
	num_candidates: usize,
	weights: &[f64],
	shapes: &[&str],
	half_anchors: &[f64],
) -> Result<Vec<f64>, String>
{
	let cols = weights.len();
	if shapes.len() != cols || half_anchors.len() != cols
	{
		return Err(format!(
			"desirability_combine_flat: {} weights but {} shapes / {} anchors",
			cols, shapes.len(), half_anchors.len()));
	}
	if values_flat.len() != cols * num_candidates
	{
		return Err(format!(
			"desirability_combine_flat: {} values != {} columns x {} candidates",
			values_flat.len(), cols, num_candidates));
	}
	if let Some(bad) = weights.iter().find(|w| !w.is_finite() || **w < 0.0)
	{
		return Err(format!("desirability_combine_flat: bad weight {}", bad));
	}
	// Every column's curve, validated up front so a bad anchor fails loudly at
	// call time rather than producing a silently-flat column.
	let mut curves = Vec::with_capacity(cols);
	for c in 0..cols
	{
		curves.push(HalfLifeShape::new(shapes[c], half_anchors[c])
			.map_err(|e| format!("desirability_combine_flat: {e} (col {c})"))?);
	}
	let mut out = vec![0.0_f64; num_candidates];
	for (c, curve) in curves.iter().enumerate()
	{
		let vals = &values_flat[c * num_candidates..(c + 1) * num_candidates];
		if let Some(bad) = vals.iter().find(|v| !v.is_finite())
		{
			return Err(format!(
				"desirability_combine_flat: non-finite value {} (col {})", bad, c));
		}
		for (i, &x) in vals.iter().enumerate()
		{
			out[i] += weights[c] * curve.half_lives(x);
		}
	}
	Ok(out)
}

fn median(values: &[f64]) -> f64
{
	let mut sorted = values.to_vec();
	sorted.sort_by(|a, b| a.total_cmp(b));
	let n = sorted.len();
	if n % 2 == 1
	{
		sorted[n / 2]
	}
	else
	{
		(sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	fn col<'a>(values: &'a [f64], weight: f64, higher: bool) -> MetricColumn<'a>
	{
		MetricColumn { values, weight, higher_is_better: higher, scale_floor: 0.0 }
	}

	// --- compute_ranks: parity with the Python helper, ties included ---------

	#[test]
	fn ranks_basic_ascending()
	{
		assert_eq!(compute_ranks(&[3.0, 1.0, 2.0], true), vec![3.0, 1.0, 2.0]);
	}

	#[test]
	fn ranks_descending_inverts()
	{
		assert_eq!(compute_ranks(&[3.0, 1.0, 2.0], false), vec![1.0, 3.0, 2.0]);
	}

	#[test]
	fn ranks_ties_share_average_positions()
	{
		// The 09/08 fix: 20 genomes sharing the best value must ALL get the
		// average rank, not 1..20 by arrival order. Σranks is preserved.
		let ranks = compute_ranks(&[5.0, 5.0, 5.0, 7.0], true);
		assert_eq!(ranks, vec![2.0, 2.0, 2.0, 4.0]);
		let all_tied = compute_ranks(&[1.0, 1.0, 1.0], true);
		assert_eq!(all_tied, vec![2.0, 2.0, 2.0]);
	}

	// --- rank_combine: pins the arm-9 headline flip in Rust too --------------

	// Arm 9 (AW_REF_lam16) stage-select pool, verbatim from the marker:
	// stable% / reward / jerk / mono / steady for 9 candidates.
	const STABLE: [f64; 9] = [0.0, 0.0, 5.2, 22.4, 0.4, 6.0, 8.4, 16.4, 0.0];
	const REWARD: [f64; 9] = [-446218.31, -454539.90, -266045.09, -42195.02,
	                          -162713.12, -205989.16, -226324.99, -39921.60, -158382.17];
	const JERK: [f64; 9] = [0.0343, 0.0381, 0.0445, 0.0479, 0.0413, 0.0472, 0.0506, 0.0457, 0.0058];
	const MONO: [f64; 9] = [0.7, 0.6, 0.5, 0.3, 0.6, 0.4, 0.4, 0.3, 0.0];
	const STEADY: [f64; 9] = [88.62, 89.71, 38.93, 39.48, 47.63, 35.12, 25.83, 40.70, 87.88];
	const MEM0: usize = 6;   // the steady-specialist the WHM crowned
	const CONN0: usize = 3;  // the all-rounder Luiz identified by hand

	fn arm9() -> [(&'static [f64], f64, bool); 5]
	{
		// S16 weights; reward is higher-is-better, the rest are costs.
		[(&REWARD, 0.25, true), (&STABLE, 0.20, true), (&JERK, 0.15, false),
		 (&MONO, 0.05, false), (&STEADY, 0.35, false)]
	}

	fn arm9_columns() -> Vec<MetricColumn<'static>>
	{
		arm9().into_iter()
			.map(|(v, w, h)| MetricColumn {
				values: v, weight: w, higher_is_better: h, scale_floor: 0.0 })
			.collect()
	}

	fn argmin(scores: &[f64]) -> usize
	{
		scores.iter().enumerate()
			.min_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap()
	}

	// --- MAD floor: a saturated column must not buy rank (23/09/2026) -------

	/// The measured case. `_op30` s31337002's nine stage-select candidates:
	/// GRID#0 wins ONLY stable (100.0 vs 99.6 — 2 episodes in 500, inside the
	/// CRN pool noise) and loses err², steady AND alt to NEURONS#0, yet the
	/// unfloored combine crowns it because stable's MAD is 0.2 pp.
	#[test]
	fn saturated_column_cannot_buy_rank_once_floored()
	{
		// stable %, err deg, steady deg — the three weighted columns.
		const STABLE9: [f64; 9] = [100.0, 91.8, 99.2, 99.6, 98.6, 99.6, 99.8, 99.6, 99.4];
		const ERR9:    [f64; 9] = [1.30, 3.11, 1.84, 1.28, 1.71, 1.41, 1.34, 1.28, 1.39];
		const STEADY9: [f64; 9] = [0.75, 3.10, 1.14, 0.73, 1.11, 1.08, 0.80, 0.73, 0.86];
		let err_sq: Vec<f64> = ERR9.iter().map(|e| e * e).collect();
		let grid0 = 0usize;      // the saturated-column winner
		let neurons0 = 3usize;   // better on err, steady (and alt, unweighted)

		let build = |floor_stable: f64| -> Vec<MetricColumn> { vec![
			MetricColumn { values: &err_sq, weight: 0.3125, higher_is_better: false,
			               scale_floor: 0.0 },
			MetricColumn { values: &STABLE9, weight: 0.25, higher_is_better: true,
			               scale_floor: floor_stable },
			MetricColumn { values: &STEADY9, weight: 0.4375, higher_is_better: false,
			               scale_floor: 0.0 },
		]};

		// Unfloored: the 0.4 pp stable edge wins it. This is the shipped result
		// (marker SL_C_b24n256_..._s31337002_op30, headline GRID#0).
		let bare = zrank_combine(&build(0.0), 3.0).unwrap();
		assert!(bare[grid0] < bare[neurons0],
			"legacy behaviour changed: {} vs {}", bare[grid0], bare[neurons0]);

		let gap = |sc: &[f64]| sc[neurons0] - sc[grid0];   // > 0 while GRID#0 leads
		let bare_gap = gap(&bare);

		// Floored at 1.1 pp — the CRN pool-noise SEM (2.5 pp for a single
		// 100-episode pool, averaged over 5 CRN pools). This does NOT reverse
		// the decision: it removes 96.7% of the saturated column's advantage
		// (0.2548 -> 0.0085), which is what a floor AT the noise level should
		// do — a difference exactly at the noise is worth ~1 sigma, not 6.7.
		let at_sem = zrank_combine(&build(1.1), 3.0).unwrap();
		assert!(gap(&at_sem) > 0.0, "1.1 pp should not yet reverse it");
		assert!(gap(&at_sem) < 0.05 * bare_gap,
			"floor at the CRN SEM should collapse the gap, got {} of {}",
			gap(&at_sem), bare_gap);

		// Floored at the RAW single-pool noise (2.5 pp), the decision reverses
		// and the genome that wins three of four test-seed columns is crowned.
		let at_raw = zrank_combine(&build(2.5), 3.0).unwrap();
		assert!(gap(&at_raw) < 0.0,
			"floor at the raw pool noise should reverse it: {} vs {}",
			at_raw[neurons0], at_raw[grid0]);

		// Monotone in the floor: more floor never gives the saturated column
		// back more of its edge.
		let mut prev = bare_gap;
		for f in [0.5_f64, 1.1, 1.5, 2.0, 2.5, 3.0]
		{
			let g = gap(&zrank_combine(&build(f), 3.0).unwrap());
			assert!(g <= prev + 1e-12, "gap grew at floor {}: {} > {}", f, g, prev);
			prev = g;
		}
	}

	/// The floor is a LOWER bound only: a column whose spread already exceeds
	/// it must be scored exactly as before.
	#[test]
	fn floor_below_the_spread_is_inert()
	{
		let wide = [1.0, 5.0, 9.0, 13.0, 17.0];
		let cols = |f: f64| vec![MetricColumn {
			values: &wide, weight: 1.0, higher_is_better: false, scale_floor: f }];
		let bare = zrank_combine(&cols(0.0), 3.0).unwrap();
		let floored = zrank_combine(&cols(0.5), 3.0).unwrap();  // 1.4826*MAD = 5.93
		assert_eq!(bare, floored);
	}

	/// MAD = 0 with a floor: the old branch returned the full +/-clamp for any
	/// off-median value. With a floor the scale is finite, so a difference
	/// smaller than the floor scores BELOW the clamp — the whole point.
	#[test]
	fn floor_tames_the_zero_mad_degenerate()
	{
		let tied = [0.990, 0.990, 0.990, 0.990, 0.994];
		let cols = |f: f64| vec![MetricColumn {
			values: &tied, weight: 1.0, higher_is_better: true, scale_floor: f }];
		let bare = zrank_combine(&cols(0.0), 3.0).unwrap();
		assert!((bare[4] + 3.0).abs() < 1e-12, "expected full clamp, got {}", bare[4]);
		let floored = zrank_combine(&cols(0.011), 3.0).unwrap();
		assert!(floored[4] > -1.0 && floored[4] < 0.0,
			"0.4 pp against an 1.1 pp floor should be a fraction of a sigma, got {}", floored[4]);
	}

	/// combine_flat validates the floors it is handed.
	#[test]
	fn combine_flat_rejects_bad_floors()
	{
		let flat = [1.0, 2.0, 3.0, 4.0];
		assert!(combine_flat(&flat, 2, &[0.5, 0.5], &[false, false], "zscore", 3.0,
			Some(&[0.1])).is_err(), "arity mismatch must be refused");
		assert!(combine_flat(&flat, 2, &[0.5, 0.5], &[false, false], "zscore", 3.0,
			Some(&[0.1, -1.0])).is_err(), "negative floor must be refused");
		assert!(combine_flat(&flat, 2, &[0.5, 0.5], &[false, false], "zscore", 3.0,
			Some(&[0.1, f64::NAN])).is_err(), "non-finite floor must be refused");
		assert!(combine_flat(&flat, 2, &[0.5, 0.5], &[false, false], "zscore", 3.0,
			Some(&[0.0, 0.0])).is_ok());
	}

	/// The rank combines have no scale, so a floor cannot reach them.
	#[test]
	fn floors_do_not_touch_the_rank_combines()
	{
		let vals = [0.990, 0.990, 0.994];
		let mk = |f: f64| vec![MetricColumn {
			values: &vals, weight: 1.0, higher_is_better: true, scale_floor: f }];
		for agg in [RankAggregation::Harmonic, RankAggregation::Arithmetic]
		{
			assert_eq!(rank_combine(&mk(0.0), agg).unwrap(),
			           rank_combine(&mk(9.9), agg).unwrap());
		}
	}

	#[test]
	fn harmonic_crowns_the_specialist()
	{
		let scores = rank_combine(&arm9_columns(), RankAggregation::Harmonic).unwrap();
		assert_eq!(argmin(&scores), MEM0);
	}

	#[test]
	fn arithmetic_flips_to_the_all_rounder()
	{
		let scores = rank_combine(&arm9_columns(), RankAggregation::Arithmetic).unwrap();
		// CONN#0 and MEM#1 (index 7) tie at 3.425 under pure ranks; either way
		// the specialist MEM#0 (4.025) must NOT win.
		let best = argmin(&scores);
		assert!(best == CONN0 || best == 7, "got index {best}");
		assert!(scores[MEM0] > scores[CONN0]);
		assert!((scores[CONN0] - 3.425).abs() < 1e-9);
		assert!((scores[MEM0] - 4.025).abs() < 1e-9);
	}

	#[test]
	fn zrank_separates_what_ranks_tie()
	{
		// Magnitude-awareness is the point: CONN#0 wins OUTRIGHT (no tie with
		// MEM#1), and the specialist trails both. Values pinned from the
		// 19/08 Python session that chose this formulation.
		let scores = zrank_combine(&arm9_columns(), 3.0).unwrap();
		assert_eq!(argmin(&scores), CONN0);
		assert!(scores[CONN0] < scores[7]);
		assert!(scores[MEM0] > scores[7]);
		assert!((scores[CONN0] - -0.880).abs() < 5e-3, "got {}", scores[CONN0]);
		assert!((scores[MEM0] - -0.351).abs() < 5e-3, "got {}", scores[MEM0]);
	}

	// --- zrank properties ----------------------------------------------------

	#[test]
	fn zrank_clamp_bounds_single_metric_capture()
	{
		// The λ_alt lesson: one −450k outlier may not own the ranking. With the
		// clamp, the outlier's z on that column is exactly −clamp, not −40.
		let outlier = [1.0, 2.0, 3.0, -450000.0];
		let scores = zrank_combine(&[col(&outlier, 1.0, false)], 3.0).unwrap();
		assert_eq!(scores[3], -3.0);
		// And every score stays within ±clamp by construction.
		assert!(scores.iter().all(|s| s.abs() <= 3.0));
	}

	#[test]
	fn zrank_orientation_negates()
	{
		let v = [1.0, 2.0, 3.0];
		let cost = zrank_combine(&[col(&v, 1.0, false)], 3.0).unwrap();
		let gain = zrank_combine(&[col(&v, 1.0, true)], 3.0).unwrap();
		for (c, g) in cost.iter().zip(gain.iter())
		{
			assert!((c + g).abs() < 1e-12);
		}
	}

	#[test]
	fn zrank_mad_zero_degenerates_to_sign_times_clamp()
	{
		// Majority at the median → MAD = 0. At-median scores 0, off-median ±clamp.
		let v = [5.0, 5.0, 5.0, 9.0, 1.0];
		let scores = zrank_combine(&[col(&v, 1.0, false)], 3.0).unwrap();
		assert_eq!(&scores[..3], &[0.0, 0.0, 0.0]);
		assert_eq!(scores[3], 3.0);
		assert_eq!(scores[4], -3.0);
	}

	#[test]
	fn zrank_weights_scale_contributions()
	{
		// Two opposing columns, 3:1 weights → the heavy column wins 3:1.
		let a = [1.0, 3.0];
		let b = [3.0, 1.0];
		let scores = zrank_combine(
			&[col(&a, 0.75, false), col(&b, 0.25, false)], 3.0).unwrap();
		assert!(scores[0] < scores[1]);
		assert!((scores[0] + scores[1]).abs() < 1e-12); // symmetric pool
	}

	// --- shared validation ----------------------------------------------------

	#[test]
	fn single_candidate_is_rank_one()
	{
		let v = [42.0];
		let scores = rank_combine(&[col(&v, 1.0, false)], RankAggregation::Harmonic).unwrap();
		assert_eq!(scores, vec![1.0]);
	}

	#[test]
	fn non_finite_values_are_refused_not_ranked()
	{
		let v = [1.0, f64::NAN];
		assert!(rank_combine(&[col(&v, 1.0, false)], RankAggregation::Arithmetic).is_err());
		assert!(zrank_combine(&[col(&v, 1.0, false)], 3.0).is_err());
	}

	#[test]
	fn zero_total_weight_refused()
	{
		let v = [1.0, 2.0];
		assert!(zrank_combine(&[col(&v, 0.0, false)], 3.0).is_err());
	}

	#[test]
	fn mismatched_column_lengths_refused()
	{
		let a = [1.0, 2.0];
		let b = [1.0];
		assert!(rank_combine(
			&[col(&a, 0.5, false), col(&b, 0.5, false)],
			RankAggregation::Arithmetic).is_err());
	}

	#[test]
	fn invalid_clamp_refused()
	{
		let v = [1.0, 2.0];
		assert!(zrank_combine(&[col(&v, 1.0, false)], 0.0).is_err());
		assert!(zrank_combine(&[col(&v, 1.0, false)], f64::NAN).is_err());
	}

	// --- combine_flat: the marshalling contract both wheels share -------------

	#[test]
	fn flat_matches_structured_all_modes()
	{
		let (n, cols) = (9, 5);
		let mut flat = Vec::with_capacity(cols * n);
		let mut weights = Vec::with_capacity(cols);
		let mut higher = Vec::with_capacity(cols);
		for (v, w, h) in arm9()
		{
			flat.extend_from_slice(v);
			weights.push(w);
			higher.push(h);
		}
		let structured = arm9_columns();
		for mode in ["harmonic", "arithmetic", "zscore"]
		{
			let got = combine_flat(&flat, n, &weights, &higher, mode, 3.0, None).unwrap();
			let want = match mode
			{
				"harmonic" => rank_combine(&structured, RankAggregation::Harmonic).unwrap(),
				"arithmetic" => rank_combine(&structured, RankAggregation::Arithmetic).unwrap(),
				_ => zrank_combine(&structured, 3.0).unwrap(),
			};
			assert_eq!(got, want, "mode {mode} diverged from the structured API");
		}
	}

	#[test]
	fn flat_rejects_shape_and_mode_errors()
	{
		let flat = [1.0, 2.0, 3.0, 4.0];
		assert!(combine_flat(&flat, 2, &[1.0], &[false, true], "zscore", 3.0, None).is_err());
		assert!(combine_flat(&flat, 3, &[1.0, 1.0], &[false, false], "zscore", 3.0, None).is_err());
		assert!(combine_flat(&flat, 2, &[0.5, 0.5], &[false, false], "geometric", 3.0, None).is_err());
	}

	// --- gated_combine_flat: the viability gate (21/08/2026) -----------------

	fn gate_call(vals: &[f64], n: usize, st: &[f64], er: &[f64]) -> Vec<f64>
	{
		// Two columns: reward (higher better, w .7), jerk (lower better, w .3).
		gated_combine_flat(vals, n, &[0.7, 0.3], &[true, false],
			"zscore", 3.0, None, st, er, 0.70, 8.0).unwrap()
	}

	#[test]
	fn gate_tumbler_ranks_last_despite_perfect_jerk()
	{
		// Candidate 2 is the measured tumbler shape: hopeless reward, PERFECT
		// jerk — under the raw combine its jerk column buys rank back; under
		// the gate it must be worse than every flyer.
		let vals = [-10.0, -12.0, -4000.0,   0.031, 0.033, 0.0015];
		let st = [0.95, 0.90, 0.00];
		let er = [2.5, 3.0, 86.3];
		let s = gate_call(&vals, 3, &st, &er);
		assert!(s[2] > s[0] && s[2] > s[1],
			"tumbler must rank below both flyers: {:?}", s);
	}

	#[test]
	fn gate_all_feasible_is_bit_identical_to_base()
	{
		let vals = [-10.0, -12.0, -9.0,   0.031, 0.033, 0.030];
		let st = [0.95, 0.90, 0.80];
		let er = [2.5, 3.0, 4.0];
		let gated = gate_call(&vals, 3, &st, &er);
		let base = combine_flat(&vals, 3, &[0.7, 0.3], &[true, false], "zscore", 3.0, None).unwrap();
		assert_eq!(gated, base);
	}

	#[test]
	fn gate_none_feasible_orders_by_violation()
	{
		// Nothing flies: closer-to-flying must score lower (better).
		let vals = [-100.0, -200.0,   0.02, 0.02];
		let st = [0.60, 0.10];          // both below 0.70
		let er = [9.0, 40.0];           // both above 8.0
		let s = gate_call(&vals, 2, &st, &er);
		assert!(s[0] < s[1], "less-violating candidate must win: {:?}", s);
	}

	#[test]
	fn gate_subset_normalisation_excludes_infeasible()
	{
		// The infeasible member must not distort the feasible pair's ordering:
		// scores of the two flyers must equal a 2-candidate base combine.
		let vals = [-10.0, -12.0, -4000.0,   0.031, 0.033, 0.0015];
		let st = [0.95, 0.90, 0.00];
		let er = [2.5, 3.0, 86.3];
		let gated = gate_call(&vals, 3, &st, &er);
		let sub = combine_flat(&[-10.0, -12.0, 0.031, 0.033], 2,
			&[0.7, 0.3], &[true, false], "zscore", 3.0, None).unwrap();
		assert_eq!(&gated[..2], &sub[..]);
	}

	#[test]
	fn gate_boundary_is_inclusive()
	{
		// stable == S_min and err == E_max both PASS (>=, <=).
		let vals = [-10.0, -12.0,   0.031, 0.033];
		let st = [0.70, 0.95];
		let er = [8.0, 2.0];
		let s = gate_call(&vals, 2, &st, &er);
		let base = combine_flat(&vals, 2, &[0.7, 0.3], &[true, false], "zscore", 3.0, None).unwrap();
		assert_eq!(s, base);
	}

	#[test]
	fn gate_rejects_bad_inputs()
	{
		let vals = [1.0, 2.0];
		assert!(gated_combine_flat(&vals, 2, &[1.0], &[true], "zscore", 3.0, None,
			&[0.9], &[1.0, 2.0], 0.7, 8.0).is_err());          // gate len mismatch
		assert!(gated_combine_flat(&vals, 2, &[1.0], &[true], "zscore", 3.0, None,
			&[0.9, 0.9], &[1.0, 2.0], 0.0, 8.0).is_err());     // zero threshold
		assert!(gated_combine_flat(&vals, 2, &[1.0], &[true], "zscore", 3.0, None,
			&[0.9, f64::NAN], &[1.0, 2.0], 0.7, 8.0).is_err()); // non-finite gate
	}

	// --- desirability: Luiz's four intuitions as executable spec (26/08) ------

	/// stable (power, anchor .70, w .7) + alt (exp, anchor 1m, w .3) —
	/// the exact cases from the design discussion. Lower score = better.
	fn desir_stable_alt(stable: f64, alt: f64) -> f64
	{
		desirability_combine_flat(
			&[stable, alt], 1, &[0.7, 0.3], &["power", "exp"], &[0.70, 1.0],
		).unwrap()[0]
	}

	#[test]
	fn desirability_near_tie_when_both_good()
	{
		// 90%/0.10m vs 85%/0.01m: "we are not sure which is better" -> close.
		// Nearness lives in FITNESS space: ratio = 2^(-|dScore|). The score is
		// a log, which compresses near ideal, so a relative score gap is the
		// wrong ruler (both scores are tiny). Contrast with the decisive
		// case 2, whose fitness ratio is far from 1.
		let a = desir_stable_alt(0.90, 0.10);
		let b = desir_stable_alt(0.85, 0.01);
		let tie_ratio = 2.0_f64.powf(-(a - b).abs());
		assert!(tie_ratio > 0.90,
			"expected near-tie (fitness ratio > .90), got {} vs {} (ratio {})", a, b, tie_ratio);
		let c = desir_stable_alt(0.90, 2.0);
		let d = desir_stable_alt(0.10, 0.0);
		let decisive_ratio = 2.0_f64.powf(-(c - d).abs());
		assert!(decisive_ratio < 0.70,
			"case 2 must be decisive (ratio < .70), got ratio {}", decisive_ratio);
	}

	#[test]
	fn desirability_sure_when_stability_dominates()
	{
		// 90%/2m vs 10%/0m: "completely sure the 90% is better".
		assert!(desir_stable_alt(0.90, 2.0) < desir_stable_alt(0.10, 0.0));
	}

	#[test]
	fn desirability_flips_at_absurd_secondary()
	{
		// 90%/100m: "well, the formula would say something" — it flips.
		assert!(desir_stable_alt(0.90, 100.0) > desir_stable_alt(0.10, 0.0));
	}

	#[test]
	fn desirability_tumbler_cannot_buy_back_with_smoothness()
	{
		// The ABI-24 motivating bug: 0% stable / 86 deg err / jerk 0.0015
		// outranked flying genomes under the weighted SUM. Columns here:
		// stable(power,.70) err(exp,8) steady(exp,8) jerk(exp,.06),
		// S16noJM-style weights + a deliberately generous jerk weight.
		let w = [0.25, 0.3125, 0.4375, 0.30];
		let shapes = ["power", "exp", "exp", "exp"];
		let anchors = [0.70, 8.0, 8.0, 0.06];
		let score = |s: f64, e: f64, d: f64, j: f64| desirability_combine_flat(
			&[s, e, d, j], 1, &w, &shapes, &anchors).unwrap()[0];
		let tumbler = score(0.0, 86.0, 86.0, 0.0015);
		let flyer = score(0.90, 3.2, 3.0, 0.055);
		assert!(flyer < tumbler,
			"flyer {} must beat tumbler {} — the gate's job, emergent", flyer, tumbler);
	}

	#[test]
	fn desirability_anchor_is_exactly_one_half_life()
	{
		// u(anchor) = 0.5 <=> h = 1.0, for both shapes, at weight 1.
		let hp = desirability_combine_flat(
			&[0.70], 1, &[1.0], &["power"], &[0.70]).unwrap()[0];
		let he = desirability_combine_flat(
			&[8.0], 1, &[1.0], &["exp"], &[8.0]).unwrap()[0];
		assert!((hp - 1.0).abs() < 1e-12, "power h at anchor = {}", hp);
		assert!((he - 1.0).abs() < 1e-12, "exp h at anchor = {}", he);
	}

	#[test]
	fn desirability_caps_and_clamps()
	{
		// stable = 0 caps at H_CAP; negative cost clamps to ideal (h = 0);
		// fraction above 1 clamps to 1 (h = 0, never negative).
		let cap = desirability_combine_flat(
			&[0.0], 1, &[1.0], &["power"], &[0.70]).unwrap()[0];
		assert_eq!(cap, DESIRABILITY_H_CAP);
		let neg = desirability_combine_flat(
			&[-3.0], 1, &[1.0], &["exp"], &[8.0]).unwrap()[0];
		assert_eq!(neg, 0.0);
		let over = desirability_combine_flat(
			&[1.5], 1, &[1.0], &["power"], &[0.70]).unwrap()[0];
		assert_eq!(over, 0.0);
	}

	#[test]
	fn desirability_monotone_per_axis()
	{
		// Strictly better on one axis, equal elsewhere -> strictly lower score.
		assert!(desir_stable_alt(0.60, 0.5) < desir_stable_alt(0.50, 0.5));
		assert!(desir_stable_alt(0.60, 0.4) < desir_stable_alt(0.60, 0.5));
	}

	#[test]
	fn desirability_rejects_bad_inputs()
	{
		assert!(desirability_combine_flat(
			&[0.5], 1, &[1.0], &["power"], &[1.5]).is_err());   // power anchor >= 1
		assert!(desirability_combine_flat(
			&[0.5], 1, &[1.0], &["exp"], &[0.0]).is_err());     // exp anchor 0
		assert!(desirability_combine_flat(
			&[0.5], 1, &[1.0], &["nope"], &[0.5]).is_err());    // unknown shape
		assert!(desirability_combine_flat(
			&[f64::NAN], 1, &[1.0], &["exp"], &[8.0]).is_err()); // non-finite value
		assert!(desirability_combine_flat(
			&[0.5, 0.5], 1, &[1.0], &["exp"], &[8.0]).is_err()); // shape mismatch
	}

	/// The goldens' deterministic stream and their FNV-1a step.
	struct Lcg(u64);

	impl Lcg
	{
		fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 >> 11 }
		fn unit(&mut self) -> f64 { (self.next() as f64) / ((1u64 << 53) as f64) }
		fn below(&mut self, n: u64) -> u64 { self.next() % n }
	}

	fn eat(h: &mut u64, x: u64)
	{
		for b in x.to_le_bytes()
		{
			*h ^= b as u64;
			*h = h.wrapping_mul(0x100000001b3);
		}
	}

	fn eat_result(h: &mut u64, r: Result<Vec<f64>, String>)
	{
		match r
		{
			Ok(v) => v.iter().for_each(|x| eat(h, x.to_bits())),
			Err(e) => e.bytes().for_each(|b| eat(h, b as u64)),
		}
	}

	// ---- CTRL-185 (26/12/2026): desirability_combine_flat's GOLDEN over 2000 deterministic pools (both shapes, values
	// below 0, above 1 and past the cap) and every anchor / shape / value refusal. Captured from commit 369fbef14, before
	// the per-term shape moved to half_life_shape.rs.
	fn desirability_pools_digest() -> u64
	{
		let mut r = Lcg(0xC7_18_5F17);
		let mut h: u64 = 0xcbf29ce484222325;
		for _ in 0..2000
		{
			let (n, cols) = (1 + r.below(24) as usize, 1 + r.below(6) as usize);
			let shapes: Vec<&str> = (0..cols).map(|_| ["power", "exp"][r.below(2) as usize]).collect();
			let anchors: Vec<f64> = shapes.iter().map(|s| if *s == "power" { 0.01 + 0.98 * r.unit() } else { 0.001 + 10.0 * r.unit() }).collect();
			let w: Vec<f64> = (0..cols).map(|_| r.unit()).collect();
			let span = [1.0, 1.5, 40.0][r.below(3) as usize];
			let vals: Vec<f64> = (0..n * cols).map(|_| if r.below(9) == 0 { 0.0 } else { (r.unit() * 1.1 - 0.1) * span }).collect();
			eat_result(&mut h, desirability_combine_flat(&vals, n, &w, &shapes, &anchors));
		}
		for (x, shape, a) in [(0.5, "power", 1.0), (0.5, "power", 0.0), (0.5, "power", f64::NAN), (0.5, "exp", 0.0), (0.5, "exp", -1.0),
		                      (0.5, "exp", f64::INFINITY), (0.5, "nope", 0.5), (f64::NAN, "exp", 1.0), (f64::INFINITY, "power", 0.5)]
		{
			eat_result(&mut h, desirability_combine_flat(&[0.1, x], 1, &[1.0, 1.0], &["exp", shape], &[1.0, a]));
		}
		h
	}

	#[test]
	fn desirability_golden_over_random_pools()
	{
		let d = desirability_pools_digest();
		eprintln!("[desirability-golden] digest {d:#018x}");
		assert_eq!(d, DESIRABILITY_GOLDEN, "the GA fitness's desirability output moved (golden from 369fbef14)");
	}

	const DESIRABILITY_GOLDEN: u64 = 0x5a7fca8dc7f000a3;

	// ---- CTRL-58 (18/11/2026): the two-input gate's GOLDEN — its output bits over 2000
	// deterministic random pools (mixed / all / none feasible, ties, boundary values, every
	// mode, clamps, scale floors), FNV-1a over every f64's bits and every Err message. The
	// digest below was captured from the PRE-refactor gated_combine_flat (commit 7e2aab23);
	// the one-implementation gate must reproduce it exactly.
	fn golden_pools_digest() -> u64
	{
		let mut r = Lcg(0xC7_58_6A7E);
		let mut h: u64 = 0xcbf29ce484222325;
		let modes = ["zscore", "harmonic", "arithmetic"];
		for _ in 0..2000
		{
			let n = 1 + r.below(24) as usize;
			let cols = 1 + r.below(5) as usize;
			let vals: Vec<f64> = (0..n * cols).map(|_| if r.below(7) == 0 { 0.5 } else { r.unit() * 4.0 - 1.0 }).collect();
			let w: Vec<f64> = (0..cols).map(|_| r.unit()).collect();
			let hib: Vec<bool> = (0..cols).map(|_| r.below(2) == 0).collect();
			let mode = modes[r.below(3) as usize];
			let clamp = [0.0, 1.5, 3.0][r.below(3) as usize];
			let floors: Option<Vec<f64>> = if r.below(3) == 0 { Some((0..cols).map(|_| r.unit() * 0.2).collect()) } else { None };
			let regime = r.below(4);
			let (smin, emax) = (0.7, 8.0);
			let st: Vec<f64> = (0..n).map(|_| match regime { 0 => 1.0, 1 => 0.3 * r.unit(), _ => [1.0, 0.7, 0.69, 0.95, 0.2][r.below(5) as usize] }).collect();
			let er: Vec<f64> = (0..n).map(|_| match regime { 0 => 7.9 * r.unit(), 1 => 8.0 + 20.0 * r.unit(), _ => [1.0, 8.0, 8.0001, 12.0, 3.3][r.below(5) as usize] }).collect();
			match gated_combine_flat(&vals, n, &w, &hib, mode, clamp, floors.as_deref(), &st, &er, smin, emax)
			{
				Ok(v) => for x in v { eat(&mut h, x.to_bits()) },
				Err(e) => for b in e.bytes() { eat(&mut h, b as u64) },
			}
		}
		// The error paths, explicitly.
		for (st, er, smin, emax) in [(vec![1.0], vec![1.0], 0.0, 8.0), (vec![1.0], vec![1.0], 0.7, f64::NAN),
		                             (vec![1.0, 1.0], vec![1.0], 0.7, 8.0), (vec![f64::NAN], vec![1.0], 0.7, 8.0)]
		{
			match gated_combine_flat(&[0.1], 1, &[1.0], &[false], "zscore", 3.0, None, &st, &er, smin, emax)
			{
				Ok(v) => for x in v { eat(&mut h, x.to_bits()) },
				Err(e) => for b in e.bytes() { eat(&mut h, b as u64) },
			}
		}
		h
	}

	#[test]
	fn gate_two_input_golden_over_random_pools()
	{
		let d = golden_pools_digest();
		eprintln!("[gate-golden] digest {d:#018x}");
		assert_eq!(d, GATE_GOLDEN, "the two-input gate's output moved (golden from 7e2aab23)");
	}

	/// Captured from the PRE-refactor two-input gated_combine_flat (7e2aab23) — see golden_pools_digest.
	const GATE_GOLDEN: u64 = 0xa1c77136cc3183e4;

	/// CTRL-58 four-bound gate (steady, pos as extra bounds): a steady or pos violation makes a
	/// candidate infeasible exactly like an err violation (inclusive), infeasibles score
	/// worst-feasible + 1 + summed violation, the feasible subset is the base combine over it.
	#[test]
	fn gate_four_bounds_deb_order()
	{
		let n = 6;
		let v: Vec<f64> = (0..3 * n).map(|k| ((k * 37 % 11) as f64) / 7.0).collect();
		let w = [0.5, 0.3, 0.2];
		let hib = [false, false, true];
		let st = [1.0; 6];
		let er = [1.0, 1.0, 1.0, 1.6, 1.0, 1.0];
		let steady = [0.5, 1.0, 1.2, 0.5, 0.5, 2.0];
		let pos = [0.3, 0.3, 0.3, 0.3, 0.41, 0.3];
		let b = [GateUpperBound { values: &steady, max: 1.0, name: "steady" }, GateUpperBound { values: &pos, max: 0.40, name: "pos" }];
		let out = gated_combine_flat_bounds(&v, n, &w, &hib, "zscore", 3.0, None, &st, &er, 0.99, 1.5, &b).unwrap();
		let worst = out[0].max(out[1]);
		let viol = |i: usize| (er[i] - 1.5f64).max(0.0) / 1.5 + (steady[i] - 1.0f64).max(0.0) / 1.0 + (pos[i] - 0.4f64).max(0.0) / 0.4;
		for i in 2..n
		{
			assert!((out[i] - (worst + 1.0 + viol(i))).abs() < 1e-12, "candidate {i}: {} vs {}", out[i], worst + 1.0 + viol(i));
		}
		let sub: Vec<f64> = (0..3).flat_map(|c| [v[c * n], v[c * n + 1]]).collect();
		let base = combine_flat(&sub, 2, &w, &hib, "zscore", 3.0, None).unwrap();
		assert_eq!([out[0], out[1]], [base[0], base[1]]);
		let none = gated_combine_flat_bounds(&v, n, &w, &hib, "zscore", 3.0, None, &[0.5; 6], &er, 0.99, 1.5, &b).unwrap();
		assert!((none[0] - ((0.99 - 0.5) / 0.99)).abs() < 1e-12);
		// No extra bound == the two-input entry point, bit for bit.
		let two = gated_combine_flat(&v, n, &w, &hib, "zscore", 3.0, None, &st, &er, 0.99, 1.5).unwrap();
		let zero = gated_combine_flat_bounds(&v, n, &w, &hib, "zscore", 3.0, None, &st, &er, 0.99, 1.5, &[]).unwrap();
		assert_eq!(two.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), zero.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
	}

	#[test]
	fn gate_four_bounds_refusals()
	{
		let v = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
		let call = |b: &[GateUpperBound]| gated_combine_flat_bounds(&v, 2, &[0.5, 0.3, 0.2], &[false; 3], "zscore", 3.0, None, &[1.0, 1.0], &[1.0, 1.0], 0.99, 1.5, b);
		let s = [0.5, 0.5];
		assert!(call(&[GateUpperBound { values: &s, max: 0.0, name: "steady" }]).is_err());
		assert!(call(&[GateUpperBound { values: &[0.5], max: 1.0, name: "pos" }]).is_err());
		assert!(call(&[GateUpperBound { values: &[f64::NAN, 0.5], max: 1.0, name: "steady" }]).is_err());
	}

	// ---- IDS-86 focused graft (30/11/2026): bounds-only gate + parsimony_select.

	fn desir(vals: &[f64], n: usize) -> Result<Vec<f64>, String>
	{
		desirability_combine_flat(vals, n, &[1.0, 1.0], &["power", "exp"], &[0.9, 0.05])
	}

	/// Bounds-only gate over a desirability base: a candidate above its FPR bound never beats a
	/// feasible one; all feasible == the base combine bit for bit; infeasibles at worst + 1 + viol.
	#[test]
	fn bounds_only_gate_deb_order_over_desirability()
	{
		// cols: f1 (power), fpr (exp); 4 candidates, candidate 2 has the best f1 but breaks the bound.
		let v = [0.95, 0.96, 0.99, 0.94, 0.0030, 0.0031, 0.0040, 0.0029];
		let fpr = &v[4..];
		let b = [GateUpperBound { values: fpr, max: 0.0033, name: "fpr" }];
		let out = gated_bounds_combine_flat(&v, 4, 2, &b, desir).unwrap();
		let base = desir(&v, 4).unwrap();
		assert!(base[2] < base[0] && base[2] < base[1], "fixture: 2 is the base best");
		assert!(out[2] > out[0] && out[2] > out[1] && out[2] > out[3], "the infeasible best never wins");
		let sub = [0.95, 0.96, 0.94, 0.0030, 0.0031, 0.0029];
		let sub_scores = desir(&sub, 3).unwrap();
		assert_eq!([out[0], out[1], out[3]].map(f64::to_bits), [sub_scores[0], sub_scores[1], sub_scores[2]].map(f64::to_bits));
		let worst = sub_scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
		assert_eq!(out[2].to_bits(), (worst + 1.0 + (0.0040 - 0.0033) / 0.0033).to_bits());
		let loose = [GateUpperBound { values: fpr, max: 0.01, name: "fpr" }];
		let all = gated_bounds_combine_flat(&v, 4, 2, &loose, desir).unwrap();
		assert_eq!(all.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), base.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
		let none = gated_bounds_combine_flat(&v, 4, 2, &[], desir).unwrap();
		assert_eq!(none, base);
		assert!(gated_bounds_combine_flat(&v, 3, 2, &b, desir).is_err(), "shape mismatch");
		let zero = [GateUpperBound { values: fpr, max: 0.0, name: "fpr" }];
		assert!(gated_bounds_combine_flat(&v, 4, 2, &zero, desir).is_err(), "bound must be positive");
	}

	/// The bounds-only gate is the controller gate's body: with the pair satisfied by everyone,
	/// gated_combine_flat_bounds(extra) == gated_bounds_combine_flat(extra) bit for bit.
	#[test]
	fn bounds_only_gate_equals_pair_gate_when_pair_inert()
	{
		let n = 6;
		let v: Vec<f64> = (0..3 * n).map(|k| ((k * 37 % 11) as f64) / 7.0).collect();
		let (w, hib) = ([0.5, 0.3, 0.2], [false, false, true]);
		let steady = [0.5, 1.0, 1.2, 0.5, 0.5, 2.0];
		let b = [GateUpperBound { values: &steady, max: 1.0, name: "steady" }];
		for mode in ["zscore", "harmonic", "arithmetic"]
		{
			let pair = gated_combine_flat_bounds(&v, n, &w, &hib, mode, 3.0, None, &[1.0; 6], &[1.0; 6], 0.7, 8.0, &b).unwrap();
			let base = |x: &[f64], m: usize| combine_flat(x, m, &w, &hib, mode, 3.0, None);
			let only = gated_bounds_combine_flat(&v, n, 3, &b, base).unwrap();
			assert_eq!(pair.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), only.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "{mode}");
		}
	}

	fn pick(mean: &[f64], folds: &[f64], k: usize, feas: &[bool], order: &[usize], mode: &str) -> usize
	{
		parsimony_select(mean, folds, k, feas, order, ParsimonyMode::parse(mode).unwrap()).unwrap()
	}

	/// Exact ties keep the parsimony order (baseline first); argmax picks the best mean.
	#[test]
	fn parsimony_ties_keep_order()
	{
		let mean = [1.0, 1.0, 1.0];
		let folds = [1.0; 15];
		for mode in ["one_se", "one_sd", "argmax"]
		{
			assert_eq!(pick(&mean, &folds, 5, &[true; 3], &[0, 1, 2], mode), 0, "{mode}");
			assert_eq!(pick(&mean, &folds, 5, &[true; 3], &[2, 0, 1], mode), 2, "{mode}");
		}
		assert_eq!(pick(&[1.0, 0.9, 0.8], &[0.0; 15], 5, &[true; 3], &[0, 1, 2], "argmax"), 2);
	}

	/// one_se picks the first candidate within one paired SE of the best; one_sd (√k wider) can
	/// pick an earlier one; a baseline within one SE is chosen (no graft); infeasible never wins.
	#[test]
	fn parsimony_one_se_and_one_sd_bands()
	{
		// best = 2 (mean 0.90). candidate 0: diffs to best (0.05, 0.20, -0.05, 0.10, 0.20)
		// mean 0.10, sd 0.1060660, se 0.0474342 -> outside SE, inside SD.
		// candidate 1: diffs (0.01, 0.03, 0.00, 0.02, 0.04) mean 0.02, sd 0.0158114, se 0.00707 -> outside SE.
		let best = [0.90, 0.90, 0.90, 0.90, 0.90];
		let c0 = [0.95, 1.10, 0.85, 1.00, 1.10];
		let c1 = [0.91, 0.93, 0.90, 0.92, 0.94];
		let folds: Vec<f64> = [c0, c1, best].concat();
		let mean = [1.00, 0.92, 0.90];
		assert_eq!(pick(&mean, &folds, 5, &[true; 3], &[0, 1, 2], "one_se"), 2);
		assert_eq!(pick(&mean, &folds, 5, &[true; 3], &[0, 1, 2], "one_sd"), 0);
		assert_eq!(pick(&mean, &folds, 5, &[true; 3], &[0, 1, 2], "argmax"), 2);
		// A noisy baseline within one SE of the best is chosen under one_se.
		let noisy0 = [0.70, 1.10, 0.80, 1.00, 0.90]; // diffs (-.2,.2,-.1,.1,0) mean 0.0 -> within
		let folds2: Vec<f64> = [noisy0, c1, best].concat();
		assert_eq!(pick(&[0.90 + 1e-9, 0.92, 0.90], &folds2, 5, &[true; 3], &[0, 1, 2], "one_se"), 0);
		// Infeasible candidates are skipped, even when first and best.
		assert_eq!(pick(&[0.5, 0.92, 0.90], &folds, 5, &[false, true, true], &[0, 1, 2], "argmax"), 2);
		assert!(parsimony_select(&mean, &folds, 5, &[false; 3], &[0, 1, 2], ParsimonyMode::OneSe).is_err());
	}

	#[test]
	fn parsimony_refusals()
	{
		let ok = |order: &[usize], folds: usize| parsimony_select(&[1.0, 2.0], &[1.0; 4], folds, &[true; 2], order, ParsimonyMode::OneSe);
		assert!(ok(&[0, 1], 2).is_ok());
		assert!(ok(&[0, 0], 2).is_err(), "not a permutation");
		assert!(ok(&[0, 2], 2).is_err(), "out of range");
		assert!(ok(&[0, 1], 3).is_err(), "per-fold length");
		assert!(parsimony_select(&[f64::NAN, 1.0], &[1.0; 4], 2, &[true; 2], &[0, 1], ParsimonyMode::OneSe).is_err());
		assert!(ParsimonyMode::parse("best").is_err());
	}
}
