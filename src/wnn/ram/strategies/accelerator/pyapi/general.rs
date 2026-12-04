//! General: availability, resets, thresholds/calibration utilities.
//!
//! Split out of lib.rs (D3, 11/06/2026).

use crate::*;

/// Check if Metal GPU is available
#[pyfunction]
pub(crate) fn metal_available() -> bool
{
	metal_evaluator::MetalEvaluator::is_available()
}

/// Reset Metal evaluators to free accumulated driver state.
///
/// Call this periodically (e.g., every 50 generations) during long optimization
/// runs to prevent slowdown from Metal driver state accumulation.
///
/// The evaluators will be lazily re-initialized on next use.
#[pyfunction]
pub(crate) fn reset_metal_evaluators()
{
	adaptive::reset_metal_evaluators();
}

/// Generic fitness combine (ram_core::fitness) — worker surface, ABI 7.
/// `values_flat` is column-major (column c, candidate i at c*n+i); mode
/// harmonic|arithmetic|zscore; clamp read only by zscore. The SAME wrapper
/// exists on the controller wheel: the combine is results-determining logic
/// shared by both substrates, and the Python calculators keep only the
/// domain mapping (Metrics → columns). Added 19/08/2026 for the IDS Z_RANK
/// ablation vs HARMONIC_RANK.
#[pyfunction]
#[pyo3(signature = (values_flat, num_candidates, weights, higher_is_better, mode, clamp, scale_floors=None))]
pub(crate) fn fitness_combine(
	values_flat: Vec<f64>,
	num_candidates: usize,
	weights: Vec<f64>,
	higher_is_better: Vec<bool>,
	mode: &str,
	clamp: f64,
	scale_floors: Option<Vec<f64>>,
) -> PyResult<Vec<f64>>
{
	ram_core::fitness::combine_flat(
		&values_flat, num_candidates, &weights, &higher_is_better, mode, clamp,
		scale_floors.as_deref())
		.map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Desirability combine — worker surface, ABI 8 (26/08/2026; Luiz's
/// aggregation redesign, docs/DESIRABILITY_FITNESS_SHAPES.md). One continuous
/// multiplicative utility; score = SUM w_c * h_c = weighted half-lives of
/// desirability lost, lower = better, ABSOLUTE (not pool-relative). Same
/// ram_core function the controller wheel exports (ABI 25 there) — the IDS
/// desir A/B consumes it via FitnessCalculatorHarmonicRank. shapes[c] in
/// {"power" (higher-better fraction), "exp" (lower-better cost)};
/// half_anchors[c] is where u = 0.5. Additive; fitness_combine untouched.
#[pyfunction]
pub(crate) fn desirability_fitness_combine(
	values_flat: Vec<f64>,
	num_candidates: usize,
	weights: Vec<f64>,
	shapes: Vec<String>,
	half_anchors: Vec<f64>,
) -> PyResult<Vec<f64>>
{
	let shape_refs: Vec<&str> = shapes.iter().map(String::as_str).collect();
	ram_core::fitness::desirability_combine_flat(
		&values_flat, num_candidates, &weights, &shape_refs, &half_anchors)
		.map_err(pyo3::exceptions::PyValueError::new_err)
}

/// The viability gate with UPPER bounds only (ram_core::fitness::gated_bounds_combine_flat) —
/// worker surface, ABI 33 (IDS-86 focused graft: the relative CV-FPR bound). `mode` picks the base
/// combine: "harmonic" | "arithmetic" | "zscore" (fitness_combine's arguments: higher_is_better,
/// clamp, scale_floors) or "desirability" (desirability_fitness_combine's: shapes, half_anchors).
/// `bounds[b]` = (per-candidate values, bound). Deb's rules: feasible always beats infeasible,
/// the base combine runs over the feasible subset only. Lower = better.
#[pyfunction]
#[pyo3(signature = (values_flat, num_candidates, weights, mode, bounds, higher_is_better=None, clamp=0.0,
                    scale_floors=None, shapes=None, half_anchors=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fitness_gated_bounds_combine(
	values_flat: Vec<f64>,
	num_candidates: usize,
	weights: Vec<f64>,
	mode: &str,
	bounds: Vec<(Vec<f64>, f64)>,
	higher_is_better: Option<Vec<bool>>,
	clamp: f64,
	scale_floors: Option<Vec<f64>>,
	shapes: Option<Vec<String>>,
	half_anchors: Option<Vec<f64>>,
) -> PyResult<Vec<f64>>
{
	let verr = |e: String| pyo3::exceptions::PyValueError::new_err(e);
	let extra: Vec<ram_core::fitness::GateUpperBound> =
		bounds.iter().map(|(v, m)| ram_core::fitness::GateUpperBound { values: v, max: *m, name: "upper" }).collect();
	let cols = weights.len();
	if mode == "desirability"
	{
		let (shapes, anchors) = shapes.zip(half_anchors).ok_or_else(|| verr("desirability needs shapes and half_anchors".to_string()))?;
		let refs: Vec<&str> = shapes.iter().map(String::as_str).collect();
		let base = |v: &[f64], n: usize| ram_core::fitness::desirability_combine_flat(v, n, &weights, &refs, &anchors);
		return ram_core::fitness::gated_bounds_combine_flat(&values_flat, num_candidates, cols, &extra, base).map_err(verr);
	}
	let hib = higher_is_better.ok_or_else(|| verr(format!("mode {mode:?} needs higher_is_better")))?;
	let floors = scale_floors.as_deref();
	let base = |v: &[f64], n: usize| ram_core::fitness::combine_flat(v, n, &weights, &hib, mode, clamp, floors);
	ram_core::fitness::gated_bounds_combine_flat(&values_flat, num_candidates, cols, &extra, base).map_err(verr)
}

/// The parsimony rule (ram_core::fitness::parsimony_select) — worker surface, ABI 33 (IDS-86
/// focused graft, design §3.8). `per_fold_scores` is candidate-major (c * num_folds + j); scores
/// lower = better; `order` the parsimony order; mode "one_se" | "one_sd" | "argmax". Returns the
/// picked candidate index.
#[pyfunction]
pub(crate) fn fitness_parsimony_select(
	mean_scores: Vec<f64>,
	per_fold_scores: Vec<f64>,
	num_folds: usize,
	feasible: Vec<bool>,
	order: Vec<usize>,
	mode: &str,
) -> PyResult<usize>
{
	let verr = |e: String| pyo3::exceptions::PyValueError::new_err(e);
	let mode = ram_core::fitness::ParsimonyMode::parse(mode).map_err(verr)?;
	ram_core::fitness::parsimony_select(&mean_scores, &per_fold_scores, num_folds, &feasible, &order, mode).map_err(verr)
}

/// Get number of CPU cores available for rayon
#[pyfunction]
pub(crate) fn cpu_cores() -> usize
{
	rayon::current_num_threads()
}

/// Evaluate cascade with all RAMs, optimizing one at a time
/// base_connectivities: [n2_conn, n3_conn, n4_conn, n5_conn, n6_conn]
/// candidates: candidate connectivities for the RAM at target_ram_idx
/// target_ram_idx: 0=n2, 1=n3, 2=n4, 3=n5, 4=n6
/// Find threshold maximizing weighted fitness (F1, FPR, Acc, CE weights).
/// Returns (threshold, f1, fpr, acc, fitness).
#[pyfunction]
pub(crate) fn find_optimal_threshold_fitness_py(
	scores: Vec<f64>,
	labels: Vec<i64>,
	w_ce: f32,
	w_f1: f32,
	w_fpr: f32,
	w_acc: f32,
) -> PyResult<(f64, f64, f64, f64, f64)>
{
	Ok(adaptive::find_optimal_threshold_fitness(
		&scores, &labels, w_ce, w_f1, w_fpr, w_acc,
	))
}

/// Fit Platt scaling. Returns (threshold, a, b).
#[pyfunction]
pub(crate) fn fit_platt_scaling_py(scores: Vec<f64>, labels: Vec<i64>)
	-> PyResult<(f64, f64, f64)>
{
	Ok(adaptive::fit_platt_scaling(&scores, &labels))
}

/// Fit Beta calibration. Returns (threshold, a, b, c).
#[pyfunction]
pub(crate) fn fit_beta_calibration_py(
	scores: Vec<f64>,
	labels: Vec<i64>,
) -> PyResult<(f64, f64, f64, f64)>
{
	Ok(adaptive::fit_beta_calibration(&scores, &labels))
}

/// Fit empirical threshold. Returns (threshold, n_bins).
#[pyfunction]
pub(crate) fn fit_empirical_threshold_py(
	scores: Vec<f64>,
	labels: Vec<i64>,
) -> PyResult<(f64, usize)>
{
	Ok(adaptive::fit_empirical_threshold(&scores, &labels))
}

/// Compute (CE, accuracy, F1-macro, FPR) for a single-cluster binary classifier
/// from raw scores at a given threshold. CE is binary cross-entropy
/// (threshold-independent); accuracy/F1/FPR depend on `threshold`.
/// `normal_class` is 0 by default, set to 1 when flip_labels is active.
#[pyfunction]
#[pyo3(signature = (scores, labels, threshold, normal_class=0))]
pub(crate) fn compute_binary_metrics_at_threshold_py(
	scores: Vec<f64>,
	labels: Vec<i64>,
	threshold: f64,
	normal_class: usize,
) -> PyResult<(f64, f64, f64, f64)>
{
	Ok(adaptive::compute_binary_metrics_at_threshold(
		&scores,
		&labels,
		threshold,
		normal_class,
	))
}

/// Sweep scores for the F1-macro-optimal threshold (binary classification).
/// Returns (threshold, f1_macro, fpr).
#[pyfunction]
pub(crate) fn find_optimal_threshold_f1_py(
	scores: Vec<f64>,
	labels: Vec<i64>,
) -> PyResult<(f64, f64, f64)>
{
	Ok(adaptive::find_optimal_threshold_f1(&scores, &labels))
}
