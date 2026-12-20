//! IDSCache wrapper.
//!
//! Split out of lib.rs (D3, 11/06/2026).

use crate::*;

/// Flat Python tuple form of one multiclass decode-mode result:
/// (mode_name, tau, ce, acc, macro_f1, weighted_f1, benign_fpr,
///  confusion, precision, recall, f1, support).
pub(crate) type MulticlassModeTuple = (
	String,
	f64,
	f64,
	f64,
	f64,
	f64,
	f64,
	Vec<u64>,
	Vec<f64>,
	Vec<f64>,
	Vec<f64>,
	Vec<u64>,
);

/// Convert `MulticlassModeResult`s into the flat tuple form shared by
/// `IDSCacheWrapper.evaluate_multiclass_at_thresholds` (in-memory) and
/// `multiclass_modes_from_scores` (streaming).
pub(crate) fn multiclass_modes_to_py(
	modes: Vec<multiclass_metrics::MulticlassModeResult>,
) -> Vec<MulticlassModeTuple>
{
	modes
		.into_iter()
		.map(|m| {
			(
				m.mode,
				m.tau,
				m.metrics.ce,
				m.metrics.accuracy,
				m.metrics.macro_f1,
				m.metrics.weighted_f1,
				m.metrics.benign_fpr,
				m.metrics.confusion,
				m.metrics.precision,
				m.metrics.recall,
				m.metrics.f1,
				m.metrics.support,
			)
		})
		.collect()
}

// =============================================================================
// IDSCache Python Wrapper
// =============================================================================

/// Python wrapper for IDS (Intrusion Detection System) cache.
///
/// Holds pre-encoded binary features for classification tasks.
/// Parallel to TokenCacheWrapper but for tabular binary data.
#[pyclass]
pub(crate) struct IDSCacheWrapper
{
	pub(crate) inner: ids_cache::IDSCache,
}

#[pymethods]
impl IDSCacheWrapper
{
	/// Create a new IDS cache with stratified partitioning.
	///
	/// NOTE: This constructor takes `Vec<bool>` which requires a Python list.
	/// For large datasets (e.g. 46M examples × 1000+ input bits), Python list
	/// materialization explodes memory to ~8 bytes per element (pointer size)
	/// totalling hundreds of gigabytes. Prefer `new_from_numpy` for those cases.
	#[new]
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (train_features, train_labels, eval_features, eval_labels, num_classes, total_features, num_parts, num_negatives, seed, balance_classes=false, single_cluster=false, undersample_majority=false, class_weight_multiplier=1.0, val_features=None, val_labels=None))]
	fn new(
		train_features: Vec<bool>,
		train_labels: Vec<i64>,
		eval_features: Vec<bool>,
		eval_labels: Vec<i64>,
		num_classes: usize,
		total_features: usize,
		num_parts: usize,
		num_negatives: usize,
		seed: u64,
		balance_classes: bool,
		single_cluster: bool,
		undersample_majority: bool,
		class_weight_multiplier: f32,
		val_features: Option<Vec<bool>>,
		val_labels: Option<Vec<i64>>,
	) -> Self
	{
		// Pack Python-list bools into PackedBits. This constructor is the
		// small-data backwards-compat path (tests, demos); large datasets
		// should use new_from_numpy with np.packbits.
		let train_packed =
			ram_core::packed_bits::PackedBits::from_bool_slice(&train_features, total_features);
		let eval_packed =
			ram_core::packed_bits::PackedBits::from_bool_slice(&eval_features, total_features);
		// Protocol v2: optional val partition, packed like the eval set.
		let val_packed = val_features
			.map(|vf| ram_core::packed_bits::PackedBits::from_bool_slice(&vf, total_features));
		Self {
			inner: ids_cache::IDSCache::new(
				train_packed,
				train_labels,
				eval_packed,
				eval_labels,
				val_packed,
				val_labels,
				num_classes,
				total_features,
				num_parts,
				num_negatives,
				seed,
				balance_classes,
				single_cluster,
				undersample_majority,
				class_weight_multiplier,
			),
		}
	}

	/// Create a new IDS cache from bit-packed numpy arrays (Phase 2 packed boundary).
	///
	/// `train_features` / `eval_features` are uint8 arrays produced by
	/// `np.packbits(bool_matrix, axis=1, bitorder='little')`. Each row of the
	/// logical bool matrix is stored as `ceil(total_features/8)` bytes,
	/// LSB-first within each byte.
	///
	/// For a 46M × 96-bit CIC-IoT-2023 training set this is ~552 MB (was ~4.4 GB
	/// as Vec<bool>, or ~35 GB as a Python list). No bool materialization
	/// happens on the Rust side.
	///
	/// Args:
	///   train_features: numpy uint8 array, packed bytes (np.packbits output).
	///                   Shape: (num_train * bytes_per_row,) where
	///                   bytes_per_row = ceil(total_features / 8).
	///   eval_features:  numpy uint8 array, same packed layout.
	///   total_features: logical bit-width per row (used for stride math).
	///   All other args match `new()`.
	#[staticmethod]
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (train_features, train_labels, eval_features, eval_labels, num_classes, total_features, num_parts, num_negatives, seed, balance_classes=false, single_cluster=false, undersample_majority=false, class_weight_multiplier=1.0, val_features=None, val_labels=None))]
	fn new_from_numpy<'py>(
		train_features: PyReadonlyArray1<'py, u8>,
		train_labels: Vec<i64>,
		eval_features: PyReadonlyArray1<'py, u8>,
		eval_labels: Vec<i64>,
		num_classes: usize,
		total_features: usize,
		num_parts: usize,
		num_negatives: usize,
		seed: u64,
		balance_classes: bool,
		single_cluster: bool,
		undersample_majority: bool,
		class_weight_multiplier: f32,
		val_features: Option<PyReadonlyArray1<'py, u8>>,
		val_labels: Option<Vec<i64>>,
	) -> PyResult<Self>
	{
		// Zero-copy views into the numpy packed-byte arrays.
		let train_slice = train_features.as_slice().map_err(|e| {
			PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
				"train_features array not contiguous: {}",
				e
			))
		})?;
		let eval_slice = eval_features.as_slice().map_err(|e| {
			PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
				"eval_features array not contiguous: {}",
				e
			))
		})?;

		// Interpret incoming uint8 as packed bytes (np.packbits output).
		let train_packed =
			ram_core::packed_bits::PackedBits::from_packed_slice(train_slice, total_features);
		let eval_packed =
			ram_core::packed_bits::PackedBits::from_packed_slice(eval_slice, total_features);

		// Protocol v2: optional val partition, same packed-byte layout as eval.
		let val_packed = match &val_features
		{
			Some(vf) =>
			{
				let val_slice = vf.as_slice().map_err(|e| {
					PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
						"val_features array not contiguous: {}",
						e
					))
				})?;
				Some(ram_core::packed_bits::PackedBits::from_packed_slice(
					val_slice,
					total_features,
				))
			}
			None => None,
		};

		Ok(Self {
			inner: ids_cache::IDSCache::new(
				train_packed,
				train_labels,
				eval_packed,
				eval_labels,
				val_packed,
				val_labels,
				num_classes,
				total_features,
				num_parts,
				num_negatives,
				seed,
				balance_classes,
				single_cluster,
				undersample_majority,
				class_weight_multiplier,
			),
		})
	}

	/// Get the next train subset index (advances rotator).
	fn next_train_idx(&mut self) -> usize
	{
		self.inner.next_train_idx()
	}

	/// Reset rotators with optional new seed.
	#[pyo3(signature = (seed=None))]
	fn reset(&mut self, seed: Option<u64>)
	{
		self.inner.reset(seed);
	}

	/// IDS-76 fold rotation (`ids_fold_rotation`, worker ABI 30): hold the
	/// K-fold partition of GA generation `generation` (0 = the partition built
	/// at construction; later generations are re-drawn from the flow seed +
	/// generation). Returns True when the held partition changed. Only the
	/// rotation path calls it: a flow without the flag never does.
	fn set_fold_generation(&mut self, generation: u64) -> bool
	{
		self.inner.set_fold_generation(generation)
	}

	/// Get number of train subsets.
	fn num_train_subsets(&self) -> usize
	{
		self.inner.num_train_subsets()
	}

	/// Get number of classes.
	fn num_classes(&self) -> usize
	{
		self.inner.num_classes()
	}

	/// Absolute desirability CE half-anchor for this cache's task.
	///
	/// Takes NO argument on purpose. The calibration (ram_core
	/// NORMALIZED_CE_ANCHOR) is a constant of the fitness definition, and the
	/// scale comes from this cache's own train labels and class count — so a
	/// binary and a 10-class arm each get the right anchor with nothing for a
	/// caller to select, and no cohort can be run on another task's ruler.
	fn desirability_ce_anchor(&self) -> PyResult<f64>
	{
		self.inner
			.desirability_ce_anchor()
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// H(p) in nats over the full train partition (the reference scale).
	fn base_rate_entropy(&self) -> PyResult<f64>
	{
		self.inner
			.base_rate_entropy()
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Get total features (input bits).
	fn total_features(&self) -> usize
	{
		self.inner.total_features()
	}

	/// Set which class is "normal" for FPR computation.
	/// Call with 1 when flip_labels is active so FPR measures false alarms
	/// on the original benign class (which is class 1 after flipping).
	fn set_normal_class(&mut self, normal_class: usize)
	{
		self.inner.normal_class = normal_class;
	}

	/// Set fitness weights for threshold optimization.
	/// When set, threshold sweep maximizes fitness instead of F1.
	fn set_fitness_weights(&mut self, w_ce: f32, w_f1: f32, w_fpr: f32, w_acc: f32)
	{
		self.inner.fitness_weights = Some((w_ce, w_f1, w_fpr, w_acc));
	}

	/// Set the memory-cell semantics (TERNARY/QUAD_BINARY/QUAD_WEIGHTED/BINARY/
	/// QSR/PLN) for BOTH train and score, plus the QSR/PLN per-run coin seed.
	/// Must be called after construction — before this the IDS cache defaulted
	/// to QUAD_WEIGHTED regardless of the flow's memory_mode param. run_seed is
	/// ignored by the deterministic modes.
	fn set_memory_mode(&mut self, memory_mode: u8, run_seed: u64)
	{
		self.inner.memory_mode = memory_mode;
		self.inner.run_seed = run_seed;
	}

	/// Coverage-aware scoring (28/08/2026, docs/COVERAGE_AWARE_SCORER_SPEC.md).
	///
	/// A SPARSE lookup miss means the class never addressed that cell — no
	/// evidence, not weak evidence. By default a miss is credited with the
	/// mode's "empty" cell, which in QUAD is WEAK_FALSE = 0.25, while a class
	/// that LEARNED to reject the row commits to FALSE = 0.0. Ignorance
	/// therefore outranks knowledge and the emptiest class wins a raw argmax by
	/// abstention. With this ON a miss scores 0.0 in every mode and the score
	/// becomes sum(w over HITS) / n_c.
	///
	/// Affects BOTH the GA fitness path and the final decode. Dense groups
	/// (bits <= 12) are unaffected by construction — they read the real cell and
	/// cannot distinguish ignorance from a learned tie. OFF is bit-exact.
	fn set_coverage_aware(&mut self, coverage_aware: bool)
	{
		self.inner.coverage_aware = coverage_aware;
	}

	/// Training write rule (16/10/2026, worker ABI 19): "lattice" (default —
	/// BINARY one-shot Set, TERNARY/PLN TRUE-wins lattice; bit-exact today) or
	/// "vote" (MAJORITY VOTE: a signed ±class-weight tally per (neuron,
	/// address), committed by sign; tie → the mode's untrained cell). Applies
	/// to every train path of this cache (GA fitness AND the final decode, CPU
	/// and Metal). The 4-state family (QUAD_*/QSR) already tallies through
	/// its OI counters, so "vote" on those modes is REJECTED (ValueError)
	/// rather than silently ignored. Call after set_memory_mode.
	///
	/// `vote_share` (IDS-56, worker ABI 28): the min-share θ of the vote —
	/// own-class visits weigh (1−θ), other visits θ; θ ∈ (0, 0.5] on a 1/100
	/// grid. None = 0.5 = the plain vote (bit-identical to ABI 27). Only valid
	/// with "vote" (ValueError otherwise).
	#[pyo3(signature = (write_rule, vote_share=None))]
	fn set_write_rule(&mut self, write_rule: &str, vote_share: Option<f64>) -> PyResult<()>
	{
		let vote = parse_write_rule(write_rule, vote_share)?;
		if vote.is_some()
			&& !ram_core::cell_mode::WriteRule::resolve(self.inner.memory_mode, vote).is_vote()
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"write_rule=\"vote\" applies to BINARY/TERNARY/PLN only; memory_mode {} trains \
				 through the 4-state nudge (call set_memory_mode first)",
				self.inner.memory_mode
			)));
		}
		self.inner.write_vote = vote;
		Ok(())
	}

	/// Two-cluster binary GA-fitness F1 (16/10/2026, worker ABI 20): "macro"
	/// (default — the 2-class macro F1, bit-exact) or "attack" (the attack
	/// class's F1). Selects the F1 every K = 2 SEARCH evaluation of this cache
	/// reports (GA fitness and the patience tracker); validation decode modes
	/// are unaffected. "attack" on a single-cluster or multiclass cache raises
	/// ValueError.
	fn set_two_cluster_fitness_f1(&mut self, fitness_f1: &str) -> PyResult<()>
	{
		self.inner.fitness_attack_f1 =
			parse_two_cluster_fitness_f1(fitness_f1, self.inner.num_classes(), self.inner.num_genome_clusters())?;
		Ok(())
	}

	/// Search-time threshold calibration subsample (02/11/2026, worker ABI 24;
	/// flow param `ids_calib_sample`). The single-cluster k-fold / train-subset
	/// fitness calibrates each genome x fold threshold on min(sample, rows)
	/// FIXED stratified train rows (keyed on `seed` + the fold) instead of
	/// every row. 0 = every row (default, bit-identical). `strata` (int64, one
	/// per train row, e.g. the attack category of a binary flow) refines the
	/// stratification beyond the target. Validation calls (full_hybrid,
	/// thresholds, scores) are unaffected. A non-zero sample on a multi-cluster
	/// cache raises ValueError (it would do nothing).
	#[pyo3(signature = (sample, seed, strata=None))]
	fn set_calib_sample(
		&mut self,
		sample: usize,
		seed: u64,
		strata: Option<PyReadonlyArray1<'_, i64>>,
	) -> PyResult<()>
	{
		if sample > 0 && self.inner.num_genome_clusters() != 1
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"calib sample {} applies to single-cluster caches only (this cache has {} clusters)",
				sample,
				self.inner.num_genome_clusters()
			)));
		}
		let strata: Option<Vec<i64>> = match strata
		{
			Some(a) => Some(a.as_slice().map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?.to_vec()),
			None => None,
		};
		self.inner.set_calib_sample(sample, seed, strata).map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// The configured search-time calibration sample (0 = full set).
	fn calib_sample(&self) -> usize
	{
		self.inner.calib_sample()
	}

	/// Search threshold rule of the binary K-fold fitness (IDS-98 fix 2, flow param
	/// `ids_search_threshold`; single-cluster worker ABI 37, binary two-cluster ABI 38).
	/// "train_calib" (default, bit-identical to ABI 36/37): single-cluster, each genome x fold
	/// threshold is swept on the K-1 train folds (fitness-weighted when set_fitness_weights was
	/// called); two-cluster, the argmax of the two memories (benign-margin tau = 0).
	/// "heldout_f1opt": single-cluster, the F1-optimal threshold (F1 only, never the weighted
	/// sweep) on that fold's held-out scores, ce / acc / f1 / fpr all computed there;
	/// two-cluster, tau = the margin_val_cal rule (find_optimal_margin_tau, 2-class macro F1)
	/// on that fold's held-out benign margins, acc / f1 (macro | attack per
	/// set_two_cluster_fitness_f1) / fpr at tau, CE unchanged (tau-free), and the row's
	/// threshold slot carries tau. Covers every K-fold fitness call (evaluate_genomes_kfold_*,
	/// search_offspring, search_neighbors with train_folds; uncached and through the neuron
	/// vote cache alike). Validation / test calls (full_hybrid, thresholds, scores) are
	/// unaffected. ValueError on an unknown value or on a K >= 3 multi-class cache; the
	/// non-K-fold search calls (evaluate_genomes_hybrid, search_neighbors without train_folds)
	/// raise ValueError while "heldout_f1opt" is set. The genesis fitness
	/// (evaluate_genomes_kfold_adaptive, ABI 39) is a K-fold call and follows the rule.
	fn set_search_threshold(&mut self, rule: &str) -> PyResult<()>
	{
		let rule = crate::adaptive::SearchThreshold::parse(rule).map_err(pyo3::exceptions::PyValueError::new_err)?;
		self.inner.set_search_threshold(rule).map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// The configured search threshold rule ("train_calib" | "heldout_f1opt").
	fn search_threshold(&self) -> &'static str
	{
		self.inner.search_threshold().name()
	}

	/// K-fold neuron vote cache (29/11/2026, worker ABI 31; flow params
	/// `ids_neuron_cache` + `ids_neuron_cache_gb`). ON: every K-fold fitness
	/// call of this cache (evaluate_genomes_kfold_hybrid / _kfold_mean_hybrid,
	/// search_offspring, search_neighbors with train_folds) trains only the
	/// (neuron, ordinal, fold) slots no earlier call trained and scores each
	/// genome from cached per-row bits — bit-identical results. `max_gb` caps
	/// the cached bits (least-recently-used entries are dropped past it).
	/// OFF (the default; `enabled=False` also drops the entries) is today's
	/// path. Turning it ON outside the proven scope raises ValueError (BINARY
	/// + ids_write_rule="vote" + 2+ clusters, no coverage-aware scoring, no
	/// fold rotation): call it after set_memory_mode / set_write_rule /
	/// set_coverage_aware. Out-of-scope CALLS (rate >= 1, mixed or dense bit
	/// widths, receptive fields) raise too — never a silent uncached run.
	#[pyo3(signature = (enabled, max_gb=4.0))]
	fn set_neuron_cache(&mut self, enabled: bool, max_gb: f64) -> PyResult<()>
	{
		if enabled && !(max_gb.is_finite() && max_gb > 0.0)
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"ids_neuron_cache_gb={max_gb} must be a positive number of GB"
			)));
		}
		let cap = enabled.then(|| (max_gb * 1e9) as usize);
		self.inner.set_neuron_cache(cap).map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// The neuron vote cache's counters, None when it is off: (calls,
	/// genomes_scored, genomes_trained, hits, misses, neurons_trained,
	/// evictions, invalidations, entries, bytes).
	fn neuron_cache_stats(&self) -> Option<(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64)>
	{
		self.inner.neuron_cache_stats().map(|s| {
			(
				s.calls,
				s.genomes_scored,
				s.genomes_trained,
				s.hits,
				s.misses,
				s.neurons_trained,
				s.evictions,
				s.invalidations,
				s.entries,
				s.bytes,
			)
		})
	}

	/// Cost-aware reward-write refinement (WNN-15 b, worker ABI 36; flow params `ids_rw_*`).
	/// ON (`cost` = the K x K row-major cost matrix, row = true class, column = predicted; K = 2
	/// on a single-cluster cache): every genome this cache trains (K-fold fitness, train
	/// subsets, full train -> test / val scoring, exports) gets `iterations` rounds of the
	/// ram_core::learn reward-write rule over its OWN train rows after the supervised write
	/// (reward = -cost[true][decision]; `n_pairs` twin episodes of `rows_per_episode` rows each,
	/// exploration `eps`, commit hysteresis `kappa`, vote weight `w_scale`/`w_max`, D8
	/// `write_cap`, counter-RNG `seed`). OFF (`cost=None`, the default never calls this) is
	/// today's path, bit for bit. QUAD_WEIGHTED / BINARY only; refused with the neuron vote
	/// cache; call it after set_memory_mode. Invalid configurations raise ValueError.
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (cost, iterations, n_pairs, rows_per_episode, eps, kappa, w_scale, w_max, write_cap, seed))]
	fn set_reward_refine(
		&mut self,
		cost: Option<Vec<f64>>,
		iterations: u32,
		n_pairs: usize,
		rows_per_episode: usize,
		eps: f32,
		kappa: i64,
		w_scale: f64,
		w_max: u32,
		write_cap: f64,
		seed: u64,
	) -> PyResult<()>
	{
		let refine = cost.map(|cost| crate::ids_learn::IdsRewardRefine {
			cost,
			iterations,
			n_pairs,
			rows_per_episode,
			eps,
			kappa,
			w_scale,
			w_max,
			write_cap,
			seed,
		});
		self.inner.set_reward_refine(refine).map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// The refinement this cache runs, None when off: (cost, iterations, n_pairs,
	/// rows_per_episode, eps, kappa, w_scale, w_max, write_cap, seed).
	#[allow(clippy::type_complexity)]
	fn reward_refine(&self) -> Option<(Vec<f64>, u32, usize, usize, f32, i64, f64, u32, f64, u64)>
	{
		self.inner.reward_refine().map(|r| {
			(r.cost.clone(), r.iterations, r.n_pairs, r.rows_per_episode, r.eps, r.kappa, r.w_scale, r.w_max, r.write_cap, r.seed)
		})
	}

	/// Evaluate genomes using hybrid CPU+GPU with a specific train subset.
	#[allow(clippy::too_many_arguments)]
	fn evaluate_genomes_hybrid(
		&self,
		py: Python<'_>,
		genomes_bits_flat: Vec<usize>,
		genomes_neurons_flat: Vec<usize>,
		genomes_connections_flat: Vec<i64>,
		num_genomes: usize,
		train_subset_idx: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<Vec<(f64, f64, f64, f64, f64, u32)>>
	{
		self.inner.require_train_calib_search("evaluate_genomes_hybrid").map_err(pyo3::exceptions::PyValueError::new_err)?;
		validate_flat_genomes_py(
			&genomes_bits_flat,
			&genomes_neurons_flat,
			&genomes_connections_flat,
			num_genomes,
			self.inner.num_genome_clusters(),
		)?;
		py.allow_threads(|| {
			Ok(ids_cache::evaluate_genomes_ids_cached_hybrid(
				&self.inner,
				&genomes_bits_flat,
				&genomes_neurons_flat,
				&genomes_connections_flat,
				num_genomes,
				train_subset_idx,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			))
		})
	}

	/// Evaluate genomes using full data with hybrid CPU+GPU.
	#[pyo3(signature = (genomes_bits_flat, genomes_neurons_flat, genomes_connections_flat, num_genomes, empty_value, neuron_sample_rate, rng_seed, override_threshold=None))]
	fn evaluate_genomes_full_hybrid(
		&self,
		py: Python<'_>,
		genomes_bits_flat: Vec<usize>,
		genomes_neurons_flat: Vec<usize>,
		genomes_connections_flat: Vec<i64>,
		num_genomes: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		override_threshold: Option<f64>,
	) -> PyResult<Vec<(f64, f64, f64, f64, f64, u32)>>
	{
		validate_flat_genomes_py(
			&genomes_bits_flat,
			&genomes_neurons_flat,
			&genomes_connections_flat,
			num_genomes,
			self.inner.num_genome_clusters(),
		)?;
		py.allow_threads(|| {
			Ok(ids_cache::evaluate_genomes_ids_cached_full_hybrid(
				&self.inner,
				&genomes_bits_flat,
				&genomes_neurons_flat,
				&genomes_connections_flat,
				num_genomes,
				empty_value,
				neuron_sample_rate,
				rng_seed,
				override_threshold,
			))
		})
	}

	/// Evaluate genomes using K-fold cross-validation with hybrid CPU+GPU.
	///
	/// Merges all subsets except `held_out_fold` for training, uses the
	/// held-out fold as the eval set. Rotates the held-out fold each
	/// generation for more robust F1/FPR estimates.
	#[allow(clippy::too_many_arguments)]
	fn evaluate_genomes_kfold_hybrid(
		&self,
		py: Python<'_>,
		genomes_bits_flat: Vec<usize>,
		genomes_neurons_flat: Vec<usize>,
		genomes_connections_flat: Vec<i64>,
		num_genomes: usize,
		held_out_fold: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<Vec<(f64, f64, f64, f64, f64, u32)>>
	{
		validate_flat_genomes_py(
			&genomes_bits_flat,
			&genomes_neurons_flat,
			&genomes_connections_flat,
			num_genomes,
			self.inner.num_genome_clusters(),
		)?;
		self.neuron_cache_guard(&genomes_bits_flat, &genomes_neurons_flat, &genomes_connections_flat, num_genomes, neuron_sample_rate, false)?;
		py.allow_threads(|| {
			ids_cache::try_evaluate_genomes_ids_kfold_hybrid(
				&self.inner,
				&genomes_bits_flat,
				&genomes_neurons_flat,
				&genomes_connections_flat,
				num_genomes,
				held_out_fold,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			)
		})
		.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// The K-fold CV mean over `folds` (`ids_cache::evaluate_genomes_ids_kfold_
	/// mean_hybrid`): per-genome (ce, acc, f1, fpr, threshold) averaged over the
	/// folds, eval_time_ms summed. IDSEvaluator.evaluate_batch's multi-fold
	/// path and the strict GA offspring/immigrant scoring (worker ABI 20).
	#[allow(clippy::too_many_arguments)]
	fn evaluate_genomes_kfold_mean_hybrid(
		&self,
		py: Python<'_>,
		genomes_bits_flat: Vec<usize>,
		genomes_neurons_flat: Vec<usize>,
		genomes_connections_flat: Vec<i64>,
		num_genomes: usize,
		folds: Vec<usize>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<Vec<(f64, f64, f64, f64, f64, u32)>>
	{
		validate_flat_genomes_py(
			&genomes_bits_flat,
			&genomes_neurons_flat,
			&genomes_connections_flat,
			num_genomes,
			self.inner.num_genome_clusters(),
		)?;
		validate_folds(&folds, self.inner.num_parts())?;
		self.neuron_cache_guard(&genomes_bits_flat, &genomes_neurons_flat, &genomes_connections_flat, num_genomes, neuron_sample_rate, false)?;
		py.allow_threads(|| {
			ids_cache::try_evaluate_genomes_ids_kfold_mean_hybrid(
				&self.inner,
				&genomes_bits_flat,
				&genomes_neurons_flat,
				&genomes_connections_flat,
				num_genomes,
				&folds,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			)
		})
		.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Full-train row indices (into the uploaded train matrix, i.e. the dataset's X_train rows)
	/// of K-fold part `fold`, in fold order — the partition `evaluate_genomes_kfold_*` trains and
	/// scores on (worker ABI 33; the IDS focused graft derives each fold's bit pools from the
	/// OTHER folds' rows only). Refused while `ids_fold_rotation` holds a rotated partition.
	fn train_fold_rows(&self, fold: usize) -> PyResult<Vec<u32>>
	{
		if fold >= self.inner.num_parts()
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"fold {fold} >= num_parts {}", self.inner.num_parts()
			)));
		}
		if self.inner.fold_rotated()
		{
			return Err(pyo3::exceptions::PyValueError::new_err("train_fold_rows: the partition is rotated (ids_fold_rotation)"));
		}
		Ok(self.inner.fold_rows(fold).to_vec())
	}

	/// The K-fold CV mean with a DIFFERENT genome set per fold (IDS focused graft, worker ABI 33;
	/// `ids_cache::try_evaluate_genomes_ids_kfold_per_fold_mean_hybrid`). The flats hold
	/// `len(folds) × num_genomes` genomes, FOLD-MAJOR: genome g of fold `folds[j]` is at index
	/// `j × num_genomes + g`. Fold j's set is trained on the other folds and scored on `folds[j]`.
	/// Returns (per-genome mean tuples, per-fold tuples in `folds` order). With the same set in
	/// every fold the mean is `evaluate_genomes_kfold_mean_hybrid` bit for bit.
	#[allow(clippy::too_many_arguments)]
	fn evaluate_genomes_kfold_per_fold_mean_hybrid(
		&self,
		py: Python<'_>,
		genomes_bits_flat: Vec<usize>,
		genomes_neurons_flat: Vec<usize>,
		genomes_connections_flat: Vec<i64>,
		num_genomes: usize,
		folds: Vec<usize>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<ids_cache::PerFoldMean>
	{
		let clusters = self.inner.num_genome_clusters();
		validate_folds(&folds, self.inner.num_parts())?;
		let total = folds.len() * num_genomes;
		validate_flat_genomes_py(&genomes_bits_flat, &genomes_neurons_flat, &genomes_connections_flat, total, clusters)?;
		self.neuron_cache_guard(&genomes_bits_flat, &genomes_neurons_flat, &genomes_connections_flat, total, neuron_sample_rate, false)?;
		py.allow_threads(|| {
			let per_fold = ids_cache::split_fold_major(
				&genomes_bits_flat,
				&genomes_neurons_flat,
				&genomes_connections_flat,
				folds.len(),
				num_genomes * clusters,
			);
			ids_cache::try_evaluate_genomes_ids_kfold_per_fold_mean_hybrid(
				&self.inner,
				&per_fold,
				num_genomes,
				&folds,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			)
		})
		.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Genesis (synaptogenesis / neurogenesis / axonogenesis) fitness by K-fold cross-validation
	/// on the TRAIN partition (IDS-100, worker ABI 39; replaces evaluate_genomes_hybrid_adaptive,
	/// which trained one train subset and scored the TEST partition). For every fold in `folds`
	/// each genome is adapted on the other folds, trained on them and scored on the held-out fold
	/// by the shared K-fold scorer (ids_search_threshold and the binary two-cluster tau apply as
	/// in grid / GA); the per-fold rows are averaged. The returned architecture is the genome
	/// adapted on the FULL train partition. No val or test row is read.
	///
	/// Returns ((ce, acc, f1, fpr, threshold), adapted_bits, adapted_neurons, adapted_conns,
	///          (pruned, grown, added, removed, rewired)) per genome.
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (
        genomes_bits_flat, genomes_neurons_flat, genomes_connections_flat,
        num_genomes, folds, empty_value, neuron_sample_rate, rng_seed,
        synaptogenesis_enabled, neurogenesis_enabled, axonogenesis_enabled = false,
        min_bits = 4, max_bits = 24,
        warmup_generations = 10, total_generations = 250, generation = 0,
        total_input_bits = 336, stats_sample_size = 10000, passes_per_eval = 1,
        prune_entropy_ratio = 0.3, grow_fill_utilization = 0.5, grow_error_baseline = 0.35,
        min_neurons = 3, max_neurons_per_pass = 3, max_growth_ratio = 1.5,
        cooldown_iterations = 5, stabilize_fraction = 0.25,
        axon_entropy_threshold = 0.3, axon_improvement_factor = 1.2, axon_rewire_count = 2,
        rf_bit_family = None, rf_cross = 0.2
    ))]
	fn evaluate_genomes_kfold_adaptive(
		&self,
		py: Python<'_>,
		genomes_bits_flat: Vec<usize>,
		genomes_neurons_flat: Vec<usize>,
		genomes_connections_flat: Vec<i64>,
		num_genomes: usize,
		folds: Vec<usize>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		synaptogenesis_enabled: bool,
		neurogenesis_enabled: bool,
		axonogenesis_enabled: bool,
		min_bits: usize,
		max_bits: usize,
		warmup_generations: usize,
		total_generations: usize,
		generation: usize,
		total_input_bits: usize,
		stats_sample_size: usize,
		passes_per_eval: usize,
		prune_entropy_ratio: f32,
		grow_fill_utilization: f32,
		grow_error_baseline: f32,
		min_neurons: usize,
		max_neurons_per_pass: usize,
		max_growth_ratio: f32,
		cooldown_iterations: usize,
		stabilize_fraction: f32,
		axon_entropy_threshold: f32,
		axon_improvement_factor: f32,
		axon_rewire_count: usize,
		// ABI 27 (flow param `ids_receptive_fields`): genesis output re-projected; None = off.
		rf_bit_family: Option<Vec<u8>>,
		rf_cross: f64,
	) -> PyResult<Vec<GenesisRow>>
	{
		self.inner.require_genesis_scope().map_err(pyo3::exceptions::PyValueError::new_err)?;
		validate_flat_genomes_py(
			&genomes_bits_flat,
			&genomes_neurons_flat,
			&genomes_connections_flat,
			num_genomes,
			self.inner.num_genome_clusters(),
		)?;
		validate_folds(&folds, self.inner.num_parts())?;
		let receptive_fields = receptive_fields_arg(rf_bit_family, rf_cross, self.inner.total_features())?;
		let adapt_config = adaptation::AdaptationConfig {
			synaptogenesis_enabled,
			neurogenesis_enabled,
			axonogenesis_enabled,
			min_bits,
			max_bits,
			warmup_generations,
			total_generations,
			total_input_bits,
			stats_sample_size,
			passes_per_eval,
			neuron_sample_rate,
			prune_entropy_ratio,
			grow_fill_utilization,
			grow_error_baseline,
			min_neurons,
			max_neurons_per_pass,
			max_growth_ratio,
			cooldown_iterations,
			stabilize_fraction,
			axon_entropy_threshold,
			axon_improvement_factor,
			axon_rewire_count,
			receptive_fields,
			..Default::default()
		};
		let results = py
			.allow_threads(|| {
				ids_cache::try_evaluate_genomes_ids_kfold_adaptive(
					&self.inner,
					&genomes_bits_flat,
					&genomes_neurons_flat,
					&genomes_connections_flat,
					num_genomes,
					&folds,
					empty_value,
					neuron_sample_rate,
					rng_seed,
					&adapt_config,
					generation,
				)
			})
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
		Ok(results.into_iter().map(genesis_row).collect())
	}

	/// Train a single genome on full training data and return per-example predictions.
	///
	/// Returns Vec<i64> of predicted class indices for each eval example.
	/// Used by the bitwise ECOC classifier for per-bit predictions.
	fn predict_examples(
		&self,
		py: Python<'_>,
		bits_flat: Vec<usize>,
		neurons_flat: Vec<usize>,
		connections_flat: Vec<i64>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<Vec<i64>>
	{
		py.allow_threads(|| {
			Ok(ids_cache::predict_examples_ids_cached(
				&self.inner,
				&bits_flat,
				&neurons_flat,
				&connections_flat,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			))
		})
	}

	/// Train a single genome and return per-example RAW SCORES (not thresholded).
	///
	/// Returns Vec<f64> of raw scores for each eval example.
	/// Used for Platt scaling calibration.
	fn score_examples(
		&self,
		py: Python<'_>,
		bits_flat: Vec<usize>,
		neurons_flat: Vec<usize>,
		connections_flat: Vec<i64>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<Vec<f64>>
	{
		py.allow_threads(|| {
			Ok(ids_cache::score_examples_ids_cached(
				&self.inner,
				&bits_flat,
				&neurons_flat,
				&connections_flat,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			))
		})
	}

	/// Score TRAINING examples for calibration fitting.
	/// Trains on full train, returns scores for train (not eval).
	fn score_train_examples(
		&self,
		py: Python<'_>,
		bits_flat: Vec<usize>,
		neurons_flat: Vec<usize>,
		connections_flat: Vec<i64>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<Vec<f64>>
	{
		py.allow_threads(|| {
			Ok(ids_cache::score_train_examples_ids_cached(
				&self.inner,
				&bits_flat,
				&neurons_flat,
				&connections_flat,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			))
		})
	}

	/// Train a single genome ONCE and evaluate at multiple thresholds.
	///
	/// Returns a tuple (eval_scores, train_scores, val_scores, metrics, footprint)
	/// where `metrics[i] = (ce, acc, f1, fpr, resolved_threshold)` for
	/// thresholds[i] and `footprint` = (logical_neurons, physical_neurons,
	/// logical_cells, physical_cells) of the trained genome (ABI 17).
	/// `val_scores` is a list when the cache was built with a val partition
	/// (Protocol v2, `_3way` splits), None otherwise. A threshold of -1.0 is
	/// the oracle sentinel — sweeps EVAL scores for the optimal F1 threshold
	/// and uses that (unchanged; Python decides what to do with val_scores).
	///
	/// Replaces the validation-phase pattern of 7 evaluate_batch_full + 1
	/// score_examples + 1 score_train_examples (9 trainings) with a single
	/// training pass.
	fn evaluate_at_thresholds(
		&self,
		py: Python<'_>,
		bits_flat: Vec<usize>,
		neurons_flat: Vec<usize>,
		connections_flat: Vec<i64>,
		thresholds: Vec<f64>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<(
		Vec<f64>,
		Vec<f64>,
		Option<Vec<f64>>,
		Vec<(f64, f64, f64, f64, f64)>,
		FootprintTuple,
	)>
	{
		py.allow_threads(|| {
			let (eval, train, val, metrics, footprint) = ids_cache::evaluate_at_thresholds_ids_cached(
				&self.inner,
				&bits_flat,
				&neurons_flat,
				&connections_flat,
				&thresholds,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			);
			Ok((eval, train, val, metrics, footprint_to_py(footprint)))
		})
	}

	/// Train ONE genome exactly as `evaluate_at_thresholds` does and return it
	/// as deployable PHYSICAL units (IDS-37 stage 7, the FPGA export):
	/// `(index_of, representatives, member_offsets, members, units, miss_cell,
	/// cell_weight_quarters, footprint, eval_scores, val_scores)` with each unit
	/// `(cluster, bits, connections, keys, cells)` (keys ascending; dense units
	/// list all 2^bits). `cell_weight_quarters` is None for stochastic modes.
	fn export_trained(
		&self,
		py: Python<'_>,
		bits_flat: Vec<usize>,
		neurons_flat: Vec<usize>,
		connections_flat: Vec<i64>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<TrainedLayerTuple>
	{
		validate_flat_genomes_py(&bits_flat, &neurons_flat, &connections_flat, 1, self.inner.num_genome_clusters())?;
		py.allow_threads(|| {
			let layer = ids_cache::export_trained_ids_cached(
				&self.inner,
				&bits_flat,
				&neurons_flat,
				&connections_flat,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			);
			Ok(trained_layer_to_py(layer))
		})
	}

	/// READ-ONLY per-neuron export (IDS-57 arm E; additive, worker ABI 29).
	/// Trains ONE genome exactly as `evaluate_at_thresholds` / `export_trained`
	/// do and returns, for `partition` ("train" | "val" | "test"):
	///   (cells, scores, labels, neurons_per_cluster, cell_weights, packed)
	/// - `cells`  uint8 [rows, N] — each logical neuron's effective cell (genome
	///   order, cluster-major); `packed=True` → [rows, ceil(N/4)], 2 bits per
	///   neuron LSB-first (neuron j: byte j//4, shift 2*(j%4)).
	/// - `scores` float64 [rows, K] — the production scorer's score of EVERY
	///   cluster (column 0 is what evaluate_at_thresholds scores).
	/// - `labels` int64 [rows]; `cell_weights` = weight per cell code (None for
	///   QSR/PLN). mean(cell_weights[cells]) per cluster == scores, bit-exact.
	/// `rows` = indices into the partition (sample the train partition with it);
	/// refused for QSR/PLN.
	#[allow(clippy::too_many_arguments, clippy::type_complexity)]
	#[pyo3(signature = (bits_flat, neurons_flat, connections_flat, empty_value, neuron_sample_rate, rng_seed, partition, rows=None, packed=false))]
	fn export_neuron_outputs<'py>(
		&self,
		py: Python<'py>,
		bits_flat: Vec<usize>,
		neurons_flat: Vec<usize>,
		connections_flat: Vec<i64>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		partition: &str,
		rows: Option<Vec<usize>>,
		packed: bool,
	) -> PyResult<(
		Bound<'py, numpy::PyArray2<u8>>,
		Bound<'py, numpy::PyArray2<f64>>,
		Bound<'py, numpy::PyArray1<i64>>,
		Vec<usize>,
		Option<[f32; 4]>,
		bool,
	)>
	{
		use numpy::{IntoPyArray, PyArrayMethods};
		validate_flat_genomes_py(&bits_flat, &neurons_flat, &connections_flat, 1, self.inner.num_genome_clusters())?;
		let out = py
			.allow_threads(|| {
				ids_cache::export_neuron_outputs_ids_cached(
					&self.inner, &bits_flat, &neurons_flat, &connections_flat, empty_value, neuron_sample_rate,
					rng_seed, partition, rows.as_deref(), packed,
				)
			})
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
		let width = crate::adaptive::NeuronOutputs::row_width(out.total_neurons(), out.packed);
		let clusters = out.neurons_per_cluster.len();
		Ok((
			out.cells.into_pyarray(py).reshape([out.num_rows, width])?,
			out.scores.into_pyarray(py).reshape([out.num_rows, clusters])?,
			out.labels.into_pyarray(py),
			out.neurons_per_cluster,
			out.cell_weights,
			out.packed,
		))
	}

	/// READ-ONLY K-vector scores of ONE genome (IDS-62; additive, worker ABI 29).
	/// Trains ONCE exactly as `evaluate_multiclass_at_thresholds` and returns
	/// `(test_scores [n_test, K], train_scores [n_train, K], val_scores [n_val, K] | None,
	/// test_labels, train_labels, val_labels | None)`. Feeding these to
	/// `multiclass_modes_from_scores` reproduces `evaluate_multiclass_at_thresholds`.
	#[allow(clippy::too_many_arguments, clippy::type_complexity)]
	fn score_multiclass_sets<'py>(
		&self,
		py: Python<'py>,
		bits_flat: Vec<usize>,
		neurons_flat: Vec<usize>,
		connections_flat: Vec<i64>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<(
		Bound<'py, numpy::PyArray2<f64>>,
		Bound<'py, numpy::PyArray2<f64>>,
		Option<Bound<'py, numpy::PyArray2<f64>>>,
		Bound<'py, numpy::PyArray1<i64>>,
		Bound<'py, numpy::PyArray1<i64>>,
		Option<Bound<'py, numpy::PyArray1<i64>>>,
	)>
	{
		use numpy::{IntoPyArray, PyArrayMethods};
		let k = self.inner.num_genome_clusters();
		validate_flat_genomes_py(&bits_flat, &neurons_flat, &connections_flat, 1, k)?;
		let (eval_s, train_s, val_s, _fp) = py.allow_threads(|| {
			ids_cache::score_multiclass_sets_ids_cached(
				&self.inner, &bits_flat, &neurons_flat, &connections_flat, empty_value, neuron_sample_rate, rng_seed,
			)
		});
		let rows = |v: &Vec<f64>| v.len() / k;
		let (ne, nt) = (rows(&eval_s), rows(&train_s));
		let val_arr = match val_s
		{
			Some(v) => { let n = rows(&v); Some(v.into_pyarray(py).reshape([n, k])?) }
			None => None,
		};
		Ok((
			eval_s.into_pyarray(py).reshape([ne, k])?,
			train_s.into_pyarray(py).reshape([nt, k])?,
			val_arr,
			self.inner.full_eval().targets.clone().into_pyarray(py),
			self.inner.full_train().targets.clone().into_pyarray(py),
			self.inner.full_val().map(|v| v.targets.clone().into_pyarray(py)),
		))
	}

	/// Multiclass (K-cluster) analogue of `evaluate_at_thresholds`.
	///
	/// Trains a single genome ONCE, scores eval + train (+ val when the cache
	/// holds a Protocol-v2 partition), and returns `(num_classes, modes, footprint)`
	/// (footprint as in `evaluate_at_thresholds`) where each mode is a flat tuple:
	///   (mode_name, tau, ce, acc, macro_f1, weighted_f1, benign_fpr,
	///    confusion, precision, recall, f1, support)
	/// with `confusion` a K*K row-major Vec<u64> (row = true class) and the
	/// per-class vectors of length K. Modes: "argmax" (tau = NaN),
	/// "margin_fixed0" (tau = 0.0), "margin_train_cal" (tau swept on train
	/// margins), and "margin_val_cal" (tau swept on val margins) when the
	/// cache carries a val partition. Metrics are ALWAYS computed on the
	/// EVAL set. See docs/MULTICLASS_DESIGN.md §3-4.
	fn evaluate_multiclass_at_thresholds(
		&self,
		py: Python<'_>,
		bits_flat: Vec<usize>,
		neurons_flat: Vec<usize>,
		connections_flat: Vec<i64>,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
	) -> PyResult<(usize, Vec<MulticlassModeTuple>, FootprintTuple)>
	{
		if self.inner.num_genome_clusters() != self.inner.num_classes() || self.inner.num_classes() < 2
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"evaluate_multiclass_at_thresholds requires a K-cluster cache \
                 (single_cluster=false, K>=2); got {} genome clusters / {} classes",
				self.inner.num_genome_clusters(),
				self.inner.num_classes(),
			)));
		}
		validate_flat_genomes_py(
			&bits_flat,
			&neurons_flat,
			&connections_flat,
			1,
			self.inner.num_genome_clusters(),
		)?;
		py.allow_threads(|| {
			let (num_classes, modes, footprint) = ids_cache::evaluate_multiclass_at_thresholds_ids_cached(
				&self.inner,
				&bits_flat,
				&neurons_flat,
				&connections_flat,
				empty_value,
				neuron_sample_rate,
				rng_seed,
			);
			Ok((num_classes, multiclass_modes_to_py(modes), footprint_to_py(footprint)))
		})
	}

	/// Search for neighbors above accuracy threshold, all in Rust.
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (
        base_bits,
        base_neurons,
        base_connections,
        target_count,
        max_attempts,
        accuracy_threshold,
        min_bits,
        max_bits,
        min_neurons,
        max_neurons,
        bits_mutation_rate,
        neurons_mutation_rate,
        train_subset_idx,
        empty_value,
        seed,
        log_path = None,
        generation = None,
        total_generations = None,
        return_best_n = true,
        mutable_clusters = None,
        phase_type = 0,
        train_folds = None,
        neuron_sample_rate = 1.0,
        max_neurons_total = None,
        max_neurons_per_cluster = None,
        max_bit_delta = 0,
        rf_bit_family = None,
        rf_cross = 0.2,
        connection_prior = None
    ))]
	fn search_neighbors(
		&self,
		py: Python<'_>,
		base_bits: Vec<usize>,
		base_neurons: Vec<usize>,
		base_connections: Vec<i64>,
		target_count: usize,
		max_attempts: usize,
		accuracy_threshold: f64,
		min_bits: usize,
		max_bits: usize,
		min_neurons: usize,
		max_neurons: usize,
		bits_mutation_rate: f64,
		neurons_mutation_rate: f64,
		train_subset_idx: usize,
		empty_value: f32,
		seed: u64,
		log_path: Option<String>,
		generation: Option<usize>,
		total_generations: Option<usize>,
		return_best_n: bool,
		mutable_clusters: Option<Vec<usize>>,
		phase_type: u8,
		// ABI 20 (`ids_offspring_folds="all"`): score each neighbour as the K-fold
		// CV mean over these folds at `neuron_sample_rate` — the elites' fitness.
		// None = legacy (train subset -> full_eval at rate 1.0, bit-identical).
		train_folds: Option<Vec<usize>>,
		neuron_sample_rate: f32,
		// ABI 21 (flow param `max_neurons_total`): whole-genome neuron cap.
		max_neurons_total: Option<usize>,
		// Flow param `max_neurons_per_cluster`: one neuron cap per cluster, used
		// instead of `max_neurons`. None = the global cap (bit-identical).
		max_neurons_per_cluster: Option<Vec<usize>>,
		// ABI 26 (flow param `max_bit_delta`): largest BITS step; 0 = auto.
		max_bit_delta: usize,
		// ABI 27 (flow param `ids_receptive_fields`): bit -> family map; None = off.
		rf_bit_family: Option<Vec<u8>>,
		rf_cross: f64,
		// ABI 35 (flow param `ids_connectivity_prior`): per-bit draw weights; None = uniform.
		connection_prior: Option<PyRef<'_, PyConnectionPrior>>,
	) -> PyResult<Vec<(Vec<usize>, Vec<usize>, Vec<i64>, f64, f64, f64, f64)>>
	{
		if let Some(folds) = &train_folds
		{
			validate_folds(folds, self.inner.num_parts())?;
			// ids_neuron_cache: the K-fold fitness of the neighbours is cached.
			self.neuron_cache_guard(&[], &[], &[], 0, neuron_sample_rate, rf_bit_family.is_some())?;
		}
		else
		{
			// IDS-98: without train_folds the neighbours are scored on a train subset -> eval set.
			self.inner
				.require_train_calib_search("search_neighbors without train_folds")
				.map_err(pyo3::exceptions::PyValueError::new_err)?;
		}
		let num_clusters = base_neurons.len();
		let total_input_bits = self.inner.total_features();
		let phase = match phase_type
		{
			1 => neighbor_search::PhaseType::Bits,
			2 => neighbor_search::PhaseType::Connections,
			5 => neighbor_search::PhaseType::Joint,
			_ => neighbor_search::PhaseType::Neurons,
		};

		let config = neighbor_search::MutationConfig {
			num_clusters,
			mutable_clusters,
			min_bits,
			max_bits,
			min_neurons,
			max_neurons,
			bits_mutation_rate,
			neurons_mutation_rate,
			total_input_bits,
			phase_type: phase,
			max_neurons_total,
			max_neurons_per_cluster: per_cluster_caps_arg(max_neurons_per_cluster, num_clusters, min_neurons)?,
			max_bit_delta,
			receptive_fields: receptive_fields_arg(rf_bit_family, rf_cross, total_input_bits)?,
			connection_prior: connection_prior_arg(connection_prior, total_input_bits)?,
		};

		let lp_arc = self.inner.live_progress.clone();
		// An evaluation the neuron vote cache refuses mid-search (an out-of-scope
		// bred genome) lands here and becomes a ValueError below — never a panic.
		let refusal = crate::neuron_cache::SearchRefusal::default();

		let result = py.allow_threads(|| {
			let log_path_ref = log_path.as_deref();
			let cache = &self.inner;

			let eval_fn = |bits: &[usize],
			               neurons: &[usize],
			               conns: &[i64],
			               count: usize|
			 -> Vec<(f64, f64, f64, f64)> {
				refusal.rows(count, || match &train_folds
				{
					Some(folds) => ids_cache::try_evaluate_genomes_ids_kfold_mean_hybrid(
						cache,
						bits,
						neurons,
						conns,
						count,
						folds,
						empty_value,
						neuron_sample_rate,
						0,
					),
					None => Ok(ids_cache::evaluate_genomes_ids_cached_hybrid(
						cache,
						bits,
						neurons,
						conns,
						count,
						train_subset_idx,
						empty_value,
						1.0,
						0,
					)),
				})
			};

			let lp_ref = Some(&lp_arc);

			let candidates = if return_best_n
			{
				neighbor_search::search_neighbors_best_n(
					&base_bits,
					&base_neurons,
					&base_connections,
					target_count,
					max_attempts,
					accuracy_threshold,
					&config,
					&eval_fn,
					seed,
					log_path_ref,
					generation,
					total_generations,
					lp_ref,
				)
			}
			else
			{
				let (passed, _) = neighbor_search::search_neighbors_with_threshold(
					&base_bits,
					&base_neurons,
					&base_connections,
					target_count,
					max_attempts,
					accuracy_threshold,
					&config,
					&eval_fn,
					seed,
					log_path_ref,
					generation,
					total_generations,
					lp_ref,
				);
				passed
			};

			Ok(
				candidates
					.into_iter()
					.map(|c| {
						(
							c.bits_per_neuron,
							c.neurons_per_cluster,
							c.connections,
							c.cross_entropy,
							c.accuracy,
							c.f1_macro,
							c.fpr,
						)
					})
					.collect(),
			)
		});

		if let Ok(mut guard) = lp_arc.write()
		{
			*guard = None;
		}
		if let Some(refused) = refusal.into_refusal()
		{
			return Err(pyo3::exceptions::PyValueError::new_err(refused));
		}
		result
	}

	/// Search for GA offspring above accuracy threshold, all in Rust.
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (
        population,
        target_count,
        max_attempts,
        accuracy_threshold,
        min_bits,
        max_bits,
        min_neurons,
        max_neurons,
        bits_mutation_rate,
        neurons_mutation_rate,
        crossover_rate,
        tournament_size,
        train_subset_idx,
        empty_value,
        neuron_sample_rate,
        seed,
        fitness_scores = None,
        log_path = None,
        generation = None,
        total_generations = None,
        return_best_n = true,
        mutable_clusters = None,
        phase_type = 0,
        cluster_crossover_ratio = 0.0,
        pool_shuffle_ratio = 0.0,
        assortative_mating_ratio = 0.0,
        dedupe_neurons = false,
        dedupe_fill = true,
        train_folds = None,
        crossover_bits = "inherit",
        max_neurons_total = None,
        max_neurons_per_cluster = None,
        max_bit_delta = 0,
        rf_bit_family = None,
        rf_cross = 0.2,
        connection_prior = None
    ))]
	fn search_offspring(
		&self,
		py: Python<'_>,
		population: Vec<(Vec<usize>, Vec<usize>, Vec<i64>, f64)>,
		target_count: usize,
		max_attempts: usize,
		accuracy_threshold: f64,
		min_bits: usize,
		max_bits: usize,
		min_neurons: usize,
		max_neurons: usize,
		bits_mutation_rate: f64,
		neurons_mutation_rate: f64,
		crossover_rate: f64,
		tournament_size: usize,
		train_subset_idx: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		seed: u64,
		// Per-genome harmonic-rank fitness from Python's fitness_calculator. When
		// provided, this REPLACES the population tuple's 4th element (which
		// Python builds as raw CE — see architecture_strategies.py:958) so
		// Rust's tournament_select picks parents by the actual fitness the user
		// configured (weights ce/acc/f1/fpr), not by CE alone. Before this fix,
		// every IDS GA run since 18662b5f (2026-03-09) used CE for parent
		// selection regardless of fitness_calculator weights — weights only
		// affected elite preservation + reporting, not GA exploration direction.
		fitness_scores: Option<Vec<f64>>,
		log_path: Option<String>,
		generation: Option<usize>,
		total_generations: Option<usize>,
		return_best_n: bool,
		mutable_clusters: Option<Vec<usize>>,
		phase_type: u8,
		cluster_crossover_ratio: f64,
		pool_shuffle_ratio: f64,
		assortative_mating_ratio: f64,
		// IDS-26 P1 (flow param `ga_dedupe_neurons`): distinct neurons per child.
		dedupe_neurons: bool,
		// Flow param `ga_dedupe_fill` (ABI 16): false = deduped children keep only
		// their distinct neurons (may shrink; floored at min_neurons).
		dedupe_fill: bool,
		// ABI 20 (`ids_offspring_folds="all"`): score every offspring as the
		// K-fold CV mean over these folds — the fitness the rest of the pool
		// carries. None = legacy: the ONE phase-fixed fold `train_subset_idx`.
		train_folds: Option<Vec<usize>>,
		// ABI 21 (flow param `ga_crossover_bits`): crossover child width rule —
		// "inherit" (default, bit-identical) | "blend_neuron" | "blend_cluster".
		crossover_bits: &str,
		// ABI 21 (flow param `max_neurons_total`): cap on the genome's SUM of
		// neurons, enforced on every offspring (None = per-cluster cap only).
		max_neurons_total: Option<usize>,
		// Flow param `max_neurons_per_cluster`: one neuron cap per cluster, used
		// instead of `max_neurons`. None = the global cap (bit-identical).
		max_neurons_per_cluster: Option<Vec<usize>>,
		// ABI 26 (flow param `max_bit_delta`): largest BITS step; 0 = auto.
		max_bit_delta: usize,
		// ABI 27 (flow param `ids_receptive_fields`): bit -> family map; None = off.
		rf_bit_family: Option<Vec<u8>>,
		rf_cross: f64,
		// ABI 35 (flow param `ids_connectivity_prior`): per-bit draw weights; None = uniform.
		connection_prior: Option<PyRef<'_, PyConnectionPrior>>,
	) -> PyResult<(
		Vec<(Vec<usize>, Vec<usize>, Vec<i64>, f64, f64, f64, f64)>,
		usize,
		usize,
	)>
	{
		if let Some(folds) = &train_folds
		{
			validate_folds(folds, self.inner.num_parts())?;
		}
		// ids_neuron_cache: every offspring is scored on the K-fold path.
		self.neuron_cache_guard(&[], &[], &[], 0, neuron_sample_rate, rf_bit_family.is_some())?;
		let num_clusters = if !population.is_empty()
		{
			population[0].1.len()
		}
		else
		{
			return Ok((Vec::new(), 0, 0));
		};
		let total_input_bits = self.inner.total_features();
		let phase = match phase_type
		{
			1 => neighbor_search::PhaseType::Bits,
			2 => neighbor_search::PhaseType::Connections,
			5 => neighbor_search::PhaseType::Joint,
			_ => neighbor_search::PhaseType::Neurons,
		};

		let ga_config = neighbor_search::GAConfig {
			num_clusters,
			mutable_clusters,
			min_bits,
			max_bits,
			min_neurons,
			max_neurons,
			bits_mutation_rate,
			neurons_mutation_rate,
			crossover_rate,
			tournament_size,
			total_input_bits,
			phase_type: phase,
			cluster_crossover_ratio,
			pool_shuffle_ratio,
			assortative_mating_ratio,
			dedupe_neurons,
			dedupe_fill,
			crossover_bits: ram_core::crossover_bits::CrossoverBits::parse(crossover_bits)
				.map_err(pyo3::exceptions::PyValueError::new_err)?,
			max_neurons_total,
			max_neurons_per_cluster: per_cluster_caps_arg(max_neurons_per_cluster, num_clusters, min_neurons)?,
			max_bit_delta,
			receptive_fields: receptive_fields_arg(rf_bit_family, rf_cross, total_input_bits)?,
			connection_prior: connection_prior_arg(connection_prior, total_input_bits)?,
		};

		let lp_arc = self.inner.live_progress.clone();
		// An evaluation the neuron vote cache refuses mid-search (an out-of-scope
		// bred genome) lands here and becomes a ValueError below — never a panic.
		let refusal = crate::neuron_cache::SearchRefusal::default();

		let result = py.allow_threads(|| {
			let log_path_ref = log_path.as_deref();
			let cache = &self.inner;

			// Use the SAME evaluation path as elites (kfold_hybrid on the
			// held-out fold of train) AND the SAME neuron_sample_rate the
			// cache was built with — otherwise offspring metrics are computed
			// on a different dataset partition (the 20% held-out full_eval, a
			// methodology violation per CLAUDE.md) at a different sample_rate
			// (1.0 vs 0.25 production), making fitness comparison apples-to-
			// oranges. The bug was silent for CIC-IoT random splits
			// (train ≈ test distribution) but surfaced on UNSW-temporal as
			// "offspring collapse" (offspring CE 0.26 vs elite CE 0.13 for
			// the SAME genome). See the GA debug agent's investigation report
			// in the session JSONL for the smoking-gun analysis.
			let eval_fn = |bits: &[usize],
			               neurons: &[usize],
			               conns: &[i64],
			               count: usize|
			 -> Vec<(f64, f64, f64, f64)> {
				refusal.rows(count, || match &train_folds
				{
					Some(folds) => ids_cache::try_evaluate_genomes_ids_kfold_mean_hybrid(
						cache,
						bits,
						neurons,
						conns,
						count,
						folds,
						empty_value,
						neuron_sample_rate,
						0,
					),
					None => ids_cache::try_evaluate_genomes_ids_kfold_hybrid(
						cache,
						bits,
						neurons,
						conns,
						count,
						train_subset_idx,
						empty_value,
						neuron_sample_rate,
						0,
					),
				})
			};

			let lp_ref = Some(&lp_arc);

			// Replace the population tuple's 4th element with harmonic-rank
			// fitness when provided (matches the fitness used for elite
			// selection in Python; without this, tournament_select uses raw
			// CE which makes weight variations meaningless for parent
			// selection — see fitness_scores doc on the param above).
			let population_for_search = if let Some(scores) = fitness_scores
			{
				if scores.len() != population.len()
				{
					return Err(pyo3::exceptions::PyValueError::new_err(format!(
						"fitness_scores length {} != population length {}",
						scores.len(),
						population.len()
					)));
				}
				population
					.into_iter()
					.zip(scores.into_iter())
					.map(|((b, n, c, _ce), s)| (b, n, c, s))
					.collect()
			}
			else
			{
				population
			};

			let result = neighbor_search::search_offspring(
				&population_for_search,
				target_count,
				max_attempts,
				accuracy_threshold,
				&ga_config,
				&eval_fn,
				seed,
				log_path_ref,
				generation,
				total_generations,
				return_best_n,
				lp_ref,
			);

			let candidates: Vec<_> = result
				.candidates
				.into_iter()
				.map(|c| {
					(
						c.bits_per_neuron,
						c.neurons_per_cluster,
						c.connections,
						c.cross_entropy,
						c.accuracy,
						c.f1_macro,
						c.fpr,
					)
				})
				.collect();
			Ok((candidates, result.evaluated, result.viable))
		});

		if let Ok(mut guard) = lp_arc.write()
		{
			*guard = None;
		}
		if let Some(refused) = refusal.into_refusal()
		{
			return Err(pyo3::exceptions::PyValueError::new_err(refused));
		}
		result
	}
}

impl IDSCacheWrapper
{
	/// The neuron vote cache's refusal of a K-fold call as a ValueError (a
	/// no-op when the cache is off). Zero genomes checks the cache-level scope
	/// and the rate only — the search entry points, whose genomes are bred in
	/// Rust (an out-of-scope bred genome is refused by its evaluation and
	/// surfaces as a ValueError through `SearchRefusal`).
	fn neuron_cache_guard(
		&self,
		genomes_bits_flat: &[usize],
		genomes_neurons_flat: &[usize],
		genomes_connections_flat: &[i64],
		num_genomes: usize,
		neuron_sample_rate: f32,
		receptive_fields: bool,
	) -> PyResult<()>
	{
		if receptive_fields && self.inner.neuron_cache_enabled()
		{
			return Err(pyo3::exceptions::PyValueError::new_err("ids_neuron_cache: receptive fields are out of scope"));
		}
		self.inner
			.neuron_cache_admits(genomes_bits_flat, genomes_neurons_flat, genomes_connections_flat, num_genomes, neuron_sample_rate)
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}
}

/// `(cluster, bits, connections, keys, cells)` of one physical unit.
pub(crate) type UnitTableTuple = (u32, u32, Vec<i64>, Vec<u64>, Vec<u8>);

/// `IDSCacheWrapper.export_trained`'s flat result (see its doc).
pub(crate) type TrainedLayerTuple = (
	Vec<u32>,
	Vec<u32>,
	Vec<u32>,
	Vec<u32>,
	Vec<UnitTableTuple>,
	u8,
	Option<Vec<u32>>,
	FootprintTuple,
	Vec<f64>,
	Option<Vec<f64>>,
);

fn trained_layer_to_py(layer: crate::trained_layer::TrainedLayer) -> TrainedLayerTuple
{
	let g = &layer.grouping;
	let units = layer.units.into_iter().map(|u| (u.cluster, u.bits, u.connections, u.keys, u.cells)).collect();
	(
		g.index_map().to_vec(),
		g.representatives().to_vec(),
		g.member_offsets().to_vec(),
		g.all_members().to_vec(),
		units,
		layer.miss_cell,
		layer.cell_weight_quarters.map(|q| q.to_vec()),
		footprint_to_py(layer.footprint),
		layer.eval_scores,
		layer.val_scores,
	)
}

/// The `ids_write_rule` wire string (+ the optional `ids_vote_share` θ) →
/// `EvalSettings::write_vote`. Shared by `IDSCacheWrapper.set_write_rule` and
/// the `IDSGenomeStreamerWrapper` constructor so both surfaces accept exactly
/// the same values. θ is only meaningful for "vote" — passing it with
/// "lattice" raises rather than silently no-opping.
pub(crate) fn parse_write_rule(
	write_rule: &str,
	vote_share: Option<f64>,
) -> PyResult<Option<ram_core::vote_share::VoteShare>>
{
	use ram_core::vote_share::VoteShare;
	match (write_rule, vote_share)
	{
		("lattice", None) => Ok(None),
		("lattice", Some(theta)) => Err(pyo3::exceptions::PyValueError::new_err(format!(
			"vote_share={theta} is only valid with write_rule=\"vote\""
		))),
		("vote", None) => Ok(Some(VoteShare::MAJORITY)),
		("vote", Some(theta)) => VoteShare::from_theta(theta)
			.map(Some)
			.map_err(pyo3::exceptions::PyValueError::new_err),
		(other, _) => Err(pyo3::exceptions::PyValueError::new_err(format!(
			"unknown write_rule {other:?} (expected \"lattice\" or \"vote\")"
		))),
	}
}

/// The `ids_two_cluster_fitness_f1` wire string → `EvalSettings::
/// fitness_attack_f1`. "attack" exists only for a binary TWO-cluster
/// evaluation (2 classes, 2 genome clusters); anywhere else it would silently
/// no-op, so it raises. Shared by `IDSCacheWrapper.set_two_cluster_fitness_f1`
/// and the `IDSGenomeStreamerWrapper` constructor.
pub(crate) fn parse_two_cluster_fitness_f1(
	fitness_f1: &str,
	num_classes: usize,
	num_genome_clusters: usize,
) -> PyResult<bool>
{
	match fitness_f1
	{
		"macro" => Ok(false),
		"attack" if num_classes == 2 && num_genome_clusters == 2 => Ok(true),
		"attack" => Err(pyo3::exceptions::PyValueError::new_err(format!(
			"two_cluster_fitness_f1=\"attack\" applies to binary two-cluster evaluation only \
			 (got {num_classes} classes, {num_genome_clusters} genome clusters)"
		))),
		other => Err(pyo3::exceptions::PyValueError::new_err(format!(
			"unknown two_cluster_fitness_f1 {other:?} (expected \"macro\" or \"attack\")"
		))),
	}
}

/// K-fold indices for a CV-mean evaluation: non-empty, each a valid fold of a
/// cache with `num_parts` folds, no repeats (a repeat would weight a fold twice).
pub(crate) fn validate_folds(folds: &[usize], num_parts: usize) -> PyResult<()>
{
	let mut seen = vec![false; num_parts];
	if folds.is_empty()
	{
		return Err(pyo3::exceptions::PyValueError::new_err("folds must not be empty"));
	}
	for &f in folds
	{
		if f >= num_parts || std::mem::replace(&mut seen[f], true)
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"invalid fold list {folds:?} for a cache with {num_parts} folds"
			)));
		}
	}
	Ok(())
}

/// One genesis K-fold row as Python sees it: ((ce, acc, f1, fpr, threshold), adapted_bits,
/// adapted_neurons, adapted_conns, (pruned, grown, added, removed, rewired)).
pub(crate) type GenesisRow =
	((f64, f64, f64, f64, f64), Vec<usize>, Vec<usize>, Vec<i64>, (usize, usize, usize, usize, usize));

/// `GenesisKfoldResult` -> `GenesisRow`.
fn genesis_row(r: ids_cache::GenesisKfoldResult) -> GenesisRow
{
	let (ce, acc, f1, fpr, threshold, _ms) = r.metrics;
	let g = r.genome;
	((ce, acc, f1, fpr, threshold), g.bits, g.neurons, g.connections, (g.pruned, g.grown, g.added, g.removed, g.rewired))
}
