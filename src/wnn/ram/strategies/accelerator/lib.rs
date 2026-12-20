//! RAM Accelerator - High-performance RAM neuron evaluation for Apple Silicon
//!
//! Provides GPU-accelerated evaluation of RAM neuron connectivity patterns
//! using Metal compute shaders on M-series Macs.

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use rand::SeedableRng;
use std::sync::{Arc, RwLock};
use std::sync::{Mutex, OnceLock};

/// Release-mode validation of the flat-genome triple at the PyO3 boundary.
///
/// Wraps `adaptive::validate_flat_genomes` into a `PyValueError` so a
/// misaligned batch fails loudly instead of being scored with silently
/// shifted offsets (the internal `debug_assert`s are compiled out under
/// `--release`).
fn validate_flat_genomes_py(
	bits_flat: &[usize],
	neurons_flat: &[usize],
	connections_flat: &[i64],
	num_genomes: usize,
	num_clusters: usize,
) -> PyResult<()>
{
	adaptive::validate_flat_genomes(
		bits_flat,
		neurons_flat,
		connections_flat,
		num_genomes,
		num_clusters,
	)
	.map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
}

// Global cached Metal evaluator for RAMLM (avoids shader recompilation)
// Using OnceLock + Option to handle initialization errors gracefully
static METAL_RAMLM_EVALUATOR: OnceLock<Mutex<Option<metal_ramlm::MetalRAMLMEvaluator>>> =
	OnceLock::new();

fn get_cached_metal_evaluator(
) -> Result<&'static Mutex<Option<metal_ramlm::MetalRAMLMEvaluator>>, String>
{
	Ok(METAL_RAMLM_EVALUATOR.get_or_init(|| Mutex::new(metal_ramlm::MetalRAMLMEvaluator::new().ok())))
}

// Global cached Metal trainer for GPU address computation during training
static METAL_TRAINER: OnceLock<Mutex<Option<metal_train::MetalTrainer>>> = OnceLock::new();

fn get_cached_metal_trainer() -> Result<&'static Mutex<Option<metal_train::MetalTrainer>>, String>
{
	Ok(METAL_TRAINER.get_or_init(|| Mutex::new(metal_train::MetalTrainer::new().ok())))
}

// Global cached Metal evaluator for Gating (avoids shader recompilation)
static METAL_GATING_EVALUATOR: OnceLock<Mutex<Option<metal_gating::MetalGatingEvaluator>>> =
	OnceLock::new();

fn get_cached_metal_gating_evaluator(
) -> Result<&'static Mutex<Option<metal_gating::MetalGatingEvaluator>>, String>
{
	Ok(
		METAL_GATING_EVALUATOR
			.get_or_init(|| Mutex::new(metal_gating::MetalGatingEvaluator::new().ok())),
	)
}

#[path = "ramlm.rs"]
mod ramlm;

// Metal evaluator modules: real on macOS, stubs on other platforms
#[cfg(target_os = "macos")]
#[path = "metal_evaluator.rs"]
mod metal_evaluator;

#[cfg(not(target_os = "macos"))]
mod metal_evaluator
{
	pub struct MetalEvaluator;
	impl MetalEvaluator
	{
		pub fn new() -> Result<Self, String>
		{
			Err("Metal not available on this platform".into())
		}
		pub fn is_available() -> bool
		{
			false
		}
		pub fn device_info() -> Result<String, String>
		{
			Err("Metal not available on this platform".into())
		}
		pub fn evaluate_batch(
			&self,
			_: &[Vec<Vec<i64>>],
			_: &std::collections::HashMap<String, u64>,
			_: &[String],
			_: &[String],
			_: usize,
			_: usize,
		) -> Result<Vec<f64>, String>
		{
			Err("Metal not available on this platform".into())
		}
	}
}

#[cfg(target_os = "macos")]
#[path = "metal_ramlm.rs"]
mod metal_ramlm;

#[cfg(not(target_os = "macos"))]
mod metal_ramlm
{
	pub struct MetalRAMLMEvaluator;
	impl MetalRAMLMEvaluator
	{
		pub fn new() -> Result<Self, String>
		{
			Err("Metal not available on this platform".into())
		}
		pub fn is_available() -> bool
		{
			false
		}
		pub fn device_info() -> Result<String, String>
		{
			Err("Metal not available on this platform".into())
		}
		#[allow(clippy::too_many_arguments)]
		pub fn forward_batch_weighted(
			&self,
			_: &[u64],
			_: &[i64],
			_: &[i64],
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: u8,
			_: f32,
			_: u64,
			_: u32,
			_: &[u64],
			_: bool,
			_: ram_core::slot_weights::SlotWeights<'_>,
		) -> Result<Vec<f32>, String>
		{
			Err("Metal not available on this platform".into())
		}
		pub fn forward_batch(
			&self,
			_: &[u64],
			_: &[i64],
			_: &[i64],
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: u8,
		) -> Result<Vec<f32>, String>
		{
			Err("Metal not available on this platform".into())
		}
	}
}

// IDS genome-batch GPU evaluators (on-GPU CE/accuracy + grouped multi-genome
// dispatch with a reusable buffer cache). macOS real, stubs elsewhere. The
// shared sparse forward (MetalSparseEvaluator) lives in ram_core::metal_sparse;
// the dense LM forward (MetalRAMLMEvaluator) is in metal_ramlm above.
#[cfg(target_os = "macos")]
#[path = "metal_genome_eval.rs"]
mod metal_genome_eval;

#[cfg(not(target_os = "macos"))]
mod metal_genome_eval
{
	pub struct MetalGroupEvaluator;
	impl MetalGroupEvaluator
	{
		pub fn new() -> Result<Self, String>
		{
			Err("Metal not available on this platform".into())
		}
	}

	pub struct MetalSparseCEEvaluator;
	impl MetalSparseCEEvaluator
	{
		pub fn new() -> Result<Self, String>
		{
			Err("Metal not available on this platform".into())
		}
	}

	pub struct MetalCEReduceEvaluator;
	impl MetalCEReduceEvaluator
	{
		pub fn new() -> Result<Self, String>
		{
			Err("Metal not available on this platform".into())
		}
	}

	pub struct SparseGroupData<'a>
	{
		pub connections: &'a [i64],
		pub keys: &'a [u64],
		pub values: &'a [u8],
		pub offsets: &'a [u32],
		pub counts: &'a [u32],
		pub cluster_ids: &'a [usize],
		pub bits_per_neuron: usize,
		pub neurons_per_cluster: usize,
		pub actual_neurons_per_cluster: Option<&'a [u32]>,
	}

	pub fn reset_sparse_buffer_cache() {}
	pub fn get_sparse_cache_generation() -> u64
	{
		0
	}
}

// neuron_memory, sparse_memory moved to ram_core (shared substrate). Referenced
// as ram_core::neuron_memory / ram_core::sparse_memory throughout the worker.

#[path = "adaptive/mod.rs"]
mod adaptive;

#[path = "token_cache.rs"]
mod token_cache;

#[path = "ids_cache.rs"]
mod ids_cache;
// One stratified train fold as row indices into the cache's full train matrix.
mod ids_fold;
// WNN-15 (b): the IDS adapter of the ram_core::learn plugs (reward-write refinement, ids_rw_*).
mod ids_learn;
mod ids_streaming;
mod multiclass_metrics;
// Desirability CE half-anchor reference scale (26/08/2026). IDS-only: the
// controller's desirability vector carries no ce column, so this belongs to the
// worker wheel rather than ram_core — a change here never rebuilds the
// controller wheel and so can never disturb a flying chain.
mod base_rate_entropy;
// packed_bits moved to ram_core (used as ram_core::packed_bits).
mod atomic_hashtable;

// neighbor_search now lives in ram_core so BOTH wheels can use it (the
// controller previously could not, and reimplemented it in Python).
// Re-exported under the old path so every `crate::neighbor_search::*` and
// `neighbor_search::*` reference here keeps resolving unchanged.
pub use ram_core::neighbor_search;

#[path = "gating.rs"]
mod gating;

#[cfg(target_os = "macos")]
#[path = "metal_gating.rs"]
mod metal_gating;

#[path = "bitwise_ramlm.rs"]
mod bitwise_ramlm;

#[path = "multistage.rs"]
mod multistage;

#[path = "adaptation.rs"]
mod adaptation;
// How LM adaptation reads a ClusterStorage cell under the flow's memory mode (IDS-81).
pub mod lm_cell_read;
#[cfg(test)]
mod lm_cell_read_tests;

#[cfg(target_os = "macos")]
#[path = "metal_stats.rs"]
mod metal_stats;

#[cfg(target_os = "macos")]
#[path = "metal_train.rs"]
mod metal_train;

#[cfg(not(target_os = "macos"))]
mod metal_train
{
	pub struct MetalTrainer;
	impl MetalTrainer
	{
		pub fn new() -> Result<Self, String>
		{
			Err("Metal not available on this platform".into())
		}
	}
}

#[cfg(target_os = "macos")]
mod metal_atomic_test;

#[cfg(target_os = "macos")]
mod marker_train;
// The GPU trainer's knobs as a per-call value (never process-global set_var).
#[cfg(target_os = "macos")]
mod train_knobs;
// IDS-37 stages 2+4: train a batch's distinct neurons once (rate >= 1.0, OI).
#[cfg(target_os = "macos")]
mod multiplicity_batch;
// IDS-37 stage 7: a genome trained as final validation trains it, as units.
mod trained_layer;
#[cfg(all(test, target_os = "macos"))]
mod multiplicity_parity_tests;
// IDS-34: same-genome GPU training is bit-identical at every bit width
#[cfg(all(test, target_os = "macos"))]
mod marker_repeatability_tests;
// PLN trains through TERNARY's lattice on both IDS trainers (12/10/2026).
#[cfg(all(test, target_os = "macos"))]
mod pln_writer_tests;
// Per-flow MAJORITY-VOTE writer (ids_write_rule="vote", 16/10/2026).
#[cfg(all(test, target_os = "macos"))]
mod vote_writer_tests;
// Per-neuron output export reproduces the reported scores bit-exactly (IDS-57 arm E, 12/11/2026).
#[cfg(all(test, target_os = "macos"))]
mod neuron_outputs_tests;
// IDSGenomeStreamer == in-memory IDSCache for every memory_mode × write rule (16/10/2026).
#[cfg(all(test, target_os = "macos"))]
mod streamer_parity_tests;
// CPU scorers skip the -1 prefix-pad connections like the GPU kernels (12/10/2026).
#[cfg(all(test, target_os = "macos"))]
mod mixed_bits_scorer_tests;
// IDS-93: CPU scorer within the documented fast-math bound of Metal (05/12/2026).
#[cfg(all(test, target_os = "macos"))]
mod ids93_scorer_parity_tests;
// Mixed widths with a >64b neuron: padded wide names = the neuron's own name (30/11/2026).
#[cfg(test)]
mod mixed_width_wide_tests;
// The multi-cluster GA fitness (CE) path vs the reference scorer (12/10/2026).
#[cfg(all(test, target_os = "macos"))]
mod ce_path_tests;
// ids_calib_sample: search-time threshold calibration subsample (02/11/2026).
#[cfg(all(test, target_os = "macos"))]
mod calib_sample_tests;
// IDS-98 fix 2: ids_search_threshold (train_calib = ABI-36 bit-identical | heldout_f1opt) (ABI 37).
#[cfg(all(test, target_os = "macos"))]
mod ids98_search_threshold_tests;
// IDS-98 fix 2, two-cluster extension: heldout_f1opt on binary two-cluster caches (ABI 38).
#[cfg(all(test, target_os = "macos"))]
mod ids98_two_cluster_tests;
// IDS-81 swap pin: live IDS configs bit-identical across the swap (#[ignore]d).
#[cfg(all(test, target_os = "macos"))]
mod ids81_live_pin_tests;
// ids_fold_rotation: per-generation K-fold re-partition; generation 0 = today's folds (ABI 30).
#[cfg(all(test, target_os = "macos"))]
mod ids_fold_rotation_tests;
// ids_receptive_fields through the genesis (train -> adapt -> retrain) cycle (ABI 27).
#[cfg(all(test, target_os = "macos"))]
mod receptive_fields_genesis_tests;
// IDS-100: genesis fitness = K-fold CV on train through the shared K-fold scorer (ABI 39).
#[cfg(all(test, target_os = "macos"))]
mod ids100_genesis_kfold_tests;

#[cfg(target_os = "macos")]
mod marker_probe;
// IDS-50: the rate < 1 neuron-sampling mask keyed on neuron identity (ABI 25).
mod neuron_sample_key;
// ids_neuron_cache: per-neuron held-out vote cache of the K-fold fitness (ABI 31).
mod neuron_cache;
#[cfg(all(test, target_os = "macos"))]
mod sample_key_parity_tests;
#[cfg(test)]
mod neuron_position_invariance_tests;
// The legacy clamped nudge trains deterministically on CPU and GPU (08/11/2026).
#[cfg(all(test, target_os = "macos"))]
mod legacy_nudge_determinism_tests;

// Drone-controller hot-path (paper #1) moved to the ram_controller crate
// (controller.rs, controller_training.rs, controller_split.rs, dagger_train.rs,
// metal_controller.rs). The cooperative-cancellation flag moved to
// ram_core::cancel (the worker registers it from there below).

#[cfg(target_os = "macos")]
pub use metal_evaluator::MetalEvaluator;
#[cfg(target_os = "macos")]
pub use metal_ramlm::MetalRAMLMEvaluator;

// PyO3 surface (all #[pyfunction]/#[pyclass] wrappers) — see pyapi/.
#[path = "pyapi/mod.rs"]
mod pyapi;
use pyapi::*;

/// Python module definition
/// ABI version of the accelerator's Python surface. Bump on any breaking
/// change to an exported signature; wnn/accel.py asserts it at import so a
/// stale build fails loudly instead of silently mis-marshalling.
/// 12 (29/08/2026): address naming above 64 bits (ram_core compute_address_wide;
/// see project_bits_above_64_or_fold). Identity at <= 64 bits — every existing
/// <=64 result is bit-reproducible; >64 neurons stop OR-folding slots i and i+64.
/// 13 (16/09/2026): NO surface change — bumped because QSR (mode 4) TRAINING
/// semantics changed: the order-independent (OI) gates keyed on a literal
/// `memory_mode == QUAD_WEIGHTED`, so QSR silently trained on the legacy
/// clamped-nudge path (z=1 chunking, ~12x slower) with OI_INITIAL slot
/// defaults. Every OI gate now asks `CellMode::uses_oi_counters` (QUAD_WEIGHTED /
/// QUAD_BINARY / QSR). QUAD_WEIGHTED results are bit-identical; a QSR result
/// from an ABI-12 wheel is not comparable to one from this wheel.
/// 14 (26/09/2026, WNN-1): exports counter_rng_draw_u64 / _uniform / _below (the
/// same ram_core functions the controller wheel exports). The shared GA template
/// now derives every generation's seeds from them, replacing the IDS offspring
/// generator's WALL-CLOCK seed — IDS GA runs become reproducible from their seed.
/// Offspring draws change, so an IDS GA run from this wheel is not bit-comparable
/// to one from ABI 13 (none of those were seed-reproducible anyway).
/// 15 (11/10/2026, IDS-26): IDSCacheWrapper.search_offspring gains
/// `dedupe_neurons` (default false) and phase_type 5 = JOINT. Additive: with
/// the defaults the offspring are bit-identical to ABI 14 (golden digests in
/// ram_core neighbor_search_golden.rs). Bumped so a Python tree that passes the
/// new kwarg can never load a wheel that rejects it.
/// 16 (11/10/2026, IDS-26 follow-up): IDSCacheWrapper.search_offspring gains
/// `dedupe_fill` (default true = ABI-15 dedupe). false = a deduped child keeps
/// only its distinct neurons (may shrink; floored at max(min_neurons, 1)).
/// Defaults bit-identical to ABI 15 (all golden digests incl. GOLDEN_TIES).
/// 17 (12/10/2026, IDS-37 stage 3): BREAKING — IDSCacheWrapper.evaluate_at_thresholds
/// returns a 5th element and evaluate_multiclass_at_thresholds a 3rd: the trained
/// genome's footprint (logical_neurons, physical_neurons, logical_cells,
/// physical_cells). IDSGenomeStreamerWrapper gains footprint(). Training is
/// unchanged from ABI 16 + the stage-2 multiplicity layer (bit-identical scores).
/// Same ABI (one swap) also adds: group_neurons / layer_footprint (stage 6),
/// sparse_train_batch / sparse_forward_batch optional `index_of` (stage 6),
/// IDSCacheWrapper.export_trained (stage 7).
/// 18 (13/10/2026, memory fixes): NO Python-visible signature change — bumped so
/// the deploy is identifiable. Results bit-identical to ABI 17; the working set
/// shrinks: PackedBits rows are 8-byte padded in page-aligned memory (the GPU's
/// u64 layout — no per-call re-pack, Metal reads it no-copy), IDSCache folds are
/// row indices into full_train (the train set is held once), the unused eval
/// clone in the hybrid eval is gone, the marker chunk table is <= 4 GiB (memory-
/// derived), and eval-in-place (WNN_EVAL_IN_PLACE=1, still default OFF) also
/// serves rate-1.0 genomes without duplicate neurons, its scores now normalized
/// on the GPU (they were an ulp off the export path's in CE).
/// 19 (16/10/2026): IDSCacheWrapper.set_write_rule("lattice"|"vote") — the per-flow
/// MAJORITY-VOTE writer for BINARY/TERNARY/PLN (`WriteRule::Vote`). Default
/// "lattice" is bit-identical to ABI 18. Plus, for K = 2 only, the decode modes
/// margin_train_f1 / margin_val_f1 (attack-class-F1 tau — binary two-cluster
/// validation's train_cal / val_cal twins); K >= 3 mode lists are unchanged.
/// 20 (16/10/2026): IDSGenomeStreamerWrapper takes memory_mode / run_seed /
/// coverage_aware / write_rule / fitness_weights (kwargs; defaults = the old
/// hardcoded QUAD_WEIGHTED behaviour). The streamer used to train and score
/// QUAD_WEIGHTED whatever the flow's memory_mode. Also: the streamer's
/// neuron-sampling mask is keyed on the GLOBAL train row (chunk-invariant, equal
/// to the in-memory trainer's) and its rng_seed is the in-memory 0 — a
/// rate < 1.0 streaming genome's mask changes from ABI 19 (QUAD at rate 1.0 is
/// bit-identical). Same ABI: IDSCacheWrapper.set_two_cluster_fitness_f1 +
/// the streamer's two_cluster_fitness_f1 kwarg ("macro" default, bit-identical
/// | "attack": a binary two-cluster search reports the attack class's F1), and
/// the K = 2 decode modes margin_train_f1 / margin_val_f1 sweep the 2-class
/// MACRO F1 (true train_cal / val_cal twins; ABI 19 swept the attack F1).
/// And: IDSCacheWrapper.evaluate_genomes_kfold_mean_hybrid + search_offspring /
/// search_neighbors `train_folds` — ids_offspring_folds="all" scores every GA/TS
/// genome as the K-fold CV mean (offspring/immigrants were on ONE phase-fixed
/// fold since 28/05); None = the legacy fold, bit-identical.
/// 21 (19/10/2026): additive — IDSCacheWrapper.search_offspring takes
/// `crossover_bits` ("inherit" default = bit-identical to ABI 20 | "blend_neuron"
/// | "blend_cluster"): BLX-0 width rule on every crossover child (flow param
/// ga_crossover_bits, ram_core crossover_bits.rs). Same ABI: search_offspring /
/// search_neighbors take `max_neurons_total` (None default = no total cap,
/// bit-identical) and the module exports neuron_budget_counts /
/// neuron_budget_fit_genome (ram_core neuron_budget.rs) for the Python grid,
/// immigrants and seed genomes.
/// 22 (01/11/2026, IDS-34): no surface change — a RESULTS change. The GPU marker
/// trainer addresses a neuron's slot region DIRECTLY (slot = key) when its whole
/// key space fits (2^bits <= slot_capacity; shaders/marker_direct.metal, train +
/// probe-eval). The hashed claim there let z-thread duplicate-key slots fill the
/// 2 x 2^bits region and silently DROP writes, scheduling-dependent: the same
/// genome trained to a different memory every call at b = 8 (and some b = 12, any
/// writer). Exports are bit-identical wherever the hashed table never overflowed
/// (marker_repeatability_tests golden: b >= 16, every writer, both rates), so a
/// low-bit result from an ABI-21 wheel is not comparable — the stale wheel must
/// fail loudly, and the test cache (pins worker_abi) re-validates.
/// 23 (01/11/2026): no surface change — duplicate-aware SCORING. A collapsed
/// multiplicity export (rate 1.0, order-independent writer) is scored once per
/// DISTINCT unit, weighted by its copies, mean over the logical neurons
/// (adaptive/distinct_scoring.rs; kernels sparse_forward_weighted /
/// ramlm_forward_weighted). Bit-identical scores by construction where admitted
/// (deterministic modes with quarter weights, partial sums < 2^24 quarters,
/// copies verified equal to their representative); QSR / PLN / a non-quarter
/// TERNARY empty_value / every identity grouping score the logical export as
/// before. Bumped so a flow cannot mix scorers mid-cohort (timings move).
/// 24 (02/11/2026): additive — IDSCacheWrapper.set_calib_sample(sample, seed,
/// strata=None) / calib_sample() (flow param ids_calib_sample). The single-
/// cluster SEARCH fitness (k-fold / train-subset hybrid eval, incl. Rust-bred
/// offspring and TS neighbours) calibrates each genome x fold threshold on a
/// FIXED stratified subsample of the train rows (adaptive/calib_sample.rs)
/// instead of every row. Default 0 = every row, bit-identical to ABI 23;
/// validation / final thresholds never use it.
/// 25 (08/11/2026, IDS-50): no surface change — a RESULTS change at
/// neuron_sample_rate < 1. The per-(neuron, example) sampling mask is keyed on
/// the neuron's IDENTITY (cluster, bits, connections, duplicate ordinal —
/// neuron_sample_key.rs; CPU trainer and marker_train.metal alike), not its
/// flat position, so a neurons mutation / pool-shuffle crossover no longer
/// re-draws every later neuron's training subset. Also: the adaptive (genesis)
/// and LM evaluate_genomes_parallel paths seed sampling with the call seed, not
/// rng_seed + genome position. Rate 1.0 is bit-identical to ABI 24 (the kernel
/// and skip_sample return before reading the key). A rate-0.25 result from an
/// ABI-24 wheel is not comparable — the stale wheel must fail loudly.
/// 26 (08/11/2026): additive — IDSCacheWrapper.search_offspring / search_neighbors
/// take max_bit_delta (default 0 = auto, bit-identical): the flow param now reaches
/// ram_core MutationConfig (it was Python-mutate-only). Also RESULTS changes, all
/// outside production IDS (which trains OI): the legacy clamped nudge (non-OI QUAD
/// family) trains deterministically — CPU over neuron lanes in example order, GPU
/// at z = 1 — instead of in scheduling order; the CPU CE reductions sum in example
/// order (ulp drift run to run). ram_core: the pool-shuffle child2 records the
/// neuron count it received (dormant: production keeps child1 only).
/// 27 (08/11/2026, IDS receptive fields): additive — flow params
/// ids_receptive_fields ("off" default = bit-identical, no RNG draw) |
/// "family" + ids_rf_cross. IDSCacheWrapper.search_offspring / search_neighbors /
/// evaluate_genomes_hybrid_adaptive take rf_bit_family (None = off) + rf_cross:
/// every GA child / TS neighbour (ram_core mutate_genome) and every genesis pass
/// is re-projected so each neuron holds at most floor(rf_cross x bits) connections
/// outside its feature family (ram_core receptive_fields.rs). New module functions
/// rf_project_connections / rf_neuron_fields serve the Python creators (grid,
/// GA init, immigrants, Python mutate/crossover fallbacks). Bumped so a Python
/// tree that sends rf_bit_family cannot run on a wheel that ignores it.
/// 28 (09/11/2026, IDS-56 min-share vote): additive — IDSCacheWrapper.set_write_rule
/// and the IDSGenomeStreamerWrapper ctor take vote_share (θ ∈ (0, 0.5] on a 1/100
/// grid; None = 0.5 = the plain vote, bit-identical to ABI 27; ValueError with
/// "lattice"). WriteRule::Vote carries ram_core VoteShare: a TRUE-direction visit
/// adds +(1−θ)·w, any other −θ·w as the exact integer ratio, CPU and Metal
/// (TrainParams gains vote_own_weight / vote_other_weight, appended). Bumped so a
/// Python tree that sends ids_vote_share cannot run on a wheel that ignores it.
/// 29 (12/11/2026, write-rule consolidation; NO Python surface change): ram_core
/// owns every per-cell write primitive (cell_write.rs: quad_step, fire bit,
/// plants, nudge distance, coin prob; common.metal wnn_* twins) for BOTH the IDS
/// worker and the controller; CellMode::default_cell takes UnwrittenLean (IDS =
/// False = WEAK_FALSE, unchanged). Every IDS path bit-identical (cargo tests +
/// the IDS digest, all modes x rules x OI on/off). Bumped because ram_core changed
/// under both wheels: the pair must be deployed together.
/// Same ABI (not deployed in between): additive READ-ONLY
/// IDSCacheWrapper.export_neuron_outputs (IDS-57 arm E, adaptive/neuron_outputs.rs)
/// — per-row per-neuron effective cells + the production scores of every cluster
/// for the train / val / test partition. No existing path changes.
/// Same ABI (not deployed in between): additive READ-ONLY
/// IDSCacheWrapper.score_multiclass_sets (IDS-62 seed ensemble) — the flat K-vector
/// test/train/val scores evaluate_multiclass_at_thresholds decodes, plus pyfunctions
/// multiclass_margin_predictions / multiclass_metrics_from_predictions. No existing path changes.
/// 30 (23/11/2026, IDS-76 fold rotation): additive — IDSCacheWrapper.set_fold_generation
/// re-draws the K-fold partition of the TRAIN rows per GA generation (stratified,
/// seeded by ram_core counter_rng on (flow seed, generation); generation 0 = the
/// construction-time partition). Called only under ids_fold_rotation=true; every
/// flag-off path is bit-identical to ABI 29 (ids_fold_rotation_tests + the Python
/// flag-off pin). Bumped so a Python tree that sends ids_fold_rotation cannot run on
/// a wheel without the method.
/// 31 (29/11/2026, IDS neuron vote cache): additive — IDSCacheWrapper.set_neuron_cache
/// / neuron_cache_stats (flow params ids_neuron_cache + ids_neuron_cache_gb). ON: the
/// K-fold fitness (evaluate_genomes_kfold_hybrid / _kfold_mean_hybrid, search_offspring,
/// search_neighbors) trains only the (neuron, ordinal, fold) slots no earlier call
/// trained and scores every genome from cached per-row bits through the production
/// scorer — bit-identical (neuron_cache/neuron_cache_tests.rs), BINARY + vote + 2+
/// clusters + uniform sparse bits + rate < 1 only, everything else REFUSED
/// (neuron_cache/vote_cache_scope.rs). OFF (default) never enters the module: every
/// flag-off path is bit-identical to ABI 30. Bumped so a Python tree that sends
/// ids_neuron_cache cannot run on a wheel without the method.
/// 32 (30/11/2026, mixed-width wide naming): no surface change — a RESULTS change.
/// A neuron's address name now depends only on its OWN tuple: the -1 prefix-pad
/// of a mixed-width group is stripped before naming (ram_core address_over +
/// common.metal wnn_compute_address_u64 + sparse_forward.wgsl). Since ABI 12
/// (29/08/2026 wide hash) a cluster whose max width exceeded 64 bits scored every
/// narrower neuron under the GROUP-width hash of its padded tuple, a name no
/// trainer wrote, so those neurons read the miss cell (80b+160b scored like the
/// 160b part alone). Changes results ONLY for genomes mixing widths inside a
/// cluster whose max is > 64 bits; fixed-width and all-<=64b genomes are
/// bit-identical to ABI 31 (mixed_width_wide_tests + the ids81 pin). Bumped so a
/// GA checkpoint evolved under the old scorer is refused on resume
/// (worker_abi_guard) instead of continuing on a different fitness.
/// 33 (30/11/2026, IDS-86 focused graft): additive — IDSCacheWrapper.
/// evaluate_genomes_kfold_per_fold_mean_hybrid (a different genome set per fold; the
/// shared-genome K-fold mean is now its special case, pinned bit for bit) and
/// IDSCacheWrapper.train_fold_rows (the K-fold partition's row indices), plus
/// fitness_gated_bounds_combine (the ram_core viability gate with bounds only, any base
/// combine incl. desirability) and fitness_parsimony_select (one_se / one_sd / argmax).
/// Every pre-33 path is bit-identical. Bumped so a Python tree with a graft phase cannot
/// run on a wheel without the methods.
/// 34 (01/12/2026, WNN-3 Rust fixes): neuron_budget_fit_genome / neuron_cap_fit_genome
/// validate the genome lengths and raise ValueError (was a panic); the LM bitwise GPU
/// adaptation stats read cells through wnn_cell_weight (mode + empty_value) with the
/// storage's own unwritten cell, and the bitwise GPU address cap is the adaptive 128M
/// (1 GB). IDS (QUAD_WEIGHTED / BINARY vote, ids_cache, metal_genome_eval) is
/// bit-identical to ABI 33 (ids81 / ids86 pins); ram_core also changed (SparseTrainer
/// weight saturation, wgpu empty-buffer pad), so both wheels are rebuilt.
/// 35 (11/12/2026, IDS-97 connectivity prior): additive — flow param
/// ids_connectivity_prior ("off" default = bit-identical: every input draw is the
/// original uniform gen_range, golden digests unchanged). Class ConnectionPrior(weights)
/// (pyapi/connection_prior_api.rs; ram_core connection_prior.rs) and the
/// IDSCacheWrapper.search_offspring / search_neighbors kwarg connection_prior (None =
/// uniform): every fresh input bit a GA child / TS neighbour draws (new neuron, widened
/// neuron, connection mutation = resample, crossover-bits refit, dedupe refill) follows
/// the per-bit weights, distinct within a neuron. ram_core changed (additive; the
/// controller never builds a prior), so a controller rebuild is behaviour-neutral.
/// 36 (12/12/2026, WNN-15 b IDS reward-write refinement): additive — IDSCacheWrapper.
/// set_reward_refine / reward_refine (flow params ids_rw_*): after the supervised write,
/// every genome the cache trains (K-fold fitness, train subsets, full train -> test / val
/// scoring, exports) gets the ram_core::learn reward-write rule over its own train rows
/// (ids_learn/). OFF (default; the setter is never called) is bit-identical to ABI 34/35
/// (ids57 digest + breeding, ids81 pins). Numbered on top of 35: merging after ids-rf-prior
/// keeps both entries; merging first leaves 35 unused until IDS-97 lands.
/// 37 (18/12/2026, IDS-98 fix 2): additive — IDSCacheWrapper.set_search_threshold /
/// search_threshold (flow param ids_search_threshold): "train_calib" (default; the setter is
/// never called) is bit-identical to ABI 36 (ids98_search_threshold_tests pins the ABI-36 row
/// digests); "heldout_f1opt" puts every single-cluster K-fold fitness threshold at the
/// F1-optimal point of the fold's held-out scores (F1 only). Non-K-fold search calls refuse it.
/// 38 (18/12/2026, IDS-98 fix 2 two-cluster extension): set_search_threshold("heldout_f1opt")
/// is now accepted on binary TWO-cluster caches (was refused): each genome x fold benign-margin
/// tau = the margin_val_cal rule (find_optimal_margin_tau, 2-class macro F1) on that fold's
/// held-out margins, acc / f1 / fpr at tau, CE unchanged. "train_calib" stays bit-identical to
/// ABI 37 on single- and two-cluster caches (ids98_two_cluster_tests pins the ABI-37 rows).
/// 39 (19/12/2026, IDS-100 genesis on train CV): IDSCacheWrapper.evaluate_genomes_hybrid_adaptive
/// (trained one train subset, scored the TEST partition: test-in-selection) is REMOVED and
/// replaced by evaluate_genomes_kfold_adaptive(..., folds, ...): each genome is adapted on every
/// fold's K-fold training set and scored on the held-out fold by the shared K-fold scorer
/// (ids_search_threshold / two-cluster tau included), averaged; the carried architecture is the
/// genome adapted on the full train. Axonogenesis-only phases now adapt (they silently fell
/// through before). Every non-genesis path is untouched (ids98 ABI-36 / ABI-37 pins).
pub const ABI_VERSION: u32 = 39;

#[pymodule]
fn ram_accelerator(m: &Bound<'_, PyModule>) -> PyResult<()>
{
	m.add("ABI_VERSION", ABI_VERSION)?;
	m.add_function(wrap_pyfunction!(ram_core::counter_rng_py::counter_rng_draw_u64, m)?)?;
	m.add_function(wrap_pyfunction!(ram_core::counter_rng_py::counter_rng_uniform, m)?)?;
	m.add_function(wrap_pyfunction!(ram_core::counter_rng_py::counter_rng_below, m)?)?;
	// Whole-genome neuron budget (max_neurons_total, ABI 21) — pyapi/neuron_budget_api.rs.
	m.add_function(wrap_pyfunction!(neuron_budget_counts, m)?)?;
	m.add_function(wrap_pyfunction!(neuron_budget_fit_genome, m)?)?;
	// Per-cluster neuron caps (max_neurons_per_cluster) — same file.
	m.add_function(wrap_pyfunction!(neuron_cap_fit_genome, m)?)?;
	// Receptive fields (ids_receptive_fields, ABI 27) — pyapi/receptive_fields_api.rs.
	m.add_function(wrap_pyfunction!(rf_project_connections, m)?)?;
	m.add_function(wrap_pyfunction!(rf_neuron_fields, m)?)?;
	// Connectivity prior (ids_connectivity_prior, ABI 35) — pyapi/connection_prior_api.rs.
	m.add_class::<PyConnectionPrior>()?;
	m.add_function(wrap_pyfunction!(metal_available, m)?)?;
	m.add_function(wrap_pyfunction!(reset_metal_evaluators, m)?)?;
	m.add_function(wrap_pyfunction!(cpu_cores, m)?)?;
	// Generic fitness combine (ram_core::fitness, ABI 7) — see pyapi/general.rs.
	m.add_function(wrap_pyfunction!(fitness_combine, m)?)?;
	// Desirability combine (ram_core::fitness, ABI 8) — see pyapi/general.rs.
	m.add_function(wrap_pyfunction!(desirability_fitness_combine, m)?)?;
	// IDS-86 focused graft (ABI 33): bounds-only viability gate + parsimony rule (ram_core).
	m.add_function(wrap_pyfunction!(fitness_gated_bounds_combine, m)?)?;
	m.add_function(wrap_pyfunction!(fitness_parsimony_select, m)?)?;
	// New batch prediction functions
	// Exact probs acceleration (bit-encoded - deprecated, slow due to export)
	// Exact probs acceleration (word-based - FAST, no export overhead)
	// RAMLM acceleration (proper RAM WNN architecture)
	m.add_function(wrap_pyfunction!(ramlm_train_batch_numpy, m)?)?; // FAST numpy-based training
	m.add_function(wrap_pyfunction!(ramlm_bitwise_train_batch_numpy, m)?)?; // Bitwise multi-label training (dense)
	m.add_function(wrap_pyfunction!(ramlm_train_batch_tiered_numpy, m)?)?; // FAST tiered training (all tiers in one call)
																																				// RAMLM Metal GPU acceleration
	m.add_function(wrap_pyfunction!(ramlm_metal_available, m)?)?;
	// RAMLM NumPy-based acceleration (FAST - zero-copy)
	m.add_function(wrap_pyfunction!(ramlm_forward_batch_numpy, m)?)?;
	m.add_function(wrap_pyfunction!(ramlm_forward_batch_metal_numpy, m)?)?;
	m.add_function(wrap_pyfunction!(ramlm_forward_batch_hybrid_numpy, m)?)?;
	// RAMLM Cached Metal (avoids shader recompilation)
	m.add_function(wrap_pyfunction!(ramlm_forward_batch_metal_cached, m)?)?;
	// Sparse memory backend (for >10 bits per neuron)
	m.add_class::<SparseMemory>()?;
	m.add_function(wrap_pyfunction!(sparse_train_batch, m)?)?;
	m.add_function(wrap_pyfunction!(sparse_bitwise_train_batch, m)?)?; // Bitwise multi-label training (sparse)
	m.add_function(wrap_pyfunction!(sparse_forward_batch, m)?)?;
	m.add_function(wrap_pyfunction!(group_neurons, m)?)?;
	m.add_function(wrap_pyfunction!(layer_footprint, m)?)?;
	// Tiered sparse memory backend (for variable bits per tier)
	m.add_class::<TieredSparseMemory>()?;
	m.add_function(wrap_pyfunction!(sparse_train_batch_tiered, m)?)?;
	m.add_function(wrap_pyfunction!(sparse_train_batch_tiered_numpy, m)?)?;
	m.add_function(wrap_pyfunction!(sparse_forward_batch_tiered, m)?)?;
	m.add_function(wrap_pyfunction!(sparse_forward_batch_tiered_numpy, m)?)?;
	// Metal GPU sparse forward (cached export for fast repeated forward)
	m.add_class::<SparseGpuCache>()?;
	m.add_function(wrap_pyfunction!(sparse_export_for_gpu, m)?)?;
	m.add_function(wrap_pyfunction!(sparse_export_groups_for_gpu, m)?)?;
	m.add_function(wrap_pyfunction!(sparse_forward_metal_numpy, m)?)?;
	// Parallel GA/TS candidate evaluation (KEY optimization)
	// Parallel GA/TS for TIERED architectures (16 cores parallel)
	// Parallel GA/TS HYBRID CPU+GPU (memory-adaptive, pipelined)
	// Hybrid with explicit memory budget
	// Memory estimation utilities
	// Option C foundation — atomic CAS microbench (CPU+GPU coherence test)
	m.add_function(wrap_pyfunction!(run_atomic_cas_microbench, m)?)?;
	// Option B B0 — MarkerHashTable unit tests
	m.add_function(wrap_pyfunction!(run_marker_hashtable_tests, m)?)?;
	// Option B B2 — Metal marker-train kernel parity test
	#[cfg(target_os = "macos")]
	m.add_function(wrap_pyfunction!(run_marker_train_parity_test, m)?)?;
	// Option B B4-batched — multi-genome Metal kernel parity test
	#[cfg(target_os = "macos")]
	m.add_function(wrap_pyfunction!(run_marker_train_batched_parity_test, m)?)?;
	// Option B B5 — multi-cluster Metal kernel parity test
	#[cfg(target_os = "macos")]
	m.add_function(wrap_pyfunction!(
		run_marker_train_multicluster_parity_test,
		m
	)?)?;
	// Per-cluster optimization (Rust-accelerated discriminative optimization)
	// Global CE with caching (true global softmax over all 50K clusters)
	// Group-based optimization for iterative refinement
	// EMPTY cell value configuration (affects PPL calculation)
	// Adaptive architecture (per-cluster variable bits/neurons)
	m.add_function(wrap_pyfunction!(adaptive_forward_batch, m)?)?;
	m.add_function(wrap_pyfunction!(adaptive_train_batch, m)?)?;
	// Parallel genome evaluation (KEY for GA optimization)
	m.add_function(wrap_pyfunction!(evaluate_genomes_parallel, m)?)?;
	// Multi-subset parallel genome evaluation (for per-iteration rotation)
	// Parallel hybrid CPU+GPU genome evaluation (4-8x speedup)
	m.add_function(wrap_pyfunction!(evaluate_genomes_parallel_hybrid, m)?)?;
	// FPGA export: train one genome + return per-neuron sparse (keys, values)
	// Token cache for persistent token storage with subset rotation
	m.add_class::<TokenCacheWrapper>()?;
	// IDS cache for intrusion detection classification
	m.add_class::<IDSCacheWrapper>()?;
	m.add_class::<IDSCacheBuilderWrapper>()?;
	m.add_class::<IDSGenomeStreamerWrapper>()?;
	// Streaming multiclass Protocol-v2 decode modes (from take_scores buffers)
	m.add_function(wrap_pyfunction!(multiclass_modes_from_scores, m)?)?;
	// IDS-62 seed ensemble: margin decode at τ + metrics for fixed predictions (read-only)
	m.add_function(wrap_pyfunction!(multiclass_margin_predictions, m)?)?;
	m.add_function(wrap_pyfunction!(multiclass_metrics_from_predictions, m)?)?;
	// RAM-based gating (weightless per-cluster gating with majority voting)
	m.add_class::<RAMGatingWrapper>()?;
	m.add_function(wrap_pyfunction!(compute_target_gates, m)?)?;
	m.add_function(wrap_pyfunction!(gating_metal_available, m)?)?;
	// Bitwise RAMLM evaluation (full Rust+Metal pipeline)
	m.add_class::<BitwiseCacheWrapper>()?;
	// Multi-stage RAMLM evaluation (group prediction + within-group)
	m.add_class::<MultiStageCacheWrapper>()?;
	// Bitwise RAMLM — nudge training + quad forward
	m.add_function(wrap_pyfunction!(ramlm_bitwise_train_batch_nudge_numpy, m)?)?;
	m.add_function(wrap_pyfunction!(ramlm_bitwise_train_and_eval_numpy, m)?)?;
	m.add_function(wrap_pyfunction!(ramlm_forward_batch_quad_binary_numpy, m)?)?;
	m.add_function(wrap_pyfunction!(
		ramlm_forward_batch_quad_weighted_numpy,
		m
	)?)?;
	// Utility: Rust-accelerated random connection generation
	m.add_function(wrap_pyfunction!(generate_random_connections, m)?)?;
	m.add_function(wrap_pyfunction!(find_optimal_threshold_fitness_py, m)?)?;
	m.add_function(wrap_pyfunction!(fit_platt_scaling_py, m)?)?;
	m.add_function(wrap_pyfunction!(fit_beta_calibration_py, m)?)?;
	m.add_function(wrap_pyfunction!(fit_empirical_threshold_py, m)?)?;
	m.add_function(wrap_pyfunction!(compute_binary_metrics_at_threshold_py, m)?)?;
	m.add_function(wrap_pyfunction!(find_optimal_threshold_f1_py, m)?)?;

	// Cooperative cancellation for the IDS evaluators. Python's SIGTERM handler
	// calls set_cancel_flag(); Rust callsites poll at safe boundaries (between
	// genomes / GPU dispatch chunks) and return partial results. Backed by
	// ram_core::cancel (the controller wheel registers its own copy).
	m.add_function(wrap_pyfunction!(ram_core::cancel::set_cancel_flag, m)?)?;
	m.add_function(wrap_pyfunction!(ram_core::cancel::reset_cancel_flag, m)?)?;
	m.add_function(wrap_pyfunction!(ram_core::cancel::is_cancelled, m)?)?;

	Ok(())
}
