//! ram_core — shared WNN substrate primitives.
//!
//! Carved out of the monolithic `ram_accelerator` crate on 2026-06-19 so a
//! controller-only change no longer forces a worker-wheel rebuild + swap. Both
//! `ram_accelerator` (IDS/LM worker) and `ram_controller` link this rlib.
//!
//! Membership rule: a module belongs here iff it is genuinely shared substrate
//! — needed by BOTH the worker and the controller. Today that is the Memory
//! cell semantics (`neuron_memory`), bit packing (`packed_bits`), the sparse
//! Memory backend (`sparse_memory`) and its GPU forward (`metal_sparse`), and
//! the cooperative-cancellation flag (`cancel`). LM- or IDS-specific code does
//! NOT live here (see `metal_ramlm.rs` / `metal_genome_eval.rs` in the worker).

// Bank decode topology (cumulative / antagonist, thermometer targets, the decode from
// weight sums); GPU twins in shaders/common.metal. Moved from ram_controller (CTRL-171).
pub mod bank_decode;
pub mod det_math; // CTRL-173 (controller ABI 114): deterministic f32 transcendentals, CPU == Metal (common.metal wnn_det_*)
pub mod cancel;
pub mod cell_mode;
pub mod cell_write;
pub mod forward;
pub mod neuron_memory;
pub mod aligned_words;
pub mod packed_bits;
pub mod sparse_memory;
pub mod train;
pub mod unwritten_lean;
// The one signed vote tally (SparseTrainer TERNARY/PLN votes + the drone's DAgger vote round; CTRL-171).
pub mod vote_accum;
pub mod vote_share;
// Group-identical-units map + the one "same neuron" key (IDS multiplicity
// layer, GA crossover dedupe, sparse export alias). docs/ids_multiplicity_layer_design.md §2.
pub mod distinct_fractions;
pub mod footprint;
pub mod neuron_key;
pub mod physical_genome;
pub mod slot_weights;
pub mod sparse_gpu_export;
pub mod super_genome;
pub mod unit_grouping;

#[cfg(feature = "gpu-wgpu")]
pub mod wgpu_forward;
// Generic fitness combines (fractional ranks, harmonic/arithmetic rank means,
// winsorized robust z). Shared substrate by the membership rule: the controller
// AND IDS both rank genomes with these, reduced to domain-blind metric columns.
// Moved from Python 19/08/2026 — the combine is results-determining logic and
// belongs in the ABI-gated wheel, not the editable layer (Luiz).
pub mod fitness;
// CTRL-185: the per-term utility curve (exp / power, u(anchor) = 0.5), one definition for the GA fitness (f64) and
// the R3 training reward's rate term (f32, det_math).
pub mod half_life_shape;
// GA/TS search operators (mutation, 8 crossovers, tournament, offspring/
// neighbour drivers). Promoted from ram_accelerator 20/07/2026: it was
// worker-only, so the CONTROLLER could not reach it and grew a parallel
// Python implementation instead (control/arch_strategy.py:201 opted out
// explicitly). Self-contained — no crate:: refs — so the move is mechanical.
pub mod neighbor_search;
// Crossover bit-width rule (flow param ga_crossover_bits): inherit / BLX-0 blend
// per neuron or per cluster, applied to every neighbor_search crossover child.
pub mod crossover_bits;
// Whole-genome neuron budget (flow param max_neurons_total), enforced in
// neighbor_search::mutate_genome and exported for the Python grid/immigrants.
pub mod neuron_budget;
// Receptive fields (flow param ids_receptive_fields, worker ABI 27): per-neuron
// feature-family connectivity constraint, enforced in neighbor_search::mutate_genome
// (every GA child / TS neighbour) and exported for the Python creators + genesis.
pub mod receptive_fields;
// Connectivity prior (flow param ids_connectivity_prior, worker ABI 35; IDS-97): per-bit
// sampling weights for every fresh input draw a genome operator makes (off = uniform, same stream).
pub mod connection_prior;
// Counter-based RNG shared by both substrates AND both languages (Python
// mirror: src/wnn/ram/counter_rng.py). Order-independent by construction,
// so genome operators can move to Rust and run under rayon without the
// sequential-stream dependency that pinned them to Python.
pub mod counter_rng;
// Its PyO3 bridge, written once and registered by both wheels (the `cancel` pattern; CTRL-171).
pub mod counter_rng_py;
// WNN-11 feature-specialised neurons (docs/wnn11_feature_specialised_neurons_design.md): unit
// quanta + correlation-driven specialist/generalist sampling + the idempotent quanta projection.
// Host-side GA operator, domain-blind; unreachable when the flag is off.
pub mod feature_specialisation;
// WNN-15 learning rules as substrate-neutral plugs (docs/wnn15_learning_rule_plugs_design.md):
// slice a1 = arm R's reward-modulated writes (explore read, credit, order-free tally, κ / D8-cap
// commit) behind CellStore / RewardEnv. The controller is the first adapter (reward_writes.rs).
pub mod learn;

// Metal sparse forward: real on macOS, stub elsewhere (mirrors the worker's
// per-platform Metal gating so the crate still type-checks on non-macOS).
// The workspace's Metal API (objc2-metal backed; WNN-10). Every Metal call in
// the three crates goes through it.
#[cfg(target_os = "macos")]
pub mod mtl;
#[cfg(target_os = "macos")]
pub mod metal_sparse;
// Zero-copy Metal view of a PackedBits input (unified memory, 13/10/2026).
#[cfg(target_os = "macos")]
pub mod metal_input_buffer;
// Host slice -> Metal buffer, safe for an empty slice (IDS-81).
#[cfg(target_os = "macos")]
pub mod metal_buffer;

#[cfg(not(target_os = "macos"))]
pub mod metal_sparse
{
	// Same table as the macOS module: BOTH delegate to `CellMode`, so the stub
	// can no longer drift (it once returned WEAK_FALSE for BINARY and PLN).
	pub fn default_cell_for_mode(memory_mode: u8) -> u32
	{
		crate::cell_mode::CellMode::from_u8(memory_mode).map_or(1, |m| m.default_cell(crate::cell_mode::UnwrittenLean::False) as u32)
	}
	#[inline]
	pub fn default_cell_for_coverage(memory_mode: u8, coverage_aware: bool) -> u32
	{
		if coverage_aware
		{
			0
		}
		else
		{
			default_cell_for_mode(memory_mode)
		}
	}
	pub struct MetalSparseEvaluator;
	impl MetalSparseEvaluator
	{
		pub fn new() -> Result<Self, String>
		{
			Err("Metal not available on this platform".into())
		}
		// Arity matches the macOS signature (16 / 14 args) so callers that
		// compile on macOS also compile here — the old stub was 3 args short.
		#[allow(clippy::too_many_arguments)]
		pub fn forward_batch_sparse(
			&self,
			_: &[u64],
			_: &[i64],
			_: &[u64],
			_: &[u8],
			_: &[u32],
			_: &[u32],
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: bool,
			_: u8,
			_: f32,
			_: u64,
			_: Option<&[u32]>,
		) -> Result<Vec<f32>, String>
		{
			Err("Metal not available on this platform".into())
		}
		#[allow(clippy::too_many_arguments)]
		pub fn forward_batch_sparse_weighted(
			&self,
			_: &[u64],
			_: &[i64],
			_: &[u64],
			_: &[u8],
			_: &[u32],
			_: &[u32],
			_: usize,
			_: usize,
			_: usize,
			_: usize,
			_: bool,
			_: u8,
			_: f32,
			_: u64,
			_: u32,
			_: crate::slot_weights::SlotWeights<'_>,
		) -> Result<Vec<f32>, String>
		{
			Err("Metal not available on this platform".into())
		}
		#[allow(clippy::too_many_arguments)]
		pub fn forward_batch_general(
			&self,
			_: &[u64],
			_: &[i64],
			_: &[u64],
			_: &[u8],
			_: &[u32],
			_: &[u32],
			_: &[(u32, u32, u32, u32)],
			_: usize,
			_: usize,
			_: usize,
			_: bool,
			_: u8,
			_: f32,
			_: u64,
		) -> Result<Vec<f32>, String>
		{
			Err("Metal not available on this platform".into())
		}
	}
}
