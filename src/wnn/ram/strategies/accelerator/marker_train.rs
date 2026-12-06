//! Option B B2 — Metal GPU training kernel dispatch for per-genome training
//! on the marker-FSM AtomicHashTable.
//!
//! Each call trains one genome's memory entirely on GPU:
//!   - Inputs: packed_input, connections, neuron_meta (offsets + slot regions),
//!     train_targets, train_negatives, class_weights, params
//!   - Outputs: writes into the Metal-backed MarkerHashTable's buffers in
//!     place (via the marker FSM)
//!
//! Caller (Option B's dispatcher) is responsible for:
//!   - Allocating one MarkerHashTable::new_metal per neuron (or one merged
//!     table with per-neuron slot regions — current design uses the latter)
//!   - Computing per-neuron slot offsets + capacities
//!   - Binding the buffers and invoking this dispatch

#[cfg(target_os = "macos")]
pub mod metal_impl
{

	use ram_core::mtl::{
		CompileOptions, ComputePipelineState, Device, MTLLanguageVersion, MTLResourceOptions, MTLSize,
	};

	const SHADER_SOURCE: &str = concat!(
		include_str!("core/shaders/common.metal"),
		"\n",
		include_str!("core/shaders/marker_slots.metal"),
		"\n", // shared GPU cell-write primitives
		include_str!("shaders/marker_direct.metal"),
		"\n", // IDS-34 direct-addressed slot regions
		include_str!("shaders/marker_train.metal"),
	);

	#[repr(C)]
	#[derive(Clone, Copy, Debug)]
	pub struct NeuronTrainMeta
	{
		pub bits: u32,
		pub conn_offset: u32,
		pub slot_offset: u32,
		pub slot_capacity: u32,
		/// Which cluster this neuron belongs to. For single-cluster (binary IDS)
		/// this is always 0. For multi-cluster, set by the dispatcher from
		/// neurons_per_cluster[].
		pub cluster_idx: u32,
		/// IDS-50 (ABI 25): the rate < 1 sampling key — the neuron's IDENTITY
		/// (`neuron_sample_key`), never its position. Read by the kernel only at
		/// rate < 1. LM callers pass the within-genome neuron index (their
		/// pre-ABI-25 hash input, bit-identical).
		pub sample_key: u32,
	}

	#[repr(C)]
	#[derive(Clone, Copy, Debug)]
	pub struct TrainParams
	{
		pub num_examples: u32,
		pub num_negatives: u32,
		pub num_neurons: u32,
		pub num_genomes: u32,
		pub words_per_example: u32,
		pub num_classes: u32,
		pub memory_mode: u32,
		pub single_cluster: u32,
		pub normal_class: u32,
		pub conn_stride: u32,
		/// Probability of training each neuron per example (0.0-1.0). When
		/// < 1.0, kernel applies the same xorshift sampling as the CPU path
		/// at adaptive.rs:2867-2880 (per-(neuron_idx, ex_idx) deterministic).
		pub neuron_sample_rate: f32,
		/// RNG seed used by the sampling hash. Same value must be used on
		/// CPU and GPU paths for parity.
		pub rng_seed: u32,
		/// B10: number of threads along the example axis per (genome, neuron)
		/// cell. Default is 1 (the original 2D behavior — one thread loops
		/// over all examples). When ng×n doesn't saturate the GPU (e.g., grid
		/// search at ng=1), this value is raised so each (genome, neuron) has
		/// `num_example_chunks` threads sharing the example loop. Slot writes
		/// remain correct via the marker-FSM atomic CAS.
		pub num_example_chunks: u32,
		/// Order-independent training mode. 1 = packed (obs, net) counter per
		/// slot, replaces the clamped slot_nudge with slot_nudge_oi in MSL.
		/// Slot values must be binned to 2-bit cells via MarkerHashTable::commit_oi
		/// after the kernel completes.
		pub oi_mode: u32,
		/// 31/05/2026: example chunking for cooperative cancellation. The host
		/// loops over example chunks, calling the kernel once per chunk with the
		/// matching `example_offset`/`examples_in_dispatch`. Between chunks the
		/// host polls the cancel flag — a SIGTERM during a long training run
		/// (e.g. 46M CIC-IoT) now bails within ~1 chunk's wall time (~1s default
		/// vs the previous all-or-nothing 30+ seconds). For single-chunk dispatch
		/// (backwards-compatible) set example_offset=0 and
		/// examples_in_dispatch=num_examples.
		pub example_offset: u32,
		pub examples_in_dispatch: u32,
		/// 16/10/2026: per-flow MAJORITY-VOTE selector — 1 iff the resolved
		/// writer is `WriteRule::Vote` (the kernel re-derives it through
		/// common.metal `wnn_write_rule(memory_mode, vote_write)`). 0 keeps the
		/// mode's own writer, bit-identical to before.
		pub vote_write: u32,
		/// IDS-56 (worker ABI 28): the vote's min-share weights
		/// (`VoteShare::own` / `other`) — a TRUE-direction visit adds
		/// +weight·own, any other −weight·other. 1/1 = the plain vote
		/// (bit-identical). Read only when the writer is VOTE. APPENDED at the
		/// END in lockstep with marker_train.metal's TrainParams.
		pub vote_own_weight: u32,
		pub vote_other_weight: u32,
	}

	pub struct MarkerTrainer
	{
		device: Device,
		command_queue: ram_core::mtl::CommandQueue,
		pipeline: ComputePipelineState,
	}

	/// Snapshot of the system's GPU capabilities discovered at MarkerTrainer init.
	/// Used to choose defaults for `GPU_TARGET_THREADS`, `AFFINITY_RATIO`, etc.
	#[derive(Debug, Clone)]
	pub struct GpuInfo
	{
		pub name: String,
		pub recommended_max_working_set_bytes: u64,
		pub max_threads_per_threadgroup: u32,
		/// Estimated SIMT capacity (≈ GPU cores × 32 SIMD lanes). Derived from
		/// chip-family heuristics on the device name (Metal doesn't expose
		/// core count directly).
		pub estimated_simt_lanes: u32,
	}

	impl GpuInfo
	{
		fn from_device(device: &Device) -> Self
		{
			let name = device.name().to_string();
			// Heuristic: Apple Silicon SIMT lanes from chip name. Each GPU core
			// has 32 SIMD lanes. Core counts: M1 (7-8), M1 Pro (14-16), M1 Max
			// (24-32), M2/M3 base (8-10), Pro (16-19), Max (30-40), Ultra (60-76),
			// M4 base (10), Pro (16-20), Max (32-40), Ultra (60-80).
			let lower = name.to_lowercase();
			let cores: u32 = if lower.contains("m4 max")
			{
				40
			}
			else if lower.contains("m4 pro")
			{
				20
			}
			else if lower.contains("m4 ultra")
			{
				80
			}
			else if lower.contains("m4")
			{
				10
			}
			else if lower.contains("m3 max")
			{
				40
			}
			else if lower.contains("m3 pro")
			{
				18
			}
			else if lower.contains("m3 ultra")
			{
				76
			}
			else if lower.contains("m3")
			{
				10
			}
			else if lower.contains("m2 max")
			{
				38
			}
			else if lower.contains("m2 pro")
			{
				19
			}
			else if lower.contains("m2 ultra")
			{
				76
			}
			else if lower.contains("m2")
			{
				10
			}
			else if lower.contains("m1 max")
			{
				32
			}
			else if lower.contains("m1 pro")
			{
				16
			}
			else if lower.contains("m1 ultra")
			{
				64
			}
			else if lower.contains("m1")
			{
				8
			}
			else
			{
				8
			}; // conservative fallback
			let max_tg = device.max_threads_per_threadgroup();
			// MTLSize -> use width (largest dim) as the upper bound for tg sizing
			let max_threads_per_threadgroup = max_tg.width as u32;
			Self {
				name,
				recommended_max_working_set_bytes: device.recommended_max_working_set_size(),
				max_threads_per_threadgroup,
				estimated_simt_lanes: cores * 32,
			}
		}
	}

	impl MarkerTrainer
	{
		pub fn new() -> Result<Self, String>
		{
			// WNN_NO_METAL = no Metal anywhere: the trainer too (IDS-93; the
			// MARKER_TRAIN_BATCHED dispatch used to ignore the flag). The IDS
			// callers fall back to the CPU trainer on Err; the LM tiered_sparse
			// entry points raise.
			if crate::adaptive::metal_disabled()
			{
				return Err("Metal training disabled by WNN_NO_METAL".into());
			}
			let device = Device::system_default().ok_or("No Metal device available")?;
			let gpu_info = GpuInfo::from_device(&device);
			eprintln!(
			"[MARKER_TRAINER] GPU init: {} | est_simt_lanes={} | max_threads/tg={} | recommended_working_set={:.1}GB",
			gpu_info.name,
			gpu_info.estimated_simt_lanes,
			gpu_info.max_threads_per_threadgroup,
			gpu_info.recommended_max_working_set_bytes as f64 / 1e9,
		);
			let command_queue = device.new_command_queue();
			let opts = CompileOptions::new();
			opts.set_language_version(MTLLanguageVersion::V3_1);
			let library = device
				.new_library_with_source(SHADER_SOURCE, &opts)
				.map_err(|e| format!("marker_train.metal compile failed: {}", e))?;
			let kernel = library
				.get_function("marker_train", None)
				.map_err(|e| format!("get_function marker_train: {}", e))?;
			let pipeline = device
				.new_compute_pipeline_state_with_function(&kernel)
				.map_err(|e| format!("pipeline marker_train: {}", e))?;
			Ok(Self {
				device,
				command_queue,
				pipeline,
			})
		}

		pub fn device(&self) -> &Device
		{
			&self.device
		}

		/// Run the marker-FSM training kernel for one genome's memory. All
		/// buffers must be Metal-backed (shared storage) and remain valid
		/// for the lifetime of this call.
		#[allow(clippy::too_many_arguments)]
		pub fn train(
			&self,
			packed_input: &ram_core::mtl::Buffer,
			connections: &ram_core::mtl::Buffer,
			neuron_meta: &[NeuronTrainMeta],
			train_targets: &ram_core::mtl::Buffer,
			train_negatives: &ram_core::mtl::Buffer,
			class_weights: &[u32],
			params: TrainParams,
			slot_markers: &ram_core::mtl::Buffer,
			slot_keys: &ram_core::mtl::Buffer,
			slot_values: &ram_core::mtl::Buffer,
		) -> Result<f64, String>
		{
			let trace = crate::adaptive::gpu_batched_train_trace();
			let t0 = std::time::Instant::now();

			let meta_bytes = (neuron_meta.len() * std::mem::size_of::<NeuronTrainMeta>()) as u64;
			let meta_buf = self.device.new_buffer_with_data(
				neuron_meta.as_ptr() as *const _,
				meta_bytes,
				MTLResourceOptions::StorageModeShared,
			);

			let weights_bytes = (class_weights.len().max(1) * 4) as u64;
			let cw_buf = if class_weights.is_empty()
			{
				let one = 1u32;
				self.device.new_buffer_with_data(
					&one as *const _ as *const _,
					4,
					MTLResourceOptions::StorageModeShared,
				)
			}
			else
			{
				self.device.new_buffer_with_data(
					class_weights.as_ptr() as *const _,
					weights_bytes,
					MTLResourceOptions::StorageModeShared,
				)
			};

			let t_after_aux_bufs = t0.elapsed().as_secs_f64() * 1000.0;

			// 31/05/2026: chunk examples into multiple Metal dispatches so the
			// host can poll the cooperative cancel flag between chunks. Default
			// EXAMPLES_PER_DISPATCH = 5M aims for roughly 5s wall-clock per
			// dispatch on typical (n, b) configurations — bound by Apple-GPU's
			// per-(neuron, example) throughput. 5s is well under the user-stated
			// cancel tolerance (1-3s acceptable, up to ~5s an "exception day")
			// while keeping the per-chunk command-buffer overhead at ~0.2%
			// (~10ms / 5000ms). Tune via WNN_MARKER_EXAMPLES_PER_DISPATCH env
			// var; set to a value ≥ num_examples to restore the original single-
			// dispatch behaviour.
			const DEFAULT_EXAMPLES_PER_DISPATCH: u32 = 5_000_000;
			let examples_per_dispatch: u32 = std::env::var("WNN_MARKER_EXAMPLES_PER_DISPATCH")
				.ok()
				.and_then(|s| s.parse::<u32>().ok())
				.filter(|&v| v > 0)
				.unwrap_or(DEFAULT_EXAMPLES_PER_DISPATCH);
			let num_examples_total = params.num_examples;
			let num_host_chunks = if examples_per_dispatch >= num_examples_total
				|| num_examples_total == 0
			{
				1
			}
			else
			{
				(num_examples_total + examples_per_dispatch - 1) / examples_per_dispatch
			};

			// Grid shape (unchanged across host chunks).
			let n = params.num_neurons as u64;
			let g = params.num_genomes as u64;
			let z_chunks = (params.num_example_chunks.max(1)) as u64;
			let max_threads = self.pipeline.max_total_threads_per_threadgroup();
			let tg_x = 32u64.min(n).max(1);
			let tg_z_cap = z_chunks.min(max_threads / tg_x.max(1));
			let tg_z = tg_z_cap.max(1);
			let tg_y_cap = (max_threads / (tg_x * tg_z)).max(1);
			let tg_y = tg_y_cap.min(g).max(1);
			let grid = MTLSize::new(n, g, z_chunks);
			let tg = MTLSize::new(tg_x, tg_y, tg_z);
			if trace
			{
				eprintln!(
				"[GPU_BATCHED_TRACE] host_chunks={} grid=({},{},{}) tg=({},{},{}) max_threads_per_tg={} max_total={}",
				num_host_chunks, n, g, z_chunks, tg_x, tg_y, tg_z, max_threads,
				self.pipeline.thread_execution_width()
			);
			}

			// Iterate host-side example chunks. Each iteration dispatches the
			// kernel for [chunk_start, chunk_start + chunk_count) examples. The
			// underlying marker/slot buffers persist across dispatches — each
			// chunk's writes are visible to subsequent chunks via Metal's shared
			// storage model.
			let mut chunk_start: u32 = 0;
			let mut cancelled = false;
			let mut last_wait = t0.elapsed().as_secs_f64() * 1000.0;
			while chunk_start < num_examples_total
			{
				// Cooperative SIGTERM cancellation. Polled BEFORE each dispatch
				// so a SIGTERM that arrives mid-chunk waits at most one
				// chunk's wall-clock (~1s default).
				if ram_core::cancel::check_cancel()
				{
					cancelled = true;
					break;
				}
				let chunk_count = examples_per_dispatch.min(num_examples_total - chunk_start);

				// Per-chunk params buffer (TrainParams is small; allocation
				// overhead is negligible vs the ~1s kernel work). Update only
				// the example range fields; everything else stays the same.
				let mut chunk_params = params;
				chunk_params.example_offset = chunk_start;
				chunk_params.examples_in_dispatch = chunk_count;
				let params_buf = self.device.new_buffer_with_data(
					&chunk_params as *const _ as *const _,
					std::mem::size_of::<TrainParams>() as u64,
					MTLResourceOptions::StorageModeShared,
				);

				let cmd = self.command_queue.new_command_buffer();
				let enc = cmd.new_compute_command_encoder();
				enc.set_compute_pipeline_state(&self.pipeline);
				enc.set_buffer(0, Some(packed_input), 0);
				enc.set_buffer(1, Some(connections), 0);
				enc.set_buffer(2, Some(&meta_buf), 0);
				enc.set_buffer(3, Some(train_targets), 0);
				enc.set_buffer(4, Some(train_negatives), 0);
				enc.set_buffer(5, Some(&cw_buf), 0);
				enc.set_buffer(6, Some(&params_buf), 0);
				enc.set_buffer(7, Some(slot_markers), 0);
				enc.set_buffer(8, Some(slot_keys), 0);
				enc.set_buffer(9, Some(slot_values), 0);
				enc.dispatch_threads(grid, tg);
				enc.end_encoding();
				cmd.commit();
				cmd.wait_until_completed();
				last_wait = t0.elapsed().as_secs_f64() * 1000.0;
				chunk_start += chunk_count;
			}

			let elapsed_ms = last_wait;
			eprintln!(
			"[MARKER_TRAIN_BATCHED] {} genomes × {} neurons × {} examples ({}{} chunks of ≤{}) in {:.2}ms",
			params.num_genomes, params.num_neurons, num_examples_total,
			if cancelled { "cancelled after " } else { "" }, num_host_chunks, examples_per_dispatch, elapsed_ms
		);
			if trace
			{
				eprintln!(
					"[GPU_BATCHED_TRACE]   aux_buf={:.2}ms total_train={:.2}ms cancelled={}",
					t_after_aux_bufs,
					elapsed_ms - t_after_aux_bufs,
					cancelled
				);
			}
			if cancelled
			{
				Err("cancelled".to_string())
			}
			else
			{
				Ok(elapsed_ms)
			}
		}
	}
} // mod metal_impl

#[cfg(target_os = "macos")]
pub use metal_impl::{MarkerTrainer, NeuronTrainMeta, TrainParams};

// =============================================================================
// B4a — train_genome_via_marker: per-genome GPU training producing a
// SparseGpuExport-compatible output for the existing eval pipeline.
// =============================================================================

#[cfg(target_os = "macos")]
pub mod genome_path
{

	use super::metal_impl::MarkerTrainer;
	use std::sync::OnceLock;

	/// Sample-rate-aware load-factor sizing for MarkerHashTable's fixed-capacity
	/// Metal buffers. Replaces `atomic_hashtable::estimate_capacity` (which was
	/// designed for the growable AtomicHashTable).
	///
	/// B8: at production sample_rate=0.25, only ~25% of (neuron, example) pairs
	/// produce a write — the rest are skipped by the kernel's `should_skip_sample`.
	/// Sizing for `num_train * 2` was therefore over-allocating 4× at sr=0.25.
	/// Measured actual LF at sr=0.25 was 6-11% with the old formula.
	///
	/// New formula: `effective_train = num_train * sample_rate`, then size for
	/// 0.5 LF on the effective count. At sr=1.0 this is identical to the old
	/// behavior; at sr=0.25 it gives a 4× memory + export speedup.
	///
	/// The `WNN_MARKER_OVERSIZE` env var (default 2.0) lets you tune further if
	/// real data uniqueness diverges from the worst case.
	pub(crate) fn marker_capacity_for_train(
		num_train: usize,
		max_bits: usize,
		neuron_sample_rate: f32,
	) -> usize
	{
		let oversize_factor = std::env::var("WNN_MARKER_OVERSIZE")
			.ok()
			.and_then(|s| s.parse::<f32>().ok())
			.unwrap_or(2.0)
			.max(1.05); // safety floor

		let effective_train = ((num_train as f32) * neuron_sample_rate.clamp(0.0, 1.0)).ceil() as usize;
		let effective_train = effective_train.max(1);

		let upper = if max_bits >= 30
		{
			effective_train
		}
		else
		{
			effective_train.min(1usize << max_bits)
		};
		let raw = (((upper as f32) * oversize_factor).ceil() as usize).max(256);
		raw.next_power_of_two()
	}

	/// Lazy-initialized global MarkerTrainer. Pipeline compilation is amortized
	/// across all per-genome calls.
	static GLOBAL_TRAINER: OnceLock<Result<MarkerTrainer, String>> = OnceLock::new();

	pub(super) fn get_trainer() -> Result<&'static MarkerTrainer, String>
	{
		let result = GLOBAL_TRAINER.get_or_init(MarkerTrainer::new);
		match result
		{
			Ok(t) => Ok(t),
			Err(e) => Err(e.clone()),
		}
	}
} // mod genome_path

#[cfg(target_os = "macos")]
#[allow(unused_imports)]
// re-exported for external callers; not used within this file

// =============================================================================
// B4b — batched_train_offspring: batched-dispatch version that takes the
// same inputs as evaluate_genomes_parallel_hybrid and returns Vec<GenomeExport>
// =============================================================================
#[cfg(target_os = "macos")]
pub mod batched_path
{

	use super::genome_path::{get_trainer, marker_capacity_for_train};
	use super::metal_impl::{NeuronTrainMeta, TrainParams};
	use crate::adaptive::{
		build_groups, per_cluster_max_bits, reorganize_connections_for_gpu, ConfigGroup, GenomeExport,
		SparseGpuExport,
	};
	use crate::atomic_hashtable::MarkerHashTable;
	use ram_core::mtl::MTLResourceOptions;

	/// Batched GPU training for a whole offspring population. Returns one
	/// `GenomeExport` per genome, ready for the existing eval phase.
	///
	/// Supports both single-cluster (binary IDS) and multi-cluster (K-class).
	/// Multi-cluster requires uniform per-cluster neuron counts across the batch
	/// (all genomes must share the same `neurons_per_cluster[]` shape). The
	/// kernel mirrors the CPU semantics at `adaptive.rs:2837-2940`:
	///   - Positive: nudge TRUE for target cluster's neurons
	///   - Negatives: for each train_negatives[ex_idx][k], nudge FALSE for that cluster's neurons
	///   - Other clusters: skip
	///
	/// Returns Err on shape mismatch so the caller falls back to per-genome path.
	///
	/// 05/07/2026: when a SINGLE single-cluster genome alone exceeds the batch
	/// memory budget (46M-row datasets: 250n × 2^24 slots × 16 B = 67 GB), the
	/// call is transparently routed through `train_single_genome_neuron_chunked`
	/// — the neuron axis is split into budget-sized dispatches and the per-neuron
	/// exports concatenated. Output is bit-exact vs an unchunked dispatch (the
	/// sampling hash receives each neuron's IDENTITY key, the chunk's slice of
	/// the full genome's keys — IDS-50). Previously this case fell back to the
	/// CPU DashMap path, whose OI counters held a ~61 GB heap per genome.
	#[allow(clippy::too_many_arguments)]
	pub fn batched_train_offspring(
		genomes_bits_flat: &[usize],
		genomes_neurons_flat: &[usize],
		genomes_connections_flat: &[i64],
		num_genomes: usize,
		num_clusters: usize,
		train_input_bits: &ram_core::packed_bits::PackedBits,
		train_targets: &[i64],
		train_negatives: &[i64],
		num_train: usize,
		num_negatives: usize,
		total_input_bits: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		class_weights: Option<&[u32]>,
		memory_mode: u8,
		write_rule: ram_core::cell_mode::WriteRule,
	) -> Result<Vec<GenomeExport>, String>
	{
		let plain = |bits: &[usize], neurons: &[usize], conns: &[i64], g: usize| {
			batched_train_offspring_plain(
				bits,
				neurons,
				conns,
				g,
				num_clusters,
				train_input_bits,
				train_targets,
				train_negatives,
				num_train,
				num_negatives,
				total_input_bits,
				empty_value,
				neuron_sample_rate,
				rng_seed,
				class_weights,
				memory_mode,
				write_rule,
			)
		};
		if !multiplicity_selected(neuron_sample_rate, memory_mode, genomes_connections_flat)
		{
			log_distinct_fractions(
				genomes_bits_flat,
				genomes_neurons_flat,
				genomes_connections_flat,
				num_genomes,
				num_clusters,
				neuron_sample_rate,
			);
			return plain(genomes_bits_flat, genomes_neurons_flat, genomes_connections_flat, num_genomes);
		}
		let batch = crate::multiplicity_batch::MultiplicityBatch::new(
			genomes_bits_flat,
			genomes_neurons_flat,
			genomes_connections_flat,
			num_genomes,
			num_clusters,
			memory_mode,
		);
		eprintln!("{}", batch.log_line());
		if batch.plain_is_exact()
		{
			return plain(genomes_bits_flat, genomes_neurons_flat, genomes_connections_flat, num_genomes);
		}
		// One super-genome dispatch; `batch` reports a budget overflow (no
		// chunked fallback) so the batch bisects, `single` may chunk.
		let core = |s: &ram_core::super_genome::SuperGenome| {
			one_export(batched_train_core(
				&s.bits,
				&s.neurons_per_cluster,
				&s.connections,
				1,
				num_clusters,
				train_input_bits,
				train_targets,
				train_negatives,
				num_train,
				num_negatives,
				total_input_bits,
				empty_value,
				neuron_sample_rate,
				rng_seed,
				class_weights,
				None,
				memory_mode,
				write_rule,
			)?)
		};
		let single = |s: &ram_core::super_genome::SuperGenome| one_export(plain(&s.bits, &s.neurons_per_cluster, &s.connections, 1)?);
		batch.train(&crate::multiplicity_batch::UnitTrainers { batch: core, single })
	}

	/// True iff the Metal marker trainer initialised (tests skip without it).
	#[cfg(test)]
	pub(crate) fn trainer_available() -> bool
	{
		get_trainer().is_ok()
	}

	/// THE selection rule of the training factory: the multiplicity layer runs
	/// iff duplicates provably train identically (`multiplicity_applies`: rate
	/// >= 1.0 AND an order-independent writer) and the caller supplied the
	/// connections (empty = kernel-generated random ones, nothing to group).
	pub(crate) fn multiplicity_selected(neuron_sample_rate: f32, memory_mode: u8, connections: &[i64]) -> bool
	{
		ram_core::neuron_memory::multiplicity_applies(neuron_sample_rate, memory_mode) && !connections.is_empty()
	}

	pub(crate) fn one_export(mut exports: Vec<GenomeExport>) -> Result<GenomeExport, String>
	{
		match (exports.pop(), exports.is_empty())
		{
			(Some(e), true) => Ok(e),
			_ => Err("multiplicity: plain trainer did not return exactly one export".to_string()),
		}
	}

	/// The plain layer: every logical neuron trained in its own slot region.
	/// Byte-identical to the factory body before IDS-37 stage 2.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn batched_train_offspring_plain(
		genomes_bits_flat: &[usize],
		genomes_neurons_flat: &[usize],
		genomes_connections_flat: &[i64],
		num_genomes: usize,
		num_clusters: usize,
		train_input_bits: &ram_core::packed_bits::PackedBits,
		train_targets: &[i64],
		train_negatives: &[i64],
		num_train: usize,
		num_negatives: usize,
		total_input_bits: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		class_weights: Option<&[u32]>,
		memory_mode: u8,
		write_rule: ram_core::cell_mode::WriteRule,
	) -> Result<Vec<GenomeExport>, String>
	{
		let result = batched_train_core(
			genomes_bits_flat,
			genomes_neurons_flat,
			genomes_connections_flat,
			num_genomes,
			num_clusters,
			train_input_bits,
			train_targets,
			train_negatives,
			num_train,
			num_negatives,
			total_input_bits,
			empty_value,
			neuron_sample_rate,
			rng_seed,
			class_weights,
			None,
			memory_mode,
			write_rule,
		);
		match result
		{
			Err(ref msg)
				if msg.starts_with(BUDGET_ERR_PREFIX)
					&& num_genomes == 1
					&& num_clusters == 1
					&& !genomes_connections_flat.is_empty() =>
			{
				train_single_genome_neuron_chunked(
					genomes_bits_flat,
					genomes_connections_flat,
					train_input_bits,
					train_targets,
					train_negatives,
					num_train,
					num_negatives,
					total_input_bits,
					empty_value,
					neuron_sample_rate,
					rng_seed,
					class_weights,
					chunk_memory_budget(),
					memory_mode,
					write_rule,
				)
			}
			other => other,
		}
	}

	/// One `[MULTIPLICITY]` line per training batch at rate >= 1.0 (the only
	/// rate where duplicate neurons train identically): per-genome and
	/// batch-level distinct-neuron fractions, so cross-genome sharing (IDS-37
	/// stage 5) is sized on real batches. Random-connection calls are skipped.
	fn log_distinct_fractions(
		genomes_bits_flat: &[usize],
		genomes_neurons_flat: &[usize],
		genomes_connections_flat: &[i64],
		num_genomes: usize,
		num_clusters: usize,
		neuron_sample_rate: f32,
	)
	{
		if neuron_sample_rate < 1.0 || genomes_connections_flat.is_empty() || num_genomes == 0
		{
			return;
		}
		let fractions = ram_core::distinct_fractions::DistinctFractions::of_batch(
			genomes_bits_flat,
			genomes_neurons_flat,
			genomes_connections_flat,
			num_genomes,
			num_clusters,
		);
		eprintln!("{}", fractions.log_line());
	}

	/// True iff `msg` is the batch-budget overflow (the super-genome bisects on it).
	pub(crate) fn is_budget_error(msg: &str) -> bool
	{
		msg.starts_with(BUDGET_ERR_PREFIX)
	}

	/// Stable prefix of the budget-overflow error — the chunked-path routing in
	/// `batched_train_offspring` matches on it. Keep format! below in sync.
	pub(crate) const BUDGET_ERR_PREFIX: &str = "batched_train_offspring would allocate";

	/// Batched-dispatch Metal buffer cap (16 GB total slots; Mac Studio 64 GB
	/// unified, but other GPU buffers + Rust heap + Python all share; 16 GB keeps
	/// headroom). On overflow the batched call returns Err so the caller falls
	/// back to the per-genome path (and, for a single single-cluster genome, the
	/// neuron-chunked path).
	const BATCH_MEMORY_BUDGET: usize = 16 * 1024 * 1024 * 1024;

	/// Per-dispatch Metal hash-table target for the neuron-chunked path: a
	/// quarter of the memory actually available now, clamped to [1, 4] GiB
	/// (13/10/2026; was a fixed 8 GiB — at 46M rows 8.59 GB resident next to a
	/// ~50 GB working set). The chunk table is transient (alloc → train →
	/// export/probe → free per chunk). RESULTS DO NOT DEPEND ON IT: every
	/// neuron owns its own slot region of the same capacity
	/// (`marker_capacity_for_train` never sees the chunk), the sampling hash
	/// gets the full genome's identity keys (IDS-50), and per-neuron
	/// ranges concatenate in neuron order — pinned by
	/// `chunk_budget_does_not_change_results` (export AND probe paths).
	fn chunk_memory_budget() -> usize
	{
		const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
		let quarter_available = crate::adaptive::get_available_memory_gb() * 0.25;
		(quarter_available.clamp(1.0, 4.0) * GIB) as usize
	}

	/// Train ONE single-cluster genome whose marker table exceeds the batch
	/// budget by splitting its neurons into budget-sized chunks. Each chunk is a
	/// normal `batched_train_core` dispatch (1 genome, chunk_n neurons) with
	/// its slice of the full genome's sampling keys (IDS-50), so sampling matches an
	/// unchunked dispatch bit-for-bit. Per-neuron sparse exports concatenate in
	/// neuron order; groups/connections are rebuilt from the FULL genome so the
	/// merged `GenomeExport` is indistinguishable from an unchunked one.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn train_single_genome_neuron_chunked(
		genomes_bits_flat: &[usize],
		genomes_connections_flat: &[i64],
		train_input_bits: &ram_core::packed_bits::PackedBits,
		train_targets: &[i64],
		train_negatives: &[i64],
		num_train: usize,
		num_negatives: usize,
		total_input_bits: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		class_weights: Option<&[u32]>,
		chunk_budget_bytes: usize,
		memory_mode: u8,
		write_rule: ram_core::cell_mode::WriteRule,
	) -> Result<Vec<GenomeExport>, String>
	{
		let n_total = genomes_bits_flat.len();
		let max_bits = genomes_bits_flat.iter().copied().max().unwrap_or(48);
		let cap_per_neuron = marker_capacity_for_train(num_train, max_bits, neuron_sample_rate);
		let bytes_per_neuron = cap_per_neuron.saturating_mul(16);
		let chunk_n = (chunk_budget_bytes / bytes_per_neuron.max(1))
			.max(1)
			.min(n_total);
		let num_chunks = (n_total + chunk_n - 1) / chunk_n;
		eprintln!(
		"[MARKER_CHUNK] single genome over batch budget ({} n × {:.0} MB/n = {:.2} GB) — {} neuron-chunked dispatches of ≤{} neurons ({:.2} GB each)",
		n_total, bytes_per_neuron as f64 / 1e6,
		(n_total * bytes_per_neuron) as f64 / 1e9,
		num_chunks, chunk_n, (chunk_n * bytes_per_neuron) as f64 / 1e9,
	);

		// Per-neuron connection prefix sums for slicing the unpadded flat buffer.
		let mut conn_prefix: Vec<usize> = Vec::with_capacity(n_total + 1);
		conn_prefix.push(0);
		for &b in genomes_bits_flat
		{
			conn_prefix.push(conn_prefix.last().unwrap() + b);
		}
		if *conn_prefix.last().unwrap() != genomes_connections_flat.len()
		{
			return Err(format!(
				"neuron-chunked path: connections length {} != sum(bits) {}",
				genomes_connections_flat.len(),
				conn_prefix.last().unwrap()
			));
		}
		// IDS-50: the FULL genome's sampling keys; each chunk trains with its slice.
		let full_keys = crate::neuron_sample_key::keys_for_genome(genomes_bits_flat, &[n_total], genomes_connections_flat);

		// Train each chunk and concatenate the per-neuron sparse exports.
		let mut keys: Vec<u64> = Vec::new();
		let mut values: Vec<u8> = Vec::new();
		let mut offsets: Vec<u32> = Vec::with_capacity(n_total);
		let mut counts: Vec<u32> = Vec::with_capacity(n_total);
		let mut start = 0usize;
		while start < n_total
		{
			let end = (start + chunk_n).min(n_total);
			let chunk_bits = &genomes_bits_flat[start..end];
			let chunk_conns = &genomes_connections_flat[conn_prefix[start]..conn_prefix[end]];
			let chunk_neurons = [end - start];
			let tb = train_batch_to_table(
				chunk_bits,
				&chunk_neurons,
				chunk_conns,
				1,
				1,
				train_input_bits,
				train_targets,
				train_negatives,
				num_train,
				num_negatives,
				total_input_bits,
				empty_value,
				neuron_sample_rate,
				rng_seed,
				class_weights,
				Some(&full_keys[start..end]),
				memory_mode,
				write_rule,
				crate::train_knobs::TrainKnobs::from_env(),
			)?;
			// The chunk's RAW per-neuron ranges, straight off its table. Until
			// 12/10/2026 this took the chunk's finished GenomeExport: under
			// WNN_COALESCE_GROUPS=1 that export is padded to the chunk's
			// neuron BUCKET (2 neurons -> 5 slots), so every later chunk landed
			// at the wrong neuron index; at bits <= SPARSE_THRESHOLD it was
			// densified and the chunk errored (no sparse_exports).
			let (k, v, o, c) = tb.single_cluster_ranges(end - start);
			let base = keys.len() as u32;
			offsets.extend(o.iter().map(|&off| base + off));
			counts.extend_from_slice(&c);
			keys.extend_from_slice(&k);
			values.extend_from_slice(&v);
			start = end;
		}

		// Rebuild groups/connections from the FULL genome (identical to what an
		// unchunked dispatch would have produced for g=0).
		let neurons_full = [n_total];
		let bits_per_cluster = per_cluster_max_bits(genomes_bits_flat, &neurons_full);
		let groups: Vec<ConfigGroup> = build_groups(&bits_per_cluster, &neurons_full);
		if groups.len() != 1
		{
			return Err(format!(
				"neuron-chunked path expects a single group for a single-cluster genome; got {}",
				groups.len()
			));
		}
		let connections = reorganize_connections_for_gpu(
			genomes_connections_flat,
			genomes_bits_flat,
			&neurons_full,
			&groups,
		);
		// A coalesced group lays out its neuron BUCKET (>= n_total); the slots
		// past the real neurons are empty ranges, as the unchunked export has.
		let group_neurons = groups[0].total_neurons();
		offsets.resize(group_neurons, keys.len() as u32);
		counts.resize(group_neurons, 0);
		// Same bits routing as the grouped path above.
		let bits0 = groups[0].bits;
		let (group_info, dense_exports, dense_coverage, sparse_exports) =
			if bits0 <= crate::adaptive::SPARSE_THRESHOLD
			{
				let (words, coverage) = crate::adaptive::eval_export::densify_sparse_export(
					&keys, &values, &offsets, &counts, group_neurons, bits0, memory_mode,
				);
				(vec![(false, 0, vec![0])], vec![words], vec![coverage], vec![])
			}
			else
			{
				(vec![(true, 0, vec![0])], vec![], vec![], vec![SparseGpuExport {
					keys,
					values,
					offsets,
					counts,
					num_neurons: group_neurons,
				}])
			};
		Ok(vec![GenomeExport {
			connections,
			group_info,
			dense_exports,
			dense_coverage,
			sparse_exports,
			groups,
			grouping: ram_core::unit_grouping::UnitGrouping::identity(n_total),
		}])
	}

	/// Eval-in-place eligibility: true when ONE single-cluster genome alone
	/// exceeds the batched-dispatch budget — i.e. `batched_train_offspring` would
	/// route it through `train_single_genome_neuron_chunked`. Mirrors the sizing
	/// math there (marker_capacity_for_train × 16 B/slot vs BATCH_MEMORY_BUDGET)
	/// so the fused path fires for EXACTLY the chunked regime and nothing else.
	pub fn single_genome_exceeds_batch_budget(
		bits_flat: &[usize],
		num_train: usize,
		neuron_sample_rate: f32,
	) -> bool
	{
		let max_bits = bits_flat.iter().copied().max().unwrap_or(48);
		let cap_per_neuron = marker_capacity_for_train(num_train, max_bits, neuron_sample_rate);
		bits_flat
			.len()
			.saturating_mul(cap_per_neuron)
			.saturating_mul(16)
			> BATCH_MEMORY_BUDGET
	}

	/// Per-example scores from the eval-in-place probe. The probe accumulates
	/// one integer vote sum per (example, cluster) — single-cluster in the
	/// current fused path, so one per example. votes/4.0 = the sum of QUAD cell
	/// weights the sorted-export eval
	/// would have produced (F=0, wF=1, wT=3, T=4 quarters; a table MISS
	/// contributes the QUAD default cell WEAK_FALSE = 1, identical to how the
	/// export-path eval miss-defaults — which is also why the wF-filter never
	/// changes scores).
	///
	/// The SCORES are normalized on the GPU (`MarkerProber::votes_to_scores`)
	/// with the sparse forward pass's own float division — the export path's
	/// scorer is fast-math Metal, so a CPU (IEEE) normalization of the same
	/// votes was an ulp off it (13/10/2026).
	pub struct ChunkedVoteSums
	{
		/// Per-example eval scores, bit-identical to the export path's.
		pub eval_scores: Vec<f32>,
		/// Present when the caller also needs train-set scores (threshold
		/// calibration on training data — the fitness path's default).
		pub train_scores: Option<Vec<f32>>,
	}

	/// Eval-in-place for the over-budget chunked regime: train ONE single-cluster
	/// genome in neuron chunks (identical dispatches to
	/// `train_single_genome_neuron_chunked` — same capacity, params and
	/// sampling-key slices), but after each chunk trains, probe the STILL-RESIDENT
	/// GPU hash table with the eval (and optionally train) examples, accumulating
	/// per-example integer vote sums. The sorted sparse export is never built.
	///
	/// OI mode only: the probe merges duplicate-key slots via an inline oi_merge
	/// (duplicates exist by design — concurrent find-or-claim races), which is
	/// exact because OI counters are commutative. Legacy mode keeps the export
	/// path.
	///
	/// The threshold-calibration rows are given explicitly: `train_probe` =
	/// the rows whose scores come back as `train_scores` (the full train matrix for the default calibration,
	/// the `ids_calib_sample` subsample — adaptive::CalibSet — otherwise), or
	/// None for no train scores. Training always uses every train row.
	#[allow(clippy::too_many_arguments)]
	pub fn train_single_genome_chunked_scored_probe(
		genomes_bits_flat: &[usize],
		genomes_connections_flat: &[i64],
		train_input_bits: &ram_core::packed_bits::PackedBits,
		train_targets: &[i64],
		train_negatives: &[i64],
		num_train: usize,
		num_negatives: usize,
		total_input_bits: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		class_weights: Option<&[u32]>,
		eval_input_bits: &ram_core::packed_bits::PackedBits,
		num_eval: usize,
		train_probe: Option<&ram_core::packed_bits::PackedBits>,
		memory_mode: u8,
	) -> Result<ChunkedVoteSums, String>
	{
		train_single_genome_chunked_scored_probe_with_budget(
			genomes_bits_flat,
			genomes_connections_flat,
			train_input_bits,
			train_targets,
			train_negatives,
			num_train,
			num_negatives,
			total_input_bits,
			empty_value,
			neuron_sample_rate,
			rng_seed,
			class_weights,
			eval_input_bits,
			num_eval,
			train_probe,
			chunk_memory_budget(),
			memory_mode,
		)
	}

	/// Budget-parameterized, bool-probe form of `train_single_genome_chunked_scored_probe` (tests shrink
	/// the budget to force multiple chunks on small data).
	#[cfg(test)]
	#[allow(clippy::too_many_arguments)]
	fn train_single_genome_chunked_scored_with_budget(
		genomes_bits_flat: &[usize],
		genomes_connections_flat: &[i64],
		train_input_bits: &ram_core::packed_bits::PackedBits,
		train_targets: &[i64],
		train_negatives: &[i64],
		num_train: usize,
		num_negatives: usize,
		total_input_bits: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		class_weights: Option<&[u32]>,
		eval_input_bits: &ram_core::packed_bits::PackedBits,
		num_eval: usize,
		score_train: bool,
		chunk_budget_bytes: usize,
		memory_mode: u8,
	) -> Result<ChunkedVoteSums, String>
	{
		train_single_genome_chunked_scored_probe_with_budget(
			genomes_bits_flat,
			genomes_connections_flat,
			train_input_bits,
			train_targets,
			train_negatives,
			num_train,
			num_negatives,
			total_input_bits,
			empty_value,
			neuron_sample_rate,
			rng_seed,
			class_weights,
			eval_input_bits,
			num_eval,
			score_train.then_some(train_input_bits),
			chunk_budget_bytes,
			memory_mode,
		)
	}

	/// Body of the chunked eval-in-place trainer (see the wrappers above).
	#[allow(clippy::too_many_arguments)]
	fn train_single_genome_chunked_scored_probe_with_budget(
		genomes_bits_flat: &[usize],
		genomes_connections_flat: &[i64],
		train_input_bits: &ram_core::packed_bits::PackedBits,
		train_targets: &[i64],
		train_negatives: &[i64],
		num_train: usize,
		num_negatives: usize,
		total_input_bits: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		class_weights: Option<&[u32]>,
		eval_input_bits: &ram_core::packed_bits::PackedBits,
		num_eval: usize,
		train_probe_bits: Option<&ram_core::packed_bits::PackedBits>,
		chunk_budget_bytes: usize,
		memory_mode: u8,
	) -> Result<ChunkedVoteSums, String>
	{
		let num_probe_train = train_probe_bits.map_or(0, |b| b.num_rows());
		if !ram_core::neuron_memory::order_independent_training_enabled()
		{
			return Err(
				"eval-in-place requires WNN_ORDER_INDEPENDENT_TRAIN=1 (probe merges OI counters)"
					.to_string(),
			);
		}
		let n_total = genomes_bits_flat.len();
		let max_bits = genomes_bits_flat.iter().copied().max().unwrap_or(48);
		let cap_per_neuron = marker_capacity_for_train(num_train, max_bits, neuron_sample_rate);
		let bytes_per_neuron = cap_per_neuron.saturating_mul(16);
		let chunk_n = (chunk_budget_bytes / bytes_per_neuron.max(1))
			.max(1)
			.min(n_total);
		let num_chunks = (n_total + chunk_n - 1) / chunk_n;
		eprintln!(
		"[MARKER_CHUNK_SCORED] eval-in-place: {} n × {:.0} MB/n — {} chunked dispatches of ≤{} neurons, probing {} eval{} examples per chunk (sorted export SKIPPED)",
		n_total, bytes_per_neuron as f64 / 1e6, num_chunks, chunk_n, num_eval,
		if train_probe_bits.is_some() { format!(" + {} train", num_probe_train) } else { String::new() },
	);

		// Per-neuron connection prefix sums (same slicing as the export chunked path).
		let mut conn_prefix: Vec<usize> = Vec::with_capacity(n_total + 1);
		conn_prefix.push(0);
		for &b in genomes_bits_flat
		{
			conn_prefix.push(conn_prefix.last().unwrap() + b);
		}
		if *conn_prefix.last().unwrap() != genomes_connections_flat.len()
		{
			return Err(format!(
				"eval-in-place path: connections length {} != sum(bits) {}",
				genomes_connections_flat.len(),
				conn_prefix.last().unwrap()
			));
		}
		// IDS-50: the FULL genome's sampling keys; each chunk trains with its slice.
		let full_keys = crate::neuron_sample_key::keys_for_genome(genomes_bits_flat, &[n_total], genomes_connections_flat);

		let trainer = get_trainer()?;
		let device = trainer.device();
		let prober = crate::marker_probe::get_prober(device)?;

		// Probe-set buffers persist across chunks: votes accumulate atomically.
		// Both alias the host matrices (no u64 re-pack, no Metal copy).
		let eval_input = ram_core::metal_input_buffer::NoCopyInputBuffer::new(device, eval_input_bits);
		let (eval_buf, eval_words) = (eval_input.buffer(), eval_input_bits.words_per_row());
		let eval_votes_buf = crate::marker_probe::new_zeroed_vote_buffer(device, num_eval);
		let train_probe = train_probe_bits.map(|probe_bits| {
			let train_input = ram_core::metal_input_buffer::NoCopyInputBuffer::new(device, probe_bits);
			let train_votes_buf = crate::marker_probe::new_zeroed_vote_buffer(device, num_probe_train);
			(train_input, train_votes_buf, probe_bits.words_per_row())
		});

		// Chunk loop: train (table resident) → probe → free. Eval probes ALL
		// (example, neuron) pairs — sampling is train-only by design.
		let trace = crate::adaptive::gpu_batched_train_trace();
		let (mut t_train_ms, mut t_eval_ms, mut t_trainprobe_ms) = (0.0f64, 0.0f64, 0.0f64);
		let mut start = 0usize;
		while start < n_total
		{
			let end = (start + chunk_n).min(n_total);
			let chunk_bits = &genomes_bits_flat[start..end];
			let chunk_conns = &genomes_connections_flat[conn_prefix[start]..conn_prefix[end]];
			let chunk_neurons = [end - start];
			let t0 = std::time::Instant::now();
			let tb = train_batch_to_table(
				chunk_bits,
				&chunk_neurons,
				chunk_conns,
				1,
				1,
				train_input_bits,
				train_targets,
				train_negatives,
				num_train,
				num_negatives,
				total_input_bits,
				empty_value,
				neuron_sample_rate,
				rng_seed,
				class_weights,
				Some(&full_keys[start..end]),
				memory_mode,
				ram_core::cell_mode::WriteRule::Nudge,
				crate::train_knobs::TrainKnobs::from_env(),
			)?;
			t_train_ms += t0.elapsed().as_secs_f64() * 1000.0;
			let (markers_buf, keys_buf, values_buf) = tb
				.gpu_table
				.metal_buffers()
				.ok_or("eval-in-place: MarkerHashTable returned no Metal buffers")?;
			let t1 = std::time::Instant::now();
			prober.probe_accumulate(
				eval_buf,
				&tb.conn_buf,
				&tb.neuron_meta,
				&markers_buf,
				&keys_buf,
				&values_buf,
				&eval_votes_buf,
				num_eval,
				eval_words,
				1,
			)?;
			t_eval_ms += t1.elapsed().as_secs_f64() * 1000.0;
			if let Some((train_input, train_votes_buf, train_words)) = &train_probe
			{
				let t2 = std::time::Instant::now();
				prober.probe_accumulate(
					train_input.buffer(),
					&tb.conn_buf,
					&tb.neuron_meta,
					&markers_buf,
					&keys_buf,
					&values_buf,
					train_votes_buf,
					num_probe_train,
					*train_words,
					1,
				)?;
				t_trainprobe_ms += t2.elapsed().as_secs_f64() * 1000.0;
			}
			// tb drops here — chunk's 8 GB table freed before the next alloc.
			start = end;
		}
		if trace
		{
			eprintln!(
				"[EVAL_IN_PLACE_PHASES] train={:.0}ms eval_probe={:.0}ms({} ex) train_probe={:.0}ms({} ex)",
				t_train_ms,
				t_eval_ms,
				num_eval,
				t_trainprobe_ms,
				num_probe_train,
			);
		}

		Ok(ChunkedVoteSums {
			eval_scores: prober.votes_to_scores(&eval_votes_buf, num_eval, n_total),
			train_scores: train_probe
				.as_ref()
				.map(|(_, votes_buf, _)| prober.votes_to_scores(votes_buf, num_probe_train, n_total)),
		})
	}

	/// A trained-but-not-yet-exported batch: the resident GPU MarkerHashTable plus
	/// every piece of layout metadata the export loop (or the eval-in-place probe)
	/// needs. Produced by `train_batch_to_table`; consumed either by
	/// `export_trained_batch` (legacy sorted-export path) or by the probe-eval
	/// dispatch in `train_single_genome_chunked_scored_probe` (fused fitness path, which
	/// skips the export entirely).
	struct TrainedBatch
	{
		gpu_table: MarkerHashTable,
		/// Per-(genome, neuron) training metadata — the probe kernel reuses it
		/// verbatim (bits / conn_offset / slot_offset / slot_capacity / cluster_idx),
		/// so probe addressing + table regions are identical to training by
		/// construction.
		neuron_meta: Vec<NeuronTrainMeta>,
		/// The exact connections buffer the training kernel read (probe reuse).
		conn_buf: ram_core::mtl::Buffer,
		connections_i32: Vec<i32>,
		num_genomes: usize,
		num_clusters: usize,
		num_neurons_per_genome: usize,
		cluster_capacity: Vec<usize>,
		cluster_offset_in_genome: Vec<usize>,
		slots_per_genome: usize,
		genome_bpn_offsets: Vec<usize>,
		has_heterogeneous_bpn: bool,
		max_bits_in_batch: usize,
		conn_per_genome: usize,
		/// Needed by the export step: densifying a low-bits group must
		/// initialise untouched cells to the mode's empty word.
		memory_mode: u8,
		/// The resolved writer (`WriteRule::resolve`): the export merges
		/// duplicate slots per it (`SlotMerge::for_batch`).
		write_rule: ram_core::cell_mode::WriteRule,
		/// The knobs this batch trained under (the export reads the wF filter).
		knobs: crate::train_knobs::TrainKnobs,
	}

	impl TrainedBatch
	{
		/// Sorted per-neuron (keys, values, offsets, counts) of the first `n`
		/// neurons of genome 0 / cluster 0 — a single-cluster neuron chunk —
		/// with duplicate slots merged per the writer. No group layout, no
		/// densify: the caller assembles the full genome's export.
		fn single_cluster_ranges(&self, n: usize) -> (Vec<u64>, Vec<u8>, Vec<u32>, Vec<u32>)
		{
			let cap = self.cluster_capacity[0] as u32;
			let base = self.cluster_offset_in_genome[0] as u32;
			let slot_offsets: Vec<u32> = (0..n as u32).map(|i| base + i * cap).collect();
			let merge = crate::atomic_hashtable::SlotMerge::for_batch(self.write_rule, self.memory_mode, self.knobs.export_skip_wf);
			self.gpu_table.export_per_neuron(&slot_offsets, &vec![cap; n], merge)
		}
	}

	/// The original batched dispatch body. `chunk_sample_keys` (IDS-50): None =
	/// derive each neuron's sampling key from this dispatch's genomes; Some =
	/// a neuron chunk of a larger genome passes ITS slice of the full genome's
	/// keys (the duplicate ordinal is genome-scoped).
	/// Split 07/07/2026 into train_batch_to_table + export_trained_batch so the
	/// eval-in-place path can probe the resident table without materializing the
	/// sorted export.
	#[allow(clippy::too_many_arguments)]
	fn batched_train_core(
		genomes_bits_flat: &[usize],
		genomes_neurons_flat: &[usize],
		genomes_connections_flat: &[i64],
		num_genomes: usize,
		num_clusters: usize,
		train_input_bits: &ram_core::packed_bits::PackedBits,
		train_targets: &[i64],
		train_negatives: &[i64],
		num_train: usize,
		num_negatives: usize,
		total_input_bits: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		class_weights: Option<&[u32]>,
		chunk_sample_keys: Option<&[u32]>,
		memory_mode: u8,
		write_rule: ram_core::cell_mode::WriteRule,
	) -> Result<Vec<GenomeExport>, String>
	{
		if num_genomes == 0
		{
			return Ok(Vec::new());
		}
		let trace = crate::adaptive::gpu_batched_train_trace();
		let t_phase = std::time::Instant::now();
		let tb = train_batch_to_table(
			genomes_bits_flat,
			genomes_neurons_flat,
			genomes_connections_flat,
			num_genomes,
			num_clusters,
			train_input_bits,
			train_targets,
			train_negatives,
			num_train,
			num_negatives,
			total_input_bits,
			empty_value,
			neuron_sample_rate,
			rng_seed,
			class_weights,
			chunk_sample_keys,
			memory_mode,
			write_rule,
			crate::train_knobs::TrainKnobs::from_env(),
		)?;
		let t_after_train = t_phase.elapsed().as_secs_f64() * 1000.0;
		let exports = export_trained_batch(&tb, genomes_bits_flat, genomes_neurons_flat)?;
		if trace
		{
			eprintln!(
			"[GPU_BATCHED_TRACE]   export_per_neuron + GenomeExport build for {} genomes: {:.2}ms (wall_total={:.2}ms)",
			num_genomes,
			t_phase.elapsed().as_secs_f64() * 1000.0 - t_after_train,
			t_phase.elapsed().as_secs_f64() * 1000.0
		);
		}
		Ok(exports)
	}

	/// Steps 1-12 of the former batched_train_core: shape checks, capacity sizing,
	/// buffer builds and the training kernel dispatch. Returns the resident table
	/// + layout; the caller decides between sorted export and probe-eval.
	#[allow(clippy::too_many_arguments)]
	fn train_batch_to_table(
		genomes_bits_flat: &[usize],
		genomes_neurons_flat: &[usize],
		genomes_connections_flat: &[i64],
		num_genomes: usize,
		num_clusters: usize,
		train_input_bits: &ram_core::packed_bits::PackedBits,
		train_targets: &[i64],
		train_negatives: &[i64],
		num_train: usize,
		num_negatives: usize,
		total_input_bits: usize,
		empty_value: f32,
		neuron_sample_rate: f32,
		rng_seed: u64,
		class_weights: Option<&[u32]>,
		chunk_sample_keys: Option<&[u32]>,
		memory_mode: u8,
		write_rule: ram_core::cell_mode::WriteRule,
		knobs: crate::train_knobs::TrainKnobs,
	) -> Result<TrainedBatch, String>
	{
		if num_genomes == 0
		{
			return Err("train_batch_to_table requires at least one genome".to_string());
		}

		// Cooperative SIGTERM cancellation (added 31/05/2026): if cancel is set
		// before we even begin the big Metal training dispatch, bail immediately
		// with an Err. The caller (cpu_one_genome in adaptive::evaluate_genomes_*)
		// falls through to its own cancel check on the dense fallback path, then
		// returns a default GenomeExport so the outer batch loop short-circuits.
		if ram_core::cancel::check_cancel()
		{
			return Err("cancelled".to_string());
		}

		// Verify uniform per-cluster neuron counts (need same neurons_per_cluster[]
		// shape across all genomes for the batched kernel to use a single dispatch).
		let first_neurons_per_cluster = &genomes_neurons_flat[0..num_clusters];
		let first_total_neurons: usize = first_neurons_per_cluster.iter().sum();
		for g in 1..num_genomes
		{
			let base = g * num_clusters;
			let this_npc = &genomes_neurons_flat[base..base + num_clusters];
			if this_npc != first_neurons_per_cluster
			{
				return Err(format!(
					"non-uniform neurons_per_cluster across batch: genome[0]={:?}, genome[{}]={:?}",
					first_neurons_per_cluster, g, this_npc
				));
			}
			let _ = first_total_neurons;
		}

		let num_neurons_per_genome = first_total_neurons;
		// total conns per genome = sum of bits across that genome's neurons
		// (must also be uniform — verify by sampling first vs rest)
		let mut conn_per_genome_max = 0usize;
		let mut genome_bpn_offsets: Vec<usize> = Vec::with_capacity(num_genomes + 1);
		genome_bpn_offsets.push(0);
		for g in 0..num_genomes
		{
			let bpn_start = genome_bpn_offsets[g];
			let bpn_end = bpn_start + num_neurons_per_genome;
			let conn_total: usize = genomes_bits_flat[bpn_start..bpn_end].iter().sum();
			conn_per_genome_max = conn_per_genome_max.max(conn_total);
			genome_bpn_offsets.push(bpn_end);
		}

		// Detect heterogeneity (within or across genomes). When detected, the
		// training kernel still works correctly (each NeuronTrainMeta carries its
		// own `bits` field), but the export.connections layout must be PADDED to
		// N × max_bits to match what downstream evaluate_group_sparse_gpu expects.
		// CPU per-genome path uses reorganize_connections_for_gpu for this; we do
		// the equivalent padding inline below.
		//
		// has_heterogeneous_bpn is true if ANY genome has non-uniform bpn within
		// itself OR if genomes differ in their max bits. Both cases require the
		// padded-export path.
		let mut has_heterogeneous_bpn = false;
		let mut max_bits_in_batch: usize = 0;
		for g in 0..num_genomes
		{
			let bpn_start = genome_bpn_offsets[g];
			let bpn_end = bpn_start + num_neurons_per_genome;
			let slice = &genomes_bits_flat[bpn_start..bpn_end];
			if let (Some(&mn), Some(&mx)) = (slice.iter().min(), slice.iter().max())
			{
				if mn != mx
				{
					has_heterogeneous_bpn = true;
				}
				max_bits_in_batch = max_bits_in_batch.max(mx);
			}
		}
		// Also detect heterogeneity across genomes (different max bits per genome)
		if !has_heterogeneous_bpn && num_genomes > 1
		{
			let g0_max: usize = genomes_bits_flat[0..num_neurons_per_genome]
				.iter()
				.copied()
				.max()
				.unwrap_or(0);
			for g in 1..num_genomes
			{
				let bpn_start = genome_bpn_offsets[g];
				let bpn_end = bpn_start + num_neurons_per_genome;
				let g_max: usize = genomes_bits_flat[bpn_start..bpn_end]
					.iter()
					.copied()
					.max()
					.unwrap_or(0);
				if g_max != g0_max
				{
					has_heterogeneous_bpn = true;
					break;
				}
			}
		}

		// conn_per_genome: the total connection slots per genome that we'll lay out
		// in the connections_i32 buffer. For uniform bpn, this equals sum(bpn) per
		// genome (unpadded — fast path, no padding needed). For heterogeneous bpn,
		// we pad to N × max_bits_in_batch so each neuron has a fixed stride.
		let conn_per_genome: usize = if has_heterogeneous_bpn
		{
			num_neurons_per_genome * max_bits_in_batch
		}
		else
		{
			// Uniform case: verify sum(bpn) is the same across genomes (sanity)
			let bpn_start = genome_bpn_offsets[0];
			let bpn_end = bpn_start + num_neurons_per_genome;
			let total: usize = genomes_bits_flat[bpn_start..bpn_end].iter().sum();
			for g in 1..num_genomes
			{
				let bpn_start = genome_bpn_offsets[g];
				let bpn_end = bpn_start + num_neurons_per_genome;
				let t: usize = genomes_bits_flat[bpn_start..bpn_end].iter().sum();
				if t != total
				{
					return Err(format!(
						"non-uniform conn_per_genome (uniform path): genome[0]={}, genome[{}]={}",
						total, g, t
					));
				}
			}
			total
		};
		let _ = conn_per_genome_max;

		// B5g: per-cluster slot capacity based on actual cluster participation.
		//
		// For each example, exactly one cluster (the target) does a positive nudge
		// and `num_negatives` other clusters do negative nudges. With sparse
		// negative sampling (num_negatives < num_clusters - 1), some clusters see
		// fewer examples than others — minority clusters need less capacity.
		//
		// Compute the actual per-cluster example count by walking train_targets
		// + train_negatives. Single-cluster reduces to the previous B8 behavior
		// exactly (cluster 0 sees all num_train examples).
		let max_bits = genomes_bits_flat.iter().copied().max().unwrap_or(48);
		let cluster_example_count: Vec<usize> = {
			let mut counts = vec![0usize; num_clusters];
			// BINARY (classical WiSARD) writes ONLY the TRUE direction — FALSE-
			// direction participants are skipped pre-claim (marker_train.metal:241).
			// Sizing capacity on all num_train (legacy) over-allocated the marker
			// table ~1/positive_rate (single) / ~1+num_negatives (multi) — the
			// BINARY GPU-buffer bloat. Safe: distinct written addrs ≤ positives.
			// Keyed on the WRITER, not the mode: BINARY under the per-flow vote
			// selector writes BOTH directions (a −w tally) and needs full sizing.
			let is_binary = write_rule == ram_core::cell_mode::WriteRule::Set;
			if num_clusters == 1
			{
				counts[0] = if is_binary
				{
					train_targets[..num_train]
						.iter()
						.filter(|&&t| t == 1)
						.count()
				}
				else
				{
					num_train
				};
			}
			else
			{
				for ex_idx in 0..num_train
				{
					let target = train_targets[ex_idx] as usize;
					if target < num_clusters
					{
						counts[target] += 1;
					}
					if !is_binary && num_negatives > 0
					{
						let neg_start = ex_idx * num_negatives;
						for k in 0..num_negatives
						{
							let nc = train_negatives[neg_start + k] as usize;
							if nc < num_clusters && nc != target
							{
								counts[nc] += 1;
							}
						}
					}
				}
			}
			counts
		};

		// Per-cluster slot capacity (using the same sample-rate-aware formula
		// from B8 applied per cluster).
		let cluster_capacity: Vec<usize> = cluster_example_count
			.iter()
			.map(|&n| marker_capacity_for_train(n, max_bits, neuron_sample_rate))
			.collect();

		// Per-genome size = sum over clusters of (neurons_per_cluster * cluster_cap).
		// Per-cluster offset within a genome = cumulative size of prior clusters.
		let mut cluster_offset_in_genome: Vec<usize> = Vec::with_capacity(num_clusters + 1);
		cluster_offset_in_genome.push(0);
		let mut running = 0usize;
		for c in 0..num_clusters
		{
			running += first_neurons_per_cluster[c] * cluster_capacity[c];
			cluster_offset_in_genome.push(running);
		}
		let slots_per_genome = running;
		let total_slots = num_genomes * slots_per_genome;

		// For single-cluster (most production), slot_capacity_per_neuron is
		// still uniform — keep a scalar shadow for downstream code paths that
		// need a representative value (trace output, error messages).
		let slot_capacity_per_neuron = cluster_capacity[0];

		// Memory budget check: each slot = 16 B (marker u32 + key u64 + value u32).
		// (BATCH_MEMORY_BUDGET hoisted to module scope 07/07/2026 so the
		// eval-in-place eligibility check can reuse the identical threshold.)
		let total_buffer_bytes = total_slots.saturating_mul(16);
		if total_buffer_bytes > BATCH_MEMORY_BUDGET
		{
			return Err(format!(
			"{} {:.2} GB (cap/n={}, n={}/genome, g={}), exceeds {} GB budget — fall back to per-genome path",
			BUDGET_ERR_PREFIX,
			total_buffer_bytes as f64 / 1e9,
			slot_capacity_per_neuron,
			num_neurons_per_genome,
			num_genomes,
			BATCH_MEMORY_BUDGET / 1024 / 1024 / 1024
		));
		}
		// OI slots hold packed counters — they MUST start at OI_INITIAL (0):
		// the legacy cell default (1 = QUAD_WEAK_FALSE) reads as net=+1, adding
		// a phantom +1 to every trained cell's tally (skews weak-cell binning
		// one bin toward TRUE, and compounds per duplicate slot under merge).
		// Found 07/07/2026 by the oi_z_parity net-sum audit. Legacy mode keeps
		// the cell default.
		//
		// The OI decision is the SAME predicate the kernel's `oi_mode` flag uses
		// (`order_independent_training_active`: env AND `CellMode::uses_oi_counters`),
		// so a slot is zeroed to OI_INITIAL iff the kernel will treat it as a
		// counter. Otherwise the mode's own untrained cell (`default_cell_for_mode`
		// — the one table on `CellMode`): TERNARY/PLN → EMPTY(2) (claimed-but-
		// unwritten shouldn't occur — every claim writes — so it exports
		// harmlessly), BINARY → FALSE(0) (FALSE-direction work is skipped
		// pre-claim), QUAD_*/QSR legacy → WEAK_FALSE(1). Before 16/09/2026 the
		// OI arm keyed on the env var alone while the trainer gate below keyed on
		// `== QUAD_WEIGHTED`, so QSR got OI_INITIAL slots under a legacy trainer.
		// 16/10/2026: the per-flow vote writer also accumulates in the packed
		// counters (`CounterBin::for_training`), so its slots start at
		// OI_INITIAL too — a ternary EMPTY(2) default would read as net=+2.
		let counters = ram_core::cell_mode::CounterBin::for_training(write_rule, memory_mode);
		let default_value: u8 = if counters.is_some()
		{
			ram_core::neuron_memory::OI_INITIAL as u8
		}
		else
		{
			ram_core::metal_sparse::default_cell_for_mode(memory_mode) as u8
		};
		let _ = empty_value;

		let trace = crate::adaptive::gpu_batched_train_trace();
		let t_phase = std::time::Instant::now();
		if trace
		{
			eprintln!(
			"[GPU_BATCHED_TRACE] capacity: max_bits={} cap/n={} slots/genome={} total_slots={} buffer_size={:.2}GB",
			max_bits, slot_capacity_per_neuron,
			slots_per_genome, total_slots,
			total_buffer_bytes as f64 / 1e9
		);
		}

		let trainer = get_trainer()?;
		let device = trainer.device();

		// Allocate the genome-batch's flat marker hashtable
		let gpu_table = MarkerHashTable::new_metal(device, total_slots, default_value);
		let (markers_buf, keys_buf, values_buf) = gpu_table
			.metal_buffers()
			.ok_or("MarkerHashTable returned no Metal buffers")?;
		if trace
		{
			eprintln!(
			"[GPU_BATCHED_TRACE] batched_train_offspring: trainer+hashtable alloc={:.2}ms total_slots={} default_value={}",
			t_phase.elapsed().as_secs_f64() * 1000.0, total_slots, default_value
		);
		}
		let t_after_alloc = t_phase.elapsed().as_secs_f64() * 1000.0;

		// The train matrix IS the kernel's u64 word layout (PackedBits stores
		// rows 8-byte padded in page-aligned memory since 13/10/2026): the GPU
		// reads it in place — no u64 re-pack, no Metal copy (6.9 GB each per
		// dispatch at 46M rows).
		let words_per_example = train_input_bits.words_per_row();

		// Pre-compute per-neuron cluster_idx within a genome by walking the
		// uniform `first_neurons_per_cluster[]` shape. neuron n in genome g
		// belongs to the cluster c such that prefix-sum(neurons_per_cluster[0..c])
		// <= n < prefix-sum(neurons_per_cluster[0..=c]).
		let mut neuron_cluster_within_genome: Vec<u32> = Vec::with_capacity(num_neurons_per_genome);
		for (c, &npc) in first_neurons_per_cluster.iter().enumerate()
		{
			for _ in 0..npc
			{
				neuron_cluster_within_genome.push(c as u32);
			}
		}
		debug_assert_eq!(neuron_cluster_within_genome.len(), num_neurons_per_genome);

		// Build per-(genome, neuron) NeuronTrainMeta.
		// slot_offset = genome_g_base + cluster_offset_in_genome[c] + n_local * cluster_capacity[c]
		// where n_local is the neuron's index WITHIN its cluster.
		//
		// conn_offset semantics differ by path:
		//   - Uniform path (has_heterogeneous_bpn=false): contiguous, += actual bits
		//     after each neuron. Total per genome = sum(bpn) = conn_per_genome.
		//   - Heterogeneous path: per-neuron stride of max_bits_in_batch. Each
		//     neuron reads its `bits` actual connections; the kernel ignores the
		//     remaining (max_bits - bits) padding slots (filled with -1 below).
		//     Total per genome = N × max_bits_in_batch = conn_per_genome.
		let mut neuron_meta: Vec<NeuronTrainMeta> =
			Vec::with_capacity(num_genomes * num_neurons_per_genome);
		for g in 0..num_genomes
		{
			let bpn_start = genome_bpn_offsets[g];
			let genome_base = g * slots_per_genome;
			let mut local_conn_offset: u32 = 0;
			// Walk neurons within this genome by cluster
			let mut n_in_genome = 0usize;
			for c in 0..num_clusters
			{
				let cap_c = cluster_capacity[c];
				let n_in_cluster = first_neurons_per_cluster[c];
				let cluster_base = genome_base + cluster_offset_in_genome[c];
				for n_local in 0..n_in_cluster
				{
					let bits = genomes_bits_flat[bpn_start + n_in_genome] as u32;
					neuron_meta.push(NeuronTrainMeta {
						bits,
						conn_offset: local_conn_offset,
						slot_offset: (cluster_base + n_local * cap_c) as u32,
						slot_capacity: cap_c as u32,
						cluster_idx: c as u32,
						sample_key: 0, // set from the connections below (IDS-50)
					});
					// Heterogeneous: fixed stride of max_bits per neuron.
					// Uniform: increment by actual bits (compact, sum(bpn) total).
					local_conn_offset += if has_heterogeneous_bpn
					{
						max_bits_in_batch as u32
					}
					else
					{
						bits
					};
					n_in_genome += 1;
				}
			}
			debug_assert_eq!(n_in_genome, num_neurons_per_genome);
		}
		// neuron_cluster_within_genome is now redundant (cluster_idx set above);
		// drop it to silence unused warning if previously bound.
		let _ = neuron_cluster_within_genome;

		// Build flat connections (i32 for GPU). Genomes laid out contiguously.
		//
		// Uniform path: connections_i32 is sum(bpn) per genome (unpadded).
		// Heterogeneous path: connections_i32 is N × max_bits per genome (padded);
		// each neuron's actual bits are placed in the first `bits` slots, the
		// remaining (max_bits - bits) slots are -1 sentinels. The kernel reads
		// only `bits` slots per neuron via NeuronTrainMeta.bits and ignores the
		// padding. The padded layout also matches what downstream
		// evaluate_group_sparse_gpu expects (ConfigGroup.conn_size = N × max_bits).
		let provided_connections = !genomes_connections_flat.is_empty();
		let connections_i32: Vec<i32> = if provided_connections
		{
			// Caller passes unpadded layout (per-genome stride = sum(bpn) per
			// that genome). If we're on the heterogeneous path, we need to repack
			// into padded layout. If uniform, sum(bpn) == conn_per_genome so we
			// can pass through.
			if has_heterogeneous_bpn
			{
				// Repack: caller's buffer is laid out as concatenated unpadded
				// per-genome connection blocks. Length = sum_g(sum_n(bpn[g][n])).
				let mut out = vec![-1i32; num_genomes * conn_per_genome];
				let mut src_offset: usize = 0;
				for g in 0..num_genomes
				{
					let bpn_start = genome_bpn_offsets[g];
					for n in 0..num_neurons_per_genome
					{
						let bits = genomes_bits_flat[bpn_start + n];
						let dst_offset = g * conn_per_genome + n * max_bits_in_batch;
						for k in 0..bits
						{
							out[dst_offset + k] = genomes_connections_flat[src_offset + k] as i32;
						}
						src_offset += bits;
					}
				}
				out
			}
			else
			{
				// Uniform: caller's buffer length must equal num_genomes * conn_per_genome
				assert_eq!(
					genomes_connections_flat.len(),
					num_genomes * conn_per_genome,
					"connections layout mismatch (uniform path)"
				);
				genomes_connections_flat.iter().map(|&c| c as i32).collect()
			}
		}
		else
		{
			// Generate random connections per-genome. For heterogeneous, fill only
			// the first `bits` slots per neuron; rest stays -1.
			use rand::{Rng, SeedableRng};
			let mut all = vec![-1i32; num_genomes * conn_per_genome];
			for g in 0..num_genomes
			{
				let mut rng = rand::rngs::SmallRng::seed_from_u64((g * 12345) as u64);
				if has_heterogeneous_bpn
				{
					let bpn_start = genome_bpn_offsets[g];
					for n in 0..num_neurons_per_genome
					{
						let bits = genomes_bits_flat[bpn_start + n];
						let dst_offset = g * conn_per_genome + n * max_bits_in_batch;
						for k in 0..bits
						{
							all[dst_offset + k] = rng.gen_range(0..total_input_bits as i64) as i32;
						}
					}
				}
				else
				{
					for k in 0..conn_per_genome
					{
						all[g * conn_per_genome + k] = rng.gen_range(0..total_input_bits as i64) as i32;
					}
				}
			}
			all
		};

		assign_sample_keys(
			&mut neuron_meta,
			&connections_i32,
			num_genomes,
			num_neurons_per_genome,
			conn_per_genome,
			neuron_sample_rate,
			chunk_sample_keys,
		)?;

		// Metal buffers (the input aliases train_input_bits; dropped at return,
		// after trainer.train has waited for the dispatch to complete)
		let packed_input = ram_core::metal_input_buffer::NoCopyInputBuffer::new(device, train_input_bits);
		let packed_buf = packed_input.buffer();
		let conn_buf = device.new_buffer_with_data(
			connections_i32.as_ptr() as *const _,
			(connections_i32.len() * 4) as u64,
			MTLResourceOptions::StorageModeShared,
		);
		let targets_buf = device.new_buffer_with_data(
			train_targets.as_ptr() as *const _,
			(train_targets.len() * 8) as u64,
			MTLResourceOptions::StorageModeShared,
		);
		let negs_storage = if train_negatives.is_empty()
		{
			vec![0i64]
		}
		else
		{
			train_negatives.to_vec()
		};
		let negs_buf = device.new_buffer_with_data(
			negs_storage.as_ptr() as *const _,
			(negs_storage.len() * 8) as u64,
			MTLResourceOptions::StorageModeShared,
		);
		let num_classes_effective = num_clusters.max(2);
		let cw_storage: Vec<u32> = class_weights
			.map(|cw| cw.to_vec())
			.unwrap_or_else(|| vec![1; num_classes_effective]);

		// B10: example-axis chunking. Splits the per-(genome, neuron) example
		// loop across multiple threads when ng × n is too small to saturate
		// the GPU. Atomic CAS handles slot contention.
		//
		// Heuristic tuning (15/05/2026 empirical, M4 Max 40-core GPU):
		//   - GPU_BUSY_THRESHOLD=640: don't chunk if ng×n is already at half
		//     of GPU target. Avoids contention overhead when GPU is already busy.
		//   - GPU_TARGET_THREADS=1280: target total threads for saturation.
		//   - MAX_EXAMPLE_CHUNKS=8: chunking past 8 hurts more than helps
		//     (CAS contention on shared slot region dominates).
		// Only chunk when ng×n is well below the GPU's effective parallel
		// capacity. At ng×n ≥ 320 the kernel already gets enough work per
		// thread that the contention from chunking exceeds the benefit.
		//
		// 08/11/2026: the legacy clamped nudge (non-OI QUAD family) no longer
		// chunks at all — see the z = 1 arm below. The heuristic now only
		// documents the history; GPU_TARGET_THREADS stays for the trace line.
		const GPU_TARGET_THREADS: u64 = 1280;
		let ng_n_product = (num_genomes as u64) * (num_neurons_per_genome as u64);
		// OI gating for the batched Metal path (hoisted above the chunk heuristic
		// — the z-axis policy depends on it). OI exists for the 4-state nudging
		// family (QUAD_WEIGHTED / QUAD_BINARY / QSR — `CellMode::uses_oi_counters`);
		// TERNARY/BINARY use lattice writes that are order-independent natively
		// (12/07/2026 GPU-train generalization). 16/09/2026: was a literal
		// `== QUAD_WEIGHTED`, which dropped QSR to the legacy clamped-nudge
		// trainer and its z<=8 / z=1 chunk policy (~12x slower).
		let use_oi = counters == Some(ram_core::cell_mode::CounterBin::Oi);
		// High z is exact whenever the export MERGES duplicate-key claims:
		// OI counters, the vote tally (`SlotMerge::Votes`) AND the lattice/set
		// writers (TERNARY/PLN/BINARY, `SlotMerge::Lattice` since 12/10/2026 —
		// `lattice_z_parity_with_collisions`). 21/10/2026: this was
		// `counters.is_some()`, so lattice/set never got the high-z policy and
		// ran at z = 1 (one thread per neuron walking all examples: ~1.16 s per
		// 500-neuron genome vs ~0.12 s for QUAD at 900 neurons, IDS-40).
		let high_z_exact = crate::atomic_hashtable::SlotMerge::for_batch(write_rule, memory_mode, knobs.export_skip_wf).merges_duplicates();
		// WNN_EXAMPLE_CHUNKS (via `knobs`) overrides the z heuristic.
		let env_chunks = knobs.example_chunks;
		// Occupancy fix 07/07/2026: the old MAX_EXAMPLE_CHUNKS=8 cap left the
		// neuron-chunked single-genome path at 256 threads — latency-bound on
		// big hash tables (34s/dispatch; z=1024 measured 30× faster). High z is
		// exact in OI mode AND for the lattice/set writers (TERNARY/PLN/BINARY):
		// duplicate-key claims from concurrent inserts are merged at export
		// (oi_merge / lattice join — `SlotMerge`, since 12/10/2026 for the
		// lattice). Only the unmerged legacy clamped nudge keeps the old tuned
		// heuristic (z <= 8).
		const OI_TARGET_THREADS: u64 = 32768;
		const OI_MAX_EXAMPLE_CHUNKS: u64 = 1024;
		let num_example_chunks: u32 = if let Some(z) = env_chunks
		{
			z
		}
		else if high_z_exact
		{
			if ng_n_product == 0 || ng_n_product >= OI_TARGET_THREADS
			{
				1
			}
			else
			{
				let raw = (OI_TARGET_THREADS + ng_n_product - 1) / ng_n_product;
				// Keep ≥256 examples per thread so tiny datasets don't shred
				// into degenerate slices.
				let work_cap = ((num_train as u64) / 256).max(1).next_power_of_two();
				raw
					.next_power_of_two()
					.min(OI_MAX_EXAMPLE_CHUNKS)
					.min(work_cap) as u32
			}
		}
		else
		{
			// The legacy clamped nudge is NOT commutative (+1,+1,+1,-1 from
			// WEAK_FALSE ends at WEAK_TRUE; -1,+1,+1,+1 ends at TRUE), and nothing
			// merges duplicate claims: with z <= 8 threads per neuron the cells
			// depended on GPU scheduling. z = 1 walks each neuron's examples in
			// order — deterministic, and equal to the CPU trainer's example-order
			// result (`legacy_nudge_determinism_tests`). Production IDS flows train
			// OI (order-independent) and never take this arm.
			1
		};
		if trace
		{
			eprintln!(
				"[GPU_BATCHED_TRACE] B10: ng×n={} chunks={} (target_threads={})",
				ng_n_product, num_example_chunks, GPU_TARGET_THREADS
			);
		}

		let params = TrainParams {
			num_examples: num_train as u32,
			// Multi-cluster: pass actual num_negatives so the kernel walks
			// train_negatives[ex_idx][k]. Single-cluster: keep 0 (kernel skips
			// the negative loop entirely on the single_cluster path).
			num_negatives: if num_clusters == 1
			{
				0
			}
			else
			{
				num_negatives as u32
			},
			num_neurons: num_neurons_per_genome as u32,
			num_genomes: num_genomes as u32,
			words_per_example: words_per_example as u32,
			num_classes: num_classes_effective as u32,
			memory_mode: memory_mode as u32,
			single_cluster: if num_clusters == 1 { 1 } else { 0 },
			normal_class: 0,
			conn_stride: conn_per_genome as u32,
			neuron_sample_rate,
			// CPU uses u64 rng_seed; only low 32 bits used by the sampling hash
			// (matches xorshift32). Truncate consistently.
			rng_seed: (rng_seed as u32),
			num_example_chunks,
			oi_mode: if use_oi { 1 } else { 0 },
			// Set per-chunk inside the host loop below (in MarkerTrainer::train).
			example_offset: 0,
			examples_in_dispatch: num_train as u32,
			vote_write: write_rule.is_vote() as u32,
			vote_own_weight: write_rule.vote_share().map_or(1, |s| s.own()),
			vote_other_weight: write_rule.vote_share().map_or(1, |s| s.other()),
		};

		let t_pre_train = t_phase.elapsed().as_secs_f64() * 1000.0;
		if trace
		{
			eprintln!(
				"[GPU_BATCHED_TRACE]   meta+buf+conn build={:.2}ms (about to enter MarkerTrainer::train)",
				t_pre_train - t_after_alloc
			);
		}
		trainer.train(
			packed_buf,
			&conn_buf,
			&neuron_meta,
			&targets_buf,
			&negs_buf,
			&cw_storage,
			params,
			&markers_buf,
			&keys_buf,
			&values_buf,
		)?;
		// OI: no commit pass — slots keep RAW packed counters; the export merges
		// duplicate keys (high-z concurrent claims) and bins to cells in one go
		// (and the probe-eval path merges them inline on GPU).
		if trace
		{
			eprintln!(
				"[GPU_BATCHED_TRACE]   trainer.train returned (wall={:.2}ms since start)",
				t_phase.elapsed().as_secs_f64() * 1000.0
			);
		}

		Ok(TrainedBatch {
			gpu_table,
			memory_mode,
			write_rule,
			neuron_meta,
			conn_buf,
			connections_i32,
			num_genomes,
			num_clusters,
			num_neurons_per_genome,
			cluster_capacity,
			cluster_offset_in_genome,
			slots_per_genome,
			genome_bpn_offsets,
			has_heterogeneous_bpn,
			max_bits_in_batch,
			conn_per_genome,
			knobs,
		})
	}

	/// IDS-50: write each neuron's sampling key (its IDENTITY) into the meta the
	/// kernel reads. Only at rate < 1 — at rate 1.0 the kernel never reads it
	/// (keys stay 0; bit-identical). `given` = a neuron chunk's slice of its
	/// full genome's keys; otherwise derived per genome from the exact i32
	/// connections the kernel addresses with (genome-relative `conn_offset`).
	fn assign_sample_keys(
		neuron_meta: &mut [NeuronTrainMeta],
		connections_i32: &[i32],
		num_genomes: usize,
		num_neurons_per_genome: usize,
		conn_per_genome: usize,
		neuron_sample_rate: f32,
		given: Option<&[u32]>,
	) -> Result<(), String>
	{
		if neuron_sample_rate >= 1.0
		{
			return Ok(());
		}
		if let Some(keys) = given
		{
			if num_genomes != 1 || keys.len() != num_neurons_per_genome
			{
				return Err(format!("chunk sample keys: {} keys for {} genomes x {} neurons", keys.len(), num_genomes, num_neurons_per_genome));
			}
			neuron_meta.iter_mut().zip(keys).for_each(|(m, &k)| m.sample_key = k);
			return Ok(());
		}
		for (g, metas) in neuron_meta.chunks_mut(num_neurons_per_genome.max(1)).enumerate()
		{
			let base = g * conn_per_genome;
			let mut builder = crate::neuron_sample_key::SampleKeyBuilder::new();
			for m in metas.iter_mut()
			{
				let lo = base + m.conn_offset as usize;
				let conns = &connections_i32[lo..lo + m.bits as usize];
				m.sample_key = builder.key(m.cluster_idx, m.bits, conns.iter().map(|&c| c as i64));
			}
		}
		Ok(())
	}

	/// Step 13 of the former batched_train_core: walk the resident table and build
	/// one `GenomeExport` per genome (sorted sparse export + reorganized
	/// connections). Byte-identical output to the pre-split code.
	fn export_trained_batch(
		tb: &TrainedBatch,
		genomes_bits_flat: &[usize],
		genomes_neurons_flat: &[usize],
	) -> Result<Vec<GenomeExport>, String>
	{
		let TrainedBatch {
			gpu_table,
			connections_i32,
			num_genomes,
			num_clusters,
			num_neurons_per_genome,
			cluster_capacity,
			cluster_offset_in_genome,
			slots_per_genome,
			genome_bpn_offsets,
			has_heterogeneous_bpn,
			max_bits_in_batch,
			conn_per_genome,
			memory_mode,
			write_rule,
			knobs,
			..
		} = tb;
		let (num_genomes, num_clusters, num_neurons_per_genome) =
			(*num_genomes, *num_clusters, *num_neurons_per_genome);
		let memory_mode = *memory_mode;
		let (slots_per_genome, has_heterogeneous_bpn, max_bits_in_batch, conn_per_genome) = (
			*slots_per_genome,
			*has_heterogeneous_bpn,
			*max_bits_in_batch,
			*conn_per_genome,
		);

		// Duplicate-key slots (concurrent GPU claims) merge per the writer:
		// OI counters, the lattice join (TERNARY/PLN/BINARY), or unmerged.
		let merge = crate::atomic_hashtable::SlotMerge::for_batch(*write_rule, memory_mode, knobs.export_skip_wf);

		// Build per-genome GenomeExport from the flat buffer
		let mut exports: Vec<GenomeExport> = Vec::with_capacity(num_genomes);
		for g in 0..num_genomes
		{
			let bpn_start = genome_bpn_offsets[g];
			let neurons_slice = &genomes_neurons_flat[g * num_clusters..(g + 1) * num_clusters];
			let bpn_slice = &genomes_bits_flat[bpn_start..bpn_start + num_neurons_per_genome];

			// Per-cluster max bits → groups. Multi-group supported since
			// 11/07/2026 (was V1 single-group with an Err fallback): the trained
			// slot layout is PER-CLUSTER (cluster_offset_in_genome /
			// cluster_capacity — group structure never touched training), so
			// groups only matter here, at export: each group emits its clusters'
			// neuron regions as its own SparseGpuExport in group-local order.
			// This is what K-cluster multiclass genomes produce (per-cluster
			// neurons/bits evolve independently → several (neurons, bits)
			// buckets); single-group genomes walk the exact same code and yield
			// the same export as before.
			let bits_per_cluster = per_cluster_max_bits(bpn_slice, neurons_slice);
			let groups: Vec<ConfigGroup> = build_groups(&bits_per_cluster, neurons_slice);

			// Per-neuron slot offsets/capacities, group by group.
			// Layout mirrors NeuronTrainMeta construction above:
			//   slot[n] = g * slots_per_genome + cluster_offset_in_genome[c]
			//           + n_local * cluster_capacity[c]
			// Within a group, each cluster contributes group.neurons slots (the
			// padded layout eval expects); coalesced groups pad clusters with
			// fewer actual neurons using capacity-0 regions, which
			// export_per_neuron turns into count-0 entries.
			let genome_base = g * slots_per_genome;
			let mut group_info: Vec<(bool, usize, Vec<usize>)> = Vec::with_capacity(groups.len());
			let mut sparse_exports: Vec<SparseGpuExport> = Vec::with_capacity(groups.len());
			let mut dense_exports: Vec<Vec<i64>> = Vec::new();
			let mut dense_coverage: Vec<Vec<u64>> = Vec::new();
			for group in groups.iter()
			{
				let group_neuron_count = group.total_neurons();
				let mut slot_offsets: Vec<u32> = Vec::with_capacity(group_neuron_count);
				let mut slot_capacities: Vec<u32> = Vec::with_capacity(group_neuron_count);
				for (local_idx, &c) in group.cluster_ids.iter().enumerate()
				{
					let actual_n = group
						.actual_neurons
						.as_ref()
						.map_or(group.neurons, |a| a[local_idx] as usize);
					let cap_c = cluster_capacity[c] as u32;
					let cluster_base = (genome_base + cluster_offset_in_genome[c]) as u32;
					for n_local in 0..group.neurons
					{
						if n_local < actual_n
						{
							slot_offsets.push(cluster_base + (n_local as u32) * cap_c);
							slot_capacities.push(cap_c);
						}
						else
						{
							slot_offsets.push(0);
							slot_capacities.push(0);
						}
					}
				}

				let (keys, values, offsets, counts) =
					gpu_table.export_per_neuron(&slot_offsets, &slot_capacities, merge);

				// Store DENSE below the threshold. A hash export at b=4 costs
				// ~152 B/neuron against the dense array's 4 B and turns an O(1)
				// indexed read into an O(log n) binary search; the crossover is
				// almost exactly SPARSE_THRESHOLD. Densifying also yields the
				// coverage bitmap, which is what lets coverage-aware scoring
				// work at low bits — a dense word array cannot otherwise
				// express "this cell was never addressed".
				if group.bits <= crate::adaptive::SPARSE_THRESHOLD
				{
					let (words, coverage) = crate::adaptive::eval_export::densify_sparse_export(
						&keys, &values, &offsets, &counts,
						group_neuron_count, group.bits, memory_mode,
					);
					group_info.push((false, dense_exports.len(), group.cluster_ids.clone()));
					dense_exports.push(words);
					dense_coverage.push(coverage);
				}
				else
				{
					group_info.push((true, sparse_exports.len(), group.cluster_ids.clone()));
					sparse_exports.push(SparseGpuExport {
						keys,
						values,
						offsets,
						counts,
						num_neurons: group_neuron_count,
					});
				}
			}

			// The downstream evaluate_group_sparse_gpu expects export.connections in
			// the "PREFIX-pad with -1, real connections at END" layout produced by
			// reorganize_connections_for_gpu (see adaptive.rs:914). Our internal
			// connections_i32 layout differs:
			//   - Uniform path: sum(bpn) per genome, no padding
			//   - Heterogeneous path: N × max_bits per genome, with PREFIX zeros
			//     followed by real conns? No — actually we wrote real conns at the
			//     FRONT (0..bits) and padding at the END. The GPU shader's address
			//     bit i = (max_bits-1-i) means it reads from the END first.
			// So in BOTH cases we need to produce the same end-padded layout as
			// reorganize_connections_for_gpu (real conns at slots [pad..max_bits]).
			// Easiest: always call reorganize_connections_for_gpu here on the
			// unpadded source (it is group-aware: output is group-major at each
			// group's conn_offset).
			// Rebuild unpadded source for THIS genome (one slice from caller's input
			// or regenerate from our connections_i32 by trimming padding).
			let connections_genome: Vec<i64> = if has_heterogeneous_bpn
			{
				// Build an unpadded i64 slice from our padded i32 layout, then
				// hand to reorganize_connections_for_gpu to apply PREFIX-padding.
				let mut unpadded: Vec<i64> = Vec::with_capacity(bpn_slice.iter().sum::<usize>());
				for n in 0..num_neurons_per_genome
				{
					let bits = bpn_slice[n];
					let src_offset = g * conn_per_genome + n * max_bits_in_batch;
					for k in 0..bits
					{
						unpadded.push(connections_i32[src_offset + k] as i64);
					}
				}
				reorganize_connections_for_gpu(&unpadded, bpn_slice, neurons_slice, &groups)
			}
			else
			{
				// Uniform path: connections_i32 already at sum(bpn) per genome,
				// but downstream still expects PREFIX-padded layout. For uniform
				// bpn this is a no-op padding (n_bits == max_bits → pad_size == 0),
				// but call through to keep behavior consistent.
				let unpadded: Vec<i64> = connections_i32[g * conn_per_genome..(g + 1) * conn_per_genome]
					.iter()
					.map(|&c| c as i64)
					.collect();
				reorganize_connections_for_gpu(&unpadded, bpn_slice, neurons_slice, &groups)
			};
			let export = GenomeExport {
				connections: connections_genome,
				group_info,
				dense_exports,
				dense_coverage,
				sparse_exports,
				groups,
				grouping: ram_core::unit_grouping::UnitGrouping::identity(num_neurons_per_genome),
			};
			exports.push(export);
		}
		Ok(exports)
	}

	#[cfg(test)]
	mod chunked_tests
	{
		use super::*;

		/// Multi-group export (11/07/2026): a K-cluster genome whose clusters
		/// differ in (neurons, bits) must produce a per-group export that scores
		/// IDENTICALLY to the per-genome CPU reference path
		/// (train_genome_in_slot + export_genome_for_gpu). Data is built so
		/// every (neuron, address) only ever receives AGREEING votes (class bits
		/// disjoint per class), making both training paths exactly deterministic
		/// in legacy AND OI modes — the score comparison is exact, not
		/// tolerance-based. Also asserts argmax separability, which would fail
		/// loudly if the group-local neuron→cluster mapping were scrambled.
		/// Mode-parameterized body — the GPU batched trainer must match the CPU
		/// per-genome reference for QUAD (nudge/OI), TERNARY (TRUE-wins lattice)
		/// and BINARY (classical one-shot own-class) — 12/07/2026 GPU-train
		/// generalization (Luiz order). 16/09/2026: QSR and QUAD_BINARY added
		/// (the OI gate used to be a `== QUAD_WEIGHTED` literal, so QSR trained
		/// on a different path than the mode it shares its cells with).
		///
		/// Training happens in `memory_mode`; SCORING of a stochastic mode (QSR; PLN → TERNARY)
		/// goes through its deterministic twin QUAD_WEIGHTED — same 4-state cells,
		/// graded read instead of the coin — so the comparison is exact and the
		/// argmax-separation check is meaningful (a coin on the untrained 0.25
		/// cells would tie the wrong cluster ~6% of the time by design).
		fn run_multigroup_parity(memory_mode: u8)
		{
			let score_mode = match ram_core::cell_mode::CellMode::from_u8(memory_mode)
			{
				Some(m) if m.is_stochastic() && m.uses_oi_counters() =>
				{
					ram_core::neuron_memory::QUAD_WEIGHTED
				}
				// PLN's deterministic twin: TERNARY at empty_value 0.5.
				Some(ram_core::cell_mode::CellMode::Pln) => ram_core::neuron_memory::TERNARY,
				_ => memory_mode,
			};
			use crate::adaptive::{
				build_neuron_metadata, compute_per_example_scores, export_genome_for_gpu,
				train_genome_in_slot, GroupMemory,
			};
			use ram_core::neuron_memory::pack_packed_to_u64;

			if get_trainer().is_err()
			{
				eprintln!("[multigroup] no Metal device — skipping");
				return;
			}
			let total_input_bits = 16usize;
			let num_train = 300usize;
			let num_classes = 3usize;
			let num_negatives = 2usize; // exhaustive for K=3

			// clusters: neurons [2,2,3], bits: c0/c1 = 8, c2 = 10 → groups
			// (2n,8b)×{c0,c1} + (3n,10b)×{c2} = 2 groups.
			let neurons_flat = vec![2usize, 2, 3];
			let mut bits_flat: Vec<usize> = Vec::new();
			bits_flat.extend([8usize; 4]);
			bits_flat.extend([10usize; 3]);
			// Every neuron sees bits [0..b): class-pair bits 0-5 + noise bits 6+.
			let mut conns: Vec<i64> = Vec::new();
			for &b in &bits_flat
			{
				for k in 0..b
				{
					conns.push(k as i64);
				}
			}

			// Example ex: class c = ex % 3 sets bits {2c, 2c+1}; bits 6.. carry
			// ex-derived noise. Distinct classes → distinct addresses, so every
			// (neuron, address) sees one class only → votes always agree.
			let mut bools = vec![false; num_train * total_input_bits];
			let mut targets: Vec<i64> = Vec::with_capacity(num_train);
			for ex in 0..num_train
			{
				let c = ex % num_classes;
				targets.push(c as i64);
				bools[ex * total_input_bits + 2 * c] = true;
				bools[ex * total_input_bits + 2 * c + 1] = true;
				for b in 6..total_input_bits
				{
					bools[ex * total_input_bits + b] = (ex >> (b - 6)) & 1 == 1;
				}
			}
			let packed = ram_core::packed_bits::PackedBits::from_bool_slice(&bools, total_input_bits);
			let mut negatives = vec![0i64; num_train * num_negatives];
			for (ex, &t) in targets.iter().enumerate()
			{
				let mut k = 0;
				for c in 0..num_classes as i64
				{
					if c != t
					{
						negatives[ex * num_negatives + k] = c;
						k += 1;
					}
				}
			}

			// Batched GPU path (the path under test).
			let batched = batched_train_offspring(
				&bits_flat,
				&neurons_flat,
				&conns,
				1,
				num_classes,
				&packed,
				&targets,
				&negatives,
				num_train,
				num_negatives,
				total_input_bits,
				0.5,
				1.0,
				42,
				None,
				memory_mode,
				ram_core::cell_mode::WriteRule::of_code(memory_mode),
			)
			.expect("batched multi-group train failed");
			assert_eq!(batched.len(), 1);
			let bexp = &batched[0];
			assert_eq!(bexp.groups.len(), 2, "expected 2 config groups");
			// Both groups are 8 and 10 bits — at or below SPARSE_THRESHOLD, so
			// they are stored DENSE (28/08/2026). A hash export at these widths
			// costs ~36x the memory and turns an O(1) indexed read into a binary
			// search; densifying also produces the coverage bitmap that lets
			// coverage-aware scoring work below the threshold at all.
			assert_eq!(bexp.sparse_exports.len(), 0, "low-bits groups must not be sparse");
			assert_eq!(bexp.dense_exports.len(), 2);
			assert_eq!(bexp.dense_coverage.len(), 2, "densify must emit coverage");
			// The middle field is the SUB-index within dense_exports, not the
			// group index — they coincide here only because both groups are dense.
			assert_eq!(bexp.group_info[0], (false, 0, vec![0, 1]));
			assert_eq!(bexp.group_info[1], (false, 1, vec![2]));
			// 4 neurons x 2^8 cells and 3 neurons x 2^10 cells, packed 31/word —
			// or, under WNN_COALESCE_GROUPS=1, each cluster laid out at its
			// neuron BUCKET (2 -> 5, 3 -> 5): 10 and 5 neuron slots.
			let (n0, n1) = if crate::adaptive::use_coalesced_groups() { (10, 5) } else { (4, 3) };
			assert_eq!((bexp.groups[0].total_neurons(), bexp.groups[1].total_neurons()), (n0, n1));
			assert_eq!(bexp.dense_exports[0].len(), n0 * (256usize.div_ceil(31)));
			assert_eq!(bexp.dense_exports[1].len(), n1 * (1024usize.div_ceil(31)));
			assert_eq!(bexp.dense_coverage[0].len(), (n0 * 256usize).div_ceil(64));
			assert_eq!(bexp.dense_coverage[1].len(), (n1 * 1024usize).div_ceil(64));
			// Coverage must be a strict subset of the address space and non-empty:
			// something was trained, but not everything was reached.
			let set: u32 = bexp.dense_coverage[0].iter().map(|w| w.count_ones()).sum();
			assert!(set > 0, "no coverage recorded");
			assert!((set as usize) < 4 * 256, "every cell covered — suspicious at b=8");

			// CPU reference: the per-genome path (same construction as
			// IDSGenomeStreamer), sequential for determinism.
			let bits_per_cluster = per_cluster_max_bits(&bits_flat, &neurons_flat);
			let groups = build_groups(&bits_per_cluster, &neurons_flat);
			let (cluster_neuron_starts, neuron_conn_offsets) =
				build_neuron_metadata(&bits_flat, &neurons_flat);
			let mut cluster_to_group = vec![(0usize, 0usize); num_classes];
			for (gi, gr) in groups.iter().enumerate()
			{
				for (li, &cid) in gr.cluster_ids.iter().enumerate()
				{
					cluster_to_group[cid] = (gi, li);
				}
			}
			let mut memories: Vec<GroupMemory> = groups
				.iter()
				.map(|gr| GroupMemory::new(gr.total_neurons(), gr.bits, memory_mode))
				.collect();
			train_genome_in_slot(
				&mut memories,
				&groups,
				&conns,
				&bits_flat,
				&cluster_neuron_starts,
				&neuron_conn_offsets,
				&cluster_to_group,
				&packed,
				&targets,
				&negatives,
				num_train,
				num_negatives,
				total_input_bits,
				None,
				1.0,
				42,
				memory_mode,
				ram_core::cell_mode::WriteRule::of_code(memory_mode),
				None,
				false,
			);
			let gpu_conns = reorganize_connections_for_gpu(&conns, &bits_flat, &neurons_flat, &groups);
			let cexp = export_genome_for_gpu(&memories, &groups, &gpu_conns);

			// Score-level comparison on the training data (CPU eval on both
			// exports — implementation-independent of the Metal eval path).
			let sb = compute_per_example_scores(
				bexp,
				&packed,
				num_train,
				num_classes,
				total_input_bits,
				0.5,
				score_mode,
				0,
				false, // coverage_aware: default scoring
				None,
				None,
			);
			let sc = compute_per_example_scores(
				&cexp,
				&packed,
				num_train,
				num_classes,
				total_input_bits,
				0.5,
				score_mode,
				0,
				false, // coverage_aware: default scoring
				None,
				None,
			);
			for ex in 0..num_train
			{
				let argmax = |row: &Vec<f64>| {
					row
						.iter()
						.enumerate()
						.max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
						.map(|(i, _)| i as i64)
						.unwrap()
				};
				assert_eq!(
					argmax(&sb[ex]),
					targets[ex],
					"batched export failed to separate ex {} (scores {:?})",
					ex,
					sb[ex]
				);
				for c in 0..num_classes
				{
					assert!(
						(sb[ex][c] - sc[ex][c]).abs() < 1e-12,
						"score mismatch ex {} cluster {}: batched={} cpu={}",
						ex,
						c,
						sb[ex][c],
						sc[ex][c]
					);
				}
			}
		}

		#[test]
		fn multigroup_batched_export_matches_cpu_reference()
		{
			run_multigroup_parity(ram_core::neuron_memory::QUAD_WEIGHTED);
		}

		#[test]
		fn multigroup_parity_ternary()
		{
			run_multigroup_parity(ram_core::neuron_memory::TERNARY);
		}

		#[test]
		fn multigroup_parity_binary()
		{
			run_multigroup_parity(ram_core::neuron_memory::BINARY);
		}

		/// QSR trains EXACTLY like QUAD_WEIGHTED (OI counters under
		/// WNN_ORDER_INDEPENDENT_TRAIN=1, clamped nudge otherwise) on both the
		/// batched Metal path and the CPU slot trainer. Regression for the
		/// 16/09/2026 literal-gate defect.
		#[test]
		fn multigroup_parity_qsr()
		{
			run_multigroup_parity(ram_core::neuron_memory::QSR);
		}

		#[test]
		fn multigroup_parity_quad_binary()
		{
			run_multigroup_parity(ram_core::neuron_memory::QUAD_BINARY);
		}

		/// PLN trains through TERNARY's lattice on both trainers (12/10/2026;
		/// it fell to the clamped QUAD nudge before, inverting FALSE visits).
		#[test]
		fn multigroup_parity_pln()
		{
			run_multigroup_parity(ram_core::neuron_memory::PLN);
		}

		/// Chunked vs unchunked on a DENSE (bits <= SPARSE_THRESHOLD), MIXED-bits
		/// genome, TERNARY (lattice: exact under any order). Before 12/10/2026
		/// the chunked trainer read each chunk's finished export: a low-bits
		/// chunk was already densified (Err: no sparse_exports), and under
		/// WNN_COALESCE_GROUPS=1 every chunk was padded to its neuron bucket,
		/// shifting later neurons. Run with and without WNN_COALESCE_GROUPS=1.
		#[test]
		fn neuron_chunked_matches_unchunked_dense_mixed_bits()
		{
			if get_trainer().is_err()
			{
				eprintln!("[chunked_tests] no Metal device — skipping");
				return;
			}
			let (num_train, tib) = (1500usize, 16usize);
			let bools: Vec<bool> = (0..num_train * tib).map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 63 == 1).collect();
			let packed = ram_core::packed_bits::PackedBits::from_bool_slice(&bools, tib);
			let targets: Vec<i64> = (0..num_train).map(|ex| ((ex * 7) % 3 == 0) as i64).collect();
			let bits_flat = vec![10usize, 8, 10, 10, 9, 10, 7];
			let conns: Vec<i64> = bits_flat.iter().enumerate().flat_map(|(n, &b)| (0..b).map(move |k| ((3 * k + n) % tib) as i64)).collect();
			let mode = ram_core::neuron_memory::TERNARY;
			let unchunked = batched_train_offspring(
				&bits_flat, &[bits_flat.len()], &conns, 1, 1, &packed, &targets, &[], num_train, 0, tib, 0.5, 0.5, 42, None, mode, ram_core::cell_mode::WriteRule::of_code(mode),
			)
			.expect("unchunked train failed");
			let cap = marker_capacity_for_train(num_train, 10, 0.5);
			let chunked = train_single_genome_neuron_chunked(
				&bits_flat, &conns, &packed, &targets, &[], num_train, 0, tib, 0.5, 0.5, 42, None, cap * 16 * 2, mode, ram_core::cell_mode::WriteRule::of_code(mode),
			)
			.expect("chunked train failed");
			let (a, b) = (&unchunked[0], &chunked[0]);
			assert_eq!(a.connections, b.connections, "connections differ");
			assert_eq!(a.group_info, b.group_info, "group_info differs");
			assert!(a.sparse_exports.is_empty() && b.sparse_exports.is_empty(), "low bits must densify");
			assert_eq!(a.dense_exports, b.dense_exports, "dense rows differ");
			assert_eq!(a.dense_coverage, b.dense_coverage, "coverage differs");
		}

		/// Chunked-vs-unchunked parity. Data is built so every (neuron, example)
		/// write lands on a UNIQUE address (each example is a distinct 16-bit
		/// pattern observed through a per-neuron permutation of all 16 input
		/// bits), so slot content is order-independent by construction and the
		/// comparison is exact in both legacy and OI modes. sample_rate=0.5
		/// exercises the chunk's slice of the full genome's sampling keys
		/// (IDS-50: keys are neuron IDENTITY, so a chunk samples as it would
		/// inside the whole genome).
		#[test]
		fn neuron_chunked_matches_unchunked()
		{
			if get_trainer().is_err()
			{
				eprintln!("[chunked_tests] no Metal device — skipping");
				return;
			}
			let num_train = 1000usize;
			let total_input_bits = 16usize;
			let n_neurons = 6usize;
			let bits = 16usize;

			let mut bools = vec![false; num_train * total_input_bits];
			for ex in 0..num_train
			{
				for b in 0..total_input_bits
				{
					bools[ex * total_input_bits + b] = (ex >> b) & 1 == 1;
				}
			}
			let packed = ram_core::packed_bits::PackedBits::from_bool_slice(&bools, total_input_bits);
			let targets: Vec<i64> = (0..num_train).map(|ex| (ex % 2) as i64).collect();

			let bits_flat = vec![bits; n_neurons];
			let neurons_flat = vec![n_neurons];
			// Per-neuron connection = rotation of 0..16 (unique pattern → unique address)
			let mut conns: Vec<i64> = Vec::with_capacity(n_neurons * bits);
			for n in 0..n_neurons
			{
				for k in 0..bits
				{
					conns.push(((k + n) % total_input_bits) as i64);
				}
			}

			let unchunked = batched_train_offspring(
				&bits_flat,
				&neurons_flat,
				&conns,
				1,
				1,
				&packed,
				&targets,
				&[],
				num_train,
				0,
				total_input_bits,
				0.5,
				0.5,
				42,
				None,
				ram_core::neuron_memory::QUAD_WEIGHTED,
				ram_core::cell_mode::WriteRule::of_code(ram_core::neuron_memory::QUAD_WEIGHTED),
			)
			.expect("unchunked train failed");

			// cap: effective=500 → ×2.0 oversize → 1024 slots × 16 B = 16 KB/neuron.
			// Budget of 2 neurons' worth forces 3 chunks of 2.
			let cap = marker_capacity_for_train(num_train, bits, 0.5);
			let chunked = train_single_genome_neuron_chunked(
				&bits_flat,
				&conns,
				&packed,
				&targets,
				&[],
				num_train,
				0,
				total_input_bits,
				0.5,
				0.5,
				42,
				None,
				cap * 16 * 2,
				ram_core::neuron_memory::QUAD_WEIGHTED,
				ram_core::cell_mode::WriteRule::of_code(ram_core::neuron_memory::QUAD_WEIGHTED),
			)
			.expect("chunked train failed");

			assert_eq!(unchunked.len(), 1);
			assert_eq!(chunked.len(), 1);
			let a = &unchunked[0];
			let b = &chunked[0];
			assert_eq!(a.connections, b.connections, "connections differ");
			assert_eq!(a.group_info, b.group_info, "group_info differs");
			assert_eq!(a.groups.len(), 1);
			assert_eq!(b.groups.len(), 1);
			assert_eq!(a.sparse_exports.len(), 1);
			assert_eq!(b.sparse_exports.len(), 1);
			let sa = &a.sparse_exports[0];
			let sb = &b.sparse_exports[0];
			assert_eq!(sa.num_neurons, sb.num_neurons, "num_neurons differs");
			assert_eq!(sa.counts, sb.counts, "counts differ");
			assert_eq!(sa.offsets, sb.offsets, "offsets differ");
			assert_eq!(sa.keys, sb.keys, "keys differ");
			assert_eq!(sa.values, sb.values, "values differ");
			// Sampling really happened (sr=0.5 → roughly half the examples/neuron)
			let total: u32 = sa.counts.iter().sum();
			assert!(
				total > 0 && (total as usize) < num_train * n_neurons,
				"sampling did not thin writes: total={}",
				total
			);

			// IDS-50 position independence: the same chunk trained ALONE (keys
			// derived from the chunk) samples exactly as inside the full genome
			// (its slice of the full keys) — these neurons are all distinct.
			// Negative control: foreign keys must sample DIFFERENT examples, so
			// the parity is earned by the keys, not vacuous.
			let chunk_bits = &bits_flat[2..4];
			let chunk_conns = &conns[2 * bits..4 * bits];
			let full_keys = crate::neuron_sample_key::keys_for_genome(&bits_flat, &neurons_flat, &conns);
			let chunk_with = |keys: Option<&[u32]>| {
				batched_train_core(
					chunk_bits,
					&[2],
					chunk_conns,
					1,
					1,
					&packed,
					&targets,
					&[],
					num_train,
					0,
					total_input_bits,
					0.5,
					0.5,
					42,
					None,
					keys,
					ram_core::neuron_memory::QUAD_WEIGHTED,
					ram_core::cell_mode::WriteRule::of_code(ram_core::neuron_memory::QUAD_WEIGHTED),
				)
				.expect("chunk train failed")
			};
			let alone = chunk_with(None);
			let in_genome = chunk_with(Some(&full_keys[2..4]));
			let foreign = chunk_with(Some(&full_keys[4..6]));
			assert_eq!(alone[0].sparse_exports[0].keys, in_genome[0].sparse_exports[0].keys, "chunk sampling depends on position");
			assert_eq!(alone[0].sparse_exports[0].values, in_genome[0].sparse_exports[0].values);
			assert_ne!(
				alone[0].sparse_exports[0].keys, foreign[0].sparse_exports[0].keys,
				"sample keys had no effect on sampling — negative control failed"
			);
		}

		/// Unique-address fixture (each example a distinct 16-bit pattern, each
		/// neuron a rotation of all 16 inputs): every (neuron, example) write
		/// lands on its own address, so training is race-free and exact in
		/// every mode — differences can only come from the code under test.
		fn unique_address_fixture(num_train: usize, n_neurons: usize) -> (Vec<usize>, Vec<i64>, ram_core::packed_bits::PackedBits, Vec<i64>)
		{
			let tib = 16usize;
			let bools: Vec<bool> = (0..num_train * tib).map(|i| ((i / tib) >> (i % tib)) & 1 == 1).collect();
			let conns: Vec<i64> = (0..n_neurons).flat_map(|n| (0..tib).map(move |k| ((k + n) % tib) as i64)).collect();
			let targets: Vec<i64> = (0..num_train).map(|ex| ((ex * 7) % 3 == 0) as i64).collect();
			(vec![tib; n_neurons], conns, ram_core::packed_bits::PackedBits::from_bool_slice(&bools, tib), targets)
		}

		/// The chunk budget (now derived from available memory) must not move
		/// any result: per-neuron capacity ignores it, sampling sees the
		/// global neuron index, ranges concatenate in neuron order. Budgets of
		/// 1, 2, 4 and all 7 neurons, at rate 0.5 and 1.0, QUAD and TERNARY:
		/// exports byte-identical. Then the eval-in-place probe route (OI
		/// only): per-example vote sums identical across the same budgets.
		#[test]
		fn chunk_budget_does_not_change_results()
		{
			if get_trainer().is_err()
			{
				eprintln!("[chunked_tests] no Metal device — skipping");
				return;
			}
			let (num_train, n) = (1200usize, 7usize);
			let (bits_flat, conns, packed, targets) = unique_address_fixture(num_train, n);
			for &(mode, rate) in &[
				(ram_core::neuron_memory::QUAD_WEIGHTED, 0.5f32),
				(ram_core::neuron_memory::QUAD_WEIGHTED, 1.0),
				(ram_core::neuron_memory::TERNARY, 1.0),
			]
			{
				let per_neuron = marker_capacity_for_train(num_train, 16, rate) * 16;
				let train = |chunk: usize| {
					train_single_genome_neuron_chunked(
						&bits_flat, &conns, &packed, &targets, &[], num_train, 0, 16, 0.5, rate, 42, None, per_neuron * chunk, mode, ram_core::cell_mode::WriteRule::of_code(mode),
					)
					.expect("chunked train failed")
					.remove(0)
				};
				let reference = train(n);
				for chunk in [1usize, 2, 4]
				{
					let got = train(chunk);
					let what = format!("mode={} rate={} chunk={}", mode, rate, chunk);
					assert_eq!(got.connections, reference.connections, "{}: connections", what);
					assert_eq!(got.sparse_exports[0].keys, reference.sparse_exports[0].keys, "{}: keys", what);
					assert_eq!(got.sparse_exports[0].values, reference.sparse_exports[0].values, "{}: values", what);
					assert_eq!(got.sparse_exports[0].offsets, reference.sparse_exports[0].offsets, "{}: offsets", what);
					assert_eq!(got.sparse_exports[0].counts, reference.sparse_exports[0].counts, "{}: counts", what);
				}
			}
			if !ram_core::neuron_memory::order_independent_training_enabled()
			{
				eprintln!("[chunked_tests] WNN_ORDER_INDEPENDENT_TRAIN not set — probe half skipped");
				return;
			}
			let mode = ram_core::neuron_memory::QUAD_WEIGHTED;
			let per_neuron = marker_capacity_for_train(num_train, 16, 1.0) * 16;
			let probe = |chunk: usize| {
				let v = train_single_genome_chunked_scored_with_budget(
					&bits_flat, &conns, &packed, &targets, &[], num_train, 0, 16, 0.5, 1.0, 42, None, &packed, num_train, true,
					per_neuron * chunk, mode,
				)
				.expect("probe train failed");
				(v.eval_scores, v.train_scores)
			};
			let reference = probe(n);
			for chunk in [1usize, 3]
			{
				assert_eq!(probe(chunk), reference, "probe scores moved with chunk={}", chunk);
			}
		}

		/// Up to 64 DISTINCT neurons over 18 inputs: neuron n reads a rotation
		/// (n % 16) of inputs 0..16, reversed when (n / 16) is odd, plus input
		/// 16 or 17 (n / 32) — always 0 in the data, so every (neuron, example)
		/// address stays unique (race-free) while every NeuronKey differs.
		fn distinct_neuron_fixture(num_train: usize, n_neurons: usize) -> (Vec<usize>, Vec<i64>, ram_core::packed_bits::PackedBits, Vec<i64>)
		{
			assert!(n_neurons <= 64);
			let tib = 18usize;
			let bools: Vec<bool> = (0..num_train * tib).map(|i| (i % tib) < 16 && ((i / tib) >> (i % tib)) & 1 == 1).collect();
			let neuron = |n: usize| {
				let mut c: Vec<i64> = (0..16).map(|k| ((k + n) % 16) as i64).collect();
				if (n / 16) % 2 == 1
				{
					c.reverse();
				}
				c.push(16 + ((n / 32) % 2) as i64);
				c
			};
			let conns: Vec<i64> = (0..n_neurons).flat_map(neuron).collect();
			let targets: Vec<i64> = (0..num_train).map(|ex| ((ex * 7) % 3 == 0) as i64).collect();
			(vec![17; n_neurons], conns, ram_core::packed_bits::PackedBits::from_bool_slice(&bools, tib), targets)
		}

		/// The export path's metrics for `export`: GPU scorer, threshold fixed
		/// (Some(t >= 0)), eval-oracle (Some(-1)) or calibrated on the GPU
		/// train scores (None) — the same steps `evaluate_genomes_parallel_hybrid` takes.
		fn export_path_metrics(
			export: &GenomeExport,
			train: &ram_core::packed_bits::PackedBits,
			train_targets: &[i64],
			eval: &ram_core::packed_bits::PackedBits,
			eval_targets: &[i64],
			settings: ram_core::neuron_memory::EvalSettings,
			threshold: Option<f64>,
		) -> (f64, f64, f64, f64, f64)
		{
			let (metal, sparse) = (crate::adaptive::get_metal_evaluator(), crate::adaptive::get_sparse_metal_evaluator());
			let (metal, sparse) = (metal.as_ref().map(|a| a.as_ref()), sparse.as_ref().map(|a| a.as_ref()));
			let resolved = match threshold
			{
				Some(t) if t >= 0.0 => Some(t),
				Some(_) => None,
				None =>
				{
					let scores = crate::adaptive::compute_per_example_scores(
						export, train, train.num_rows(), 1, train.total_bits(), settings.empty_value,
						settings.memory_mode, settings.run_seed, settings.coverage_aware, metal, sparse,
					);
					let flat: Vec<f64> = scores.iter().map(|s| s[0]).collect();
					Some(crate::adaptive::find_optimal_threshold_auto(&flat, train_targets, settings.fitness_weights).0)
				}
			};
			crate::adaptive::evaluate_genome_hybrid(
				export, eval, eval_targets, eval.num_rows(), 1, eval.total_bits(), settings, metal, sparse, resolved,
			)
		}

		/// Eval-in-place vs the export path for genomes with NO duplicate
		/// neurons at rate 1.0 — exactly the case the 13/10/2026 gate now lets
		/// through (it used to decline every rate >= 1.0 genome). The export
		/// route is the production one: `batched_train_offspring` (multiplicity
		/// layer selected, identity grouping) → GPU scorer. The probe route is
		/// `train_single_genome_chunked_scored_with_budget` (3 chunks) →
		/// `score_vote_sums`. n = 7, 37, 64 neurons; fixed-0.5, eval-oracle and
		/// train-calibrated thresholds: every metric bit-identical. (Before the
		/// probe's scores were normalized on the GPU, CE was an ulp off.)
		/// OI only (the probe merges OI counters); skips otherwise.
		#[test]
		fn eval_in_place_matches_export_path_for_distinct_neurons_at_rate_one()
		{
			if !ram_core::neuron_memory::order_independent_training_enabled() || get_trainer().is_err()
			{
				eprintln!("[eval_in_place] needs WNN_ORDER_INDEPENDENT_TRAIN=1 + Metal — skipping");
				return;
			}
			let num_train = 1500usize;
			let mode = ram_core::neuron_memory::QUAD_WEIGHTED;
			let settings = ram_core::neuron_memory::EvalSettings {
				empty_value: 0.5,
				memory_mode: mode,
				normal_class: 0,
				fitness_weights: None,
				run_seed: 0,
				coverage_aware: false,
				write_vote: None,
				fitness_attack_f1: false,
			};
			for n in [7usize, 37, 64]
			{
				let (bits_flat, conns, packed, targets) = distinct_neuron_fixture(num_train, n);
				let eval = packed.gather_rows(700, |k| (k * 13) % num_train);
				let eval_targets: Vec<i64> = (0..700).map(|k| targets[(k * 13) % num_train]).collect();
				let export = batched_train_offspring(
					&bits_flat, &[n], &conns, 1, 1, &packed, &targets, &[], num_train, 0, 18, 0.5, 1.0, 42, None, mode, ram_core::cell_mode::WriteRule::of_code(mode),
				)
				.expect("export path train failed")
				.remove(0);
				assert!(export.grouping.is_identity(), "fixture must have no duplicate neurons");
				let per_neuron = marker_capacity_for_train(num_train, 17, 1.0) * 16;
				let votes = train_single_genome_chunked_scored_with_budget(
					&bits_flat, &conns, &packed, &targets, &[], num_train, 0, 18, 0.5, 1.0, 42, None, &eval, 700, true,
					per_neuron * n.div_ceil(3), mode,
				)
				.expect("probe route failed");
				for threshold in [Some(0.5), Some(-1.0), None]
				{
					let via_export = export_path_metrics(&export, &packed, &targets, &eval, &eval_targets, settings, threshold);
					let via_probe = crate::adaptive::score_vote_sums(&votes, &eval_targets, &targets, settings, threshold);
					let bits = |m: (f64, f64, f64, f64, f64)| [m.0.to_bits(), m.1.to_bits(), m.2.to_bits(), m.3.to_bits(), m.4.to_bits()];
					assert_eq!(bits(via_export), bits(via_probe), "n={} threshold {:?}: export {:?} vs probe {:?}", n, threshold, via_export, via_probe);
				}
			}
		}

		/// IDS-81: over EVERY memory mode x coverage_aware, eval-in-place either
		/// DECLINES (`eval_in_place_admits` false → the caller runs the export
		/// path) or scores bit-identically to the export path at every
		/// threshold. The probe kernel only knows the QUAD_WEIGHTED read with a
		/// WEAK_FALSE miss, so QUAD_BINARY / QSR (same OI trainer, different
		/// read) and coverage_aware (miss = 0) must decline. OI + Metal only.
		#[test]
		fn eval_in_place_matches_export_or_declines_for_every_mode_and_coverage()
		{
			if !ram_core::neuron_memory::order_independent_training_enabled() || get_trainer().is_err()
			{
				eprintln!("[eval_in_place_modes] needs WNN_ORDER_INDEPENDENT_TRAIN=1 + Metal — skipping");
				return;
			}
			let (num_train, n) = (1500usize, 7usize);
			let (bits_flat, conns, packed, targets) = distinct_neuron_fixture(num_train, n);
			let eval = packed.gather_rows(700, |k| (k * 13) % num_train);
			let eval_targets: Vec<i64> = (0..700).map(|k| targets[(k * 13) % num_train]).collect();
			let mut admitted = Vec::new();
			for mode in ram_core::cell_mode::CellMode::ALL
			{
				for coverage_aware in [false, true]
				{
					let (code, rule) = (mode.as_u8(), mode.write_rule());
					if !crate::adaptive::eval_in_place_admits(code, rule, coverage_aware)
					{
						continue;
					}
					admitted.push((mode, coverage_aware));
					let settings = ram_core::neuron_memory::EvalSettings {
						empty_value: 0.5,
						memory_mode: code,
						normal_class: 0,
						fitness_weights: None,
						run_seed: 0,
						coverage_aware,
						write_vote: None,
						fitness_attack_f1: false,
					};
					let export = batched_train_offspring(
						&bits_flat, &[n], &conns, 1, 1, &packed, &targets, &[], num_train, 0, 18, 0.5, 1.0, 42, None, code, rule,
					)
					.expect("export path train failed")
					.remove(0);
					let per_neuron = marker_capacity_for_train(num_train, 17, 1.0) * 16;
					let votes = train_single_genome_chunked_scored_with_budget(
						&bits_flat, &conns, &packed, &targets, &[], num_train, 0, 18, 0.5, 1.0, 42, None, &eval, 700, true,
						per_neuron * n.div_ceil(3), code,
					)
					.expect("probe route failed");
					for threshold in [Some(0.5), Some(-1.0), None]
					{
						let via_export = export_path_metrics(&export, &packed, &targets, &eval, &eval_targets, settings, threshold);
						let via_probe = crate::adaptive::score_vote_sums(&votes, &eval_targets, &targets, settings, threshold);
						let bits = |m: (f64, f64, f64, f64, f64)| [m.0.to_bits(), m.1.to_bits(), m.2.to_bits(), m.3.to_bits(), m.4.to_bits()];
						assert_eq!(
							bits(via_export), bits(via_probe),
							"{mode} coverage_aware={coverage_aware} threshold {threshold:?}: export {via_export:?} vs probe {via_probe:?} — the probe must match or decline",
						);
					}
				}
			}
			eprintln!("[eval_in_place_modes] probe admitted for {admitted:?}; every other (mode, coverage) declines");
			assert!(
				admitted.contains(&(ram_core::cell_mode::CellMode::QuadWeighted, false)),
				"the production configuration (QUAD_WEIGHTED, coverage off) must keep the probe",
			);
		}

		/// IDS-34: eval-in-place vs the export path where the slot regions are
		/// DIRECT-addressed (2^bits <= slot_capacity, marker_direct.metal) — the
		/// probe kernel reads `slot_offset + addr` instead of the hash chain, so
		/// it must agree with the export (dense at b <= 12, sparse above) bit for
		/// bit. Random 64-bit rows at b = 8 / 12 (both rates) and b = 16 at rate
		/// 1.0 (cap 2 x 2^16). OI only; skips otherwise.
		#[test]
		fn eval_in_place_matches_export_path_on_direct_regions()
		{
			if !ram_core::neuron_memory::order_independent_training_enabled() || get_trainer().is_err()
			{
				eprintln!("[eval_in_place_direct] needs WNN_ORDER_INDEPENDENT_TRAIN=1 + Metal — skipping");
				return;
			}
			let (num_train, tib, n) = (40_000usize, 64usize, 24usize);
			let mut st: u64 = 0x2545_F491_4F6C_DD1D;
			let mut next = move || {
				st ^= st << 13;
				st ^= st >> 7;
				st ^= st << 17;
				st
			};
			let bools: Vec<bool> = (0..num_train * tib).map(|_| next() & 1 == 1).collect();
			let packed = ram_core::packed_bits::PackedBits::from_bool_slice(&bools, tib);
			let targets: Vec<i64> = (0..num_train).map(|ex| (bools[ex * tib] ^ bools[ex * tib + 5]) as i64).collect();
			let eval = packed.gather_rows(900, |k| (k * 37) % num_train);
			let eval_targets: Vec<i64> = (0..900).map(|k| targets[(k * 37) % num_train]).collect();
			let mode = ram_core::neuron_memory::QUAD_WEIGHTED;
			let settings = ram_core::neuron_memory::EvalSettings {
				empty_value: 0.5,
				memory_mode: mode,
				normal_class: 0,
				fitness_weights: None,
				run_seed: 0,
				coverage_aware: false,
				write_vote: None,
				fitness_attack_f1: false,
			};
			for (b, rate) in [(8usize, 0.25f32), (8, 1.0), (12, 0.25), (12, 1.0), (16, 1.0)]
			{
				let cap = marker_capacity_for_train(num_train, b, rate);
				assert!(cap >= 1 << b, "b={b} rate={rate}: fixture must hit the direct regime (cap {cap})");
				let bits_flat = vec![b; n];
				let conns: Vec<i64> = (0..n * b).map(|_| (next() % tib as u64) as i64).collect();
				let export = batched_train_offspring(
					&bits_flat, &[n], &conns, 1, 1, &packed, &targets, &[], num_train, 0, tib, 0.5, rate, 42, None, mode,
					ram_core::cell_mode::WriteRule::of_code(mode),
				)
				.expect("export path train failed")
				.remove(0);
				let votes = train_single_genome_chunked_scored_with_budget(
					&bits_flat, &conns, &packed, &targets, &[], num_train, 0, tib, 0.5, rate, 42, None, &eval, 900, true,
					cap * 16 * n.div_ceil(3), mode,
				)
				.expect("probe route failed");
				for threshold in [Some(0.5), Some(-1.0), None]
				{
					let via_export = export_path_metrics(&export, &packed, &targets, &eval, &eval_targets, settings, threshold);
					let via_probe = crate::adaptive::score_vote_sums(&votes, &eval_targets, &targets, settings, threshold);
					let bits = |m: (f64, f64, f64, f64, f64)| [m.0.to_bits(), m.1.to_bits(), m.2.to_bits(), m.3.to_bits(), m.4.to_bits()];
					assert_eq!(bits(via_export), bits(via_probe), "b={b} rate={rate} threshold {threshold:?}: export {via_export:?} vs probe {via_probe:?}");
				}
			}
		}

		/// One single-cluster binary-IDS genome trained + exported under
		/// EXPLICIT knobs (z threads per neuron, wF filter). Tests never
		/// `set_var` a knob: the env is process-global and every concurrently
		/// running test that trains would read it (the 12/10/2026 parallel-
		/// test flakes).
		#[allow(clippy::too_many_arguments)]
		fn train_one_with(
			knobs: crate::train_knobs::TrainKnobs,
			bits_flat: &[usize],
			conns: &[i64],
			packed: &ram_core::packed_bits::PackedBits,
			targets: &[i64],
			total_input_bits: usize,
			sample_rate: f32,
			memory_mode: u8,
		) -> GenomeExport
		{
			let npc = [bits_flat.len()];
			let tb = train_batch_to_table(
				bits_flat, &npc, conns, 1, 1, packed, targets, &[], targets.len(), 0, total_input_bits, 0.5,
				sample_rate, 42, None, None, memory_mode, ram_core::cell_mode::WriteRule::of_code(memory_mode), knobs,
			)
			.expect("train_one_with: train failed");
			export_trained_batch(&tb, bits_flat, &npc).expect("train_one_with: export failed").remove(0)
		}

		/// High-z exactness under address collisions (opt-in: requires
		/// WNN_ORDER_INDEPENDENT_TRAIN=1 in the process env — OI is what makes
		/// z-parallel training commutative; skips otherwise).
		///
		/// Small address space (12-bit) + many examples ⇒ every address is
		/// first-touched near-simultaneously by many of the z=1024 threads ⇒
		/// duplicate-key claims are guaranteed. The export's oi_merge must
		/// reconstruct EXACTLY the z=1 result (z=1 has one thread per neuron —
		/// no same-table concurrency, so it is the race-free ground truth).
		/// Also catches slot_nudge_oi retry exhaustion (dropped nudges would
		/// change net tallies ⇒ different cells).
		/// Run: WNN_ORDER_INDEPENDENT_TRAIN=1 cargo test --release oi_z_parity -- --nocapture --test-threads=1
		///
		/// Runs the audit for QUAD_WEIGHTED and then QSR (16/09/2026): both are
		/// `CellMode::uses_oi_counters` modes and must take the OI path; before
		/// the shared gate QSR fell to the legacy trainer, where z=1024 vs z=1 is
		/// NOT exact (clamped nudges are order-dependent) — so this audit is also
		/// the regression test for the literal `== QUAD_WEIGHTED` gate.
		#[test]
		fn oi_z_parity_with_collisions()
		{
			if !ram_core::neuron_memory::order_independent_training_enabled()
			{
				eprintln!("[oi_z_parity] WNN_ORDER_INDEPENDENT_TRAIN not set — skipping");
				return;
			}
			if get_trainer().is_err()
			{
				eprintln!("[oi_z_parity] no Metal device — skipping");
				return;
			}
			for mode in [ram_core::neuron_memory::QUAD_WEIGHTED, ram_core::neuron_memory::QSR]
			{
				assert!(
					ram_core::neuron_memory::order_independent_training_active(mode),
					"mode {mode} must be OI-active under WNN_ORDER_INDEPENDENT_TRAIN=1"
				);
				run_oi_z_parity(mode);
			}
		}

		fn run_oi_z_parity(memory_mode: u8)
		{
			let num_train = 200_000usize;
			let total_input_bits = 16usize;
			let n_neurons = 8usize;
			// One above SPARSE_THRESHOLD (12): this audit reads the hash-table
			// (sparse) export — keys/counts/values and duplicate-slot oi_merge.
			// Since 28/08/2026 a group at or below the threshold is DENSIFIED at
			// export (sparse_exports is empty), so at the old bits=12 the test
			// panicked on sparse_exports[0] — unnoticed because it is env-gated and
			// the worker crate's tests could not link from cargo until 16/09/2026.
			// The collision design (256 distinct 8-bit input patterns) does not
			// depend on `bits`.
			let bits = 13usize;

			let mut bools = vec![false; num_train * total_input_bits];
			for ex in 0..num_train
			{
				// 256 distinct 8-bit patterns → ~780 examples per address: heavy
				// same-key concurrency at z=1024 (duplicate storm) while staying
				// well under the 4096-slot capacity even with duplicate slots
				// (table-full drops would make this a capacity test, not a merge
				// test — production runs at ~50% LF with 2× headroom).
				let v = (ex as u32).wrapping_mul(2654435761) >> 16 & 0xFF;
				for b in 0..total_input_bits
				{
					bools[ex * total_input_bits + b] = (v >> b) & 1 == 1;
				}
			}
			let packed = ram_core::packed_bits::PackedBits::from_bool_slice(&bools, total_input_bits);
			let targets: Vec<i64> = (0..num_train).map(|ex| (ex % 2) as i64).collect();

			let bits_flat = vec![bits; n_neurons];
			let mut conns: Vec<i64> = Vec::with_capacity(n_neurons * bits);
			for n in 0..n_neurons
			{
				for k in 0..bits
				{
					conns.push(((k + n) % total_input_bits) as i64);
				}
			}

			let mut runs = Vec::new();
			for z in [1u32, 2, 8, 64, 1024]
			{
				let knobs = crate::train_knobs::TrainKnobs::with(Some(z), true);
				let g = train_one_with(knobs, &bits_flat, &conns, &packed, &targets, total_input_bits, 1.0, memory_mode);
				let mut hist = [0usize; 4];
				for &v in &g.sparse_exports[0].values
				{
					hist[(v as usize).min(3)] += 1;
				}
				eprintln!(
					"[oi_z_parity] mode={} z={:4} keys={} cells F/wF/wT/T = {:?}",
					memory_mode,
					z,
					g.sparse_exports[0].keys.len(),
					hist
				);
				runs.push(g);
			}

			let a = &runs[0].sparse_exports[0];
			for (i, run) in runs.iter().enumerate().skip(1)
			{
				let b = &run.sparse_exports[0];
				assert_eq!(
					a.counts, b.counts,
					"run {} counts differ from z=1 — unmerged duplicates",
					i
				);
				assert_eq!(a.keys, b.keys, "run {} keys differ from z=1", i);
				assert_eq!(
					a.values, b.values,
					"run {} cell values differ from z=1 — lost/split tallies",
					i
				);
			}
			// The collision setup really collided: ≤256 distinct addresses per
			// neuron (~780 examples each).
			let total: u32 = a.counts.iter().sum();
			assert!(
				(total as usize) <= 256 * n_neurons,
				"collision regime not reached: {} distinct addresses",
				total
			);
			eprintln!(
				"[oi_z_parity] mode={} exact across z=1 vs z=1024 ({} distinct addresses)",
				memory_mode,
				total
			);
		}

		/// The oi_z_parity collision fixture (256 distinct 8-bit patterns over
		/// 16 input bits, 13-bit neurons): every address is first-touched by many
		/// z-threads at once, so duplicate-key claims are guaranteed at high z.
		/// Labels follow input bit 0 with a 1-in-7 flip, so lattice cells end
		/// FALSE as well as TRUE.
		fn collision_fixture() -> (Vec<usize>, Vec<i64>, ram_core::packed_bits::PackedBits, Vec<i64>)
		{
			let (num_train, tib, n_neurons, bits) = (200_000usize, 16usize, 8usize, 13usize);
			let pattern = |ex: usize| (ex as u32).wrapping_mul(2654435761) >> 16 & 0xFF;
			let bools: Vec<bool> = (0..num_train).flat_map(|ex| (0..tib).map(move |b| (pattern(ex) >> b) & 1 == 1)).collect();
			let targets = (0..num_train).map(|ex| ((pattern(ex) & 1) as i64) ^ (ex % 7 == 0) as i64).collect();
			let conns = (0..n_neurons).flat_map(|n| (0..bits).map(move |k| ((k + n) % tib) as i64)).collect();
			(vec![bits; n_neurons], conns, ram_core::packed_bits::PackedBits::from_bool_slice(&bools, tib), targets)
		}

		/// The modes whose GPU training must be exactly repeatable here: the
		/// lattice / set writers always, the OI-counter modes under OI.
		fn repeatable_modes() -> Vec<u8>
		{
			use ram_core::neuron_memory::*;
			[TERNARY, PLN, BINARY, QUAD_WEIGHTED, QSR].into_iter().filter(|&m| training_is_order_independent(m)).collect()
		}

		fn assert_same_export(a: &GenomeExport, b: &GenomeExport, what: &str)
		{
			assert_eq!(a.sparse_exports.len(), b.sparse_exports.len(), "{what}: sparse groups");
			for (sa, sb) in a.sparse_exports.iter().zip(&b.sparse_exports)
			{
				assert_eq!(sa.counts, sb.counts, "{what}: counts (unmerged duplicates?)");
				assert_eq!(sa.keys, sb.keys, "{what}: keys");
				assert_eq!(sa.values, sb.values, "{what}: cells");
			}
		}

		/// Lattice / set modes at z = 1 (one thread per neuron, race-free) vs
		/// high z (duplicate-key storm): the export's lattice join must rebuild
		/// the z = 1 memory exactly. Before 12/10/2026 lattice duplicates were
		/// exported unmerged — TERNARY/PLN/BINARY GPU training depended on
		/// scheduling at any z > 1 (production z <= 8 on small batches).
		#[test]
		fn lattice_z_parity_with_collisions()
		{
			if get_trainer().is_err()
			{
				eprintln!("[lattice_z_parity] no Metal device — skipping");
				return;
			}
			let (bits, conns, packed, targets) = collision_fixture();
			for mode in [ram_core::neuron_memory::TERNARY, ram_core::neuron_memory::PLN, ram_core::neuron_memory::BINARY]
			{
				let run = |z: u32| {
					let knobs = crate::train_knobs::TrainKnobs::with(Some(z), true);
					train_one_with(knobs, &bits, &conns, &packed, &targets, 16, 1.0, mode)
				};
				let reference = run(1);
				for z in [2u32, 8, 64, 1024]
				{
					assert_same_export(&reference, &run(z), &format!("mode {mode} z={z} vs z=1"));
				}
			}
		}

		/// Concurrent HOST callers (the production shape: `train_single_via_marker`
		/// from rayon workers, the B12 hybrid GPU thread beside the CPU arm,
		/// adaptive retrains in par_iter) each train in their own table on the
		/// shared queue. Eight threads x three rounds of the collision fixture at
		/// z = 64 must reproduce the serial export, every mode that is
		/// order-independent in this process.
		#[test]
		fn concurrent_gpu_training_is_deterministic()
		{
			if get_trainer().is_err()
			{
				eprintln!("[concurrent_train] no Metal device — skipping");
				return;
			}
			let (bits, conns, packed, targets) = collision_fixture();
			let knobs = crate::train_knobs::TrainKnobs::with(Some(64), true);
			for mode in repeatable_modes()
			{
				let train = || train_one_with(knobs, &bits, &conns, &packed, &targets, 16, 1.0, mode);
				let reference = train();
				let runs: Vec<GenomeExport> = std::thread::scope(|scope| {
					let handles: Vec<_> = (0..8).map(|_| scope.spawn(|| (0..3).map(|_| train()).collect::<Vec<_>>())).collect();
					handles.into_iter().flat_map(|h| h.join().expect("trainer thread panicked")).collect()
				});
				for (i, run) in runs.iter().enumerate()
				{
					assert_same_export(&reference, run, &format!("mode {mode} concurrent run {i}"));
				}
			}
		}

		/// Pure-math gate check: eval-in-place must fire for exactly the shapes
		/// that batched_train_offspring routes through the neuron-chunked path.
		#[test]
		fn budget_eligibility_matches_chunked_regime()
		{
			// UNSW/CICIDS-scale shapes stay under budget → export path.
			assert!(!single_genome_exceeds_batch_budget(
				&vec![16; 250],
				100_000,
				0.25
			));
			assert!(!single_genome_exceeds_batch_budget(
				&vec![34; 500],
				1_100_000,
				0.25
			));
			// 46M-flow production shape (250n × 48-64b) is the chunked regime.
			assert!(single_genome_exceeds_batch_budget(
				&vec![48; 250],
				37_000_000,
				0.25
			));
			assert!(single_genome_exceeds_batch_budget(
				&vec![64; 250],
				37_000_000,
				0.25
			));
		}

		/// CPU reference for the eval-in-place probe: walk an exported
		/// SparseGpuExport per (example, neuron) with the ORIGINAL (unpadded,
		/// uniform-bits) connections and ACCUMULATE integer votes (F=0, wF=1,
		/// wT=3, T=4; binary-search MISS → QUAD default WEAK_FALSE = 1) into
		/// `votes`. Requires the export to have been produced with
		/// WNN_EXPORT_SKIP_WF=0 so present-wF vs miss-wF distinctions can't hide a
		/// probe bug behind the filter's no-op identity. Returns (hits, misses).
		#[cfg(test)]
		fn accumulate_reference_votes(
			export: &GenomeExport,
			input: &ram_core::packed_bits::PackedBits,
			num_examples: usize,
			n_neurons: usize,
			bits: usize,
			conns: &[i64],
			votes: &mut [u32],
		) -> (usize, usize)
		{
			const VOTES_X4: [u32; 4] = [0, 1, 3, 4];
			let sparse = &export.sparse_exports[0];
			let (mut hits, mut misses) = (0usize, 0usize);
			for ex in 0..num_examples
			{
				let row = input.packed_row(ex);
				let mut sum = 0u32;
				for n in 0..n_neurons
				{
					let addr = ram_core::neuron_memory::compute_address_packed_bytes_sparse(
						row,
						&conns[n * bits..(n + 1) * bits],
						bits,
					);
					let start = sparse.offsets[n] as usize;
					let count = sparse.counts[n] as usize;
					let cell = match sparse.keys[start..start + count].binary_search(&addr)
					{
						Ok(i) =>
						{
							hits += 1;
							sparse.values[start + i]
						}
						Err(_) =>
						{
							misses += 1;
							1u8
						} // miss → QUAD_WEAK_FALSE
					};
					sum += VOTES_X4[(cell as usize).min(3)];
				}
				votes[ex] += sum;
			}
			(hits, misses)
		}

		/// Eval-in-place vote parity (opt-in like oi_z_parity_with_collisions:
		/// requires WNN_ORDER_INDEPENDENT_TRAIN=1; skips otherwise).
		///
		/// Trains one genome chunk-by-chunk (same dispatches as the chunked
		/// production path) and, for each chunk's SINGLE resident table, computes
		/// per-example vote sums BOTH ways:
		///   (a) the probe-eval kernel (marker_probe_eval.metal),
		///   (b) a CPU reference walking that same table's SparseGpuExport
		///       (WNN_EXPORT_SKIP_WF=0 so wF cells are present; misses default wF).
		/// Asserts EXACT integer equality across all eval AND train examples.
		///
		/// Probing the SAME table both ways is deliberate: two separate trainings
		/// of this contention-extreme data (a neuron whose 12-bit window sees only
		/// 4 distinct addresses × ~25K writes at z=1024) occasionally differ by a
		/// single dropped nudge (slot_nudge_oi 64-retry exhaustion) — a
		/// PRE-EXISTING cross-training nondeterminism that also flakes
		/// oi_z_parity_with_collisions ~4/20 isolated reruns. Same-table
		/// comparison isolates what this test is about: the Metal probe's
		/// chain-walk + inline oi_merge + oi_bin_to_cell + miss-default logic vs
		/// the Rust export's, on identical counters.
		///
		/// Data reuses the oi_z_parity collision trick (256 distinct 8-bit train
		/// patterns → address collisions + duplicate-key slots at high z), and the
		/// eval set contains both trained addresses (v < 256) and guaranteed
		/// misses (v ≥ 256 sets input bit 8, always 0 in training). sr=0.5
		/// exercises the per-chunk sampling-key slices (IDS-50).
		#[test]
		fn eval_in_place_vote_parity()
		{
			if !ram_core::neuron_memory::order_independent_training_enabled()
			{
				eprintln!("[eval_in_place_parity] WNN_ORDER_INDEPENDENT_TRAIN not set — skipping");
				return;
			}
			if get_trainer().is_err()
			{
				eprintln!("[eval_in_place_parity] no Metal device — skipping");
				return;
			}
			let num_train = 200_000usize;
			let total_input_bits = 16usize;
			let n_neurons = 8usize;
			// One above SPARSE_THRESHOLD (12) — the CPU reference reads the
			// sparse export; at or below the threshold the export is densified
			// (28/08/2026) and sparse_exports[0] panicked. See run_oi_z_parity.
			// Misses still come from input bit 8 (every neuron observes it with
			// conns (k+n) % 16 for n < 8).
			let bits = 13usize;
			let sample_rate = 0.5f32;

			let mut train_bools = vec![false; num_train * total_input_bits];
			for ex in 0..num_train
			{
				let v = (ex as u32).wrapping_mul(2654435761) >> 16 & 0xFF;
				for b in 0..total_input_bits
				{
					train_bools[ex * total_input_bits + b] = (v >> b) & 1 == 1;
				}
			}
			let packed_train =
				ram_core::packed_bits::PackedBits::from_bool_slice(&train_bools, total_input_bits);
			let targets: Vec<i64> = (0..num_train).map(|ex| (ex % 2) as i64).collect();

			// Eval: 4096 examples over 512 patterns — half hit trained addresses,
			// half (bit 8 set) miss every neuron's table.
			let num_eval = 4096usize;
			let mut eval_bools = vec![false; num_eval * total_input_bits];
			for ex in 0..num_eval
			{
				let v = (ex % 512) as u32;
				for b in 0..total_input_bits
				{
					eval_bools[ex * total_input_bits + b] = (v >> b) & 1 == 1;
				}
			}
			let packed_eval =
				ram_core::packed_bits::PackedBits::from_bool_slice(&eval_bools, total_input_bits);

			let bits_flat = vec![bits; n_neurons];
			let mut conns: Vec<i64> = Vec::with_capacity(n_neurons * bits);
			for n in 0..n_neurons
			{
				for k in 0..bits
				{
					conns.push(((k + n) % total_input_bits) as i64);
				}
			}

			// 3 neurons per chunk forces ceil(8/3) = 3 chunks.
			let chunk_n = 3usize;
			let full_keys = crate::neuron_sample_key::keys_for_genome(&bits_flat, &[n_neurons], &conns);
			let trainer = get_trainer().expect("trainer");
			let device = trainer.device();
			let prober = crate::marker_probe::get_prober(device).expect("prober");

			// Persistent probe buffers (mirror train_single_genome_chunked_scored_probe).
			let (packed_eval_u64, eval_words) = ram_core::neuron_memory::pack_packed_to_u64(&packed_eval);
			let eval_buf = device.new_buffer_with_data(
				packed_eval_u64.as_ptr() as *const _,
				(packed_eval_u64.len() * 8) as u64,
				MTLResourceOptions::StorageModeShared,
			);
			let (packed_train_u64, train_words) =
				ram_core::neuron_memory::pack_packed_to_u64(&packed_train);
			let train_buf = device.new_buffer_with_data(
				packed_train_u64.as_ptr() as *const _,
				(packed_train_u64.len() * 8) as u64,
				MTLResourceOptions::StorageModeShared,
			);
			let eval_votes_buf = crate::marker_probe::new_zeroed_vote_buffer(device, num_eval);
			let train_votes_buf = crate::marker_probe::new_zeroed_vote_buffer(device, num_train);
			let mut ref_eval = vec![0u32; num_eval];
			let mut ref_train = vec![0u32; num_train];
			let (mut eval_hits, mut eval_misses) = (0usize, 0usize);

			// wF cells kept in the export (explicit knobs — never set_var: other
			// tests train concurrently and would read it).
			let knobs = crate::train_knobs::TrainKnobs::with(None, false);
			let mut start = 0usize;
			while start < n_neurons
			{
				let end = (start + chunk_n).min(n_neurons);
				let chunk_bits = &bits_flat[start..end];
				let chunk_conns = &conns[start * bits..end * bits];
				let chunk_neurons = [end - start];
				let tb = train_batch_to_table(
					chunk_bits,
					&chunk_neurons,
					chunk_conns,
					1,
					1,
					&packed_train,
					&targets,
					&[],
					num_train,
					0,
					total_input_bits,
					0.5,
					sample_rate,
					42,
					None,
					Some(&full_keys[start..end]),
					ram_core::neuron_memory::QUAD_WEIGHTED,
					ram_core::cell_mode::WriteRule::Nudge,
					knobs,
				)
				.expect("chunk train failed");
				// (a) probe the resident table.
				let (markers_buf, keys_buf, values_buf) =
					tb.gpu_table.metal_buffers().expect("metal buffers");
				prober
					.probe_accumulate(
						&eval_buf,
						&tb.conn_buf,
						&tb.neuron_meta,
						&markers_buf,
						&keys_buf,
						&values_buf,
						&eval_votes_buf,
						num_eval,
						eval_words,
						1,
					)
					.expect("eval probe failed");
				prober
					.probe_accumulate(
						&train_buf,
						&tb.conn_buf,
						&tb.neuron_meta,
						&markers_buf,
						&keys_buf,
						&values_buf,
						&train_votes_buf,
						num_train,
						train_words,
						1,
					)
					.expect("train probe failed");
				// (b) export the SAME table, walk it on CPU.
				let exports =
					export_trained_batch(&tb, chunk_bits, &chunk_neurons).expect("chunk export failed");
				let (h, m) = accumulate_reference_votes(
					&exports[0],
					&packed_eval,
					num_eval,
					end - start,
					bits,
					chunk_conns,
					&mut ref_eval,
				);
				eval_hits += h;
				eval_misses += m;
				accumulate_reference_votes(
					&exports[0],
					&packed_train,
					num_train,
					end - start,
					bits,
					chunk_conns,
					&mut ref_train,
				);
				start = end;
			}

			assert!(
				eval_hits > 0 && eval_misses > 0,
				"eval set must exercise both hit and miss paths: hits={} misses={}",
				eval_hits,
				eval_misses
			);
			let probe_eval = crate::marker_probe::read_vote_buffer(&eval_votes_buf, num_eval);
			let probe_train = crate::marker_probe::read_vote_buffer(&train_votes_buf, num_train);
			assert_eq!(
				probe_eval, ref_eval,
				"eval vote sums differ from export-walk reference"
			);
			assert_eq!(
				probe_train, ref_train,
				"train vote sums differ from export-walk reference"
			);
			eprintln!(
				"[eval_in_place_parity] EXACT: {} eval ({} hits / {} misses) + {} train examples",
				num_eval, eval_hits, eval_misses, num_train
			);

			// Public-entry smoke: the wrapper composes the exact pieces verified
			// above; asserting only shape/bounds here because it RETRAINS (the
			// pre-existing cross-training drop nondeterminism, see doc comment).
			let cap = marker_capacity_for_train(num_train, bits, sample_rate);
			let scored = train_single_genome_chunked_scored_with_budget(
				&bits_flat,
				&conns,
				&packed_train,
				&targets,
				&[],
				num_train,
				0,
				total_input_bits,
				0.5,
				sample_rate,
				42,
				None,
				&packed_eval,
				num_eval,
				true,
				cap * 16 * chunk_n,
				ram_core::neuron_memory::QUAD_WEIGHTED,
			)
			.expect("scored wrapper failed");
			assert_eq!(scored.eval_scores.len(), num_eval);
			let train_scores = scored.train_scores.expect("train scores requested");
			assert_eq!(train_scores.len(), num_train);
			// votes <= 4 x neurons <=> score <= 1.0 (score = votes/4/neurons).
			assert!(
				scored.eval_scores.iter().all(|&v| (0.0..=1.0).contains(&v)),
				"eval score outside [0, 1] (a vote exceeded 4×neurons)"
			);
			assert!(
				train_scores.iter().all(|&v| (0.0..=1.0).contains(&v)),
				"train score outside [0, 1] (a vote exceeded 4×neurons)"
			);
		}

		/// Production-shape full-genome cycle benchmark (opt-in: WNN_BENCH=1).
		/// 250n × 64b × 10M examples @ sr=0.25 — the 46M-flow offspring shape
		/// scaled 3× down on examples (attribution ratios hold; memory-safe next
		/// to a live worker). Run with WNN_GPU_BATCHED_TRAIN_TRACE=1 for the
		/// per-phase breakdown (alloc / kernel / export+build).
		/// Run: WNN_BENCH=1 WNN_ORDER_INDEPENDENT_TRAIN=1 WNN_GPU_BATCHED_TRAIN_TRACE=1 \
		///   cargo test --release bench_prod_genome -- --nocapture --test-threads=1
		#[test]
		fn bench_prod_genome()
		{
			if std::env::var("WNN_BENCH").ok().as_deref() != Some("1")
			{
				return;
			}
			if get_trainer().is_err()
			{
				eprintln!("[bench_prod] no Metal device — skipping");
				return;
			}
			let num_train = 10_000_000usize;
			let total_input_bits = 96usize;
			let n_neurons = 250usize;
			let bits = 64usize;

			let mut bools = vec![false; num_train * total_input_bits];
			let mut state = 0x9E3779B97F4A7C15u64;
			for chunk in bools.chunks_mut(64)
			{
				state ^= state << 13;
				state ^= state >> 7;
				state ^= state << 17;
				for (i, b) in chunk.iter_mut().enumerate()
				{
					*b = (state >> (i % 64)) & 1 == 1;
				}
			}
			let packed = ram_core::packed_bits::PackedBits::from_bool_slice(&bools, total_input_bits);
			drop(bools);
			let targets: Vec<i64> = (0..num_train).map(|ex| (ex % 2) as i64).collect();

			let bits_flat = vec![bits; n_neurons];
			let mut conns: Vec<i64> = Vec::with_capacity(n_neurons * bits);
			for n in 0..n_neurons
			{
				for k in 0..bits
				{
					conns.push((((n * 37 + k * 11) ^ (k * 5)) % total_input_bits) as i64);
				}
			}

			// 2M-example eval set (shared by both paths' scoring phases).
			let num_eval = 2_000_000usize;
			let mut eval_bools = vec![false; num_eval * total_input_bits];
			let mut estate = 0xD1B54A32D192ED03u64;
			for chunk in eval_bools.chunks_mut(64)
			{
				estate ^= estate << 13;
				estate ^= estate >> 7;
				estate ^= estate << 17;
				for (i, b) in chunk.iter_mut().enumerate()
				{
					*b = (estate >> (i % 64)) & 1 == 1;
				}
			}
			let packed_eval =
				ram_core::packed_bits::PackedBits::from_bool_slice(&eval_bools, total_input_bits);
			drop(eval_bools);

			// EXPORT PATH: train + sorted export, then the sparse-GPU eval pass it
			// owes before any metric exists (same kernel compute_per_example_scores
			// uses in production).
			let t0 = std::time::Instant::now();
			let out = batched_train_offspring(
				&bits_flat,
				&[n_neurons],
				&conns,
				1,
				1,
				&packed,
				&targets,
				&[],
				num_train,
				0,
				total_input_bits,
				0.5,
				0.25,
				42,
				None,
				ram_core::neuron_memory::QUAD_WEIGHTED,
				ram_core::cell_mode::WriteRule::of_code(ram_core::neuron_memory::QUAD_WEIGHTED),
			)
			.expect("bench_prod train failed");
			let export_train_ms = t0.elapsed().as_secs_f64() * 1000.0;
			let keys: usize = out[0].sparse_exports.iter().map(|s| s.keys.len()).sum();
			let t_score = std::time::Instant::now();
			let sparse_eval =
				ram_core::metal_sparse::MetalSparseEvaluator::new().expect("sparse evaluator");
			let scores = crate::adaptive::evaluate_group_sparse_gpu(
				&sparse_eval,
				&packed_eval,
				&out[0].connections,
				&out[0].sparse_exports[0],
				&out[0].groups[0],
				num_eval,
				false, // coverage_aware: export-path timing bench, not the IDS scorer
				2,
				0.5,
				0,
				0, // example_offset: the whole scored set
			)
			.expect("export-path eval failed");
			let export_eval_ms = t_score.elapsed().as_secs_f64() * 1000.0;
			let export_total_ms = export_train_ms + export_eval_ms;
			eprintln!(
			"[bench_prod] EXPORT PATH 250n×64b×10M: train+export={:.0}ms + sparse-eval({}ex)={:.0}ms → total={:.0}ms  exported_keys={} ({:.1} GB export)",
			export_train_ms, num_eval, export_eval_ms, export_total_ms, keys, (keys * 9) as f64 / 1e9,
		);
			let export_scores_probe: Vec<f32> = scores.iter().take(4).copied().collect();
			drop(scores);
			drop(out);

			// FUSED PATH (OI only): same training dispatches, each chunk scored by
			// probing the resident table — no sorted export, no separate eval pass.
			if !ram_core::neuron_memory::order_independent_training_enabled()
			{
				eprintln!("[bench_prod] fused variant needs WNN_ORDER_INDEPENDENT_TRAIN=1 — skipping");
				return;
			}
			let t1 = std::time::Instant::now();
			let scored = train_single_genome_chunked_scored_probe(
				&bits_flat,
				&conns,
				&packed,
				&targets,
				&[],
				num_train,
				0,
				total_input_bits,
				0.5,
				0.25,
				42,
				None,
				&packed_eval,
				num_eval,
				None,
				ram_core::neuron_memory::QUAD_WEIGHTED,
			)
			.expect("bench_prod fused failed");
			let fused_ms = t1.elapsed().as_secs_f64() * 1000.0;
			let nonzero = scored.eval_scores.iter().filter(|&&v| v > 0.0).count();
			eprintln!(
			"[bench_prod] FUSED PATH  250n×64b×10M + {}-example probe: total={:.0}ms (export+eval skipped) → {:.2}x vs export-path total  nonzero_votes={}  (export scores head: {:?})",
			num_eval, fused_ms, export_total_ms / fused_ms.max(1.0), nonzero, export_scores_probe,
		);
		}

		/// Occupancy benchmark for the neuron-chunked path (opt-in: WNN_BENCH=1).
		/// Production-shaped: 32 neurons × 24 bits × 10M examples @ sr=0.25 —
		/// the 46M-flow chunk regime where ng×n=32 caps the grid at 256 threads.
		/// Sweeps WNN_EXAMPLE_CHUNKS to measure z-axis occupancy scaling.
		/// Run: WNN_BENCH=1 cargo test --release bench_chunked_z_sweep -- --nocapture
		#[test]
		fn bench_chunked_z_sweep()
		{
			if std::env::var("WNN_BENCH").ok().as_deref() != Some("1")
			{
				return;
			}
			if get_trainer().is_err()
			{
				eprintln!("[bench] no Metal device — skipping");
				return;
			}
			let num_train = 10_000_000usize;
			let total_input_bits = 96usize;
			let n_neurons = 32usize;
			let bits = 24usize;

			let mut bools = vec![false; num_train * total_input_bits];
			let mut state = 0x2545F4914F6CDD1Du64;
			for chunk in bools.chunks_mut(64)
			{
				state ^= state << 13;
				state ^= state >> 7;
				state ^= state << 17;
				for (i, b) in chunk.iter_mut().enumerate()
				{
					*b = (state >> (i % 64)) & 1 == 1;
				}
			}
			let packed = ram_core::packed_bits::PackedBits::from_bool_slice(&bools, total_input_bits);
			drop(bools);
			let targets: Vec<i64> = (0..num_train).map(|ex| (ex % 2) as i64).collect();

			let bits_flat = vec![bits; n_neurons];
			let mut conns: Vec<i64> = Vec::with_capacity(n_neurons * bits);
			for n in 0..n_neurons
			{
				for k in 0..bits
				{
					conns.push((((n * 37 + k * 11) ^ (k * 5)) % total_input_bits) as i64);
				}
			}

			for z in [8u32, 64, 256, 1024]
			{
				let knobs = crate::train_knobs::TrainKnobs::from_env();
				let knobs = crate::train_knobs::TrainKnobs::with(Some(z), knobs.export_skip_wf);
				let t0 = std::time::Instant::now();
				let out = [train_one_with(
					knobs,
					&bits_flat,
					&conns,
					&packed,
					&targets,
					total_input_bits,
					0.25,
					ram_core::neuron_memory::QUAD_WEIGHTED,
				)];
				let total: u32 = out[0]
					.sparse_exports
					.iter()
					.map(|s| s.counts.iter().sum::<u32>())
					.sum();
				eprintln!(
					"[bench] z={:4}  wall={:8.1}ms  writes={}",
					z,
					t0.elapsed().as_secs_f64() * 1000.0,
					total
				);
			}
		}
	}
} // mod batched_path

#[cfg(target_os = "macos")]
pub use batched_path::{
	batched_train_offspring, single_genome_exceeds_batch_budget, train_single_genome_chunked_scored_probe,
	ChunkedVoteSums,
};
