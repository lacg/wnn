//! marker_probe.rs — eval-in-place probe dispatch (07/07/2026).
//!
//! Dispatches shaders/marker_probe_eval.metal against a trained-but-still-
//! resident MarkerHashTable: per (example, neuron-in-chunk) the kernel probes
//! the table (linear chain, inline oi_merge of duplicate-key slots, inline
//! oi_bin_to_cell) and atomically accumulates integer vote sums (cell weight
//! quantized ×4) into a persistent votes buffer. Used by
//! `marker_train::train_single_genome_chunked_scored_probe` to skip the sorted
//! sparse export for fitness-only evaluations in the over-budget chunked
//! regime. OI mode only — the caller gates.

#[cfg(target_os = "macos")]
pub mod metal_impl
{

	use ram_core::mtl::{
		CompileOptions, ComputePipelineState, Device, MTLLanguageVersion, MTLResourceOptions, MTLSize,
	};
	use std::sync::OnceLock;

	use crate::marker_train::NeuronTrainMeta;

	const SHADER_SOURCE: &str = concat!(
		include_str!("core/shaders/common.metal"),
		"\n",
		include_str!("core/shaders/marker_slots.metal"),
		"\n",
		include_str!("shaders/marker_direct.metal"),
		"\n", // IDS-34 direct-addressed slot regions
		include_str!("shaders/marker_probe_eval.metal"),
	);

	/// Host-chunk size along the example axis. Bounds per-dispatch wall time so
	/// the cooperative SIGTERM cancel flag is polled at most one dispatch apart
	/// (same rationale as MarkerTrainer::train's 5M-example default).
	const PROBE_EXAMPLES_PER_DISPATCH: u32 = 5_000_000;

	#[repr(C)]
	#[derive(Clone, Copy, Debug)]
	struct ProbeParams
	{
		num_examples: u32,
		num_neurons: u32,
		words_per_example: u32,
		num_clusters: u32,
		example_offset: u32,
		examples_in_dispatch: u32,
	}

	#[repr(C)]
	#[derive(Clone, Copy, Debug)]
	struct VoteScoreParams
	{
		count: u32,
		neurons_per_cluster: u32,
	}

	pub struct MarkerProber
	{
		device: Device,
		command_queue: ram_core::mtl::CommandQueue,
		pipeline: ComputePipelineState,
		/// `marker_votes_to_scores`: the export path's GPU score division.
		scores_pipeline: ComputePipelineState,
	}

	impl MarkerProber
	{
		pub fn new(device: &Device) -> Result<Self, String>
		{
			// IDS-93 (Luiz, 05/12/2026), CPU/Metal score discrepancy: ACCEPTED and documented.
			// The Metal shaders compile with fast math (Metal's default), kept on purpose for
			// speed. The final per-score `sum / count` is therefore computed as
			// `sum * rcp(count)`, which is 1 ulp off for some counts (the first is 33; 53,729
			// of the odd counts below 2^20 on the M4 Max). Fast-math `exp`/`log` in the CE
			// kernels are not correctly rounded either (up to 16 / 3 ulp). The CPU fallback
			// divides exactly, so it can differ from Metal by 1 ulp per score and by about
			// 5e-8 relative in CE. Impact: margin scores are quantised, so many examples tie,
			// and a 1-ulp shift can move a tied group across the calibrated threshold.
			// Measured in the 05/12 gate on case b34_s0, margin_val_cal: FPR 0.907% on Metal
			// vs 0.202% with exact division, acc +0.14 pp; usually the difference is about
			// 0.01 pp F1. All production/paper numbers are computed on Metal and are
			// self-consistent. Results from the CPU fallback, a non-Apple machine or
			// exact-arithmetic hardware (the FPGA) can differ on those tie plateaus.
			// Reference: Plane IDS-93.
			let opts = CompileOptions::new();
			opts.set_language_version(MTLLanguageVersion::V3_1);
			let library = device
				.new_library_with_source(SHADER_SOURCE, &opts)
				.map_err(|e| format!("marker_probe_eval.metal compile failed: {}", e))?;
			Ok(Self {
				device: device.clone(),
				command_queue: device.new_command_queue(),
				pipeline: Self::pipeline(device, &library, "marker_probe_eval")?,
				scores_pipeline: Self::pipeline(device, &library, "marker_votes_to_scores")?,
			})
		}

		fn pipeline(device: &Device, library: &ram_core::mtl::Library, name: &str) -> Result<ComputePipelineState, String>
		{
			let kernel = library.get_function(name, None).map_err(|e| format!("get_function {}: {}", name, e))?;
			device
				.new_compute_pipeline_state_with_function(&kernel)
				.map_err(|e| format!("pipeline {}: {}", name, e))
		}

		/// Per-example scores from a vote buffer, computed on the GPU with the
		/// sparse forward pass's exact float expression (see the kernel's note:
		/// bit-identical to the export path's scorer).
		pub fn votes_to_scores(&self, votes: &ram_core::mtl::Buffer, count: usize, neurons_per_cluster: usize) -> Vec<f32>
		{
			if count == 0
			{
				return Vec::new();
			}
			let params = VoteScoreParams {
				count: count as u32,
				neurons_per_cluster: neurons_per_cluster as u32,
			};
			let params_buf = self.device.new_buffer_with_data(
				&params as *const _ as *const _,
				std::mem::size_of::<VoteScoreParams>() as u64,
				MTLResourceOptions::StorageModeShared,
			);
			let scores = self.device.new_buffer((count * 4) as u64, MTLResourceOptions::StorageModeShared);
			let cmd = self.command_queue.new_command_buffer();
			let enc = cmd.new_compute_command_encoder();
			enc.set_compute_pipeline_state(&self.scores_pipeline);
			enc.set_buffer(0, Some(votes), 0);
			enc.set_buffer(1, Some(&params_buf), 0);
			enc.set_buffer(2, Some(&scores), 0);
			let tg = self.scores_pipeline.max_total_threads_per_threadgroup().min(256);
			enc.dispatch_threads(MTLSize::new(count as u64, 1, 1), MTLSize::new(tg, 1, 1));
			enc.end_encoding();
			cmd.commit();
			cmd.wait_until_completed();
			unsafe { std::slice::from_raw_parts(scores.contents() as *const f32, count) }.to_vec()
		}

		/// Probe the (still-resident) table for every (example, neuron) pair and
		/// accumulate integer votes into `votes` (u32 × num_examples × num_clusters,
		/// caller-zeroed once; accumulation persists across chunk calls). All
		/// buffers must live on this prober's device (= the trainer's device).
		#[allow(clippy::too_many_arguments)]
		pub fn probe_accumulate(
			&self,
			packed_examples: &ram_core::mtl::Buffer,
			connections: &ram_core::mtl::Buffer,
			neuron_meta: &[NeuronTrainMeta],
			slot_markers: &ram_core::mtl::Buffer,
			slot_keys: &ram_core::mtl::Buffer,
			slot_values: &ram_core::mtl::Buffer,
			votes: &ram_core::mtl::Buffer,
			num_examples: usize,
			words_per_example: usize,
			num_clusters: usize,
		) -> Result<(), String>
		{
			if num_examples == 0 || neuron_meta.is_empty()
			{
				return Ok(());
			}
			let meta_bytes = (neuron_meta.len() * std::mem::size_of::<NeuronTrainMeta>()) as u64;
			let meta_buf = self.device.new_buffer_with_data(
				neuron_meta.as_ptr() as *const _,
				meta_bytes,
				MTLResourceOptions::StorageModeShared,
			);

			let num_neurons = neuron_meta.len() as u32;
			let total = num_examples as u32;
			let mut chunk_start: u32 = 0;
			while chunk_start < total
			{
				// Cancel poll BEFORE each dispatch (mirrors MarkerTrainer::train).
				if ram_core::cancel::check_cancel()
				{
					return Err("cancelled".to_string());
				}
				let chunk_count = PROBE_EXAMPLES_PER_DISPATCH.min(total - chunk_start);
				let params = ProbeParams {
					num_examples: total,
					num_neurons,
					words_per_example: words_per_example as u32,
					num_clusters: num_clusters as u32,
					example_offset: chunk_start,
					examples_in_dispatch: chunk_count,
				};
				let params_buf = self.device.new_buffer_with_data(
					&params as *const _ as *const _,
					std::mem::size_of::<ProbeParams>() as u64,
					MTLResourceOptions::StorageModeShared,
				);

				// X = examples (SIMD-coalesced same-neuron table access), Y = neurons.
				let grid = MTLSize::new(chunk_count as u64, num_neurons as u64, 1);
				let max_threads = self.pipeline.max_total_threads_per_threadgroup();
				let tg_x = 256u64.min(max_threads).min((chunk_count as u64).max(1));
				let tg_y = (max_threads / tg_x).max(1).min((num_neurons as u64).max(1));
				let tg = MTLSize::new(tg_x, tg_y, 1);

				let cmd = self.command_queue.new_command_buffer();
				let enc = cmd.new_compute_command_encoder();
				enc.set_compute_pipeline_state(&self.pipeline);
				enc.set_buffer(0, Some(packed_examples), 0);
				enc.set_buffer(1, Some(connections), 0);
				enc.set_buffer(2, Some(&meta_buf), 0);
				enc.set_buffer(3, Some(&params_buf), 0);
				enc.set_buffer(4, Some(slot_markers), 0);
				enc.set_buffer(5, Some(slot_keys), 0);
				enc.set_buffer(6, Some(slot_values), 0);
				enc.set_buffer(7, Some(votes), 0);
				enc.dispatch_threads(grid, tg);
				enc.end_encoding();
				cmd.commit();
				cmd.wait_until_completed();
				chunk_start += chunk_count;
			}
			Ok(())
		}
	}

	/// Lazy global prober (pipeline compilation amortized). Initialized with the
	/// trainer's device so all probe buffers share one Metal device.
	static GLOBAL_PROBER: OnceLock<Result<MarkerProber, String>> = OnceLock::new();

	pub fn get_prober(device: &Device) -> Result<&'static MarkerProber, String>
	{
		let result = GLOBAL_PROBER.get_or_init(|| MarkerProber::new(device));
		match result
		{
			Ok(p) => Ok(p),
			Err(e) => Err(e.clone()),
		}
	}

	/// Allocate a zero-initialized u32 vote buffer of `len` entries.
	pub fn new_zeroed_vote_buffer(device: &Device, len: usize) -> ram_core::mtl::Buffer
	{
		let bytes = (len.max(1) * 4) as u64;
		let buf = device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
		unsafe {
			std::ptr::write_bytes(buf.contents() as *mut u8, 0, bytes as usize);
		}
		buf
	}

	/// Read a vote buffer back into a Vec<u32> (tests: the production path
	/// reads scores via `MarkerProber::votes_to_scores`).
	#[cfg(test)]
	pub fn read_vote_buffer(buf: &ram_core::mtl::Buffer, len: usize) -> Vec<u32>
	{
		let ptr = buf.contents() as *const u32;
		unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
	}
} // mod metal_impl

#[cfg(target_os = "macos")]
pub use metal_impl::{get_prober, new_zeroed_vote_buffer};
#[cfg(all(test, target_os = "macos"))]
pub use metal_impl::read_vote_buffer;
