//! Dense RAMLM forward pass on Metal GPU (language modeling).
//!
//! LM-domain ONLY: the dense forward over a large vocabulary (50K clusters),
//! using `ramlm.metal`. The IDS genome-batch evaluators live in
//! `metal_genome_eval.rs`; the shared sparse forward lives in
//! `ram_core::metal_sparse`. Slimmed to LM-only in the 2026-06-19 crate split.

use ram_core::mtl::*;
use std::mem;

/// Parameters struct (must match shader)
#[repr(C)]
struct RAMLMParams
{
	num_examples: u32,
	words_per_example: u32,
	num_neurons: u32,
	bits_per_neuron: u32,
	neurons_per_cluster: u32,
	num_clusters: u32,
	words_per_neuron: u32,
	empty_value: f32,
	memory_mode: u32,
	// Mirrors RAMLMParams in shaders/ramlm.metal EXACTLY — example_offset
	// also keeps run_seed 8B-aligned on both sides.
	coverage_aware: u32,
	addresses_per_neuron: u32,
	example_offset: u32,
	run_seed: u64,
}

/// Metal-based RAMLM evaluator
pub struct MetalRAMLMEvaluator
{
	device: Device,
	command_queue: CommandQueue,
	forward_pipeline: ComputePipelineState,
	forward_per_example_pipeline: ComputePipelineState,
	/// `ramlm_forward_weighted`: distinct-slot layout with per-slot
	/// multiplicities (duplicate-aware scoring, worker ABI 23).
	weighted_pipeline: ComputePipelineState,
}

impl MetalRAMLMEvaluator
{
	/// Check if Metal is available
	pub fn is_available() -> bool
	{
		Device::system_default().is_some()
	}

	/// Get device info
	pub fn device_info() -> Result<String, String>
	{
		let device = Device::system_default().ok_or("No Metal device found")?;
		Ok(format!(
			"Device: {}\nUnified Memory: {}\nMax Threads/Group: {}",
			device.name(),
			device.has_unified_memory(),
			device.max_threads_per_threadgroup().width
		))
	}

	/// Create new Metal RAMLM evaluator
	pub fn new() -> Result<Self, String>
	{
		let device = Device::system_default().ok_or("No Metal device found")?;
		let command_queue = device.new_command_queue();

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
		// Compile Metal shader
		let shader_source = concat!(
			include_str!("core/shaders/common.metal"),
			"\n",
			include_str!("shaders/ramlm.metal")
		);
		let library = device
			.new_library_with_source(shader_source, &CompileOptions::new())
			.map_err(|e| format!("Failed to compile RAMLM shader: {}", e))?;

		// Get kernel functions
		let forward_kernel = library
			.get_function("ramlm_forward_pass", None)
			.map_err(|e| format!("Failed to get forward kernel: {}", e))?;

		let forward_per_example_kernel = library
			.get_function("ramlm_forward_pass_per_example", None)
			.map_err(|e| format!("Failed to get forward_per_example kernel: {}", e))?;

		// Create pipelines
		let forward_pipeline = device
			.new_compute_pipeline_state_with_function(&forward_kernel)
			.map_err(|e| format!("Failed to create forward pipeline: {}", e))?;

		let forward_per_example_pipeline = device
			.new_compute_pipeline_state_with_function(&forward_per_example_kernel)
			.map_err(|e| format!("Failed to create forward_per_example pipeline: {}", e))?;

		let weighted_pipeline = library
			.get_function("ramlm_forward_weighted", None)
			.and_then(|f| device.new_compute_pipeline_state_with_function(&f))
			.map_err(|e| format!("Failed to create weighted forward pipeline: {}", e))?;

		Ok(Self {
			device,
			command_queue,
			forward_pipeline,
			forward_per_example_pipeline,
			weighted_pipeline,
		})
	}

	/// Batch forward pass on GPU
	///
	/// Args:
	///   packed_input: [num_examples * words_per_example] packed u64 rows — a
	///     `PackedBits` (aliased, no copy) or a bare word slice (copied)
	///   connections_flat: [num_neurons * bits_per_neuron] connection indices
	///   memory_words: [num_neurons * words_per_neuron] packed memory
	///   ... dimension parameters ...
	///
	/// Returns: [num_examples * num_clusters] probabilities
	pub fn forward_batch(
		&self,
		packed_input: ram_core::metal_input_buffer::GpuInputRows<'_>,
		connections_flat: &[i64],
		memory_words: &[i64],
		num_examples: usize,
		words_per_example: usize,
		num_neurons: usize,
		bits_per_neuron: usize,
		neurons_per_cluster: usize,
		num_clusters: usize,
		words_per_neuron: usize,
		memory_mode: u8,
		empty_value: f32,
		run_seed: u64,
		// Global index of row 0 in the QSR/PLN coin key: 0 for a whole set, a
		// streamed chunk's start row otherwise (see MetalSparseEvaluator::
		// forward_batch_sparse). Ignored by the deterministic modes.
		example_offset: u32,
		// coverage: dense bitmap (GenomeExport::dense_coverage); EMPTY when not
		// tracked, in which case every cell reads as covered.
		coverage: &[u64],
		coverage_aware: bool,
		// Neurons SCORED per cluster (a coalesced group's actual_neurons);
		// None = every cluster scores all `neurons_per_cluster`.
		actual_neurons: Option<&[u32]>,
	) -> Result<Vec<f32>, String>
	{
		if num_examples == 0
		{
			return Ok(vec![]);
		}
		let cluster_neurons = cluster_neuron_counts(actual_neurons, neurons_per_cluster, num_clusters)?;

		// Convert i64 connections to i32 for GPU
		let connections_i32: Vec<i32> = connections_flat.iter().map(|&c| c as i32).collect();

		let params = RAMLMParams {
			num_examples: num_examples as u32,
			words_per_example: words_per_example as u32,
			num_neurons: num_neurons as u32,
			bits_per_neuron: bits_per_neuron as u32,
			neurons_per_cluster: neurons_per_cluster as u32,
			num_clusters: num_clusters as u32,
			words_per_neuron: words_per_neuron as u32,
			empty_value,
			memory_mode: memory_mode as u32,
			// has_coverage doubles as the flag: 0 means "not tracked", and the
			// shader then reads every cell as covered.
			coverage_aware: u32::from(coverage_aware && !coverage.is_empty()),
			// Only meaningful for dense groups (bits <= SPARSE_THRESHOLD); a
			// sparse width would overflow the shift, so clamp rather than UB.
			addresses_per_neuron: 1u32.checked_shl(bits_per_neuron as u32).unwrap_or(0),
			example_offset,
			run_seed,
		};

		// Create buffers (a PackedBits input is aliased — no copy)
		let input = packed_input.upload(&self.device);
		let input_buffer = input.buffer();

		let conn_buffer = self.buffer_of(&connections_i32);

		let memory_buffer = self.buffer_of(memory_words);

		// Metal refuses a zero-length buffer, so an untracked bitmap becomes a
		// 1-element dummy the shader never reads (coverage_aware == 0).
		let coverage_src: &[u64] = if coverage.is_empty() { &[0u64] } else { coverage };
		let coverage_buffer = self.buffer_of(coverage_src);

		let params_buffer = self.buffer_of(std::slice::from_ref(&params));
		let cluster_neurons_buffer = self.buffer_of(&cluster_neurons);

		// Output buffer
		let output_size = num_examples * num_clusters;
		let output_buffer = self.device.new_buffer(
			(output_size.max(1) * mem::size_of::<f32>()) as u64,
			MTLResourceOptions::StorageModeShared,
		);

		// Choose kernel based on problem size
		// For large num_clusters (50K vocab), per-example is more memory-efficient
		let use_per_example = num_clusters > 1000;

		let command_buffer = self.command_queue.new_command_buffer();
		let encoder = command_buffer.new_compute_command_encoder();

		if use_per_example
		{
			// One thread per example
			encoder.set_compute_pipeline_state(&self.forward_per_example_pipeline);
			encoder.set_buffer(0, Some(input_buffer), 0);
			encoder.set_buffer(1, Some(&conn_buffer), 0);
			encoder.set_buffer(2, Some(&memory_buffer), 0);
			encoder.set_buffer(3, Some(&params_buffer), 0);
			encoder.set_buffer(4, Some(&output_buffer), 0);
			encoder.set_buffer(5, Some(&coverage_buffer), 0);
			encoder.set_buffer(6, Some(&cluster_neurons_buffer), 0);

			let grid_size = MTLSize::new(num_examples as u64, 1, 1);
			let max_threads = self
				.forward_per_example_pipeline
				.max_total_threads_per_threadgroup();
			let thread_group_size = MTLSize::new(max_threads.min(num_examples as u64), 1, 1);
			encoder.dispatch_threads(grid_size, thread_group_size);
		}
		else
		{
			// One thread per (cluster, example) pair
			encoder.set_compute_pipeline_state(&self.forward_pipeline);
			encoder.set_buffer(0, Some(input_buffer), 0);
			encoder.set_buffer(1, Some(&conn_buffer), 0);
			encoder.set_buffer(2, Some(&memory_buffer), 0);
			encoder.set_buffer(3, Some(&params_buffer), 0);
			encoder.set_buffer(4, Some(&output_buffer), 0);
			encoder.set_buffer(5, Some(&coverage_buffer), 0);
			encoder.set_buffer(6, Some(&cluster_neurons_buffer), 0);

			let grid_size = MTLSize::new(num_clusters as u64, num_examples as u64, 1);
			let thread_group_size =
				MTLSize::new(32.min(num_clusters as u64), 8.min(num_examples as u64), 1);
			encoder.dispatch_threads(grid_size, thread_group_size);
		}

		encoder.end_encoding();
		command_buffer.commit();
		command_buffer.wait_until_completed();

		// Read results
		let result_ptr = output_buffer.contents() as *const f32;
		let results: Vec<f32> = unsafe { std::slice::from_raw_parts(result_ptr, output_size).to_vec() };

		Ok(results)
	}
}

impl MetalRAMLMEvaluator
{
	/// Duplicate-aware dense forward over a DISTINCT-slot layout (`stride`
	/// slots per cluster; see `ram_core::slot_weights::SlotWeights`). Same
	/// per-mode accumulation as `forward_batch` (one template,
	/// `accumulate_dense_m`); output [num_examples * num_clusters]. Only under
	/// the caller's exactness gate (deterministic mode, quarter weights).
	#[allow(clippy::too_many_arguments)]
	pub fn forward_batch_weighted(
		&self,
		packed_input: ram_core::metal_input_buffer::GpuInputRows<'_>,
		connections_flat: &[i64],
		memory_words: &[i64],
		num_examples: usize,
		words_per_example: usize,
		bits_per_neuron: usize,
		stride: usize,
		words_per_neuron: usize,
		memory_mode: u8,
		empty_value: f32,
		run_seed: u64,
		example_offset: u32,
		coverage: &[u64],
		coverage_aware: bool,
		weights: ram_core::slot_weights::SlotWeights<'_>,
	) -> Result<Vec<f32>, String>
	{
		let num_clusters = weights.distinct.len();
		weights.validate(num_clusters, stride)?;
		if num_examples == 0
		{
			return Ok(vec![]);
		}
		let connections_i32: Vec<i32> = connections_flat.iter().map(|&c| c as i32).collect();
		let params = RAMLMParams {
			num_examples: num_examples as u32,
			words_per_example: words_per_example as u32,
			num_neurons: (num_clusters * stride) as u32,
			bits_per_neuron: bits_per_neuron as u32,
			neurons_per_cluster: stride as u32,
			num_clusters: num_clusters as u32,
			words_per_neuron: words_per_neuron as u32,
			empty_value,
			memory_mode: memory_mode as u32,
			coverage_aware: u32::from(coverage_aware && !coverage.is_empty()),
			addresses_per_neuron: 1u32.checked_shl(bits_per_neuron as u32).unwrap_or(0),
			example_offset,
			run_seed,
		};
		let coverage_src: &[u64] = if coverage.is_empty() { &[0u64] } else { coverage };
		let input = packed_input.upload(&self.device);
		let buffers = [
			input.buffer(),
			&self.buffer_of(&connections_i32),
			&self.buffer_of(memory_words),
			&self.buffer_of(std::slice::from_ref(&params)),
		];
		let (rows, cols) = (num_examples as u64, num_clusters as u64);
		let output = self.device.new_buffer((rows * cols).max(1) * mem::size_of::<f32>() as u64, MTLResourceOptions::StorageModeShared);
		let tail = [
			&self.buffer_of(coverage_src),
			&self.buffer_of(weights.distinct),
			&self.buffer_of(weights.slot_mult),
			&self.buffer_of(weights.norm),
		];
		let command_buffer = self.command_queue.new_command_buffer();
		let encoder = command_buffer.new_compute_command_encoder();
		encoder.set_compute_pipeline_state(&self.weighted_pipeline);
		for (i, b) in buffers.iter().enumerate()
		{
			encoder.set_buffer(i as u64, Some(*b), 0);
		}
		encoder.set_buffer(4, Some(&output), 0);
		for (i, b) in tail.iter().enumerate()
		{
			encoder.set_buffer(5 + i as u64, Some(*b), 0);
		}
		encoder.dispatch_threads(MTLSize::new(cols, rows, 1), MTLSize::new(32.min(cols).max(1), 8.min(rows), 1));
		encoder.end_encoding();
		command_buffer.commit();
		command_buffer.wait_until_completed();
		let ptr = output.contents() as *const f32;
		Ok(unsafe { std::slice::from_raw_parts(ptr, (rows * cols) as usize).to_vec() })
	}

	fn buffer_of<T>(&self, data: &[T]) -> Buffer
	{
		ram_core::metal_buffer::shared_buffer_of(&self.device, data)
	}
}

/// Neurons SCORED per cluster, one u32 per cluster (the kernels' mean
/// denominator). A coalesced group lays clusters out at its bucket MAX
/// `neurons_per_cluster` but scores only each cluster's actual neurons — the
/// CPU scorers' rule. Until 12/10/2026 the GPU averaged over the padded MAX.
pub(crate) fn cluster_neuron_counts(
	actual_neurons: Option<&[u32]>,
	neurons_per_cluster: usize,
	num_clusters: usize,
) -> Result<Vec<u32>, String>
{
	match actual_neurons
	{
		None => Ok(vec![neurons_per_cluster as u32; num_clusters.max(1)]),
		Some(a) if a.len() == num_clusters && a.iter().all(|&n| n as usize <= neurons_per_cluster) => Ok(a.to_vec()),
		Some(a) => Err(format!(
			"actual_neurons {:?} must have {} entries, each <= neurons_per_cluster {}",
			a, num_clusters, neurons_per_cluster
		)),
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn test_metal_available()
	{
		// Should be available on any Mac with Metal support
		if MetalRAMLMEvaluator::is_available()
		{
			println!("Metal available!");
			println!("{}", MetalRAMLMEvaluator::device_info().unwrap());
		}
		else
		{
			println!("Metal not available (running in VM or non-Mac?)");
		}
	}
}
