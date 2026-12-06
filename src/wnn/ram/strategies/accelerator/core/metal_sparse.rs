//! Sparse-RAM GPU forward evaluation (binary search over sorted addresses).
//!
//! Shared substrate primitive — the GPU half of the sparse `Memory` backend
//! (`sparse_memory.rs`). Used by IDS evaluation AND the drone controller (via
//! sparse_memory), so it lives in `ram_core`, not in the LM-specific
//! (`metal_ramlm.rs`) or IDS-eval (`metal_genome_eval.rs`) files. Extracted
//! from the former monolithic metal_ramlm.rs in the 2026-06-19 crate split.

use crate::mtl::*;
use std::mem;

/// Compute default cell value for a memory mode — the IDS lean
/// (`UnwrittenLean::False`: a 4-state miss reads WEAK_FALSE).
pub fn default_cell_for_mode(memory_mode: u8) -> u32
{
	// The table lives on `CellMode` (cell_mode.rs) — one source for macOS, the
	// non-macOS stub and the public API. Unknown codes fall to WEAK_FALSE as
	// before (the kernels treat any unknown mode as QUAD).
	crate::cell_mode::CellMode::from_u8(memory_mode).map_or(1, |m| m.default_cell(crate::cell_mode::UnwrittenLean::False) as u32)
}

/// Coverage-aware miss default (28/08/2026, docs/COVERAGE_AWARE_SCORER_SPEC.md).
///
/// A SPARSE lookup miss means the class never addressed this cell — it has no
/// evidence, not weak evidence. The default rule credits a miss with the mode's
/// "empty" cell, which in QUAD is WEAK_FALSE = **0.25**, while a class that
/// LEARNED to reject the row commits to FALSE = **0.0**. So ignorance outranks
/// knowledge, and the emptiest class wins a raw argmax by abstention: measured
/// on UNSW temporal_3way, Worms (97 train rows) absorbs 508x its fair share of
/// all misclassifications, and over-absorption against train support runs
/// rho = -0.930 over ten classes.
///
/// With `coverage_aware`, a miss instead resolves to **cell 0**, whose weight is
/// 0.0 in EVERY mode — QUAD_FALSE, BINARY FALSE and TERNARY FALSE alike; QSR's
/// coin fires at p = QUAD_WEIGHTS[0] = 0.0 (deterministic) and PLN randomises
/// only its u-state (cell 2). The denominator stays the cluster's neuron count,
/// so the score becomes `sum(w over HITS) / n_c`: a class is penalised in
/// proportion to how much of its memory is empty, and cannot be gamed by a
/// single lucky hit the way a mean-over-hits-only rule could.
///
/// `coverage_aware == false` returns `default_cell_for_mode` unchanged, so the
/// flag is bit-exact OFF. BINARY is a no-op under it (already 0) — which is
/// exactly why the BINARY arm is the falsification of this mechanism.
///
/// DENSE groups (bits <= 12) are unaffected by construction: they read the real
/// cell out of the packed word and never consult a miss default. They also
/// CANNOT support this rule — `oi_bin_to_cell` collapses obs==0, obs==1&net<0
/// and obs>=2&net==0 all onto WEAK_FALSE, so ignorance is unrecoverable there.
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

/// Metal-based sparse RAMLM evaluator using binary search
/// Works with high-bit architectures (11-30+ bits) that can't use dense storage
pub struct MetalSparseEvaluator
{
	device: Device,
	command_queue: CommandQueue,
	sparse_forward_pipeline: ComputePipelineState,
	sparse_forward_per_example_pipeline: ComputePipelineState,
	general_forward_pipeline: ComputePipelineState,
	/// `sparse_forward_to_buffer_masked`: coalesced groups (per-cluster
	/// actual neuron counts inside a bucket-MAX layout).
	masked_forward_pipeline: ComputePipelineState,
	/// `sparse_forward_weighted`: distinct-slot layout with per-slot
	/// multiplicities (duplicate-aware scoring, worker ABI 23).
	weighted_forward_pipeline: ComputePipelineState,
}

/// Mirrors `SparseToBufferMaskedParams` in shaders/sparse_forward.metal.
#[repr(C)]
struct SparseMaskedParams
{
	num_examples: u32,
	words_per_example: u32,
	num_neurons: u32,
	bits_per_neuron: u32,
	max_neurons_per_cluster: u32,
	num_group_clusters: u32,
	total_clusters: u32,
	empty_value: f32,
	memory_mode: u32,
	default_cell_value: u32,
	/// Global index of row 0 for the QSR/PLN coin (see `forward_batch_sparse`).
	example_offset: u32,
	_pad: u32,
	run_seed: u64,
}

impl MetalSparseEvaluator
{
	/// Create new sparse Metal evaluator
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
		// Compile sparse forward shader
		let shader_source = concat!(
			include_str!("shaders/common.metal"),
			"\n",
			include_str!("shaders/sparse_forward.metal")
		);
		let library = device
			.new_library_with_source(shader_source, &CompileOptions::new())
			.map_err(|e| format!("Failed to compile sparse forward shader: {}", e))?;

		let sparse_forward_kernel = library
			.get_function("sparse_forward_pass", None)
			.map_err(|e| format!("Failed to get sparse_forward_pass: {}", e))?;

		let sparse_forward_per_example_kernel = library
			.get_function("sparse_forward_pass_per_example", None)
			.map_err(|e| format!("Failed to get sparse_forward_pass_per_example: {}", e))?;

		let general_forward_kernel = library
			.get_function("general_sparse_forward_pass", None)
			.map_err(|e| format!("Failed to get general_sparse_forward_pass: {}", e))?;

		let sparse_forward_pipeline = device
			.new_compute_pipeline_state_with_function(&sparse_forward_kernel)
			.map_err(|e| format!("Failed to create sparse forward pipeline: {}", e))?;

		let sparse_forward_per_example_pipeline = device
			.new_compute_pipeline_state_with_function(&sparse_forward_per_example_kernel)
			.map_err(|e| {
				format!(
					"Failed to create sparse forward per-example pipeline: {}",
					e
				)
			})?;

		let general_forward_pipeline = device
			.new_compute_pipeline_state_with_function(&general_forward_kernel)
			.map_err(|e| format!("Failed to create general forward pipeline: {}", e))?;

		let masked_forward_pipeline = library
			.get_function("sparse_forward_to_buffer_masked", None)
			.and_then(|f| device.new_compute_pipeline_state_with_function(&f))
			.map_err(|e| format!("Failed to create sparse masked pipeline: {}", e))?;

		let weighted_forward_pipeline = library
			.get_function("sparse_forward_weighted", None)
			.and_then(|f| device.new_compute_pipeline_state_with_function(&f))
			.map_err(|e| format!("Failed to create sparse weighted pipeline: {}", e))?;

		Ok(Self {
			device,
			command_queue,
			sparse_forward_pipeline,
			sparse_forward_per_example_pipeline,
			general_forward_pipeline,
			masked_forward_pipeline,
			weighted_forward_pipeline,
		})
	}

	fn buffer_of<T>(&self, data: &[T]) -> Buffer
	{
		crate::metal_buffer::shared_buffer_of(&self.device, data)
	}

	/// Coalesced-group forward: clusters laid out at `max_neurons_per_cluster`
	/// (the bucket) but scored over `actual_neurons[c]` — the CPU scorers'
	/// rule. Dispatches the existing `sparse_forward_to_buffer_masked` kernel
	/// with an identity cluster map; output is [num_examples * num_clusters].
	#[allow(clippy::too_many_arguments)]
	fn forward_batch_sparse_masked(
		&self,
		inputs: [&Buffer; 6],
		params: SparseMaskedParams,
		actual_neurons: &[u32],
	) -> Vec<f32>
	{
		let (num_examples, num_clusters) = (params.num_examples as u64, params.num_group_clusters as u64);
		let cluster_ids: Vec<u32> = (0..params.num_group_clusters).collect();
		let output = self.device.new_buffer(
			(num_examples * num_clusters).max(1) * mem::size_of::<f32>() as u64,
			MTLResourceOptions::StorageModeShared,
		);
		let (ids, actual, p) = (self.buffer_of(&cluster_ids), self.buffer_of(actual_neurons), self.buffer_of(std::slice::from_ref(&params)));
		let command_buffer = self.command_queue.new_command_buffer();
		let encoder = command_buffer.new_compute_command_encoder();
		encoder.set_compute_pipeline_state(&self.masked_forward_pipeline);
		for (i, b) in inputs.iter().enumerate()
		{
			encoder.set_buffer(i as u64, Some(*b), 0);
		}
		encoder.set_buffer(6, Some(&ids), 0);
		encoder.set_buffer(7, Some(&actual), 0);
		encoder.set_buffer(8, Some(&p), 0);
		encoder.set_buffer(9, Some(&output), 0);
		let tg = MTLSize::new(32.min(num_examples), 8.min(num_clusters), 1);
		encoder.dispatch_threads(MTLSize::new(num_examples, num_clusters, 1), tg);
		encoder.end_encoding();
		command_buffer.commit();
		command_buffer.wait_until_completed();
		let ptr = output.contents() as *const f32;
		unsafe { std::slice::from_raw_parts(ptr, (num_examples * num_clusters) as usize).to_vec() }
	}

	/// Duplicate-aware forward over a DISTINCT-slot layout: cluster c lays out
	/// `stride` slots, scores its first `weights.distinct[c]`, each counting
	/// `weights.slot_mult[slot]` times, and divides by `weights.norm[c]`.
	/// Same per-mode accumulation as `forward_batch_sparse` (one template,
	/// `accumulate_sparse_m`); output is [num_examples * num_clusters].
	/// Bit-identical to the logical layout only under the caller's exactness
	/// gate (deterministic mode, quarter weights) — the QSR/PLN coin is keyed
	/// by the slot index, so those modes must never come here.
	#[allow(clippy::too_many_arguments)]
	pub fn forward_batch_sparse_weighted(
		&self,
		packed_input: crate::metal_input_buffer::GpuInputRows<'_>,
		connections_flat: &[i64],
		keys_flat: &[u64],
		values_flat: &[u8],
		offsets: &[u32],
		counts: &[u32],
		num_examples: usize,
		words_per_example: usize,
		bits_per_neuron: usize,
		stride: usize,
		coverage_aware: bool,
		memory_mode: u8,
		empty_value: f32,
		run_seed: u64,
		example_offset: u32,
		weights: crate::slot_weights::SlotWeights<'_>,
	) -> Result<Vec<f32>, String>
	{
		let num_clusters = weights.distinct.len();
		weights.validate(num_clusters, stride)?;
		if num_examples == 0
		{
			return Ok(vec![]);
		}
		let connections_i32: Vec<i32> = connections_flat.iter().map(|&c| c as i32).collect();
		let params = SparseMaskedParams {
			num_examples: num_examples as u32,
			words_per_example: words_per_example as u32,
			num_neurons: (num_clusters * stride) as u32,
			bits_per_neuron: bits_per_neuron as u32,
			max_neurons_per_cluster: stride as u32,
			num_group_clusters: num_clusters as u32,
			total_clusters: num_clusters as u32,
			empty_value,
			memory_mode: memory_mode as u32,
			default_cell_value: default_cell_for_coverage(memory_mode, coverage_aware),
			example_offset,
			_pad: 0,
			run_seed,
		};
		let input = packed_input.upload(&self.device);
		let buffers = [
			input.buffer(),
			&self.buffer_of(&connections_i32),
			&self.buffer_of(keys_flat),
			&self.buffer_of(values_flat),
			&self.buffer_of(offsets),
			&self.buffer_of(counts),
			&self.buffer_of(weights.slot_mult),
			&self.buffer_of(weights.distinct),
			&self.buffer_of(weights.norm),
			&self.buffer_of(std::slice::from_ref(&params)),
		];
		let (rows, cols) = (num_examples as u64, num_clusters as u64);
		let output = self.device.new_buffer(
			(rows * cols).max(1) * mem::size_of::<f32>() as u64,
			MTLResourceOptions::StorageModeShared,
		);
		let command_buffer = self.command_queue.new_command_buffer();
		let encoder = command_buffer.new_compute_command_encoder();
		encoder.set_compute_pipeline_state(&self.weighted_forward_pipeline);
		for (i, b) in buffers.iter().enumerate()
		{
			encoder.set_buffer(i as u64, Some(*b), 0);
		}
		encoder.set_buffer(buffers.len() as u64, Some(&output), 0);
		encoder.dispatch_threads(MTLSize::new(rows, cols, 1), MTLSize::new(32.min(rows), 8.min(cols).max(1), 1));
		encoder.end_encoding();
		command_buffer.commit();
		command_buffer.wait_until_completed();
		let ptr = output.contents() as *const f32;
		Ok(unsafe { std::slice::from_raw_parts(ptr, (rows * cols) as usize).to_vec() })
	}

	/// Forward pass using sparse memory with binary search on GPU
	///
	/// Args:
	///   packed_input: [num_examples * words_per_example] packed u64 rows — a
	///     `PackedBits` (aliased, no copy) or a bare word slice (copied)
	///   connections_flat: [num_neurons * bits_per_neuron]
	///   keys_flat: Sorted keys for all neurons, concatenated
	///   values_flat: Values corresponding to keys
	///   offsets: [num_neurons] start offset per neuron
	///   counts: [num_neurons] entry count per neuron
	///
	/// Returns: [num_examples * num_clusters] probabilities
	pub fn forward_batch_sparse(
		&self,
		packed_input: crate::metal_input_buffer::GpuInputRows<'_>,
		connections_flat: &[i64],
		keys_flat: &[u64],
		values_flat: &[u8],
		offsets: &[u32],
		counts: &[u32],
		num_examples: usize,
		words_per_example: usize,
		num_neurons: usize,
		bits_per_neuron: usize,
		neurons_per_cluster: usize,
		num_clusters: usize,
		coverage_aware: bool,
		memory_mode: u8,
		empty_value: f32,
		run_seed: u64,
		// Global index of row 0 in the QSR/PLN coin key (`qsr_key`'s example
		// index): 0 when `packed_input` is the whole scored set; a streamed
		// chunk's start row otherwise, so chunked scoring draws the coins an
		// unchunked pass would. Ignored by the deterministic modes.
		example_offset: u32,
		// Neurons SCORED per cluster (a coalesced group's actual_neurons);
		// None = every cluster scores all `neurons_per_cluster`.
		actual_neurons: Option<&[u32]>,
	) -> Result<Vec<f32>, String>
	{
		if num_examples == 0
		{
			return Ok(vec![]);
		}

		let connections_i32: Vec<i32> = connections_flat.iter().map(|&c| c as i32).collect();

		if let Some(actual) = actual_neurons
		{
			if actual.len() != num_clusters || actual.iter().any(|&n| n as usize > neurons_per_cluster)
			{
				return Err(format!("actual_neurons {:?} does not fit {} clusters of <= {}", actual, num_clusters, neurons_per_cluster));
			}
			let params = SparseMaskedParams {
				num_examples: num_examples as u32,
				words_per_example: words_per_example as u32,
				num_neurons: num_neurons as u32,
				bits_per_neuron: bits_per_neuron as u32,
				max_neurons_per_cluster: neurons_per_cluster as u32,
				num_group_clusters: num_clusters as u32,
				total_clusters: num_clusters as u32,
				empty_value,
				memory_mode: memory_mode as u32,
				default_cell_value: default_cell_for_coverage(memory_mode, coverage_aware),
				example_offset,
				_pad: 0,
				run_seed,
			};
			let input = packed_input.upload(&self.device);
			let inputs = [
				input.buffer(),
				&self.buffer_of(&connections_i32),
				&self.buffer_of(keys_flat),
				&self.buffer_of(values_flat),
				&self.buffer_of(offsets),
				&self.buffer_of(counts),
			];
			return Ok(self.forward_batch_sparse_masked(inputs, params, actual));
		}

		#[repr(C)]
		struct SparseParams
		{
			num_examples: u32,
			words_per_example: u32,
			num_neurons: u32,
			bits_per_neuron: u32,
			neurons_per_cluster: u32,
			num_clusters: u32,
			empty_value: f32,
			memory_mode: u32,
			default_cell_value: u32,
			example_offset: u32,
			run_seed: u64,
		}

		let params = SparseParams {
			num_examples: num_examples as u32,
			words_per_example: words_per_example as u32,
			num_neurons: num_neurons as u32,
			bits_per_neuron: bits_per_neuron as u32,
			neurons_per_cluster: neurons_per_cluster as u32,
			num_clusters: num_clusters as u32,
			empty_value,
			memory_mode: memory_mode as u32,
			default_cell_value: default_cell_for_coverage(memory_mode, coverage_aware),
			example_offset,
			run_seed,
		};

		// Create buffers (a PackedBits input is aliased — no copy)
		let input = packed_input.upload(&self.device);
		let input_buffer = input.buffer();

		let conn_buffer = self.buffer_of(&connections_i32);

		let keys_buffer = self.buffer_of(keys_flat);

		let values_buffer = self.buffer_of(values_flat);

		let offsets_buffer = self.buffer_of(offsets);

		let counts_buffer = self.buffer_of(counts);

		let params_buffer = self.buffer_of(std::slice::from_ref(&params));

		let output_size = num_examples * num_clusters;
		let output_buffer = self.device.new_buffer(
			(output_size.max(1) * mem::size_of::<f32>()) as u64,
			MTLResourceOptions::StorageModeShared,
		);

		let use_per_example = num_clusters > 1000;

		let command_buffer = self.command_queue.new_command_buffer();
		let encoder = command_buffer.new_compute_command_encoder();

		if use_per_example
		{
			encoder.set_compute_pipeline_state(&self.sparse_forward_per_example_pipeline);
			encoder.set_buffer(0, Some(input_buffer), 0);
			encoder.set_buffer(1, Some(&conn_buffer), 0);
			encoder.set_buffer(2, Some(&keys_buffer), 0);
			encoder.set_buffer(3, Some(&values_buffer), 0);
			encoder.set_buffer(4, Some(&offsets_buffer), 0);
			encoder.set_buffer(5, Some(&counts_buffer), 0);
			encoder.set_buffer(6, Some(&params_buffer), 0);
			encoder.set_buffer(7, Some(&output_buffer), 0);

			let grid_size = MTLSize::new(num_examples as u64, 1, 1);
			let max_threads = self
				.sparse_forward_per_example_pipeline
				.max_total_threads_per_threadgroup();
			let thread_group_size = MTLSize::new(max_threads.min(num_examples as u64), 1, 1);
			encoder.dispatch_threads(grid_size, thread_group_size);
		}
		else
		{
			encoder.set_compute_pipeline_state(&self.sparse_forward_pipeline);
			encoder.set_buffer(0, Some(input_buffer), 0);
			encoder.set_buffer(1, Some(&conn_buffer), 0);
			encoder.set_buffer(2, Some(&keys_buffer), 0);
			encoder.set_buffer(3, Some(&values_buffer), 0);
			encoder.set_buffer(4, Some(&offsets_buffer), 0);
			encoder.set_buffer(5, Some(&counts_buffer), 0);
			encoder.set_buffer(6, Some(&params_buffer), 0);
			encoder.set_buffer(7, Some(&output_buffer), 0);

			let grid_size = MTLSize::new(num_clusters as u64, num_examples as u64, 1);
			let thread_group_size =
				MTLSize::new(32.min(num_clusters as u64), 8.min(num_examples as u64), 1);
			encoder.dispatch_threads(grid_size, thread_group_size);
		}

		encoder.end_encoding();
		command_buffer.commit();
		command_buffer.wait_until_completed();

		let result_ptr = output_buffer.contents() as *const f32;
		let results: Vec<f32> = unsafe { std::slice::from_raw_parts(result_ptr, output_size).to_vec() };

		Ok(results)
	}

	/// General forward pass using per-cluster metadata
	///
	/// Unified kernel for both tiered and adaptive architectures.
	/// Each cluster has its own ClusterInfo (neurons, bits, start_neuron, connection_offset).
	///
	/// Args:
	///   cluster_infos: [(neurons_per_cluster, bits_per_neuron, start_neuron, connection_offset)]
	pub fn forward_batch_general(
		&self,
		packed_input: &[u64],
		connections_flat: &[i64],
		keys_flat: &[u64],
		values_flat: &[u8],
		offsets: &[u32],
		counts: &[u32],
		cluster_infos: &[(u32, u32, u32, u32)],
		num_examples: usize,
		words_per_example: usize,
		num_clusters: usize,
		coverage_aware: bool,
		memory_mode: u8,
		empty_value: f32,
		run_seed: u64,
	) -> Result<Vec<f32>, String>
	{
		if num_examples == 0 || num_clusters == 0
		{
			return Ok(vec![]);
		}

		let connections_i32: Vec<i32> = connections_flat.iter().map(|&c| c as i32).collect();

		#[repr(C)]
		struct GeneralParams
		{
			num_examples: u32,
			words_per_example: u32,
			num_clusters: u32,
			empty_value: f32,
			memory_mode: u32,
			default_cell_value: u32,
			run_seed: u64,
		}

		#[repr(C)]
		struct ClusterInfo
		{
			neurons_per_cluster: u32,
			bits_per_neuron: u32,
			start_neuron: u32,
			connection_offset: u32,
		}

		let params = GeneralParams {
			num_examples: num_examples as u32,
			words_per_example: words_per_example as u32,
			num_clusters: num_clusters as u32,
			empty_value,
			memory_mode: memory_mode as u32,
			default_cell_value: default_cell_for_coverage(memory_mode, coverage_aware),
			run_seed,
		};

		let cluster_info_structs: Vec<ClusterInfo> = cluster_infos
			.iter()
			.map(|&(n, b, s, c)| ClusterInfo {
				neurons_per_cluster: n,
				bits_per_neuron: b,
				start_neuron: s,
				connection_offset: c,
			})
			.collect();

		// Create buffers
		let input_buffer = self.buffer_of(packed_input);

		let conn_buffer = self.buffer_of(&connections_i32);

		let keys_buffer = self.buffer_of(keys_flat);

		let values_buffer = self.buffer_of(values_flat);

		let offsets_buffer = self.buffer_of(offsets);

		let counts_buffer = self.buffer_of(counts);

		let cluster_info_buffer = self.buffer_of(&cluster_info_structs);

		let params_buffer = self.buffer_of(std::slice::from_ref(&params));

		let output_size = num_examples * num_clusters;
		let output_buffer = self.device.new_buffer(
			(output_size.max(1) * mem::size_of::<f32>()) as u64,
			MTLResourceOptions::StorageModeShared,
		);

		let command_buffer = self.command_queue.new_command_buffer();
		let encoder = command_buffer.new_compute_command_encoder();

		encoder.set_compute_pipeline_state(&self.general_forward_pipeline);
		encoder.set_buffer(0, Some(&input_buffer), 0);
		encoder.set_buffer(1, Some(&conn_buffer), 0);
		encoder.set_buffer(2, Some(&keys_buffer), 0);
		encoder.set_buffer(3, Some(&values_buffer), 0);
		encoder.set_buffer(4, Some(&offsets_buffer), 0);
		encoder.set_buffer(5, Some(&counts_buffer), 0);
		encoder.set_buffer(6, Some(&cluster_info_buffer), 0);
		encoder.set_buffer(7, Some(&params_buffer), 0);
		encoder.set_buffer(8, Some(&output_buffer), 0);

		let grid_size = MTLSize::new(num_clusters as u64, num_examples as u64, 1);
		let thread_group_size =
			MTLSize::new(32.min(num_clusters as u64), 8.min(num_examples as u64), 1);
		encoder.dispatch_threads(grid_size, thread_group_size);

		encoder.end_encoding();
		command_buffer.commit();
		command_buffer.wait_until_completed();

		let result_ptr = output_buffer.contents() as *const f32;
		let results: Vec<f32> = unsafe { std::slice::from_raw_parts(result_ptr, output_size).to_vec() };

		Ok(results)
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn test_sparse_evaluator_creation()
	{
		if crate::mtl::Device::system_default().is_some()
		{
			let evaluator = MetalSparseEvaluator::new();
			assert!(
				evaluator.is_ok(),
				"Failed to create sparse evaluator: {:?}",
				evaluator.err()
			);
		}
	}

	/// IDS-81: an untrained genome's sparse export has NO keys/values (every
	/// count 0). Every forward route must score it as all-misses — the mode's
	/// miss default — and must not read through the empty slices' dangling
	/// pointers (the masked route's `buffer_of` copied one byte from one).
	#[test]
	fn forward_on_an_empty_sparse_export_reads_every_cell_as_the_miss_default()
	{
		let Ok(ev) = MetalSparseEvaluator::new() else { return };
		let (n, bits, rows) = (3usize, 20usize, 5usize);
		let conns: Vec<i64> = (0..n * bits).map(|i| (i % 40) as i64).collect();
		let words: Vec<u64> = (0..rows as u64).map(|r| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(r + 1)).collect();
		let zero = vec![0u32; n];
		let input = crate::metal_input_buffer::GpuInputRows::Words(&words);
		for mode in [crate::cell_mode::CellMode::Binary, crate::cell_mode::CellMode::Ternary, crate::cell_mode::CellMode::QuadBinary, crate::cell_mode::CellMode::QuadWeighted]
		{
			let code = mode.as_u8();
			let want = crate::neuron_memory::cell_to_weight(default_cell_for_mode(code) as i64, code, 0.5);
			let actual = [n as u32];
			for masked in [None, Some(&actual[..])]
			{
				let out = ev
					.forward_batch_sparse(input, &conns, &[], &[], &zero, &zero, rows, 1, n, bits, n, 1, false, code, 0.5, 0, 0, masked)
					.expect("forward on an empty export");
				assert_eq!(out.len(), rows, "{mode} masked={}", masked.is_some());
				assert!(out.iter().all(|&x| (x - want).abs() < 1e-6), "{mode} masked={}: {out:?} vs {want}", masked.is_some());
			}
		}
	}
}
