//! `GenomeExport::from_neuron_votes`: a genome whose every neuron's output is
//! ALREADY KNOWN per row (the IDS neuron vote cache), expressed as an export
//! the production scorer reads unchanged.
//!
//! Each logical neuron becomes a 1-bit neuron wired to "its own column" of a
//! vote matrix (row = example, column = logical neuron, bit = the neuron
//! fired) with the two-entry table {0 -> FALSE, 1 -> TRUE}. Scoring that
//! export on the vote matrix runs the SAME kernels on the SAME per-cluster
//! integer counts as scoring the trained genome on the real rows, so the
//! cluster scores, the softmax CE and the argmax are bit-identical by
//! construction — no second scorer, no CPU softmax.
//!
//! The group layout mirrors the trained export's (`build_groups` over the
//! genome's real bit width): same clusters per group, same order, same
//! coalescing, so `evaluate_genome_hybrid` takes the same tail (the single-
//! group CE kernel, or forward-to-buffer + CE reduce).

use super::genome_export_physical::{cluster_starts, group_slots};
use super::*;
use ram_core::neuron_memory::{FALSE_U8, TRUE_U8};

/// Address width of a vote neuron: it reads its one column.
const VOTE_BITS: usize = 1;

impl GenomeExport
{
	/// The export of a genome with `neurons_per_cluster` neurons of
	/// `trained_bits` address bits whose outputs are columns of a vote matrix
	/// (logical neuron l reads column l). `trained_bits` only shapes the
	/// groups; it must be a sparse width (the caller refuses dense ones).
	pub(crate) fn from_neuron_votes(neurons_per_cluster: &[usize], trained_bits: usize) -> Self
	{
		let total: usize = neurons_per_cluster.iter().sum();
		let groups = vote_groups(neurons_per_cluster, trained_bits);
		let columns: Vec<i64> = (0..total as i64).collect();
		let connections =
			reorganize_connections_for_gpu(&columns, &vec![VOTE_BITS; total], neurons_per_cluster, &groups);
		let starts = cluster_starts(neurons_per_cluster);
		let sparse_exports: Vec<SparseGpuExport> = groups.iter().map(|g| vote_tables(g, &starts)).collect();
		let group_info = groups.iter().enumerate().map(|(i, g)| (true, i, g.cluster_ids.clone())).collect();
		GenomeExport {
			connections,
			group_info,
			dense_exports: Vec::new(),
			dense_coverage: Vec::new(),
			sparse_exports,
			groups,
			grouping: ram_core::unit_grouping::UnitGrouping::identity(total),
		}
	}
}

/// The trained genome's groups (same partition, order and coalescing) with
/// every neuron narrowed to one address bit.
fn vote_groups(neurons_per_cluster: &[usize], trained_bits: usize) -> Vec<ConfigGroup>
{
	let mut groups = build_groups(&vec![trained_bits; neurons_per_cluster.len()], neurons_per_cluster);
	let mut conn_offset = 0usize;
	for group in &mut groups
	{
		group.bits = VOTE_BITS;
		group.words_per_neuron = 0;
		group.memory_offset = 0;
		group.conn_offset = conn_offset;
		conn_offset += group.conn_size();
	}
	groups
}

/// One group's tables: every real slot holds {0 -> FALSE, 1 -> TRUE}; a
/// coalescing pad holds nothing (the masked kernel never reads it).
fn vote_tables(group: &ConfigGroup, starts: &[usize]) -> SparseGpuExport
{
	let slots = group_slots(group, starts);
	let mut export = SparseGpuExport {
		keys: Vec::with_capacity(2 * slots.len()),
		values: Vec::with_capacity(2 * slots.len()),
		offsets: Vec::with_capacity(slots.len()),
		counts: Vec::with_capacity(slots.len()),
		num_neurons: slots.len(),
	};
	for slot in slots
	{
		export.offsets.push(export.keys.len() as u32);
		export.counts.push(if slot.is_some() { 2 } else { 0 });
		if slot.is_some()
		{
			export.keys.extend([0u64, 1]);
			export.values.extend([FALSE_U8, TRUE_U8]);
		}
	}
	export
}
