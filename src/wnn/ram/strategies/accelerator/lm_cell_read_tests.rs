//! IDS-81: the three LM CPU read sites score a cell through
//! `cell_to_weight(memory_mode, empty_value)` in EVERY mode.
//!
//! One 2-bit neuron (one cluster) holding the mode-native TRUE at address 3,
//! cell 2 at address 1 (TERNARY/PLN EMPTY, QUAD WEAK_TRUE, BINARY not-TRUE)
//! and FALSE elsewhere, read at all four addresses. Before IDS-81:
//!   - `ramlm::forward_for_mode` sent BINARY / QSR / PLN to the QUAD_WEIGHTED
//!     forward (a BINARY TRUE scored 0.25);
//!   - the bitwise CPU forward scored QSR / PLN as a constant 0.5;
//!   - the adaptation stats read every mode through QUAD_WEIGHTS (a TERNARY
//!     TRUE never fired).

use crate::bitwise_ramlm::{compute_genome_layout, cpu_forward_eval_into, BitwiseEvalSubset};
use ram_core::cell_mode::CellMode;
use ram_core::neuron_memory::{cell_to_weight, compute_address, compute_address_packed, empty_word_for_mode, ClusterStorage};

const EMPTY_VALUE: f32 = 0.3;
const CONNS: [i64; 2] = [0, 1];

/// The cell this fixture stores at `addr` under `mode`.
fn cell(mode: CellMode, addr: usize) -> i64
{
	match addr
	{
		3 => mode.true_cell() as i64,
		1 => 2,
		_ => 0,
	}
}

fn want(mode: CellMode, addr: usize) -> f32
{
	cell_to_weight(cell(mode, addr), mode.as_u8(), EMPTY_VALUE)
}

/// The four 2-bit input rows as one packed word each.
fn rows() -> Vec<u64>
{
	(0..4u64).collect()
}

fn storage(mode: CellMode) -> ClusterStorage
{
	let mut s = ClusterStorage::new(1, 2, 12, empty_word_for_mode(mode.as_u8()), mode.as_u8());
	(0..4).for_each(|a| s.write_cell(0, a, cell(mode, a)));
	s
}

#[test]
fn ramlm_forward_reads_every_mode_through_cell_to_weight()
{
	for mode in CellMode::ALL
	{
		let words = [(0..4).fold(0i64, |w, a| w | (cell(mode, a) << (a * 2)))];
		let bools: Vec<bool> = rows().iter().flat_map(|&r| [r & 1 == 1, r & 2 == 2]).collect();
		let got = crate::ramlm::forward_for_mode(&bools, &CONNS, &words, 4, 2, 2, 1, 1, 1, mode.as_u8(), EMPTY_VALUE);
		for ex in 0..4
		{
			let addr = compute_address(&bools[ex * 2..ex * 2 + 2], &CONNS, 2);
			assert_eq!(got[ex], want(mode, addr), "{mode} example {ex} (address {addr})");
		}
	}
}

#[test]
fn bitwise_cpu_forward_reads_every_mode_through_cell_to_weight()
{
	let layout = compute_genome_layout(&[2], &[1], 12, 4);
	let eval = BitwiseEvalSubset { packed_input: rows(), targets: vec![0; 4], num_examples: 4, words_per_example: 1 };
	for mode in CellMode::ALL
	{
		let mut out = vec![0.0f32; 4];
		cpu_forward_eval_into(&CONNS, &[2], &[1], 1, &layout, &eval, &[storage(mode)], &mut out, mode.as_u8(), EMPTY_VALUE);
		for (ex, &row) in rows().iter().enumerate()
		{
			let addr = compute_address_packed(&[row], &CONNS, 2);
			assert_eq!(out[ex], want(mode, addr), "{mode} example {ex} (address {addr})");
		}
	}
}

#[test]
fn adaptation_stats_read_every_mode_through_cell_to_weight()
{
	// Target bit = "fires at this address" under the mode's own read, so a
	// correct read has zero error in every mode.
	let packed: Vec<u64> = (0..32u64).map(|r| r % 4).collect();
	for mode in CellMode::ALL
	{
		let targets: Vec<u8> = packed.iter().map(|&r| (want(mode, compute_address_packed(&[r], &CONNS, 2)) >= 0.5) as u8).collect();
		let config = crate::adaptation::AdaptationConfig { total_input_bits: 2, ..Default::default() };
		let read = crate::lm_cell_read::LmCellRead { memory_mode: mode.as_u8(), empty_value: EMPTY_VALUE };
		let stats = crate::adaptation::compute_neuron_stats(
			&[2], &[1], &CONNS, &[storage(mode)], &packed, 1, &targets, packed.len(), 1, &config, read,
		);
		assert_eq!(stats[0].error_rate, 0.0, "{mode}: the stats pass must read cells as the mode does");
	}
}

/// WNN-3 #2: the GPU adaptation stats (neuron_stats.metal) read every cell
/// through `wnn_cell_weight(memory_mode, empty_value)` and use the storage's
/// own unwritten cell — CPU/GPU parity in all 6 modes over a dense cluster and
/// a 32-bit sparse cluster (the widest sparse width ClusterStorage admits;
/// `check_sparse_width` refuses > 32 since IDS-81). Before the fix the kernel
/// voted through WNN_QUAD_WEIGHTS (a TERNARY/PLN/BINARY TRUE read 0.25) and
/// counted BINARY's unwritten FALSE as filled.
#[cfg(target_os = "macos")]
#[test]
fn gpu_adaptation_stats_match_cpu_all_modes()
{
	use crate::adaptation::{compute_batch_stats_gpu, compute_combined_stats, compute_neuron_and_cluster_stats_gpu, GenomeStatsInput};
	let Ok(metal) = crate::metal_stats::MetalStatsComputer::new()
	else
	{
		eprintln!("skipping: no Metal device");
		return;
	};
	const INPUT_BITS: usize = 40;
	const N_EX: usize = 96;
	let mut state = 0x2545F4914F6CDD1Du64;
	let mut next = move || {
		state ^= state << 13;
		state ^= state >> 7;
		state ^= state << 17;
		state
	};
	let packed: Vec<u64> = (0..N_EX).map(|_| next() & ((1u64 << INPUT_BITS) - 1)).collect();
	// cluster 0: 3 dense 6-bit neurons; cluster 1: 3 sparse 32-bit neurons
	let bits = [6usize, 6, 6, 32, 32, 32];
	let npc = [3usize, 3];
	let conns: Vec<i64> = bits.iter().flat_map(|&b| (0..b).map(|_| (next() % INPUT_BITS as u64) as i64).collect::<Vec<_>>()).collect();
	let targets: Vec<u8> = (0..N_EX * 2).map(|_| (next() & 1) as u8).collect();
	let config = crate::adaptation::AdaptationConfig { total_input_bits: INPUT_BITS, ..Default::default() };
	for mode in CellMode::ALL
	{
		let m = mode.as_u8();
		let n_cells: u64 = if mode == CellMode::Binary { 2 } else { 4 };
		let mut storages = vec![
			ClusterStorage::new(3, 6, 12, empty_word_for_mode(m), m),
			ClusterStorage::new(3, 32, 12, empty_word_for_mode(m), m),
		];
		let mut conn_off = 0;
		for (g, &b) in bits.iter().enumerate()
		{
			let (cl, local) = (g / 3, g % 3);
			for row in packed.iter().step_by(2)
			{
				let addr = compute_address_packed(&[*row], &conns[conn_off..conn_off + b], b);
				storages[cl].write_cell(local, addr, (next() % n_cells) as i64);
			}
			conn_off += b;
		}
		let read = crate::lm_cell_read::LmCellRead { memory_mode: m, empty_value: EMPTY_VALUE };
		let (cpu_n, cpu_c) = compute_combined_stats(&bits, &npc, &conns, &storages, &packed, 1, &targets, N_EX, 2, &config, read);
		let (gpu_n, gpu_c) = compute_neuron_and_cluster_stats_gpu(&metal, &bits, &npc, &conns, &storages, &packed, 1, &targets, N_EX, 2, &config, m, EMPTY_VALUE);
		let batch_in = [GenomeStatsInput { bits_per_neuron: &bits, neurons_per_cluster: &npc, connections: &conns, storages: &storages }];
		let batched = compute_batch_stats_gpu(&metal, &batch_in, &packed, 1, &targets, N_EX, 2, &config, m, EMPTY_VALUE);
		for (label, (gn, gc)) in [("single", (&gpu_n, &gpu_c)), ("batched", (&batched[0].0, &batched[0].1))]
		{
			for (n, (c, g)) in cpu_n.iter().zip(gn.iter()).enumerate()
			{
				assert_eq!(c.error_rate, g.error_rate, "{mode} {label}: neuron {n} error_rate CPU vs GPU");
				assert_eq!(c.fill_rate, g.fill_rate, "{mode} {label}: neuron {n} fill_rate CPU vs GPU");
			}
			for (k, (c, g)) in cpu_c.iter().zip(gc.iter()).enumerate()
			{
				assert_eq!(c.error_rate, g.error_rate, "{mode} {label}: cluster {k} error_rate");
				assert_eq!(c.neuron_uniqueness, g.neuron_uniqueness, "{mode} {label}: cluster {k} uniqueness");
				assert_eq!(c.neuron_accuracy, g.neuron_accuracy, "{mode} {label}: cluster {k} accuracy");
			}
		}
	}
}
