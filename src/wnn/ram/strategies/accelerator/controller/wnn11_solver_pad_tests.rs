//! WNN-11 pad hazards, the solver half (design section 2; the forward half is wnn11_pad_tests).
//!
//! A `-1` connection pad is a FORCED 0 bit of the address (ram_core `address_over`). Inside the
//! EDRA constraint solvers it used to be an INDEX (`input_bits[-1 as usize]`, `cand.bits[pos]`)
//! or a FREE variable (the Hamming hunt flipped it, the beam wrote it back). Each test here builds
//! a narrow layer and its padded twin (same connections behind leading pads, pads draw nothing) and
//! demands bit-identical results: every solver, the CPU and GPU BPTT window walks, and whole
//! reward-gated DAgger. Cells planted on a pad slot (a 1 there) must never be picked.
//!
//! Flag-off identity: with no pad the mask is 0, the free slots are 0..n_bits and the own memory
//! is 2^n_bits, so every path is the historical one (the abi35 / ctrl17 pins guard that).

use crate::abi35_tests::{cells_digest, dagger_digest_padded, pad_rows, plan_episodes, walk_controller_padded, walk_episodes, walk_plans_cpu, WalkShape};
use crate::controller_training::{
	solve_partial_connectivity_qsr, solve_partial_connectivity_qsr_reachable, solve_partial_connectivity_trinary,
	solve_partial_connectivity_trinary_reachable, TRI_EMPTY,
};
use rand::{rngs::SmallRng, Rng, SeedableRng};

const NEURONS: usize = 6;
const WIDTH: usize = 5;
const PAD: usize = 3;
const INPUT: usize = 14;
const IMMUTABLE: usize = 8;

/// One random solve instance: narrow connections, written cells per neuron, input, targets.
struct Instance
{
	conn: Vec<i64>,
	cells: Vec<Vec<(u64, u8)>>,
	input: Vec<bool>,
	target: Vec<bool>,
}

fn instance(seed: u64, max_cell: u8) -> Instance
{
	let mut rng = SmallRng::seed_from_u64(seed);
	let conn = (0..NEURONS * WIDTH).map(|_| rng.gen_range(0..INPUT) as i64).collect();
	let cells = (0..NEURONS)
		.map(|_| {
			let mut addrs: Vec<u64> = (0..1u64 << WIDTH).filter(|_| rng.gen_bool(0.4)).collect();
			addrs.dedup();
			addrs.into_iter().map(|a| (a, rng.gen_range(0..=max_cell))).collect()
		})
		.collect();
	let input = (0..INPUT).map(|_| rng.gen_bool(0.5)).collect();
	let target = (0..NEURONS).map(|_| rng.gen_bool(0.5)).collect();
	Instance { conn, cells, input, target }
}

/// The padded twin's entries: the narrow ones (leading zeros keep the address) plus a decoy on a
/// pad slot that agrees with every target, which a solver treating the pad as free would love.
fn padded_entries(cells: &[(u64, u8)], decoy: u8) -> Vec<(u64, u8)>
{
	let mut e = cells.to_vec();
	e.push((1u64 << (WIDTH + PAD - 1), decoy));
	e
}

fn read(cells: &[(u64, u8)], addr: usize, default: u8) -> u8
{
	cells.iter().find(|&&(a, _)| a == addr as u64).map(|&(_, v)| v).unwrap_or(default)
}

#[test]
fn reachable_solvers_treat_a_pad_as_a_forced_zero()
{
	for seed in 0..40u64
	{
		let q = instance(seed, 3);
		let padded = pad_rows(&q.conn, WIDTH, PAD);
		let narrow_q = solve_partial_connectivity_qsr_reachable(|n| q.cells[n].clone(), 2, &q.conn, NEURONS, WIDTH, INPUT, &q.input, &q.target, IMMUTABLE, 4, 2);
		let pad_q = solve_partial_connectivity_qsr_reachable(|n| padded_entries(&q.cells[n], 3), 2, &padded, NEURONS, WIDTH + PAD, INPUT, &q.input, &q.target, IMMUTABLE, 4, 2);
		assert_eq!(narrow_q, pad_q, "seed {seed}: QSR reachable solve changed under pads");
		let t = instance(seed ^ 0x77, 2);
		let padded = pad_rows(&t.conn, WIDTH, PAD);
		let narrow_t = solve_partial_connectivity_trinary_reachable(|n| t.cells[n].clone(), TRI_EMPTY, &t.conn, NEURONS, WIDTH, INPUT, &t.input, &t.target, false, IMMUTABLE, 4);
		let pad_t = solve_partial_connectivity_trinary_reachable(|n| padded_entries(&t.cells[n], 1), TRI_EMPTY, &padded, NEURONS, WIDTH + PAD, INPUT, &t.input, &t.target, false, IMMUTABLE, 4);
		assert_eq!(narrow_t, pad_t, "seed {seed}: trinary reachable solve changed under pads");
	}
}

#[test]
fn exhaustive_solvers_treat_a_pad_as_a_forced_zero()
{
	for seed in 0..25u64
	{
		let t = instance(seed, 2);
		let padded = pad_rows(&t.conn, WIDTH, PAD);
		// Every address with a pad bit set reads as a perfect-match decoy.
		let decoy = |n: usize, a: usize, narrow: &dyn Fn(usize, usize) -> u8| if a >> WIDTH != 0 { t.target[n] as u8 } else { narrow(n, a) };
		let narrow_cell = |n: usize, a: usize| read(&t.cells[n], a, TRI_EMPTY);
		let narrow = solve_partial_connectivity_trinary(narrow_cell, &t.conn, NEURONS, WIDTH, INPUT, &t.input, &t.target, false, IMMUTABLE, 4);
		let pad = solve_partial_connectivity_trinary(|n, a| decoy(n, a, &narrow_cell), &padded, NEURONS, WIDTH + PAD, INPUT, &t.input, &t.target, false, IMMUTABLE, 4);
		assert_eq!(narrow, pad, "seed {seed}: exhaustive trinary solve changed under pads");
		let q = instance(seed ^ 0x99, 3);
		let padded = pad_rows(&q.conn, WIDTH, PAD);
		let qcell = |n: usize, a: usize| read(&q.cells[n], a, 1);
		let narrow = solve_partial_connectivity_qsr(qcell, &q.conn, NEURONS, WIDTH, INPUT, &q.input, &q.target, IMMUTABLE, 4);
		let pad = solve_partial_connectivity_qsr(|n, a| if a >> WIDTH != 0 { 3 * q.target[n] as u8 } else { qcell(n, a) }, &padded, NEURONS, WIDTH + PAD, INPUT, &q.input, &q.target, IMMUTABLE, 4);
		assert_eq!(narrow, pad, "seed {seed}: exhaustive QSR solve changed under pads");
	}
}

/// The narrow and padded BPTT walk shapes (sn > 0: the beam solves the state bits).
fn walk_shapes() -> Vec<WalkShape>
{
	[2u8, 0, 3]
		.iter()
		.enumerate()
		.map(|(i, &mode)| WalkShape { mode, sn: 6, sbpn: 6, obpn: 6, levels: 8, bpf: 2, window_k: 2, prod: false, seed: 0xD11 + i as u64, tail: 0.6 })
		.collect()
}

#[test]
fn bptt_walk_is_pad_invariant_on_cpu()
{
	for shape in walk_shapes()
	{
		let (narrow, padded) = (walk_controller_padded(&shape, 0), walk_controller_padded(&shape, 7));
		let eps = walk_episodes(shape.seed, 2, 60);
		let a = walk_plans_cpu(&narrow, &plan_episodes(&narrow, &eps, 16), 4, false);
		let b = walk_plans_cpu(&padded, &plan_episodes(&padded, &eps, 16), 4, false);
		assert!(a.1 > 0 && a.2 > 0, "{shape:?}: vacuous walk");
		assert_eq!(a, b, "{shape:?}: a padded output layer must walk exactly as its narrow self");
	}
}

/// Decoys on every pad-slot address (a 1 on a pad bit) of every output neuron, half TRUE half
/// FALSE: a solver that treats a pad as a free bit finds a zero-distance cell one flip away and
/// takes it. The forward pass never reads them (a pad reads 0), so only the solves can.
fn plant_pad_decoys(c: &crate::controller::WnnController, width: usize, pad: usize, mode: u8)
{
	let cm = ram_core::cell_mode::CellMode::of(mode);
	let num_out = c.num_motors() * c.levels_per_motor();
	for n in 0..num_out
	{
		let v = if n % 2 == 0 { cm.true_cell() } else { cm.false_cell() };
		for p in 0..pad
		{
			(0..1u64 << width).for_each(|a| _ = c.write_output_cell_internal(n, a | (1u64 << (width + p)), v));
		}
	}
}

#[cfg(target_os = "macos")]
#[test]
fn bptt_walk_padded_cpu_matches_gpu()
{
	assert!(ram_core::mtl::Device::system_default().is_some(), "Metal must run here, or this parity test proves nothing");
	for shape in walk_shapes()
	{
		let base = walk_controller_padded(&shape, 7);
		plant_pad_decoys(&base, shape.obpn, 7, shape.mode);
		let plans = plan_episodes(&base, &walk_episodes(shape.seed, 2, 60), 16);
		for &topk in &[1usize, 4, 8]
		{
			let cpu = walk_plans_cpu(&base, &plans, topk, false);
			let mut g = base.clone();
			let (sw, ow) = crate::bptt_walk_gpu::walk_plans_gpu_with(&mut g, &plans, topk, false, 256).expect("GPU walk");
			let gpu = (cells_digest(&g), sw, ow, g.bptt_prev_state().to_vec());
			assert_eq!(cpu, gpu, "{shape:?} topk {topk}: padded GPU walk diverged from the CPU walk");
		}
	}
}

#[test]
fn dagger_train_is_pad_invariant_on_cpu()
{
	for &(mode, sn) in &[(2u8, 4usize), (3u8, 4usize), (2u8, 0usize), (3u8, 0usize)]
	{
		let narrow = dagger_digest_padded(mode, sn, false, 0);
		assert!(narrow.0 .1.iter().sum::<usize>() > 0, "mode {mode} sn {sn}: vacuous dagger_train");
		assert_eq!(narrow, dagger_digest_padded(mode, sn, false, 5), "mode {mode} sn {sn}: padded DAgger diverged");
	}
}

#[cfg(target_os = "macos")]
#[test]
fn dagger_train_padded_cpu_matches_gpu()
{
	assert!(ram_core::mtl::Device::system_default().is_some(), "Metal must run here, or this parity test proves nothing");
	for &(mode, sn) in &[(2u8, 4usize), (3u8, 4usize)]
	{
		let cpu = dagger_digest_padded(mode, sn, false, 5);
		let before = crate::dagger_train::GPU_BPTT_ROUNDS.load(std::sync::atomic::Ordering::Relaxed);
		let gpu = dagger_digest_padded(mode, sn, true, 5);
		let after = crate::dagger_train::GPU_BPTT_ROUNDS.load(std::sync::atomic::Ordering::Relaxed);
		assert!(after > before, "mode {mode} sn {sn}: the GPU walk never ran");
		assert_eq!(cpu, gpu, "mode {mode} sn {sn}: padded GPU DAgger diverged from the CPU trainer");
	}
}
