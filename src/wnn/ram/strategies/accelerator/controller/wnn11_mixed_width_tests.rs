//! WNN-11 P2: VARIABLE per-neuron output width (design section 4, option A: one stride, each row
//! right-aligned behind its own number of leading `-1` pads).
//!
//! Uniform pads are already proven a no-op (padded == narrow: wnn11_pad_tests for the rollout,
//! wnn11_solver_pad_tests for every solver, the BPTT walk and whole DAgger). Here several real
//! widths share one stride, which no narrow twin can express, so the gate is CPU == GPU on
//! every path (score rollout, BPTT window walk with decoys on every pad slot, whole DAgger), plus
//! the width bookkeeping (derived widths, validation).

use crate::abi32_tests::{assert_parity_steps, cfg, gpu, DT};
use crate::abi35_tests::{cells_digest, dagger_digest_of, dagger_student_rows, mix_rows, plan_episodes, walk_controller_rows, walk_episodes, walk_plans_cpu, WalkShape};
use crate::att_err_ref::AttErrRef;
use crate::controller::WnnController;
use crate::plant_opts::PlantOpts;
use rand::{rngs::SmallRng, Rng, SeedableRng};

const NUM_FEATURES: usize = 18;
const BPF: usize = 3;
const MOTORS: usize = 4;
const LEVELS: usize = 4;
const SN: usize = 2;
const STRIDE: usize = 8;

/// The abi32 stage-2 fixture (wnn11_pad_tests) with mixed output widths in one stride; every own
/// address of every neuron written, so the policy reacts to every real connection.
fn mixed_controller(seed: u64) -> WnnController
{
	let frame_bits = NUM_FEATURES * BPF;
	let mut rng = SmallRng::seed_from_u64(seed);
	let thresholds: Vec<f32> = (0..frame_bits).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
	let state: Vec<i64> = (0..SN * STRIDE).map(|_| rng.gen_range(0..2 * frame_bits + SN) as i64).collect();
	let output: Vec<i64> = (0..MOTORS * LEVELS * STRIDE).map(|_| rng.gen_range(0..frame_bits + SN) as i64).collect();
	let c = WnnController::new_core(
		MOTORS, LEVELS, BPF, 2, SN, STRIDE, STRIDE, thresholds, state, mix_rows(&output, STRIDE, seed),
		true, 0.05, 0.98, 1.0,
		false, false, true, false, false, false, false, false,
		0.99, 1.0, DT, false, 1, ram_core::neuron_memory::BINARY, None, None, 0.05, false, 0.30,
		true, true, true,
		true, true,
		false, 1,
	)
	.expect("mixed-width fixture must construct");
	(0..SN).for_each(|n| (0..1u64 << STRIDE).for_each(|a| _ = c.write_state_cell_internal(n, a, rng.gen_bool(0.5) as u8)));
	for (n, &w) in c.output_widths_ref().to_vec().iter().enumerate()
	{
		(0..1u64 << w).for_each(|a| _ = c.write_output_cell_internal(n, a, rng.gen_bool(0.5) as u8));
	}
	c
}

#[test]
fn widths_are_derived_from_the_leading_pads()
{
	let c = mixed_controller(3);
	let widths: std::collections::BTreeSet<u16> = c.output_widths_ref().iter().copied().collect();
	assert!(widths.len() >= 3, "the fixture must mix widths, got {widths:?}");
	let want: Vec<u16> = mix_rows(&vec![0; MOTORS * LEVELS * STRIDE], STRIDE, 3).chunks(STRIDE).map(|r| r.iter().filter(|&&x| x >= 0).count() as u16).collect();
	assert_eq!(c.output_widths_ref(), want.as_slice());
}

#[test]
fn interior_pads_are_refused_at_construction()
{
	let frame_bits = NUM_FEATURES * BPF;
	let mut output = vec![0i64; MOTORS * LEVELS * STRIDE];
	output[3] = -1; // neuron 0: a pad after real connections
	let r = WnnController::new_core(
		MOTORS, LEVELS, BPF, 2, 0, 0, STRIDE, vec![0.0; frame_bits], vec![], output,
		true, 0.05, 0.98, 1.0,
		false, false, true, false, false, false, false, false,
		0.99, 1.0, DT, false, 1, ram_core::neuron_memory::BINARY, None, None, 0.05, false, 0.30,
		true, true, true,
		true, true,
		false, 1,
	);
	assert!(r.is_err(), "an interior pad must be refused");
}

#[test]
fn mixed_width_rollout_matches_cpu_and_gpu()
{
	let s1 = cfg(PlantOpts::OFF, AttErrRef::LEVEL);
	for seed in [11u64, 12, 13]
	{
		let c = mixed_controller(seed);
		if cfg!(target_os = "macos")
		{
			assert!(gpu(&c, &s1, 1).is_some(), "Metal must run here, or this parity test is CPU-only and proves nothing");
		}
		assert_parity_steps(&c, &s1, 300, "wnn11 mixed widths");
	}
}

/// Decoys on every pad-slot address of every output neuron (a 1 above its own width), half TRUE
/// half FALSE: only a solver that treats a pad as free can pick one.
fn plant_mixed_decoys(c: &WnnController, stride: usize, mode: u8)
{
	let cm = ram_core::cell_mode::CellMode::of(mode);
	for (n, &w) in c.output_widths_ref().to_vec().iter().enumerate()
	{
		let v = if n % 2 == 0 { cm.true_cell() } else { cm.false_cell() };
		for p in w as usize..stride
		{
			(0..1u64 << w).for_each(|a| _ = c.write_output_cell_internal(n, a | (1u64 << p), v));
		}
	}
}

#[cfg(target_os = "macos")]
#[test]
fn mixed_width_bptt_walk_matches_cpu_and_gpu()
{
	assert!(ram_core::mtl::Device::system_default().is_some(), "Metal must run here, or this parity test proves nothing");
	for (i, &mode) in [2u8, 0, 3].iter().enumerate()
	{
		let shape = WalkShape { mode, sn: 6, sbpn: 6, obpn: 8, levels: 8, bpf: 2, window_k: 2, prod: false, seed: 0xE11 + i as u64, tail: 0.6 };
		let base = walk_controller_rows(&shape, &|rows, w| (mix_rows(rows, w, shape.seed), w));
		plant_mixed_decoys(&base, shape.obpn, mode);
		let plans = plan_episodes(&base, &walk_episodes(shape.seed, 2, 60), 16);
		for &topk in &[1usize, 4, 8]
		{
			let cpu = walk_plans_cpu(&base, &plans, topk, false);
			assert!(cpu.1 > 0 && cpu.2 > 0, "{shape:?}: vacuous walk");
			let mut g = base.clone();
			let (sw, ow) = crate::bptt_walk_gpu::walk_plans_gpu_with(&mut g, &plans, topk, false, 256).expect("GPU walk");
			assert_eq!(cpu, (cells_digest(&g), sw, ow, g.bptt_prev_state().to_vec()), "{shape:?} topk {topk}: mixed-width GPU walk diverged");
		}
	}
}

#[cfg(target_os = "macos")]
#[test]
fn mixed_width_dagger_matches_cpu_and_gpu()
{
	assert!(ram_core::mtl::Device::system_default().is_some(), "Metal must run here, or this parity test proves nothing");
	for &(mode, sn) in &[(2u8, 4usize), (3u8, 4usize), (0u8, 4usize)]
	{
		let student = || dagger_student_rows(mode, sn, &|rows, w| (mix_rows(rows, w, 5), w));
		let cpu = dagger_digest_of(student(), false);
		assert!(cpu.0 .1.iter().sum::<usize>() > 0, "mode {mode}: vacuous dagger_train");
		let before = crate::dagger_train::GPU_BPTT_ROUNDS.load(std::sync::atomic::Ordering::Relaxed);
		let gpu = dagger_digest_of(student(), true);
		assert!(crate::dagger_train::GPU_BPTT_ROUNDS.load(std::sync::atomic::Ordering::Relaxed) > before, "mode {mode}: the GPU walk never ran");
		assert_eq!(cpu, gpu, "mode {mode} sn {sn}: mixed-width GPU DAgger diverged from the CPU trainer");
	}
}
