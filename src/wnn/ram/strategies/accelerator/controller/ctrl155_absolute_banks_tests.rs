//! ABI 101 (CTRL-155 A1, --ctbr-absolute-banks; CTRL-157 MAX_TWINS 16).
//!
//! Pinned: the mask validates (subset of T|p|q|r); mask 0 is the ABI-100 controller bit for bit; with the
//! mask on, every named bank's setpoint IS the absolute decode spec.decode(raw) bit for bit while every
//! other bank keeps the leaky accumulator (base + decode_delta, clamped), step by step; CPU scorer ==
//! Metal scorer with the mask and the mask moves both; the trainer's GPU walk == its CPU walk with the
//! mask, and the mask reaches the trainer. MAX_TWINS: 16 twin rows (the 9 outer twins of the tracking
//! base + 4 mid twins + room) construct, CPU == GPU on fig-8 with 16 twins.

use crate::abi38_pins::{cpu_rows, gpu_rows};
use crate::abi38_tests::l4c_cfg;
use crate::controller::{WnnController, YAW_BANK};
use crate::ctrl51_yaw_trim_tests::{yaw_student, YawOpt};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

/// T, p, q absolute; r keeps the delta law (the CTRL-155 A1 arm).
const MASK_TRP: u8 = 0b0111;

fn bits(r: &[f64]) -> Vec<u64>
{
	r.iter().map(|v| v.to_bits()).collect()
}

fn student(ar: usize, seed: u64, mode: u8, mask: u8) -> WnnController
{
	let mut c = yaw_student(0, ar, seed, YawOpt::Off, mode);
	c.set_ctbr_absolute_banks_for_test(mask);
	c
}

fn trained(ar: usize, seed: u64, mode: u8, mask: u8, lag: f32) -> WnnController
{
	let mut c = student(ar, seed, mode, mask);
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &l4c_cfg(lag, 4), [0.0; 3], 23, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer run");
	c
}

#[test]
fn abs_mask_validates()
{
	let mut s = crate::abi38_tests::spec();
	assert!(s.validate().is_ok(), "mask 0 (default) validates");
	s.absolute_banks = MASK_TRP;
	assert!(s.validate().is_ok());
	assert!(s.bank_absolute(0) && s.bank_absolute(2) && !s.bank_absolute(3));
	s.absolute_banks = 0b1_0000;
	assert!(s.validate().is_err(), "a bank past r must be refused");
	assert!(!crate::abi38_tests::spec().provenance_line().contains("abs_banks"), "flag-off provenance unchanged");
}

#[test]
fn abs_mask_zero_is_bit_identical()
{
	let off = trained(10, 2, BINARY, 0, 0.20);
	let mut same = off.clone();
	same.set_ctbr_absolute_banks_for_test(0);
	assert_eq!(bits(&cpu_rows(&off, 600, 0.2)), bits(&cpu_rows(&same, 600, 0.2)));
}

/// Every step: the named banks emit spec.decode(raw) exactly (no accumulator), the yaw bank
/// emits clamp(leak·prev + decode_delta(raw)) exactly.
#[test]
fn abs_named_banks_decode_absolutely()
{
	let mut c = trained(1, 3, BINARY, MASK_TRP, 0.0);
	c.reset(0.0);
	let spec = c.ctbr_spec().unwrap().clone();
	let n = c.neutral_pub();
	let mut prev = [0.0f32; 4];
	let mut moved = [0usize; 4];
	for t in 0..300
	{
		let tf = t as f32;
		let gyro = [0.02 * (0.05 * tf).sin(), -0.015 * (0.07 * tf).cos(), 0.03 * (0.031 * tf).sin()];
		c.step(gyro, [0.3, -0.2, 9.7], [0.0, 0.0, 0.1 * (0.013 * tf).sin()]);
		for m in 0..4
		{
			let raw = c.raw_bank_decode_pub(m);
			let want = if m == YAW_BANK
			{
				let r = spec.range[m];
				(c.delta_leak_bank(m) * prev[m] + spec.decode_delta(m, raw, n, c.delta_max_bank(m))).clamp(-r, r)
			}
			else
			{
				spec.decode(m, raw, n)
			};
			assert_eq!(c.pwm_bank_pub(m).to_bits(), want.to_bits(), "t {t} bank {m}: {} vs {}", c.pwm_bank_pub(m), want);
			moved[m] += (c.pwm_bank_pub(m) != 0.0) as usize;
			prev[m] = c.pwm_bank_pub(m);
		}
	}
	// The fixture's q bank rarely leaves 0; T, p (absolute) and r (delta) must move.
	assert!(moved[0] > 30 && moved[1] > 30 && moved[YAW_BANK] > 30, "vacuous: a bank sat at 0 ({moved:?})");
}

#[cfg(target_os = "macos")]
#[test]
fn abs_score_cpu_matches_gpu()
{
	for (ar, lag) in [(1usize, 0.0f32), (10, 0.20)]
	{
		let on = trained(ar, 0x1551 + ar as u64, BINARY, MASK_TRP, lag);
		let mut off = on.clone();
		off.set_ctbr_absolute_banks_for_test(0);
		let (cpu, cpu_off) = (cpu_rows(&on, 800, lag), cpu_rows(&off, 800, lag));
		assert!([0usize, 1, 13].iter().any(|&i| (cpu[i] - cpu_off[i]).abs() > 1e-9), "ar {ar}: the mask did not move the CPU result");
		let Some(gpu) = gpu_rows(&on, 800, lag)
		else
		{
			return;
		};
		let gpu_off = gpu_rows(&off, 800, lag).unwrap();
		for (i, name) in [(1usize, "err"), (0, "reward"), (2, "stable"), (3, "jerk"), (13, "pos"), (14, "alt")]
		{
			let tol = 2e-3 * cpu[i].abs().max(1e-3);
			assert!((gpu[i] - cpu[i]).abs() <= tol, "ar={ar} T={lag} {name}: gpu {} cpu {}", gpu[i], cpu[i]);
		}
		assert!([0usize, 1, 13].iter().any(|&i| (gpu[i] - gpu_off[i]).abs() > 1e-9), "ar {ar}: the GPU ignored the mask");
	}
}

#[cfg(target_os = "macos")]
#[test]
fn abs_trainer_cpu_matches_gpu_walk()
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok() || ram_core::mtl::Device::system_default().is_none()
	{
		return;
	}
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let cfg = l4c_cfg(0.20, 4);
		let run = |mask: u8, gpu: bool| {
			let mut c = yaw_student(4, 1, 0x1555, YawOpt::Off, mode);
			c.set_ctbr_absolute_banks_for_test(mask);
			let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 51, gpu);
			assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer run");
			let ex = c.export_cells();
			(crate::abi38_pins::cells_and_stats_digest(&c, Some(&st)), crate::abi35_tests::cells_order_digest(&ex.0, &ex.1))
		};
		let gpu = run(MASK_TRP, true);
		assert_eq!(run(MASK_TRP, false), gpu, "mode {mode}: GPU walk diverged from the CPU walk with the mask");
		if mode == BINARY
		{
			assert_ne!(run(0, false), gpu, "mode {mode}: the mask never reached the trainer");
		}
	}
}

/// MAX_TWINS 16 (CTRL-157): sixteen twin rows construct, seventeen are refused.
#[test]
fn sixteen_twins_fit()
{
	use crate::tail_extra::{TailExtra, MAX_TWINS};
	assert_eq!(MAX_TWINS, 16);
	assert!(TailExtra::new(None, (0..16).map(|i| i % 3).collect(), 3).is_ok());
	assert!(TailExtra::new(None, (0..17).map(|i| i % 3).collect(), 3).is_err());
}

/// MAX_TWINS 16 on the Metal side (xt_src[16] in Params / FwdParams / TrainParams): a fig-8 student with
/// SIXTEEN twin rows scores the same on the CPU and the GPU (the ctrl101 aggregate parity policy).
#[test]
fn sixteen_twins_cpu_matches_gpu()
{
	use crate::ctrl101_phase_a_tests::{episodes, shared, track_cfg, track_student, SPEC_MIX};
	use crate::ref_traj::{Fig8, RefTraj};
	let sources: Vec<u32> = (0..16u32).map(|i| [0u32, 1, 3, 4][(i % 4) as usize]).collect();
	let rows: Vec<f32> = (0..16).flat_map(|i| { let c = 0.5 + 0.1 * i as f32; [-c, 0.1 * c, c] }).collect();
	let mut c = track_student(0x1557, true);
	c.enable_tail_extra(None, sources, false, rows).expect("16 twins on");
	let steps = 1500;
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 400;
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 157, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer");
	let fig = Some(shared(RefTraj::Fig8(Fig8::test(3.5, 0.4).unwrap()), steps));
	crate::ctrl101_metal_tests::assert_track_parity(&c, &episodes(fig), steps, "16 twins on fig-8 T=3.5");
}
