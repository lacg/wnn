//! ABI 101 (CTRL-155 A2, `--obs-ctbr-sp-prev` + `--dagger-label-delta` under CTBR).
//!
//! Pinned:
//!   * contract: a5 adds 4 features FIRST in the cascade block (the residual stays last), the spec
//!     refuses a non-positive range, enable_ctbr refuses a5 without the delta law, provenance unchanged when off;
//!   * live: every step the a5 feature IS the accumulator the delta law adds to (pwm_prev / range);
//!   * train = deploy: the rollout records the a5 stream, the replay re-applies it bit for bit, and a
//!     replay without it is refused;
//!   * delta labels under CTBR: the recorded label base IS leak · sp_prev (the a5 value × range);
//!   * teacher-flown rollouts (calibration) lend the student the teacher's CTBR label, so the a5
//!     ladder is fitted on real setpoints (not the untrained student's decode);
//!   * CPU scorer == Metal scorer with a5 on (and the kernel reads it); the Metal replay kernels
//!     refuse a5 loudly (the trainer's CPU-split fallback), and the trainer's gpu flag reproduces
//!     the CPU walk.

use crate::abi38_pins::{cpu_rows, gpu_rows, DT};
use crate::abi38_tests::{l4c_cfg, spec};
use crate::controller::{ReplayObs, WnnController};
use crate::ctbr::CtbrSpec;
use crate::ctrl38_tests::{arm_plant, asym_cfg, cf21_sim, obs_student_spec};
use crate::ctrl40_tests::{rollouts, zero_yaw};
use crate::dagger_train::{dagger_train_inplace_with, rollout_and_label_rs, AirframeRs};
use ram_core::neuron_memory::BINARY;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const BPF: usize = 3; // obs_student's bits_per_feature

/// a5 on, optionally with the CTRL-62 rate-I yaw block behind it (the order check).
fn sp_spec(rate_i_yaw: bool) -> CtbrSpec
{
	let mut s = spec();
	s.obs_sp_prev = true;
	if rate_i_yaw
	{
		s.obs_rate_i = true;
		s.obs_rate_i_axes = 0b100;
	}
	s
}

/// a5's ladder rows (a fraction of the bank range), then rate-I's when on.
fn sp_thresholds(s: &CtbrSpec, seed: u64) -> Vec<f32>
{
	let mut rng = SmallRng::seed_from_u64(seed ^ 0x155A_2);
	let n = s.cascade_feature_count();
	(0..n * BPF).map(|_| rng.gen_range(-0.3f32..0.3)).collect()
}

fn sp_student(sn: usize, ar: usize, seed: u64, s: CtbrSpec, label_delta: bool) -> WnnController
{
	let th = sp_thresholds(&s, seed);
	let mut c = obs_student_spec(sn, ar, seed, s, th, BINARY);
	c.set_dagger_label_delta(label_delta);
	c
}

/// The obs_student fixture WITHOUT the delta law (the refusal check).
fn absolute_student(seed: u64) -> WnnController
{
	let (levels, window, obpn) = (8usize, 2usize, 10usize);
	let nf = 9 + 2 + 2 + 2 + 3 + 4;
	let mut rng = SmallRng::seed_from_u64(seed);
	let thresholds: Vec<f32> = (0..nf * BPF).map(|_| rng.gen_range(-0.4f32..0.4)).collect();
	let oconn: Vec<i64> = (0..4 * levels * obpn).map(|_| rng.gen_range(0..nf * BPF) as i64).collect();
	WnnController::new_core(
		4, levels, BPF, window, 0, 0, obpn, thresholds, vec![], oconn,
		false, 0.1, 0.95, 1.0,
		false, false, true, true, false, false, true, true,
		0.99, 1.0, DT, false, 1,
		BINARY, Some(ram_core::bank_decode::DECODE_ANTAGONIST), None, 0.05, false, 0.30,
		true, true, true, true, true, false, 1,
	)
	.expect("absolute student must construct")
}

fn cascade_start(c: &WnnController) -> usize
{
	c.num_features() - c.ctbr_spec().unwrap().cascade_feature_count()
}

#[test]
fn sp_prev_contract_counts_order_and_refusals()
{
	let base = sp_student(0, 10, 2, spec(), false).num_features();
	let c = sp_student(0, 10, 2, sp_spec(false), false);
	assert_eq!(c.num_features(), base + 4);
	assert_eq!(c.ctbr_spec().unwrap().cascade_feature_count(), 4);
	assert_eq!(sp_spec(true).cascade_feature_count(), 5, "a5 + rate-I yaw");
	// refusals
	let mut bad = sp_spec(false);
	bad.range[2] = 0.0;
	assert!(bad.validate().is_err(), "a5 must refuse a zero bank range (1/range)");
	let e = absolute_student(3).enable_ctbr_with_obs(sp_spec(false), vec![0.0; 4 * BPF]).unwrap_err();
	assert!(e.contains("obs_sp_prev without the delta law"), "{e}");
	// (the obs_pwm refusal text, reworded per Rule 6b, keeps naming the flag: abi38_tests pins it)
	// provenance: off = the ABI-100 token; on = one extra word
	assert!(!spec().provenance_line().contains("sp_prev"));
	assert!(sp_spec(false).provenance_line().ends_with(" obs=sp_prev"), "{}", sp_spec(false).provenance_line());
}

/// LIVE: the a5 block is the accumulator at the START of the step (what the delta law adds to),
/// divided by the bank range — first in the cascade block, ahead of rate-I.
#[test]
fn sp_prev_live_is_the_accumulator_over_range()
{
	let mut c = sp_student(0, 1, 7, sp_spec(true), false);
	let _ = dagger_train_inplace_with(&mut c, &l4c_cfg(0.0, 4), [0.0; 3], 23, false);
	let range = c.ctbr_spec().unwrap().range;
	let mut sim = cf21_sim(0.0);
	arm_plant(&mut sim, [0.0; 3], [1.06, 0.95, 1.03, 0.97]);
	sim.reset(Some([1.0, 0.0, 0.0, 0.0]), Some([0.05, -0.04, 0.02]));
	c.reset(0.0);
	let mut acc = [0.0f32; 4];
	let mut moved = [0usize; 4];
	for t in 0..800
	{
		let (gyro, accel) = sim.read_imu();
		let p = c.step(gyro, accel, [0.0; 3]);
		let want: [f32; 4] = std::array::from_fn(|m| acc[m] * (1.0 / range[m] as f32));
		assert_eq!(c.cascade_sp_prev_last(), want, "step {t}: a5 != accumulator / range");
		let f = c.last_feature_vector_ref();
		let s0 = cascade_start(&c);
		assert_eq!(&f[s0..s0 + 4], &want[..], "step {t}: a5 is not first in the cascade block");
		for m in 0..4
		{
			acc[m] = c.pwm_bank_pub(m);
			moved[m] += (want[m] != 0.0) as usize;
		}
		sim.step([p[0], p[1], p[2], p[3]]);
	}
	// The fixture's thrust bank sits at its anchor at hover; the rate banks must move.
	assert!(moved[1] > 30 && moved[2] > 30 && moved[3] > 30, "vacuous: the accumulator never left 0 ({moved:?})");
}

/// TRAIN = DEPLOY + the delta-label base: a DAgger rollout records a5; the replay re-applies it bit
/// for bit; the label base the trainer measures deltas from is leak · sp_prev; a stale replay is refused.
#[test]
fn sp_prev_replay_equals_live_and_label_base_is_leaked_setpoint()
{
	let cfg = asym_cfg([1.06, 0.95, 1.03, 0.97], 0.20);
	let af = AirframeRs::from_cfg(&cfg);
	let (mut teacher, mut sim) = (af.teacher(cfg.teacher), af.sim());
	let mut student = sp_student(0, 10, 9, sp_spec(false), true);
	let _ = dagger_train_inplace_with(&mut student, &l4c_cfg(0.20, 4), [0.0; 3], 31, false);
	let mut rng = SmallRng::seed_from_u64(155);
	let mut short = cfg.clone();
	short.steps_per_episode = 400;
	let tr = rollout_and_label_rs(&mut student, &mut teacher, &mut sim, &short, 0.05, &mut rng, [0.0; 3]);
	let n = tr.steps;
	assert_eq!(tr.sp_prev.len(), n, "the rollout must record a5");
	assert!(tr.sp_prev.iter().any(|v| v[0] != 0.0) && tr.sp_prev.iter().any(|v| v[1] != 0.0), "a5 stream is trivially zero");
	let range = student.ctbr_spec().unwrap().range;
	// The trainer writes on DECISION steps (every 10th at ar 10): there pwm_prev — the base — is the
	// accumulator a5 reads. On hold steps the base is not consumed (pwm_prev only advances on decisions).
	for t in (0..n).step_by(10)
	{
		for m in 0..4
		{
			let want = student.delta_leak_bank(m) * (tr.sp_prev[t][m] * range[m] as f32);
			let got = tr.label_base[t][m];
			assert!((got - want).abs() <= 1e-5 * range[m] as f32, "step {t} bank {m}: label base {got} != leak*sp_prev {want}");
		}
	}
	let ro = ReplayObs::slice(&tr.vert_obs, &tr.horiz_obs, &tr.pwm_dev, &tr.att_up, 0, n)
		.expect("obs")
		.with_cascade(&tr.cascade_obs, 0, n)
		.with_sp_prev(&tr.sp_prev, 0, n);
	let mut rep = sp_student(0, 10, 9, sp_spec(false), true);
	rep.replay_obs_guard(Some(&ro), n, "test");
	rep.reset(tr.init_yaw);
	for t in 0..n
	{
		rep.apply_replay_obs(Some(&ro), t);
		let f = rep.compute_features(tr.gyros[t], tr.accels[t], tr.targets[t]);
		let s0 = cascade_start(&rep);
		assert_eq!(&f[s0..s0 + 4], &tr.sp_prev[t][..], "step {t}: replayed a5 != rollout");
	}
	let mut stale = ro.clone();
	stale.sp_prev.clear();
	let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sp_student(0, 10, 9, sp_spec(false), true).replay_obs_guard(Some(&stale), n, "test")));
	assert!(r.is_err(), "replay_obs_guard must refuse an a5 replay without the stream");
}

/// Calibration flies the TEACHER and lends the student its CTBR label: the a5 columns spread over
/// real setpoints (an untrained student's own accumulator would sit near 0).
#[test]
fn sp_prev_calibration_samples_the_teacher_setpoint()
{
	let mut cfg = l4c_cfg(0.20, 0);
	cfg.steps_per_episode = 600;
	let mut c = sp_student(0, 10, 10, sp_spec(false), true);
	let s = crate::calib_sampler::sample_calibration_features_rs(&mut c, &cfg, 3, 0x155);
	let s0 = cascade_start(&c);
	for f in s0..s0 + 3
	{
		let col = &s[f];
		let (lo, hi) = col.iter().fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
		eprintln!("[ctrl155] calib a5 feature {}: [{lo:.5}, {hi:.5}] over {}", f - s0, col.len());
		assert!(hi - lo > 1e-3, "a5 feature {}: degenerate calibration column", f - s0);
		assert!(lo >= -1.0 && hi <= 1.0, "a5 feature {}: outside [-1, 1]", f - s0);
	}
}

/// CPU scorer vs the Metal rollout kernel with a5 on (+ delta labels in training), and the kernel
/// really reads it (flattening the a5 cuts moves CPU AND GPU rows).
#[cfg(target_os = "macos")]
#[test]
fn sp_prev_cpu_scorer_matches_gpu()
{
	for (name, s) in [("a5", sp_spec(false)), ("a5 + rate-I yaw", sp_spec(true))]
	{
		for (ar, lag) in [(1usize, 0.0f32), (10, 0.20)]
		{
			let mut c = sp_student(0, ar, 0x1552 + ar as u64, s.clone(), true);
			let st = dagger_train_inplace_with(&mut c, &l4c_cfg(lag, 4), [0.0; 3], 23, false);
			assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "trainer wrote nothing");
			let cpu = cpu_rows(&c, 800, lag);
			let Some(gpu) = gpu_rows(&c, 800, lag)
			else
			{
				return;
			};
			eprintln!("[ctrl155] {name} ar={ar} T={lag}: err cpu {:.6} gpu {:.6} | stable {:.3}/{:.3}", cpu[1], gpu[1], cpu[2], gpu[2]);
			for (i, m) in [(1usize, "err"), (0, "reward"), (2, "stable"), (3, "jerk"), (13, "pos"), (14, "alt")]
			{
				let tol = 2e-3 * cpu[i].abs().max(1e-3);
				assert!((gpu[i] - cpu[i]).abs() <= tol, "{name} ar={ar} T={lag} {m}: gpu {} cpu {}", gpu[i], cpu[i]);
			}
		}
	}
	let mut on = sp_student(0, 1, 0x1599, sp_spec(false), true);
	let _ = dagger_train_inplace_with(&mut on, &l4c_cfg(0.0, 4), [0.0; 3], 23, false);
	let mut flat = on.clone();
	let th = flat.thresholds_mut_for_test();
	let n = th.len();
	th[n - 4 * BPF..].iter_mut().for_each(|v| *v = 10.0); // the a5 rows (the whole cascade block)
	let (c_on, c_flat) = (cpu_rows(&on, 800, 0.0), cpu_rows(&flat, 800, 0.0));
	crate::abi32_tests::differs(&c_on, &c_flat, &[0, 1, 2, 3], "obs_sp_prev (CPU)");
	if let (Some(g_on), Some(g_flat)) = (gpu_rows(&on, 800, 0.0), gpu_rows(&flat, 800, 0.0))
	{
		assert!([0usize, 1, 2, 3].iter().any(|&i| (g_on[i] - g_flat[i]).abs() > 1e-9), "GPU kernel ignored the a5 block");
	}
}

/// The Metal replay kernels carry no a5 stream: record refuses LOUDLY (never a silent zero replay),
/// and the trainer with gpu on reproduces its CPU walk bit for bit (sn > 0: the CPU-split fallback).
#[cfg(target_os = "macos")]
#[test]
fn sp_prev_metal_replay_refuses_and_trainer_falls_back()
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok() || ram_core::mtl::Device::system_default().is_none()
	{
		return;
	}
	let cfg = zero_yaw(l4c_cfg(0.20, 4), 0.20);
	let mut c = sp_student(4, 1, 0x1556, sp_spec(false), false);
	let trs = rollouts(&mut c, &cfg, 2);
	assert!(trs.iter().all(|t| t.sp_prev.len() == t.steps));
	let gated: Vec<&crate::dagger_train::TrajectoryRs> = trs.iter().collect();
	let fresh = sp_student(4, 1, 0x1556, sp_spec(false), false);
	let r = crate::ctrl155_sp_prev_tests::record_on_metal(&fresh, &gated);
	let e = r.expect_err("Metal record must refuse a5");
	assert!(e.contains("obs_sp_prev"), "{e}");
	let run = |gpu: bool| {
		let mut c = sp_student(4, 1, 0x1557, sp_spec(false), false);
		let st = dagger_train_inplace_with(&mut c, &l4c_cfg(0.20, 4), [0.0; 3], 51, gpu);
		assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer run");
		crate::abi38_pins::cells_and_stats_digest(&c, Some(&st))
	};
	assert_eq!(run(false), run(true), "gpu-flagged trainer diverged from the CPU walk with a5 on");
}

/// Metal split record over a gated batch (the try_gpu_split batch shape).
#[cfg(target_os = "macos")]
pub(crate) fn record_on_metal(c: &WnnController, gated: &[&crate::dagger_train::TrajectoryRs]) -> Result<usize, String>
{
	let fb = crate::dagger_train::flatten_gated(gated);
	let batch = crate::metal_controller::TrainBatch {
		ep_base: &fb.ep_base,
		ep_count: &fb.ep_count,
		step_base: &fb.step_base,
		step_count: &fb.step_count,
		gyros: &fb.gyros,
		accels: &fb.accels,
		targets: &fb.targets,
		pid_pwms: &fb.pids,
		init_q: &fb.init_q,
		vert_obs: &fb.vert_obs,
		horiz_obs: &fb.horiz_obs,
		pwm_dev: &fb.pwm_dev,
		att_up: &fb.att_up,
		dhat_rec: &fb.dhat_rec,
		cas_rec: &fb.cas_rec,
		abp_rec: &fb.abp_rec,
		yh_rec: &fb.yh_rec,
		rerr_rec: &fb.rerr_rec,
		selective: false,
		target_rpy: [0.0; 3],
	};
	let trainer = crate::metal_controller::ControllerTrainer::new()?;
	trainer.record(&[c], &batch).map(|rows| rows.len())
}
