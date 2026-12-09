//! CTRL-131/132 (ABI 86): the extra tail rows (tail_extra.rs) on every host.
//!
//!   * the rows themselves: after a CPU rollout the block holds the leaky position-error
//!     integral (recomputed here from the recorded e stream) and copies of its twin sources;
//!   * the aggregate CPU == GPU parity sweep (the ctrl101 policy) with the block ON;
//!   * the Metal train / record replay == the CPU split, and the GPU DAgger walk == the CPU
//!     walk, with the block ON (the integral is recomputed from the replayed e stream);
//!   * flag-off identity: the empty block is the ABI-85 controller (same digest after training);
//!   * refusals: no tracking rows, a twin source past the layout, a mixed population.

use crate::abi38_pins::{ics, DT};
use crate::ctrl101_metal_tests::assert_track_parity;
use crate::ctrl101_phase_a_tests::{episodes, shared, track_cfg, track_student, SPEC_MIX, SPEC_RAMP_FIG8, TRACK_ROWS};
use crate::controller::WnnController;
use crate::ref_traj::{Fig8, RefTraj};

const LEAK: f32 = 0.995;
/// gyro_x (0) and acc_x (3) — two rows of the base block.
const TWINS: [u32; 2] = [0, 3];
/// bpf 3 rows: e_x_i, e_y_i (±0.05 m), then the two twins (outer cuts only).
const XT_ROWS: [f32; 12] = [-0.05, 0.0, 0.05, -0.05, 0.0, 0.05, -2.0, 1.0, 2.0, -2.0, 1.5, 2.0];

fn with_xt(mut c: WnnController) -> WnnController
{
	c.enable_tail_extra(Some(LEAK), TWINS.to_vec(), false, XT_ROWS.to_vec()).expect("extra tail on");
	c
}

fn xt_student(seed: u64) -> WnnController
{
	with_xt(track_student(seed, true))
}

#[test]
fn rows_are_the_integral_and_the_twins()
{
	let cfg = crate::ctrl40_tests::zero_yaw(track_cfg(&SPEC_RAMP_FIG8), crate::ctrl86_flag_off_pins::LAG);
	let mut c = xt_student(0x1310);
	let n = c.num_features();
	let trs = crate::ctrl40_tests::rollouts(&mut c, &cfg, 1);
	let mut i = [0.0f32; 2];
	for e in trs[0].horiz_obs.iter()
	{
		for a in 0..2
		{
			i[a] = LEAK * i[a] + (1.0 - LEAK) * e[a];
		}
	}
	let f = c.last_feature_vector_ref();
	assert_eq!(f.len(), n);
	assert_eq!(&f[n - 4..n - 2], &i, "the integral is not the leaky average of the e stream");
	assert_eq!((f[n - 2], f[n - 1]), (f[0], f[3]), "a twin is not its source");
	assert!(i[0] != 0.0 && i[1] != 0.0, "vacuous: the integral never moved");
}

#[test]
fn cpu_fallback_matches_gpu_xtail()
{
	let steps = 1500;
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 400;
	let mut c = xt_student(0x1311);
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 131, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer");
	let fig = Some(shared(RefTraj::Fig8(Fig8::test(3.5, 0.4).unwrap()), steps));
	assert_track_parity(&c, &episodes(fig), steps, "XT on fig-8 T=3.5");
}

#[test]
fn gpu_split_matches_cpu_xtail()
{
	let cfg = crate::ctrl40_tests::zero_yaw(track_cfg(&SPEC_RAMP_FIG8), crate::ctrl86_flag_off_pins::LAG);
	let mut c = xt_student(0x1312);
	let trs = crate::ctrl40_tests::rollouts(&mut c, &cfg, 3);
	let blank = |o: &mut crate::controller::ReplayObs| o.horiz.iter_mut().for_each(|h| h[0] += 0.3);
	crate::ctrl40_tests::check("extra tail rows", crate::ctrl40_tests::parity(&xt_student(0x1312), &trs, blank));
}

#[test]
fn trainer_cpu_matches_gpu_walk_xtail()
{
	if ram_core::mtl::Device::system_default().is_none() || std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return;
	}
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 300;
	let run = |gpu: bool| {
		let mut c = xt_student(0x1313);
		let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 86, gpu);
		assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer run");
		let ex = c.export_cells();
		(crate::abi38_pins::cells_and_stats_digest(&c, Some(&st)), crate::abi35_tests::cells_order_digest(&ex.0, &ex.1))
	};
	assert_eq!(run(false), run(true), "GPU walk diverged from the CPU walk with the extra tail rows");
}

/// The empty block is the ABI-85 controller: same layout and, after the same training, the
/// same cells and stats.
#[test]
fn flag_off_is_the_abi85_controller()
{
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 200;
	let run = |off: bool| {
		let mut c = track_student(0x1314, true);
		if off
		{
			c.enable_tail_extra(None, Vec::new(), false, Vec::new()).expect("empty block");
		}
		let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 85, false);
		(c.num_features(), crate::abi38_pins::cells_and_stats_digest(&c, Some(&st)))
	};
	assert_eq!(run(true), run(false));
}

#[test]
fn refusals()
{
	let mut no_track = crate::abi38_tests::ctbr_student(0, 10, 0x1315);
	let e = no_track.enable_tail_extra(Some(LEAK), Vec::new(), false, XT_ROWS[..6].to_vec()).unwrap_err();
	assert!(e.contains("tracking rows"), "{e}");
	let mut c = track_student(0x1316, true);
	let n = c.num_features() as u32;
	assert!(c.clone().enable_tail_extra(None, vec![n], false, vec![0.0; 3]).is_err(), "a twin past the layout accepted");
	assert!(c.clone().enable_tail_extra(Some(LEAK), Vec::new(), false, XT_ROWS.to_vec()).is_err(), "wrong ladder length accepted");
	assert!(c.enable_tail_extra(None, Vec::new(), false, vec![0.0]).is_err(), "thresholds with every row off accepted");
	let _ = TRACK_ROWS;
}

/// A population that mixes the block with plain controllers is refused by the GPU scorer.
#[test]
fn gpu_refuses_a_mixed_population()
{
	if ram_core::mtl::Device::system_default().is_none() || std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return;
	}
	let steps = 200;
	let (a, b) = (xt_student(0x1317), track_student(0x1317, true));
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().unwrap();
	let (q0, w0) = ics();
	let s1 = episodes(Some(shared(RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), steps)));
	let sim = (DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::INERTIA, crate::abi38_pins::G);
	let r = ev.score_with_episodes(&[&a, &b], &q0, &w0, crate::abi38_pins::EPS, steps, sim, crate::abi38_pins::KD,
		crate::ctrl86_flag_off_pins::LAG, [0.0; 3], None, None, None, None, Some(&s1));
	assert!(r.is_err_and(|e| e.contains("mixes extra tail rows")), "a mixed population must be refused");
}
