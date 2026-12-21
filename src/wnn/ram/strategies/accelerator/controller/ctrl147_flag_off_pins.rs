//! CTRL-147 (ABI 91): every CTRL-147 change is ADDITIVE.
//!
//!   (a) the PPO env's episode start moved into episode_regime::start_student_episode: the shared
//!       function IS the ABI-90 body (same draws, same sim and controller state, same flight after);
//!   (b) MEASUREMENT ONLY through the REAL CPU scorer (rollout_one_core vs rollout_one_sf): arming the
//!       SimpleFlight return moves neither a row value nor a tracking-sink float, on the figure-8 and on
//!       the hold;
//!   (c) the CPU return is non-vacuous and its decision count is exactly the decisions flown before the
//!       episode's loss (the D7 sink's crash step, the same 1 m rule) or all of them;
//!   (d) the explore field is inert when unset: a controller with `set_explore(None)` flies the scorer's
//!       episode bit for bit like a fresh clone.

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl101_track_trace_tests::trained_student;
use crate::ctrl86_flag_off_pins::LAG;
use crate::ref_table::{RefTable, ScorerRef, TRACK_SINK};
use crate::ref_traj::{Fig8, RefTraj};
use crate::sf_reward::{SfSum, SF_RESET_THRES_M};
use crate::stage1::Stage1Cfg;
use rand::rngs::SmallRng;
use rand::{RngCore, SeedableRng};

const STEPS: usize = 1500;

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

fn fig8(crash_m: f64) -> Stage1Cfg
{
	let flat = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), STEPS, DT as f64, LEAD).flat();
	episodes(Some(ScorerRef::from_kwargs(&flat, false, EPS, STEPS, LEAD, 400, crash_m).unwrap()))
}

/// (row, track sink, sf record) of the CPU scorer; `sf` arms the SimpleFlight return.
fn cpu(c: &WnnController, s1: &Stage1Cfg, sf: bool) -> (Vec<f64>, Vec<f64>, Option<[f64; 3]>)
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = Vec::new();
	let want_sink = s1.track.is_some();
	let mut acc = sf.then(|| SfSum::new(SF_RESET_THRES_M));
	let row = crate::cpu_score::rollout_one_sf(
		&mut cc, &q0, &w0, EPS, STEPS, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None,
		want_sink.then_some(&mut sink), None, None, acc.as_mut(), None,
		None,
	);
	(row.to_vec(), sink, acc.map(|a| a.flat()))
}

/// The decisions flown up to a loss at crash step `k` (the D7 sink's: t + 1 for a post-step loss at
/// step t, t for an instability seen at the top of step t), or all of them.
pub(crate) fn decisions_before(crashed: bool, k: f64, steps: usize, ar: usize) -> f64
{
	if crashed && k >= 1.0
	{
		((k as usize - 1) / ar + 1) as f64
	}
	else
	{
		steps.div_ceil(ar) as f64
	}
}

/// (a) start_student_episode == the ABI-90 PpoEnv::begin_episode body, then the same flight.
#[test]
fn ctrl147_student_episode_start_is_the_abi90_body()
{
	let cfg = crate::ctrl147_tests::rw_cfg();
	let c0 = crate::ctrl101_phase_a_tests::track_student(0x9091, true);
	for seed in [1u64, 2, 3]
	{
		let tilt = 0.17;
		// ABI 90 verbatim (ppo_env.rs PpoEnv::begin_episode before CTRL-147)
		let (mut ca, mut sa, mut ra) = (c0.clone(), crate::dagger_train::sim_default(&cfg), SmallRng::seed_from_u64(seed));
		let (q, w) = crate::dagger_train::sample_initial_state(
			&mut ra, tilt, cfg.max_initial_yaw_rad, cfg.max_initial_body_rate, cfg.max_initial_yaw_rate,
			[cfg.active_roll, cfg.active_pitch, cfg.active_yaw],
		);
		sa.reset(Some(q), Some(w));
		let coll_a = crate::episode_regime::draw_training_episode(&mut sa, &cfg, &mut ra);
		ca.reset(crate::controller::yaw_from_quat_rs(q));
		ca.seed_att_estimator(q);
		crate::episode_regime::anchor_controller(&mut ca, &cfg, coll_a);
		// ABI 91
		let (mut cb, mut sb, mut rb) = (c0.clone(), crate::dagger_train::sim_default(&cfg), SmallRng::seed_from_u64(seed));
		let coll_b = crate::episode_regime::start_student_episode(&mut cb, &mut sb, &mut rb, &cfg, tilt);
		assert_eq!(coll_a.to_bits(), coll_b.to_bits());
		assert_eq!(ra.next_u64(), rb.next_u64(), "the draw consumed a different rng stream");
		// the same flight after the start
		for t in 0..400
		{
			let (ga, aa) = sa.read_imu();
			let (gb, ab) = sb.read_imu();
			assert_eq!((ga, aa), (gb, ab), "seed {seed} t {t}: IMU");
			let pa = ca.step(ga, aa, [0.0; 3]);
			let pb = cb.step(gb, ab, [0.0; 3]);
			assert_eq!(pa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), pb.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
			sa.step([pa[0], pa[1], pa[2], pa[3]]);
			sb.step([pb[0], pb[1], pb[2], pb[3]]);
		}
		assert_eq!(sa.quaternion().map(f32::to_bits), sb.quaternion().map(f32::to_bits));
		assert_eq!(sa.pos_truth().map(f32::to_bits), sb.pos_truth().map(f32::to_bits));
	}
}

/// (b) + (c) The CPU scorer's SimpleFlight return is measurement only, non-vacuous, and pays exactly
/// the decisions flown before the D7 loss.
#[test]
fn ctrl147_sf_out_is_measurement_only_cpu()
{
	let c = trained_student();
	let ar = c.action_repeat_n();
	let mut crashed_eps = 0usize;
	for s1 in [fig8(1.0), episodes(None)]
	{
		let (r0, k0, none) = cpu(&c, &s1, false);
		let (r1, k1, sf) = cpu(&c, &s1, true);
		assert!(none.is_none());
		assert_eq!(bits(&r0), bits(&r1), "the SimpleFlight return moved a scorer row");
		assert_eq!(bits(&k0), bits(&k1), "the SimpleFlight return moved the tracking sink");
		let [ret, paid, n] = sf.unwrap();
		assert_eq!(n, EPS as f64);
		assert!(ret.is_finite() && ret > 0.0 && paid > 0.0, "vacuous return {ret} / {paid}");
		assert!(ret <= 12.0 * paid + 1e-6, "a decision paid more than the reward's maximum");
		if s1.track.is_some()
		{
			let want: f64 = k1.chunks(TRACK_SINK).map(|e| decisions_before(e[4] == 1.0, e[5], STEPS, ar)).sum();
			crashed_eps += k1.chunks(TRACK_SINK).filter(|e| e[4] == 1.0).count();
			assert_eq!(paid, want, "the paid decisions are not the decisions before the D7 loss");
		}
	}
	assert!(crashed_eps > 0, "vacuous: no episode lost track, the loss rule was never exercised");
}

/// (d) An unset exploration decode is inert.
#[test]
fn ctrl147_explore_unset_is_inert()
{
	let c = trained_student();
	let mut d = c.clone();
	d.set_explore(None).unwrap();
	let s1 = fig8(1.0);
	let (r0, k0, _) = cpu(&c, &s1, false);
	let (r1, k1, _) = cpu(&d, &s1, false);
	assert_eq!((bits(&r0), bits(&k0)), (bits(&r1), bits(&k1)));
}
