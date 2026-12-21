//! CTRL-110 (ABI 84): the opt-in TEST track-fail sink (track_fail.rs) through the REAL scorers.
//!
//!   (a) FLAG-OFF: the WNN scorer's (rollout_one_core) and the rival scorer's
//!       (score_classical_baseline_core) rows and tracking sinks are bit-identical with and
//!       without the track-fail sink (measurement only);
//!   (b) ONE RULE: on the figure-8, the lost count == the D7 sink's crashed flags (same crash_m),
//!       for both scorers; non-vacuous (a tight threshold forces losses);
//!   (c) HOLD: the sink counts every episode, and against the hold setpoint a near-zero threshold
//!       loses every episode while a huge one loses only divergences.

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::abi38_pins::{PID_ATT, PID_ATT_HZ, PID_HOVER_N, PID_LPF_HZ, PID_OUT_LIMIT_N, PID_RATE};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl101_track_trace_tests::trained_student;
use crate::ctrl86_flag_off_pins::{LAG, ROTOR_DRAG};
use crate::ref_table::{RefTable, ScorerRef, TRACK_SINK};
use crate::ref_traj::{Fig8, RefTraj};
use crate::stage1::Stage1Cfg;
use crate::track_fail::TrackFailAcc;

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

fn crashed(sink: &[f64]) -> f64
{
	sink.chunks(TRACK_SINK).map(|e| e[4]).sum()
}

/// rollout_one_core: (row, track sink, track-fail [lost, eps] when `fail_m` is Some).
fn wnn(c: &WnnController, s1: &Stage1Cfg, fail_m: Option<f64>) -> (Vec<f64>, Vec<f64>, Option<[f64; 2]>)
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = Vec::new();
	let want_sink = s1.track.is_some();
	let mut tf = fail_m.map(TrackFailAcc::new);
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, STEPS, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None,
		want_sink.then_some(&mut sink), None, tf.as_mut(),
	);
	(row.to_vec(), sink, tf.map(|f| f.flat()))
}

/// score_classical_baseline_core (MPCOF-est, teacher 4): (row, track sink, track-fail).
fn rival(s1: &Stage1Cfg, table: Option<Vec<f32>>, crash_m: f64, fail_m: Option<f64>) -> (Vec<f64>, Vec<f64>, Option<[f64; 2]>)
{
	let (q0, w0) = ics();
	let kw = table.map(|t| (t, LEAD, false, 400, crash_m).into());
	let mut sink = Vec::new();
	let want_sink = kw.is_some();
	let mut tf = fail_m.map(TrackFailAcc::new);
	let r = crate::dagger_train::score_classical_baseline_core(
		4, q0, w0, STEPS, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		true, 0.0, vec![0.0; EPS], vec![0.0; EPS], s1.mass.clone(), vec![0.0; EPS],
		2.0, 1.0, 0.25,
		vec![0.0; EPS], vec![0.0; EPS], 1.0, 1.0, 40f64.to_radians(), 0.0,
		LAG, true, ROTOR_DRAG, true, 10,
		0, (0.0, 0.0), crate::stress_opts::StressKwargs::OFF, None, (0.0, None), None,
		None, false, None, &kw, crate::track_att_ref::TrackAttRef::Led, want_sink.then_some(&mut sink), tf.as_mut(), None, None,
	)
	.expect("rival must score");
	let row = vec![r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9];
	(row, sink, tf.map(|f| f.flat()))
}

#[test]
fn ctrl110_track_fail_wnn_flag_off_and_d7_identity()
{
	let c = trained_student();
	let mut forced = false;
	for crash_m in [1.0, 0.05]
	{
		let s1 = fig8(crash_m);
		let (r0, k0, _) = wnn(&c, &s1, None);
		let (r1, k1, f) = wnn(&c, &s1, Some(crash_m));
		assert_eq!(bits(&r0), bits(&r1), "the track-fail sink moved the WNN row");
		assert_eq!(bits(&k0), bits(&k1), "the track-fail sink moved the tracking sink");
		let [lost, n] = f.unwrap();
		assert_eq!(n, EPS as f64);
		assert_eq!(lost, crashed(&k1), "track-fail != the D7 crashed flags at crash_m {crash_m}");
		forced |= lost > 0.0;
	}
	assert!(forced, "vacuous: no episode lost track even at 5 cm");
}

#[test]
fn ctrl110_track_fail_wnn_hold()
{
	let c = trained_student();
	let s1 = episodes(None);
	let (r0, _, _) = wnn(&c, &s1, None);
	let (r1, _, tight) = wnn(&c, &s1, Some(1e-6));
	let (_, _, loose) = wnn(&c, &s1, Some(1e6));
	assert_eq!(bits(&r0), bits(&r1), "the track-fail sink moved the hold row");
	assert_eq!(tight.unwrap(), [EPS as f64, EPS as f64], "1 µm from the hold setpoint: every episode is lost");
	let diverged_bound = EPS as f64 * (1.0 - r0[2]);   // a diverged episode is never stable
	assert!(loose.unwrap()[0] <= diverged_bound, "a 1 km threshold lost more than the non-stable episodes: {loose:?}");
}

#[test]
fn ctrl110_track_fail_rival_flag_off_and_d7_identity()
{
	let table = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), STEPS, DT as f64, LEAD).flat();
	let s1 = episodes(None);
	let mut forced = false;
	for crash_m in [1.0, 0.02]
	{
		let (r0, k0, _) = rival(&s1, Some(table.clone()), crash_m, None);
		let (r1, k1, f) = rival(&s1, Some(table.clone()), crash_m, Some(crash_m));
		assert_eq!(bits(&r0), bits(&r1), "the track-fail sink moved the rival row");
		assert_eq!(bits(&k0), bits(&k1));
		let [lost, n] = f.unwrap();
		assert_eq!(n, EPS as f64);
		assert_eq!(lost, crashed(&k1), "rival track-fail != the D7 crashed flags at crash_m {crash_m}");
		forced |= lost > 0.0;
	}
	assert!(forced, "vacuous: the rival never lost track even at 2 cm");
	let (h0, _, _) = rival(&s1, None, 1.0, None);
	let (h1, _, hf) = rival(&s1, None, 1.0, Some(1e-6));
	assert_eq!(bits(&h0), bits(&h1), "the track-fail sink moved the rival hold row");
	assert_eq!(hf.unwrap(), [EPS as f64, EPS as f64]);
}
