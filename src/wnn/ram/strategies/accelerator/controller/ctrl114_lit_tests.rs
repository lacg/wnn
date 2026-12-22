//! CTRL-114 (ABI 84): the literature sums of the track-fail accumulator (track_fail.rs lit_flat)
//! through the REAL scorers, on the hold task and the figure-8.
//!
//!   (a) FLAG-OFF: rows are bit-identical with and without the accumulator (measurement only);
//!   (b) tilt ≤ err: the per-episode tilt mean, averaged over every episode, never exceeds the
//!       scorer's geodesic err (same steps, same reference), and is not vacuously 0;
//!   (c) SUCCESS-ONLY: with nothing track-failed, pos (succ) == the row's pos and tilt (succ) ==
//!       tilt (all) bit for bit; with every episode lost (1 µm) the success sums are empty and
//!       tilt (all) does not move.
//! No GPU twin: the column is CPU-scorer-only (score_controllers_cpu / score_classical_baseline);
//! the Metal path never builds the accumulator, so there is no CPU/GPU parity to pin.

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::abi38_pins::{PID_ATT, PID_ATT_HZ, PID_HOVER_N, PID_LPF_HZ, PID_OUT_LIMIT_N, PID_RATE};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl101_track_trace_tests::trained_student;
use crate::ctrl86_flag_off_pins::{LAG, ROTOR_DRAG};
use crate::ref_table::{RefTable, ScorerRef};
use crate::ref_traj::{Fig8, RefTraj};
use crate::stage1::Stage1Cfg;
use crate::track_fail::{TrackFailAcc, LIT_FLOATS};

const STEPS: usize = 1500;
/// WNN row: err_rad = 1, pos_err_m = 13 (cpu_score row order).
const W_ERR: usize = 1;
const W_POS: usize = 13;
/// Rival row: err deg = 1, 3-D pos m = 4 (score_classical_baseline tuple order).
const R_ERR: usize = 1;
const R_POS: usize = 4;

type Lit = ([f64; 2], [f64; LIT_FLOATS]);

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

fn fig8_table() -> Vec<f32>
{
	RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), STEPS, DT as f64, LEAD).flat()
}

fn fig8() -> Stage1Cfg
{
	episodes(Some(ScorerRef::from_kwargs(&fig8_table(), false, EPS, STEPS, LEAD, 400, 1.0).unwrap()))
}

fn wnn(c: &WnnController, s1: &Stage1Cfg, fail_m: Option<f64>) -> (Vec<f64>, Option<Lit>)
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
	(row.to_vec(), tf.map(|f| (f.flat(), f.lit_flat())))
}

fn rival(s1: &Stage1Cfg, table: Option<Vec<f32>>, fail_m: Option<f64>) -> (Vec<f64>, Option<Lit>)
{
	let (q0, w0) = ics();
	let kw = table.map(|t| (t, LEAD, false, 400, 1.0).into());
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
	(vec![r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9], tf.map(|f| (f.flat(), f.lit_flat())))
}

/// (b) + (c) on one scorer at a loose (1 km) and a tight (1 µm) threshold; err_rad / pos = the row's.
fn check(who: &str, loose: Lit, tight: Lit, err_rad: f64, pos: f64)
{
	let ([lost, n], [ns, ta, ts, ps]) = loose;
	assert_eq!(n, EPS as f64, "{who}: episodes");
	let tilt = ta / n;
	assert!(tilt > 1e-4, "{who}: vacuous tilt {tilt}");
	assert!(tilt < err_rad, "{who}: tilt {tilt} >= err {err_rad} (heading not removed?)");
	assert_eq!(ns, n - lost, "{who}: n_succ != episodes - lost");
	if lost == 0.0
	{
		assert_eq!(ts.to_bits(), ta.to_bits(), "{who}: tilt (succ) != tilt (all) with no loss");
		// CTRL-173 (ABI 114): exact on the WNN scorer (its row and lit share the f32 episode means); the
		// CPU-only classical rival keeps its f64 row while lit folds f32 episode means (1e-6).
		if who.starts_with("wnn")
		{
			assert_eq!((ps / ns).to_bits(), pos.to_bits(), "{who}: pos (succ) != the row's pos with no loss");
		}
		else
		{
			assert!(((ps / ns) - pos).abs() <= 1e-6 * pos.abs(), "{who}: pos (succ) {} != the row's pos {pos} with no loss", ps / ns);
		}
	}
	let ([tl, _], [tn, tta, tts, tps]) = tight;
	assert_eq!((tl, tn, tts, tps), (n, 0.0, 0.0, 0.0), "{who}: 1 µm must lose every episode");
	assert_eq!(tta.to_bits(), ta.to_bits(), "{who}: tilt (all) depends on the threshold");
}

#[test]
fn ctrl114_lit_wnn_hold_and_fig8()
{
	let c = trained_student();
	for (task, s1) in [("hold", episodes(None)), ("fig8", fig8())]
	{
		let (r0, _) = wnn(&c, &s1, None);
		let (r1, loose) = wnn(&c, &s1, Some(1e6));
		let (_, tight) = wnn(&c, &s1, Some(1e-6));
		assert_eq!(bits(&r0), bits(&r1), "{task}: the accumulator moved the WNN row");
		check(&format!("wnn {task}"), loose.unwrap(), tight.unwrap(), r1[W_ERR], r1[W_POS]);
	}
}

#[test]
fn ctrl114_lit_rival_hold_and_fig8()
{
	let s1 = episodes(None);
	for (task, tab) in [("hold", None), ("fig8", Some(fig8_table()))]
	{
		let (r0, _) = rival(&s1, tab.clone(), None);
		let (r1, loose) = rival(&s1, tab.clone(), Some(1e6));
		let (_, tight) = rival(&s1, tab, Some(1e-6));
		assert_eq!(bits(&r0), bits(&r1), "{task}: the accumulator moved the rival row");
		check(&format!("rival {task}"), loose.unwrap(), tight.unwrap(), r1[R_ERR].to_radians(), r1[R_POS]);
	}
}
