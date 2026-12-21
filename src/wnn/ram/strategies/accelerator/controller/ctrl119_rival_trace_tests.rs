//! CTRL-119 (ABI 85): the opt-in per-physical-step trace (track_trace.rs) on the RIVAL scorer
//! (score_classical_baseline_core) — the MPCOF reference row for the CTRL-116 gain/phase read.
//!
//!   (a) INERT: rows, the 7-float tracking sink and the per-episode output are bit-identical with
//!       and without the trace — figure-8 and hold, cascade (MPCOF>rate) and motor-level (LQI);
//!   (b) THE SAME LAYOUT as the WNN trace: on the figure-8 the rows recompute the tracking sink
//!       exactly (ctrl101_track_trace_tests::recompute); on both tasks col 36 is the episode's
//!       not-stable verdict and the mean of col 35 its mean attitude error (the per-episode
//!       output); cols 16..19 are the cascade's held label (finite) or NaN (motor-level);
//!   (c) the guards (translation, episode range).

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::abi38_pins::{PID_ATT, PID_ATT_HZ, PID_HOVER_N, PID_LPF_HZ, PID_OUT_LIMIT_N, PID_RATE};
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl101_track_trace_tests::recompute;
use crate::ctrl86_flag_off_pins::{LAG, ROTOR_DRAG};
use crate::ref_table::{RefTable, TRACK_SINK};
use crate::ref_traj::{Fig8, RefTraj};
use crate::track_trace::{TrackTrace, TRACE_ROW};

const STEPS: usize = 1500;
const W0: usize = 400;
/// (teacher id, ctbr_outer_hold): the cascade MPCOF>rate(h10) row and the motor-level LQI row.
const MPCOF: (u8, usize) = (4, 10);
const LQI: (u8, usize) = (3, 0);

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

/// One rival call's outputs.
struct Out
{
	row: Vec<f64>,
	sink: Vec<f64>,
	/// Per episode: [mean err deg, stable 0/1] (the core's ep_out).
	per_ep: Vec<[f64; 2]>,
	trace: Vec<f64>,
}

/// The figure-8 T = 5.5 table (false ⇒ the hold task), in the scorer's `track` kwarg form.
fn table(fig8: bool, crash_m: f64) -> crate::stage1::TrackKwarg
{
	fig8.then(|| {
		let flat = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), STEPS, DT as f64, LEAD).flat();
		(flat, LEAD, false, W0, crash_m).into()
	})
}

/// score_classical_baseline_core, est-fed, on the stage-2 real-life episodes (displaced starts).
fn rival(who: (u8, usize), kw: &crate::stage1::TrackKwarg, translation: bool, trace_eps: Option<&[usize]>) -> pyo3::PyResult<Out>
{
	let (q0, w0) = ics();
	let mass = episodes(None).mass;
	let mut sink = Vec::new();
	let mut per_ep = Vec::new();
	let mut tr = trace_eps.map(|e| TrackTrace::new(0, e));
	let r = crate::dagger_train::score_classical_baseline_core(
		who.0, q0, w0, STEPS, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		translation, 0.0, vec![0.0; EPS], vec![0.0; EPS], mass, vec![0.0; EPS],
		2.0, 1.0, 0.25,
		vec![0.3, -0.2, 0.1, -0.4], vec![-0.1, 0.25, -0.3, 0.2], 1.0, 1.0, 40f64.to_radians(), 0.0,
		LAG, translation, ROTOR_DRAG, translation, who.1,
		0, (0.0, 0.0), crate::stress_opts::StressKwargs::OFF, None, (0.0, None), None,
		None, false, Some(&mut per_ep), kw, crate::track_att_ref::TrackAttRef::Led,
		kw.is_some().then_some(&mut sink), None, tr.as_mut(), None,
	)?;
	let row = vec![r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9];
	Ok(Out { row, sink, per_ep, trace: tr.map(TrackTrace::into_rows).unwrap_or_default() })
}

fn ep_rows(trace: &[f64], e: usize) -> Vec<&[f64]>
{
	trace.chunks(TRACE_ROW).filter(|r| r[1] == e as f64).collect()
}

/// The per-row columns of one traced episode (ctrl, k, t, window, setpoint, rival extras); returns Σ col 35.
fn check_rows(rows: &[&[f64]], cascade: bool, fig8: bool, what: &str) -> f64
{
	let tail_start = ((STEPS as f64) * 0.80).ceil() as usize;
	let mut sum_err = 0.0f64;
	for (i, r) in rows.iter().enumerate()
	{
		assert_eq!((r[0], r[2]), (0.0, (i + 1) as f64), "{what}: ctrl / step column");
		assert_eq!(r[3].to_bits(), ((i + 1) as f64 * DT as f64).to_bits(), "{what}: t column");
		let win = if fig8 { i + 1 > W0 } else { i >= tail_start };
		assert_eq!(r[33], win as u8 as f64, "{what}: window column");
		assert!(r[16..20].iter().all(|v| v.is_finite() == cascade), "{what}: setpoint columns (cascade {cascade})");
		assert!(r[30].is_finite() && r[31].is_finite() && r[32].is_finite(), "{what}: anchor / alt obs / z_meas");
		sum_err += r[35];
	}
	sum_err
}

/// The layout every traced rival episode must carry (both tasks): rows + the per-episode verdicts.
fn check_layout(o: &Out, eps: &[usize], cascade: bool, fig8: bool, what: &str)
{
	assert_eq!(o.trace.len() % TRACE_ROW, 0, "{what}: ragged trace");
	assert!(o.trace.chunks(TRACE_ROW).all(|r| eps.contains(&(r[1] as usize))), "{what}: an unselected episode was traced");
	for &e in eps
	{
		let rows = ep_rows(&o.trace, e);
		assert!(!rows.is_empty(), "{what}: episode {e} not traced");
		let sum_err = check_rows(&rows, cascade, fig8, &format!("{what} ep {e}"));
		let [err_deg, stable] = o.per_ep[e];
		let mean = (sum_err / rows.len() as f64).to_degrees();
		assert!((mean - err_deg).abs() <= 1e-12 * err_deg.abs().max(1.0), "{what} ep {e}: mean col 35 {mean} != per-episode err {err_deg}");
		assert!(rows.iter().all(|r| r[36] == 1.0 - stable), "{what} ep {e}: col 36 != the not-stable verdict");
		if !fig8
		{
			assert!(rows.iter().all(|r| r[34] == r[36]), "{what} ep {e}: HOLD col 34 != the verdict");
		}
	}
}

/// Figure-8 only: the rows recompute the 7-float sink bit for bit; returns the traced crashes.
fn check_sink(o: &Out, eps: &[usize], what: &str) -> usize
{
	let mut crashes = 0;
	for &e in eps
	{
		let want = &o.sink[e * TRACK_SINK..(e + 1) * TRACK_SINK];
		let got = recompute(&ep_rows(&o.trace, e), STEPS);
		assert_eq!(bits(&got), bits(want), "{what} ep {e}: trace-recomputed {got:?} != sink {want:?}");
		crashes += (want[4] == 1.0) as usize;
	}
	crashes
}

/// (a) + (b) on the figure-8 (nominal + tight crash threshold) and the hold task, both rivals.
#[test]
fn rival_trace_is_inert_and_keeps_the_layout()
{
	let eps = [0usize, 1, 3];
	let mut crashes = 0;
	for (who, cascade) in [(MPCOF, true), (LQI, false)]
	{
		for (fig8, crash_m) in [(true, 1.0), (true, 0.08), (false, 1.0)]
		{
			let what = format!("teacher {} fig8 {fig8} crash_m {crash_m}", who.0);
			let kw = table(fig8, crash_m);
			let off = rival(who, &kw, true, None).expect("rival scores");
			let on = rival(who, &kw, true, Some(&eps)).expect("rival scores");
			assert!(off.trace.is_empty());
			assert_eq!(bits(&on.row), bits(&off.row), "{what}: the trace moved the row");
			assert_eq!(bits(&on.sink), bits(&off.sink), "{what}: the trace moved the tracking sink");
			let pe = |o: &Out| o.per_ep.iter().flatten().map(|x| x.to_bits()).collect::<Vec<u64>>();
			assert_eq!(pe(&on), pe(&off), "{what}: the trace moved the per-episode output");
			check_layout(&on, &eps, cascade, fig8, &what);
			if fig8
			{
				crashes += check_sink(&on, &eps, &what);
			}
		}
	}
	assert!(crashes > 0, "vacuous: no traced rival episode crashed, the crash-step recompute was not exercised");
}

/// (c) the guards: a trace needs the translation plant and in-range, unique episodes — the
/// rule (require_rival; the message needs no interpreter) and the scorer refusing on it.
#[test]
fn rival_trace_guards()
{
	let s = "site";
	let t = |eps: &[usize]| TrackTrace::new(0, eps);
	assert!(TrackTrace::require_rival(false, None, EPS, s).is_ok(), "no trace, no rule");
	assert!(TrackTrace::require_rival(true, Some(&t(&[0, 3])), EPS, s).is_ok());
	assert!(TrackTrace::require_rival(false, Some(&t(&[0])), EPS, s).is_err_and(|e| e.contains("needs translation")));
	assert!(TrackTrace::require_rival(true, Some(&t(&[EPS])), EPS, s).is_err_and(|e| e.contains(">= num_episodes")));
	assert!(TrackTrace::require_rival(true, Some(&t(&[1, 1])), EPS, s).is_err_and(|e| e.contains("twice")));
	assert!(TrackTrace::require_rival(true, Some(&t(&[])), EPS, s).is_err());
	let hold = table(false, 1.0);
	assert!(rival(MPCOF, &hold, false, Some(&[0])).is_err(), "the scorer refuses a trace off translation");
	assert!(rival(MPCOF, &hold, true, Some(&[EPS])).is_err(), "the scorer refuses an out-of-range episode");
}
