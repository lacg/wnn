//! CTRL-103 (ABI 81): the opt-in per-step trace on HOLD scoring (track=None, translation on).
//!
//!   (a) FLAG-OFF: a traced hold rollout's aggregate row is the untraced row bit for bit, and
//!       the untraced row still digests to the ABI-79 pin of its combo (ctrl103_flag_off_pins);
//!   (b) RECOMPUTE: from the rows alone, every traced episode's mean err, steady, hold-window
//!       pos, whole-episode pos and stable verdict equal the scorer's — and, with every episode
//!       traced, the aggregate row's err (1), stable (2), steady (5), pos_err (13) and hold pos
//!       (17) recompute bit for bit (same operands, same summation order);
//!   (c) the hold column semantics: x_ref = y_ref = 0, z_ref = target altitude, e = ref − p,
//!       col 33 = the steady / hold window, col 34 = the episode's NOT-STABLE verdict;
//!   (d) the guard now needs translation, not track;
//!   (e) ABI 82: on the PRODUCTION all-in hold call shape (axis split + episode_errs sink, and
//!       for a `--track` run a tracking call on the zero table) col 36 carries the verdict.

use crate::abi38_pins::{ics, DT, EPS};
use crate::controller::WnnController;
use crate::ctrl103_flag_off_pins::{cfg_of, episodes_of, student_of, train, Combo, ABI79_PINS, FLAG_OFF_COMBOS, MOCAP, SCORE_STEPS};
use crate::ctrl86_flag_off_pins::{rows_digest, LAG};
use crate::stage1::Stage1Cfg;
use crate::track_trace::{TrackTrace, TRACE_ROW};

/// The TRI arm's hold combo: L3 integrator pole3 + lab mocap.
const TRI_HOLD: Combo = Combo { track: false, alt_integral: 2, sensor: Some(&MOCAP) };

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

/// rollout_one_core on the hold episodes, traced on `trace_eps` when Some: (row, trace rows).
fn run(c: &WnnController, s1: &Stage1Cfg, steps: usize, trace_eps: Option<&[usize]>) -> (Vec<f64>, Vec<f64>)
{
	assert!(s1.track.is_none(), "hold fixture armed a track");
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut trace = trace_eps.map(|e| TrackTrace::new(3, e));
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, steps, DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::KD,
		crate::abi38_pins::INERTIA, crate::abi38_pins::G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, crate::abi38_pins::ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None, None, trace.as_mut(), None,
	);
	(row.to_vec(), trace.map(|t| t.into_rows()).unwrap_or_default())
}

/// One episode's scorer values recomputed from its rows.
struct EpRecompute
{
	mean_err: f64,
	steady: f64,
	pos: f64,
	hold_pos: Option<f64>,
	stable: bool,
}

fn recompute_ep(rows: &[&[f64]], steps: usize, hold: bool) -> EpRecompute
{
	let tail_start = ((steps as f64) * 0.80).ceil() as usize;
	let (mut sum, mut tail_sum, mut tail_cnt, mut pos_sum, mut tail_pos) = (0.0f64, 0.0f64, 0usize, 0.0f64, 0.0f64);
	for r in rows
	{
		let err = r[35];
		// The scorer's pos3d operands: hx, hy are f32 (e_x = −hx exactly), ae the f64 of an f32.
		let (hx, hy, ae) = (-(r[13] as f32), -(r[14] as f32), r[15]);
		let pos3d = ((hx * hx + hy * hy) as f64 + ae * ae).sqrt();
		sum += err;
		pos_sum += pos3d;
		let in_tail = (r[2] as usize - 1) >= tail_start;
		if hold
		{
			assert_eq!(r[33], in_tail as u8 as f64, "window column at k {}", r[2]);
		}
		if in_tail
		{
			tail_sum += err;
			tail_pos += pos3d;
			tail_cnt += 1;
		}
	}
	let n = rows.len();
	let diverged = n < steps;
	let mean_err = sum / n.max(1) as f64;
	EpRecompute {
		mean_err,
		steady: if tail_cnt > 0 { tail_sum / tail_cnt as f64 } else { mean_err },
		pos: pos_sum / n as f64,
		hold_pos: (tail_cnt > 0).then(|| tail_pos / tail_cnt as f64),
		stable: !diverged && mean_err <= 5.0_f64.to_radians(),
	}
}

/// Check every traced episode's columns + recompute the aggregate row; returns (stable, fails).
fn check(row: &[f64], rows: &[f64], s1: &Stage1Cfg, steps: usize, what: &str) -> (usize, usize)
{
	assert_eq!(rows.len() % TRACE_ROW, 0, "{what}: ragged trace");
	let (mut s_err, mut s_steady, mut s_pos, mut s_hold, mut hold_eps, mut n_stable) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize, 0usize);
	for ep in 0..EPS
	{
		let ep_rows: Vec<&[f64]> = rows.chunks(TRACE_ROW).filter(|r| r[1] == ep as f64).collect();
		assert!(!ep_rows.is_empty(), "{what}: episode {ep} not traced");
		for (i, r) in ep_rows.iter().enumerate()
		{
			assert_eq!((r[0], r[2]), (3.0, (i + 1) as f64), "{what} ep {ep}: ctrl / step column");
			// Hold reference: the origin at the target altitude; e = ref − p.
			assert_eq!((r[10], r[11], r[12]), (0.0, 0.0, s1.target_altitude as f64), "{what} ep {ep}: hold reference");
			assert_eq!((r[13].to_bits(), r[14].to_bits()), ((-r[4]).to_bits(), (-r[5]).to_bits()), "{what} ep {ep}: e_xy != −p_xy");
			assert_eq!(r[15].to_bits(), ((s1.target_altitude - r[6] as f32) as f64).to_bits(), "{what} ep {ep}: e_z != z_ref − z");
			assert!(r[35].is_finite(), "{what} ep {ep}: att_err column");
		}
		let e = recompute_ep(&ep_rows, steps, true);
		assert!(ep_rows.iter().all(|r| r[34] == (!e.stable) as u8 as f64 && r[36] == r[34]), "{what} ep {ep}: cols 34 / 36 != the not-stable verdict {}", !e.stable);
		s_err += e.mean_err;
		s_steady += e.steady;
		s_pos += e.pos;
		if let Some(h) = e.hold_pos
		{
			s_hold += h;
			hold_eps += 1;
		}
		n_stable += e.stable as usize;
		eprintln!("[hold-trace] {what} ep {ep}: rows {} err {:.3}° steady {:.3}° stable {}", ep_rows.len(), e.mean_err.to_degrees(), e.steady.to_degrees(), e.stable);
	}
	let n = EPS as f64;
	let want = [(1, s_err / n), (2, n_stable as f64 / n), (5, s_steady / n), (13, s_pos / n), (17, crate::cpu_score::hold_mean(s_hold, hold_eps))];
	for (col, v) in want
	{
		assert_eq!(v.to_bits(), row[col].to_bits(), "{what}: aggregate row[{col}] {} != trace-recomputed {v}", row[col]);
	}
	(n_stable, EPS - n_stable)
}

/// (a) + (b) + (c) on the TRI hold combo (trained, and untrained ⇒ fails), and on the
/// ABI-79-pinned hold combo (pole3, no sensor) — whose untraced AND traced rows must still
/// digest to the ABI-79 pin.
#[test]
fn hold_trace_is_inert_and_recomputes_the_scorer()
{
	let (mut stable, mut fails) = (0, 0);
	let all: Vec<usize> = (0..EPS).collect();
	let pinned = FLAG_OFF_COMBOS.iter().position(|c| !c.track && c.alt_integral == 2 && c.sensor.is_none()).unwrap();
	for (combo, pin) in [(TRI_HOLD, None), (FLAG_OFF_COMBOS[pinned], Some(ABI79_PINS[pinned][3]))]
	{
		let cfg = cfg_of(combo);
		let student = student_of(combo);
		let (trained, _) = train(&cfg, &student);
		let s1 = episodes_of(combo, &cfg);
		for (who, c, steps) in [("trained", &trained, SCORE_STEPS), ("untrained", &student, 1500)]
		{
			let what = format!("{combo:?} {who}");
			let (row_off, none) = run(c, &s1, steps, None);
			assert!(none.is_empty());
			let (row_on, rows) = run(c, &s1, steps, Some(&all));
			assert_eq!(bits(&row_on), bits(&row_off), "{what}: the trace moved the aggregate row");
			if let (Some(p), "trained") = (pin, who)
			{
				assert_eq!(rows_digest(&row_off), p, "{what}: untraced hold row drifted from the ABI-79 pin");
			}
			let (s, f) = check(&row_on, &rows, &s1, steps, &what);
			stable += s;
			fails += f;
			// A partial selection traces exactly those episodes, with the same rows.
			let (row_part, part) = run(c, &s1, steps, Some(&[2, 0]));
			assert_eq!(bits(&row_part), bits(&row_off), "{what}: partial trace moved the row");
			let sel: Vec<f64> = rows.chunks(TRACE_ROW).filter(|r| r[1] == 0.0 || r[1] == 2.0).flatten().copied().collect();
			assert_eq!(bits(&part), bits(&sel), "{what}: partial trace rows differ from the full trace's");
		}
	}
	assert!(stable > 0 && fails > 0, "vacuous: stable {stable} / fails {fails} — both verdicts must be exercised");
}

/// (d) the guard: a trace needs translation (not track).
#[test]
fn hold_trace_guard_needs_translation_not_track()
{
	let s = "site";
	assert!(TrackTrace::require_pair(true, true, true, s).is_ok());
	assert!(TrackTrace::require_pair(false, true, true, s).is_err_and(|e| e.contains("needs translation")));
	assert!(TrackTrace::require_pair(false, false, false, s).is_ok());
	assert!(TrackTrace::require_pair(true, true, false, s).is_err());
}

/// The production all-in hold call's ICs: abi38's episodes with ep 1 started at a 70° tilt
/// (mean err > 5°) and ep 2 spinning at 49 rad/s on every axis — under the bound at step 0, but
/// the yaw spin precesses the 69 rad/s roll-pitch vector so a component crosses 50 rad/s within
/// a few steps: sim.is_unstable, a short DIVERGED episode. Both NOT-STABLE causes occur.
fn prod_ics() -> (Vec<f32>, Vec<f32>)
{
	let (mut q0, mut w0) = ics();
	let h = 70f32.to_radians() / 2.0;
	q0[4..8].copy_from_slice(&[h.cos(), h.sin(), 0.0, 0.0]);
	w0[6..9].copy_from_slice(&[49.0, 49.0, 49.0]);
	(q0, w0)
}

/// rollout_one_core in long_score's call shape (score_controllers_cpu with axis_out,
/// episode_errs=True, tail_diverged_err_deg=1e6), traced on every episode when `traced`:
/// (row, the episode_errs tail [n, e_1..e_n], trace rows).
fn run_prod(c: &WnnController, s1: &Stage1Cfg, steps: usize, traced: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
	let (q0, w0) = prod_ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let all: Vec<usize> = (0..EPS).collect();
	let mut acc = crate::axis_split::AxisAcc::default();
	let mut tail = crate::episode_tail::EpisodeErrSink::new(1e6);
	let mut trace = traced.then(|| TrackTrace::new(0, &all));
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, steps, DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::KD,
		crate::abi38_pins::INERTIA, crate::abi38_pins::G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, crate::abi38_pins::ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), Some(&mut acc), Some(&mut tail), None, trace.as_mut(), None,
	);
	(row.to_vec(), tail.row_tail(), trace.map(|t| t.into_rows()).unwrap_or_default())
}

/// (e) ABI 82 (the ABI-81 col-34 bug): on the PRODUCTION all-in hold call — long_score's shape,
/// and for a `--track` run a TRACKING call on the ZERO table (track_scorer_kwargs' report pool:
/// w0 = 0, crash_m = 1 m), where ABI 81 never backfilled the verdict — col 36 is the scorer's
/// NOT-STABLE verdict on every row of every episode (col 34 too on hold), it agrees with the
/// episode_errs sink (diverged ⇔ the 1e6 cap; else mean err > 5°), Σ over episodes == (1 −
/// stable)·n, and the trace moves neither the row nor the sink. Both causes must occur.
#[test]
fn prod_hold_call_shape_trace_carries_the_stable_verdict()
{
	let (mut diverged, mut over5, mut stable) = (0, 0, 0);
	for track in [true, false]
	{
		// pole3 without the sensor: its trained student flies ep 0 STABLE (the verdict's other side).
		let combo = Combo { track, alt_integral: 2, sensor: None };
		let cfg = cfg_of(combo);
		let (trained, _) = train(&cfg, &student_of(combo));
		let mut s1 = episodes_of(combo, &cfg);
		if track
		{
			s1.track = Some(crate::ctrl101_phase_a_tests::shared(crate::ref_traj::RefTraj::Hold, SCORE_STEPS));
		}
		let what = format!("track {track}");
		let (row_off, tail_off, none) = run_prod(&trained, &s1, SCORE_STEPS, false);
		assert!(none.is_empty());
		let (row, tail, rows) = run_prod(&trained, &s1, SCORE_STEPS, true);
		assert_eq!(bits(&row), bits(&row_off), "{what}: the trace moved the aggregate row");
		assert_eq!(bits(&tail), bits(&tail_off), "{what}: the trace moved the episode_errs sink");
		assert_eq!(rows.len() % TRACE_ROW, 0, "{what}: ragged trace");
		assert_eq!(tail[0], EPS as f64, "{what}: episode_errs sink length");
		let mut verdicts = 0.0f64;
		for ep in 0..EPS
		{
			let ep_rows: Vec<&[f64]> = rows.chunks(TRACE_ROW).filter(|r| r[1] == ep as f64).collect();
			assert!(!ep_rows.is_empty(), "{what}: episode {ep} not traced");
			let e = recompute_ep(&ep_rows, SCORE_STEPS, !track);
			let (div, v) = (ep_rows.len() < SCORE_STEPS, tail[1 + ep]);
			// The scorer's own per-episode verdict, from the episode_errs sink.
			let sink_not_stable = v == 1e6 || v > 5.0;
			assert_eq!(div, v == 1e6, "{what} ep {ep}: short rows vs the sink's diverged cap");
			assert_eq!(!e.stable, sink_not_stable, "{what} ep {ep}: trace recompute vs the sink's verdict (sink {v})");
			assert!(ep_rows.iter().all(|r| r[36] == sink_not_stable as u8 as f64), "{what} ep {ep}: col 36 != the not-stable verdict {sink_not_stable}");
			if !track
			{
				assert!(ep_rows.iter().all(|r| r[34] == r[36]), "{what} ep {ep}: hold col 34 != col 36");
			}
			verdicts += ep_rows[0][36];
			diverged += div as usize;
			over5 += (!div && sink_not_stable) as usize;
			stable += e.stable as usize;
			eprintln!("[prod-trace] {what} ep {ep}: rows {} sink {v:.3} not-stable {sink_not_stable} col-34 crash {}", ep_rows.len(), ep_rows.iter().any(|r| r[34] == 1.0));
		}
		assert_eq!(verdicts, (1.0 - row[2]) * EPS as f64, "{what}: Σ col 36 != (1 − stable)·n");
	}
	assert!(diverged > 0 && over5 > 0 && stable > 0, "vacuous: diverged {diverged} / mean>5° {over5} / stable {stable}");
}
