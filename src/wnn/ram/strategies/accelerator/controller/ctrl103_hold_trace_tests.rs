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
//!   (d) the guard now needs translation, not track.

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
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None, None, trace.as_mut(),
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

fn recompute_ep(rows: &[&[f64]], steps: usize) -> EpRecompute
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
		assert_eq!(r[33], ((r[2] as usize - 1) >= tail_start) as u8 as f64, "window column at k {}", r[2]);
		if r[33] == 1.0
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
		let e = recompute_ep(&ep_rows, steps);
		assert!(ep_rows.iter().all(|r| r[34] == (!e.stable) as u8 as f64), "{what} ep {ep}: col 34 != the not-stable verdict {}", !e.stable);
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
