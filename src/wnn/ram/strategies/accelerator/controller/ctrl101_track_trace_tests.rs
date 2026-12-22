//! CTRL-101 (ABI 79): the opt-in per-physical-step tracking trace (track_trace.rs).
//!
//!   (a) FLAG-OFF: a traced rollout's aggregate row and 7-float sink are the untraced rollout's
//!       bit for bit (tracing reads, never feeds back), and the untraced call is the same code
//!       path the scorer ran before (track_trace = None);
//!   (b) RECOMPUTE: from a traced episode's rows alone, Σ‖e‖², Σ‖e_xy‖², Σ‖e_xy‖, max‖e‖, n_W,
//!       the crash flag and the crash step equal that episode's sink row — bit for bit (the e
//!       columns are the sink's own operands, summed in the sink's order);
//!   (c) the kwarg guards (pair, needs translation (ABI 81), episode bounds / duplicates / cap).

use crate::abi38_pins::{ics, DT, EPS};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, track_cfg, track_student, LEAD, SPEC_MIX};
use crate::ctrl86_flag_off_pins::LAG;
use crate::ref_table::{RefTable, ScorerRef, TRACK_SINK};
use crate::ref_traj::{Fig8, RefTraj};
use crate::stage1::Stage1Cfg;
use crate::track_trace::{TrackTrace, TRACE_ROW};

const STEPS: usize = 1500;
const W0: usize = 400;

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

/// A tracking student trained on the TRAIN mix (non-trivial flight: it tracks, then may crash).
pub(crate) fn trained_student() -> WnnController
{
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 400;
	let mut c = track_student(0x1079, true);
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 179, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous tracking trainer");
	c
}

/// The fig-8 T = 5.5 episodes with metric window w0 and crash threshold `crash_m`.
fn fig8_episodes(crash_m: f64) -> Stage1Cfg
{
	let flat = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), STEPS, DT as f64, LEAD).flat();
	episodes(Some(ScorerRef::from_kwargs(&flat, false, EPS, STEPS, LEAD, W0, crash_m).unwrap()))
}

/// rollout_one_core with the sink, and the trace when `trace_eps` is Some.
fn run(c: &WnnController, s1: &Stage1Cfg, trace_eps: Option<&[usize]>) -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = Vec::new();
	let mut trace = trace_eps.map(|e| TrackTrace::new(7, e));
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, STEPS, DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::KD,
		crate::abi38_pins::INERTIA, crate::abi38_pins::G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, crate::abi38_pins::ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None, Some(&mut sink), trace.as_mut(), None,
	);
	(row.to_vec(), sink, trace.map(|t| t.into_rows()).unwrap_or_default())
}

/// The sink row recomputed from one episode's trace rows, in the sink's own op order.
pub(crate) fn recompute(rows: &[&[f64]], steps: usize) -> [f64; TRACK_SINK]
{
	// CTRL-173 (ABI 115): the sink is f32 (the kernel's trk_s, ref_table.rs TrackEpisode); the trace's d columns are
	// its f32 operands widened, so the f32 recompute is exact.
	let (mut s3, mut sxy2, mut sxy, mut mx, mut n, mut se3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0usize, 0.0f32);
	let mut crash: Option<usize> = None;
	for r in rows
	{
		if r[34] == 1.0
		{
			crash.get_or_insert(r[2] as usize);
			continue;
		}
		if r[33] == 1.0
		{
			let (dx, dy, dz) = (r[13] as f32, r[14] as f32, r[15] as f32);
			let dxy2 = dx * dx + dy * dy;
			let e3 = (dxy2 + dz * dz).sqrt();
			sxy2 += dxy2;
			s3 += e3 * e3;
			sxy += dxy2.sqrt();
			mx = mx.max(e3);
			n += 1;
			se3 += e3;
		}
	}
	// A sim-instability crash ends the rows short with crashed = 0: crash step = the last k.
	if crash.is_none() && rows.len() < steps
	{
		crash = rows.last().map(|r| r[2] as usize);
	}
	[s3 as f64, sxy2 as f64, sxy as f64, mx as f64, crash.is_some() as u8 as f64, crash.map_or(-1.0, |s| s as f64), n as f64, se3 as f64]
}

fn check_recompute(rows: &[f64], sink: &[f64], eps: &[usize], what: &str) -> usize
{
	assert_eq!(rows.len() % TRACE_ROW, 0, "{what}: ragged trace");
	let mut crashed = 0;
	for &e in eps
	{
		let ep_rows: Vec<&[f64]> = rows.chunks(TRACE_ROW).filter(|r| r[1] == e as f64).collect();
		assert!(!ep_rows.is_empty(), "{what}: episode {e} not traced");
		for (i, r) in ep_rows.iter().enumerate()
		{
			assert_eq!((r[0], r[2]), (7.0, (i + 1) as f64), "{what} ep {e}: ctrl / step column");
			assert_eq!(r[3].to_bits(), ((i + 1) as f64 * DT as f64).to_bits(), "{what} ep {e}: t column");
			assert_eq!(r[33], ((i + 1) > W0) as u8 as f64, "{what} ep {e}: window column");
			assert!(r[16..20].iter().all(|v| v.is_finite()), "{what} ep {e}: the cascade's held setpoint is missing");
		}
		let want = &sink[e * TRACK_SINK..(e + 1) * TRACK_SINK];
		let got = recompute(&ep_rows, STEPS);
		assert_eq!(bits(&got), bits(want), "{what} ep {e}: trace-recomputed {got:?} != sink {want:?}");
		crashed += (want[4] == 1.0) as usize;
	}
	// Untraced episodes leave no rows.
	assert!(rows.chunks(TRACE_ROW).all(|r| eps.contains(&(r[1] as usize))), "{what}: an unselected episode was traced");
	crashed
}

/// (a) + (b): on the nominal crash threshold and on a tight one (forces D7 crashes, so the
/// crash-step recompute is exercised), the trace leaves rows + sink untouched and recomputes
/// the sink exactly.
#[test]
fn track_trace_is_inert_and_recomputes_the_sink()
{
	let c = trained_student();
	let eps = [0usize, 2, 3];
	let mut crashes = 0;
	for crash_m in [1.0, 0.08]
	{
		let s1 = fig8_episodes(crash_m);
		let (row_off, sink_off, none) = run(&c, &s1, None);
		let (row_on, sink_on, rows) = run(&c, &s1, Some(&eps));
		assert!(none.is_empty());
		assert_eq!(bits(&row_on), bits(&row_off), "crash_m {crash_m}: the trace moved the aggregate row");
		assert_eq!(bits(&sink_on), bits(&sink_off), "crash_m {crash_m}: the trace moved the 7-float sink");
		// The flag-off call is the pre-ABI-79 path: the same row as the legacy rollout_one wrapper.
		let (q0, w0) = ics();
		let mut cc = c.clone();
		let levels = cc.levels_per_motor();
		let legacy = crate::cpu_score::rollout_one(
			&mut cc, &q0, &w0, EPS, STEPS, DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::KD,
			crate::abi38_pins::INERTIA, crate::abi38_pins::G, LAG, [0.0; 3],
			true, [0.0; 3], 0.0, 0.1, crate::abi38_pins::ASYM, 0.0107, 0.0, 0.0, 777,
			0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(&s1), None, None,
		);
		assert_eq!(bits(&legacy), bits(&row_off), "crash_m {crash_m}: sink path moved the row");
		crashes += check_recompute(&rows, &sink_on, &eps, &format!("crash_m {crash_m}"));
		eprintln!("[track-trace] crash_m {crash_m}: sink {:?}", sink_on.chunks(TRACK_SINK).map(|e| (e[4], e[5])).collect::<Vec<_>>());
	}
	assert!(crashes > 0, "vacuous: no traced episode crashed, the crash-step recompute was not exercised");
}

/// (c) the kwarg guards.
#[test]
fn track_trace_kwarg_guards()
{
	let s = "site";
	assert!(TrackTrace::require_pair(true, true, true, s).is_ok());
	assert!(TrackTrace::require_pair(false, false, false, s).is_ok());
	assert!(TrackTrace::require_pair(true, true, false, s).is_err());
	assert!(TrackTrace::require_pair(true, false, true, s).is_err());
	assert!(TrackTrace::require_pair(false, true, true, s).is_err_and(|e| e.contains("needs translation")));
	assert!(TrackTrace::validate_eps(&[0, 3], 4, s).is_ok());
	assert!(TrackTrace::validate_eps(&[], 4, s).is_err());
	assert!(TrackTrace::validate_eps(&[4], 4, s).is_err());
	assert!(TrackTrace::validate_eps(&[1, 1], 4, s).is_err_and(|e| e.contains("twice")));
	let many: Vec<usize> = (0..33).collect();
	assert!(TrackTrace::validate_eps(&many, 64, s).is_err());
}
