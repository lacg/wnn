//! CTRL-146 (ABI 90): the waypoint-mission record on Metal (FC_MISSION(14)).
//!
//! The kernel traces, per flown sample its tracking sink accepted, the sink's own f32 operands
//! [hx, hy, ae] (and an end marker at the sample that ended the episode); the host replays them
//! through the CPU's MissionRecord (replay_trace). So the record is ONE implementation:
//!
//!   (a) EXACT, host half: the CPU flight's own operands (the CPU trace, cols 13..15) replayed by
//!       replay_trace == the CPU scorer's mission record, bit for bit — crash mid-mission included;
//!   (b) EXACT, kernel half: the Metal trace IS the 7-float sink's sample stream — the window count
//!       n_W and the crash step recompute exactly from it, the sums to f32 reduction noise — and
//!       each Metal row's mission record == replay_trace of its trace, bit for bit;
//!   (c) MEASUREMENT ONLY on Metal: arming the mission (the shape wire) vs the SAME table as the
//!       ABI-89 5-tuple moves neither the rows nor the 7 tracking floats (bit-identical);
//!   (d) CPU vs Metal end to end: the two scorers fly different f32 flights (CTRL-54: fast-math,
//!       Metal transcendentals — not bit-identical), so the records agree to the flight's own
//!       parity: settled / not-settled per waypoint × radius, settle times and path errors bounded.

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl101_track_trace_tests::trained_student;
use crate::ctrl86_flag_off_pins::LAG;
use crate::mission_record::{MIS_END_BITS, MIS_TRACE};
use crate::ref_mission::MissionPlan;
use crate::ref_shape_spec::ShapeSpec;
use crate::ref_table::TRACK_SINK;
use crate::stage1::Stage1Cfg;
use crate::track_arg::TrackArg;
use crate::track_trace::{TrackTrace, TRACE_ROW};

/// Every radius the prereg reads (0.15 m = Eduardo & Caarls 2022, then 0.3 / 0.5 / 1 m), four
/// waypoints with short slots so a debug-build rollout stays fast.
fn plan() -> MissionPlan
{
	MissionPlan {
		slot_s: 0.5,
		transfer_s: 0.2,
		dwell_s: 0.05,
		radii: vec![0.15, 0.3, 0.5, 1.0],
		wps: vec![[0.0, 0.0], [0.15, 0.0], [0.15, 0.1], [0.0, 0.0]],
	}
}

const STEPS: usize = 2000;
/// Floats per episode of the mission record: 4 waypoints × (4 radii + path mean + path max).
const WIDTH: usize = 4 * (4 + 2);

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

fn gpu_ok() -> bool
{
	std::env::var("WNN_SKIP_GPU_TESTS").is_err() && ram_core::mtl::Device::system_default().is_some()
}

/// The flown pool: the tracking student (poor: lost-track late in every episode) and the hold-trained
/// T0 control (settles several waypoints, loses track mid-mission), each on the 1 m D7 bar and a
/// 0.5 m one (crashes at the first sample and mid-mission), on their own seeds.
fn pool() -> Vec<(WnnController, f64, u64)>
{
	let (t0, _) = crate::ctrl86_flag_off_pins::trained_on(&crate::ctrl86_flag_off_pins::l2b_cfg(4, crate::ctrl86_flag_off_pins::Spelling::Legacy));
	let tr = trained_student();
	vec![(tr.clone(), 1.0, 777), (tr, 0.5, 778), (t0.clone(), 1.0, 779), (t0.clone(), 1.0, 780), (t0, 0.5, 781)]
}

/// The mission reference with D7 threshold `crash_m`: armed = the shape wire; off = the SAME table
/// as the ABI-89 5-tuple (no record).
fn mission_arg(armed: bool, crash_m: f64) -> TrackArg
{
	let spec = ShapeSpec::Waypoints(plan());
	let (steps, w0) = crate::track_pyapi::shape_steps(&spec, 1.0, DT as f64).unwrap();
	assert_eq!((steps, w0), (STEPS, 0));
	if armed
	{
		let lead_s = LEAD as f64 * DT as f64;
		let wire = crate::shape_wire::ShapeWire { dt: DT as f64, ramp_s: 1.0, lead_s, tail_s: 0.0, spec }.to_floats();
		return TrackArg { table: Vec::new(), lead: LEAD, per_episode: false, w0, crash_m, shape: Some(wire) };
	}
	let (table, per_episode) = crate::track_pyapi::shape_tables(&spec, EPS, STEPS, DT as f64, LEAD, 1.0, 0).unwrap();
	(table, LEAD, per_episode, w0, crash_m).into()
}

fn stage1(armed: bool, crash_m: f64) -> Stage1Cfg
{
	let kw = Some(mission_arg(armed, crash_m));
	episodes(crate::stage1::scorer_track(&kw, EPS, STEPS, "ctrl146 metal").unwrap())
}

/// The CPU scorer (rollout_one_core) with the sink and every episode traced: (row, sink, trace rows).
fn cpu(c: &WnnController, s1: &Stage1Cfg, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = Vec::new();
	let all: Vec<usize> = (0..EPS).collect();
	let mut trace = TrackTrace::new(0, &all);
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, STEPS, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, seed,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None,
		Some(&mut sink), Some(&mut trace), None,
	);
	(row.to_vec(), sink, trace.into_rows())
}

/// The Metal scorer: (row, per-episode rows, raw mission traces — empty when no mission).
fn gpu(c: &WnnController, s1: &Stage1Cfg, seed: u64) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f32>>)
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
	*ev.test_mission_traces.borrow_mut() = Some(Vec::new());
	let (q0, w0) = ics();
	let d = crate::controller::Disturbance {
		tau_bias: [0.0; 3],
		gust_sigma: 0.0,
		gust_tau_c: 0.1,
		motor_asym: ASYM,
		gyro_sigma: 0.0107,
		gyro_bias_walk: 0.0,
		accel_sigma: 0.0,
		dropout_prob: 0.0,
		dropout_len_steps: 0,
		obs_delay_steps: 0,
		torque_scale_jitter: 0.2,
		seed,
	};
	let sim = (DT, ARM, KT, INERTIA, G);
	let (mut rows, eps) = ev
		.score_with_episodes(&[c], &q0, &w0, EPS, STEPS, sim, KD, LAG, [0.0; 3], Some(d), None, None, None, Some(s1))
		.expect("gpu score");
	let traces = ev.test_mission_traces.borrow_mut().take().unwrap();
	(rows.swap_remove(0), eps, traces)
}

/// The f32 trace a CPU episode's flight would leave in the kernel: the sink operands
/// [hx, hy, ae] = [−e_x, −e_y, e_z] per accepted sample, the marker at the crash sample.
fn cpu_trace(rows: &[f64], ep: usize) -> Vec<f32>
{
	let mut t = vec![0.0f32; STEPS * MIS_TRACE];
	for r in rows.chunks(TRACE_ROW).filter(|r| r[1] as usize == ep)
	{
		let k = r[2] as usize - 1;
		if r[34] == 1.0
		{
			t[k * MIS_TRACE] = f32::from_bits(MIS_END_BITS);
			return t;
		}
		// e = −(h as f64) / (ae as f64) of f32 operands: the round trip to f32 is exact.
		t[k * MIS_TRACE..(k + 1) * MIS_TRACE].copy_from_slice(&[-(r[13] as f32), -(r[14] as f32), r[15] as f32]);
	}
	let n = rows.chunks(TRACE_ROW).filter(|r| r[1] as usize == ep).count();
	if n < STEPS
	{
		t[n * MIS_TRACE] = f32::from_bits(MIS_END_BITS); // the sim went unstable: no sample past n
	}
	t
}

/// (a) The host half is the CPU record: replay_trace over the CPU flight's own operands is the CPU
/// scorer's mission record bit for bit, on a clean flight and on one that crashes mid-mission.
#[test]
fn ctrl146_replay_of_the_cpu_flight_is_the_cpu_record()
{
	let mut crashed_mid = 0usize;
	for (c, crash_m, seed) in pool()
	{
		let s1 = stage1(true, crash_m);
		let (_, sink, rows) = cpu(&c, &s1, seed);
		assert_eq!(sink.len(), EPS * (TRACK_SINK + WIDTH));
		let tr = s1.track.as_ref().unwrap();
		for (ep, e) in sink.chunks(TRACK_SINK + WIDTH).enumerate()
		{
			let rec = tr.mission_record(ep).unwrap().replay_trace(&cpu_trace(&rows, ep));
			assert_eq!(bits(&rec), bits(&e[TRACK_SINK..]), "crash_m {crash_m} ep {ep}: replay != the CPU record");
			let slot = (plan().slot_s / DT as f64).round();
			if e[4] == 1.0 && e[5] > slot && e[5] < STEPS as f64
			{
				crashed_mid += 1;
				let last = ((e[5] - 1.0) / slot).floor() as usize;
				assert!(rec[(last + 1) * 6..].chunks(6).all(|b| b.iter().all(|&x| x == -1.0)), "ep {ep}: a slot after the crash was recorded");
			}
		}
	}
	assert!(crashed_mid > 0, "vacuous: no episode crashed mid-mission");
}

/// (b) The kernel half: the Metal trace is the sink's sample stream, and each Metal row's mission
/// record is replay_trace of its own trace, bit for bit.
fn assert_trace_is_the_sink(eps: &[Vec<f64>], traces: &[Vec<f32>], w0: usize, what: &str) -> usize
{
	assert_eq!(traces.len(), eps.len(), "{what}: one trace per episode row");
	let mut crashes = 0usize;
	for (e, (row, tr)) in eps.iter().zip(traces).enumerate()
	{
		let s7 = &row[row.len() - TRACK_SINK - WIDTH..row.len() - WIDTH];
		let samples: Vec<&[f32]> = tr.chunks_exact(MIS_TRACE).take_while(|s| s[0].to_bits() != MIS_END_BITS).collect();
		let n = samples.len();
		let n_w = samples.iter().enumerate().filter(|(k, _)| k + 1 > w0).count();
		assert_eq!(s7[6], n_w as f64, "{what} ep {e}: n_W {} vs the trace's {n_w}", s7[6]);
		if s7[4] == 1.0
		{
			crashes += 1;
			let cs = s7[5] as usize;
			assert!(n == cs - 1 || n == cs, "{what} ep {e}: crash step {cs}, trace ends after {n} samples");
		}
		else
		{
			assert_eq!(n, STEPS, "{what} ep {e}: an uncrashed episode traces every step");
		}
		let (mut s3, mut sxy2, mut sxy, mut mx, mut se3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
		for s in samples.iter().skip(w0)
		{
			let (hx, hy, ae) = (s[0] as f64, s[1] as f64, s[2] as f64);
			let dxy2 = hx * hx + hy * hy;
			s3 += dxy2 + ae * ae;
			sxy2 += dxy2;
			sxy += dxy2.sqrt();
			mx = mx.max((dxy2 + ae * ae).sqrt());
			se3 += (dxy2 + ae * ae).sqrt();
		}
		for (j, want) in [(0, s3), (1, sxy2), (2, sxy), (3, mx), (7, se3)]
		{
			let tol = 1e-4f64.max(want.abs() * 2e-4); // f32 running sums over <= STEPS samples
			assert!((s7[j] - want).abs() <= tol, "{what} ep {e} sink[{j}]: gpu {} vs the trace's {want}", s7[j]);
		}
	}
	crashes
}

#[test]
fn ctrl146_metal_trace_is_the_sink_and_the_record_is_its_replay()
{
	if !gpu_ok()
	{
		return;
	}
	let mut crashes = 0usize;
	for (c, crash_m, seed) in pool()
	{
		let s1 = stage1(true, crash_m);
		let tr = s1.track.as_ref().unwrap();
		let (_, eps, traces) = gpu(&c, &s1, seed);
		crashes += assert_trace_is_the_sink(&eps, &traces, tr.w0, &format!("crash_m {crash_m}"));
		for (row, t) in eps.iter().zip(&traces)
		{
			let rec = tr.mission_record(row[1] as usize).unwrap().replay_trace(t);
			assert_eq!(bits(&rec), bits(&row[row.len() - WIDTH..]), "crash_m {crash_m} ep {}: row record != replay of its trace", row[1]);
		}
	}
	assert!(crashes > 0, "vacuous: no Metal episode crashed");
}

/// (c) Arming the mission on Metal is measurement only: rows and 7-float sinks bit-identical to the
/// same table passed as the ABI-89 5-tuple (FC_MISSION off), and the record rides after them.
#[test]
fn ctrl146_metal_mission_is_measurement_only()
{
	if !gpu_ok()
	{
		return;
	}
	for (c, crash_m, seed) in pool()
	{
		let (r0, e0, t0) = gpu(&c, &stage1(false, crash_m), seed);
		let (r1, e1, t1) = gpu(&c, &stage1(true, crash_m), seed);
		assert!(t0.is_empty() && t1.len() == EPS, "the trace is armed only by a mission");
		assert_eq!(bits(&r0), bits(&r1), "crash_m {crash_m}: the mission moved the Metal row");
		for (a, b) in e0.iter().zip(&e1)
		{
			assert_eq!(b.len(), a.len() + WIDTH);
			assert_eq!(bits(a), bits(&b[..a.len()]), "crash_m {crash_m}: the mission moved an episode row / its 7 floats");
		}
	}
}

/// (d) CPU vs Metal end to end on all four radii, a clean and a crashing pool, two seeds: the same
/// settled / not-settled verdicts, settle times and path errors within the flights' own parity.
#[test]
fn cpu_fallback_matches_gpu_mission()
{
	if !gpu_ok()
	{
		return;
	}
	let (mut settled, mut cells, mut late, mut worst_t, mut worst_path) = (0usize, 0usize, 0usize, 0.0f64, 0.0f64);
	for (c, crash_m, seed) in pool()
	{
		let s1 = stage1(true, crash_m);
		let (_, cs, _) = cpu(&c, &s1, seed);
		let (_, ge, _) = gpu(&c, &s1, seed);
		for (ep, (ce, gr)) in cs.chunks(TRACK_SINK + WIDTH).zip(&ge).enumerate()
		{
			let g = &gr[gr.len() - TRACK_SINK - WIDTH..];
			let what = format!("crash_m {crash_m} seed {seed} ep {ep}");
			assert_eq!(ce[4], g[4], "{what}: crash flag cpu {} gpu {}", ce[4], g[4]);
			if ce[4] == 1.0
			{
				assert!((ce[5] - g[5]).abs() <= 5.0, "{what}: crash step cpu {} gpu {}", ce[5], g[5]);
			}
			for (b, (cb, gb)) in ce[TRACK_SINK..].chunks(6).zip(g[TRACK_SINK..].chunks(6)).enumerate()
			{
				for k in 0..4
				{
					cells += 1;
					assert_eq!(cb[k] < 0.0, gb[k] < 0.0, "{what} WP{b} r{k}: settled cpu {} gpu {}", cb[k], gb[k]);
					if cb[k] >= 0.0
					{
						settled += 1;
						late += (cb[k] > 2.0 * DT as f64) as usize;
						worst_t = worst_t.max((cb[k] - gb[k]).abs());
						assert!((cb[k] - gb[k]).abs() <= 0.02, "{what} WP{b} r{k}: settle cpu {} gpu {}", cb[k], gb[k]);
					}
				}
				for k in 4..6
				{
					assert_eq!(cb[k] < 0.0, gb[k] < 0.0, "{what} WP{b} path[{k}]: cpu {} gpu {}", cb[k], gb[k]);
					if cb[k] >= 0.0
					{
						worst_path = worst_path.max((cb[k] - gb[k]).abs());
						assert!((cb[k] - gb[k]).abs() <= 1e-3f64.max(cb[k] * 0.05), "{what} WP{b} path[{k}]: cpu {} gpu {}", cb[k], gb[k]);
					}
				}
			}
		}
	}
	eprintln!("[ctrl146-mission-parity] settled {settled}/{cells} cells; worst |Δ settle| {worst_t:.4} s; worst |Δ path| {worst_path:.2e} m");
	assert!(settled > cells / 5 && late >= 5, "vacuous: {settled}/{cells} cells settled, {late} after the first sample");
}
