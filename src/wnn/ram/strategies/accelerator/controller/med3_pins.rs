//! MEDxyz (ABI 94): the per-episode tracking sink gains Σe3 (the sum of the 3-D distance over the
//! window) as its 8th float. The 7 floats of ABI 93 are BIT-IDENTICAL: these pins were captured on
//! deploy-1212 052fc4587 (TRACK_SINK = 7, ABI 93) and hash, per scorer, the aggregate row(s), the
//! first 7 floats of every episode's sink and the mission record (after the sink) — on CPU and
//! Metal, on the figure-8 (shared table), two shape wires (pentagram, a per-episode zigzag) and the
//! waypoint mission, a clean pool and a crashing one, plus the MPCOF rival on the mission.
//! The 8th float is pinned against its definition separately (ref_table tests, the trace recompute,
//! the Metal trace = sink check and the CPU/GPU parity sweeps).

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, shared, LEAD};
use crate::ctrl101_track_trace_tests::trained_student;
use crate::ctrl86_flag_off_pins::LAG;
use crate::ref_mission::MissionPlan;
use crate::ref_shape_spec::ShapeSpec;
use crate::ref_table::TRACK_SINK;
use crate::ref_traj::{Fig8, RefTraj};
use crate::stage1::Stage1Cfg;
use crate::track_arg::TrackArg;

/// The ABI-93 tracking floats per episode (the prefix that must not move).
const BASE7: usize = 7;

fn fnv(h: &mut u64, x: u64)
{
	for b in x.to_le_bytes()
	{
		*h ^= b as u64;
		*h = h.wrapping_mul(0x100_0000_01b3);
	}
}

fn hash(parts: &[&[f64]]) -> u64
{
	let mut h = 0xcbf2_9ce4_8422_2325u64;
	for p in parts
	{
		fnv(&mut h, p.len() as u64);
		for x in p.iter()
		{
			fnv(&mut h, x.to_bits());
		}
	}
	h
}

#[derive(Clone)]
enum Case
{
	Fig8,
	Shape(ShapeSpec),
}

impl Case
{
	fn name(&self) -> String
	{
		match self
		{
			Case::Fig8 => "fig8".into(),
			Case::Shape(s) => format!("{s:?}").chars().take(24).collect(),
		}
	}

	fn steps(&self) -> usize
	{
		match self
		{
			Case::Fig8 => 1500,
			Case::Shape(s) => crate::track_pyapi::shape_steps(s, 1.0, DT as f64).unwrap().0,
		}
	}

	/// Floats of the mission record after the sink (0 without a mission).
	fn tail(&self) -> usize
	{
		match self
		{
			Case::Shape(ShapeSpec::Waypoints(p)) => p.wps.len() * (p.radii.len() + 2),
			_ => 0,
		}
	}

	fn stage1(&self, crash_m: f64) -> Stage1Cfg
	{
		match self
		{
			Case::Fig8 =>
			{
				let mut r = shared(RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), 1500);
				r.crash_m = crash_m;
				episodes(Some(r))
			}
			Case::Shape(spec) =>
			{
				let (steps, w0) = crate::track_pyapi::shape_steps(spec, 1.0, DT as f64).unwrap();
				let lead_s = LEAD as f64 * DT as f64;
				let wire = crate::shape_wire::ShapeWire { dt: DT as f64, ramp_s: 1.0, lead_s, tail_s: 0.0, spec: spec.clone() }.to_floats();
				let kw = Some(TrackArg { table: Vec::new(), lead: LEAD, per_episode: false, w0, crash_m, shape: Some(wire) });
				episodes(crate::stage1::scorer_track(&kw, EPS, steps, "med3 pin").unwrap())
			}
		}
	}
}

fn cases() -> Vec<Case>
{
	let plan = MissionPlan { slot_s: 0.5, transfer_s: 0.2, dwell_s: 0.05, radii: vec![0.15, 0.3, 0.5, 1.0], wps: vec![[0.0, 0.0], [0.15, 0.0], [0.15, 0.1], [0.0, 0.0]] };
	vec![
		Case::Fig8,
		Case::Shape(ShapeSpec::Pentagram { speed: 2.0, radius: crate::ref_shape_spec::PENTAGRAM_RADIUS_M, laps: 0.2 }),
		Case::Shape(ShapeSpec::Zigzag { seed: 7, duration_s: 0.8 }),
		Case::Shape(ShapeSpec::Waypoints(plan)),
	]
}

/// (controller, D7 bar, seed): the tracking student (1 m bar, a crashing 0.5 m bar, a clean 3 m bar) and the
/// hold-trained T0 control.
fn pool() -> Vec<(WnnController, f64, u64)>
{
	let (t0, _) = crate::ctrl86_flag_off_pins::trained_on(&crate::ctrl86_flag_off_pins::l2b_cfg(4, crate::ctrl86_flag_off_pins::Spelling::Legacy));
	let tr = trained_student();
	vec![(tr.clone(), 1.0, 777), (tr.clone(), 0.5, 778), (t0, 1.0, 779), (tr, 3.0, 780)]
}

fn cpu(c: &WnnController, s1: &Stage1Cfg, steps: usize, seed: u64) -> (Vec<f64>, Vec<f64>)
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = Vec::new();
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, steps, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, seed,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None,
		Some(&mut sink), None, None,
	);
	(row.to_vec(), sink)
}

fn gpu(c: &WnnController, s1: &Stage1Cfg, steps: usize, seed: u64) -> (Vec<f64>, Vec<Vec<f64>>)
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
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
		.score_with_episodes(&[c], &q0, &w0, EPS, steps, sim, KD, LAG, [0.0; 3], Some(d), None, None, None, Some(s1))
		.expect("gpu score");
	(rows.swap_remove(0), eps)
}

/// CPU: hash(row, every episode's first 7 sink floats, every mission record).
fn cpu_hash(row: &[f64], sink: &[f64], tail: usize) -> u64
{
	let w = TRACK_SINK + tail;
	assert_eq!(sink.len(), EPS * w);
	let base: Vec<f64> = sink.chunks(w).flat_map(|e| e[..BASE7].to_vec()).collect();
	let rec: Vec<f64> = sink.chunks(w).flat_map(|e| e[TRACK_SINK..].to_vec()).collect();
	hash(&[row, &base, &rec])
}

/// Metal: hash(row, every episode row before its sink, the first 7 sink floats, the mission record).
fn gpu_hash(row: &[f64], eps: &[Vec<f64>], tail: usize) -> u64
{
	let w = TRACK_SINK + tail;
	let pre: Vec<f64> = eps.iter().flat_map(|r| r[..r.len() - w].to_vec()).collect();
	let base: Vec<f64> = eps.iter().flat_map(|r| r[r.len() - w..r.len() - w + BASE7].to_vec()).collect();
	let rec: Vec<f64> = eps.iter().flat_map(|r| r[r.len() - tail..].to_vec()).collect();
	hash(&[row, &pre, &base, &rec])
}

/// Captured on 052fc4587 (ABI 93) with this file's hashing: [case][pool member] = (cpu, metal).
const PINS: [[(u64, u64); 4]; 4] = [
	[(0xfb8b4023ae5eefea, 0x90ced4dfd7655db4), (0x4172b518dcac0492, 0xdac2a18b7c1a4387), (0xea7635358e368f69, 0x134304ad3bf7e7c0), (0xa94ea650a1ebd56f, 0x461a1ff13988525d)],
	[(0xdaf9cef3fd919c31, 0xb5a0482789ad3e04), (0x08535a89369e9762, 0xc19cb0db89cf4486), (0x95ce389a325b98b2, 0x1f274ba3410fb820), (0xcff7300eae2d5622, 0x1c327370221232f8)],
	[(0xcdf948f1bfe94842, 0x13b2018c23b4e30a), (0x7f4544dfc4d2cad4, 0xd03f492f154bfc09), (0xd22266308f92dd14, 0x46e692e77d740fed), (0x03bb4b7fd7fb1856, 0xe569de52004650da)],
	[(0x85248ea12441b378, 0xfb930f1b9e212ae9), (0x34dbeccbf3fd101e, 0x179d6993ebc8d9ba), (0xc411f36bab0a06a6, 0x18644450fda87d0c), (0x9f4d878bcc9ed038, 0x5852c35aea102d96)],
];
/// The MPCOF rival on the ctrl146 mission (ctrl146_flag_off_pins::rival), armed.
const PIN_RIVAL: u64 = 0x7cd8ddf5e296a6b0;

fn gpu_ok() -> bool
{
	std::env::var("WNN_SKIP_GPU_TESTS").is_err() && ram_core::mtl::Device::system_default().is_some()
}

#[test]
fn med3_abi93_tracking_floats_rows_and_records_are_pinned()
{
	let pool = pool();
	let mut got = Vec::new();
	for (ci, case) in cases().iter().enumerate()
	{
		let steps = case.steps();
		for (pi, (c, crash_m, seed)) in pool.iter().enumerate()
		{
			let s1 = case.stage1(*crash_m);
			let (row, sink) = cpu(c, &s1, steps, *seed);
			let hc = cpu_hash(&row, &sink, case.tail());
			let hg = if gpu_ok()
			{
				let (grow, geps) = gpu(c, &s1, steps, *seed);
				gpu_hash(&grow, &geps, case.tail())
			}
			else
			{
				PINS[ci][pi].1
			};
			let crashed = sink.chunks(TRACK_SINK + case.tail()).filter(|e| e[4] == 1.0).count();
			eprintln!("[med3-pin] {} steps {steps} pool {pi} crashed {crashed}/{EPS}: (0x{hc:016x}, 0x{hg:016x})", case.name());
			got.push(((ci, pi), (hc, hg)));
		}
	}
	let (p, s) = crate::ctrl146_flag_off_pins::rival(&crate::ctrl146_flag_off_pins::stage1(true), true);
	let hr = cpu_hash(&p, &s, 3 * (2 + 2));
	eprintln!("[med3-pin] rival mission: 0x{hr:016x}");
	for ((ci, pi), h) in got
	{
		assert_eq!(h, PINS[ci][pi], "case {ci} pool {pi}: the ABI-93 rows / 7 tracking floats / mission record moved");
	}
	assert_eq!(hr, PIN_RIVAL, "rival: the ABI-93 row / 7 tracking floats / mission record moved");
}

/// The shader's TRK_SINK is ref_table::TRACK_SINK (the host sizes buffer 30 and reads the sink with it).
#[test]
fn med3_shader_trk_sink_is_track_sink()
{
	let src = include_str!("shaders/controller_rollout.metal");
	assert!(src.contains(&format!("constant uint TRK_SINK = {TRACK_SINK}u;")), "shader TRK_SINK != TRACK_SINK {TRACK_SINK}");
}

/// Σe3 against the other floats of the same episode: Σexy <= Σe3 (|e_xy| <= |e|), and the mean <= the RMS
/// (Σe3 / n <= sqrt(Σe3² / n)) and <= the max, up to `slack` (f32 sums on Metal). Returns 1 for an episode
/// with a window.
fn assert_sum_e3_bounds(e: &[f64], slack: f64, what: &str) -> usize
{
	let n = e[6];
	if n == 0.0
	{
		assert_eq!(e[7], 0.0, "{what}: Σe3 without a window");
		return 0;
	}
	assert!(e[2] <= e[7] * (1.0 + slack) + 1e-9, "{what}: Σexy {} > Σe3 {}", e[2], e[7]);
	assert!(e[7] / n <= (e[0] / n).sqrt() * (1.0 + slack) + 1e-9, "{what}: MEDxyz {} > RMSE3 {}", e[7] / n, (e[0] / n).sqrt());
	assert!(e[7] / n <= e[3] * (1.0 + slack) + 1e-9, "{what}: MEDxyz {} > max e3 {}", e[7] / n, e[3]);
	1
}

/// CPU/GPU parity of the new float on every case (figure-8, pentagram, per-episode zigzag, mission), the
/// whole pool: where the two flights agree on the crash flag and the window count (the ctrl101 parity
/// policy), Σe3 agrees to the f32 flight tolerance; the CPU and Metal Σe3 each satisfy the bounds.
#[test]
fn cpu_fallback_matches_gpu_med3()
{
	if !gpu_ok()
	{
		return;
	}
	let pool = pool();
	let (mut compared, mut windows) = (0usize, 0usize);
	for case in cases()
	{
		let (steps, tail) = (case.steps(), case.tail());
		for (pi, (c, crash_m, seed)) in pool.iter().enumerate()
		{
			let s1 = case.stage1(*crash_m);
			let (_, cs) = cpu(c, &s1, steps, *seed);
			let (_, ge) = gpu(c, &s1, steps, *seed);
			for (ep, (ce, gr)) in cs.chunks(TRACK_SINK + tail).zip(&ge).enumerate()
			{
				let g = &gr[gr.len() - TRACK_SINK - tail..gr.len() - tail];
				let what = format!("{} pool {pi} ep {ep}", case.name());
				windows += assert_sum_e3_bounds(&ce[..TRACK_SINK], 0.0, &format!("{what} cpu"));
				assert_sum_e3_bounds(g, 1e-4, &format!("{what} gpu"));
				if (ce[4], ce[6]) == (g[4], g[6]) && ce[6] > 0.0
				{
					let tol = 1e-4f64.max(ce[7].abs() * 5e-2);
					assert!((g[7] - ce[7]).abs() <= tol, "{what}: Σe3 gpu {} cpu {} tol {tol}", g[7], ce[7]);
					compared += 1;
				}
			}
		}
	}
	eprintln!("[med3-parity] Σe3 compared on {compared} episodes ({windows} CPU episodes with a window)");
	assert!(compared >= 16, "vacuous: only {compared} episodes compared");
}
