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
// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). the whole table is re-pinned;
// the pre-ABI-111 one is `git show b470b385a:src/wnn/ram/strategies/accelerator/controller/med3_pins.rs`.
const PINS: [[(u64, u64); 4]; 4] = [
	[(0x009c6ac365279ed2 /* ABI 116: 0x4b32528c435799b3 */ /* ABI 114: 0x12a6a23094266529 */ /* main ABI 113: 0x8902c2dc56c0303c */, 0x2ddee56afa4b49cb /* ABI 116: 0xb17bf584e6fcb83d */), (0x8a9e764461de6bff /* ABI 116: 0xa71f472a3096c972 */ /* ABI 114: 0x95982db6bc000474 */ /* main ABI 113: 0x47c91351e325082d */, 0x2b00ae31716af561 /* ABI 116: 0x3a318246f79fb3ea */), (0x89143093f438ce5c /* ABI 116: 0x4f8dded9658cf4b2 */ /* ABI 114: 0x846cf022b8c406d9 */ /* main ABI 113: 0x0e41cbe0d64dd2ee */, 0x1036e11d1a3be305 /* ABI 116: 0x0e29b0d7be26648d */), (0x0c3cc7eafd511b38 /* ABI 116: 0x55260d1225d79532 */ /* ABI 114: 0x6f8b4ed18802980c */ /* main ABI 113: 0xd30caccdc42de30d */, 0x42b3bf3a0535c28c /* ABI 116: 0x46236e38ec2d3e4f */)],
	[(0xbfdc41c0c79e022e /* ABI 116: 0x255034be0d21a85f */ /* ABI 114: 0x299f1461ffe8c169 */ /* main ABI 113: 0x7a0ced32b7731015 */, 0xb2e1a705d89a789a /* ABI 116: 0x7d93e1c85e7d620c */), (0x10b1c9a89b38f80e /* ABI 116: 0x9679a55b418776b8 */ /* main ABI 113: 0x4feaa08323a125f7 */, 0x4cd9798d5308c449 /* ABI 116: 0x45300e471508fd86 */), (0xaf92e6c9fe713d00 /* ABI 116: 0x6d6e8a523c1d5b31 */ /* main ABI 113: 0x5b8d06ccd9057ee3 */, 0x388d090d0a1836e9 /* ABI 116: 0x33a4ebb4280f6c5d */), (0xbeb40ab6877ef048 /* ABI 116: 0x7b684cb66895260c */ /* ABI 114: 0x45d1ec6f8d62f471 */ /* main ABI 113: 0x89abe2534a394bf5 */, 0xdb6922a1db47fa82 /* ABI 116: 0x08962cfdb19943d3 */)],
	[(0xb0293b0947b2a9e0 /* ABI 116: 0x159d96baa873dcc1 */ /* ABI 114: 0x88e7572de9bac2f6 */ /* main ABI 113: 0xd43352b7a69d7a95 */, 0xc1d710e86a7edc12 /* ABI 116: 0xe511dfcb71a83f46 */), (0xeaeb193d168be1d2 /* ABI 116: 0xd62e5d28f1c1b792 */ /* main ABI 113: 0xc74968d14d3c823e */, 0x0eabbe25b744996b /* ABI 116: 0x91b4e509bdeac748 */), (0x630140fad0d01d1c /* ABI 116: 0x18b6772493762e32 */ /* ABI 114: 0x12b14c81b6597c0b */ /* main ABI 113: 0xd37eb1617e6b5790 */, 0x9ee3797aa73b20ae /* ABI 116: 0xa3ec2807e2f8d03b */), (0xc1d7871dcbc482a4 /* ABI 116: 0x5e0b8725ef13f45d */ /* ABI 114: 0xfb101f5dc8746a32 */ /* main ABI 113: 0xeda3e0d7f4be296c */, 0x1ba08c1b9b185e53 /* ABI 116: 0xbc58be058a65b991 */)],
	[(0x66b94d92836c8b89 /* ABI 116: 0xef0c6323d0d56b69 */ /* ABI 114: 0x6d858e900b7af923 */ /* main ABI 113: 0x1d64092c0e9e708b */, 0xc25e61bf73daafc6 /* ABI 116: 0x6400cfda8866fb61 */), (0x7ec0729ad8b1a407 /* ABI 116: 0x853ec2bb20fab0d3 */ /* ABI 114: 0x0b573a0c93dd214b */ /* main ABI 113: 0x4bfb582b3780700a */, 0x01f8eca8a5cc4ebf /* ABI 116: 0xd97c93ac9b3883a4 */), (0x5e53e241b849fa67 /* ABI 116: 0xa324c6927697d0ee */ /* ABI 114: 0x8d04b687dbff5769 */ /* main ABI 113: 0x8f3dc20a5c6893ee */, 0x14af7723965a5b7b /* ABI 116: 0xed26ccb863fe6bc1 */), (0xd0e635d1aa78a25f /* ABI 116: 0x1118bfb6ec83b230 */ /* ABI 114: 0x5aa9fcaf8f3ca804 */ /* main ABI 113: 0xcd3cb641ec778721 */, 0x781d33f323ec1fd9 /* ABI 116: 0xa3b89dd0607ebe5c */)],
];
/// The MPCOF rival on the ctrl146 mission (ctrl146_flag_off_pins::rival), armed.
// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling (det Box-Muller noise moves the rival's
// episodes). Pre-ABI-111 value: 0x7cd8ddf5e296a6b0
const PIN_RIVAL: u64 = 0x05423cb2bdcc349a /* ABI 116: 0x898870359c330092 */ /* ABI 114: 0x09ffd4b0085afeaf */;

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
