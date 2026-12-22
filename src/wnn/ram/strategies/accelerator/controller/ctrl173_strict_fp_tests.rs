//! CTRL-173 (ABI 114): the Metal rollout flies the SAME trajectory as the CPU scorer, BIT FOR BIT.
//!
//! Every closed-loop episode of the CPU scorer (cpu_score::rollout_one_sf) and of the Metal scorer
//! (score_controllers_metal) is recorded step by step (traj_trace.rs: the post-step plant state and the
//! observed gyro) and the two traces must be IDENTICAL as bit patterns, over whole episodes, for:
//!   * hold, all-in shaped: the trained cascade student on the stage-2 real-life plant with the joint
//!     plant draw (per-episode lag spread, inertia scale, command latency), every weather channel
//!     (gyro / accel noise, gyro bias walk, gusts, torque-scale jitter, motor asymmetry, IMU latency and
//!     dropout) and the lab mocap position sensor;
//!   * tracking: the same plant and sensor flying the figure-8 reference;
//!   * the CTRL-54 fixture: trained students with the Mahony estimator on and off.
//! Before ABI 114 the kernel ran the plant fast-math (approximate divide / sqrt, FMA contraction),
//! Metal's own transcendentals and a reassociated RK4 sum, so every episode drifted from the first
//! noisy step (docs/ctrl173_gpu_strict_fp.md).

use crate::abi38_pins::{ics, ARM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::{Disturbance, WnnController};
use crate::ctrl86_flag_off_pins::{l2b_cfg, real_life_plant, stage2_with, trained_on, Spelling, LAG};
use crate::metal_controller::ControllerRolloutEvaluator;
use crate::stage1::Stage1Cfg;
use crate::traj_trace::{TrajTrace, TRAJ_FLOATS, TRAJ_NAMED};

const STEPS: usize = 2000;
const FIELDS: [&str; TRAJ_NAMED] =
	["qw", "qx", "qy", "qz", "wx", "wy", "wz", "x", "y", "z", "vx", "vy", "vz", "gyro_x", "gyro_y", "gyro_z", "cmd0", "cmd1", "cmd2", "cmd3", "acc_x", "acc_y", "acc_z", "est_w", "est_x", "est_y", "est_z"];

/// Every weather channel the scorers carry, on at once.
pub(crate) fn all_weather(seed: u64) -> Disturbance
{
	Disturbance {
		tau_bias: [2e-6, -1e-6, 5e-7],
		gust_sigma: 4e-6,
		gust_tau_c: 0.1,
		motor_asym: crate::abi38_pins::ASYM,
		gyro_sigma: 0.0128,
		gyro_bias_walk: 0.002,
		accel_sigma: 0.05,
		dropout_prob: 0.002,
		dropout_len_steps: 5,
		obs_delay_steps: 2,
		torque_scale_jitter: 0.2,
		seed,
	}
}

/// The all-in shaped episodes: joint plant draw + mocap; `track` flies the figure-8.
pub(crate) fn allin_episodes(track: bool, steps: usize) -> Stage1Cfg
{
	use crate::plant_jitter::PlantJitter;
	let mut s1 = stage2_with(real_life_plant(Spelling::Legacy));
	s1.ep_plant = PlantJitter::new(0.20, Some((8.0, 12.0)), DT).unwrap().per_episode(777, EPS);
	s1.ep_motor_lag = crate::train_lag_range::TrainLagRange::new(0.16, 0.24).unwrap().per_episode(777, EPS);
	const MOCAP: [f32; crate::pos_sensor::POS_SENSOR_KW_LEN] = [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07];
	s1.pos_sensor = crate::pos_sensor::PosSensorSpec::from_kwarg(Some(&MOCAP), DT).unwrap();
	if track
	{
		use crate::ref_table::{RefTable, ScorerRef};
		use crate::ref_traj::{Fig8, RefTraj};
		let lead = crate::ctrl101_phase_a_tests::LEAD;
		let flat = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), steps, DT as f64, lead).flat();
		s1.track = Some(ScorerRef::from_kwargs(&flat, false, EPS, steps, lead, 400, 1.0).unwrap());
	}
	s1.validate(EPS).expect("ctrl173 all-in fixture");
	s1
}

/// One closed-loop dispatch, the same on both scorers: initial conditions, plant lag, episodes, weather.
pub(crate) struct Fixture
{
	pub(crate) q0: Vec<f32>,
	pub(crate) w0: Vec<f32>,
	pub(crate) eps: usize,
	pub(crate) steps: usize,
	pub(crate) lag: f32,
	pub(crate) s1: Stage1Cfg,
	pub(crate) d: Disturbance,
}

impl Fixture
{
	/// The abi38 initial conditions (EPS episodes) at the abi38 lag.
	pub(crate) fn abi38(s1: Stage1Cfg, d: Disturbance, steps: usize) -> Self
	{
		let (q0, w0) = ics();
		Self { q0, w0, eps: EPS, steps, lag: LAG, s1, d }
	}
}

/// The CPU scorer's per-episode traces and its row.
pub(crate) fn cpu_traces(c: &WnnController, f: &Fixture) -> (Vec<Vec<f32>>, Vec<f64>)
{
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut tr = TrajTrace::default();
	let d = &f.d;
	let row = crate::cpu_score::rollout_one_sf(
		&mut cc, &f.q0, &f.w0, f.eps, f.steps, DT, ARM, KT, KD, INERTIA, G, f.lag, [0.0; 3],
		true, d.tau_bias, d.gust_sigma, d.gust_tau_c, d.motor_asym, d.gyro_sigma, d.gyro_bias_walk, d.accel_sigma, d.seed,
		d.dropout_prob, d.dropout_len_steps, d.obs_delay_steps, d.torque_scale_jitter,
		levels, 4, None, None, None, 1.0, 0.4, None, Some(&f.s1), None, None, None, None, None, None, None, Some(&mut tr),
	);
	(tr.episodes, row.to_vec())
}

/// The Metal scorer's per-episode traces and its row (None without a GPU / WNN_SKIP_GPU_TESTS).
pub(crate) fn gpu_traces(c: &WnnController, f: &Fixture) -> Option<(Vec<Vec<f32>>, Vec<f64>)>
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return None;
	}
	let ev = ControllerRolloutEvaluator::new().ok()?;
	*ev.test_traj_traces.borrow_mut() = Some(Vec::new());
	let (rows, _) = ev
		.score_with_episodes(&[c], &f.q0, &f.w0, f.eps, f.steps, (DT, ARM, KT, INERTIA, G), KD, f.lag, [0.0; 3], Some(f.d), None, None, None, Some(&f.s1))
		.expect("gpu score");
	let mut v = ev.test_traj_traces.borrow_mut().take().expect("armed");
	v.sort_by_key(|(g, e, _)| (*g, *e));
	Some((v.into_iter().map(|(_, _, t)| t).collect(), rows[0].clone()))
}

/// One episode's comparison: None = bit-identical, else (first step, first field, steps cpu, steps gpu).
fn first_diff(cpu: &[f32], gpu: &[f32]) -> Option<(usize, usize, usize, usize)>
{
	let n = cpu.len().min(gpu.len());
	for i in 0..n
	{
		if cpu[i].to_bits() != gpu[i].to_bits()
		{
			return Some((i / TRAJ_FLOATS, i % TRAJ_FLOATS, cpu.len() / TRAJ_FLOATS, gpu.len() / TRAJ_FLOATS));
		}
	}
	(cpu.len() != gpu.len()).then_some((n / TRAJ_FLOATS, 0, cpu.len() / TRAJ_FLOATS, gpu.len() / TRAJ_FLOATS))
}

/// Compare every episode; print the summary; return the number of episodes that differ.
pub(crate) fn report(name: &str, cpu: &[Vec<f32>], gpu: &[Vec<f32>]) -> usize
{
	assert_eq!(cpu.len(), gpu.len(), "{name}: episode count");
	let mut bad = 0usize;
	for (e, (c, g)) in cpu.iter().zip(gpu).enumerate()
	{
		if let Some((t, _, nc, ng)) = first_diff(c, g)
		{
			bad += 1;
			let fields: Vec<String> = (0..TRAJ_FLOATS)
				.filter_map(|f| {
					let (cv, gv) = (c.get(t * TRAJ_FLOATS + f)?, g.get(t * TRAJ_FLOATS + f)?);
					(cv.to_bits() != gv.to_bits()).then(|| format!("{} cpu {cv:e} gpu {gv:e}", FIELDS.get(f).map_or_else(|| format!("feature {}", f - TRAJ_NAMED), |s| s.to_string())))
				})
				.collect();
			eprintln!("[ctrl173] {name} ep {e}: first diff step {t} (steps cpu {nc} gpu {ng}): {}", fields.join("; "));
		}
	}
	eprintln!("[ctrl173] {name}: {}/{} episodes bit-identical over {} steps", cpu.len() - bad, cpu.len(), STEPS);
	bad
}

fn trained_l2b() -> WnnController
{
	trained_on(&l2b_cfg(4, Spelling::Legacy)).0
}

pub(crate) fn assert_identical(name: &str, c: &WnnController, f: &Fixture)
{
	let (cpu, cpu_row) = cpu_traces(c, f);
	let Some((gpu, gpu_row)) = gpu_traces(c, f)
	else
	{
		return;
	};
	assert!(cpu.iter().all(|e| !e.is_empty()), "{name}: an empty CPU episode");
	assert_eq!(report(name, &cpu, &gpu), 0, "{name}: CPU and Metal trajectories differ");
	// ABI 112: the scorer ROWS too, every metric bit for bit (the shared f32 episode accumulator + RowAgg).
	let bits = |r: &[f64]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
	assert_eq!(bits(&cpu_row), bits(&gpu_row), "{name}: CPU row {cpu_row:?} vs Metal row {gpu_row:?}");
	eprintln!("[ctrl173] {name}: the {}-metric scorer rows are bit-identical", cpu_row.len());
}

/// Hold, all-in shaped (joint plant draw, every weather channel, mocap).
#[test]
fn cpu_fallback_matches_gpu_ctrl173_allin_hold_bit_identical()
{
	let c = trained_l2b();
	for seed in [777u64, 779]
	{
		assert_identical(&format!("allin hold s{seed}"), &c, &Fixture::abi38(allin_episodes(false, STEPS), all_weather(seed), STEPS));
	}
}

/// Tracking: the figure-8 reference on the all-in plant with mocap.
#[test]
fn cpu_fallback_matches_gpu_ctrl173_allin_track_bit_identical()
{
	let c = trained_l2b();
	assert_identical("allin track", &c, &Fixture::abi38(allin_episodes(true, STEPS), all_weather(781), STEPS));
}

/// The CTRL-54 fixture: direct-PWM students (sn 0 / 4, action repeat 1 / 10, estimator on / off)
/// trained by the CPU DAgger trainer, 48 episodes of L4C-like weather on the stage-2 plant.
#[test]
fn cpu_fallback_matches_gpu_ctrl173_ctrl54_students_bit_identical()
{
	use crate::ctrl54_e2e_parity_tests as c54;
	let (q0, w0) = c54::initial_conditions();
	let f = Fixture { q0, w0, eps: c54::N_EPS, steps: STEPS, lag: c54::LAG, s1: c54::stage2_wide(), d: c54::weather() };
	for case in &c54::CASES
	{
		let name = format!("ctrl54 sn{} ar{} est{}", case.sn, case.action_repeat, case.estimator);
		assert_identical(&name, &c54::trained(case), &f);
	}
}

/// The trace is measurement only: arming it moves no Metal row.
#[test]
fn ctrl173_traj_trace_is_measurement_only()
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return;
	}
	let Ok(ev) = ControllerRolloutEvaluator::new()
	else
	{
		return;
	};
	let c = trained_l2b();
	let s1 = allin_episodes(true, 600);
	let d = all_weather(783);
	let (q0, w0) = ics();
	let run = || ev.score_with_episodes(&[&c], &q0, &w0, EPS, 600, (DT, ARM, KT, INERTIA, G), KD, LAG, [0.0; 3], Some(d), None, None, None, Some(&s1)).expect("gpu");
	let off = run();
	*ev.test_traj_traces.borrow_mut() = Some(Vec::new());
	let on = run();
	let bits = |r: &(Vec<Vec<f64>>, Vec<Vec<f64>>)| -> Vec<u64> { r.0.iter().chain(r.1.iter()).flatten().map(|x| x.to_bits()).collect() };
	assert_eq!(bits(&off), bits(&on), "the trajectory trace moved a Metal row");
	assert_eq!(ev.test_traj_traces.borrow().as_ref().map(|v| v.len()), Some(EPS));
}

/// CTRL-173 speed cost of strict FP: one population batch (64 copies of the cascade student, the CTRL-54
/// 48-episode stage-2 set and weather, 2000 steps) on the production library vs the pre-ABI-111 one
/// (fast-math on, no contract pragma), best of 3 after a warm-up each. Light by design (a few s of GPU):
/// it may run beside an IDS flow.
#[test]
#[ignore = "bench: cargo test ... ctrl173_strict_fp_speed_cost -- --ignored --nocapture"]
fn ctrl173_strict_fp_speed_cost()
{
	use crate::ctrl54_e2e_parity_tests as c54;
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return;
	}
	let c = trained_l2b();
	let pop: Vec<&WnnController> = std::iter::repeat(&c).take(64).collect();
	let (q, w) = c54::initial_conditions();
	let (s1, d) = (c54::stage2_wide(), c54::weather());
	let legacy_src = ControllerRolloutEvaluator::ROLLOUT_SRC.replace("#pragma METAL fp contract(off)\n", "");
	let strict = ControllerRolloutEvaluator::new().expect("strict evaluator");
	let legacy = ControllerRolloutEvaluator::new_with(&legacy_src, &ram_core::mtl::CompileOptions::new()).expect("fast-math evaluator");
	let time = |ev: &ControllerRolloutEvaluator| {
		let run = || {
			ev.score_with_episodes(&pop, &q, &w, c54::N_EPS, STEPS, (DT, ARM, KT, INERTIA, G), KD, c54::LAG, [0.0; 3], Some(d), None, None, None, Some(&s1))
				.expect("score")
		};
		run();
		(0..3)
			.map(|_| {
				let t = std::time::Instant::now();
				run();
				t.elapsed().as_secs_f64()
			})
			.fold(f64::INFINITY, f64::min)
	};
	let (ts, tf) = (time(&strict), time(&legacy));
	eprintln!("[ctrl173] speed: strict {ts:.4} s, fast-math {tf:.4} s per 64x{}x{STEPS} batch: strict/fast = {:.3}", c54::N_EPS, ts / tf);
}
