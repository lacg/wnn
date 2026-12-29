//! CTRL-100 (ABI 75): the POSITION SENSOR on every host (pos_sensor.rs).
//!
//!   * FLAG-OFF: the cf21 pins captured on ABI 64 (ctrl86_flag_off_pins::ABI64_CF21) hold with
//!     the sensor's off values SPELLED OUT on the trainer, the CPU scorer, the Metal scorer
//!     (FC_POS_SENSOR undefined), the rivals and the calibration sampler;
//!   * a TRIVIAL spec forced through the sensor path (Some, every field off) is the truth on
//!     the CPU bit for bit and on Metal to f32 scale (the FC_POS_SENSOR specialization);
//!   * CPU == GPU with the sensor ON — the two sourced cases (lab mocap: white 1 mm /
//!     0.01 m/s, 10 ms, 7 % drops; Flow deck: integrated drift from 0.075 m/s, 2 cm altitude
//!     at 40 Hz, ±10 % velocity scale, ±0.1 m altitude offset) and each mechanism alone, on
//!     the cascade student and the motor-level obs_pwm one;
//!   * the sensor reaches the trainer, the calibration sampler, the MEMORY recorder, the WNN
//!     scorers and the rivals (incl. row B's bias compensation): every one moves;
//!   * refusals: no translation, a random model without the weather (alt_integral composes since ABI 80).

use crate::abi38_pins::{ics, Fnv, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::abi38_pins::{PID_ATT, PID_ATT_HZ, PID_HOVER_N, PID_LPF_HZ, PID_OUT_LIMIT_N, PID_RATE};
use crate::abi38_tests::ctbr_student;
use crate::controller::WnnController;
use crate::ctrl86_flag_off_pins::{
	cpu_rows_lag, gpu_rows_lag, l2b_cfg, real_life_plant, rows_digest, stage2_with, trained_on, Spelling, ABI64_CF21, LAG,
	ROTOR_DRAG,
};
use crate::dagger_train::RewardGatedConfigPacked;
use crate::pos_sensor::{PosErrMode, PosSensorSpec, POS_SENSOR_KW_LEN};
use crate::rival_probe::RivalProbe;
use crate::stage1::Stage1Cfg;

const STEPS: usize = 500;
const DIST_SEED: u64 = 777;
type Kw = [f32; POS_SENSOR_KW_LEN];
type Row8 = (f64, f64, f64, f64, f64, f64, f64, f64);

/// Lab mocap (docs/position_sensor_params_sources.md case 1): 100 Hz poses, 10 ms, 7 % drops.
const MOCAP: Kw = [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07];
/// Onboard Flow deck (case 2): integrated xy at 100 Hz, z at 40 Hz, scale ±10 %, offset ±0.1 m.
const FLOW: Kw = [0.0, 0.075, 0.02, 0.075, 10.0, 100.0, 40.0, 1.0, 0.10, 0.10, 0.0];
const OFF: Kw = [0.0; POS_SENSOR_KW_LEN];

fn spec(kw: &Kw) -> Option<PosSensorSpec>
{
	PosSensorSpec::from_kwarg(Some(kw), DT).unwrap()
}

/// The stage-2 real-life episodes, each read through `ps`.
fn episodes(ps: Option<PosSensorSpec>) -> Stage1Cfg
{
	let mut s1 = stage2_with(real_life_plant(Spelling::Legacy));
	s1.pos_sensor = ps;
	s1.validate(EPS).expect("fixture");
	s1
}

fn cfg_with(kw: Option<&Kw>) -> RewardGatedConfigPacked
{
	let mut c = l2b_cfg(4, Spelling::Legacy);
	c.pos_sensor = kw.and_then(spec);
	c.validate_pos_sensor().expect("the l2b fixture is a valid sensor host");
	c
}

/// ctrl86_flag_off_pins::rival_kw with the CTRL-100 kwarg (stress, lag range, jitter off).
fn rival(teacher: u8, kw: Option<&Kw>) -> Row8
{
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	let (q0, w0) = ics();
	crate::dagger_train::score_classical_baseline(
		teacher, q0, w0, 600, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, DIST_SEED, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		true, 0.0, s1.init_z.clone(), s1.init_vz.clone(), s1.mass.clone(), s1.collective_frac.clone(),
		2.0, 1.0, 0.25,
		s1.init_x.clone(), s1.init_y.clone(), 1.0, 1.0, 0.5236,
		LAG, true, ROTOR_DRAG, true, if teacher == 3 { 0 } else { 10 }, 0, None, 0.0, 0.0,
		None, None, 1.0, None,
		0.0, None, false, None, kw.map(|k| k.to_vec()),
		None, None, "led", None, 1.0, None, None, None, // CTRL-119: no trace
		0.0, // CTRL-152 (ABI 97): teacher_pos_omega off
		false, None, None, None, false, // CTRL-172 (ABI 110): no probe options, no flight stack; CTRL-175: no trace-only
		None, // CTRL-204: no fair rival
		false, // CTRL-215: the exact hover thrust
		None, // CTRL-219: no ordinary day
		None,
		0.0, // CTRL-220: no sideways integral
	)
	.map(crate::dagger_train::rival_first8)
	.expect("rival must score")
}

/// Row B's path: the est-fed mpcof cascade with the probe's bias compensation (it reads the
/// horizontal velocity the sensor measures).
fn rival_row_b(kw: Option<&Kw>) -> Row8
{
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	let (q0, w0) = ics();
	let mut probe = RivalProbe::measure_only().with_bias_comp();
	crate::dagger_train::score_classical_baseline_probed(
		4, q0, w0, 600, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, DIST_SEED, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		true, 0.0, s1.init_z.clone(), s1.init_vz.clone(), s1.mass.clone(), s1.collective_frac.clone(),
		2.0, 1.0, 0.25,
		s1.init_x.clone(), s1.init_y.clone(), 1.0, 1.0, 0.5236,
		LAG, true, ROTOR_DRAG, true, 10,
		0, (0.0, 0.0), crate::stress_opts::StressKwargs::OFF, None, (0.0, None), kw.map(|k| &k[..]),
		Some(&mut probe), &None, None, None,
	)
	.map(crate::dagger_train::rival_first8)
	.expect("row B must score")
}

fn r8(r: Row8) -> u64
{
	rows_digest(&[r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7])
}

fn calib_digest(kw: Option<&Kw>) -> u64
{
	let mut cal = cfg_with(kw);
	cal.teacher = 0;
	cal.steps_per_episode = 250;
	let mut c = ctbr_student(0, 10, 0x86CA);
	let s = crate::calib_sampler::sample_calibration_features_rs(&mut c, &cal, 3, 0x86CB);
	let mut h = Fnv::new();
	for col in &s
	{
		h.f64s(&col.iter().map(|&v| v as f64).collect::<Vec<_>>());
	}
	h.0
}

fn close(gpu: f64, cpu: f64, rel: f64, floor: f64, what: &str)
{
	let tol = floor.max(cpu.abs() * rel);
	assert!((gpu - cpu).abs() <= tol, "{what}: gpu={gpu} cpu={cpu} tol={tol}");
}

/// CPU == GPU on reward, err, pos, alt, dx, dy, mid (the ctrl83 / ctrl86 / ctrl89 policy).
fn assert_parity(c: &WnnController, s1: &Stage1Cfg, what: &str) -> Vec<f64>
{
	let cr = cpu_rows_lag(&mut c.clone(), s1, STEPS, LAG);
	if let Some(gr) = gpu_rows_lag(c, s1, STEPS, LAG)
	{
		close(gr[1], cr[1], 2e-2, 1e-4, &format!("{what} err"));
		close(gr[0], cr[0], 5e-2, 1e-3, &format!("{what} reward"));
		for (i, name) in [(13, "pos"), (14, "alt"), (15, "dx"), (16, "dy")]
		{
			close(gr[i], cr[i], 5e-2, 1e-3, &format!("{what} {name}"));
		}
		close(gr[19], cr[19], 2e-2, 1e-4, &format!("{what} mid"));
		eprintln!(
			"[ctrl100-parity] {what}: cpu err {:.6} gpu err {:.6} | cpu pos {:.5} gpu pos {:.5} | cpu alt {:.5} gpu alt {:.5}",
			cr[1], gr[1], cr[13], gr[13], cr[14], gr[14]
		);
	}
	cr.to_vec()
}

fn moved(a: &[f64], b: &[f64], what: &str)
{
	assert!(a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-9), "{what}: the sensor did not move the row — dead plumbing");
}

/// The off values spelled out are the ABI-64 cf21 lineage on every host (and the ABI-74 one:
/// these pins have held on every build since).
#[test]
fn ctrl100_off_spelled_out_is_the_abi64_lineage()
{
	assert_eq!(l2b_cfg(4, Spelling::Legacy).pos_sensor, None, "the sensor defaults OFF");
	assert_eq!(spec(&OFF), None, "all-off resolves to None (no FC_POS_SENSOR specialization)");
	let cfg = cfg_with(Some(&OFF));
	let (c, d_train) = trained_on(&cfg);
	assert_eq!(d_train, ABI64_CF21[0], "trainer");
	let s1 = episodes(spec(&OFF));
	assert_eq!(rows_digest(&cpu_rows_lag(&mut c.clone(), &s1, STEPS, LAG)), ABI64_CF21[2], "CPU scorer");
	if let Some(g) = gpu_rows_lag(&c, &s1, STEPS, LAG)
	{
		assert_eq!(rows_digest(&g), ABI64_CF21[3], "Metal scorer");
	}
	assert_eq!(r8(rival(0, Some(&OFF))), ABI64_CF21[4], "rival PID");
	assert_eq!(r8(rival(4, Some(&OFF))), ABI64_CF21[5], "rival mpcof");
	assert_eq!(calib_digest(Some(&OFF)), ABI64_CF21[6], "calibration sampler");
}

/// A Some(spec) with every field off, forced through the sensor path: the truth on the CPU
/// bit for bit, and on Metal to f32 scale (the FC_POS_SENSOR codegen of the same values).
#[test]
fn ctrl100_trivial_sensor_is_the_truth()
{
	let (c, _) = trained_on(&l2b_cfg(4, Spelling::Legacy));
	let trivial = PosSensorSpec {
		sigma_pos: 0.0,
		sigma_vel: 0.0,
		sigma_alt: 0.0,
		sigma_vz: 0.0,
		delay_steps: 0,
		hold_xy: 1,
		hold_z: 1,
		mode: PosErrMode::White,
		vel_scale_err: 0.0,
		alt_offset: 0.0,
		drop_prob: 0.0,
		dt: DT,
	};
	assert!(trivial.is_off());
	let s1 = episodes(Some(trivial));
	assert_eq!(rows_digest(&cpu_rows_lag(&mut c.clone(), &s1, STEPS, LAG)), ABI64_CF21[2], "CPU scorer, trivial sensor");
	if let (Some(g), Some(off)) = (gpu_rows_lag(&c, &s1, STEPS, LAG), gpu_rows_lag(&c, &episodes(None), STEPS, LAG))
	{
		assert_eq!(rows_digest(&off), ABI64_CF21[3], "Metal scorer, off");
		for (i, (a, b)) in g.iter().zip(&off).enumerate().take(20)
		{
			close(*a, *b, 1e-6, 1e-9, &format!("Metal trivial sensor vs off, metric {i}"));
		}
	}
}

/// CPU == GPU with the sensor on: both sourced cases, each mechanism alone, the cascade
/// and the motor-level obs_pwm student.
#[test]
fn cpu_fallback_matches_gpu_ctrl100_pos_sensor()
{
	let (cascade, _) = trained_on(&l2b_cfg(4, Spelling::Legacy));
	let base = assert_parity(&cascade, &episodes(None), "cascade off");
	for (name, kw) in [
		("mocap", MOCAP),
		("flow deck", FLOW),
		("white noise only", [0.004, 0.03, 0.02, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
		("delay 25 ms only", [0.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
		("hold 50/20 Hz only", [0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 20.0, 0.0, 0.0, 0.0, 0.0]),
		("integrated drift only", [0.0, 0.15, 0.0, 0.0, 0.0, 100.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
		("scale only", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.0, 0.0]),
		("altitude offset only", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.0]),
		("drops only", [0.002, 0.02, 0.002, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30]),
	]
	{
		let on = assert_parity(&cascade, &episodes(spec(&kw)), &format!("cascade {name}"));
		moved(&base, &on, name);
	}
	let (motor, _) = crate::abi38_pins::train(0, 1, LAG, 4, true);
	assert_parity(&motor, &episodes(spec(&FLOW)), "motor+obs_pwm flow deck");
	assert_parity(&motor, &episodes(spec(&MOCAP)), "motor+obs_pwm mocap");
}

/// The sensor reaches the trainer, the calibration sampler, the MEMORY recorder and the
/// rivals (PID, mpcof, LQI, row B's bias compensation): everything moves off the pin.
#[test]
fn ctrl100_sensor_moves_every_host()
{
	for kw in [&MOCAP, &FLOW]
	{
		let (_, d) = trained_on(&cfg_with(Some(kw)));
		assert_ne!(d, ABI64_CF21[0], "the trainer never saw the sensor");
		assert_ne!(calib_digest(Some(kw)), ABI64_CF21[6], "the calibration sampler never saw the sensor");
		for (teacher, pin) in [(0u8, Some(ABI64_CF21[4])), (4, Some(ABI64_CF21[5])), (3, None)]
		{
			let on = r8(rival(teacher, Some(kw)));
			assert_ne!(on, pin.unwrap_or_else(|| r8(rival(teacher, None))), "rival {teacher} never saw the sensor");
		}
		assert_ne!(r8(rival_row_b(Some(kw))), r8(rival_row_b(None)), "row B never saw the sensor");
	}
	let student = ctbr_student(0, 10, 0x8601);
	let off = crate::ctrl17_tests::record_universe_for(&cfg_with(None), &student);
	assert_ne!(crate::ctrl17_tests::record_universe_for(&cfg_with(Some(&FLOW)), &student), off,
		"the MEMORY recorder never saw the sensor");
	// The row-B probe path with the sensor off is the shipped row B.
	assert_eq!(r8(rival_row_b(Some(&OFF))), r8(rival_row_b(None)));
}

/// Refusals on the trainer config (no weather, no translation); alt_integral is accepted (ABI 80).
#[test]
fn ctrl100_trainer_refusals()
{
	let mut c = l2b_cfg(4, Spelling::Legacy);
	c.pos_sensor = spec(&MOCAP);
	c.dist_enabled = false;
	assert!(c.validate_pos_sensor().is_err(), "no weather");
	let mut c = l2b_cfg(4, Spelling::Legacy);
	c.pos_sensor = spec(&MOCAP);
	c.translation = false;
	assert!(c.validate_pos_sensor().is_err(), "no translation");
	// ABI 80 (CTRL-103): alt_integral is no longer refused — the teacher and the student run
	// separate integrators (ctrl103_alt_integral_sensor_tests).
	let mut c = l2b_cfg(4, Spelling::Legacy);
	c.pos_sensor = spec(&FLOW);
	c.alt_integral = 2;
	assert!(c.validate_pos_sensor().is_ok(), "alt_integral composes with the sensor since ABI 80");
}
