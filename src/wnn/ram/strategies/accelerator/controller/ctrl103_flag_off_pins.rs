//! CTRL-103 (ABI 80) fixtures + the ABI-79 flag-off pins for `alt_integral` × `pos_sensor`.
//!
//! The config family the TRI arm sits in: the l2b cascade trainer on the HOLD task, and the
//! same trainer on the TRACKING mix with the privileged, drop-infeasible teacher (TR's
//! teacher), each with the L3 integrator off / pole3 and the position sensor off / lab mocap.
//! `digests` fingerprints every host one config touches: the whole trainer (DAgger rollouts +
//! per-round eval: cells + stats), the calibration sampler, the MEMORY recorder, and the
//! trained student on the CPU and Metal scorers flying the same integrator + sensor.
//!
//! This file uses ONLY ABI-79 APIs on purpose: it was compiled verbatim against a24a5c91
//! (ABI 79) to capture `ABI79_PINS`, so the pins are the ABI-79 behaviour of the three combos
//! ABI 79 could run — (off, no sensor), (off, mocap), (pole3, no sensor). (pole3, mocap) was
//! refused there and has no ABI-79 value.

use crate::abi38_pins::{cells_and_stats_digest, Fnv, DT};
use crate::abi38_tests::ctbr_student;
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{shared, track_cfg, track_student, SPEC_MIX};
use crate::ctrl86_flag_off_pins::{cpu_rows_lag, gpu_rows_lag, l2b_cfg, real_life_plant, rows_digest, stage2_with, Spelling, LAG};
use crate::dagger_train::{dagger_train_inplace_with, RewardGatedConfigPacked};
use crate::pos_sensor::{PosSensorSpec, POS_SENSOR_KW_LEN};
use crate::ref_traj::{Fig8, RefTraj};
use crate::stage1::Stage1Cfg;

pub(crate) type Kw = [f32; POS_SENSOR_KW_LEN];
/// Lab mocap (docs/position_sensor_params_sources.md case 1): 100 Hz poses, 10 ms, 7 % drops —
/// the TRI arm's sensor (`MOCAP=1`).
pub(crate) const MOCAP: Kw = [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07];
/// Onboard Flow deck (case 2): integrated xy, 40 Hz z, ±10 % velocity scale, ±0.1 m altitude offset.
pub(crate) const FLOW: Kw = [0.0, 0.075, 0.02, 0.075, 10.0, 100.0, 40.0, 1.0, 0.10, 0.10, 0.0];
/// Scorer episode length (physical steps).
pub(crate) const SCORE_STEPS: usize = 500;

/// One point of the family: (tracking?, alt_integral mode, sensor).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Combo
{
	pub track: bool,
	pub alt_integral: u8,
	pub sensor: Option<&'static Kw>,
}

pub(crate) fn sensor_spec(kw: Option<&Kw>) -> Option<PosSensorSpec>
{
	kw.and_then(|k| PosSensorSpec::from_kwarg(Some(k), DT).unwrap())
}

/// The trainer config of a combo (short: 2 rounds × 3 episodes × 300 steps, 2 eval episodes).
pub(crate) fn cfg_of(c: Combo) -> RewardGatedConfigPacked
{
	let mut cfg = if c.track { track_cfg(&SPEC_MIX) } else { l2b_cfg(4, Spelling::Legacy) };
	if c.track
	{
		cfg.teacher_privileged = true;
		cfg.teacher_drop_infeasible = true;
		cfg.validate_privileged().expect("TR's teacher on the l2b tracking host");
	}
	cfg.num_rounds = 2;
	cfg.episodes_per_round = 3;
	cfg.steps_per_episode = 300;
	cfg.eval_episodes = 2;
	cfg.alt_integral = c.alt_integral;
	cfg.validate_alt_integral().expect("valid alt_integral");
	cfg.pos_sensor = sensor_spec(c.sensor);
	cfg
}

/// The student of a combo (the tracking rows ev + ar when tracking).
pub(crate) fn student_of(c: Combo) -> WnnController
{
	if c.track { track_student(0x1030, true) } else { ctbr_student(0, 10, 0x1030) }
}

/// The whole trainer on `cfg` from `student`: (trained student, cells + stats digest).
pub(crate) fn train(cfg: &RewardGatedConfigPacked, student: &WnnController) -> (WnnController, u64)
{
	let mut s = student.clone();
	let st = dagger_train_inplace_with(&mut s, cfg, [0.0; 3], 103, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "ctrl103 trainer wrote nothing");
	let d = cells_and_stats_digest(&s, Some(&st));
	(s, d)
}

pub(crate) fn calib_digest(cfg: &RewardGatedConfigPacked, student: &WnnController) -> u64
{
	let mut cal = cfg.clone();
	cal.steps_per_episode = 250;
	let mut c = student.clone();
	let s = crate::calib_sampler::sample_calibration_features_rs(&mut c, &cal, 3, 0x103C);
	let mut h = Fnv::new();
	for col in &s
	{
		h.f64s(&col.iter().map(|&v| v as f64).collect::<Vec<_>>());
	}
	h.0
}

pub(crate) fn recorder_digest(cfg: &RewardGatedConfigPacked, student: &WnnController) -> u64
{
	let mut h = Fnv::new();
	for (n, a) in crate::ctrl17_tests::record_universe_for(cfg, student)
	{
		h.word(n as u64);
		h.word(a);
	}
	h.0
}

/// The scorers' episode set for a combo: the stage-2 real-life episodes (a shared T = 5.5
/// figure-8 when tracking) flying the config's integrator and sensor.
pub(crate) fn episodes_of(c: Combo, cfg: &RewardGatedConfigPacked) -> Stage1Cfg
{
	let mut s1 = stage2_with(real_life_plant(Spelling::Legacy));
	if c.track
	{
		s1.track = Some(shared(RefTraj::Fig8(Fig8::test(5.5, 1.0).unwrap()), SCORE_STEPS));
	}
	s1.alt_int = crate::episode_regime::alt_integrator_for(cfg);
	s1.pos_sensor = cfg.pos_sensor.clone();
	s1.validate(crate::abi38_pins::EPS).expect("ctrl103 scorer fixture");
	s1
}

/// [trainer, calibration sampler, recorder, CPU scorer, Metal scorer (0 = no GPU)].
pub(crate) fn digests(c: Combo) -> [u64; 5]
{
	let cfg = cfg_of(c);
	let student = student_of(c);
	let (trained, d_train) = train(&cfg, &student);
	let s1 = episodes_of(c, &cfg);
	let cpu = rows_digest(&cpu_rows_lag(&mut trained.clone(), &s1, SCORE_STEPS, LAG));
	let gpu = gpu_rows_lag(&trained, &s1, SCORE_STEPS, LAG).map_or(0, |g| rows_digest(&g));
	[d_train, calib_digest(&cfg, &student), recorder_digest(&cfg, &student), cpu, gpu]
}

/// The three combos ABI 79 could run, on both tasks.
pub(crate) const FLAG_OFF_COMBOS: [Combo; 6] = [
	Combo { track: false, alt_integral: 0, sensor: None },
	Combo { track: false, alt_integral: 0, sensor: Some(&MOCAP) },
	Combo { track: false, alt_integral: 2, sensor: None },
	Combo { track: true, alt_integral: 0, sensor: None },
	Combo { track: true, alt_integral: 0, sensor: Some(&MOCAP) },
	Combo { track: true, alt_integral: 2, sensor: None },
];

/// Captured on ABI 79 (a24a5c91) with this file verbatim (`ctrl103_print_flag_off_digests`),
/// in FLAG_OFF_COMBOS order: [trainer, calib, recorder, CPU scorer, Metal scorer].
// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). the whole table is re-pinned;
// the pre-ABI-111 one is `git show b470b385a:src/wnn/ram/strategies/accelerator/controller/ctrl103_flag_off_pins.rs`.
pub(crate) const ABI79_PINS: [[u64; 5]; 6] = [
	[0xa1c85ada0d747cf8 /* ABI 116: 0x6ca641457bf7bfec */ /* main ABI 113: 0xe53c9c522522a114 */, 0xacde56a5f0e31946, 0x079cdba61cb5cc81, 0x2abe6494243411b3 /* ABI 116: 0x3d887cd872de830a */ /* main ABI 113: 0xafab9ca8a2a44d92 */, 0x2abe6494243411b3 /* ABI 116: 0x3d887cd872de830a */ /* main ABI 113: 0x678da3fc3978c68b */], // Combo { track: false, alt_integral: 0, sensor: None }
	[0x97d8132a3156a70b /* ABI 116: 0x02dbff29a74e0874 */ /* main ABI 113: 0x17b100056e56ead2 */, 0x6920419bb9efb63b, 0x0a5da4d891ae88d1, 0x0d2529a55fefc7a4 /* ABI 116: 0xc756462bb785341a */ /* main ABI 113: 0xcfa0a9c34bd70e1b */, 0x0d2529a55fefc7a4 /* ABI 116: 0xc756462bb785341a */ /* main ABI 113: 0x68e87eee73fac46c */], // Combo { track: false, alt_integral: 0, sensor: Some(&MOCAP) }
	[0xf0ca12d8b6f7ef7c /* ABI 116: 0x12ff3cfda6adde73 */ /* main ABI 113: 0xd2b5a9151f0b1dee */, 0x4f8c2d418bf4e7bc, 0xa9363ed8c38f9b0d, 0xc4103506f6a91105 /* ABI 116: 0x1b3a618e27f177ec */ /* main ABI 113: 0x353a07780d7a8477 */, 0xc4103506f6a91105 /* ABI 116: 0x1b3a618e27f177ec */ /* main ABI 113: 0x4a1eab4a5d5b88da */], // Combo { track: false, alt_integral: 2, sensor: None }
	[0x6a4879eee5368f8f /* ABI 116: 0xeea386247760bb8a */, 0xd75fa1c2c4a9d6b3, 0x27f0c3dd2da951ea, 0x6c63d63aca40a468 /* ABI 116: 0x40424fd925352fcb */ /* main ABI 113: 0xc00acce09d247a52 */, 0x6c63d63aca40a468 /* ABI 116: 0x40424fd925352fcb */], // Combo { track: true, alt_integral: 0, sensor: None }
	[0xcf2fa4571fe21fbc /* ABI 116: 0x314f2fd68239cf5a */, 0xf0ba7b7f978041cb, 0x28e9f648f1966a34, 0xe31c71e58cba8d11 /* ABI 116: 0xd7eec9e4210ef9bf */ /* main ABI 113: 0xf5741ccf0b5cdfdf */, 0xe31c71e58cba8d11 /* ABI 116: 0xd7eec9e4210ef9bf */], // Combo { track: true, alt_integral: 0, sensor: Some(&MOCAP) }
	[0xacd702cc050fa768 /* ABI 116: 0x5d892d71af3dfaa7 */, 0x4ea3fb52d9a8bda2, 0xa12f56c4ccedbdba, 0x17b4e26de97eb199 /* ABI 116: 0x83dad20748fa4947 */ /* main ABI 113: 0x89628390cae05b34 */, 0x17b4e26de97eb199 /* ABI 116: 0x83dad20748fa4947 */], // Combo { track: true, alt_integral: 2, sensor: None }
];

/// Prints FLAG_OFF_COMBOS' digests in the ABI79_PINS layout (the capture used on ABI 79).
#[test]
#[ignore = "capture helper: prints the flag-off digests of the build under test"]
fn ctrl103_print_flag_off_digests()
{
	println!("pub(crate) const ABI79_PINS: [[u64; 5]; 6] = [");
	for c in FLAG_OFF_COMBOS
	{
		let d = digests(c);
		println!("\t[{:#018x}, {:#018x}, {:#018x}, {:#018x}, {:#018x}], // {c:?}", d[0], d[1], d[2], d[3], d[4]);
	}
	println!("];");
}
