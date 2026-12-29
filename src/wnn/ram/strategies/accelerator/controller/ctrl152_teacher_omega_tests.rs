//! CTRL-152 (ABI 97, `--teacher-pos-omega`): the stiffer teacher. `teacher_pos_omega` moves the
//! position-loop ω_n the TEACHER flies (pos_loop_for: label cascade, tracking law, calibration
//! sampler, MEMORY recorder) and the classical rival flies (score_classical_baseline), while
//! `pos_omega` / `pos_omega_n` keep the G5 attitude-error REFERENCE every scorer reports against.
//!
//! Pinned here: off (0.0) is the single-ω config bit-for-bit (trainer cells + stats, rival row);
//! the flag moves the teacher and the rival's flight, never the reference; the student's
//! tilt-reference law must be the TEACHER's; the refusals; CPU == GPU for the trainer walk and
//! the scorer with a stiff-law student.

use crate::ctrl51_tilt_ref_tests::{tre_cfg, tre_student_law};
use crate::dagger_train::RewardGatedConfigPacked;
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

/// The stiff teacher's ω_n the tests fly (the CTRL-152 arm's value).
const W: f32 = 2.0;

fn with_tpo(mut cfg: RewardGatedConfigPacked, w: f32) -> RewardGatedConfigPacked
{
	cfg.teacher_pos_omega = w;
	cfg.validate_teacher_pos_omega().expect("teacher_pos_omega must validate");
	cfg
}

/// The student law of a teacher at ω (b_xy = g, ζ, clamp of the tre config).
fn law(cfg: &RewardGatedConfigPacked) -> (f32, f32, f32, f32)
{
	(cfg.af_gravity, cfg.teacher_omega(), cfg.pos_zeta, cfg.pos_max_tilt_rad)
}

/// (cells + stats digest, cells-order digest) of one DAgger trainer run.
fn train(cfg: &RewardGatedConfigPacked, student_law: Option<(f32, f32, f32, f32)>, mode: u8, gpu: bool) -> (u64, u64)
{
	let mut c = tre_student_law(41, 4, student_law, 6, mode);
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, cfg, [0.0; 3], 51, gpu);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer run");
	let ex = c.export_cells();
	(crate::abi38_pins::cells_and_stats_digest(&c, Some(&st)), crate::abi35_tests::cells_order_digest(&ex.0, &ex.1))
}

#[test]
fn tpo_off_is_the_single_omega_config()
{
	let base = tre_cfg();
	assert_eq!(base.teacher_pos_omega, 0.0, "default off");
	let explicit = with_tpo(tre_cfg(), base.pos_omega);
	assert_eq!(base.teacher_omega(), base.pos_omega);
	let (a, b) = (crate::episode_regime::pos_loop_for(&base).unwrap(), crate::episode_regime::pos_loop_for(&explicit).unwrap());
	assert_eq!(a.shape(), b.shape(), "off = the pos_omega teacher loop");
	// Bit-identical trainer: off vs teacher_pos_omega == pos_omega, with and without the student law.
	assert_eq!(train(&base, None, QUAD_WEIGHTED, false), train(&explicit, None, QUAD_WEIGHTED, false));
	assert_eq!(train(&base, Some(law(&base)), BINARY, false), train(&explicit, Some(law(&explicit)), BINARY, false));
}

#[test]
fn tpo_moves_the_teacher_not_the_reference()
{
	let mut base = tre_cfg();
	base.att_err_tilt_ref = true;   // G5 on: the reference is the position loop's tilt (the flown regime)
	let stiff = with_tpo(base.clone(), W);
	assert_eq!(crate::episode_regime::pos_loop_for(&stiff).unwrap().shape().1, W as f64, "the teacher flies ω = W");
	assert_eq!(
		crate::episode_regime::att_err_ref_for(&stiff).gpu_shape(),
		crate::episode_regime::att_err_ref_for(&base).gpu_shape(),
		"the G5 reference keeps pos_omega"
	);
	assert_eq!(crate::episode_regime::att_err_ref_for(&stiff).gpu_shape().unwrap()[1], base.pos_omega);
	assert_ne!(train(&base, None, QUAD_WEIGHTED, false), train(&stiff, None, QUAD_WEIGHTED, false), "the stiff teacher never reached the labels");
}

#[test]
fn tpo_student_law_must_be_the_teachers()
{
	let base = tre_cfg();
	let stiff = with_tpo(tre_cfg(), W);
	let s1 = tre_student_law(1, 0, Some(law(&base)), 6, BINARY);
	let s2 = tre_student_law(1, 0, Some(law(&stiff)), 6, BINARY);
	assert!(crate::dagger_train::validate_train_regime(&s2, &stiff).is_ok(), "the ω = W law under the ω = W teacher");
	assert!(crate::dagger_train::validate_train_regime(&s1, &stiff).is_err(), "an ω = 1 law under the ω = W teacher must be refused");
	assert!(crate::dagger_train::validate_train_regime(&s2, &base).is_err(), "an ω = W law under the ω = 1 teacher must be refused");
	assert!(crate::dagger_train::validate_train_regime(&s1, &base).is_ok());
}

#[test]
fn tpo_refusals()
{
	for bad in [-1.0f32, f32::NAN, f32::INFINITY]
	{
		let mut c = tre_cfg();
		c.teacher_pos_omega = bad;
		assert!(c.validate_teacher_pos_omega().is_err(), "teacher_pos_omega = {bad} must be refused");
	}
	let mut no_xy = crate::ctrl17_pins::pin_translation_cfg(0.0);
	no_xy.teacher_pos_omega = W;
	assert!(no_xy.validate_teacher_pos_omega().is_err(), "no horizontal channel: the flag would be inert");
	no_xy.teacher_pos_omega = 0.0;
	assert!(no_xy.validate_teacher_pos_omega().is_ok());
	// The rival's flown ω.
	assert_eq!(crate::dagger_train::rival_flown_omega(1.0, 0.0, false), Ok(1.0), "off: pos_omega_n");
	assert_eq!(crate::dagger_train::rival_flown_omega(1.0, 2.5, true), Ok(2.5));
	assert!(crate::dagger_train::rival_flown_omega(1.0, 2.5, false).is_err(), "no horizontal draws");
	assert!(crate::dagger_train::rival_flown_omega(1.0, -2.0, true).is_err());
	assert!(crate::dagger_train::rival_flown_omega(1.0, f64::NAN, true).is_err());
}

/// One MPCOF rival row (est-fed, cascade h10, tilt reference ON) on the abi38 stage-2 episodes,
/// the reference at `pos_omega_n`, the flight at `tpo` (0 = pos_omega_n).
fn rival(pos_omega_n: f64, tpo: f64) -> [f64; 10]
{
	use crate::abi38_pins::*;
	let (q0, w0) = ics();
	let s1 = stage2();
	let r = crate::dagger_train::score_classical_baseline(
		4, q0, w0, 600, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		true, 0.0, s1.init_z.clone(), s1.init_vz.clone(), s1.mass.clone(), s1.collective_frac.clone(),
		2.0, 1.0, 0.25,
		s1.init_x.clone(), s1.init_y.clone(), pos_omega_n, 1.0, 0.5236,
		0.05, false, 0.0, true, 10, 0, None, 0.0, 0.0, None, None, 1.0, None,
		0.0, None,
		false, None, None,
		None, None, "led", None, 1.0, None, None, None,
		tpo,
		false, None, None, None, false, // CTRL-172 (ABI 110): no probe options, no flight stack; CTRL-175: no trace-only
		None, // CTRL-204: no fair rival
		false, // CTRL-215: the exact hover thrust
		None, // CTRL-219: no ordinary day
		None,
		0.0, // CTRL-220: no sideways integral
	)
	.expect("rival must score");
	[r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9]
}

fn bits(r: &[f64; 10]) -> Vec<u64>
{
	r.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn tpo_rival_flies_w_scores_on_the_reference()
{
	let off = rival(1.0, 0.0);
	assert_eq!(bits(&off), bits(&rival(1.0, 1.0)), "teacher_pos_omega = pos_omega_n is the off row, bit-for-bit");
	let stiff = rival(1.0, W as f64);
	assert_ne!(bits(&off), bits(&stiff), "the rival never flew ω = W");
	// Same flight (ω = W), two references: the ABI-96 way (pos_omega_n = W moves both) vs the
	// CTRL-152 way (reference kept at 1). Only the attitude-error reference differs, so the
	// trajectories are the same and the two rows must differ (the reference is not the flight's).
	let old_way = rival(W as f64, 0.0);
	assert_ne!(bits(&stiff), bits(&old_way), "the reference followed the flight");
	assert_eq!(bits(&old_way), bits(&rival(W as f64, W as f64)), "flown = reference = W: one row");
}

/// The whole DAgger trainer under the stiff teacher with its student law: GPU walk == CPU walk.
#[cfg(target_os = "macos")]
#[test]
fn tpo_trainer_cpu_matches_gpu_walk()
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok() || ram_core::mtl::Device::system_default().is_none()
	{
		return;
	}
	let stiff = with_tpo(tre_cfg(), W);
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let before = crate::dagger_train::GPU_BPTT_ROUNDS.load(std::sync::atomic::Ordering::Relaxed);
		let gpu = train(&stiff, Some(law(&stiff)), mode, true);
		assert!(crate::dagger_train::GPU_BPTT_ROUNDS.load(std::sync::atomic::Ordering::Relaxed) > before, "GPU walk never ran");
		assert_eq!(train(&stiff, Some(law(&stiff)), mode, false), gpu, "GPU walk diverged from the CPU walk (ω = W, mode {mode})");
	}
}

/// The scorer a CTRL-152 student meets: its own ω = W tilt-reference law, the G5 reference at
/// ω = 1. CPU scorer == Metal kernel, and the law reaches both sides (differs from ω = 1).
#[cfg(target_os = "macos")]
#[test]
fn tpo_student_score_cpu_matches_gpu()
{
	use crate::abi32_tests::{assert_parity_steps, cfg, differs, gpu, tilt_ref};
	let plant = crate::plant_opts::PlantOpts::new(true, 0.78).unwrap();
	let s1 = cfg(plant, tilt_ref());
	let base = tre_cfg();
	let stiff = with_tpo(tre_cfg(), W);
	let one = assert_parity_steps(&tre_student_law(19, 0, Some(law(&base)), 256, BINARY), &s1, 60, "law ω 1");
	let two = assert_parity_steps(&tre_student_law(19, 0, Some(law(&stiff)), 256, BINARY), &s1, 60, "law ω W");
	differs(&one, &two, &[0, 1, 13], "student tilt law ω");
	if let (Some(g1), Some(g2)) = (
		gpu(&tre_student_law(19, 0, Some(law(&base)), 256, BINARY), &s1, 60),
		gpu(&tre_student_law(19, 0, Some(law(&stiff)), 256, BINARY), &s1, 60),
	)
	{
		assert!([0usize, 1, 13].iter().any(|&i| (g1[i] - g2[i]).abs() > 1e-9), "GPU kernel ignored the student law's ω");
	}
	assert_parity_steps(&tre_student_law(23, 0, Some(law(&stiff)), 6, BINARY), &s1, 400, "law ω W 400");
}

/// D1 option B (`--train-err-ref teacher`): the run's own G5 reference is the teacher's law — Rust builds it from
/// the scorer's `pos_omega` (AttErrRef::tilt → PositionLoop, CPU; gpu_shape uniforms, Metal). CPU == Metal at
/// ω = W, and the reference reaches both sides (err differs from the ω = 1 reference on the same flight).
#[cfg(target_os = "macos")]
#[test]
fn tpo_err_reference_at_w_cpu_matches_gpu()
{
	use crate::abi32_tests::{assert_parity_steps, cfg, differs, gpu, tilt_ref};
	let plant = crate::plant_opts::PlantOpts::new(true, 0.78).unwrap();
	let stiff = with_tpo(tre_cfg(), W);
	let ref_w = crate::att_err_ref::AttErrRef::tilt(crate::abi32_tests::G as f64, W as f64, 1.0, 0.5236).unwrap();
	let student = tre_student_law(19, 0, Some(law(&stiff)), 256, BINARY);
	let at1 = assert_parity_steps(&student, &cfg(plant, tilt_ref()), 60, "ref ω 1");
	let atw = assert_parity_steps(&student, &cfg(plant, ref_w), 60, "ref ω W");
	differs(&at1, &atw, &[1], "G5 reference ω");
	assert_eq!(at1[13].to_bits(), atw[13].to_bits(), "the reference moved the flight (pos)");
	if let (Some(g1), Some(gw)) = (gpu(&student, &cfg(plant, tilt_ref()), 60), gpu(&student, &cfg(plant, ref_w), 60))
	{
		assert!((g1[1] - gw[1]).abs() > 1e-9, "Metal kernel ignored the reference ω");
	}
	assert_parity_steps(&tre_student_law(23, 0, Some(law(&stiff)), 6, BINARY), &cfg(plant, ref_w), 400, "ref ω W 400");
}

/// D1 option B in the trainer: pos_omega = teacher_pos_omega = W (gate + checkpoint on the teacher's law). GPU walk
/// == CPU walk, and the gate reference reaches the trainer (differs from the reference-1 stiff run).
#[cfg(target_os = "macos")]
#[test]
fn tpo_trainer_gate_at_w_cpu_matches_gpu_walk()
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok() || ram_core::mtl::Device::system_default().is_none()
	{
		return;
	}
	let mut base = tre_cfg();
	base.att_err_tilt_ref = true;
	let stiff = with_tpo(base.clone(), W);
	let mut b = stiff.clone();
	b.pos_omega = W;
	assert_eq!(crate::episode_regime::att_err_ref_for(&b).gpu_shape().unwrap()[1], W);
	assert_eq!(crate::episode_regime::pos_loop_for(&b).unwrap().shape(), crate::episode_regime::pos_loop_for(&stiff).unwrap().shape());
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let gpu = train(&b, Some(law(&b)), mode, true);
		assert_eq!(train(&b, Some(law(&b)), mode, false), gpu, "GPU walk diverged (gate reference ω = W, mode {mode})");
		assert_ne!(train(&stiff, Some(law(&stiff)), mode, false), gpu, "the gate reference never reached the trainer");
	}
}
