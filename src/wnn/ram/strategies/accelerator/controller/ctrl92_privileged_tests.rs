//! CTRL-92 (ABI 72): the PRIVILEGED DAgger teacher (privileged.rs).
//!
//!   * priority_allocate: one motor saturating keeps roll/pitch (and the collective when
//!     it fits) and sheds YAW; a feasible demand is returned unchanged; collective goes
//!     before roll/pitch;
//!   * the governor: a saturating setpoint keeps the roll/pitch rates bit-identical and
//!     moves only the yaw rate and the collective, toward the weak motor's headroom;
//!   * refusals (config, regime, non-mpcof teachers);
//!   * the trainer: privileged ON moves the trained cells, drop-infeasible trains on
//!     nothing when every episode is infeasible; the rival scorer's privileged row moves
//!     and the episode output is read-only.
//! Flag-OFF bit-identity of the shipped lineage is pinned by ctrl86_flag_off_pins
//! (digests captured on ABI 64, every host) and tests/controller_ctrl92_flag_off.py
//! (the cf21 recipe across builds, ABI 70 vs this tree).

use crate::abi38_pins::{cells_and_stats_digest, ics, Fnv, ARM, ASYM, DT, G, INERTIA, KD, KT, MASS};
use crate::abi38_pins::{PID_ATT, PID_ATT_HZ, PID_HOVER_N, PID_LPF_HZ, PID_OUT_LIMIT_N, PID_RATE};
use crate::abi38_tests::ctbr_student;
use crate::actuator_spec::ActuatorSpec;
use crate::ctrl86_flag_off_pins::{l2b_cfg, real_life_plant, stage2_with, Spelling, LAG, ROTOR_DRAG};
use crate::dagger_train::{dagger_train_inplace_with, AirframeRs, RewardGatedConfigPacked};
use crate::privileged::{mixer_thrust, priority_allocate, Governor, TruePlant};
use pyo3::types::PyAnyMethods;

const U: f64 = 0.2; // kt: a motor's nominal max thrust (N)

fn roll(a: [f64; 4]) -> f64
{
	a[3] - a[1]
}
fn pitch(a: [f64; 4]) -> f64
{
	a[2] - a[0]
}
fn total(a: [f64; 4]) -> f64
{
	a.iter().sum()
}
fn yaw(a: [f64; 4]) -> f64
{
	(a[0] + a[2]) - (a[1] + a[3])
}

fn within(a: [f64; 4], lo: [f64; 4], hi: [f64; 4])
{
	for i in 0..4
	{
		assert!(a[i] >= lo[i] - 1e-12 && a[i] <= hi[i] + 1e-12, "motor {i}: {} not in [{}, {}]", a[i], lo[i], hi[i]);
	}
}

/// THE requested unit test: saturating one motor keeps roll/pitch and sheds yaw.
#[test]
fn ctrl92_saturating_one_motor_keeps_roll_pitch_and_sheds_yaw()
{
	// M0 (front) worn to 0.64: its true max is 0.128 N. The loop wants a pitch torque
	// (rear harder), a roll torque and a yaw torque that would need M0 at 0.14 N.
	let hi = [0.64 * U, U, U, U];
	let lo = [0.0; 4];
	let want = [0.14, 0.11, 0.16, 0.12];
	let al = priority_allocate(want, lo, hi);
	within(al.thrust, lo, hi);
	assert!((roll(al.thrust) - roll(want)).abs() < 1e-12, "roll moved: {:?}", al);
	assert!((pitch(al.thrust) - pitch(want)).abs() < 1e-12, "pitch moved: {:?}", al);
	assert!((total(al.thrust) - total(want)).abs() < 1e-12, "the collective fits and must be kept: {:?}", al);
	assert!(!al.roll_pitch_shed && al.collective_shed.abs() < 1e-12);
	assert!(yaw(al.thrust) < yaw(want) - 1e-6 && al.yaw_shed > 0.0, "yaw was not the one shed: {:?}", al);
	assert!((al.thrust[0] - hi[0]).abs() < 1e-12, "the weak motor should sit at its true max: {:?}", al);
	eprintln!("[ctrl92-alloc] want {want:?} -> {:?} (yaw shed {:.4} N)", al.thrust, al.yaw_shed);
}

#[test]
fn ctrl92_feasible_demand_is_returned_unchanged()
{
	let want = [0.10, 0.09, 0.11, 0.095];
	let al = priority_allocate(want, [0.0; 4], [0.64 * U, U, U, U]);
	for i in 0..4
	{
		assert!((al.thrust[i] - want[i]).abs() < 1e-15, "{:?}", al);
	}
	assert!(!al.roll_pitch_shed && al.collective_shed == 0.0 && al.yaw_shed == 0.0);
}

/// With the collective itself out of reach, the collective is shed and roll/pitch kept.
#[test]
fn ctrl92_collective_goes_before_roll_pitch()
{
	let hi = [0.64 * U, 0.7 * U, U, U];
	let want = [0.19, 0.18, 0.2, 0.2];
	let al = priority_allocate(want, [0.0; 4], hi);
	within(al.thrust, [0.0; 4], hi);
	assert!((roll(al.thrust) - roll(want)).abs() < 1e-12 && (pitch(al.thrust) - pitch(want)).abs() < 1e-12, "{al:?}");
	assert!(al.collective_shed > 0.0 && !al.roll_pitch_shed, "{al:?}");
	// Even roll/pitch out of reach: the pair difference is cut to the physical limit.
	let al = priority_allocate([0.0, 0.1, 0.3, 0.1], [0.0; 4], [U; 4]);
	assert!(al.roll_pitch_shed && (pitch(al.thrust) - U).abs() < 1e-12, "{al:?}");
}

/// The equal-thrust / yaw-sacrifice bounds (logs/controller/ctrl83/audit_2811/feas.py's).
#[test]
fn ctrl92_feasibility_bounds()
{
	let p = plant([0.64, 1.0, 1.0, 1.0], MASS as f64 * 1.38);
	let w = MASS as f64 * 1.38 * G as f64;
	assert!((p.equal_thrust_tw() - 4.0 * 0.64 * KT as f64 / w).abs() < 1e-12);
	assert!((p.yaw_sacrifice_tw() - 2.0 * KT as f64 * (0.64 + 1.0) / w).abs() < 1e-12);
	assert!(p.equal_thrust_tw() < 1.0 && p.yaw_sacrifice_tw() > 1.0, "the yaw-sacrifice-only regime");
	let h = p.hover_pwm();
	assert!((KT as f64 * h * h * 3.64 - w).abs() < 1e-12);
}

fn plant(factor: [f64; 4], mass: f64) -> TruePlant
{
	TruePlant {
		factor,
		mass,
		actuator: ActuatorSpec::symmetric(LAG),
		inertia: INERTIA,
		torque_scale: [1.0; 3],
		arm_length: ARM,
		k_drag: KD,
		k_thrust: KT as f64,
		gravity: G as f64,
	}
}

fn rate_stage() -> crate::pid_firmware::RateStageFw
{
	let mut r = AirframeRs::from_cfg(&l2b_cfg(4, Spelling::Legacy)).pid_fw.expect("cf21 cascade").rate_stage();
	r.reset();
	r
}

fn flown_pwm(rate: &crate::pid_firmware::RateStageFw, f: [f64; 3], c: f64) -> [f64; 4]
{
	let kt = rate.k_thrust();
	mixer_thrust(rate.hover_thrust_n(), f).map(|t| (t.clamp(0.0, kt) / kt).sqrt() + c)
}

/// End to end through the inner loop: the planner's saturating setpoint keeps roll/pitch
/// bit-identical and moves only yaw (and the collective) toward the weak motor's headroom.
#[test]
fn ctrl92_governor_keeps_roll_pitch_rates_and_moves_yaw()
{
	let rate = rate_stage();
	let p = plant([0.64, 1.0, 1.0, 1.0], MASS as f64 * 1.2);
	let gov = Governor::new(p, &rate, None).expect("governor");
	// Pitch down (M0 up) + a strong positive yaw (M0/M2 up): M0 is asked beyond pwm 1.
	let sp = [0.3, -4.0, 2.0];
	let gyro = [0.0f32; 3];
	let (sp2, dc, al) = gov.govern(&rate, sp, gyro, 0.0, crate::ctbr_mpcof::CTBR_MPC_RATE_MAX[2]);
	let al = al.expect("this demand saturates M0");
	assert_eq!(sp2[0].to_bits(), sp[0].to_bits(), "roll rate moved");
	assert_eq!(sp2[1].to_bits(), sp[1].to_bits(), "pitch rate moved");
	assert!(sp2[2] < sp[2], "yaw rate not shed: {} -> {}", sp[2], sp2[2]);
	assert!(al.yaw_shed > 0.0, "{al:?}");
	let c0 = p.hover_pwm() - rate.hover_pwm();
	let g = [0.0f64; 3];
	let (f0, f1) = (rate.predict_update(sp, g), rate.predict_update(sp2, g));
	assert_eq!((f0[0].to_bits(), f0[1].to_bits()), (f1[0].to_bits(), f1[1].to_bits()), "roll/pitch force moved");
	let (m0, m1) = (flown_pwm(&rate, f0, c0)[0], flown_pwm(&rate, f1, c0 + dc)[0]);
	assert!(m1 < m0 && m1 <= 1.0 + 5e-3, "the weak motor's pwm did not come down to its max: {m0} -> {m1}");
	eprintln!("[ctrl92-gov] r_sp {:.3} -> {:.3}, dc {dc:+.4}, M0 pwm {m0:.4} -> {m1:.4}", sp[2], sp2[2]);
	// Unsaturated: untouched.
	let (sp3, dc3, al3) = gov.govern(&rate, [0.0, 0.0, 0.1], gyro, 0.0, 2.0);
	assert!(al3.is_none() && dc3 == 0.0 && sp3 == [0.0, 0.0, 0.1]);
}

#[test]
fn ctrl92_refusals()
{
	let mut cfg = l2b_cfg(4, Spelling::Legacy);
	cfg.teacher_drop_infeasible = true;
	assert!(cfg.validate_privileged().unwrap_err().contains("needs teacher_privileged"));
	cfg.teacher_privileged = true;
	assert!(cfg.validate_privileged().is_ok());
	let mut off = cfg.clone();
	off.dist_enabled = false;
	assert!(off.validate_privileged().unwrap_err().contains("weather"));
	let mut pid = cfg.clone();
	pid.teacher = 0;
	assert!(pid.validate_privileged().unwrap_err().contains("mpcof"));
	let c = ctbr_student(0, 10, 0x9200);
	assert!(crate::episode_regime::validate_privileged_regime(&c, &pid).unwrap_err().contains("mpcof"));
	assert!(crate::episode_regime::validate_privileged_regime(&c, &cfg).is_ok());
	// ABI 73: privileged + expert_drives is refused (the teacher would fly the true plant).
	let mut bc = cfg.clone();
	bc.expert_drives = true;
	assert!(crate::episode_regime::validate_privileged_regime(&c, &bc).unwrap_err().contains("expert_drives"));
	assert!(crate::episode_regime::validate_ctbr_regime(&c, &bc).unwrap_err().contains("expert_drives"));
	let mut bc_off = bc.clone();
	bc_off.teacher_privileged = false;
	bc_off.teacher_drop_infeasible = false;
	assert!(crate::episode_regime::validate_privileged_regime(&c, &bc_off).is_ok(), "expert_drives alone stays legal");
	let af = AirframeRs::from_cfg(&cfg);
	let p = plant([0.9, 1.0, 1.1, 1.0], MASS as f64);
	assert!(af.teacher(0).arm_privileged(&p, None).is_err(), "PID has no privileged law");
	assert!(af.teacher(4).arm_privileged(&p, None).is_ok());
	let mut bad = p;
	bad.mass = 0.0;
	assert!(af.teacher(4).arm_privileged(&bad, None).is_err(), "no mass ⇒ refused");
}

fn short(cfg: &mut RewardGatedConfigPacked)
{
	cfg.num_rounds = 2;
	cfg.episodes_per_round = 3;
	cfg.steps_per_episode = 300;
	cfg.eval_episodes = 2;
}

/// The trainer: privileged ON moves the cells (the label changed); drop-infeasible on a
/// plant no allocator can hover trains on nothing.
#[test]
fn ctrl92_trainer_privileged_moves_and_drop_infeasible_trains_nothing()
{
	let train = |cfg: &RewardGatedConfigPacked| {
		let mut c = ctbr_student(0, 10, 0x9201);
		let st = dagger_train_inplace_with(&mut c, cfg, [0.0; 3], 92, false);
		(cells_and_stats_digest(&c, Some(&st)), st)
	};
	let mut off = l2b_cfg(4, Spelling::Legacy);
	short(&mut off);
	let mut on = off.clone();
	on.teacher_privileged = true;
	let (d_off, s_off) = train(&off);
	let (d_on, s_on) = train(&on);
	assert!(s_off.iter_cells_written.iter().sum::<usize>() > 0 && s_on.iter_cells_written.iter().sum::<usize>() > 0);
	assert_ne!(d_off, d_on, "the privileged teacher did not change a single label");
	// Every motor at 0.25 of nominal: yaw-sacrifice T/W ≈ 0.5 on every episode.
	let mut hopeless = on.clone();
	hopeless.dist_motor_asym = [0.25; 4];
	hopeless.dist_motor_asym_mag = 0.0;
	hopeless.teacher_drop_infeasible = true;
	let (_, s) = train(&hopeless);
	assert_eq!(s.iter_n_trained.iter().sum::<usize>(), 0, "an infeasible episode was trained on: {:?}", s.iter_n_trained);
	// …and the flag alone on a feasible plant drops nothing.
	let mut feasible = on.clone();
	feasible.teacher_drop_infeasible = true;
	let (d_f, _) = train(&feasible);
	assert_eq!(d_f, d_on, "drop-infeasible dropped a feasible episode");
}

/// One cascade mpcof rival on the abi38 stage-2 episodes with motor 0 worn, optionally
/// privileged, optionally reading the per-episode output.
fn rival(privileged: bool, out: Option<&pyo3::Bound<'_, pyo3::types::PyList>>) -> (f64, f64, f64, f64, f64, f64, f64, f64)
{
	let (q0, w0) = ics();
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	let asym = [0.70, ASYM[1], ASYM[2], ASYM[3]];
	crate::dagger_train::score_classical_baseline(
		4, q0, w0, 600, 5.0,
		true, [0.0; 3], 0.0, 0.1, asym, 0.0107, 0.0, 0.0, 777, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		true, 0.0, s1.init_z.clone(), s1.init_vz.clone(), s1.mass.clone(), s1.collective_frac.clone(),
		2.0, 1.0, 0.25,
		s1.init_x.clone(), s1.init_y.clone(), 1.0, 1.0, 0.5236,
		LAG, true, ROTOR_DRAG, true, 10, 0, None, 0.0, 0.0,
		None, None, 1.0, None, 0.0, None, privileged, out, None,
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

#[test]
fn ctrl92_rival_privileged_row_moves_and_episode_output_is_read_only()
{
	pyo3::prepare_freethreaded_python();
	pyo3::Python::with_gil(|py| {
		let off = rival(false, None);
		let list = pyo3::types::PyList::empty(py);
		let off_l = rival(false, Some(&list));
		let mut h = Fnv::new();
		h.f64s(&[off.0, off.1, off.2, off.3]);
		let mut h2 = Fnv::new();
		h2.f64s(&[off_l.0, off_l.1, off_l.2, off_l.3]);
		assert_eq!(h.0, h2.0, "episode_out changed the row");
		let v: Vec<f64> = list.extract().unwrap();
		assert_eq!(v.len(), 2 * crate::abi38_pins::EPS);
		let mean_err = v.iter().step_by(2).sum::<f64>() / crate::abi38_pins::EPS as f64;
		let stable = v.iter().skip(1).step_by(2).sum::<f64>() / crate::abi38_pins::EPS as f64;
		assert!((mean_err - off.1).abs() < 1e-9 && (stable - off.0).abs() < 1e-12, "episode output != row");
		let on = rival(true, None);
		assert_ne!(on.1.to_bits(), off.1.to_bits(), "the privileged rival flew the same episodes");
		eprintln!("[ctrl92-rival] mpcof err {:.4} stable {:.2} | privileged err {:.4} stable {:.2}", off.1, off.0, on.1, on.0);
	});
}
