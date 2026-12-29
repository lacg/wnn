//! CTRL-204: the fair rivals. (1) the laws' signs against the plant's own torque map, (2) the outer loop, (3) each controller
//! flies the abi38 stage-2 fixture, holds it, and is reached only when asked for (probe_off_is_the_shipped_scorer pins "off").

use crate::fair_outer::FairOuter;
use crate::fair_pilot::{FairPilot, NominalPlant};
use crate::fair_rival::{CascadeGains, FairLaw, FairRival, GeometricGains, OuterGains};
use crate::firmware_position::FirmwarePosition;
use crate::geometric_att::{errors, rot_zyx, GeometricAtt};
use crate::rival_probe::RivalProbe;

const G: f64 = 9.81;
const DT: f64 = 1e-3;
const OUTER: OuterGains = OuterGains { omega: 2.0, zeta: 1.0, ki_ratio: 0.1, lead_s: 0.0, rate_ff: 0.0, drag: true, every: 10 };
const GEO: GeometricGains = GeometricGains { omega: 12.0, zeta: 0.8, ki_ratio: 0.1, yaw_omega: 5.0 };
const SHIPPED: CascadeGains = CascadeGains { att_kp: 1.0, att_ki: 1.0, yaw_kp: 1.0, rate: 1.0 };

pub(crate) fn plant() -> NominalPlant
{
	use crate::abi38_pins::{ARM, INERTIA, KD, KT, PID_ATT, PID_ATT_HZ, PID_HOVER_N, PID_LPF_HZ, PID_OUT_LIMIT_N, PID_RATE};
	NominalPlant {
		dt: DT, gravity: G, hover_n: PID_HOVER_N, hover_pwm: (PID_HOVER_N / KT as f64).sqrt(), k_thrust: KT as f64, k_drag: KD as f64, arm: ARM as f64,
		inertia: INERTIA.map(|x| x as f64), rotor_drag: 0.0, max_tilt: 0.5236, pid_att: PID_ATT, pid_rate: PID_RATE, pid_out_limit_n: PID_OUT_LIMIT_N,
		pid_hz: PID_ATT_HZ, pid_lpf_hz: PID_LPF_HZ,
	}
}

#[test]
fn rotation_error_is_the_small_angle_difference()
{
	let (e, w) = errors(&rot_zyx(0.02, -0.03, 0.01), &rot_zyx(0.0, 0.0, 0.0), [0.1, 0.2, 0.3]);
	for (got, want) in e.iter().zip([0.02, -0.03, 0.01])
	{
		assert!((got - want).abs() < 1e-3, "{e:?}");
	}
	assert!((w[0] - 0.1).abs() < 0.02 && (w[1] - 0.2).abs() < 0.02 && (w[2] - 0.3).abs() < 0.02, "{w:?}");
}

/// Rolled right / pitched up / yawed left with no target: every moment pushes back, and holds nothing at zero error.
#[test]
fn moment_opposes_the_error_and_vanishes_without_one()
{
	let p = plant();
	let mut g = GeometricAtt::new(GEO, p.inertia, [1.0; 3], 2.0 * DT);
	let level = rot_zyx(0.0, 0.0, 0.0);
	assert_eq!(g.moment(&level, &level, [0.0; 3], [0.0; 3]).map(f64::abs), [0.0; 3]);
	let m = g.moment(&rot_zyx(0.1, 0.1, 0.1), &level, [0.0; 3], [0.0; 3]);
	assert!(m.iter().all(|x| *x < 0.0), "{m:?}");
}

/// The path's drag and acceleration, position and velocity errors all tip the drone towards +x (pitch > 0) and +y (roll < 0).
#[test]
fn outer_signs_and_integral()
{
	let mut o = FairOuter::new(OUTER, G, 0.6, 0.0, DT).unwrap();
	let c = o.decide(None, [-0.1, -0.1, 0.0, 0.0, 0.0, 0.0], 0.0);
	assert!(c.tilt.pitch > 0.0 && c.tilt.roll < 0.0, "{c:?}");
	for _ in 0..200
	{
		o.decide(None, [-0.1, -0.1, 0.0, 0.0, 0.0, 0.0], 0.0);
	}
	let d = o.decide(None, [-0.1, -0.1, 0.0, 0.0, 0.0, 0.0], 0.0);
	assert!(d.tilt.pitch > c.tilt.pitch && d.tilt.roll < c.tilt.roll, "the integral adds to the push");
	o.reset();
	assert_eq!(o.decide(None, [0.0; 6], 0.0).tilt.pitch, 0.0);
}

/// The stock loop: 0.1 m behind in x asks 0.2 m/s, 5 deg of nose-down (pitch > 0 here), capped at 20 deg; hover feed-forward 30000 counts.
#[test]
fn firmware_position_numbers()
{
	let ([roll, pitch], f) = FirmwarePosition::default().decide([0.1, 0.0, 0.0], [0.0; 3], 0.0, 0.2);
	assert!((pitch.to_degrees() - 5.002).abs() < 1e-9 && roll == 0.0, "{pitch} {roll}");
	assert!((f - 0.2 * 30000.0 / 65535.0).abs() < 1e-12);
	let ([roll, pitch], _) = FirmwarePosition::default().decide([9.0, 9.0, 0.0], [0.0; 3], 0.0, 0.2);
	assert!((pitch.to_degrees() - 20.0).abs() < 1e-9 && (roll.to_degrees() + 20.0).abs() < 1e-9);
	let ([roll, pitch], _) = FirmwarePosition::default().decide([0.1, 0.0, 0.0], [0.0; 3], std::f64::consts::FRAC_PI_2, 0.2);
	assert!(pitch.abs() < 1e-9 && roll > 0.0, "yawed +90 deg, +x is on the right: roll > 0, got {roll} {pitch}");
}

/// A long motor-level flight on the abi38 fixture with `probe`: (survival-style first8 tuple).
fn fly(probe: Option<&mut RivalProbe>) -> pyo3::PyResult<[f64; 8]>
{
	fly_as(0, 0, probe)
}

/// The same flight by the MPCOF cascade over the rate PID, one decision per 10 ms (sideways_integral_tests.rs).
pub(crate) fn fly_cascade(probe: Option<&mut RivalProbe>) -> pyo3::PyResult<[f64; 8]>
{
	fly_as(4, 10, probe)
}

fn fly_as(teacher: u8, hold: usize, probe: Option<&mut RivalProbe>) -> pyo3::PyResult<[f64; 8]>
{
	use crate::abi38_pins::*;
	let (q0, w0) = ics();
	let s1 = stage2();
	crate::dagger_train::score_classical_baseline_probed(
		teacher, q0, w0, 3000, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		true, 0.0, s1.init_z.clone(), s1.init_vz.clone(), s1.mass.clone(), s1.collective_frac.clone(),
		2.0, 1.0, 0.25,
		s1.init_x.clone(), s1.init_y.clone(), 1.0, 1.0, 0.5236,
		0.20, true, 0.0, true, hold,
		0, (0.0, 0.0), crate::stress_opts::StressKwargs::OFF, None, (0.0, None), None,
		probe, &None, None, None,
	)
	.map(crate::dagger_train::rival_first8)
	.map(|t| [t.0, t.1, t.2, t.3, t.4, t.5, t.6, t.7])
}

fn laws() -> [FairLaw; 4]
{
	[FairLaw::Pid(SHIPPED), FairLaw::GeometricMoment(GEO), FairLaw::GeometricRate(GEO, 1.0), FairLaw::Firmware]
}

fn probe(law: FairLaw) -> RivalProbe
{
	RivalProbe::measure_only().with_bias_comp().with_fair(FairPilot::new(FairRival { outer: OUTER, law }, plant()).unwrap())
}

/// Every law keeps every episode upright, differs from the shipped PID, and is a pure function of its inputs (reset is complete).
#[test]
fn each_law_flies_the_fixture()
{
	let shipped = fly(None).unwrap();
	for law in laws()
	{
		let mut p = probe(law);
		let a = fly(Some(&mut p)).unwrap();
		println!("{law:?}\n  {a:?}\n  shipped {shipped:?}");
		assert!(a.iter().all(|v| v.is_finite()));
		assert_ne!(a.map(f64::to_bits), shipped.map(f64::to_bits), "{law:?} never reached the flight");
		assert_eq!(a.map(f64::to_bits), fly(Some(&mut p)).unwrap().map(f64::to_bits), "{law:?}: state survives the episode reset");
		let r = p.report();
		assert!(r.hold_abs.iter().all(|v| *v < 0.2), "{law:?} does not hold level: {r:?}");
	}
}
