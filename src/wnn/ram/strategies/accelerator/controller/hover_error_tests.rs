//! CTRL-215: the classical rivals' hover thrust error. Factor 1 is the shipped flight bit for bit, the draws are ignored unless asked for, and
//! an error reaches the flight of the three rivals it is defined for.

use crate::abi38_pins::*;
use crate::fair_pilot::FairPilot;
use crate::fair_rival::{CascadeGains, FairLaw, FairRival, GeometricGains, OuterGains};
use crate::hover_error::HoverError;
use crate::rival_probe::RivalProbe;

const G: f64 = 9.81;
const DT: f64 = 1e-3;

fn hover() -> f64
{
	crate::dagger_train::nominal_hover_pwm(PID_HOVER_N, 0.0, G as f32, KT)
}

/// The assumed command is the exact one times (1 + c), at level and with a tilt feed-forward; exactly 0 more at c = 0.
#[test]
fn the_whole_feed_forward_is_multiplied()
{
	let mut e = HoverError::new(0.694);
	assert_eq!(e.shift(0.05), 0.0);
	for c in [-0.1f32, 0.07]
	{
		e.begin_episode(c);
		for ff in [0.0, 0.05]
		{
			assert!((0.694 + ff + e.shift(ff) - (0.694 + ff) * (1.0 + c as f64)).abs() < 1e-15);
		}
	}
}

#[derive(Clone, Copy, Debug)]
enum Rival
{
	Mpcof,
	Fair(FairLaw),
}

const RIVALS: [Rival; 3] = [
	Rival::Mpcof,
	Rival::Fair(FairLaw::Pid(CascadeGains { att_kp: 1.0, att_ki: 1.0, yaw_kp: 1.0, rate: 1.0 })),
	Rival::Fair(FairLaw::GeometricRate(GeometricGains { omega: 6.0, zeta: 1.0, ki_ratio: 0.1, yaw_omega: 2.0 }, 1.0)),
];

impl Rival
{
	fn probe(self) -> RivalProbe
	{
		let p = RivalProbe::measure_only().with_bias_comp();
		let Rival::Fair(law) = self
		else
		{
			return p;
		};
		let outer = OuterGains { omega: 2.0, zeta: 1.0, ki_ratio: 0.1, lead_s: 0.0, rate_ff: 0.0, drag: true, every: 10 };
		p.with_fair(FairPilot::new(FairRival { outer, law }, crate::fair_rival_tests::plant()).unwrap())
	}

	/// (teacher, outer hold) of the scorer call.
	fn call(self) -> (u8, usize)
	{
		if let Rival::Mpcof = self { (4, 10) } else { (0, 0) }
	}
}

/// The abi38 stage-2 fixture with every episode's thrust fraction set to `frac`.
fn fly(rival: Rival, frac: f32, probe: &mut RivalProbe) -> [u64; 8]
{
	let (q0, w0) = ics();
	let s1 = stage2();
	let (teacher, hold) = rival.call();
	let r = crate::dagger_train::score_classical_baseline_probed(
		teacher, q0, w0, 2000, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G as f32, DT as f32,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		true, 0.0, s1.init_z.clone(), s1.init_vz.clone(), s1.mass.clone(), vec![frac; s1.collective_frac.len()],
		2.0, 1.0, 0.25,
		s1.init_x.clone(), s1.init_y.clone(), 1.0, 1.0, 0.5236,
		0.20, true, 0.0, true, hold,
		1, (0.0, 0.0), crate::stress_opts::StressKwargs::OFF, None, (0.0, None), None,
		Some(probe), &None, None, None,
	)
	.map(crate::dagger_train::rival_first8)
	.unwrap();
	[r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7].map(f64::to_bits)
}

#[test]
fn factor_one_is_the_shipped_flight_and_an_error_reaches_the_flight()
{
	for rival in RIVALS
	{
		let shipped = fly(rival, 0.0, &mut rival.probe());
		assert_eq!(shipped, fly(rival, 0.08, &mut rival.probe()), "{rival:?}: the draws are ignored unless asked for");
		let mut p = rival.probe().with_hover_error(hover());
		assert_eq!(shipped, fly(rival, 0.0, &mut p), "{rival:?}: factor 1 must be the shipped flight");
		let (up, down) = (fly(rival, 0.08, &mut p), fly(rival, -0.08, &mut p));
		assert!(up != shipped && down != shipped && up != down, "{rival:?}: the error never reached the flight");
		assert_eq!(shipped, fly(rival, 0.0, &mut p), "{rival:?}: an error outlives its flight");
	}
}

/// Only a rival whose thrust is a feed-forward from a hover command has one to be wrong.
#[test]
fn the_laws_without_a_hover_command_are_refused()
{
	let outer = OuterGains { omega: 1.0, zeta: 1.0, ki_ratio: 0.0, lead_s: 0.0, rate_ff: 0.0, drag: false, every: 10 };
	let g = GeometricGains { omega: 12.0, zeta: 0.8, ki_ratio: 0.1, yaw_omega: 5.0 };
	for (law, has) in [(FairLaw::GeometricRate(g, 1.0), true), (FairLaw::GeometricMoment(g), false), (FairLaw::Firmware, false)]
	{
		assert_eq!(FairRival { outer, law }.assumes_hover_command(), has, "{law:?}");
	}
}
