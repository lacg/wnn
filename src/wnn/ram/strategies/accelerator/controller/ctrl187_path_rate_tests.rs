//! CTRL-187 (27/12/2026): the calm term measured against the rate the target path needs (path_rate.rs). On a hold it is
//! CTRL-185's term bit for bit; an aircraft that turns exactly as the path needs earns all of it.

use crate::heading_term::HeadingTerm;
use crate::bank_reward_env::BankRewardEnv;
use crate::binary_credit::BinaryCredit;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::path_rate::{path_axis_rate, rate_error};
use crate::rate_term::{RateAgainst, RateTerm};
use crate::ref_table::RefTable;
use crate::ref_traj::{Fig8, RefTraj};
use crate::reward_writes::{teacher_free_regime, StudentFlight};
use crate::sf_reward::roll_pitch_rate;
use ram_core::learn::PerturbEnv;
use ram_core::neuron_memory::QUAD_WEIGHTED;

const G: f32 = 9.81;
const DT: f32 = 0.001;

/// z_path from the f64 definition.
fn axis(t: &RefTraj, s: f64) -> [f64; 3]
{
	let a = t.sample(s).a;
	let n = (a[0] * a[0] + a[1] * a[1] + 9.81f64 * 9.81).sqrt();
	[a[0] / n, a[1] / n, 9.81 / n]
}

/// The table's rate is the derivative of the path's thrust axis, over whole laps and the ramp; it is tangent to the axis.
#[test]
fn ctrl187_path_rate_is_the_derivative_of_the_thrust_axis()
{
	for (period, peak) in [(3.5, 1.5), (5.5, 0.4), (15.0, 0.02)]
	{
		let traj = RefTraj::Fig8(Fig8::test(period, 1.0).unwrap());
		let tab = RefTable::build(&traj, 6000, DT as f64, 150);
		let mut top = 0f64;
		for k in (10..6000).step_by(7).filter(|k| (*k as i64 - 1000).abs() > 10)
		{
			let (s, h) = (k as f64 * 0.001, 1e-4);
			let (a, b, z) = (axis(&traj, s - h), axis(&traj, s + h), axis(&traj, s));
			let got = path_axis_rate(&tab, k, DT, G).map(|x| x as f64);
			for i in 0..3
			{
				let want = (b[i] - a[i]) / (2.0 * h);
				assert!((got[i] - want).abs() < 5e-3, "T {period} row {k} axis {i}: {} vs {want}", got[i]);
			}
			assert!((0..3).map(|i| got[i] * z[i]).sum::<f64>().abs() < 1e-5);
			top = top.max(got.iter().map(|x| x * x).sum::<f64>().sqrt());
		}
		assert!(top > peak, "T {period}: vacuous, the path's peak rate is {top}");
	}
}

fn quat(roll: f64, pitch: f64, yaw: f64) -> [f32; 4]
{
	let ((sr, cr), (sp, cp), (sy, cy)) = ((roll / 2.0).sin_cos(), (pitch / 2.0).sin_cos(), (yaw / 2.0).sin_cos());
	[cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy].map(|x| x as f32)
}

/// World ż of a body turning at `om`, by moving the attitude itself (q ← q ⊗ (1, om·h/2)): independent of `rate_error`.
fn axis_rate(q: [f32; 4], om: [f32; 3]) -> [f32; 3]
{
	let z = |q: [f64; 4]| {
		let n = q.iter().map(|x| x * x).sum::<f64>();
		let [w, x, y, z] = q;
		[2.0 * (x * z + w * y) / n, 2.0 * (y * z - w * x) / n, (w * w - x * x - y * y + z * z) / n]
	};
	let turned = |h: f64| {
		let [w, x, y, z] = q.map(|v| v as f64);
		let [a, b, c] = om.map(|v| v as f64 * h / 2.0);
		[w - x * a - y * b - z * c, x + w * a + y * c - z * b, y + w * b + z * a - x * c, z + w * c + x * b - y * a]
	};
	let (p, m) = (z(turned(1e-5)), z(turned(-1e-5)));
	[0, 1, 2].map(|i| ((p[i] - m[i]) / 2e-5) as f32)
}

/// Turning exactly as the path needs costs nothing at any attitude and heading, whatever the yaw rate; otherwise the error is the
/// distance of the two axis rates.
#[test]
fn ctrl187_rate_error_is_the_distance_from_the_path_rate()
{
	for (r, p, y) in [(0.0, 0.0, 0.0), (0.5, -0.3, 0.0), (-0.7, 0.4, 2.0), (0.2, 0.8, -3.0)]
	{
		let q = quat(r, p, y);
		let om = [1.3f32, -0.8, 2.5];
		let own = axis_rate(q, om);
		assert!(rate_error(om, q, own) < 1e-3, "{r} {p} {y}: {}", rate_error(om, q, own));
		let other = [own[0] + 0.3, own[1] - 0.4, own[2]];
		assert!((rate_error(om, q, other) - 0.5).abs() < 1e-3);
		assert_eq!(rate_error(om, q, [0.0; 3]).to_bits(), roll_pitch_rate(om).to_bits(), "no path rate: the rate itself");
	}
	let hold = RefTable::build(&RefTraj::Hold, 100, DT as f64, 150);
	assert!((0..=250).all(|k| path_axis_rate(&hold, k, DT, G).iter().all(|x| *x == 0.0)));
}

fn term(against: RateAgainst) -> Option<RateTerm>
{
	RateTerm::new(1.0, 0.3, against).expect("a valid term")
}

/// In flight without a reference the two terms pay the same bits; the names are refused loudly.
#[test]
fn ctrl187_a_hold_pays_the_same_bits()
{
	let c = rw_student(QUAD_WEIGHTED, 0x1870);
	let free = teacher_free_regime(&c, &rw_cfg(), 600).unwrap();
	let fly = |rate| BankRewardEnv { c: &c, flight: StudentFlight { cfg: &free, tilt_rad: 10f64.to_radians(), steps: 600, stop_at_loss: true, heading: HeadingTerm::plain(3.0), rate, near: None, lean: None }, num_out: 4 * c.levels_per_motor(), delta: 0.25, credit: BinaryCredit::Window }.rollout(11, 22, 1).0;
	let (none, rest, path) = (fly(None), fly(term(RateAgainst::Rest)), fly(term(RateAgainst::Path)));
	assert_eq!(rest.ret.to_bits(), path.ret.to_bits());
	assert!(rest.ret > none.ret);
	assert_eq!((RateAgainst::parse("rest"), RateAgainst::parse("path")), (Ok(RateAgainst::Rest), Ok(RateAgainst::Path)));
	assert!(RateAgainst::parse("teacher").unwrap_err().contains("rate_against"));
}
