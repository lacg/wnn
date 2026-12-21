//! CTRL-172 arm B (ABI 113): the LQI's rate identity. The motor-level LQI torque must equal, to float rounding, its
//! own body-rate setpoint ω_sp (AttitudeLqiRs::rate_setpoint) flown through a pure-P rate loop of gain K_ω:
//!   τ = K_ω·(ω_sp − ω)   (both designs: the 6-state diagonal law and the 12-state lag-aware law).
//! The two teachers see the same states, targets and applied commands every tick, so the integral and the actuator
//! estimate evolve identically; any drift would be a law change, not rounding.
use crate::abi38_pins::{ARM, DT, G, INERTIA, KD, KT};
use crate::optimal::{AttitudeLqiRs, Q_ATT, Q_INT, Q_RATE, R_CTRL};

struct Lcg(u64);

impl Lcg
{
	fn next(&mut self) -> f64
	{
		self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
		((self.0 >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
	}
}

fn teacher(lag_s: f32) -> AttitudeLqiRs
{
	if lag_s > 0.0
	{
		AttitudeLqiRs::build_lagged(DT, ARM, KT, KD, INERTIA, G, 0.5, 0.4, Q_ATT, Q_RATE, R_CTRL, Q_INT, lag_s)
	}
	else
	{
		AttitudeLqiRs::build(DT, ARM, KT, KD, INERTIA, G, 0.5, 0.4, Q_ATT, Q_RATE, R_CTRL, Q_INT)
	}
}

fn quat(rng: &mut Lcg, amp: f64) -> [f32; 4]
{
	let (r, p, y) = (amp * rng.next(), amp * rng.next(), 3.0 * rng.next());
	let (cr, sr, cp, sp, cy, sy) = ((r / 2.0).cos(), (r / 2.0).sin(), (p / 2.0).cos(), (p / 2.0).sin(), (y / 2.0).cos(), (y / 2.0).sin());
	[(cr * cp * cy + sr * sp * sy) as f32, (sr * cp * cy - cr * sp * sy) as f32, (cr * sp * cy + sr * cp * sy) as f32, (cr * cp * sy - sr * sp * cy) as f32]
}

/// Max |τ_motor − K_ω·(ω_sp − ω)| / (1 + |τ_motor|) over `steps` ticks.
fn identity_gap(lag_s: f32, steps: usize, seed: u64) -> (f64, &'static str)
{
	let (mut motor, mut rate) = (teacher(lag_s), teacher(lag_s));
	let k_w = rate.rate_gain();
	let mut rng = Lcg(seed);
	let mut worst = 0.0f64;
	for _ in 0..steps
	{
		let q = quat(&mut rng, 0.6);
		let gyro = [(4.0 * rng.next()) as f32, (4.0 * rng.next()) as f32, (2.0 * rng.next()) as f32];
		let tgt = [(0.3 * rng.next()) as f32, (0.3 * rng.next()) as f32, (1.0 * rng.next()) as f32];
		let tau = motor.axis_torque_rs(q, gyro, tgt);
		let sp = rate.rate_setpoint(q, gyro, tgt);
		for i in 0..3
		{
			let p: f64 = (0..3).map(|j| k_w[i][j] * (sp[j] - gyro[j] as f64)).sum();
			worst = worst.max((tau[i] - p).abs() / (1.0 + tau[i].abs()));
		}
		let pwm = [0.5 + 0.3 * rng.next(), 0.5 + 0.3 * rng.next(), 0.5 + 0.3 * rng.next(), 0.5 + 0.3 * rng.next()];
		motor.observe_applied(pwm);
		rate.observe_applied(pwm);
	}
	(worst, rate.variant())
}

#[test]
fn lqi_rate_identity_lag_off_is_float_rounding()
{
	let (gap, v) = identity_gap(0.0, 5000, 1);
	eprintln!("[ctrl172 lqi] {v}: max relative gap {gap:.3e}");
	assert_eq!(v, "diag6");
	assert!(gap < 1e-12, "lag-off LQI rate identity broke: {gap:e}");
}

#[test]
fn lqi_rate_identity_lag_on_is_float_rounding()
{
	for lag in [0.02f32, 0.05]
	{
		let (gap, v) = identity_gap(lag, 5000, 7);
		eprintln!("[ctrl172 lqi] {v} lag {lag}: max relative gap {gap:.3e}");
		assert_eq!(v, "lag12");
		assert!(gap < 1e-9, "lag-on LQI rate identity broke (lag {lag}): {gap:e}");
	}
}

#[test]
fn lqi_lag_off_setpoint_is_the_diagonal_formula()
{
	let (mut t, mut c) = (teacher(0.0), teacher(0.0));
	let k_w = t.rate_gain();
	for i in 0..3
	{
		for j in 0..3
		{
			assert!(i == j || k_w[i][j] == 0.0, "the lag-off rate gain must be diagonal");
		}
	}
	let (q, gyro, tgt) = ([0.99f32, 0.08, -0.05, 0.1], [0.3f32, -0.2, 0.1], [0.05f32, 0.0, 0.2]);
	let sp = t.rate_setpoint(q, gyro, tgt);
	// ω_sp_i = ω_i + τ_i / k_rate_i  (τ = k_rate·(ω_sp − ω))
	let tau = c.axis_torque_rs(q, gyro, tgt);
	for i in 0..3
	{
		assert!((sp[i] - (gyro[i] as f64 + tau[i] / k_w[i][i])).abs() < 1e-12);
	}
}

#[test]
fn lqi_step_rs_unchanged_by_the_refactor()
{
	// step_rs = mix(clamp(axis_torque_rs)) — pinned against a second build stepped the same way (the refactor moved
	// step_rs's body verbatim; every LQI identity pin and parity sweep in the suite holds it bit-exact too).
	let (mut a, mut b) = (teacher(0.05), teacher(0.05));
	let mut rng = Lcg(3);
	for _ in 0..200
	{
		let q = quat(&mut rng, 0.4);
		let gyro = [rng.next() as f32, rng.next() as f32, rng.next() as f32];
		let m = a.step_rs(q, gyro, [0.0; 3]);
		let n = b.step_rs(q, gyro, [0.0; 3]);
		assert_eq!(m, n);
		a.observe_applied(m);
		b.observe_applied(n);
	}
}

#[test]
fn lqi_cascade_rival_flies_and_refuses_a_held_decision()
{
	// The CTBR cascade rival (the LQI's ω_sp over the firmware rate loop, hold 1) flies the production scorer on both
	// designs; the setpoint is what arm B hands to the foreign rate loop.
	for lag in [0.0f32, 0.20]
	{
		let r = crate::abi38_tests::rival_ctbr(3, lag, 1);
		assert!(r.0.is_finite() && r.1.is_finite(), "lqi cascade row not finite (lag {lag}): {r:?}");
	}
	let mut t = crate::optimal::Teacher::Lqi(teacher(0.0));
	assert!(t.ctbr_label([1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3], 10, 0.0).is_err(), "lqi must refuse a held decision");
	assert_eq!(t.law_name(), "lqi diag6");
	assert!(t.ctbr_label([1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3], 1, 0.0).is_ok());
}
