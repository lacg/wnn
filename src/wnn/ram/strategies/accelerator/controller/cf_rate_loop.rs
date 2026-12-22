//! CTRL-175 (ABI 116): Crazyflow's Mellinger body-rate loop at its own 500 Hz, the command held between ticks (control/mellinger/control.py
//! `_attitude2force_torque` + `force_torque2rotor_vel`), the inner loop of the report-only arm B:
//! PURE (XB1, amendment A1: kR = ki_m = 0) or as SHIPPED (XB1s: the attitude terms level the vehicle at its
//! current yaw). STRICT f32, twin of shaders/crazyflow.metal cf_rate_command.

use ram_core::det_math::{atan2_det, cos_det, sin_det, PI_F, TWO_PI_F};

use crate::cf_nominal::CfNominal;
use crate::cf_plant::{as_matrix, clip, compose};

#[derive(Clone, Copy, Debug)]
pub(crate) struct CfRateLoop
{
	/// The attitude terms (kR, ki_m) as shipped.
	leveller: bool,
	prev_sp: [f32; 3],
	prev_w: [f32; 3],
	int: [f32; 3],
	/// Physics steps since the last tick (0 = tick now) and the rotor command it holds (rpm).
	age: u32,
	held: [f32; 4],
}

/// `torque @ mixing_matrix`: one value per motor.
fn mix(t: [f32; 3]) -> [f32; 4]
{
	[-t[0] - t[1] - t[2], -t[0] + t[1] + t[2], t[0] + t[1] - t[2], t[0] - t[1] + t[2]]
}

/// scipy as_euler("xyz")[2] of a unit (x, y, z, w).
fn yaw_xyz(q: [f32; 4]) -> f32
{
	let (a, b, c, d) = (q[3] - q[1], q[0] + q[2], q[1] + q[3], q[2] - q[0]);
	let pitch2 = 2.0 * atan2_det((c * c + d * d).sqrt(), (a * a + b * b).sqrt());
	if pitch2.abs() <= 1e-7 || (pitch2 - PI_F).abs() <= 1e-7
	{
		return 0.0;
	}
	let s = atan2_det(b, a) + atan2_det(d, c);
	let u = s + PI_F;
	(u - TWO_PI_F * (u / TWO_PI_F).floor()) - PI_F
}

/// The vee of (R_desᵀR − RᵀR_des) with R_des = level at the current yaw.
fn attitude_error(q: [f32; 4]) -> [f32; 3]
{
	let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
	let u = q.map(|c| c / n);
	let h = yaw_xyz(u) / 2.0;
	let m = as_matrix(compose([0.0, 0.0, -sin_det(h), cos_det(h)], u));
	[m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]]
}

impl CfRateLoop
{
	/// Episode start: integrators and previous values zero (Sim.reset).
	pub(crate) fn new(leveller: bool) -> Self
	{
		Self { leveller, prev_sp: [0.0; 3], prev_w: [0.0; 3], int: [0.0; 3], age: 0, held: [0.0; 4] }
	}

	/// The rotor command (rpm) of this physics step: a new one on the loop's tick, else the held one.
	pub(crate) fn command(&mut self, n: &CfNominal, q: [f32; 4], w: [f32; 3], sp: [f32; 3], thrust: f32) -> [f32; 4]
	{
		if self.age == 0
		{
			self.held = self.tick(n, q, w, sp, thrust);
		}
		self.age = (self.age + 1) % n.rate_every;
		self.held
	}

	/// One tick for the body rates `sp` and the collective `thrust` (N).
	fn tick(&mut self, n: &CfNominal, q: [f32; 4], w: [f32; 3], sp: [f32; 3], thrust: f32) -> [f32; 4]
	{
		let mut t = self.torque_pwm(n, q, w, sp);
		if !(thrust > 0.0)
		{
			t = [0.0; 3];
			self.int = [0.0; 3];
		}
		let base = thrust / 4.0 / n.thrust_max * n.pwm_max;
		let forces = mix([t[0] / 2.0, t[1] / 2.0, t[2]]).map(|m| (base + m) / n.pwm_max * n.thrust_max);
		rotor_command(n, forces)
	}

	fn torque_pwm(&mut self, n: &CfNominal, q: [f32; 4], w: [f32; 3], sp: [f32; 3]) -> [f32; 3]
	{
		let e_r = if self.leveller { attitude_error(q) } else { [0.0; 3] };
		let (ps, pw) = (self.prev_sp, self.prev_w);
		self.prev_sp = sp;
		self.prev_w = w;
		std::array::from_fn(|a| {
			let d = if a == 2 { 0.0 } else { ((sp[a] - ps[a]) - (w[a] - pw[a])) / n.rate_dt };
			let mut u = n.k_w[a] * (sp[a] - w[a]);
			if self.leveller
			{
				self.int[a] = clip(self.int[a] - e_r[a] * n.rate_dt, -n.int_max[a], n.int_max[a]);
				u = -n.k_r[a] * e_r[a] + u + n.k_i[a] * self.int[a];
			}
			clip(u + n.k_d[a] * d, -n.torque_pwm_max, n.torque_pwm_max)
		})
	}
}

/// Motor forces → SI force / torque → force_torque2rotor_vel (off below thrust_min, the excess over
/// thrust_max taken from every motor, the un-worn curve inverted).
fn rotor_command(n: &CfNominal, f: [f32; 4]) -> [f32; 4]
{
	let tx = (-f[0] - f[1] + f[2] + f[3]) * n.arm;
	let ty = (-f[0] + f[1] + f[2] - f[3]) * n.arm;
	let tz = (-f[0] + f[1] - f[2] + f[3]) * n.thrust2torque;
	let total = f[0] + f[1] + f[2] + f[3];
	let per = mix([tx * (1.0 / n.arm), ty * (1.0 / n.arm), tz * (1.0 / n.thrust2torque)]);
	let m = per.map(|t| (t + total) / 4.0).map(|v| if v < n.thrust_min { 0.0 } else { v });
	let mut top = m[0];
	for v in &m[1..]
	{
		top = if *v > top { *v } else { top };
	}
	let over = if top - n.thrust_max > 0.0 { top - n.thrust_max } else { 0.0 };
	let [c, b, a] = n.curve;
	m.map(|v| if v - over < 0.0 { 0.0 } else { v - over })
		.map(|v| (-b + (b * b - 4.0 * a * (c - v)).sqrt()) / (2.0 * a))
}
