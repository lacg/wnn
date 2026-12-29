//! CTRL-219: the load-transient battery and the firmware's voltage compensation, Sanchez Roncero 2026 (arXiv 2609.37316) Sec. III-B/C and
//! Table II, on the same vehicle (Crazyflie 2.1 Brushless). The published numbers are used as printed.
//!
//! One physics step (dt), for the command c in [0, 1] (c = rotor speed asked for / rotor speed at full thrust, our pwm):
//!   nu = v_full c^(1/beta)                    the voltage that holds this speed, the inverse of Omega_ss = alpha (u V)^beta
//!   u  = clip(nu/Vc - max(0, max nu/Vc - 1))  Eq. (5): duty from the FILTERED voltage Vc, common desaturation
//!   V  every 10 ms from Eqs. (6)-(7), L = sum u^1.25, L_Omega = sum (Omega/2900)^2
//!   w* = (u V / v_full)^beta                  the speed the motors settle at on the TRUE voltage V
//!   Vc <- a Vc + (1 - a) V                    a = 0.99 per 2 ms firmware tick
//! The motor lag then runs on w*. Vc = V gives w* = c until the duty is full: compensation hides the battery until it saturates.
//!
//! FULL_SPEED: the speed at our full thrust, 0.2 N per motor (the paper's "Stock" force scale and our THRUST_MAX), from the thrust curve of
//! Graefe 2026 (arXiv 2603.05944) Eq. (9), F = -0.23 x^3 + 0.562 x^2 - 0.043 x with x = Omega/2900: F(0.7811) = 0.2 N. Our plant squares the
//! speed instead of that cubic. A vehicle with another full thrust has no published numbers here and is refused.
//!
//! Strict f32, + - x / sqrt and det_math's pow only: shaders/ordinary_day.metal is the bit-for-bit twin.

use ram_core::det_math::pow_det;

/// Constants of one episode in the kernel's record, in this order.
pub(crate) const BATTERY_CONSTS: usize = 19;

const ALPHA: f64 = 880.35;
const BETA: f64 = 0.802;
const V0: f64 = 4.20;
const V_MIN: f64 = 2.80;
const V_MAX: f64 = 4.25;
const KQ: f64 = 7.0212e-4;
const KD: f64 = 0.03955847;
const KR: f64 = 0.10180777;
const KZ: f64 = 0.04198630;
const KH: f64 = 0.02943918;
const TAU_D: f64 = 0.10;
const TAU_R: f64 = 0.02;
const TAU_Z: f64 = 6.0;
const TAU_H: f64 = 0.30;
const UPDATE_S: f64 = 0.01;
const REF_SPEED: f64 = 2900.0;
const FULL_SPEED: f64 = 0.7811 * REF_SPEED;
const FIRMWARE_TICK_S: f64 = 0.002;
const FIRMWARE_WEIGHT: f64 = 0.99;
/// The full thrust per motor the numbers belong to (N).
pub(crate) const FULL_THRUST_N: f32 = 0.2;

/// The battery's constants at one physics step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Battery
{
	v0: f32,
	v_min: f32,
	v_max: f32,
	/// Volts per unit of accumulated load: q itself is carried in volts' cause, sum of L dt.
	k: [f32; 5], // kq, kd, kr, kz, kh
	a: [f32; 4], // d, r, z, h
	update_s: f32,
	firmware_a: f32,
	every: u32,
	v_full: f32,
	inv_beta: f32,
	beta: f32,
	/// Rotor speed at c = 1 over the reference speed.
	speed_ratio: f32,
}

/// The battery and the compensation filter through one flight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BatteryState
{
	q: f32,
	z: [f32; 4], // d, r, z, h
	v: f32,
	vc: f32,
	tick: u32,
}

impl BatteryState
{
	/// The terminal voltage (V).
	#[cfg(test)]
	pub(crate) fn volts(&self) -> f32
	{
		self.v
	}
}

impl Battery
{
	pub(crate) fn new(dt: f32) -> Result<Battery, String>
	{
		let dt = dt as f64;
		let every = (UPDATE_S / dt).round();
		if !(dt > 0.0 && dt <= UPDATE_S && (every * dt - UPDATE_S).abs() < 1e-6)
		{
			return Err(format!("ordinary_day: the battery updates every 10 ms, which physics step {dt} s does not divide"));
		}
		let decay = |tau: f64| (-UPDATE_S / tau).exp() as f32;
		Ok(Battery {
			v0: V0 as f32,
			v_min: V_MIN as f32,
			v_max: V_MAX as f32,
			k: [KQ, KD, KR, KZ, KH].map(|v| v as f32),
			a: [decay(TAU_D), decay(TAU_R), decay(TAU_Z), decay(TAU_H)],
			update_s: UPDATE_S as f32,
			firmware_a: FIRMWARE_WEIGHT.powf(dt / FIRMWARE_TICK_S) as f32,
			every: every as u32,
			v_full: (FULL_SPEED / ALPHA).powf(1.0 / BETA) as f32,
			inv_beta: (1.0 / BETA) as f32,
			beta: BETA as f32,
			speed_ratio: (FULL_SPEED / REF_SPEED) as f32,
		})
	}

	/// At rest on the pack's reset voltage: q = (V0 - Vreset)/kq, z = 0, Vc = Vreset.
	pub(crate) fn start(&self, v_reset: f32) -> BatteryState
	{
		BatteryState { q: (self.v0 - v_reset) / self.k[0], z: [0.0; 4], v: v_reset, vc: v_reset, tick: 0 }
	}

	/// The kernel's record (BATTERY_CONSTS floats).
	pub(crate) fn flat(&self) -> [f32; BATTERY_CONSTS]
	{
		let (k, a) = (self.k, self.a);
		[
			self.v0, self.v_min, self.v_max, k[0], k[1], k[2], k[3], k[4], a[0], a[1], a[2], a[3], self.update_s, self.firmware_a,
			self.every as f32, self.v_full, self.inv_beta, self.beta, self.speed_ratio,
		]
	}

	/// One physics step: the settled speed of each motor for command `cmd`, the rotors turning at `w` (None on a flight's first step: they already
	/// turn at what they are asked for).
	pub(crate) fn step(&self, s: &mut BatteryState, cmd: [f32; 4], w: Option<[f32; 4]>) -> [f32; 4]
	{
		let mut u = [0.0f32; 4];
		let mut top = 0.0f32;
		for m in 0..4
		{
			u[m] = self.v_full * pow_det(cmd[m], self.inv_beta) / s.vc;
			top = top.max(u[m]);
		}
		let excess = (top - 1.0).max(0.0);
		for v in u.iter_mut()
		{
			*v = (*v - excess).clamp(0.0, 1.0);
		}
		if s.tick == 0
		{
			self.update(s, u, w.unwrap_or(cmd));
		}
		s.tick = if s.tick + 1 == self.every { 0 } else { s.tick + 1 };
		let mut out = [0.0f32; 4];
		for m in 0..4
		{
			out[m] = pow_det(u[m] * s.v / self.v_full, self.beta);
		}
		s.vc = self.firmware_a * s.vc + (1.0 - self.firmware_a) * s.v;
		out
	}

	/// Eqs. (6)-(7).
	fn update(&self, s: &mut BatteryState, u: [f32; 4], w: [f32; 4])
	{
		let mut load = 0.0f32;
		let mut rotor = 0.0f32;
		for m in 0..4
		{
			load += u[m] * u[m].sqrt().sqrt();
			let x = w[m] * self.speed_ratio;
			rotor += x * x;
		}
		let sq = load * load;
		s.q += self.update_s * load;
		for (z, (a, x)) in s.z.iter_mut().zip(self.a.iter().zip([load, rotor, load, sq]))
		{
			*z = a * *z + (1.0 - a) * x;
		}
		let v = self.v0 - self.k[0] * s.q - self.k[1] * s.z[0] - self.k[2] * s.z[1] - self.k[3] * s.z[2] - self.k[4] * (sq - s.z[3]).max(0.0);
		s.v = v.clamp(self.v_min, self.v_max);
	}
}
