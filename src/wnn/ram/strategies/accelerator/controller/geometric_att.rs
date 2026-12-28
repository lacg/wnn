//! CTRL-204: the geometric attitude law on SO(3).
//!   Lee, Leok, McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)", CDC 2010, eq. (10), (11), (16):
//!     e_R = ½(R_dᵀR − RᵀR_d)^∨,  e_Ω = Ω − RᵀR_dΩ_d,  M = −k_R e_R − k_Ω e_Ω + Ω×JΩ
//!   Goodarzi, Lee, Lee, "Geometric nonlinear PID control of a quadrotor UAV on SE(3)", ECC 2013: the integral
//!     −k_I ∫(e_Ω + c₂ e_R) dt, here c₂ = k_R/k_Ω.
//! Mellinger & Kumar (ICRA 2011) is the same e_R, e_Ω with diagonal gains. Not carried: the Ω̇_d term (needs the path's snap).
//!
//! Gains are per unit inertia: k_R = omega², k_Ω = 2·zeta·omega, k_I = ki_ratio·omega·k_Ω, each times J.
//! Frames: R, R_d body → WORLD; every error, rate and moment in the BODY frame.

use crate::fair_rival::GeometricGains;

pub(crate) type Mat3 = [[f64; 3]; 3];

/// R = Rz(yaw)·Ry(pitch)·Rx(roll), body → world.
pub(crate) fn rot_zyx(roll: f64, pitch: f64, yaw: f64) -> Mat3
{
	let ((sr, cr), (sp, cp), (sy, cy)) = (roll.sin_cos(), pitch.sin_cos(), yaw.sin_cos());
	[
		[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
		[sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
		[-sp, cp * sr, cp * cr],
	]
}

/// AᵀB.
fn t_mul(a: &Mat3, b: &Mat3) -> Mat3
{
	std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[k][i] * b[k][j]).sum()))
}

/// The rotation error e_R (body) and the wanted body rate seen from the body, RᵀR_dΩ_d.
pub(crate) fn errors(r: &Mat3, r_d: &Mat3, omega_d: [f64; 3]) -> ([f64; 3], [f64; 3])
{
	let q = t_mul(r_d, r);   // R_dᵀR; its transpose is RᵀR_d
	let e_r = [0.5 * (q[2][1] - q[1][2]), 0.5 * (q[0][2] - q[2][0]), 0.5 * (q[1][0] - q[0][1])];
	(e_r, std::array::from_fn(|i| (0..3).map(|k| q[k][i] * omega_d[k]).sum()))
}

/// The moment law; `dt` = its own period.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GeometricAtt
{
	/// Per axis: k_R (1/s²), k_Ω (1/s), k_I (1/s²) and the largest angular acceleration the integral may ask for.
	k_r: [f64; 3],
	k_w: [f64; 3],
	k_i: [f64; 3],
	i_max: [f64; 3],
	inertia: [f64; 3],
	dt: f64,
	integral: [f64; 3],
}

impl GeometricAtt
{
	/// k_R = omega², k_Ω = 2·zeta·omega, k_I = ki_ratio·omega·k_Ω: the integral of the rate error e_Ω + (k_R/k_Ω)e_R runs at
	/// ki_ratio·omega. `moment_max` = the moment (N·m) the integral may hold per axis.
	pub(crate) fn new(g: GeometricGains, inertia: [f64; 3], moment_max: [f64; 3], dt: f64) -> GeometricAtt
	{
		let w = [g.omega, g.omega, g.yaw_omega];
		let k_w = w.map(|w| 2.0 * g.zeta * w);
		GeometricAtt {
			k_r: w.map(|w| w * w),
			k_w,
			k_i: std::array::from_fn(|i| g.ki_ratio * w[i] * k_w[i]),
			i_max: std::array::from_fn(|i| moment_max[i] / inertia[i]),
			inertia,
			dt,
			integral: [0.0; 3],
		}
	}

	pub(crate) fn reset(&mut self)
	{
		self.integral = [0.0; 3];
	}

	/// The body moment (N·m) for attitude `r` against `r_d` turning at `omega_d`, body rate `w`.
	pub(crate) fn moment(&mut self, r: &Mat3, r_d: &Mat3, omega_d: [f64; 3], w: [f64; 3]) -> [f64; 3]
	{
		let (e_r, w_d) = errors(r, r_d, omega_d);
		let j = self.inertia;
		let gyroscopic = [w[1] * w[2] * (j[2] - j[1]), w[2] * w[0] * (j[0] - j[2]), w[0] * w[1] * (j[1] - j[0])];   // Ω×JΩ
		std::array::from_fn(|i| {
			let e_w = w[i] - w_d[i];
			let s = e_w + self.k_r[i] / self.k_w[i] * e_r[i];
			self.integral[i] += s * self.dt;
			if self.k_i[i] > 0.0
			{
				let lim = self.i_max[i] / self.k_i[i];
				self.integral[i] = self.integral[i].clamp(-lim, lim);
			}
			-j[i] * (self.k_r[i] * e_r[i] + self.k_w[i] * e_w + self.k_i[i] * self.integral[i]) + gyroscopic[i]
		})
	}
}
