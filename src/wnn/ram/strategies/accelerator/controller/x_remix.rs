//! CTRL-172 (ABI 109): the '+'-to-X remix in front of an X-configured plant (Crazyflow cf21B_500,
//! the Crazyflie firmware mixer). Our stack ends in a '+' mixer (controller.rs body_torque: motor 0
//! front, 1 right, 2 rear, 3 left; roll L(T3 − T1), pitch L(T2 − T0), yaw k_d(T0 − T1 + T2 − T3)).
//! An X plant needs the same wrench from four motors at (±a, ±a). The remix reads the wrench the '+'
//! command asks for under OUR thrust model (T = k·pwm²) and solves the X motors for it, so in the
//! linear (unsaturated) regime the plant receives exactly the commanded thrust and body torques.
//! Saturation differs: X spreads one axis over four motors — the real vehicle's behaviour.
//!
//! X geometry and signs (docs/ctrl172_cross_sim_check.md §1, Crazyflow `first_principles` mixer,
//! FLU body): motor 0 at (+a, −a), 1 at (−a, −a), 2 at (−a, +a), 3 at (+a, +a);
//!   roll  τx = a·(−T0 − T1 + T2 + T3),  pitch τy = a·(−T0 + T1 + T2 − T3),
//!   yaw   τz = c·(−T0 + T1 − T2 + T3).
//! The four rows are orthogonal, so T'_j = F/4 + s_x,j·τx/(4a) + s_y,j·τy/(4a) + s_z,j·τz/(4c).
//! With a = L/2 (same rotor radius: L = r·√2, a = r/√2) the per-axis torque per motor is ±u/2.

use pyo3::prelude::*;

/// Signs of the X mixer rows (roll, pitch, yaw) per motor.
const X_ROLL: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];
const X_PITCH: [f32; 4] = [-1.0, 1.0, 1.0, -1.0];
const X_YAW: [f32; 4] = [-1.0, 1.0, -1.0, 1.0];

#[pyclass]
#[derive(Clone, Copy, Debug)]
pub struct PlusToXRemix
{
	/// OUR thrust model: N per pwm² unit.
	k_thrust: f32,
	/// The '+' arm L (m).
	arm_plus: f32,
	/// OUR yaw torque / thrust (m).
	k_drag: f32,
	/// The X motor axis offset a (m).
	arm_x: f32,
}

impl PlusToXRemix
{
	pub(crate) fn new_core(k_thrust: f32, arm_plus: f32, k_drag: f32, arm_x: f32) -> Result<Self, String>
	{
		for (n, v) in [("k_thrust", k_thrust), ("arm_plus", arm_plus), ("k_drag", k_drag), ("arm_x", arm_x)]
		{
			if !(v.is_finite() && v > 0.0)
			{
				return Err(format!("PlusToXRemix: {n} must be finite and > 0 (got {v})"));
			}
		}
		Ok(Self { k_thrust, arm_plus, k_drag, arm_x })
	}

	/// The wrench [F, τx, τy, τz] a '+' command asks for (OUR model, the clamp to [0, 1] applied).
	pub(crate) fn plus_wrench(&self, pwm: [f32; 4]) -> [f32; 4]
	{
		let t = pwm.map(|p| self.k_thrust * p.clamp(0.0, 1.0) * p.clamp(0.0, 1.0));
		let l = self.arm_plus;
		[t[0] + t[1] + t[2] + t[3], l * (-t[1] + t[3]), l * (-t[0] + t[2]), self.k_drag * (t[0] - t[1] + t[2] - t[3])]
	}

	/// The wrench four X motor thrusts produce (same model constants, X geometry).
	pub(crate) fn x_wrench(&self, t: [f32; 4]) -> [f32; 4]
	{
		let dot = |s: [f32; 4]| s[0] * t[0] + s[1] * t[1] + s[2] * t[2] + s[3] * t[3];
		[t[0] + t[1] + t[2] + t[3], self.arm_x * dot(X_ROLL), self.arm_x * dot(X_PITCH), self.k_drag * dot(X_YAW)]
	}

	/// The X motor thrusts that produce `w` (unclamped: negative = beyond the X saturation).
	pub(crate) fn x_thrusts(&self, w: [f32; 4]) -> [f32; 4]
	{
		let (rx, ry, rz) = (w[1] / (4.0 * self.arm_x), w[2] / (4.0 * self.arm_x), w[3] / (4.0 * self.k_drag));
		std::array::from_fn(|j| w[0] / 4.0 + X_ROLL[j] * rx + X_PITCH[j] * ry + X_YAW[j] * rz)
	}

	/// '+' pwm → X pwm (OUR thrust model inverted per motor, clamped to [0, 1]). A non-finite
	/// command (an ended world) passes through as NaN.
	pub(crate) fn remix_one(&self, pwm: [f32; 4]) -> [f32; 4]
	{
		if !pwm.iter().all(|v| v.is_finite())
		{
			return [f32::NAN; 4];
		}
		self.x_thrusts(self.plus_wrench(pwm)).map(|t| (t.max(0.0) / self.k_thrust).sqrt().min(1.0))
	}
}

#[pymethods]
impl PlusToXRemix
{
	#[new]
	fn new(k_thrust: f32, arm_plus: f32, k_drag: f32, arm_x: f32) -> PyResult<Self>
	{
		Self::new_core(k_thrust, arm_plus, k_drag, arm_x).map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Remix a flat batch of '+' commands (4 per world) into X commands (4 per world).
	fn remix(&self, pwm: Vec<f32>) -> PyResult<Vec<f32>>
	{
		if pwm.len() % 4 != 0
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!("PlusToXRemix.remix: {} floats is not 4 per world", pwm.len())));
		}
		Ok(pwm.chunks(4).flat_map(|c| self.remix_one([c[0], c[1], c[2], c[3]])).collect())
	}

	/// The wrench [F, τx, τy, τz] (N, N·m) a '+' command asks for under OUR model.
	fn plus_wrench_py(&self, pwm: [f32; 4]) -> [f32; 4]
	{
		self.plus_wrench(pwm)
	}

	/// The wrench four X motor thrusts (N) produce under the same constants (the bridge's sign test).
	fn x_wrench_py(&self, thrusts: [f32; 4]) -> [f32; 4]
	{
		self.x_wrench(thrusts)
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// cf21 Brushless constants: k = 0.2 N, L = 0.0707 m, k_d = 0.00569 m, a = L/2.
	fn cf21() -> PlusToXRemix
	{
		PlusToXRemix::new_core(0.2, 0.0707, 0.00569, 0.03535).unwrap()
	}

	fn close(a: [f32; 4], b: [f32; 4], tol: f32) -> bool
	{
		a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
	}

	#[test]
	fn hover_maps_to_equal_motors()
	{
		let r = cf21();
		let x = r.remix_one([0.694; 4]);
		assert!(x.iter().all(|v| (v - 0.694).abs() < 1e-6), "{x:?}");
	}

	#[test]
	fn pure_axis_commands_keep_sign_and_magnitude()
	{
		let r = cf21();
		// '+' roll right-wing-down command: left motor (3) up, right (1) down ⇒ τx > 0.
		for (pwm, axis) in [([0.69, 0.66, 0.69, 0.72], 1usize), ([0.66, 0.69, 0.72, 0.69], 2), ([0.71, 0.68, 0.71, 0.68], 3)]
		{
			let want = r.plus_wrench(pwm);
			assert!(want[axis] > 0.0, "axis {axis} command sign");
			let got = r.x_wrench(r.x_thrusts(want));
			assert!(close(got, want, 1e-6), "axis {axis}: {got:?} vs {want:?}");
			let x = r.remix_one(pwm);
			let t = x.map(|p| r.k_thrust * p * p);
			assert!(close(r.x_wrench(t), want, 1e-6), "axis {axis} after the pwm round trip");
			// The X motors that raise the axis torque are the ones the X signs say.
			let sx = match axis { 1 => X_ROLL, 2 => X_PITCH, _ => X_YAW };
			for j in 0..4
			{
				assert_eq!((t[j] > want[0] / 4.0), sx[j] > 0.0, "axis {axis} motor {j}");
			}
		}
	}

	#[test]
	fn a_half_l_gives_half_u_per_motor()
	{
		let r = cf21();
		let w = [0.4, 0.001, 0.0, 0.0];
		let t = r.x_thrusts(w);
		// τx = L·u on '+' (u = T3 − T1 split ±u/2) ⇒ ±u/2 per X motor with a = L/2.
		let u = w[1] / r.arm_plus;
		for j in 0..4
		{
			assert!((t[j] - (0.1 + X_ROLL[j] * u / 2.0)).abs() < 1e-6, "motor {j}: {}", t[j]);
		}
	}

	#[test]
	fn ended_worlds_pass_through_as_nan()
	{
		assert!(cf21().remix_one([f32::NAN; 4]).iter().all(|v| v.is_nan()));
	}
}
