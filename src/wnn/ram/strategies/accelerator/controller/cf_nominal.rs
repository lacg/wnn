//! CTRL-175 (ABI 116): Crazyflow 0.4.0's `cf21B_500` first-principles vehicle and its Mellinger body-rate
//! loop as constants — THE one copy: the Rust plant (cf_plant.rs, cf_rate_loop.rs) reads this struct and
//! the Metal plant (shaders/crazyflow.metal) reads `flat()` from the tail of buffer 30, so the two cannot
//! hold different numbers. Values: crazyflow/dynamics/first_principles/params.toml and
//! control/mellinger/params.toml, as the simulator holds them (f32). tests/test_ctrl175_crossflow_gpu.py
//! steps the plant built from them beside the installed package.

use crate::controller::AttitudeSim;

/// Floats of `CfNominal::flat` (shaders/crazyflow.metal CFN_LEN).
pub(crate) const CF_NOMINAL_LEN: usize = 39;
/// Metres the foreign world is lifted, so its floor clip (z < -0.001) never touches a normal episode
/// (crazyflow_plant.py Z_OFFSET).
pub(crate) const Z_OFFSET: f32 = 10.0;

pub(crate) const MASS: f32 = 0.0434;
pub(crate) const J: [f32; 3] = [25e-6, 28e-6, 49e-6];
pub(crate) const RPM2THRUST: [f32; 3] = [0.0, -3.133427287299859e-7, 4.407354891648379e-10];
pub(crate) const RPM2TORQUE: [f32; 3] = [0.0, 1.65886356219615e-9, 2.4693477924534137e-12];
/// Spin-up viscous / drag, spin-down viscous / drag.
pub(crate) const ROTOR_DYN: [f32; 4] = [13.996001897562685, 0.00011093207920685363, 5.933168530682111, 0.00031951312393561264];

/// Crazyflow's Mellinger body-rate and force / torque stages (Hz, sim.py defaults).
const RATE_HZ: f64 = 500.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct CfNominal
{
	/// The X motor axis offset (m).
	pub(crate) arm: f32,
	pub(crate) prop_inertia: f32,
	/// The drag matrix's diagonal (N per m/s, BODY).
	pub(crate) drag: [f32; 3],
	/// The rotor speed at thrust_max (sim.py rotor_vel_limits).
	pub(crate) rpm_max: f32,
	/// The un-worn thrust curve [k0, k1, k2] (N, rpm).
	pub(crate) curve: [f32; 3],
	pub(crate) thrust_min: f32,
	pub(crate) thrust_max: f32,
	pub(crate) thrust2torque: f32,
	pub(crate) pwm_max: f32,
	pub(crate) torque_pwm_max: f32,
	pub(crate) k_r: [f32; 3],
	pub(crate) k_w: [f32; 3],
	pub(crate) k_i: [f32; 3],
	pub(crate) k_d: [f32; 3],
	pub(crate) int_max: [f32; 3],
	/// OUR '+' thrust model (the remix, x_remix.rs): N per pwm², arm (m), yaw torque / thrust (m).
	pub(crate) k_thrust: f32,
	pub(crate) arm_plus: f32,
	pub(crate) k_drag: f32,
	pub(crate) gravity: f32,
	pub(crate) dt: f32,
	/// 2π / 60.
	pub(crate) rpm_to_rad: f32,
	/// The rate loop's own period (sim.py body_rate_freq 500 Hz) and the physics steps it holds a command.
	pub(crate) rate_dt: f32,
	pub(crate) rate_every: u32,
}

impl CfNominal
{
	/// Their vehicle behind OUR scorer's plant constants (the '+' wrench model, dt, gravity).
	pub(crate) fn for_sim(sim: &AttitudeSim) -> Self
	{
		let c = sim.call_constants();
		CfNominal {
			arm: 0.035355,
			prop_inertia: 38.93e-9,
			drag: [-0.021643637770852733, -0.021643637770852733, -0.02477138502714662],
			rpm_max: 21660.71783311243,
			curve: RPM2THRUST,
			thrust_min: 0.02136263065537499,
			thrust_max: 0.2,
			thrust2torque: 0.00593893393599368,
			pwm_max: 65535.0,
			torque_pwm_max: 32000.0,
			k_r: [7e4, 7e4, 6e4],
			k_w: [2e4, 2e4, 1.2e4],
			k_i: [0.0, 0.0, 500.0],
			k_d: [200.0, 200.0, 0.0],
			int_max: [1.0, 1.0, 1500.0],
			k_thrust: c.k_thrust,
			arm_plus: c.arm,
			k_drag: c.k_drag,
			gravity: c.gravity,
			dt: c.dt,
			rpm_to_rad: (2.0 * std::f64::consts::PI / 60.0) as f32,
			rate_dt: (1.0 / RATE_HZ) as f32,
			// core.py controllable: a tick once (step - last) >= freq / rate freq.
			rate_every: ((1.0 / c.dt as f64).round() / RATE_HZ).ceil().max(1.0) as u32,
		}
	}

	/// The kernel's record (shaders/crazyflow.metal CFN_* indices, this order).
	pub(crate) fn flat(&self) -> Vec<f32>
	{
		let mut v = vec![self.arm, self.prop_inertia];
		v.extend(self.drag);
		v.push(self.rpm_max);
		v.extend(self.curve);
		v.extend([self.thrust_min, self.thrust_max, self.thrust2torque, self.pwm_max, self.torque_pwm_max]);
		for g in [self.k_r, self.k_w, self.k_i, self.k_d, self.int_max]
		{
			v.extend(g);
		}
		v.extend([self.k_thrust, self.arm_plus, self.k_drag, self.arm, self.gravity, self.dt, self.rpm_to_rad, Z_OFFSET, self.rate_dt, self.rate_every as f32]);
		debug_assert_eq!(v.len(), CF_NOMINAL_LEN);
		v
	}
}
