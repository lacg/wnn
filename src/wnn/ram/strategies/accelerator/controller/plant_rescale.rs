//! CTRL-172 (ABI 109, report-only cell H2): another lab's identified parameters flown on OUR model
//! structure. Every factor multiplies the plant AS ARMED for the episode (its all-in draws included),
//! so H2 = our plant × (their nominal / our nominal), the mirror of how X1 applies our draws to their
//! nominal (crazyflow_plant.py D6). The controllers' models, the anchor and the sensing stay ours.

/// Multipliers on one armed plant (each finite and > 0; 1.0 = unchanged).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PlantRescale
{
	pub(crate) mass: f32,
	pub(crate) inertia: [f32; 3],
	/// k_thrust (N per pwm², per motor).
	pub(crate) thrust: f32,
	/// The thrust-to-yaw-torque ratio.
	pub(crate) k_drag: f32,
	/// The rotor-lag 2 % settling times, spin-up and spin-down separately.
	pub(crate) lag_up: f32,
	pub(crate) lag_down: f32,
	/// The linear rotor drag k_d (1/s).
	pub(crate) rotor_drag: f32,
}

impl PlantRescale
{
	pub(crate) fn validate(&self) -> Result<(), String>
	{
		let all = [self.mass, self.inertia[0], self.inertia[1], self.inertia[2], self.thrust, self.k_drag, self.lag_up, self.lag_down, self.rotor_drag];
		match all.iter().find(|v| !(v.is_finite() && **v > 0.0))
		{
			Some(bad) => Err(format!("PlantRescale: every factor must be finite and > 0, got {bad}")),
			None => Ok(()),
		}
	}
}
