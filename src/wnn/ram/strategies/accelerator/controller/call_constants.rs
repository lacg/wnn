//! CTRL-175 (ABI 116): the plant constants of a scorer call, read back from its un-armed AttitudeSim (the
//! flight stack's `shared.sim`): what the Metal scorer takes as arguments and Crazyflow's mappings need.

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CallConstants
{
	pub(crate) dt: f32,
	pub(crate) arm: f32,
	pub(crate) k_thrust: f32,
	pub(crate) k_drag: f32,
	pub(crate) inertia: [f32; 3],
	pub(crate) gravity: f32,
	/// The nominal motor lag (2 % settling time, s; 0 = off).
	pub(crate) motor_lag_s: f32,
}
