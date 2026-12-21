//! CTRL-173 (ABI 111): the per-step TRAJECTORY trace both scorers can emit, so the CPU/GPU parity can
//! compare whole episodes BIT FOR BIT (ctrl173_strict_fp_tests.rs).
//!
//! One row per physical step t, TRAJ_FLOATS floats: the post-step plant state [q (w, x, y, z), omega,
//! x, y, z, vx, vy, vz], the gyro the controller OBSERVED at step t (noise, latency and dropout
//! applied) and its final command of step t (motors 0..3, before the plant's latency / floor / lag). CPU: cpu_score::rollout_one_sf's `traj` sink pushes the rows. Metal: the FC_TRAJ(18)
//! region of out_effort (controller_rollout.metal), read back by the cfg(test) hook
//! ControllerRolloutEvaluator::test_traj_traces. MEASUREMENT ONLY: recording never moves a row.

use crate::controller::AttitudeSim;

/// Floats per recorded step (the kernel's TRAJ_FLOATS).
pub(crate) const TRAJ_FLOATS: usize = 20;

/// Per-episode trajectory rows of one CPU rollout, in episode order.
#[derive(Default)]
pub(crate) struct TrajTrace
{
	pub(crate) episodes: Vec<Vec<f32>>,
}

impl TrajTrace
{
	pub(crate) fn begin_episode(&mut self)
	{
		self.episodes.push(Vec::new());
	}

	/// Record step t: the plant state after the step, the gyro observed and the command issued before it.
	pub(crate) fn push(&mut self, sim: &AttitudeSim, gyro_obs: [f32; 3], cmd: &[f32])
	{
		let q = sim.quaternion();
		let w = sim.omega_rs();
		let (p, z) = (sim.position_xy_rs(), sim.altitude_rs());
		let (v, vz) = (sim.velocity_xy_rs(), sim.vertical_velocity_rs());
		let row = [q[0], q[1], q[2], q[3], w[0], w[1], w[2], p[0], p[1], z, v[0], v[1], vz, gyro_obs[0], gyro_obs[1], gyro_obs[2], cmd[0], cmd[1], cmd[2], cmd[3]];
		self.episodes.last_mut().expect("begin_episode first").extend_from_slice(&row);
	}
}
