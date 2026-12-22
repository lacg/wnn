//! CTRL-172 (ABI 110): ONE episode arming of a scorer's plant, shared by the WNN CPU scorer
//! (cpu_score::rollout_one_sf), the classical-rival scorer (dagger_train::
//! score_classical_baseline_core) and the flight stack (FlightStackBatch, its shadow and its home
//! plant). Before CTRL-172 each scorer armed its sim inline, with the same calls in a slightly
//! different order (the horizontal state before or after the inertia / latency / sensor draws —
//! independent fields, so the orders commute); one function keeps the stack's shadow armed exactly
//! as the scorer's plant, which the bit-exact home gate (ctrl172_flight_stack_tests) relies on.

use crate::controller::{disturbance_episode_seed, AttitudeSim};
use crate::stage1::Stage1Cfg;

/// The twelve W2 disturbance parameters of a scorer call (AttitudeSim::set_disturbance), armed per
/// episode on the episode's weather seed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DistSpec
{
	pub(crate) tau_bias: [f32; 3],
	pub(crate) gust_sigma: f32,
	pub(crate) gust_tau_c: f32,
	pub(crate) motor_asym: [f32; 4],
	pub(crate) gyro_sigma: f32,
	pub(crate) gyro_bias_walk: f32,
	pub(crate) accel_sigma: f32,
	pub(crate) dropout_prob: f32,
	pub(crate) dropout_len_steps: u32,
	pub(crate) obs_delay_steps: u32,
	pub(crate) torque_scale_jitter: f32,
}

impl DistSpec
{
	/// CTRL-175: the Metal scorer's form of this weather (the kernel derives each episode's seed from `seed`).
	pub(crate) fn disturbance(&self, seed: u64) -> crate::controller::Disturbance
	{
		crate::controller::Disturbance {
			tau_bias: self.tau_bias,
			gust_sigma: self.gust_sigma,
			gust_tau_c: self.gust_tau_c,
			motor_asym: self.motor_asym,
			gyro_sigma: self.gyro_sigma,
			gyro_bias_walk: self.gyro_bias_walk,
			accel_sigma: self.accel_sigma,
			dropout_prob: self.dropout_prob,
			dropout_len_steps: self.dropout_len_steps,
			obs_delay_steps: self.obs_delay_steps,
			torque_scale_jitter: self.torque_scale_jitter,
			seed,
		}
	}

	/// Arm this episode's disturbance on the sim (the episode seed derives from the call's seed).
	pub(crate) fn apply(&self, sim: &mut AttitudeSim, ep_seed: u64)
	{
		sim.set_disturbance(
			self.tau_bias,
			self.gust_sigma,
			self.gust_tau_c,
			self.motor_asym,
			self.gyro_sigma,
			self.gyro_bias_walk,
			self.accel_sigma,
			ep_seed,
			self.dropout_prob,
			self.dropout_len_steps,
			self.obs_delay_steps,
			self.torque_scale_jitter,
		);
	}
}

/// Episode `ep`'s initial attitude and rate from a call's flat q0 (4 / episode) and omega0 (3).
pub(crate) fn episode_ic(q0: &[f32], omega0: &[f32], ep: usize) -> ([f32; 4], [f32; 3])
{
	([q0[ep * 4], q0[ep * 4 + 1], q0[ep * 4 + 2], q0[ep * 4 + 3]], [omega0[ep * 3], omega0[ep * 3 + 1], omega0[ep * 3 + 2]])
}

/// Arm episode `ep` on a scorer's plant: reset to (q, ω); under translation the episode's mass,
/// vertical ICs, plant lag, inertia scale + control latency, position sensor, horizontal start and
/// reference (all AFTER reset, which zeroes them); then the disturbance on the episode seed (last:
/// it restarts the step counter and the sensor history). `dist = None` ⇒ the clean sim.
pub(crate) fn arm_sim_episode(sim: &mut AttitudeSim, s1: Option<&Stage1Cfg>, ep: usize, q: [f32; 4], omega: [f32; 3], dist: Option<&DistSpec>, dist_seed: u64)
{
	sim.reset(Some(q), Some(omega));
	if let Some(s1) = s1
	{
		sim.set_translation_core(s1.mass[ep]).expect("validated stage1 mass");
		sim.set_vertical_state(s1.init_z[ep], s1.init_vz[ep]);
		// CTRL-87 (ABI 68): a pool's per-episode plant lag (None ⇒ the sim as built).
		if let Some(t) = s1.plant_lag(ep)
		{
			sim.set_motor_lag(t);
		}
		// CTRL-89 (ABI 70): this episode's plant inertia scale + control latency.
		s1.ep_plant.apply(sim, ep);
		// CTRL-100 (ABI 75): this episode's position sensor (None ⇒ the truth).
		sim.arm_pos_sensor(s1.pos_sensor, disturbance_episode_seed(dist_seed, ep as u64));
		// STAGE 2: horizontal start (displaced at rest; target = origin).
		if s1.has_horizontal()
		{
			sim.set_horizontal_state(s1.init_x[ep], s1.init_y[ep], 0.0, 0.0);
		}
		// CTRL-101 (ABI 78): this episode's reference (None ⇒ hold).
		if let Some(t) = s1.track.as_ref()
		{
			sim.arm_reference(Some(t.for_episode(ep)));
		}
	}
	if let Some(d) = dist
	{
		d.apply(sim, disturbance_episode_seed(dist_seed, ep as u64));
	}
}
