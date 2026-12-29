//! CTRL-172 (ABI 110): the WNN controller's per-episode start and per-step decision, shared by the
//! CPU scorer (cpu_score::rollout_one_sf) and the flight stack (FlightStackBatch). One code path:
//! the stack flies a WnnController — the WNN, an MLP head or the SF-PPO head (both ride the
//! controller's mlp slot) — exactly as the scorer does, on whatever plant feeds the sim's state.
//!
//! What the decision reads of the sim: the IMU (read_imu), the position sensor (pos_obs) and the
//! armed reference (feed_horizontal_obs). Nothing else — so a shadow sim holding an external
//! plant's imported truth (AttitudeSim::import_truth) decides like the scorer's own plant.

use crate::altitude_integrator::AltitudeIntegrator;
use crate::controller::{disturbance_episode_seed, yaw_from_quat_rs, AttitudeSim, WnnController};
use crate::stage1::Stage1Cfg;
use crate::track_trace::TracePre;

/// The physical constants the student's collective anchor reads (the scorer call's airframe).
#[derive(Clone, Copy, Debug)]
pub(crate) struct WnnAnchor
{
	pub(crate) gravity: f32,
	pub(crate) k_thrust: f32,
}

/// Start episode `ep` on the controller: heading anchor and estimator warm start from the true
/// initial attitude, the QSR/PLN decode coin on the episode seed (channel-15 derivation, the Metal
/// scorer's), and under translation the collective anchor at the episode's commanded collective.
/// Independent of the sim's arming (episode_arm::arm_sim_episode): the two may run in either order.
pub(crate) fn begin_wnn_episode(c: &mut WnnController, s1: Option<&Stage1Cfg>, ep: usize, q: [f32; 4], dist_seed: u64, anchor: WnnAnchor)
{
	let seen = s1.map_or(q, |s| s.ep_plant.measured_attitude(ep, q)); // CTRL-219: `q` without an ordinary day
	c.reset(yaw_from_quat_rs(seen));
	c.seed_att_estimator(seen);
	c.set_decode_seed(disturbance_episode_seed(dist_seed, ep as u64));
	if let Some(s1) = s1
	{
		c.set_collective_anchor(s1.collective_pwm(ep, anchor.gravity, anchor.k_thrust));
	}
}

/// One physical step's decision on the sim's start-of-step state: the IMU, then (translation) the
/// vertical and horizontal observations from the MEASURED state (the altitude law's input through
/// the student's integrator), then the controller step. Returns the commanded pwm and the trace's
/// pre-step context (NaN without translation).
pub(crate) fn wnn_decide(c: &mut WnnController, sim: &AttitudeSim, s1: Option<&Stage1Cfg>, ep: usize, alt_int: &mut AltitudeIntegrator, target: [f32; 3], anchor: WnnAnchor) -> (Vec<f32>, TracePre)
{
	let (gyro, accel) = sim.read_imu();
	let mut pre = TracePre { alt_err_obs: f32::NAN, z_meas: f32::NAN };
	if let Some(s1) = s1
	{
		let m = sim.pos_obs();
		let (alt_err, _) = alt_int.shape(s1.target_altitude - m[2], m[5]);
		c.set_vertical_obs(s1.collective_pwm(ep, anchor.gravity, anchor.k_thrust), alt_err, m[5]);
		pre = TracePre { alt_err_obs: alt_err, z_meas: m[2] };
		crate::episode_regime::feed_horizontal_obs(c, sim, m, s1.target_altitude);
	}
	(c.step(gyro, accel, target), pre)
}
