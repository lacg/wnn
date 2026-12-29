//! CTRL-207 (28/12/2026, OPT-IN): the TRAINING motor lag and command delay of an episode as a traded pair: the slower the motors, the shorter
//! the delay. Both eat the phase margin of the fixed firmware rate loop, so the drones with both at their high end cannot be held in the air by
//! any controller here (docs/ctrl170_prereg.md section 42); drawn independently they would fill a large part of the training flights.
//!
//! The pair lies evenly under the straight line from (slowest motors, least delay) to (quickest motors, longest delay): the two ordinary draws
//! (train_lag_range.rs, plant_jitter.rs) stand when they fall under it, else both are mirrored through the middle of their ranges, which lands
//! under it. No new random draw: a pure function of the episode's weather seed. Off = the two ordinary draws, bit for bit.

use crate::controller::AttitudeSim;
use crate::plant_jitter::PlantJitter;
use crate::train_lag_range::TrainLagRange;

/// This episode's (motor lag s, delay in physics steps).
pub(crate) fn draw(lag: &TrainLagRange, jitter: &PlantJitter, ep_seed: u64) -> (f32, u32)
{
	let (t, n) = (lag.draw(ep_seed), jitter.latency_steps(ep_seed));
	let (lo, hi) = (jitter.latency_lo_steps, jitter.latency_hi_steps);
	let share = (t - lag.lo_s) / (lag.hi_s - lag.lo_s) + (n - lo) as f32 / (hi - lo) as f32;
	if share <= 1.0 { (t, n) } else { (lag.lo_s + (lag.hi_s - t), lo + (hi - n)) }
}

/// Both ranges must be there and have a width to trade.
pub(crate) fn validate(lag: Option<TrainLagRange>, jitter: &PlantJitter) -> Result<(), String>
{
	match lag
	{
		Some(l) if l.lo_s < l.hi_s && jitter.latency_lo_steps < jitter.latency_hi_steps => Ok(()),
		_ => Err("train_lag_delay_trade needs a train_motor_lag_range and a train_latency_ms, each with a width".into()),
	}
}

/// Put the pair on the sim, after the ordinary arming.
pub(crate) fn arm(sim: &mut AttitudeSim, lag: Option<TrainLagRange>, jitter: &PlantJitter, ep_seed: u64)
{
	let (t, n) = draw(&lag.expect("validated by set_train_lag_delay_trade"), jitter, ep_seed);
	sim.set_motor_lag(t);
	sim.set_control_latency_core(n);
}
