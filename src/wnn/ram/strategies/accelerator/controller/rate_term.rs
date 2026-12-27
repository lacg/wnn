//! CTRL-185 (26/12/2026): the opt-in roll/pitch-rate term of the R3 TRAINING reward: its weight and its curve.
//! The curve is the GA fitness's own (`ram_core::half_life_shape`, "exp"), so the reward carries no formula of its own.
//! `against` (CTRL-187): what the rate is measured against, rest (its norm) or the rate the target path needs (path_rate.rs).
//! The term itself is sf_reward.rs `rate_reward`. `None` everywhere = off = bit-identical to a reward without it.

use crate::controller::AttitudeSim;
use crate::path_rate::{path_axis_rate, rate_error};
use crate::sf_reward::roll_pitch_rate;
use ram_core::half_life_shape::HalfLifeShape;

/// What a roll/pitch rate is measured against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RateAgainst
{
	/// Zero: every rotation costs (CTRL-185).
	Rest,
	/// The rate the target path needs (CTRL-187); on a hold the same as `Rest`.
	Path,
}

impl RateAgainst
{
	pub(crate) fn parse(name: &str) -> Result<Self, String>
	{
		match name
		{
			"rest" => Ok(RateAgainst::Rest),
			"path" => Ok(RateAgainst::Path),
			other => Err(format!("R3: rate_against {other:?} must be rest or path")),
		}
	}
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RateTerm
{
	pub(crate) weight: f32,
	/// The utility of a roll/pitch rate (rad/s): 1 at rest, 0.5 at the half-anchor.
	pub(crate) curve: HalfLifeShape<f32>,
	pub(crate) against: RateAgainst,
}

impl RateTerm
{
	/// The term at `weight` with its half-anchor at `half` rad/s; weight 0 = no term (`half` is then not read).
	pub(crate) fn new(weight: f32, half: f32, against: RateAgainst) -> Result<Option<Self>, String>
	{
		if !(weight.is_finite() && weight >= 0.0)
		{
			return Err(format!("R3: rate_weight {weight} must be finite and >= 0"));
		}
		if weight == 0.0
		{
			return Ok(None);
		}
		let curve = HalfLifeShape::new("exp", half).map_err(|e| format!("R3: rate_half (rad/s) is needed with a rate_weight: {e}"))?;
		Ok(Some(RateTerm { weight, curve, against }))
	}

	/// The rate (rad/s) this term reads from the TRUE state after a step.
	pub(crate) fn measure(&self, sim: &AttitudeSim) -> f32
	{
		match (self.against, sim.reference())
		{
			(RateAgainst::Path, Some((tab, k))) => rate_error(sim.omega_rs(), sim.quaternion(), path_axis_rate(tab, k, sim.dt_rs(), sim.gravity_rs())),
			_ => roll_pitch_rate(sim.omega_rs()),
		}
	}
}
