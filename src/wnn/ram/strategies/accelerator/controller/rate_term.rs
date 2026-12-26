//! CTRL-185 (26/12/2026): the opt-in roll/pitch-rate term of the R3 TRAINING reward: its weight and its curve.
//! The curve is the GA fitness's own (`ram_core::half_life_shape`, "exp"), so the reward carries no formula of its own.
//! The term itself is sf_reward.rs `rate_reward`. `None` everywhere = off = bit-identical to a reward without it.

use ram_core::half_life_shape::HalfLifeShape;

#[derive(Clone, Copy, Debug)]
pub(crate) struct RateTerm
{
	pub(crate) weight: f32,
	/// The utility of a roll/pitch rate (rad/s): 1 at rest, 0.5 at the half-anchor.
	pub(crate) curve: HalfLifeShape<f32>,
}

impl RateTerm
{
	/// The term at `weight` with its half-anchor at `half` rad/s; weight 0 = no term (`half` is then not read).
	pub(crate) fn new(weight: f32, half: f32) -> Result<Option<Self>, String>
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
		Ok(Some(RateTerm { weight, curve }))
	}
}
