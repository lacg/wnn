//! CTRL-209 (28/12/2026): the opt-in near-path term of the R3 TRAINING reward: its weight and its curve over the 3-D distance to the path.
//! The position term 5·e^(-d) is nearly flat near the path (0.1 m off still earns 90 %); this one pays for the last centimetres, on the GA
//! fitness's own curve (`ram_core::half_life_shape`, "exp"): 1 on the path, half at `half` m, about nothing beyond a few of those.
//! The term itself is sf_reward.rs `near_reward`. `None` everywhere = off = bit-identical to a reward without it.

use ram_core::half_life_shape::HalfLifeShape;

#[derive(Clone, Copy, Debug)]
pub(crate) struct NearTerm
{
	pub(crate) weight: f32,
	/// The utility of a distance (m): 1 on the path, 0.5 at the half-anchor.
	pub(crate) curve: HalfLifeShape<f32>,
}

impl NearTerm
{
	/// The term at `weight` with its half-anchor at `half` m; weight 0 = no term (a `half` without a weight is refused).
	pub(crate) fn new(weight: f32, half: f32) -> Result<Option<Self>, String>
	{
		if !(weight.is_finite() && weight >= 0.0)
		{
			return Err(format!("R3: near_weight {weight} must be finite and >= 0"));
		}
		if weight == 0.0
		{
			return if half == 0.0 { Ok(None) } else { Err("R3: near_half needs a near_weight > 0".into()) };
		}
		let curve = HalfLifeShape::new("exp", half).map_err(|e| format!("R3: near_half (m) is needed with a near_weight: {e}"))?;
		Ok(Some(NearTerm { weight, curve }))
	}
}
