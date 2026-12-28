//! The opt-in heading term of the R3 TRAINING reward (CTRL-170 heading arm): its weight and its curve.
//! `curve` None = the first form, e^(-|heading|), which pays half only at 40 deg; Some (CTRL-194) = the GA fitness's own curve
//! (`ram_core::half_life_shape`, "exp") with its half-anchor in rad. The term itself is sf_reward.rs `heading_reward`.
//! `OFF` everywhere = bit-identical to a reward without it.

use ram_core::half_life_shape::HalfLifeShape;

#[derive(Clone, Copy, Debug)]
pub(crate) struct HeadingTerm
{
	pub(crate) weight: f32,
	/// The utility of |heading| (rad): 1 at 0, 0.5 at the half-anchor. None = e^(-|heading|).
	curve: Option<HalfLifeShape<f32>>,
}

impl HeadingTerm
{
	pub(crate) const OFF: HeadingTerm = HeadingTerm { weight: 0.0, curve: None };

	/// The term at `weight` on e^(-|heading|).
	pub(crate) const fn plain(weight: f32) -> Self
	{
		HeadingTerm { weight, curve: None }
	}

	/// The term at `weight` with its half-anchor at `half` rad; `half` 0 = `plain`.
	pub(crate) fn new(weight: f32, half: f32) -> Result<Self, String>
	{
		if !(weight.is_finite() && weight >= 0.0)
		{
			return Err(format!("R3: heading_weight {weight} must be finite and >= 0"));
		}
		if half == 0.0
		{
			return Ok(HeadingTerm::plain(weight));
		}
		if weight == 0.0
		{
			return Err("R3: heading_half needs a heading_weight > 0".into());
		}
		let curve = HalfLifeShape::new("exp", half).map_err(|e| format!("R3: heading_half (rad): {e}"))?;
		Ok(HeadingTerm { weight, curve: Some(curve) })
	}

	#[inline]
	pub(crate) fn on(&self) -> bool
	{
		self.weight > 0.0
	}

	/// What a heading error (rad) is worth, in [0, 1]; a non-finite one is worth nothing on the half-anchored curve.
	#[inline]
	pub(crate) fn utility(&self, heading: f32) -> f32
	{
		match &self.curve
		{
			None => ram_core::det_math::exp_det(-heading.abs()),
			Some(_) if !heading.is_finite() => 0.0,
			Some(c) => c.utility(heading.abs()),
		}
	}
}
