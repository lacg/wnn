//! CTRL-185: the per-term utility curve, ONE definition for everything that pays for "better" on one axis.
//!
//!   half_lives(x) = h ∈ [0, H_CAP], the half-lives of utility lost;   utility(x) = 2^(−h) ∈ (0, 1], 1 = ideal.
//!
//! `Exp`: h = x / half_anchor (a cost ≥ 0, lower is better). `Power`: h = −k·log2(x), k = ln 0.5 / ln anchor (a fraction
//! in [0, 1], higher is better). Both read u(anchor) = 0.5. The GA fitness (fitness.rs `desirability_combine_flat`, f64)
//! adds weighted half-lives; the R3 training reward (controller sf_reward.rs `rate_reward`, f32) pays the utility.
//!
//! Generic over the scalar (`ShapeScalar`): the curve is written once, and only the transcendentals differ — f64 takes the
//! standard library's (the GA's own, bit-identical to before), f32 the deterministic ones of det_math.rs.

use crate::det_math::{exp_det, ln_det};
use crate::fitness::DESIRABILITY_H_CAP;
use std::fmt::Display;
use std::ops::{Div, Mul, Neg};

/// The scalar of a curve: its arithmetic and its transcendentals.
pub trait ShapeScalar: Copy + PartialOrd + Display + Neg<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
	const ZERO: Self;
	const HALF: Self;
	const ONE: Self;
	const H_CAP: Self;
	fn finite(self) -> bool;
	fn lower(self, other: Self) -> Self;
	fn higher(self, other: Self) -> Self;
	fn ln_of(self) -> Self;
	fn log2_of(self) -> Self;
	fn exp2_of(self) -> Self;
}

impl ShapeScalar for f64
{
	const ZERO: f64 = 0.0;
	const HALF: f64 = 0.5;
	const ONE: f64 = 1.0;
	const H_CAP: f64 = DESIRABILITY_H_CAP;
	fn finite(self) -> bool { self.is_finite() }
	fn lower(self, other: f64) -> f64 { self.min(other) }
	fn higher(self, other: f64) -> f64 { self.max(other) }
	fn ln_of(self) -> f64 { self.ln() }
	fn log2_of(self) -> f64 { self.log2() }
	fn exp2_of(self) -> f64 { self.exp2() }
}

impl ShapeScalar for f32
{
	const ZERO: f32 = 0.0;
	const HALF: f32 = 0.5;
	const ONE: f32 = 1.0;
	const H_CAP: f32 = DESIRABILITY_H_CAP as f32;
	fn finite(self) -> bool { self.is_finite() }
	fn lower(self, other: f32) -> f32 { self.min(other) }
	fn higher(self, other: f32) -> f32 { self.max(other) }
	fn ln_of(self) -> f32 { ln_det(self) }
	fn log2_of(self) -> f32 { ln_det(self) / std::f32::consts::LN_2 }
	fn exp2_of(self) -> f32 { exp_det(self * std::f32::consts::LN_2) }
}

/// One curve with its anchor (module doc). Built only through `new`, so an anchor is always valid.
#[derive(Clone, Copy, Debug)]
pub struct HalfLifeShape<T>
{
	kind: ShapeKind,
	/// Exp: the half-anchor. Power: k = ln 0.5 / ln anchor (> 0).
	scale: T,
}

#[derive(Clone, Copy, Debug)]
enum ShapeKind
{
	Power,
	Exp,
}

impl<T: ShapeScalar> HalfLifeShape<T>
{
	/// The curve `name` ("power" | "exp") with utility 0.5 at `half_anchor`.
	pub fn new(name: &str, half_anchor: T) -> Result<Self, String>
	{
		match name
		{
			"power" if half_anchor > T::ZERO && half_anchor < T::ONE => Ok(HalfLifeShape { kind: ShapeKind::Power, scale: T::HALF.ln_of() / half_anchor.ln_of() }),
			"power" => Err(format!("power anchor {half_anchor} not in (0,1)")),
			"exp" if half_anchor > T::ZERO && half_anchor.finite() => Ok(HalfLifeShape { kind: ShapeKind::Exp, scale: half_anchor }),
			"exp" => Err(format!("exp anchor {half_anchor} not positive finite")),
			other => Err(format!("unknown shape {other:?} (power|exp)")),
		}
	}

	/// The half-lives lost at `x` (finite: the caller's check), in [0, H_CAP].
	#[inline]
	pub fn half_lives(&self, x: T) -> T
	{
		match self.kind
		{
			// x ≤ 0 → the cap; a fraction above 1 is caller error but must not go negative.
			ShapeKind::Power if x <= T::ZERO => T::H_CAP,
			ShapeKind::Power => (self.scale * -(x.lower(T::ONE)).log2_of()).lower(T::H_CAP),
			// a negative cost clamps to 0 (ideal).
			ShapeKind::Exp => (x.higher(T::ZERO) / self.scale).lower(T::H_CAP),
		}
	}

	/// The utility at `x`: 2^(−half_lives), 1 = ideal, 0.5 at the anchor, never below 2^(−H_CAP).
	#[inline]
	pub fn utility(&self, x: T) -> T
	{
		(-self.half_lives(x)).exp2_of()
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// Hand values of both curves, in both scalars.
	#[test]
	fn half_life_shape_hand_values()
	{
		let (e, p) = (HalfLifeShape::new("exp", 0.35f32).unwrap(), HalfLifeShape::new("power", 0.70f32).unwrap());
		let (e64, p64) = (HalfLifeShape::new("exp", 0.35f64).unwrap(), HalfLifeShape::new("power", 0.70f64).unwrap());
		assert_eq!((e.utility(0.0), p.utility(1.0), e64.utility(0.0), p64.utility(1.0)), (1.0, 1.0, 1.0, 1.0));
		for (x, u) in [(0.35, 0.5), (0.70, 0.25), (1.05, 0.125), (0.175, std::f64::consts::FRAC_1_SQRT_2)]
		{
			assert!((e.utility(x as f32) as f64 - u).abs() < 1e-6 && (e64.utility(x) - u).abs() < 1e-12, "exp at {x}");
		}
		assert!((p.utility(0.70) - 0.5).abs() < 1e-6 && (p.utility(0.49) - 0.25).abs() < 1e-6);
		assert!((p64.utility(0.70) - 0.5).abs() < 1e-12 && (p64.utility(0.49) - 0.25).abs() < 1e-12);
		assert_eq!((e.half_lives(1e9), p.half_lives(0.0), e.half_lives(-1.0), p.half_lives(1.5)), (20.0, 20.0, 0.0, 0.0));
	}

	/// The two scalars are one curve: f32 follows f64 to f32 precision over the whole range.
	#[test]
	fn half_life_shape_f32_follows_f64()
	{
		for (name, anchor, span) in [("exp", 0.35, 8.0), ("power", 0.70, 1.0)]
		{
			let (s, d) = (HalfLifeShape::new(name, anchor as f32).unwrap(), HalfLifeShape::new(name, anchor).unwrap());
			for i in 0..=4000
			{
				let x = span * i as f64 / 4000.0;
				let (a, b) = (s.utility(x as f32) as f64, d.utility(x));
				assert!((a - b).abs() <= 1e-5 * b, "{name} at {x}: f32 {a}, f64 {b}");
			}
		}
	}

	#[test]
	fn half_life_shape_refuses_bad_anchors()
	{
		for (name, a) in [("exp", 0.0f32), ("exp", -1.0), ("exp", f32::NAN), ("exp", f32::INFINITY), ("power", 0.0), ("power", 1.0), ("power", f32::NAN), ("nope", 0.5)]
		{
			assert!(HalfLifeShape::new(name, a).is_err(), "{name} {a}");
		}
	}
}
