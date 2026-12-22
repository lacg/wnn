//! CTRL-177 (ABI 118): THE ideal tilt: wanted horizontal acceleration (a_x, a_y, WORLD, m/s²) → (roll, pitch) at yaw 0,
//! ZYX Euler. +pitch tips the thrust toward +x, +roll toward −y (hence the minus on y).
//!
//!   Simple  pitch = a_x / g,         roll = −a_y / g                       (the linearisation about hover)
//!   Exact   pitch = atan2(a_x, g),   roll = asin(−a_y / ‖a + g·ẑ‖)         (the thrust-vector map)
//!
//! each clamped to ±max_tilt. Every caller names its law:
//!   scoring (track_g5.rs)               Exact, hold and tracking (as a quaternion, exact_quat)
//!   teacher / rivals (position_loop.rs) Simple on hold, Exact on tracking   (f64)
//!   student input (tilt_ref_err.rs)     Simple on hold, Exact on tracking   (f32)
//! Teacher and student keep Simple on hold because the controllers were trained with it.
//!
//! Metal twin: controller_rollout.metal `tilt_accel` / `ideal_tilt` / `ideal_tilt_quat`, BIT-IDENTICAL
//! (ideal_tilt_tests.rs). The two precisions spell Exact differently on purpose and keep their bits: f64 uses the
//! platform atan2 / asin, f32 the IEEE-basic-op atan2_det the kernel also runs (roll = atan2(−a_y, √(a_x² + g²)), the
//! same angle).

use std::ops::{Add, Div, Mul, Neg};

/// The precision a caller runs the law in.
pub(crate) trait TiltScalar: Copy + Add<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
	/// `self` clamped to ±m.
	fn within(self, m: Self) -> Self;
	/// The exact map's unclamped (roll, pitch).
	fn exact_angles(ax: Self, ay: Self, g: Self) -> (Self, Self);
}

impl TiltScalar for f64
{
	#[inline]
	fn within(self, m: f64) -> f64
	{
		self.clamp(-m, m)
	}

	#[inline]
	fn exact_angles(ax: f64, ay: f64, g: f64) -> (f64, f64)
	{
		((-ay / (ax * ax + ay * ay + g * g).sqrt()).asin(), ax.atan2(g))
	}
}

impl TiltScalar for f32
{
	#[inline]
	fn within(self, m: f32) -> f32
	{
		self.clamp(-m, m)
	}

	#[inline]
	fn exact_angles(ax: f32, ay: f32, g: f32) -> (f32, f32)
	{
		let atan2 = crate::mahony_f32::atan2_det;
		(atan2(-ay, (ax * ax + g * g).sqrt()), atan2(ax, g))
	}
}

/// The strategy: which map from acceleration to tilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TiltLaw
{
	Simple,
	Exact,
}

impl TiltLaw
{
	pub(crate) fn parse(name: &str) -> Result<TiltLaw, String>
	{
		match name
		{
			"simple" => Ok(TiltLaw::Simple),
			"exact" => Ok(TiltLaw::Exact),
			_ => Err(format!("ideal tilt law '{name}': expected simple | exact")),
		}
	}

	/// (roll, pitch) in rad, each clamped to ±max_tilt.
	#[inline]
	pub(crate) fn tilt<T: TiltScalar>(self, ax: T, ay: T, g: T, max_tilt: T) -> (T, T)
	{
		let (roll, pitch) = match self
		{
			TiltLaw::Simple => (-ay / g, ax / g),
			TiltLaw::Exact => T::exact_angles(ax, ay, g),
		};
		(roll.within(max_tilt), pitch.within(max_tilt))
	}
}

/// One axis of the wanted acceleration: (ff + ωn²·e) + 2ζωn·ev, or ωn²·e + 2ζωn·ev without a feed-forward.
/// `w2` = ωn², `c2` = 2ζωn, e = target − position, ev = target velocity − velocity (−v on hold).
#[inline]
pub(crate) fn accel<T: TiltScalar>(w2: T, c2: T, e: T, ev: T, ff: Option<T>) -> T
{
	match ff
	{
		Some(a) => (a + w2 * e) + c2 * ev,
		None => w2 * e + c2 * ev,
	}
}

/// (cos, sin) of a clamped angle given its unclamped (cos, sin); `s` carries the sign.
#[inline]
fn clamp_cs(c: f32, s: f32, cos_m: f32, sin_m: f32) -> (f32, f32)
{
	if c < cos_m { (cos_m, sin_m.copysign(s)) } else { (c, s) }
}

/// (cos, sin) of HALF the angle whose (cos, sin) is given, for |angle| < π/2 (the clamp keeps it there).
/// CTRL-176 (ABI 117): sin(a/2) = sin a / (2·cos(a/2)); √((1 − c)/2) lost every digit near zero, where c rounds to 1.
#[inline]
fn half(c: f32, s: f32) -> (f32, f32)
{
	let ch = ((1.0 + c) / 2.0).sqrt();
	(ch, s / (2.0 * ch))
}

/// The EXACT tilt as the yaw-0 quaternion (w, x, y, z) whose thrust axis points along (a_x, a_y, g), each tilt clamped
/// at (cos, sin) = (cm, sm). Built without trigonometry (only + − × ÷ √ copysign):
///   pitch (cos, sin) = (g, a_x)/√(a_x² + g²),  roll (cos, sin) = (√(a_x² + g²), −a_y)/‖(a, g)‖, then half angles.
#[inline]
pub(crate) fn exact_quat(ax: f32, ay: f32, g: f32, cm: f32, sm: f32) -> [f32; 4]
{
	let hp = (ax * ax + g * g).sqrt();
	let (cp, sp) = clamp_cs(g / hp, ax / hp, cm, sm);
	let n = (ax * ax + ay * ay + g * g).sqrt();
	let (cr, sr) = clamp_cs(hp / n, -ay / n, cm, sm);
	let ((chr, shr), (chp, shp)) = (half(cr, sr), half(cp, sp));
	[chr * chp, shr * chp, chr * shp, -shr * shp]
}

/// The law for analysis scripts: `law` "simple" | "exact" on per-row accelerations → (roll, pitch) lists (rad, f64).
#[pyo3::pyfunction]
#[pyo3(signature = (law, ax, ay, gravity, max_tilt_rad))]
pub fn ideal_tilt(law: &str, ax: Vec<f64>, ay: Vec<f64>, gravity: f64, max_tilt_rad: f64) -> pyo3::PyResult<(Vec<f64>, Vec<f64>)>
{
	let err = pyo3::exceptions::PyValueError::new_err::<String>;
	let law = TiltLaw::parse(law).map_err(err)?;
	if ax.len() != ay.len()
	{
		return Err(err(format!("ideal_tilt: {} ax rows, {} ay rows", ax.len(), ay.len())));
	}
	if !(gravity > 0.0) || !(max_tilt_rad > 0.0)
	{
		return Err(err(format!("ideal_tilt: gravity and max_tilt_rad must be positive, got {gravity} / {max_tilt_rad}")));
	}
	Ok(ax.iter().zip(&ay).map(|(&x, &y)| law.tilt(x, y, gravity, max_tilt_rad)).unzip())
}
