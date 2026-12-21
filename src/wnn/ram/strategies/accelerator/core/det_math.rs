//! Deterministic f32 transcendentals from IEEE basic operations only (+, −, ×, ÷, compare, exact
//! bit moves). CPU (this file) and Metal (core/shaders/common.metal `wnn_det_*`, compiled strict:
//! fast-math off, `fp contract(off)`) evaluate the SAME operations in the SAME order, so every
//! result is BIT-IDENTICAL on both sides — which no libm can promise: Apple's f32 libm is not
//! correctly rounded (measured 21/12/2026: ln on (0, 1] misses correct rounding on 7 252 inputs,
//! cos on [0, 2π] on 454 363, asin / acos on [0, 1] on ~3e5, atan2 on ~6 % of random pairs), and
//! Metal's and newlib's (the MCU) round their own way. Keep the operation order when editing: a
//! reassociated sum is a different function on the other side.
//!
//! History: atan01_det / atan2_det were mahony_f32.rs's (ABI 61, the heading); CTRL-173 (controller
//! ABI 111) moved them here beside the rest, so the rollout's whole step (the Box-Muller noise, the
//! attitude features, the yaw seed, the error metric) is the same function on CPU and Metal.
//!
//! Accuracy (pinned in the tests below against f64): atan2 ≤ 3e-7 rad; ln ≤ 2 ulp on (0, 1];
//! sin / cos ≤ 2 ulp + 2e-8 absolute on |x| ≤ 64; asin / acos through atan2 ≤ 6e-7 rad.

/// f32 π, π/2, π/4 (the values Metal's M_PI_F family round to).
pub const PI_F: f32 = 3.1415927;
pub const PI_2_F: f32 = 1.5707964;
pub const PI_4_F: f32 = 0.7853982;
/// tan(π/8): above it atan's argument is reduced through atan(a) = π/4 + atan((a−1)/(a+1)).
const TAN_PI_8_F: f32 = 0.41421357;
/// Odd Taylor coefficients of atan: (−1)^k / (2k+1), k = 1..7 (f32-rounded).
const ATAN_C3: f32 = -0.33333334;
const ATAN_C5: f32 = 0.2;
const ATAN_C7: f32 = -0.14285715;
const ATAN_C9: f32 = 0.11111111;
const ATAN_C11: f32 = -0.09090909;
const ATAN_C13: f32 = 0.07692308;
const ATAN_C15: f32 = -0.06666667;

/// atan on [0, 1]: Taylor to t^15 in Horner form after one tan(π/8) reduction
/// (truncation < 1.8e-8 rad for |t| ≤ tan(π/8)). Twin: common.metal wnn_det_atan01.
pub fn atan01_det(a: f32) -> f32
{
	let (base, t) = if a > TAN_PI_8_F { (PI_4_F, (a - 1.0) / (a + 1.0)) } else { (0.0, a) };
	let s = t * t;
	let p = ((((((ATAN_C15 * s + ATAN_C13) * s + ATAN_C11) * s + ATAN_C9) * s + ATAN_C7) * s + ATAN_C5) * s)
		+ ATAN_C3;
	base + (t + (t * s) * p)
}

/// atan2(y, x). atan2(±0, ±0) = 0; atan2(±0, x < 0) = +π. Twin: wnn_det_atan2.
pub fn atan2_det(y: f32, x: f32) -> f32
{
	let (ax, ay) = (x.abs(), y.abs());
	if ax == 0.0 && ay == 0.0
	{
		return 0.0;
	}
	let swap = ay > ax;
	let a = if swap { ax / ay } else { ay / ax };
	let mut r = atan01_det(a);
	if swap
	{
		r = PI_2_F - r;
	}
	if x < 0.0
	{
		r = PI_F - r;
	}
	if y < 0.0
	{
		r = -r;
	}
	r
}

/// asin(s) for s in [−1, 1] as atan2(s, √((1 − s)(1 + s))). Twin: wnn_det_asin.
pub fn asin_det(s: f32) -> f32
{
	atan2_det(s, ((1.0 - s) * (1.0 + s)).sqrt())
}

/// acos(c) for c in [−1, 1] as atan2(√((1 − c)(1 + c)), c). Twin: wnn_det_acos.
pub fn acos_det(c: f32) -> f32
{
	atan2_det(((1.0 - c) * (1.0 + c)).sqrt(), c)
}

/// ln 2 split (fdlibm logf): hi has trailing zero bits, so k·hi is exact for |k| < 2^8.
const LN2_HI: f32 = 6.931_381_2e-1;
const LN2_LO: f32 = 9.058_000_6e-6;
/// fdlibm / musl logf polynomial (|s| ≤ 0.1716).
const LG1: f32 = 0.666_666_6;
const LG2: f32 = 0.400_009_72;
const LG3: f32 = 0.284_987_87;
const LG4: f32 = 0.242_790_79;

/// Natural log for a positive NORMAL finite x (the scorers' only domain: Box-Muller's u1 ∈
/// [1e-7, 1)). x = 2^k·m with m ∈ [√2/2, √2) by exact bit moves, then the fdlibm logf kernel.
/// Twin: wnn_det_ln.
pub fn ln_det(x: f32) -> f32
{
	let bits = x.to_bits();
	let mut k = ((bits >> 23) & 0xff) as i32 - 127;
	let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
	if m > core::f32::consts::SQRT_2
	{
		m = m * 0.5;
		k += 1;
	}
	let f = m - 1.0;
	let s = f / (2.0 + f);
	let z = s * s;
	let w = z * z;
	let t1 = w * (LG2 + w * LG4);
	let t2 = z * (LG1 + w * LG3);
	let r = t2 + t1;
	let hfsq = 0.5 * f * f;
	let kf = k as f32;
	kf * LN2_HI - ((hfsq - (s * (hfsq + r) + kf * LN2_LO)) - f)
}

/// 2/π and the 3-part Cody-Waite split of π/2 (fdlibm's 24-bit pio2_1/2/3 cut shorter: hi has 8
/// significant bits, mid 12, so j·hi and j·mid are exact for |j| < 2^12).
const TWO_OVER_PI: f32 = 0.636_619_75;
const PIO2_HI: f32 = 1.570_312_5;
const PIO2_MID: f32 = 4.837_512_969_970_703e-4;
const PIO2_LO: f32 = 7.549_790_126e-8;
/// Taylor coefficients of sin / cos on [−π/4, π/4] (f32-rounded).
const S3: f32 = -0.166_666_67;
const S5: f32 = 8.333_333_5e-3;
const S7: f32 = -1.984_127e-4;
const S9: f32 = 2.755_731_9e-6;
const S11: f32 = -2.505_210_8e-8;
const C4: f32 = 4.166_666_8e-2;
const C6: f32 = -1.388_888_9e-3;
const C8: f32 = 2.480_158_8e-5;
const C10: f32 = -2.755_732e-7;

/// (quadrant j, reduced r ∈ [−π/4, π/4]) with x = j·π/2 + r, for |x| < 2^11.
fn reduce_pio2(x: f32) -> (i32, f32)
{
	let j = (x * TWO_OVER_PI + 0.5).floor();
	let r = ((x - j * PIO2_HI) - j * PIO2_MID) - j * PIO2_LO;
	(j as i32, r)
}

fn sin_kernel(r: f32) -> f32
{
	let z = r * r;
	r + (r * z) * (S3 + z * (S5 + z * (S7 + z * (S9 + z * S11))))
}

fn cos_kernel(r: f32) -> f32
{
	let z = r * r;
	let hz = 0.5 * z;
	let w = 1.0 - hz;
	w + (((1.0 - w) - hz) + (z * z) * (C4 + z * (C6 + z * (C8 + z * C10))))
}

/// sin(x) for |x| < 2^11 (the scorers' angles are a few rad). Twin: wnn_det_sin.
pub fn sin_det(x: f32) -> f32
{
	let (j, r) = reduce_pio2(x);
	match j & 3
	{
		0 => sin_kernel(r),
		1 => cos_kernel(r),
		2 => -sin_kernel(r),
		_ => -cos_kernel(r),
	}
}

/// cos(x) for |x| < 2^11. Twin: wnn_det_cos.
pub fn cos_det(x: f32) -> f32
{
	let (j, r) = reduce_pio2(x);
	match j & 3
	{
		0 => cos_kernel(r),
		1 => -sin_kernel(r),
		2 => -cos_kernel(r),
		_ => sin_kernel(r),
	}
}

/// f32 2π (the scorers' DIST_TWO_PI literal).
pub const TWO_PI_F: f32 = 6.2831855;

/// Box-Muller standard normal from u1 ∈ [1e-7, 1] (radius) and u2 ∈ [0, 1) (angle) — the
/// scorers' dist_gauss / ps_gauss body, the caller clamps u1. Twin: wnn_det_box_muller.
pub fn box_muller_det(u1: f32, u2: f32) -> f32
{
	(-2.0 * ln_det(u1)).sqrt() * cos_det(TWO_PI_F * u2)
}

/// expf's own split of ln 2 (fdlibm e_expf.c): hi has 15 significant bits, so k·hi is exact for |k| ≤ 2^8.
const EXP_LN2_HI: f32 = 6.931_457_5e-1;
const EXP_LN2_LO: f32 = 1.428_606_8e-6;
const EXP_INV_LN2: f32 = 1.442_695;
const EXP_P1: f32 = 1.666_662_5e-1;
const EXP_P2: f32 = -2.766_733_3e-3;
/// Above: +∞ (expf's overflow threshold). Below: 0 — the result would be subnormal, which the GPU may
/// flush, so BOTH sides flush (a deterministic definition, not an approximation the scorers can see).
const EXP_MAX: f32 = 88.722_83;
const EXP_MIN_NORMAL: f32 = -87.336_54;

/// CTRL-173 (ABI 113): e^x from + − × ÷ and exact bit moves only (fdlibm expf: x = k·ln2 + r, the
/// rational kernel on |r| ≤ ln2/2, then ·2^k). Twin: wnn_det_exp.
pub fn exp_det(x: f32) -> f32
{
	if x.is_nan()
	{
		return x;
	}
	if x > EXP_MAX
	{
		return f32::INFINITY;
	}
	if x < EXP_MIN_NORMAL
	{
		return 0.0;
	}
	let k = (x * EXP_INV_LN2 + if x < 0.0 { -0.5 } else { 0.5 }) as i32;
	let kf = k as f32;
	let hi = x - kf * EXP_LN2_HI;
	let lo = kf * EXP_LN2_LO;
	let r = hi - lo;
	let t = r * r;
	let c = r - t * (EXP_P1 + t * EXP_P2);
	let y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
	// 2^k as two exact factors (k ∈ [−126, 128]: one factor alone would overflow at k = 128).
	let h = k / 2;
	let two = |e: i32| f32::from_bits(((e + 127) as u32) << 23);
	y * two(h) * two(k - h)
}

/// CTRL-173 (ABI 113): a^g for a ≥ 0, g > 0 (the shape_gamma law's domain: a = |t| ∈ [0, 1]) as
/// exp(g·ln a); a below the smallest normal → 0, a = 1 → 1 exactly. Twin: wnn_det_pow.
pub fn pow_det(a: f32, g: f32) -> f32
{
	if a < f32::MIN_POSITIVE
	{
		return 0.0;
	}
	if a == 1.0
	{
		return 1.0;
	}
	exp_det(g * ln_det(a))
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// exp on a dense sweep of [−87.3, 88.7]: ≤ 2 ulp; e^0 = 1 exactly.
	#[test]
	fn exp_det_accuracy()
	{
		let mut worst = 0.0f64;
		for i in -873_000i32..=887_000
		{
			let x = i as f32 * 1e-4;
			worst = worst.max(ulps(exp_det(x), (x as f64).exp()));
		}
		assert_eq!(exp_det(0.0), 1.0);
		assert_eq!(exp_det(100.0), f32::INFINITY);
		assert_eq!(exp_det(-100.0), 0.0);
		assert!(worst <= 2.0, "exp_det worst {worst} ulp");
	}

	/// pow on the shape_gamma domain (a ∈ (0, 1], g ∈ [0.25, 4]): exp(g·ln a) carries ln's rounding
	/// times |g·ln a| (≤ 46 here), so the bound is relative: ≤ 2·(|g·ln a| + 2) ulp.
	#[test]
	fn pow_det_accuracy()
	{
		let mut worst = 0.0f64;
		for gi in 1..=16
		{
			let g = gi as f32 * 0.25;
			for i in 1..=100_000u32
			{
				let a = i as f32 * 1e-5;
				let (got, want) = (pow_det(a, g), (a as f64).powf(g as f64));
				if (got as f64 - want).abs() > 1e-30
				{
					let budget = ((g as f64) * (a as f64).ln()).abs() + 2.0;
					worst = worst.max(ulps(got, want) / budget);
				}
			}
		}
		assert_eq!(pow_det(0.0, 2.0), 0.0);
		assert_eq!(pow_det(1.0, 3.0), 1.0);
		assert!(worst <= 2.0, "pow_det worst {worst} × the (|g·ln a| + 2) ulp budget");
	}

	fn ulps(got: f32, want: f64) -> f64
	{
		let w = want as f32;
		let ulp = (f32::from_bits(w.abs().to_bits() + 1) - w.abs()) as f64;
		(got as f64 - want).abs() / ulp
	}

	/// ln on every Box-Muller radius input (k / 2^24 and the 1e-7 clamp) and a dense sweep: ≤ 2 ulp.
	#[test]
	fn ln_det_accuracy()
	{
		let mut worst = 0.0f64;
		for k in 1u32..(1 << 24)
		{
			let x = (k as f32 / 16_777_216.0).max(1e-7);
			worst = worst.max(ulps(ln_det(x), (x as f64).ln()));
		}
		for i in 0..200_000u32
		{
			let x = f32::from_bits(0x0080_0000 + i * 10_000);
			if x.is_finite()
			{
				worst = worst.max(ulps(ln_det(x), (x as f64).ln()));
			}
		}
		assert_eq!(ln_det(1.0), 0.0);
		assert!(worst <= 2.0, "ln_det worst {worst} ulp");
	}

	/// sin / cos on every Box-Muller angle (2π·k / 2^24) and on |x| ≤ 64: ≤ 2 ulp or 2e-8 absolute.
	#[test]
	fn sin_cos_det_accuracy()
	{
		let check = |x: f32, worst: &mut f64| {
			for (got, want) in [(sin_det(x), (x as f64).sin()), (cos_det(x), (x as f64).cos())]
			{
				let abs = (got as f64 - want).abs();
				if abs > 2e-8
				{
					*worst = worst.max(ulps(got, want));
				}
			}
		};
		let mut worst = 0.0f64;
		for k in 0u32..(1 << 24)
		{
			check(TWO_PI_F * (k as f32 / 16_777_216.0), &mut worst);
		}
		for i in -2_000_000i32..=2_000_000
		{
			check(i as f32 * 3.2e-5, &mut worst);
		}
		assert_eq!(cos_det(0.0), 1.0);
		assert_eq!(sin_det(0.0), 0.0);
		assert!(worst <= 2.0, "sin/cos_det worst {worst} ulp beyond 2e-8 absolute");
	}

	/// asin / acos through atan2_det on a dense sweep of [−1, 1], ends included.
	#[test]
	fn asin_acos_det_accuracy()
	{
		let mut worst = 0.0f64;
		for i in -1_000_000i32..=1_000_000
		{
			let s = i as f32 * 1e-6;
			worst = worst.max(((asin_det(s) as f64) - (s as f64).asin()).abs());
			worst = worst.max(((acos_det(s) as f64) - (s as f64).acos()).abs());
		}
		assert_eq!(acos_det(1.0), 0.0);
		assert_eq!(asin_det(0.0), 0.0);
		assert!(worst < 6e-7, "asin/acos_det worst {worst:e} rad");
	}

	/// atan2_det against f64 atan2 over a dense grid incl. axes and octant edges:
	/// within 3e-7 rad (≈ 1.25 f32 ulps at π; measured 2.64e-7).
	#[test]
	fn atan2_det_accuracy()
	{
		let mut worst = 0.0f64;
		for i in -200..=200
		{
			for j in -200..=200
			{
				let (y, x) = (i as f32 * 0.013, j as f32 * 0.011);
				if x == 0.0 && y == 0.0
				{
					continue;
				}
				let got = atan2_det(y, x) as f64;
				let want = (y as f64).atan2(x as f64);
				let mut d = (got - want).abs();
				if (d - 2.0 * std::f64::consts::PI).abs() < 1e-5
				{
					d = 0.0; // ±π branch on y = ±0, x < 0
				}
				worst = worst.max(d);
			}
		}
		assert!(worst < 3.0e-7, "atan2_det worst error {worst:e} rad");
		assert_eq!(atan2_det(0.0, 0.0), 0.0);
		assert_eq!(atan2_det(0.0, 1.0), 0.0);
		assert_eq!(atan2_det(1.0, 0.0), PI_2_F);
		assert_eq!(atan2_det(-1.0, 0.0), -PI_2_F);
	}
}
