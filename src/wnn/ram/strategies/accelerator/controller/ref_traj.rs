//! CTRL-101 §1.1 (docs/ctrl101_trajectory_tracking_design.md): THE reference definition.
//!
//! One f64 function per kind. Every consumer (teacher, rivals, scorer, the host-built f32
//! table of §1.2 when Phase A lands) reads the reference from here; nothing else
//! re-derives it.
//!
//! FIGURE-8 (2 m × 1 m, WORLD xy, z_ref constant, yaw_ref 0), per-episode parameters
//! (T, phase φ0 [a TIME offset in s], direction d = ±1, rotation ψ_r, ramp t_r):
//!
//!   P(s)   = R(ψ_r)·([cos ω(s+φ0), ½·d·sin 2ω(s+φ0)] − [cos ωφ0, ½·d·sin 2ωφ0])   (P(0) = 0)
//!   P'(s)  = R(ψ_r)·ω ·[−sin ω(s+φ0),  d·cos 2ω(s+φ0)]
//!   P''(s) = R(ψ_r)·ω²·[−cos ω(s+φ0), −2d·sin 2ω(s+φ0)]
//!
//! TIME WARP (the C² ramp from hover), τ = t/t_r:
//!   t <  t_r:  s = t_r(τ³ − τ⁴/2),  ṡ = 3τ² − 2τ³,  s̈ = 6(τ − τ²)/t_r
//!   t >= t_r:  s = t − t_r/2,       ṡ = 1,          s̈ = 0
//! p_ref = P(s), v_ref = P'(s)·ṡ, a_ref = P''(s)·ṡ² + P'(s)·s̈.
//!
//! The shift by P(0) puts the reference on the episode's start point, so the existing
//! start draw IS the initial tracking error (every metric and input is a difference).
//! The smoothstep on ṡ keeps a_ref continuous at t = 0 and t = t_r (a linear speed ramp
//! would step a_ref and kick the feed-forward). The ramp is never scored: every metric
//! window starts at t_r (§6.1).
//!
//! HOLD is the degenerate kind (P ≡ 0).
//!
//! CTRL-146 (ABI 90): SHAPE is the third kind — the SimpleFlight benchmark shapes (pentagram,
//! zigzag, polynomial; Chen et al. 2025 §V-A.1) and the waypoint mission's reference, built by
//! ref_shape.rs on the SAME warp and the SAME P(0) shift. Fig8 / Hold are unchanged (the warp
//! moved to `time_warp`, the same arithmetic).

use std::f64::consts::TAU;
use std::sync::Arc;

use crate::ref_shape::ShapeTraj;

/// (s, ṡ, s̈) of the C² time warp of ramp `tr` at time t (see the module doc). THE warp of
/// every kind: Fig8::warp and ShapeTraj call it (moved here verbatim from Fig8::warp, CTRL-146).
#[inline]
pub(crate) fn time_warp(tr: f64, t: f64) -> (f64, f64, f64)
{
	if t >= tr
	{
		return (t - 0.5 * tr, 1.0, 0.0);
	}
	let tau = t / tr;
	let (t2, t3) = (tau * tau, tau * tau * tau);
	(tr * (t3 - 0.5 * t3 * tau), 3.0 * t2 - 2.0 * t3, 6.0 * (tau - t2) / tr)
}

/// The reference at one instant (WORLD xy; m, m/s, m/s²).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RefSample
{
	pub(crate) p: [f64; 2],
	pub(crate) v: [f64; 2],
	pub(crate) a: [f64; 2],
}

/// The figure-8 of §1.1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fig8
{
	period_s: f64,
	phase_s: f64,
	dir: f64,
	rot_rad: f64,
	ramp_s: f64,
}

/// One reference kind (§1.1). Hold = the position-hold task (P ≡ 0). CTRL-146: Shape = a
/// SimpleFlight benchmark shape or a waypoint mission (ref_shape.rs), shared read-only.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum RefTraj
{
	Hold,
	Fig8(Fig8),
	Shape(Arc<ShapeTraj>),
}

impl Fig8
{
	/// `dir` must be ±1, `period_s` > 0, `ramp_s` >= 0 (0 = no ramp, s = t).
	pub(crate) fn new(period_s: f64, phase_s: f64, dir: f64, rot_rad: f64, ramp_s: f64) -> Result<Self, String>
	{
		if !(period_s.is_finite() && period_s > 0.0)
		{
			return Err(format!("Fig8: period must be positive-finite, got {period_s}"));
		}
		if dir != 1.0 && dir != -1.0
		{
			return Err(format!("Fig8: direction must be +1 or -1, got {dir}"));
		}
		if !(ramp_s.is_finite() && ramp_s >= 0.0) || !phase_s.is_finite() || !rot_rad.is_finite()
		{
			return Err(format!("Fig8: ramp {ramp_s} must be >= 0 and phase/rotation finite"));
		}
		Ok(Fig8 { period_s, phase_s, dir, rot_rad, ramp_s })
	}

	/// The TEST reference (§1.3): phase 0, d = +1, ψ_r = 0, the given ramp.
	pub(crate) fn test(period_s: f64, ramp_s: f64) -> Result<Self, String>
	{
		Fig8::new(period_s, 0.0, 1.0, 0.0, ramp_s)
	}

	pub(crate) fn omega(&self) -> f64
	{
		TAU / self.period_s
	}

	#[cfg(test)]
	pub(crate) fn period_s(&self) -> f64
	{
		self.period_s
	}

	pub(crate) fn ramp_s(&self) -> f64
	{
		self.ramp_s
	}

	/// Test-only: (phase_s, dir, rot_rad) — CTRL-107 lever 2 pins that the period distribution
	/// moves nothing else of a training draw.
	#[cfg(test)]
	pub(crate) fn phase_dir_rot(&self) -> (f64, f64, f64)
	{
		(self.phase_s, self.dir, self.rot_rad)
	}

	/// (s, ṡ, s̈) of the C² time warp at time t.
	pub(crate) fn warp(&self, t: f64) -> (f64, f64, f64)
	{
		time_warp(self.ramp_s, t)
	}

	/// Unrotated, unshifted shape and its first two derivatives in s at the phase-shifted s.
	fn shape(&self, s: f64) -> ([f64; 2], [f64; 2], [f64; 2])
	{
		let (w, d) = (self.omega(), self.dir);
		let th = w * (s + self.phase_s);
		let (s1, c1) = th.sin_cos();
		let (s2, c2) = (2.0 * th).sin_cos();
		([c1, 0.5 * d * s2], [-w * s1, w * d * c2], [-w * w * c1, -2.0 * w * w * d * s2])
	}

	fn rotate(&self, v: [f64; 2]) -> [f64; 2]
	{
		let (s, c) = self.rot_rad.sin_cos();
		[c * v[0] - s * v[1], s * v[0] + c * v[1]]
	}

	/// p_ref, v_ref, a_ref at time t (s from the episode start).
	pub(crate) fn sample(&self, t: f64) -> RefSample
	{
		let (s, sd, sdd) = self.warp(t);
		let (p, dp, ddp) = self.shape(s);
		let (p0, _, _) = self.shape(0.0);
		RefSample {
			p: self.rotate([p[0] - p0[0], p[1] - p0[1]]),
			v: self.rotate([dp[0] * sd, dp[1] * sd]),
			a: self.rotate([ddp[0] * sd * sd + dp[0] * sdd, ddp[1] * sd * sd + dp[1] * sdd]),
		}
	}

	/// The TEST episode length (s): the ramp plus `laps` full periods.
	pub(crate) fn episode_s(&self, laps: f64) -> f64
	{
		self.ramp_s + laps * self.period_s
	}
}

impl RefTraj
{
	pub(crate) fn sample(&self, t: f64) -> RefSample
	{
		match self
		{
			RefTraj::Hold => RefSample::default(),
			RefTraj::Fig8(f) => f.sample(t),
			RefTraj::Shape(sh) => sh.sample(t),
		}
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	const TS: [f64; 3] = [15.0, 5.5, 3.5];

	fn norm(v: [f64; 2]) -> f64
	{
		(v[0] * v[0] + v[1] * v[1]).sqrt()
	}

	/// A spread of non-TEST parameterisations (phase, both directions, rotations).
	fn variants(period: f64) -> Vec<Fig8>
	{
		let mut out = Vec::new();
		for (phase, dir, rot) in [(0.0, 1.0, 0.0), (0.37 * period, -1.0, 1.1), (0.81 * period, 1.0, -2.6)]
		{
			out.push(Fig8::new(period, phase, dir, rot, 1.0).unwrap());
		}
		out
	}

	/// The reference starts ON the vehicle, at rest, unaccelerated: P(0) = 0 and the
	/// ramp has ṡ = s̈ = 0 at t = 0, whatever the phase / direction / rotation.
	#[test]
	fn starts_at_the_origin_at_rest()
	{
		for t_p in TS
		{
			for f in variants(t_p)
			{
				let r = f.sample(0.0);
				assert!(norm(r.p) < 1e-15 && norm(r.v) == 0.0 && norm(r.a) == 0.0, "{f:?}: {r:?}");
			}
		}
	}

	/// v_ref and a_ref are the time derivatives of p_ref and v_ref (central differences),
	/// inside the ramp and after it.
	#[test]
	fn derivatives_match_finite_differences()
	{
		let h = 1e-5;
		for t_p in TS
		{
			for f in variants(t_p)
			{
				for t in [0.13, 0.5, 0.91, 1.7, 3.3, 0.6 * t_p + 1.0]
				{
					let (m, c, p) = (f.sample(t - h), f.sample(t), f.sample(t + h));
					for k in 0..2
					{
						let dv = (p.p[k] - m.p[k]) / (2.0 * h);
						let da = (p.v[k] - m.v[k]) / (2.0 * h);
						assert!((dv - c.v[k]).abs() < 1e-6 * (1.0 + c.v[k].abs()), "T {t_p} t {t} axis {k}: v {} vs fd {dv}", c.v[k]);
						assert!((da - c.a[k]).abs() < 1e-5 * (1.0 + c.a[k].abs()), "T {t_p} t {t} axis {k}: a {} vs fd {da}", c.a[k]);
					}
				}
			}
		}
	}

	/// C² at the end of the ramp: s, ṡ and s̈ (hence p, v, a) are continuous at t_r.
	#[test]
	fn ramp_is_c2_at_its_end()
	{
		let f = Fig8::test(3.5, 1.0).unwrap();
		let (a, b) = (f.warp(1.0 - 1e-9), f.warp(1.0));
		assert!((a.0 - b.0).abs() < 1e-8 && (a.1 - b.1).abs() < 1e-8 && (a.2 - b.2).abs() < 1e-7, "{a:?} vs {b:?}");
		assert_eq!(b, (0.5, 1.0, 0.0), "after the ramp the warp is s = t − t_r/2");
		let (ra, rb) = (f.sample(1.0 - 1e-9), f.sample(1.0));
		for k in 0..2
		{
			assert!((ra.a[k] - rb.a[k]).abs() < 1e-6, "a_ref jumps at t_r: {ra:?} vs {rb:?}");
		}
	}

	/// Sampled peaks over one lap after the ramp.
	fn lap_peaks(f: &Fig8) -> (f64, f64, f64, [f64; 2], [f64; 2])
	{
		let (mut vmax, mut amax, mut aymax) = (0.0f64, 0.0f64, 0.0f64);
		let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
		let n = 200_000;
		for i in 0..n
		{
			let r = f.sample(f.ramp_s() + f.period_s() * i as f64 / n as f64);
			vmax = vmax.max(norm(r.v));
			amax = amax.max(norm(r.a));
			aymax = aymax.max(r.a[1].abs());
			for k in 0..2
			{
				lo[k] = lo[k].min(r.p[k]);
				hi[k] = hi[k].max(r.p[k]);
			}
		}
		(vmax, amax, aymax, lo, hi)
	}

	/// §0 "Reference kinematics": peak speed √2·ω, peak |a| 2.125·ω², peak a_y 2·ω², a
	/// 2 m × 1 m figure; and the table's T = 3.5 tilt at the peak (34.9°).
	#[test]
	fn peak_kinematics_match_the_design_table()
	{
		for t_p in TS
		{
			let f = Fig8::test(t_p, 1.0).unwrap();
			let w = f.omega();
			let (vmax, amax, aymax, lo, hi) = lap_peaks(&f);
			assert!((vmax / (2f64.sqrt() * w) - 1.0).abs() < 1e-6, "T {t_p}: peak v {vmax}");
			assert!((amax / (2.125 * w * w) - 1.0).abs() < 1e-6, "T {t_p}: peak |a| {amax}");
			assert!((aymax / (2.0 * w * w) - 1.0).abs() < 1e-6, "T {t_p}: peak a_y {aymax}");
			assert!((hi[0] - lo[0] - 2.0).abs() < 1e-6 && (hi[1] - lo[1] - 1.0).abs() < 1e-6, "T {t_p}: extent {lo:?}..{hi:?}");
		}
		let w = Fig8::test(3.5, 1.0).unwrap().omega();
		let tilt = (2.125 * w * w / 9.81f64).atan().to_degrees();
		assert!((tilt - 34.9).abs() < 0.05, "T = 3.5 tilt at peak |a| = {tilt}°");
	}

	/// After the ramp the reference is periodic with period T.
	#[test]
	fn periodic_after_the_ramp()
	{
		for f in variants(5.5)
		{
			for t in [1.0, 2.2, 4.9]
			{
				let (a, b) = (f.sample(t), f.sample(t + 5.5));
				for k in 0..2
				{
					assert!((a.p[k] - b.p[k]).abs() < 1e-12 && (a.v[k] - b.v[k]).abs() < 1e-12 && (a.a[k] - b.a[k]).abs() < 1e-11);
				}
			}
		}
	}

	#[test]
	fn hold_is_identically_zero_and_bad_parameters_are_refused()
	{
		assert_eq!(RefTraj::Hold.sample(3.7), RefSample::default());
		let f = Fig8::test(3.5, 1.0).unwrap();
		assert_eq!(RefTraj::Fig8(f).sample(2.3), f.sample(2.3), "the enum is the kind's own definition");
		assert!(Fig8::new(0.0, 0.0, 1.0, 0.0, 1.0).is_err());
		assert!(Fig8::new(5.5, 0.0, 0.5, 0.0, 1.0).is_err());
		assert!(Fig8::new(5.5, 0.0, 1.0, 0.0, -1.0).is_err());
		let none = Fig8::test(5.5, 0.0).unwrap();
		assert_eq!(none.warp(0.7), (0.7, 1.0, 0.0), "ramp 0 ⇒ s = t");
	}
}
