//! CTRL-220: THE clamped sum of the measured sideways position error (WORLD xy), one formula for the fair PID / geometric (fair_outer.rs)
//! and the MPCOF cascade (rival_probe.rs, docs/ctrl220_sideways_integral_prereg.md).
//!
//!   a_i = k_i·∫e,   k_i = ki_ratio·omega³,   |a_i| <= I_ACCEL_MAX per axis
//!
//! It is summed once per outer decision and waits while the tilt limit binds. ki_ratio 0 sums nothing.
//!
//! CTRL-221: `bounded_add` and `at_tilt_limit` are that sum's two rules. The student's own sum (tail_extra.rs, an INPUT, no gain) uses the same two in f32,
//! and controller_rollout.metal `xt_apply` is their bit-identical twin.

use std::ops::{Add, Mul, Neg};

use crate::position_loop::PositionLoop;
use crate::ref_table::RefTable;
use crate::track_law::{TrackCmd, TrackLaw};

/// The most horizontal acceleration the integral may ask for (m/s²).
const I_ACCEL_MAX: f64 = 2.0;

/// sum + e·h, kept within ±lim: a product, a sum, two comparisons (no fused multiply-add).
#[inline]
pub(crate) fn bounded_add<T>(sum: T, e: T, h: T, lim: T) -> T
where
	T: Copy + PartialOrd + Add<Output = T> + Mul<Output = T> + Neg<Output = T>,
{
	let s = sum + e * h;
	if s < -lim
	{
		-lim
	}
	else if s > lim
	{
		lim
	}
	else
	{
		s
	}
}

/// The wanted (roll, pitch) stands at the tilt limit: the sum waits.
#[inline]
pub(crate) fn at_tilt_limit<T: Copy + PartialOrd + Neg<Output = T>>(tilt: (T, T), max_tilt: T) -> bool
{
	let over = |v: T| v >= max_tilt || v <= -max_tilt;
	over(tilt.0) || over(tilt.1)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SidewaysIntegral
{
	ki: f64,
	/// Seconds between two outer decisions, and the physical ticks they are.
	h: f64,
	every: usize,
	sum: [f64; 2],
}

impl SidewaysIntegral
{
	pub(crate) fn new(ki_ratio: f64, omega: f64, every: usize, dt: f64) -> SidewaysIntegral
	{
		SidewaysIntegral { ki: ki_ratio * omega.powi(3), h: every as f64 * dt, every, sum: [0.0; 2] }
	}

	pub(crate) fn reset(&mut self)
	{
		self.sum = [0.0; 2];
	}

	/// The acceleration it asks for now (m/s², WORLD xy).
	pub(crate) fn accel(&self) -> [f64; 2]
	{
		[self.ki * self.sum[0], self.ki * self.sum[1]]
	}

	/// One outer decision's error, after the tilt it led to: nothing is summed at the tilt limit.
	pub(crate) fn add(&mut self, e: [f64; 2], tilt: (f64, f64), max_tilt: f64)
	{
		if self.ki == 0.0 || at_tilt_limit(tilt, max_tilt)
		{
			return;
		}
		let lim = I_ACCEL_MAX / self.ki;
		for i in 0..2
		{
			self.sum[i] = bounded_add(self.sum[i], e[i], self.h, lim);
		}
	}

	/// The MPCOF cascade's outer command at physical tick `t` on the measured state [x, y, z, vx, vy, vz], its own two laws with the sum
	/// added to the wanted acceleration: the tracking law with a reference, the hold law (no thrust feed-forward) without one.
	pub(crate) fn command(&mut self, track: Option<(&TrackLaw, &RefTable, usize)>, hold: &PositionLoop, s: [f32; 6], t: usize) -> TrackCmd
	{
		let a = self.accel();
		let (e, tilt, cmd) = match track
		{
			Some((law, tab, k)) =>
			{
				let (tt, cmd) = law.command_plus(tab, k, s, 0.0, a);
				(tab.errors(k, s).0, (tt.roll, tt.pitch), cmd)
			}
			None =>
			{
				let e = [-(s[0] as f64), -(s[1] as f64)];
				let (r, p) = hold.tilt_ref_plus(e, [s[3] as f64, s[4] as f64], a);
				(e, (r, p), TrackCmd { target: [r as f32, p as f32, 0.0], coll_ff: 0.0 })
			}
		};
		if t % self.every == 0
		{
			self.add(e, tilt, hold.shape().3);
		}
		cmd
	}
}
