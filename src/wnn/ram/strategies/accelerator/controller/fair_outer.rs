//! CTRL-204: the outer loop of the fair PID and the geometric controller (fair_rival.rs).
//!
//!   a_des = a_ref(t+L) + k_d·v_ref(t+L) + k_p·e + k_v·ev + k_i·∫e          WORLD xy; e, ev at t
//!
//! k_p = omega², k_v = 2·zeta·omega, k_i = ki_ratio·omega³; k_d = the NOMINAL rotor drag (track_law.rs, MPCOF's own term).
//! On the hold there is no reference: e = -position, ev = -velocity, no feed-forward. The integral waits while the tilt
//! limit binds and may never ask for more than I_ACCEL_MAX.

use crate::fair_rival::OuterGains;
use crate::position_loop::{PositionLoop, TrackTilt};
use crate::ref_table::RefTable;

/// The most horizontal acceleration the integral may ask for (m/s²).
const I_ACCEL_MAX: f64 = 2.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct FairOuter
{
	pl: PositionLoop,
	ki: f64,
	rate_ff: f64,
	k_d: f64,
	lead: usize,
	every: usize,
	dt: f64,
	integral: [f64; 2],
}

/// One outer decision.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OuterCmd
{
	/// The wanted tilt (yaw 0) and the specific thrust that carries g + az with it.
	pub(crate) tilt: TrackTilt,
	/// The body rate the path's own tilt turns at, times rate_ff (rad/s).
	pub(crate) rate: [f64; 3],
}

impl FairOuter
{
	/// `max_tilt` = the scorer's own clamp for every rival, `k_d` = the nominal drag constant.
	pub(crate) fn new(g: OuterGains, gravity: f64, max_tilt: f64, k_d: f64, dt: f64) -> Result<FairOuter, String>
	{
		Ok(FairOuter {
			pl: PositionLoop::from_plant(gravity, g.omega, g.zeta, max_tilt)?,
			ki: g.ki_ratio * g.omega.powi(3),
			rate_ff: g.rate_ff,
			k_d: if g.drag { k_d } else { 0.0 },
			lead: (g.lead_s / dt).round() as usize,
			every: g.every,
			dt,
			integral: [0.0; 2],
		})
	}

	pub(crate) fn reset(&mut self)
	{
		self.integral = [0.0; 2];
	}

	pub(crate) fn lead(&self) -> usize
	{
		self.lead
	}

	fn feed_forward(&self, tab: &RefTable, k: usize) -> [f64; 2]
	{
		let r = tab.row(k).map(|x| x as f64);
		[r[4] + self.k_d * r[2], r[5] + self.k_d * r[3]]
	}

	/// Body rate of the path's tilt: its feed-forward tilt now against one decision ago (both already read), ZYX at yaw 0.
	fn path_rate(&self, tab: &RefTable, k: usize) -> [f64; 3]
	{
		if self.rate_ff == 0.0
		{
			return [0.0; 3];
		}
		let at = |i: usize| self.pl.tilt_ref_track([0.0; 2], [0.0; 2], self.feed_forward(tab, i), 0.0);
		let (now, was) = (at(k + self.lead), at((k + self.lead).saturating_sub(self.every)));
		let per_s = self.rate_ff / (self.every as f64 * self.dt);
		let (dr, dp) = ((now.roll - was.roll) * per_s, (now.pitch - was.pitch) * per_s);
		[dr, dp * now.roll.cos(), -dp * now.roll.sin()]
	}

	/// The decision at row k on the measured state [x, y, z, vx, vy, vz]; `az` = the vertical acceleration the thrust must also carry.
	pub(crate) fn decide(&mut self, reference: Option<(&RefTable, usize)>, s: [f32; 6], az: f64) -> OuterCmd
	{
		let (e, ev, ff, rate) = match reference
		{
			Some((tab, k)) =>
			{
				let (e, ev) = tab.errors(k, s);
				(e, ev, self.feed_forward(tab, k + self.lead), self.path_rate(tab, k))
			}
			None => ([-(s[0] as f64), -(s[1] as f64)], [-(s[3] as f64), -(s[4] as f64)], [0.0; 2], [0.0; 3]),
		};
		let a = [ff[0] + self.ki * self.integral[0], ff[1] + self.ki * self.integral[1]];
		let tilt = self.pl.tilt_ref_track(e, ev, a, az);
		self.integrate(e, tilt);
		OuterCmd { tilt, rate }
	}

	fn integrate(&mut self, e: [f64; 2], tilt: TrackTilt)
	{
		let max_tilt = self.pl.shape().3;
		if self.ki == 0.0 || tilt.roll.abs() >= max_tilt || tilt.pitch.abs() >= max_tilt
		{
			return;
		}
		let (h, lim) = (self.every as f64 * self.dt, I_ACCEL_MAX / self.ki);
		for i in 0..2
		{
			self.integral[i] = (self.integral[i] + e[i] * h).clamp(-lim, lim);
		}
	}

	/// The collective (pwm around `anchor`) that delivers specific thrust `n`.
	pub(crate) fn collective(&self, anchor: f64, n: f64) -> f64
	{
		self.pl.collective_ff(anchor, n)
	}
}
