//! CTRL-146 (ABI 90): the SHAPE reference kind (ref_traj::RefTraj::Shape) — one drawn path
//! (ref_polyline.rs / ref_quintic_chain.rs) flown through the SAME C² time warp from hover and the
//! SAME P(0) shift as the figure-8 (ref_traj.rs §1.1), so every shape starts on the vehicle, at
//! rest, and every consumer (scorers, teacher, rivals, the PPO env, a future training draw —
//! CTRL-113) reads it through RefTable exactly like a figure:
//!
//!   p_ref = P(s) − P(0),  v_ref = P'(s)·ṡ,  a_ref = P''(s)·ṡ² + P'(s)·s̈,  (s, ṡ, s̈) = time_warp(t_r, t).
//!
//! Which shape and how it is drawn lives in ref_shape_spec.rs (ShapeSpec).

use crate::ref_polyline::Polyline;
use crate::ref_quintic_chain::QuinticChain;
use crate::ref_traj::{time_warp, RefSample};

/// The drawn path in shape time s.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ShapePath
{
	Polyline(Polyline),
	Quintic(QuinticChain),
}

impl ShapePath
{
	fn eval(&self, s: f64) -> ([f64; 2], [f64; 2], [f64; 2])
	{
		match self
		{
			ShapePath::Polyline(p) => p.eval(s),
			ShapePath::Quintic(q) => q.eval(s),
		}
	}
}

/// One episode's shape reference: the path, the ramp, the start point P(0).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ShapeTraj
{
	path: ShapePath,
	ramp_s: f64,
	p0: [f64; 2],
}

impl ShapeTraj
{
	pub(crate) fn new(path: ShapePath, ramp_s: f64) -> Result<Self, String>
	{
		if !(ramp_s.is_finite() && ramp_s >= 0.0)
		{
			return Err(format!("shape: ramp {ramp_s} must be finite and >= 0"));
		}
		let p0 = path.eval(0.0).0;
		Ok(ShapeTraj { path, ramp_s, p0 })
	}

	/// p_ref, v_ref, a_ref at time t (s from the episode start).
	pub(crate) fn sample(&self, t: f64) -> RefSample
	{
		let (s, sd, sdd) = time_warp(self.ramp_s, t);
		let (p, dp, ddp) = self.path.eval(s);
		RefSample {
			p: [p[0] - self.p0[0], p[1] - self.p0[1]],
			v: [dp[0] * sd, dp[1] * sd],
			a: [ddp[0] * sd * sd + dp[0] * sdd, ddp[1] * sd * sd + dp[1] * sdd],
		}
	}
}
