//! CTRL-101 Phase A §1.3 (docs/ctrl101_trajectory_tracking_design.md): the per-episode
//! TRAIN reference draw (`--track fig8`). TEST / VAL references are fixed and handed to
//! the scorers as tables (ref_table.rs); this type only randomises TRAINING episodes.
//!
//! THE DRAW (one call per training episode, AFTER the collective-jitter draw of
//! episode_regime::draw_translation_episode, so a tracking-off run's loop rng sequence is
//! untouched): six uniforms, ALWAYS all six whatever the kind (fixed draw count ⇒ the
//! episodes after a hold episode see the same rng stream as after a figure-8 one):
//!   u0 kind     hold if u0 < hold_frac, else figure-8
//!   u1 T        log-uniform on [t_lo, t_hi]
//!   u2 phase    φ0 = u2·T
//!   u3 dir      d = +1 if u3 < 0.5 else −1
//!   u4 rotation ψ_r = u4·2π if rotate, else 0
//!   u5 start    ramp from hover (t_r = ramp_s) if u5 < ramp_frac, else AT SPEED (t_r = 0:
//!               the vehicle starts with v_ref(0) added to its drawn velocity)

use rand::rngs::SmallRng;
use rand::Rng;
use std::f64::consts::TAU;

use crate::ref_traj::{Fig8, RefTraj};

/// Kwarg floats: [t_lo, t_hi, hold_frac, ramp_frac, ramp_s, rotate (0/1), lead_s].
pub(crate) const TRACK_SPEC_LEN: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TrackSpec
{
	t_lo: f64,
	t_hi: f64,
	hold_frac: f64,
	ramp_frac: f64,
	ramp_s: f64,
	rotate: bool,
	lead_s: f64,
}

/// One training episode's reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TrackDraw
{
	pub(crate) traj: RefTraj,
	/// True ⇒ the episode starts ON the reference AT SPEED (add v_ref(0) to the start).
	pub(crate) at_speed: bool,
}

impl TrackSpec
{
	/// From the RewardGatedConfigPacked kwarg (None ⇒ tracking off).
	pub(crate) fn from_kwarg(v: Option<&[f32]>) -> Result<Option<TrackSpec>, String>
	{
		let Some(v) = v
		else
		{
			return Ok(None);
		};
		if v.len() != TRACK_SPEC_LEN
		{
			return Err(format!("track: need {TRACK_SPEC_LEN} values [t_lo, t_hi, hold_frac, ramp_frac, ramp_s, rotate, lead_s], got {}", v.len()));
		}
		let f = |i: usize| v[i] as f64;
		let s = TrackSpec { t_lo: f(0), t_hi: f(1), hold_frac: f(2), ramp_frac: f(3), ramp_s: f(4), rotate: v[5] != 0.0, lead_s: f(6) };
		s.validate()?;
		Ok(Some(s))
	}

	fn validate(&self) -> Result<(), String>
	{
		let frac = |x: f64| (0.0..=1.0).contains(&x);
		if !(self.t_lo > 0.0 && self.t_hi >= self.t_lo && self.t_hi.is_finite())
		{
			return Err(format!("track: period range must be 0 < t_lo <= t_hi (got {} .. {})", self.t_lo, self.t_hi));
		}
		if !(frac(self.hold_frac) && frac(self.ramp_frac))
		{
			return Err(format!("track: hold_frac / ramp_frac must be in [0, 1] (got {} / {})", self.hold_frac, self.ramp_frac));
		}
		if !(self.ramp_s.is_finite() && self.ramp_s >= 0.0 && self.lead_s.is_finite() && self.lead_s >= 0.0)
		{
			return Err(format!("track: ramp_s and lead_s must be >= 0 (got {} / {})", self.ramp_s, self.lead_s));
		}
		Ok(())
	}

	pub(crate) fn lead_s(&self) -> f64
	{
		self.lead_s
	}

	/// The kwarg floats back (the PyO3 getter / provenance).
	pub(crate) fn to_kwarg(&self) -> Vec<f32>
	{
		let r = if self.rotate { 1.0 } else { 0.0 };
		[self.t_lo, self.t_hi, self.hold_frac, self.ramp_frac, self.ramp_s, r, self.lead_s].map(|x| x as f32).to_vec()
	}

	/// The six draws (see the module doc); `force_ramp` = a scorer-side fold, which can
	/// only start from hover (the scorers' ICs carry no initial horizontal velocity).
	pub(crate) fn draw(&self, rng: &mut SmallRng, force_ramp: bool) -> TrackDraw
	{
		let u: [f64; 6] = std::array::from_fn(|_| rng.gen::<f64>());
		let period = (self.t_lo.ln() + u[1] * (self.t_hi.ln() - self.t_lo.ln())).exp();
		let dir = if u[3] < 0.5 { 1.0 } else { -1.0 };
		let rot = if self.rotate { u[4] * TAU } else { 0.0 };
		let at_speed = !force_ramp && u[5] >= self.ramp_frac;
		if u[0] < self.hold_frac
		{
			return TrackDraw { traj: RefTraj::Hold, at_speed: false };
		}
		let ramp = if at_speed { 0.0 } else { self.ramp_s };
		let f = Fig8::new(period, u[2] * period, dir, rot, ramp).expect("track: draw validated by TrackSpec");
		TrackDraw { traj: RefTraj::Fig8(f), at_speed }
	}
}

#[cfg(test)]
mod tests
{
	use super::*;
	use rand::SeedableRng;

	fn spec() -> TrackSpec
	{
		TrackSpec::from_kwarg(Some(&[3.5, 20.0, 0.25, 0.25, 1.0, 1.0, 0.15])).unwrap().unwrap()
	}

	#[test]
	fn kwarg_round_trips_and_refuses()
	{
		assert_eq!(TrackSpec::from_kwarg(None).unwrap(), None);
		let s = spec();
		assert_eq!(TrackSpec::from_kwarg(Some(&s.to_kwarg())).unwrap(), Some(s));
		for bad in [[0.0, 20.0, 0.25, 0.25, 1.0, 1.0, 0.15], [5.0, 4.0, 0.25, 0.25, 1.0, 1.0, 0.15], [3.5, 20.0, 1.5, 0.25, 1.0, 1.0, 0.15], [3.5, 20.0, 0.25, 0.25, 1.0, 1.0, -0.1]]
		{
			assert!(TrackSpec::from_kwarg(Some(&bad)).is_err(), "{bad:?}");
		}
		assert!(TrackSpec::from_kwarg(Some(&[1.0; 6])).is_err());
	}

	/// Always six draws, whatever the kind: the rng after the draw is the same stream.
	#[test]
	fn draw_count_is_fixed_and_mix_matches_the_fractions()
	{
		let s = spec();
		let (mut a, mut b) = (SmallRng::seed_from_u64(7), SmallRng::seed_from_u64(7));
		let (mut holds, mut at_speed, n) = (0usize, 0usize, 20_000usize);
		for _ in 0..n
		{
			let d = s.draw(&mut a, false);
			for _ in 0..6
			{
				let _: f64 = b.gen();
			}
			holds += matches!(d.traj, RefTraj::Hold) as usize;
			at_speed += d.at_speed as usize;
			if let RefTraj::Fig8(f) = d.traj
			{
				assert!((3.5..=20.0).contains(&f.period_s()));
				assert!(f.ramp_s() == 0.0 || f.ramp_s() == 1.0);
			}
		}
		assert_eq!(a.gen::<u64>(), b.gen::<u64>(), "the draw consumes exactly six uniforms");
		let (h, sp) = (holds as f64 / n as f64, at_speed as f64 / n as f64);
		assert!((h - 0.25).abs() < 0.02 && (sp - 0.75 * 0.75).abs() < 0.02, "hold {h}, at-speed {sp}");
		let mut c = SmallRng::seed_from_u64(9);
		assert!((0..2000).all(|_| !s.draw(&mut c, true).at_speed), "a scorer fold always ramps");
	}
}
