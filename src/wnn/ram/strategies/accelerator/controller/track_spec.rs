//! CTRL-101 Phase A §1.3 (docs/ctrl101_trajectory_tracking_design.md): the per-episode
//! TRAIN reference draw (`--track fig8`). TEST / VAL references are fixed and handed to
//! the scorers as tables (ref_table.rs); this type only randomises TRAINING episodes.
//!
//! THE DRAW (one call per training episode, AFTER the collective-jitter draw of
//! episode_regime::draw_translation_episode, so a tracking-off run's loop rng sequence is
//! untouched): six uniforms, ALWAYS all six whatever the kind (fixed draw count ⇒ the
//! episodes after a hold episode see the same rng stream as after a figure-8 one):
//!   u0 kind     hold if u0 < hold_frac, else figure-8
//!   u1 T        log-uniform on [t_lo, t_hi] (default; CTRL-107 lever 2, ABI 83: PeriodDist —
//!               freq = 1/T uniform, fastmix = u1 SPLIT at p into a fast log-uniform component
//!               and today's; never a seventh uniform)
//!   u2 phase    φ0 = u2·T
//!   u3 dir      d = +1 if u3 < 0.5 else −1
//!   u4 rotation ψ_r = u4·2π if rotate, else 0
//!   u5 start    ramp from hover (t_r = ramp_s) if u5 < ramp_frac, else AT SPEED (t_r = 0:
//!               the vehicle starts with v_ref(0) added to its drawn velocity)

use rand::rngs::SmallRng;
use rand::Rng;
use std::f64::consts::TAU;

use crate::ref_traj::{Fig8, RefTraj};

/// Kwarg floats: [t_lo, t_hi, hold_frac, ramp_frac, ramp_s, rotate (0/1), lead_s] = the
/// log-uniform period draw (ABI 78..82, unchanged).
pub(crate) const TRACK_SPEC_LEN: usize = 7;
/// CTRL-107 lever 2 (ABI 83): the 7 floats + [dist (1 = freq, 2 = fastmix), p, lo, hi] — ONLY
/// when the period distribution is not log-uniform (one encoding per spec: the 7-float kwarg
/// keeps meaning today's draw; an 11-float kwarg naming log-uniform is refused).
pub(crate) const TRACK_SPEC_LEN_TDIST: usize = 11;

/// CTRL-107 lever 2 (--track-T-dist): the TRAIN period distribution. Every variant reads ONE
/// uniform (u1), so the draw count stays six.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PeriodDist
{
	/// log-uniform on [t_lo, t_hi] (ABI 78..82; the default).
	LogUniform,
	/// f = 1/T uniform on [1/t_hi, 1/t_lo] (u1 = 0 -> t_lo, as log-uniform).
	Freq,
	/// u1 < p: log-uniform on [lo, hi] with u1/p; else log-uniform on [t_lo, t_hi] with
	/// (u1 - p)/(1 - p). t_lo <= lo < hi <= t_hi, 0 < p < 1.
	FastMix { p: f64, lo: f64, hi: f64 },
}

impl PeriodDist
{
	fn from_floats(v: &[f32]) -> Result<PeriodDist, String>
	{
		let (code, p, lo, hi) = (v[0], v[1] as f64, v[2] as f64, v[3] as f64);
		match code
		{
			c if c == 1.0 && p == 0.0 && lo == 0.0 && hi == 0.0 => Ok(PeriodDist::Freq),
			c if c == 2.0 => Ok(PeriodDist::FastMix { p, lo, hi }),
			_ => Err(format!("track: period dist [{code}, {p}, {lo}, {hi}] is not freq [1, 0, 0, 0] or fastmix [2, p, lo, hi] (log-uniform is the 7-float kwarg)")),
		}
	}

	fn to_floats(&self) -> Option<[f64; 4]>
	{
		match *self
		{
			PeriodDist::LogUniform => None,
			PeriodDist::Freq => Some([1.0, 0.0, 0.0, 0.0]),
			PeriodDist::FastMix { p, lo, hi } => Some([2.0, p, lo, hi]),
		}
	}
}

/// THE log-uniform map (the ABI 78..82 expression, verbatim).
fn log_uniform(lo: f64, hi: f64, u: f64) -> f64
{
	(lo.ln() + u * (hi.ln() - lo.ln())).exp()
}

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
	t_dist: PeriodDist,
	/// CTRL-110 (ABI 84): preview TAIL rows (s) every drawn table carries past its lead rows
	/// (RefTable::build_tail) — set by the MLP DAgger trainer for a head that reads a reference
	/// preview, never part of the kwarg (0 ⇒ the ABI-83 table).
	tail_s: f64,
}

/// One training episode's reference. (Not Copy since CTRL-146: RefTraj::Shape shares its path.)
#[derive(Clone, Debug, PartialEq)]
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
		if v.len() != TRACK_SPEC_LEN && v.len() != TRACK_SPEC_LEN_TDIST
		{
			return Err(format!("track: need {TRACK_SPEC_LEN} values [t_lo, t_hi, hold_frac, ramp_frac, ramp_s, rotate, lead_s] (+ 4 [dist, p, lo, hi] = {TRACK_SPEC_LEN_TDIST} for --track-T-dist), got {}", v.len()));
		}
		let t_dist = if v.len() == TRACK_SPEC_LEN { PeriodDist::LogUniform } else { PeriodDist::from_floats(&v[TRACK_SPEC_LEN..])? };
		let f = |i: usize| v[i] as f64;
		let s = TrackSpec { t_lo: f(0), t_hi: f(1), hold_frac: f(2), ramp_frac: f(3), ramp_s: f(4), rotate: v[5] != 0.0, lead_s: f(6), t_dist, tail_s: 0.0 };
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
		if let PeriodDist::FastMix { p, lo, hi } = self.t_dist
		{
			if !(p > 0.0 && p < 1.0 && self.t_lo <= lo && lo < hi && hi <= self.t_hi)
			{
				return Err(format!("track: fastmix needs 0 < p < 1 and t_lo <= lo < hi <= t_hi (got p {p}, [{lo}, {hi}] in [{}, {}])", self.t_lo, self.t_hi));
			}
		}
		Ok(())
	}

	/// The TRAIN period from the ONE uniform u1 (module doc). Log-uniform is the ABI 78..82
	/// expression bit for bit (no clamp); the others are clamped into [t_lo, t_hi] (f64 rounding
	/// of 1/f or of a component's exp(ln) at the edges).
	fn period(&self, u: f64) -> f64
	{
		match self.t_dist
		{
			PeriodDist::LogUniform => log_uniform(self.t_lo, self.t_hi, u),
			PeriodDist::Freq =>
			{
				let (f_hi, f_lo) = (1.0 / self.t_lo, 1.0 / self.t_hi);
				(1.0 / (f_hi - u * (f_hi - f_lo))).clamp(self.t_lo, self.t_hi)
			}
			PeriodDist::FastMix { p, lo, hi } =>
			{
				let t = if u < p { log_uniform(lo, hi, u / p) } else { log_uniform(self.t_lo, self.t_hi, (u - p) / (1.0 - p)) };
				t.clamp(self.t_lo, self.t_hi)
			}
		}
	}

	pub(crate) fn lead_s(&self) -> f64
	{
		self.lead_s
	}

	/// CTRL-110: the preview tail (s) the drawn tables carry.
	pub(crate) fn tail_s(&self) -> f64
	{
		self.tail_s
	}

	/// CTRL-110: carry `tail_s` seconds of preview rows (validated by RefTable::tail_steps).
	pub(crate) fn set_tail_s(&mut self, tail_s: f64, dt: f64) -> Result<(), String>
	{
		crate::ref_table::RefTable::tail_steps(tail_s, dt)?;
		self.tail_s = tail_s;
		Ok(())
	}

	/// The kwarg floats back (the PyO3 getter / provenance).
	pub(crate) fn to_kwarg(&self) -> Vec<f32>
	{
		let r = if self.rotate { 1.0 } else { 0.0 };
		let mut v = [self.t_lo, self.t_hi, self.hold_frac, self.ramp_frac, self.ramp_s, r, self.lead_s].map(|x| x as f32).to_vec();
		if let Some(d) = self.t_dist.to_floats()
		{
			v.extend(d.map(|x| x as f32));
		}
		v
	}

	/// The six draws (see the module doc); `force_ramp` = a scorer-side fold, which can
	/// only start from hover (the scorers' ICs carry no initial horizontal velocity).
	pub(crate) fn draw(&self, rng: &mut SmallRng, force_ramp: bool) -> TrackDraw
	{
		let u: [f64; 6] = std::array::from_fn(|_| rng.gen::<f64>());
		let period = self.period(u[1]);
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
			holds += matches!(&d.traj, RefTraj::Hold) as usize;
			at_speed += d.at_speed as usize;
			if let RefTraj::Fig8(f) = &d.traj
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

	const BASE: [f32; 7] = [3.5, 20.0, 0.25, 0.25, 1.0, 1.0, 0.15];

	fn spec_with(tail: [f32; 4]) -> Result<Option<TrackSpec>, String>
	{
		let mut v = BASE.to_vec();
		v.extend(tail);
		TrackSpec::from_kwarg(Some(&v))
	}

	/// CTRL-107 lever 2: the 11-float kwarg round trips; log-uniform stays the 7-float kwarg
	/// (one encoding); out-of-range mixtures are refused.
	#[test]
	fn tdist_kwarg_round_trips_and_refuses()
	{
		assert_eq!(spec().t_dist, PeriodDist::LogUniform);
		assert_eq!(spec().to_kwarg().len(), TRACK_SPEC_LEN, "log-uniform = today's 7 floats");
		for tail in [[1.0, 0.0, 0.0, 0.0], [2.0, 0.3, 3.5, 4.5], [2.0, 0.5, 3.5, 20.0]]
		{
			let s = spec_with(tail).unwrap().unwrap();
			assert_ne!(s.t_dist, PeriodDist::LogUniform);
			assert_eq!(s.to_kwarg().len(), TRACK_SPEC_LEN_TDIST);
			assert_eq!(TrackSpec::from_kwarg(Some(&s.to_kwarg())).unwrap(), Some(s), "{tail:?}");
		}
		for bad in [[0.0, 0.0, 0.0, 0.0], [1.0, 0.3, 0.0, 0.0], [3.0, 0.3, 3.5, 4.5], [2.0, 0.0, 3.5, 4.5], [2.0, 1.0, 3.5, 4.5],
			[2.0, 0.3, 3.0, 4.5], [2.0, 0.3, 3.5, 21.0], [2.0, 0.3, 4.5, 4.5], [2.0, f32::NAN, 3.5, 4.5]]
		{
			assert!(spec_with(bad).is_err(), "{bad:?}");
		}
		assert!(TrackSpec::from_kwarg(Some(&[1.0; 8])).is_err());
	}

	/// The six uniforms are the SAME stream whatever the period distribution, and only the
	/// period (and the phase φ0 = u2·T it scales) moves: kind, direction, rotation and start
	/// are identical episode for episode.
	#[test]
	fn tdist_keeps_six_uniforms_and_the_rest_of_the_episode()
	{
		let base = spec();
		for tail in [[1.0, 0.0, 0.0, 0.0], [2.0, 0.3, 3.5, 4.5]]
		{
			let s = spec_with(tail).unwrap().unwrap();
			let (mut a, mut b) = (SmallRng::seed_from_u64(11), SmallRng::seed_from_u64(11));
			for _ in 0..5000
			{
				let (x, y) = (s.draw(&mut a, false), base.draw(&mut b, false));
				assert_eq!(x.at_speed, y.at_speed);
				match (&x.traj, &y.traj)
				{
					(RefTraj::Hold, RefTraj::Hold) => {}
					(RefTraj::Fig8(f), RefTraj::Fig8(g)) =>
					{
						let ((fp, fd, fr), (gp, gd, gr)) = (f.phase_dir_rot(), g.phase_dir_rot());
						assert_eq!((f.ramp_s(), fd, fr), (g.ramp_s(), gd, gr));
						assert!((fp / f.period_s() - gp / g.period_s()).abs() < 1e-9, "u2 is shared");
					}
					_ => panic!("the kind moved with the period distribution"),
				}
			}
			assert_eq!(a.gen::<u64>(), b.gen::<u64>(), "{tail:?}: the draw consumes exactly six uniforms");
		}
	}

	/// The period draw's distribution (figure episodes only): bounds respected, and the
	/// fractions at T <= 4 / T <= 4.5 / T >= 10 / T >= 15 match the closed forms.
	#[test]
	fn tdist_fractions_match_the_closed_forms()
	{
		let l = |a: f64, b: f64| (b / a).ln();
		let lu = |t: f64| l(3.5, t) / l(3.5, 20.0);
		let fq = |t: f64| (1.0 / 3.5 - 1.0 / t) / (1.0 / 3.5 - 1.0 / 20.0);
		let mx = |t: f64| 0.3 * (l(3.5, t.min(4.5)) / l(3.5, 4.5)) + 0.7 * lu(t);
		let cases: [([f32; 4], &dyn Fn(f64) -> f64, &str); 3] =
			[([0.0; 4], &lu, "loguniform"), ([1.0, 0.0, 0.0, 0.0], &fq, "freq"), ([2.0, 0.3, 3.5, 4.5], &mx, "fastmix:0.3:3.5:4.5")];
		for (tail, cdf, name) in cases
		{
			let s = if tail[0] == 0.0 { spec() } else { spec_with(tail).unwrap().unwrap() };
			let mut r = SmallRng::seed_from_u64(2026);
			let mut ts = Vec::new();
			while ts.len() < 200_000
			{
				if let RefTraj::Fig8(f) = s.draw(&mut r, false).traj
				{
					ts.push(f.period_s());
				}
			}
			assert!(ts.iter().all(|t| (3.5..=20.0).contains(t)), "{name}: a period left [3.5, 20]");
			let frac = |p: &dyn Fn(f64) -> bool| ts.iter().filter(|&&t| p(t)).count() as f64 / ts.len() as f64;
			let got = [frac(&|t| t <= 4.0), frac(&|t| t <= 4.5), frac(&|t| t >= 10.0), frac(&|t| t >= 15.0)];
			let want = [cdf(4.0), cdf(4.5), 1.0 - cdf(10.0), 1.0 - cdf(15.0)];
			println!("[tdist] {name}: T<=4 {:.4} ({:.4}), T<=4.5 {:.4} ({:.4}), T>=10 {:.4} ({:.4}), T>=15 {:.4} ({:.4})  [measured (closed form)]",
				got[0], want[0], got[1], want[1], got[2], want[2], got[3], want[3]);
			for (g, w) in got.iter().zip(want)
			{
				assert!((g - w).abs() < 0.005, "{name}: measured {got:?} vs closed form {want:?}");
			}
		}
	}
}
