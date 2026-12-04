//! CTRL-110 (experiment-design ruling 04/12/2026, docs/ctrl110_ppo_selection_ruling.md §3.4): the
//! TRACK-FAIL verdict, ONE definition for every TEST row (WNN, MLP, PPO, rivals; hold and tracking).
//!
//! An episode is LOST when the sim diverges, or when the 3-D distance of the TRUE position from its
//! reference (the tracking reference row, or the hold setpoint: origin at the target altitude) is
//! non-finite or exceeds `fail_m` at any post-step sample. With `fail_m` = the track's crash_m this
//! is exactly ref_table::TrackEpisode::sample's D7 crash rule (pinned by a test), so on the figure-8
//! read the count equals the sink's `crashed` flags; on HOLD it is the same rule against the setpoint.
//! Without a position (translation off) only divergence can count.
//!
//! MEASUREMENT ONLY: it reads what the scorer already computed and never feeds back, and it is
//! never built unless the caller passes `fail_out` (score_controllers_cpu, score_classical_baseline).
//! Separate from `stable` / `fails` (the teacher-referenced attitude criterion): a policy can be
//! attitude-"unstable" and still on track, and vice versa.

/// The literature's loss-of-track distance (SimpleFlight `reset_thres: 1.`, Track.yaml line 20; our
/// D7 rule).
pub(crate) const TRACK_FAIL_M: f64 = 1.0;

/// Per-call accumulator: lost episodes / episodes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrackFailAcc
{
	fail_m: f64,
	cur: bool,
	lost: usize,
	episodes: usize,
}

impl TrackFailAcc
{
	pub(crate) fn new(fail_m: f64) -> Self
	{
		TrackFailAcc { fail_m, cur: false, lost: 0, episodes: 0 }
	}

	/// Validated `fail_m` (finite, > 0).
	pub(crate) fn check_m(fail_m: f64, who: &str) -> Result<(), String>
	{
		if fail_m.is_finite() && fail_m > 0.0
		{
			Ok(())
		}
		else
		{
			Err(format!("{who}: fail_m must be finite and > 0 (got {fail_m})"))
		}
	}

	pub(crate) fn begin_episode(&mut self)
	{
		self.cur = false;
	}

	/// One post-step sample, `d` = reference − true position (m).
	#[inline]
	pub(crate) fn sample(&mut self, d: [f64; 3])
	{
		let e3 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
		if !e3.is_finite() || e3 > self.fail_m
		{
			self.cur = true;
		}
	}

	pub(crate) fn diverged(&mut self)
	{
		self.cur = true;
	}

	pub(crate) fn end_episode(&mut self)
	{
		self.lost += self.cur as usize;
		self.episodes += 1;
		self.cur = false;
	}

	/// [lost, episodes] — the flat `fail_out` record per controller.
	pub(crate) fn flat(&self) -> [f64; 2]
	{
		[self.lost as f64, self.episodes as f64]
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn track_fail_rule_matches_the_d7_crash_rule()
	{
		let cases: [[f64; 3]; 6] = [[0.0; 3], [0.6, 0.6, 0.5], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0 + 1e-9], [f64::NAN, 0.0, 0.0], [3.0, 4.0, 0.0]];
		for d in cases
		{
			let mut a = TrackFailAcc::new(TRACK_FAIL_M);
			a.begin_episode();
			a.sample(d);
			a.end_episode();
			let mut te = crate::ref_table::TrackEpisode::default();
			te.sample(1, d, true, TRACK_FAIL_M);
			assert_eq!(a.flat()[0] == 1.0, te.crashed, "d {d:?}");
		}
		let mut a = TrackFailAcc::new(1.0);
		for k in 0..4
		{
			a.begin_episode();
			if k == 1
			{
				a.diverged();
			}
			if k == 2
			{
				a.sample([2.0, 0.0, 0.0]);
				a.sample([0.0, 0.0, 0.0]); // recovering does not un-lose the episode
			}
			a.end_episode();
		}
		assert_eq!(a.flat(), [2.0, 4.0]);
		assert!(TrackFailAcc::check_m(0.0, "t").is_err() && TrackFailAcc::check_m(f64::NAN, "t").is_err());
	}
}
