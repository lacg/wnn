//! CTRL-173 (ABI 112): THE host aggregation of a genome's episodes into its scorer row, shared by the
//! CPU scorer and the Metal readback. Input = the kernel's per-episode f32 outputs (`EpisodeOut`, in
//! episode order); every cross-episode sum is f64. With identical trajectories (ABI 114) and the f32
//! episode accumulator (episode_acc.rs) both devices hand this the same `EpisodeOut`s, so the row,
//! the per-episode rows and everything downstream (caches) are byte-identical whichever device scored.

use crate::cpu_score::{hold_mean, HOLD_NOT_REACHED, ROW_METRICS};
use crate::episode_acc::EpisodeOut;

/// 5 degrees in radians, the per-episode `stable` verdict on the mean err.
pub(crate) fn stable_thresh() -> f64
{
	(5.0_f64).to_radians()
}

/// One episode's mean attitude error (rad): the f32 sum over the f64 step count.
pub(crate) fn mean_err(o: &EpisodeOut) -> f64
{
	o.sum_err as f64 / o.steps.max(1) as f64
}

/// One episode's stable verdict.
pub(crate) fn is_stable(o: &EpisodeOut) -> bool
{
	!o.diverged && mean_err(o) <= stable_thresh()
}

#[derive(Clone, Debug, Default)]
pub(crate) struct RowAgg
{
	sums: [f64; ROW_METRICS],
	n: usize,
	stable: usize,
	hold_eps: usize,
}

impl RowAgg
{
	pub(crate) fn push(&mut self, o: &EpisodeOut)
	{
		let s = &mut self.sums;
		s[0] += o.reward as f64;
		s[1] += mean_err(o);
		s[3] += o.jerk as f64;
		s[4] += o.mono as f64;
		s[5] += o.steady as f64;
		s[6] += o.rise as f64;
		s[7] += o.settle_abs as f64;
		s[8] += o.settle_rel as f64;
		s[9] += o.itae as f64;
		s[10] += o.iae as f64;
		s[11] += o.ise as f64;
		for k in 0..5
		{
			s[12 + k] += o.effort[k] as f64;
		}
		if o.effort[5] != HOLD_NOT_REACHED
		{
			s[17] += o.effort[5] as f64;
			s[18] += o.effort[6] as f64;
			self.hold_eps += 1;
		}
		s[19] += o.effort[7] as f64;
		self.stable += is_stable(o) as usize;
		self.n += 1;
	}

	/// The scorer row (all-zero when no episode completed, the cancellation sentinel).
	pub(crate) fn row(&self) -> [f64; ROW_METRICS]
	{
		let mut r = [0.0f64; ROW_METRICS];
		if self.n == 0
		{
			return r;
		}
		let n = self.n as f64;
		for k in 0..ROW_METRICS
		{
			r[k] = self.sums[k] / n;
		}
		r[2] = self.stable as f64 / n;
		r[17] = hold_mean(self.sums[17], self.hold_eps);
		r[18] = hold_mean(self.sums[18], self.hold_eps);
		r
	}
}
