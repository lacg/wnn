//! CTRL-172 (ABI 110): THE trace scorer — one episode's scorer values from its per-step trace rows
//! (track_trace.rs TRACE_ROW layout). Promoted from ctrl103_hold_trace_tests (CTRL-103), where it
//! was proven to recompute the WNN scorer's err / steady / pos / hold-window pos / stable verdict
//! bit for bit (same operands, same summation order). The flight stack (FlightStackBatch) scores a
//! foreign plant's flights through it, so a foreign number and a home number are one reduction.

use crate::track_trace::TRACE_ROW;

/// One episode's scorer values recomputed from its rows (radians, metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TraceEpisodeScore
{
	/// Whole-episode mean attitude error over the steps flown (the scorer's per-episode err).
	pub(crate) mean_err: f64,
	/// Mean err over the hold window (k − 1 >= ceil(0.8·steps)); the whole-episode mean when the
	/// episode ended before it (HoldPolicy::FallbackWhole).
	pub(crate) steady: f64,
	/// Whole-episode mean 3-D position error from the e columns.
	pub(crate) pos: f64,
	/// Hold-window mean 3-D position error (None when the window was not reached).
	pub(crate) hold_pos: Option<f64>,
	/// The scorer's verdict: not diverged AND mean err <= the stable bar.
	pub(crate) stable: bool,
	/// The episode stopped short of `steps` (sim instability).
	pub(crate) diverged: bool,
	/// Rows (= physical steps) flown.
	pub(crate) rows: usize,
}

/// Floats per episode in `TraceEpisodeScore::flat`.
pub(crate) const EPISODE_SCORE_LEN: usize = 7;

impl TraceEpisodeScore
{
	/// The hold window's first step index (ceil(0.8·steps), the scorers' tail_start).
	pub(crate) fn tail_start(steps: usize) -> usize
	{
		// CTRL-173 (ABI 114): the kernel's f32 ceil(steps·0.8), the scorer's (episode_acc.rs).
		crate::episode_acc::tail_start(steps)
	}

	/// One episode's score from its trace rows. CTRL-173 (ABI 114): reduced through THE scorer's own
	/// per-episode accumulator (episode_acc.rs EpisodeAcc, f32 in the kernel's order) and its f64 mean
	/// (row_agg.rs), so the flight stack's episode IS the scorer's, bit for bit.
	pub(crate) fn of(rows: &[&[f64]], steps: usize, stable_deg: f64) -> Self
	{
		// dt only feeds the transient metrics (rise / settle / ITAE), which this score does not read.
		let mut acc = crate::episode_acc::EpisodeAcc::new(steps, 0.0);
		for r in rows
		{
			debug_assert_eq!(r.len(), TRACE_ROW);
			let t = r[2] as usize - 1;
			// The row's d = (−hx, −hy, ae), each an f32 widened exactly.
			acc.position(t, -(r[13] as f32), -(r[14] as f32), r[15] as f32);
			acc.err(t, r[35] as f32);
		}
		let n = rows.len();
		let diverged = n < steps;
		let out = acc.finish(diverged);
		let mean_err = crate::row_agg::mean_err(&out);
		Self {
			mean_err,
			steady: out.steady as f64,
			pos: out.effort[1] as f64,
			hold_pos: (out.effort[5] != crate::cpu_score::HOLD_NOT_REACHED).then_some(out.effort[5] as f64),
			stable: !diverged && mean_err <= stable_deg.to_radians(),
			diverged,
			rows: n,
		}
	}

	/// The CPU-only classical RIVAL scorer's per-episode reduction (dagger_train.rs: f64 sums, its own
	/// operand order) — kept apart from `of` since CTRL-173 moved the WNN scorer to the f32 kernel order.
	pub(crate) fn of_rival(rows: &[&[f64]], steps: usize, stable_deg: f64) -> Self
	{
		let tail_start = ((steps as f64) * 0.80).ceil() as usize;
		let (mut sum, mut tail_sum, mut tail_cnt, mut pos_sum, mut tail_pos) = (0.0f64, 0.0f64, 0usize, 0.0f64, 0.0f64);
		for r in rows
		{
			debug_assert_eq!(r.len(), TRACE_ROW);
			let err = r[35];
			// The scorer's pos3d operands: hx, hy are f32 (e_x = −hx exactly), ae the f64 of an f32.
			let (hx, hy, ae) = (-(r[13] as f32), -(r[14] as f32), r[15]);
			let pos3d = ((hx * hx + hy * hy) as f64 + ae * ae).sqrt();
			sum += err;
			pos_sum += pos3d;
			if (r[2] as usize - 1) >= tail_start
			{
				tail_sum += err;
				tail_pos += pos3d;
				tail_cnt += 1;
			}
		}
		let n = rows.len();
		let diverged = n < steps;
		let mean_err = sum / n.max(1) as f64;
		Self {
			mean_err,
			steady: if tail_cnt > 0 { tail_sum / tail_cnt as f64 } else { mean_err },
			pos: pos_sum / n.max(1) as f64,
			hold_pos: (tail_cnt > 0).then(|| tail_pos / tail_cnt as f64),
			stable: !diverged && mean_err <= stable_deg.to_radians(),
			diverged,
			rows: n,
		}
	}


	pub(crate) fn flat(&self) -> [f64; EPISODE_SCORE_LEN]
	{
		[self.mean_err, self.steady, self.pos, self.hold_pos.unwrap_or(f64::NAN), self.stable as u8 as f64, self.diverged as u8 as f64, self.rows as f64]
	}
}
