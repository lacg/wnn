//! CTRL-172 (ABI 110): one flight-stack world's measurement — the scorers' own pieces, fed at the
//! same post-step instant the scorers feed them: the per-step trace row (TrackTrace::push, the
//! score_controllers_cpu / score_classical_baseline layout), the tracking record (TrackRecord) and
//! the track-fail / literature accumulator (TrackFailAcc). Each finished episode is reduced by THE
//! trace scorer (trace_score.rs). Measurement only: nothing here feeds back into a decision.

use crate::att_err_ref::AttErrRef;
use crate::controller::AttitudeSim;
use crate::stage1::Stage1Cfg;
use crate::trace_score::TraceEpisodeScore;
use crate::track_fail::TrackFailAcc;
use crate::track_record::TrackRecord;
use crate::track_trace::{TracePre, TraceCtrl, TrackTrace, TRACE_ROW};

/// The measurement of one world across the episodes it flies.
pub(crate) struct FlightRecorder
{
	ctrl: usize,
	ep: usize,
	steps: usize,
	stable_deg: f64,
	/// The rival scorer's pos3d operand order (f64 squares) for the literature sums; the WNN
	/// scorer's otherwise (f32 horizontal square sum).
	rival_pos3d: bool,
	trace: TrackTrace,
	trk: Option<(TrackRecord, usize, f64)>,
	fail: TrackFailAcc,
	keep_rows: bool,
	/// Kept trace rows of the finished episodes (keep_rows only).
	rows: Vec<f64>,
	/// [episode, TraceEpisodeScore::flat] per finished episode.
	scores: Vec<f64>,
	/// The tracking sink (TRACK_SINK+ floats) per finished tracking episode.
	sinks: Vec<f64>,
}

impl FlightRecorder
{
	pub(crate) fn new(ctrl: usize, steps: usize, stable_deg: f64, rival_pos3d: bool) -> Self
	{
		Self {
			ctrl,
			ep: 0,
			steps,
			stable_deg,
			rival_pos3d,
			trace: TrackTrace::new(ctrl, &[0]),
			trk: None,
			fail: TrackFailAcc::new(crate::track_fail::TRACK_FAIL_M),
			keep_rows: false,
			rows: Vec::new(),
			scores: Vec::new(),
			sinks: Vec::new(),
		}
	}

	/// Start recording episode `ep`.
	pub(crate) fn begin(&mut self, ep: usize, s1: &Stage1Cfg, keep_rows: bool)
	{
		self.ep = ep;
		self.keep_rows = keep_rows;
		self.trace = TrackTrace::new(self.ctrl, &[ep]);
		self.trk = s1.track.as_ref().map(|t| (t.record(ep), t.w0, t.crash_m));
		self.fail.begin_episode();
	}

	/// The post-step sample of physical step `t` (0-based; the sim holds the state after it), in
	/// the WNN scorer's order: err, tilt, the track-fail sample, the tracking record, the trace
	/// row, the position.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn post_step(&mut self, t: usize, dt: f32, sim: &AttitudeSim, att_ref: &AttErrRef, target_z: f32, ctl: TraceCtrl, cmd: &[f32; 4], pre: TracePre)
	{
		let err = att_ref.error(sim);
		self.fail.tilt(att_ref.ref_quat(sim), sim.quaternion());
		let [hx, hy] = sim.horiz_offset();
		let ae = (target_z - sim.altitude_rs()) as f64;
		let d = [-(hx as f64), -(hy as f64), ae];
		// CTRL-173 (ABI 114): the scorers' f32 track-fail sample (d in f32, ae = target − z in f32).
		let ae32 = target_z - sim.altitude_rs();
		self.fail.sample([-hx, -hy, ae32]);
		match self.trk.as_mut()
		{
			Some((te, w0, crash_m)) =>
			{
				te.sample(t + 1, d, t + 1 > *w0, *crash_m);
				self.trace.push(self.ep, t + 1, dt, sim, ctl, target_z, d, cmd, pre, t + 1 > *w0, te.crashed, err);
			}
			None => self.trace.push(self.ep, t + 1, dt, sim, ctl, target_z, d, cmd, pre, t >= TraceEpisodeScore::tail_start(self.steps), false, err),
		}
		// CTRL-173 (ABI 114): the WNN scorer's pos3d is f32 (episode_acc.rs EpisodeAcc::position); the rival's
		// stays f64, handed to the f32 literature sums as the rival scorer does.
		let pos3d = if self.rival_pos3d
		{
			((hx as f64).powi(2) + (hy as f64).powi(2) + ae * ae).sqrt() as f32
		}
		else
		{
			(hx * hx + hy * hy + ae32 * ae32).sqrt()
		};
		self.fail.pos(pos3d);
	}

	/// The sim was unstable at the top of step `t`: the episode ends before it (the scorers' break).
	pub(crate) fn crash(&mut self, t: usize)
	{
		if let Some((te, ..)) = self.trk.as_mut()
		{
			te.crash(t);
		}
		self.fail.diverged();
	}

	/// End the episode: reduce its rows, backfill the not-stable verdict, close the accumulators.
	pub(crate) fn end(&mut self)
	{
		let mut trace = std::mem::take(&mut self.trace);
		let score = {
			let rows: Vec<f64> = trace.clone().into_rows();
			let ep_rows: Vec<&[f64]> = rows.chunks(TRACE_ROW).collect();
			if self.rival_pos3d
			{
				TraceEpisodeScore::of_rival(&ep_rows, self.steps, self.stable_deg)
			}
			else
			{
				TraceEpisodeScore::of(&ep_rows, self.steps, self.stable_deg)
			}
		};
		trace.flag_from(0, !score.stable, self.trk.is_none());
		self.fail.end_episode();
		if let Some((te, ..)) = self.trk.take()
		{
			self.sinks.extend_from_slice(&te.flat());
		}
		self.scores.push(self.ep as f64);
		self.scores.extend_from_slice(&score.flat());
		if self.keep_rows
		{
			self.rows.extend(trace.into_rows());
		}
	}

	pub(crate) fn take_rows(&mut self) -> Vec<f64>
	{
		std::mem::take(&mut self.rows)
	}

	pub(crate) fn take_scores(&mut self) -> Vec<f64>
	{
		std::mem::take(&mut self.scores)
	}

	pub(crate) fn take_sinks(&mut self) -> Vec<f64>
	{
		std::mem::take(&mut self.sinks)
	}

	/// CTRL-175: the fail / literature sums of the episodes finished since the last take (drained).
	pub(crate) fn take_fail(&mut self) -> ([f64; 2], [f64; crate::track_fail::LIT_FLOATS])
	{
		let out = (self.fail.flat(), self.fail.lit_flat());
		self.fail = TrackFailAcc::new(crate::track_fail::TRACK_FAIL_M);
		out
	}

	/// [lost, episodes] (track_fail.rs) over the episodes this world has finished.
	pub(crate) fn fail_flat(&self) -> [f64; 2]
	{
		self.fail.flat()
	}

	/// The literature sums (track_fail.rs lit_flat) over the finished episodes.
	pub(crate) fn lit_flat(&self) -> [f64; crate::track_fail::LIT_FLOATS]
	{
		self.fail.lit_flat()
	}
}
