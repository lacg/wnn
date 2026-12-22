//! CTRL-101 (ABI 79): OPT-IN per-physical-step diagnostic trace of selected tracking episodes
//! on the CPU scorer (score_controllers_cpu(track_trace_out=, track_trace_eps=)). Measurement
//! only — the rollout reads getters after each plant step and never feeds anything back, so
//! a traced call's rows / 7-float sink are the untraced call's bit for bit. None (the default)
//! builds nothing and runs nothing.
//!
//! One row per PHYSICAL step (every sim.step, not every action_repeat decision), taken at the
//! same post-step instant the tracking sink samples (TrackEpisode::sample), so the e columns are
//! the sink's operands bit for bit and Σ‖e‖² / the crash step recompute exactly from the rows.
//!
//! TWO TASKS (ABI 81, CTRL-103 hold fails):
//!   * TRACKING (track=… armed): the rows recompute the 7-float tracking sink exactly
//!     (ctrl101_track_trace_tests).
//!   * HOLD (track=None, translation=True): the reference is the hold setpoint — x_ref = y_ref
//!     = 0 (the hold target is the ORIGIN; episodes start displaced at init_x/init_y), z_ref =
//!     the target altitude — and e = (−x, −y, target_z − z), exactly the operands of the
//!     scorer's pos_err / hold-window columns. Cols 33/34 take HOLD meanings (below), and the
//!     rows recompute each traced episode's err / steady / hold-window pos / stable verdict —
//!     and, with every episode traced, the aggregate row's — bit for bit
//!     (ctrl103_hold_trace_tests).

use crate::controller::{AttitudeSim, WnnController};

/// Floats per trace row. Layout (index: meaning):
///  0 ctrl      — the controller's index in the call's `controllers` list (a RIVAL trace,
///               score_classical_baseline: always 0 — one rival per call)
///  1 ep        — episode index
///  2 k         — steps flown after this step (the sink's step index, 1..=steps)
///  3 t_s       — k · dt (s)
///  4..6 x, y, z         — TRUE position after the step (m; z = altitude)
///  7..9 vx, vy, vz      — TRUE velocity after the step (m/s)
/// 10..12 x_ref, y_ref, z_ref — the reference at row k (z_ref = target altitude)
/// 13..15 e_x, e_y, e_z  — ref − p exactly as the sink sees it (f64 of the f32 offsets)
/// 16..19 sp_T, sp_p, sp_q, sp_r — the student's HELD CTBR setpoint (collective deviation,
///                        body rates); NaN when the controller is not a cascade (pwm output).
///                        RIVAL: the cascade rival's (ctbr_outer_hold > 0) held CTBR label the
///                        firmware rate PID flew this step (CtbrOverRate::held: collective
///                        deviation = the altitude PD's delta + the tracking feed-forward, body
///                        rates); NaN for a motor-level rival
/// 20..23 pwm0..pwm3    — the COMMANDED pwm handed to the plant this step (post-alloc; the
///                        plant's motor lag / idle floor act after this)
/// 24..27 qw, qx, qy, qz — TRUE attitude quaternion after the step
/// 28..29 roll, pitch    — TRUE Euler angles after the step (rad)
/// 30 anchor   — the student's collective anchor (pwm). RIVAL: the nominal hover pwm its
///               teacher is anchored at (AirframeRs::teacher_hover; the tracking law's anchor)
/// 31 alt_err_obs — the altitude-error observation the student was fed this step (integrator-
///                  shaped under alt_integral; measured target − z otherwise). RIVAL: the
///                  altitude law's input alt_err_eff (the same shaping, its own integrator)
/// 32 z_meas   — the MEASURED altitude the student read this step (= z_true pre-step without a
///               position sensor). RIVAL: the altitude its outer loops measured this step
/// 33 in_window — TRACKING: 1 when this step is inside the metric window W (k > w0).
///               HOLD: 1 when this step is inside the scorer's steady / hold window, i.e.
///               k − 1 >= tail_start = ceil(0.8·steps) — the rows behind `steady` (row 5)
///               and the hold-window pos / |dz| columns (rows 17, 18).
/// 34 crashed  — TRACKING: 1 once the episode has crashed (D7 at this or an earlier step).
///               HOLD: the episode's scorer verdict NOT STABLE, the same value on every row of
///               the episode (backfilled when it ends): 1 ⇔ the episode diverged
///               (sim.is_unstable: |ω| > 50 rad/s or a non-finite state — the rows then stop
///               short of `steps`) OR its whole-episode mean attitude error (mean of col 35)
///               > 5°. stable_rate (row 2) = 1 − mean over episodes of col 34.
///               A tracking call keeps the crash meaning even on a ZERO (hold) table — read
///               the verdict from col 36 there.
/// 35 att_err  — (ABI 81) the scorer's per-step attitude error (rad; att_ref.error — the G5
///               tilt reference when armed, level otherwise): the operand of err / steady /
///               the hold stable verdict.
/// 36 not_stable — (ABI 82) the episode's scorer verdict NOT STABLE on BOTH tasks (the col-34
///               HOLD value, backfilled the same way): 1 ⇔ diverged OR whole-episode mean of
///               col 35 > 5°. stable_rate (row 2) = 1 − mean over episodes of col 36. Added
///               because a `--track` run's report pool is a TRACKING call on the zero table
///               (track_scorer_kwargs), where col 34 is the D7 crash flag, not the verdict.
///
/// A sim-instability crash ends the episode BEFORE its step: the rows stop short of `steps`
/// (TRACKING: the last row has crashed = 0 and k = the sink's crash step).
///
/// ABI 81: 35 → 36 (col 35 appended; cols 0..=34 unchanged on tracking).
/// ABI 82: 36 → 37 (col 36 appended; cols 0..=35 unchanged on both tasks).
/// ABI 85 (CTRL-119): the SAME layout on the rival scorer (score_classical_baseline
/// track_trace_out / track_trace_eps, CPU) — every other column means exactly what it means
/// for a WNN (cols 33..36 included: window, D7 crash / hold verdict, att err, not-stable).
pub(crate) const TRACE_ROW: usize = 37;

/// The controller-side columns of a row (16..=19 setpoint, 30 anchor): the only ones whose
/// source differs between a WNN student and a classical rival.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TraceCtrl
{
	pub(crate) sp: [f64; 4],
	pub(crate) anchor: f64,
}

impl TraceCtrl
{
	/// A WNN student: its held CTBR setpoint (NaN for a pwm-output controller) and its anchor.
	pub(crate) fn of_student(c: &WnnController) -> Self
	{
		Self { sp: c.ctbr_held_setpoint().unwrap_or([f64::NAN; 4]), anchor: c.collective_anchor() as f64 }
	}

	/// A classical rival: the cascade's held label (None ⇒ motor-level, NaN) and its hover anchor.
	pub(crate) fn of_rival(held: Option<[f64; 4]>, anchor: Option<f64>) -> Self
	{
		Self { sp: held.unwrap_or([f64::NAN; 4]), anchor: anchor.unwrap_or(f64::NAN) }
	}
}

/// Most episodes one call may trace (bounds the per-controller buffer: 32 × steps × TRACE_ROW f64).
pub(crate) const TRACE_MAX_EPS: usize = 32;

/// Pre-step context captured where the student's observation is formed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TracePre
{
	pub(crate) alt_err_obs: f32,
	pub(crate) z_meas: f32,
}

/// One controller's trace buffer over the selected episodes.
#[derive(Clone, Debug, Default)]
pub(crate) struct TrackTrace
{
	ctrl: usize,
	eps: Vec<usize>,
	rows: Vec<f64>,
	/// CTRL-175: the call flies ONLY the traced episodes (its other outputs are discarded).
	only: bool,
}

impl TrackTrace
{
	pub(crate) fn new(ctrl: usize, eps: &[usize]) -> Self
	{
		Self { ctrl, eps: eps.to_vec(), rows: Vec::new(), only: false }
	}

	/// CTRL-175: the trace of `eps`, episodes flown independently (rayon) and ONLY those: `fly` runs the scorer's
	/// own rollout with the trace it is handed. Rows in ascending episode order, the bytes of the call that flies
	/// every episode (an episode reads nothing of the one before it; pinned by ctrl175_trace_tests).
	pub(crate) fn fly_only<F>(ctrl: usize, eps: &[usize], fly: F) -> Result<Vec<f64>, String>
	where
		F: Fn(&mut TrackTrace) -> Result<(), String> + Sync,
	{
		use rayon::prelude::*;
		let mut sorted = eps.to_vec();
		sorted.sort_unstable();
		let rows: Vec<Vec<f64>> = sorted
			.par_iter()
			.map(|&ep| {
				let mut tr = TrackTrace { only: true, ..TrackTrace::new(ctrl, &[ep]) };
				fly(&mut tr)?;
				Ok(tr.into_rows())
			})
			.collect::<Result<_, String>>()?;
		Ok(rows.concat())
	}

	/// A trace-only call skips every episode it does not trace.
	pub(crate) fn skips(&self, ep: usize) -> bool
	{
		self.only && !self.wants(ep)
	}

	/// Validate the episode selection against the call (non-empty, in range, unique, bounded).
	pub(crate) fn validate_eps(eps: &[usize], num_episodes: usize, site: &str) -> Result<(), String>
	{
		if eps.is_empty() || eps.len() > TRACE_MAX_EPS
		{
			return Err(format!("{site}: track_trace_eps must list 1..={TRACE_MAX_EPS} episodes (got {})", eps.len()));
		}
		let mut seen = vec![false; num_episodes];
		for &e in eps
		{
			if e >= num_episodes
			{
				return Err(format!("{site}: track_trace_eps entry {e} >= num_episodes {num_episodes}"));
			}
			if std::mem::replace(&mut seen[e], true)
			{
				return Err(format!("{site}: track_trace_eps lists episode {e} twice"));
			}
		}
		Ok(())
	}

	/// The trace kwargs travel together: a sink without episodes (or the reverse) is a typo, and
	/// a trace needs the translation plant (no position, nothing to trace). ABI 81: tracking OR
	/// hold — the hold setpoint is the reference when no track is armed.
	pub(crate) fn require_pair(translation: bool, out_asked: bool, eps_given: bool, site: &str) -> Result<(), String>
	{
		if out_asked != eps_given
		{
			return Err(format!("{site}: track_trace_out and track_trace_eps go together (got out={out_asked}, eps={eps_given})"));
		}
		if out_asked && !translation
		{
			return Err(format!("{site}: track_trace_out needs translation=True: there is no position to trace"));
		}
		Ok(())
	}

	/// CTRL-119: the rival scorer's guard — a trace needs the translation plant and episodes
	/// in range (score_classical_baseline_core; None passes).
	pub(crate) fn require_rival(translation: bool, trace: Option<&TrackTrace>, num_episodes: usize, site: &str) -> Result<(), String>
	{
		match trace
		{
			None => Ok(()),
			Some(tr) =>
			{
				Self::require_pair(translation, true, true, site)?;
				Self::validate_eps(&tr.eps, num_episodes, site)
			}
		}
	}

	pub(crate) fn wants(&self, ep: usize) -> bool
	{
		self.eps.contains(&ep)
	}

	/// Rows recorded so far (a HOLD episode's first row index, for `flag_from`).
	pub(crate) fn len_rows(&self) -> usize
	{
		self.rows.len() / TRACE_ROW
	}

	/// Write the episode's NOT-STABLE verdict into col 36 of every row from `first_row` on
	/// (= that episode's rows: episodes are traced one after another) — and into col 34 too
	/// on HOLD (`hold`; on tracking col 34 is the crash flag and stays so).
	pub(crate) fn flag_from(&mut self, first_row: usize, not_stable: bool, hold: bool)
	{
		let v = not_stable as u8 as f64;
		for r in self.rows[first_row * TRACE_ROW..].chunks_mut(TRACE_ROW)
		{
			r[36] = v;
			if hold
			{
				r[34] = v;
			}
		}
	}

	/// Record the post-step row (call right after the scorer's sample for this step).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn push(&mut self, ep: usize, k: usize, dt: f32, sim: &AttitudeSim, ctl: TraceCtrl, target_z: f32, e: [f64; 3], pwm: &[f32], pre: TracePre, in_window: bool, crashed: bool, att_err: f32)
	{
		let [x, y, z, vx, vy, vz] = sim.pos_truth();
		let p = sim.reference().map_or([0.0f32; 2], |(t, row)| t.p_ref(row));
		let sp = ctl.sp;
		let q = sim.quaternion();
		let (roll, pitch, _) = crate::controller::quat_to_euler_f64(q);
		let pw = |m: usize| pwm.get(m).map_or(f64::NAN, |v| *v as f64);
		let row: [f64; TRACE_ROW] = [
			self.ctrl as f64,
			ep as f64,
			k as f64,
			k as f64 * dt as f64,
			x as f64,
			y as f64,
			z as f64,
			vx as f64,
			vy as f64,
			vz as f64,
			p[0] as f64,
			p[1] as f64,
			target_z as f64,
			e[0],
			e[1],
			e[2],
			sp[0],
			sp[1],
			sp[2],
			sp[3],
			pw(0),
			pw(1),
			pw(2),
			pw(3),
			q[0] as f64,
			q[1] as f64,
			q[2] as f64,
			q[3] as f64,
			roll,
			pitch,
			ctl.anchor,
			pre.alt_err_obs as f64,
			pre.z_meas as f64,
			in_window as u8 as f64,
			crashed as u8 as f64,
			att_err as f64,
			0.0, // col 36: backfilled by flag_from when the episode ends
		];
		self.rows.extend_from_slice(&row);
	}

	pub(crate) fn into_rows(self) -> Vec<f64>
	{
		self.rows
	}
}
