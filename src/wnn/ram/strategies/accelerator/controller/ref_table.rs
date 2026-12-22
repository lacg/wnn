//! CTRL-101 Phase A §1.2 (docs/ctrl101_trajectory_tracking_design.md): the HOST-BUILT f32
//! reference TABLE every consumer reads — the CPU hosts (student feed, teacher, rivals,
//! scorers, recorder) and the Metal kernels — so the student's reference inputs are
//! bit-identical on both sides by construction (no in-kernel trigonometry).
//!
//! ROW k = the reference at the START of physical step k (t = k·dt), the f64 `RefTraj`
//! sample cast once to f32: [p_x, p_y, v_x, v_y, a_x, a_y] (WORLD, m, m/s, m/s²).
//! A table for an episode of `steps` physical steps carries `steps + 1 + lead` rows: row
//! `steps` is the post-step metric reference of the last step and the `lead` tail rows
//! serve the Amendment-1 lead read at t + τ (τ = lead·dt).
//!
//! AMENDMENT 1 (Luiz 01/12/2026, option 2) — who reads what at step k:
//!   * student: e = p(k) − p_meas, ev = v(k) − v_meas, ar = a(k + lead) (no drag term);
//!   * teacher / model-based rivals / the G5 metric reference: e and ev at k, feed-forward
//!     a(k + lead) + k_d·v(k + lead) (k_d = the rotor-drag constant).

use std::sync::Arc;

use crate::ref_traj::RefTraj;

/// Floats per table row: [p_x, p_y, v_x, v_y, a_x, a_y].
pub(crate) const REF_COLS: usize = 6;

/// The longest feed-forward lead accepted (s). Amendment 1 adopted 0.15 s (the Stage-0 grid
/// went to 0.20); anything near a second is a units mistake, refused before it sizes a table.
pub(crate) const MAX_LEAD_S: f64 = 1.0;
/// The longest lead accepted in steps (MAX_LEAD_S at the finest dt the hosts use, 0.1 ms).
pub(crate) const MAX_LEAD_STEPS: usize = 10_000;

/// One episode's reference, row per physical step (see the module doc).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RefTable
{
	rows: Vec<[f32; REF_COLS]>,
	lead: usize,
}

impl RefTable
{
	/// Rows a table needs for an episode of `steps` physical steps and a lead of `lead` steps.
	/// Callers with untrusted sizes go through `checked_rows` first.
	pub(crate) fn rows_for(steps: usize, lead: usize) -> usize
	{
		steps + 1 + lead
	}

	/// rows_for, refusing a lead above MAX_LEAD_STEPS and any size whose float count would not
	/// fit the Metal kernel's u32 indexing (an absurd lead used to wrap the row count: a CPU
	/// panic / a GPU out-of-bounds read — pre-deploy review finding 1).
	pub(crate) fn checked_rows(steps: usize, lead: usize) -> Result<usize, String>
	{
		if lead > MAX_LEAD_STEPS
		{
			return Err(format!("reference lead {lead} steps exceeds the {MAX_LEAD_STEPS}-step limit ({MAX_LEAD_S} s at 0.1 ms)"));
		}
		let rows = steps.checked_add(1 + lead).ok_or_else(|| format!("reference table: steps {steps} + lead {lead} overflows"))?;
		if rows.checked_mul(REF_COLS).is_none_or(|n| n > u32::MAX as usize)
		{
			return Err(format!("reference table: {rows} rows × {REF_COLS} floats exceed the kernel's u32 indexing"));
		}
		Ok(rows)
	}

	/// The lead in physical steps for τ = `lead_s` — THE rounding (half away from zero; Python
	/// asks this function through track_lead_steps, never re-rounds). Refuses a negative /
	/// non-finite τ, a non-positive dt and τ above MAX_LEAD_S.
	pub(crate) fn lead_steps(lead_s: f64, dt: f64) -> Result<usize, String>
	{
		if !(lead_s.is_finite() && lead_s >= 0.0 && dt.is_finite() && dt > 0.0)
		{
			return Err(format!("reference lead must be finite and >= 0, dt > 0 (got {lead_s} s, dt {dt})"));
		}
		if lead_s > MAX_LEAD_S
		{
			return Err(format!("reference lead {lead_s} s exceeds the {MAX_LEAD_S} s limit (Amendment 1 adopted 0.15 s)"));
		}
		let lead = (lead_s / dt).round() as usize;
		Self::checked_rows(0, lead)?;
		Ok(lead)
	}

	/// CTRL-110 (ABI 84): a preview TAIL of `tail_s` seconds in rows (the step_count rounding),
	/// bounded by MAX_LEAD_STEPS like a lead.
	pub(crate) fn tail_steps(tail_s: f64, dt: f64) -> Result<usize, String>
	{
		let n = Self::step_count(tail_s, dt)?;
		if n > MAX_LEAD_STEPS
		{
			return Err(format!("preview tail {tail_s} s = {n} rows exceeds the {MAX_LEAD_STEPS}-row limit"));
		}
		Ok(n)
	}

	/// A duration in physical steps (half away from zero) — THE rounding of the TEST window start
	/// and episode lengths (Python asks track_step_count). Refuses negative / non-finite values.
	pub(crate) fn step_count(seconds: f64, dt: f64) -> Result<usize, String>
	{
		if !(seconds.is_finite() && seconds >= 0.0 && dt.is_finite() && dt > 0.0)
		{
			return Err(format!("duration must be finite and >= 0, dt > 0 (got {seconds} s, dt {dt})"));
		}
		Ok((seconds / dt).round() as usize)
	}

	/// THE table: row k = `traj` at t = k·dt, f64 → f32 once. (Test-side since ABI 84: every
	/// production host builds through build_tail.)
	#[cfg(test)]
	pub(crate) fn build(traj: &RefTraj, steps: usize, dt: f64, lead: usize) -> RefTable
	{
		Self::build_tail(traj, steps, dt, lead, 0)
	}

	/// CTRL-110 (ABI 84): `build` plus `tail` extra rows past the lead rows — the rows a reference
	/// PREVIEW (ref_preview.rs) reads up to k + horizon. tail = 0 ⇒ `build`, row for row. The lead
	/// (the feed-forward read k + lead) is unchanged: rows past it are only ever read by a preview.
	pub(crate) fn build_tail(traj: &RefTraj, steps: usize, dt: f64, lead: usize, tail: usize) -> RefTable
	{
		let rows = (0..Self::rows_for(steps, lead) + tail).map(|k| Self::row_of(traj, k as f64 * dt)).collect();
		RefTable { rows, lead }
	}

	fn row_of(traj: &RefTraj, t: f64) -> [f32; REF_COLS]
	{
		let r = traj.sample(t);
		[r.p[0], r.p[1], r.v[0], r.v[1], r.a[0], r.a[1]].map(|x| x as f32)
	}

	/// A table handed in flat (Python / a test), validated: whole rows, enough of them.
	#[cfg(test)]
	pub(crate) fn from_flat(flat: &[f32], steps: usize, lead: usize) -> Result<RefTable, String>
	{
		Self::from_flat_tail(flat, steps, lead, 0)
	}

	/// CTRL-110 (ABI 84): `from_flat` for a table built with `tail` preview rows (build_tail).
	pub(crate) fn from_flat_tail(flat: &[f32], steps: usize, lead: usize, tail: usize) -> Result<RefTable, String>
	{
		if tail > MAX_LEAD_STEPS
		{
			return Err(format!("reference table: preview tail {tail} rows exceeds the {MAX_LEAD_STEPS}-row limit"));
		}
		let need = Self::checked_rows(steps, lead)? + tail;
		if flat.len() != need * REF_COLS
		{
			return Err(format!(
				"reference table: {} floats != {need} rows × {REF_COLS} (steps {steps} + 1 + lead {lead} + tail {tail})",
				flat.len()
			));
		}
		if flat.iter().any(|x| !x.is_finite())
		{
			return Err("reference table: non-finite entry".into());
		}
		let rows = flat.chunks_exact(REF_COLS).map(|c| [c[0], c[1], c[2], c[3], c[4], c[5]]).collect();
		Ok(RefTable { rows, lead })
	}

	pub(crate) fn flat(&self) -> Vec<f32>
	{
		self.rows.iter().flatten().copied().collect()
	}

	pub(crate) fn lead(&self) -> usize
	{
		self.lead
	}

	pub(crate) fn len(&self) -> usize
	{
		self.rows.len()
	}

	/// Row k, clamped to the last row (a host flying past its table holds the last row).
	#[inline]
	pub(crate) fn row(&self, k: usize) -> [f32; REF_COLS]
	{
		self.rows[k.min(self.rows.len() - 1)]
	}

	#[inline]
	pub(crate) fn p_ref(&self, k: usize) -> [f32; 2]
	{
		let r = self.row(k);
		[r[0], r[1]]
	}

	/// The student's observation at step k from its MEASURED state [x, y, z, vx, vy, vz]:
	/// (horizontal [e_x, e_y, v_x, v_y], reference [ev_x, ev_y, ar_x, ar_y]) — f32, the
	/// expressions the Metal kernel evaluates (one subtraction each).
	#[inline]
	pub(crate) fn student_obs(&self, k: usize, m: [f32; 6]) -> ([f32; 4], [f32; 4])
	{
		let (r, l) = (self.row(k), self.row(k + self.lead));
		([r[0] - m[0], r[1] - m[1], m[3], m[4]], [r[2] - m[3], r[3] - m[4], l[4], l[5]])
	}

	/// Position and velocity errors at step k against a state [x, y, z, vx, vy, vz] (f64).
	#[inline]
	pub(crate) fn errors(&self, k: usize, s: [f32; 6]) -> ([f64; 2], [f64; 2])
	{
		let r = self.row(k).map(|x| x as f64);
		let d = |a: f64, b: f32| a - b as f64;
		([d(r[0], s[0]), d(r[1], s[1])], [d(r[2], s[3]), d(r[3], s[4])])
	}

	/// Amendment 1: the teacher / rival feed-forward a(k + lead) + k_d·v(k + lead) (f64).
	#[inline]
	pub(crate) fn feed_forward(&self, k: usize, k_d: f64) -> [f64; 2]
	{
		let l = self.row(k + self.lead).map(|x| x as f64);
		[l[4] + k_d * l[2], l[5] + k_d * l[3]]
	}
}

/// The reference a scorer call flies: ONE table shared by every episode (TEST / VAL:
/// one reference per T), or one per episode (a randomised fold).
#[derive(Clone, Debug)]
pub(crate) struct ScorerRef
{
	tables: Vec<Arc<RefTable>>,
	per_episode: bool,
	/// Tracking-metric window start (steps; the ramp): W = (w0, steps].
	pub(crate) w0: usize,
	/// D7 lost-track threshold (m).
	pub(crate) crash_m: f64,
	/// CTRL-146 (ABI 90): the waypoint mission whose record every episode keeps (None = none).
	mission: Option<Arc<crate::mission_record::MissionSteps>>,
}

impl ScorerRef
{
	/// From the scorer kwargs. `flat` = rows × 6 (shared) or episodes × rows × 6.
	pub(crate) fn from_kwargs(
		flat: &[f32],
		per_episode: bool,
		episodes: usize,
		steps: usize,
		lead: usize,
		w0: usize,
		crash_m: f64,
	) -> Result<ScorerRef, String>
	{
		if !(crash_m.is_finite() && crash_m > 0.0) || w0 >= steps
		{
			return Err(format!("track: crash_m must be > 0 and the window start {w0} < steps {steps} (crash_m {crash_m})"));
		}
		let n = if per_episode { episodes } else { 1 };
		let base = RefTable::checked_rows(steps, lead)? * REF_COLS;
		// CTRL-110 (ABI 84): a table may carry preview TAIL rows past its lead rows
		// (RefTable::build_tail; the tail is what is left after the base rows, whole rows only,
		// at most MAX_LEAD_STEPS). A table without a tail is the ABI-83 size exactly.
		let per = if n > 0 && flat.len() % n == 0 { flat.len() / n } else { 0 };
		let tail = if per >= base && (per - base) % REF_COLS == 0 { (per - base) / REF_COLS } else { usize::MAX };
		if tail > MAX_LEAD_STEPS || n.checked_mul(per).is_none_or(|t| t > u32::MAX as usize)
		{
			return Err(format!(
				"track: reference table has {} floats, need {n} × ({base} + 6·tail) with tail <= {MAX_LEAD_STEPS} rows \
				 (per_episode {per_episode}) within the kernel's u32 indexing",
				flat.len()
			));
		}
		let tables = flat.chunks_exact(per).map(|c| RefTable::from_flat_tail(c, steps, lead, tail).map(Arc::new)).collect::<Result<_, _>>()?;
		Ok(ScorerRef { tables, per_episode, w0, crash_m, mission: None })
	}

	/// CTRL-146 (ABI 90): arm the waypoint-mission record (shape_wire.rs); the plan must fill the
	/// episode exactly (`steps`).
	pub(crate) fn with_mission(mut self, m: Arc<crate::mission_record::MissionSteps>, steps: usize) -> Result<ScorerRef, String>
	{
		if m.steps() != steps
		{
			return Err(format!("track mission: the plan spans {} steps at dt {}, the episode {steps}", m.steps(), m.dt));
		}
		self.mission = Some(m);
		Ok(self)
	}

	/// CTRL-146: episode `ep`'s tracking record (the mission record riding along when armed).
	pub(crate) fn record(&self, ep: usize) -> crate::track_record::TrackRecord
	{
		crate::track_record::TrackRecord::new(self.mission_record(ep))
	}

	/// CTRL-146: episode `ep`'s (empty) mission record; None without a mission.
	pub(crate) fn mission_record(&self, ep: usize) -> Option<crate::mission_record::MissionRecord>
	{
		self.mission.as_ref().map(|m| crate::mission_record::MissionRecord::new(m.clone(), self.for_episode(ep)))
	}

	/// CTRL-146: true when a waypoint mission is armed.
	pub(crate) fn has_mission(&self) -> bool
	{
		self.mission.is_some()
	}

	/// CTRL-146: floats per episode of the sink: the TRACK_SINK tracking floats [+ the mission record].
	pub(crate) fn sink_width(&self) -> usize
	{
		TRACK_SINK + self.mission.as_ref().map_or(0, |m| m.width())
	}

	pub(crate) fn for_episode(&self, ep: usize) -> Arc<RefTable>
	{
		self.tables[if self.per_episode { ep } else { 0 }].clone()
	}

	pub(crate) fn per_episode(&self) -> bool
	{
		self.per_episode
	}

	pub(crate) fn lead(&self) -> usize
	{
		self.tables[0].lead()
	}

	/// Every table, concatenated (the Metal upload).
	pub(crate) fn flat(&self) -> Vec<f32>
	{
		self.tables.iter().flat_map(|t| t.flat()).collect()
	}

	pub(crate) fn rows(&self) -> usize
	{
		self.tables[0].len()
	}
}

/// §6.3 per-episode tracking sink: [Σ‖e‖², Σ‖e_xy‖², Σ‖e_xy‖, max‖e‖, crashed, crash step, n_W, Σ‖e‖]
/// over the window W (TRUE position after each plant step), crash = D7 (non-finite or 3-D
/// error > crash_m at ANY step, ramp included) or the sim's own instability. After a crash
/// nothing more is accumulated (success-conditioned metrics read successful episodes only).
/// ABI 94 (MEDxyz) appended Σ‖e‖ (MEDxyz = Σ‖e‖ / n_W); the first 7 floats are the ABI-93 ones bit for bit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct TrackEpisode
{
	pub(crate) crashed: bool,
	pub(crate) crash_step: Option<usize>,
	// CTRL-173 (ABI 115): f32, the kernel's trk_s accumulation op for op (controller_rollout.metal, the CTRL-101
	// sink), so a tracking record is the same bytes on either device. Was f64 on the CPU only.
	pub(crate) sum_e3_sq: f32,
	pub(crate) sum_exy_sq: f32,
	pub(crate) sum_exy: f32,
	pub(crate) max_e3: f32,
	pub(crate) n_w: usize,
	/// ABI 94 (MEDxyz): Σ‖e‖ over the window.
	pub(crate) sum_e3: f32,
}

/// Floats per episode in the flat sink (`TrackEpisode::flat`).
pub(crate) const TRACK_SINK: usize = 8;

impl TrackEpisode
{
	#[cfg(test)]
	pub(crate) fn rmse3(&self) -> f64
	{
		(self.sum_e3_sq as f64 / self.n_w.max(1) as f64).sqrt()
	}

	#[cfg(test)]
	pub(crate) fn med3(&self) -> f64
	{
		self.sum_e3 as f64 / self.n_w.max(1) as f64
	}

	#[cfg(test)]
	pub(crate) fn rmse_xy(&self) -> f64
	{
		(self.sum_exy_sq as f64 / self.n_w.max(1) as f64).sqrt()
	}

	pub(crate) fn crash(&mut self, step: usize)
	{
		if !self.crashed
		{
			self.crashed = true;
			self.crash_step = Some(step);
		}
	}

	/// One post-step sample: `step` = steps flown so far (k + 1), `d` = [dx, dy, dz] = ref − p.
	/// Returns false at the D7 crash.
	pub(crate) fn sample(&mut self, step: usize, d: [f64; 3], in_window: bool, crash_m: f64) -> bool
	{
		if self.crashed
		{
			return false;
		}
		// CTRL-173 (ABI 115): the kernel's f32 operands and order (dxy2 = hx² + hy², e3 = √(dxy2 + ae²)); a
		// WNN scorer's d is f32 widened, so the cast is exact there.
		let (dx, dy, dz) = (d[0] as f32, d[1] as f32, d[2] as f32);
		let dxy2 = dx * dx + dy * dy;
		let e3 = (dxy2 + dz * dz).sqrt();
		if !e3.is_finite() || e3 > crash_m as f32
		{
			self.crash(step);
			return false;
		}
		if in_window
		{
			self.sum_exy_sq += dxy2;
			self.sum_e3_sq += e3 * e3;
			self.sum_exy += dxy2.sqrt();
			self.max_e3 = self.max_e3.max(e3);
			self.n_w += 1;
			self.sum_e3 += e3;
		}
		true
	}

	/// The flat sink row (crash step −1 when none).
	pub(crate) fn flat(&self) -> [f64; TRACK_SINK]
	{
		let cs = self.crash_step.map_or(-1.0, |s| s as f64);
		[self.sum_e3_sq as f64, self.sum_exy_sq as f64, self.sum_exy as f64, self.max_e3 as f64, self.crashed as u8 as f64, cs, self.n_w as f64, self.sum_e3 as f64]
	}
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::ref_traj::Fig8;

	fn fig8(t: f64) -> RefTraj
	{
		RefTraj::Fig8(Fig8::test(t, 1.0).unwrap())
	}

	/// Row k is the f64 definition at t = k·dt cast once; the table has steps + 1 + lead rows.
	#[test]
	fn rows_are_the_definition_cast_once()
	{
		let tr = fig8(3.5);
		let t = RefTable::build(&tr, 2000, 0.001, 150);
		assert_eq!(t.len(), 2151);
		for k in [0usize, 1, 999, 1500, 2150]
		{
			let s = tr.sample(k as f64 * 0.001);
			assert_eq!(t.row(k), [s.p[0], s.p[1], s.v[0], s.v[1], s.a[0], s.a[1]].map(|x| x as f32));
		}
		assert_eq!(t.row(99_999), t.row(2150), "past the end the last row holds");
	}

	#[test]
	fn hold_table_is_all_zero_and_flat_round_trips()
	{
		let h = RefTable::build(&RefTraj::Hold, 100, 0.001, 150);
		assert!(h.flat().iter().all(|&x| x == 0.0));
		let t = RefTable::build(&fig8(5.5), 100, 0.001, 150);
		assert_eq!(RefTable::from_flat(&t.flat(), 100, 150).unwrap(), t);
		assert!(RefTable::from_flat(&t.flat()[6..], 100, 150).is_err());
		assert!(RefTable::from_flat(&t.flat(), 101, 150).is_err());
	}

	/// The student reads ar at k + lead and e / ev at k; the feed-forward adds k_d·v(k + lead).
	#[test]
	fn reads_follow_amendment_1()
	{
		let t = RefTable::build(&fig8(3.5), 3000, 0.001, 150);
		let m = [0.1f32, -0.2, 0.0, 0.3, 0.4, 0.0];
		let (h, r) = t.student_obs(1200, m);
		let (now, lead) = (t.row(1200), t.row(1350));
		assert_eq!(h, [now[0] - 0.1, now[1] + 0.2, 0.3, 0.4]);
		assert_eq!(r, [now[2] - 0.3, now[3] - 0.4, lead[4], lead[5]]);
		let ff = t.feed_forward(1200, 0.78);
		assert_eq!(ff[0], lead[4] as f64 + 0.78 * lead[2] as f64);
		let (e, ev) = t.errors(1200, m);
		assert_eq!(e[0], now[0] as f64 - 0.1f32 as f64);
		assert_eq!(ev[1], now[3] as f64 - 0.4f32 as f64);
		assert_eq!(RefTable::lead_steps(0.15, 0.001).unwrap(), 150);
		assert!(RefTable::lead_steps(-0.1, 0.001).is_err());
	}

	/// Pre-deploy finding 1: an absurd lead / size is refused, never wrapped into a row count.
	/// Finding 3: the step rounding is half AWAY from zero (Python asks Rust, never re-rounds).
	#[test]
	fn absurd_leads_are_refused_and_rounding_is_half_away()
	{
		assert!(RefTable::lead_steps(1.5, 0.001).is_err(), "lead above MAX_LEAD_S");
		assert!(RefTable::lead_steps(0.15, 0.0).is_err() && RefTable::lead_steps(f64::NAN, 0.001).is_err());
		assert!(RefTable::checked_rows(100, MAX_LEAD_STEPS + 1).is_err());
		assert!(RefTable::checked_rows(usize::MAX - 1, 5).is_err(), "overflow");
		assert!(RefTable::checked_rows(800_000_000, 150).is_err(), "u32 indexing");
		assert!(RefTable::from_flat(&[0.0; 6], 0, usize::MAX).is_err());
		assert!(ScorerRef::from_kwargs(&[0.0; 6], false, 1, 10, usize::MAX - 3, 0, 1.0).is_err());
		assert_eq!(RefTable::lead_steps(0.625, 0.25).unwrap(), 3, "2.5 steps rounds half away (banker's would give 2)");
		assert_eq!(RefTable::step_count(0.125, 0.25).unwrap(), 1, "0.5 step rounds to 1");
		assert!(RefTable::step_count(-1.0, 0.001).is_err());
	}

	#[test]
	fn scorer_ref_shared_and_per_episode()
	{
		let a = RefTable::build(&fig8(3.5), 50, 0.001, 10).flat();
		let b = RefTable::build(&RefTraj::Hold, 50, 0.001, 10).flat();
		let shared = ScorerRef::from_kwargs(&a, false, 7, 50, 10, 0, 1.0).unwrap();
		assert_eq!(*shared.for_episode(6), *shared.for_episode(0));
		let both: Vec<f32> = a.iter().chain(b.iter()).copied().collect();
		let per = ScorerRef::from_kwargs(&both, true, 2, 50, 10, 0, 1.0).unwrap();
		assert_eq!(per.for_episode(1).flat(), b);
		assert!(ScorerRef::from_kwargs(&both, true, 3, 50, 10, 0, 1.0).is_err());
		assert!(ScorerRef::from_kwargs(&a, false, 3, 50, 10, 50, 1.0).is_err(), "window start must be inside the episode");
	}

	/// CTRL-110: a tailed table keeps every base row and the lead read; the scorer accepts it.
	#[test]
	fn tail_rows_extend_without_changing_the_base_rows()
	{
		let tr = fig8(5.5);
		let (a, b) = (RefTable::build(&tr, 50, 0.001, 10), RefTable::build_tail(&tr, 50, 0.001, 10, 7));
		assert_eq!((a.len(), b.len()), (61, 68));
		assert_eq!(b.flat()[..a.flat().len()], a.flat()[..]);
		assert_eq!(RefTable::from_flat_tail(&b.flat(), 50, 10, 7).unwrap(), b);
		assert!(RefTable::from_flat(&b.flat(), 50, 10).is_err(), "the tail must be declared");
		let s = ScorerRef::from_kwargs(&b.flat(), false, 3, 50, 10, 0, 1.0).unwrap();
		assert_eq!(*s.for_episode(2), b);
		assert_eq!(s.rows(), 68);
		let two: Vec<f32> = b.flat().iter().chain(b.flat().iter()).copied().collect();
		assert!(ScorerRef::from_kwargs(&two, true, 2, 50, 10, 0, 1.0).is_ok());
		assert!(ScorerRef::from_kwargs(&b.flat()[..b.flat().len() - 3], false, 1, 50, 10, 0, 1.0).is_err(), "partial row");
		assert!(ScorerRef::from_kwargs(&a.flat()[6..], false, 1, 50, 10, 0, 1.0).is_err(), "short of the base rows");
	}

	#[test]
	fn sink_accumulates_inside_the_window_and_stops_at_the_crash()
	{
		let mut s = TrackEpisode::default();
		assert!(s.sample(1, [0.3, 0.4, 0.0], false, 1.0));
		assert_eq!(s.n_w, 0);
		assert!(s.sample(2, [0.3, 0.4, 0.0], true, 1.0));
		assert!((s.sum_exy - 0.5).abs() < 1e-7 && (s.sum_e3_sq - 0.25).abs() < 1e-7 && s.n_w == 1);
		assert!(!s.sample(3, [1.0, 0.1, 0.0], true, 1.0));
		assert!(!s.sample(4, [0.0, 0.0, 0.0], true, 1.0), "nothing after a crash");
		assert_eq!((s.crashed, s.crash_step, s.n_w), (true, Some(3), 1));
		assert_eq!(s.flat()[4..7], [1.0, 3.0, 1.0]);
		assert_eq!(s.flat()[7], 0.5f32 as f64, "Σe3 holds the one window sample, nothing at / after the crash");
	}

	/// ABI 94 (MEDxyz): the 8th float is Σ‖e‖ (3-D) over the window, the SAME e3 the other floats read;
	/// the ramp, the crash sample and anything after it add nothing.
	#[test]
	fn sum_e3_is_the_window_sum_of_the_3d_distance()
	{
		let mut s = TrackEpisode::default();
		assert!(s.sample(1, [9.0, 0.0, 0.0], false, 10.0), "ramp sample");
		assert!(s.sample(2, [0.3, 0.4, 1.2], true, 10.0));
		assert!(s.sample(3, [0.0, 0.0, -0.5], true, 10.0));
		// CTRL-173 (ABI 115): f32 sums (the kernel's) — the two window distances, summed in f32.
		let (e_a, e_b) = ((0.3f32 * 0.3 + 0.4 * 0.4 + 1.2 * 1.2).sqrt(), 0.5f32);
		assert_eq!(s.sum_e3, e_a + e_b);
		assert!((s.sum_e3 - 1.8).abs() < 1e-6);
		assert_eq!(s.med3(), (e_a + e_b) as f64 / 2.0);
		assert_eq!(s.flat()[7].to_bits(), (s.sum_e3 as f64).to_bits());
		assert!(s.med3() >= (s.sum_exy as f64 / s.n_w as f64), "MEDxyz >= MEDxy");
		assert!(!s.sample(4, [20.0, 0.0, 0.0], true, 10.0));
		assert!(!s.sample(5, [0.1, 0.0, 0.0], true, 10.0));
		assert_eq!((s.sum_e3, s.n_w), (e_a + e_b, 2));
	}
}
