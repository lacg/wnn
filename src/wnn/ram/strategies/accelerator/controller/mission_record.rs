//! CTRL-146 Part B (ABI 90): the per-episode WAYPOINT-MISSION record (rules: ref_mission.rs and
//! docs/ctrl146_path_tasks_prereg.md, DRAFT). Fed the SAME post-step sample as the tracking sink
//! (ref_table::TrackEpisode::sample: `step` = steps flown, d = ref − p_true, TRUE position) and
//! stopped at the same D7 crash, so the two can never disagree on which instants were flown.
//!
//! The vehicle position is recovered from the reference row the sink differenced against:
//! p = p_ref(step) − d_xy; the distance to WP_i is 3-D with z vs the target altitude (d_z).
//!
//! Flat record per episode, per waypoint i (n_wp blocks of n_r + 2 floats):
//!   [t_settle(r_1) .. t_settle(r_n) (s from the slot start, −1 = never), path_mean, path_max]
//! path = the cross-track distance (xy) to the segment WP_{i−1} → WP_i over the transfer
//! (slot start .. slot start + transfer, the reference's move); −1 for WP0 (no segment).

use std::sync::Arc;

use crate::ref_mission::MissionPlan;
use crate::ref_table::RefTable;

/// A plan in steps at one dt (the scorer's).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MissionSteps
{
	pub(crate) plan: MissionPlan,
	pub(crate) dt: f64,
	pub(crate) slot: usize,
	pub(crate) transfer: usize,
	pub(crate) dwell: usize,
}

impl MissionSteps
{
	pub(crate) fn new(plan: MissionPlan, dt: f64) -> Result<Self, String>
	{
		plan.validate()?;
		let slot = RefTable::step_count(plan.slot_s, dt)?;
		let transfer = RefTable::step_count(plan.transfer_s, dt)?;
		let dwell = RefTable::step_count(plan.dwell_s, dt)?.max(1);
		if slot == 0 || transfer >= slot || dwell >= slot
		{
			return Err(format!("mission: slot {slot} / transfer {transfer} / dwell {dwell} steps at dt {dt}"));
		}
		Ok(MissionSteps { plan, dt, slot, transfer, dwell })
	}

	/// The episode length the plan needs (steps).
	pub(crate) fn steps(&self) -> usize
	{
		self.slot * self.plan.wps.len()
	}

	/// Floats per episode of the flat record.
	pub(crate) fn width(&self) -> usize
	{
		self.plan.wps.len() * (self.plan.radii.len() + 2)
	}
}

#[derive(Clone, Debug)]
pub(crate) struct MissionRecord
{
	m: Arc<MissionSteps>,
	table: Arc<RefTable>,
	/// Per waypoint × radius: settle step offset from the slot start (−1 = not yet).
	settle: Vec<i64>,
	/// Per radius: the current in-radius run's first step (−1 = outside).
	run: Vec<i64>,
	slot_now: usize,
	path_sum: Vec<f64>,
	path_max: Vec<f64>,
	path_n: Vec<usize>,
}

/// CTRL-146: the Metal mission trace's end-of-record marker (controller_rollout.metal
/// MIS_END_BITS, a quiet NaN stored by bit pattern): the sample that ended the episode.
pub(crate) const MIS_END_BITS: u32 = 0x7FC0_0000;

/// Floats per step of the Metal mission trace: [hx, hy, ae] (f32, the sink's own operands).
pub(crate) const MIS_TRACE: usize = 3;

/// The xy distance from p to the segment a → b.
pub(crate) fn segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64
{
	let (ux, uy) = (b[0] - a[0], b[1] - a[1]);
	let l2 = ux * ux + uy * uy;
	let s = if l2 > 0.0 { (((p[0] - a[0]) * ux + (p[1] - a[1]) * uy) / l2).clamp(0.0, 1.0) } else { 0.0 };
	let (dx, dy) = (p[0] - a[0] - s * ux, p[1] - a[1] - s * uy);
	(dx * dx + dy * dy).sqrt()
}

impl MissionRecord
{
	pub(crate) fn new(m: Arc<MissionSteps>, table: Arc<RefTable>) -> Self
	{
		let (nw, nr) = (m.plan.wps.len(), m.plan.radii.len());
		MissionRecord {
			m,
			table,
			settle: vec![-1; nw * nr],
			run: vec![-1; nr],
			slot_now: 0,
			path_sum: vec![0.0; nw],
			path_max: vec![0.0; nw],
			path_n: vec![0; nw],
		}
	}

	/// One flown post-step sample (`step` >= 1, d = ref − p_true). The caller stops calling at the crash.
	pub(crate) fn sample(&mut self, step: usize, d: [f64; 3])
	{
		let (slot_len, nw, nr) = (self.m.slot, self.m.plan.wps.len(), self.m.plan.radii.len());
		let slot = ((step.max(1) - 1) / slot_len).min(nw - 1);
		if slot != self.slot_now
		{
			self.run.iter_mut().for_each(|r| *r = -1);
			self.slot_now = slot;
		}
		let start = slot * slot_len;
		let pr = self.table.p_ref(step);
		let p = [pr[0] as f64 - d[0], pr[1] as f64 - d[1]];
		let wp = self.m.plan.wps[slot];
		let (ex, ey) = (wp[0] - p[0], wp[1] - p[1]);
		let dist = (ex * ex + ey * ey + d[2] * d[2]).sqrt();
		for (k, &r) in self.m.plan.radii.iter().enumerate()
		{
			if dist <= r
			{
				if self.run[k] < 0
				{
					self.run[k] = step as i64;
				}
				let i = slot * nr + k;
				if self.settle[i] < 0 && step as i64 - self.run[k] + 1 >= self.m.dwell as i64
				{
					self.settle[i] = self.run[k] - start as i64;
				}
			}
			else
			{
				self.run[k] = -1;
			}
		}
		if slot >= 1 && step - start <= self.m.transfer
		{
			let e = segment_distance(p, self.m.plan.wps[slot - 1], wp);
			self.path_sum[slot] += e;
			self.path_max[slot] = self.path_max[slot].max(e);
			self.path_n[slot] += 1;
		}
	}

	/// CTRL-146: the Metal scorer's record — the kernel's per-step trace ([hx, hy, ae] f32 per
	/// step: x − p_ref_x, y − p_ref_y, z_target − z, the operands its tracking sink read) replayed
	/// through THIS record with the CPU scorer's own d (cpu_score.rs: [−hx, −hy, ae] as f64),
	/// stopping at the end marker (the D7 crash / instability sample). One implementation on both
	/// scorers: the GPU record is bit-identical to the CPU record of the same f32 flight.
	pub(crate) fn replay_trace(mut self, trace: &[f32]) -> Vec<f64>
	{
		for (k, s) in trace.chunks_exact(MIS_TRACE).enumerate()
		{
			if s[0].to_bits() == MIS_END_BITS
			{
				break;
			}
			self.sample(k + 1, [-(s[0] as f64), -(s[1] as f64), s[2] as f64]);
		}
		self.flat()
	}

	pub(crate) fn flat(&self) -> Vec<f64>
	{
		let (nw, nr, dt) = (self.m.plan.wps.len(), self.m.plan.radii.len(), self.m.dt);
		let mut out = Vec::with_capacity(self.m.width());
		for i in 0..nw
		{
			out.extend(self.settle[i * nr..(i + 1) * nr].iter().map(|&s| if s < 0 { -1.0 } else { s as f64 * dt }));
			let n = self.path_n[i];
			out.push(if n > 0 { self.path_sum[i] / n as f64 } else { -1.0 });
			out.push(if n > 0 { self.path_max[i] } else { -1.0 });
		}
		out
	}
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::ref_shape_spec::ShapeSpec;
	use crate::ref_traj::RefTraj;

	const DT: f64 = 0.01;

	fn setup() -> (Arc<MissionSteps>, Arc<RefTable>)
	{
		let spec = ShapeSpec::parse("waypoints").unwrap();
		let m = Arc::new(MissionSteps::new(spec.mission().unwrap().clone(), DT).unwrap());
		let tr = RefTraj::Shape(Arc::new(spec.traj(0, 1.0).unwrap()));
		(m.clone(), Arc::new(RefTable::build(&tr, m.steps(), DT, 15)))
	}

	/// A vehicle exactly on the reference settles every waypoint at the first instant its run can start
	/// (WP0 at the slot start; WP_i >= 1 when the transfer brings the reference within r), path error 0.
	#[test]
	fn a_perfect_tracker_settles_everything()
	{
		let (m, t) = setup();
		let mut rec = MissionRecord::new(m.clone(), t);
		for k in 1..=m.steps()
		{
			rec.sample(k, [0.0; 3]);
		}
		let f = rec.flat();
		assert_eq!(f.len(), 6 * 6);
		assert_eq!(&f[..6], &[DT, DT, DT, DT, -1.0, -1.0], "WP0: settled from the first sample, no path");
		for i in 1..6
		{
			let b = &f[i * 6..(i + 1) * 6];
			assert!(b[..4].iter().all(|&s| s > 0.0 && s < 2.0 + 1e-9), "WP{i}: {b:?}");
			assert!(b[0] >= b[3], "a larger radius settles no later");
			assert!(b[4].abs() < 1e-6 && b[5].abs() < 1e-6, "on the segment: {b:?}");
		}
	}

	/// A vehicle that never leaves the origin settles WP0, WP3, WP5 (the origin) and nothing else at 0.15 m;
	/// its cross-track error to the +x leg is 0 (the origin is on it) and > 0 to the diagonal-free +y leg.
	#[test]
	fn a_parked_vehicle_reaches_only_the_origin()
	{
		let (m, t) = setup();
		let mut rec = MissionRecord::new(m.clone(), t.clone());
		for k in 1..=m.steps()
		{
			let pr = t.p_ref(k);
			rec.sample(k, [pr[0] as f64, pr[1] as f64, 0.0]);
		}
		let f = rec.flat();
		let settled = |i: usize| f[i * 6] >= 0.0;
		assert_eq!((0..6).map(settled).collect::<Vec<_>>(), vec![true, false, false, true, false, true]);
		assert_eq!(f[3 * 6], 0.0 + DT, "WP3 = the origin: settled from the slot's first sample");
		assert!((f[2 * 6 + 5] - 0.8).abs() < 1e-9, "WP2 leg (0.8,0)→(0.8,0.6): the origin is 0.8 m off it");
		assert!(f[6 + 4].abs() < 1e-12, "WP1 leg starts at the origin");
	}

	#[test]
	fn dwell_must_be_continuous()
	{
		let (m, t) = setup();
		let mut rec = MissionRecord::new(m.clone(), t);
		for k in 1..=m.slot
		{
			let off = if k % 40 == 0 { 0.2 } else { 0.0 }; // leaves 0.15 m every 0.4 s < the 0.5 s dwell
			rec.sample(k, [off, 0.0, 0.0]);
		}
		let f = rec.flat();
		assert_eq!(f[0], -1.0, "0.15 m never holds 0.5 s");
		assert_eq!(f[1], DT, "0.3 m holds throughout");
	}

	#[test]
	fn segment_distance_clamps_to_the_ends()
	{
		assert_eq!(segment_distance([0.5, 1.0], [0.0, 0.0], [1.0, 0.0]), 1.0);
		assert_eq!(segment_distance([2.0, 0.0], [0.0, 0.0], [1.0, 0.0]), 1.0);
		assert_eq!(segment_distance([3.0, 4.0], [0.0, 0.0], [0.0, 0.0]), 5.0);
	}
}
