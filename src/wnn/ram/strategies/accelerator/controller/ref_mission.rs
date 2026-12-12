//! CTRL-146 Part B (ABI 90): the WAYPOINT MISSION plan — DRAFT rules, docs/ctrl146_path_tasks_prereg.md.
//!
//! A fixed sequence of waypoints (WORLD xy relative to the reference origin = the episode's start
//! reference point; constant altitude = the task's target altitude). The mission is TIME-SLOTTED:
//! waypoint i owns slot i = [i·slot_s, (i+1)·slot_s). Slot 0 is the origin itself (WP0 = (0, 0):
//! the vehicle starts from its displaced IC draw and must settle there first — Eduardo & Caarls
//! 2022's "navigate to the origin from a random start" task). In slot i >= 1 the reference moves
//! WP_{i−1} → WP_i along a min-jerk (rest-to-rest quintic) transfer of transfer_s, then holds WP_i
//! for the rest of the slot (the slot end is the waypoint's TIMEOUT).
//!
//! Settled at WP_i with radius r: the 3-D distance to WP_i (z vs the target altitude) stays <= r for
//! dwell_s CONTINUOUSLY inside slot i; the time-to-settle is the start of that first dwell run,
//! measured from the slot start. Every radius of `radii` is read in the same pass (threshold
//! sensitivity). The record lives in mission_record.rs.
//!
//! Wire format (the 6th element of the scorers' `track` tuple, and the floats ShapeSpec carries):
//!   [slot_s, transfer_s, dwell_s, n_r, r_1..r_n, n_wp, x_0, y_0, .., x_{n−1}, y_{n−1}]

use crate::ref_quintic_chain::{Junction, QuinticChain};

/// The TEST course (CTRL-146 DRAFT): 6 waypoints, legs 0.8 / 0.6 / 1.0 / 0.85 / 0.85 m in five
/// directions (+x, +y, the diagonal back, −x−y, back), ending at the origin.
pub(crate) const TEST_WAYPOINTS: [[f64; 2]; 6] = [[0.0, 0.0], [0.8, 0.0], [0.8, 0.6], [0.0, 0.0], [-0.6, -0.6], [0.0, 0.0]];
/// DRAFT: slot (timeout) 5 s, transfer 2 s (peak speed 1.875·L/2 <= 0.94 m/s), dwell 0.5 s.
pub(crate) const TEST_SLOT_S: f64 = 5.0;
pub(crate) const TEST_TRANSFER_S: f64 = 2.0;
pub(crate) const TEST_DWELL_S: f64 = 0.5;
/// The radii read in one pass: 0.15 m = Eduardo & Caarls 2022 (the primary), then 0.3 / 0.5 / 1 m.
pub(crate) const TEST_RADII: [f64; 4] = [0.15, 0.3, 0.5, 1.0];

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MissionPlan
{
	pub(crate) slot_s: f64,
	pub(crate) transfer_s: f64,
	pub(crate) dwell_s: f64,
	pub(crate) radii: Vec<f64>,
	pub(crate) wps: Vec<[f64; 2]>,
}

impl MissionPlan
{
	pub(crate) fn test() -> Self
	{
		MissionPlan {
			slot_s: TEST_SLOT_S,
			transfer_s: TEST_TRANSFER_S,
			dwell_s: TEST_DWELL_S,
			radii: TEST_RADII.to_vec(),
			wps: TEST_WAYPOINTS.to_vec(),
		}
	}

	pub(crate) fn validate(&self) -> Result<(), String>
	{
		let ok = |x: f64| x.is_finite() && x > 0.0;
		if !(ok(self.slot_s) && ok(self.transfer_s) && ok(self.dwell_s) && self.transfer_s < self.slot_s && self.dwell_s < self.slot_s)
		{
			return Err(format!(
				"mission: need 0 < transfer ({}) < slot ({}) and 0 < dwell ({}) < slot",
				self.transfer_s, self.slot_s, self.dwell_s
			));
		}
		if self.radii.is_empty() || self.radii.len() > 8 || self.radii.iter().any(|&r| !ok(r)) || self.radii.windows(2).any(|w| w[1] <= w[0])
		{
			return Err(format!("mission: 1..=8 strictly increasing positive radii, got {:?}", self.radii));
		}
		if self.wps.len() < 2 || self.wps.len() > 64 || self.wps[0] != [0.0, 0.0] || self.wps.iter().flatten().any(|x| !x.is_finite())
		{
			return Err(format!("mission: 2..=64 finite waypoints, the first at the origin, got {:?}", self.wps));
		}
		Ok(())
	}

	pub(crate) fn to_floats(&self) -> Vec<f64>
	{
		let mut v = vec![self.slot_s, self.transfer_s, self.dwell_s, self.radii.len() as f64];
		v.extend(&self.radii);
		v.push(self.wps.len() as f64);
		v.extend(self.wps.iter().flatten());
		v
	}

	pub(crate) fn from_floats(f: &[f64]) -> Result<Self, String>
	{
		let bad = || format!("mission: malformed wire ({} floats)", f.len());
		let count = |x: f64| (x >= 0.0 && x.fract() == 0.0 && x <= 64.0).then_some(x as usize);
		let nr = count(*f.get(3).ok_or_else(bad)?).ok_or_else(bad)?;
		let nw = count(*f.get(4 + nr).ok_or_else(bad)?).ok_or_else(bad)?;
		if f.len() != 5 + nr + 2 * nw
		{
			return Err(bad());
		}
		let p = MissionPlan {
			slot_s: f[0],
			transfer_s: f[1],
			dwell_s: f[2],
			radii: f[4..4 + nr].to_vec(),
			wps: f[5 + nr..].chunks_exact(2).map(|c| [c[0], c[1]]).collect(),
		};
		p.validate()?;
		Ok(p)
	}

	/// The mission's duration (s): one slot per waypoint.
	pub(crate) fn duration_s(&self) -> f64
	{
		self.slot_s * self.wps.len() as f64
	}

	/// The reference path: holds and rest-to-rest transfers on one quintic chain.
	pub(crate) fn chain(&self) -> Result<QuinticChain, String>
	{
		let rest = |p: [f64; 2]| -> Junction { [[p[0], 0.0, 0.0], [p[1], 0.0, 0.0]] };
		let (mut knots, mut js) = (vec![0.0], vec![rest(self.wps[0])]);
		for i in 1..self.wps.len()
		{
			let t0 = i as f64 * self.slot_s;
			knots.extend([t0, t0 + self.transfer_s]);
			js.extend([rest(self.wps[i - 1]), rest(self.wps[i])]);
		}
		knots.push(self.duration_s());
		js.push(rest(self.wps[self.wps.len() - 1]));
		QuinticChain::new(knots, &js)
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn wire_round_trips_and_bad_plans_are_refused()
	{
		let p = MissionPlan::test();
		p.validate().unwrap();
		assert_eq!(MissionPlan::from_floats(&p.to_floats()).unwrap(), p);
		assert!(MissionPlan::from_floats(&p.to_floats()[1..]).is_err());
		let mut q = p.clone();
		q.wps[0] = [0.1, 0.0];
		assert!(q.validate().is_err(), "WP0 must be the origin");
		let mut q = p.clone();
		q.transfer_s = 5.0;
		assert!(q.validate().is_err());
		assert_eq!(p.duration_s(), 30.0);
	}

	/// The chain holds WP_{i−1} until the slot start, reaches WP_i at rest after the transfer, holds it.
	#[test]
	fn chain_follows_the_slots()
	{
		let p = MissionPlan::test();
		let c = p.chain().unwrap();
		assert_eq!(c.eval(4.9).0, [0.0, 0.0]);
		let (q, v, _) = c.eval(5.0 + 2.0);
		assert!((q[0] - 0.8).abs() < 1e-12 && v[0].abs() < 1e-12);
		let (q, v, _) = c.eval(6.0);
		assert!((q[0] - 0.4).abs() < 1e-12 && (v[0] - 1.875 * 0.8 / 2.0).abs() < 1e-12, "min-jerk midpoint {q:?} {v:?}");
		assert_eq!(c.eval(12.0).0, [0.8, 0.6]);
		assert_eq!(c.eval(31.0).0, [0.0, 0.0]);
	}
}
