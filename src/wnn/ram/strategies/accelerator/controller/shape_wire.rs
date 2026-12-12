//! CTRL-146 (ABI 90): a SHAPE reference as the scorers receive it — the 6th element of the `track`
//! tuple (track_arg.rs). The host builds the tables ITSELF, for exactly the episodes it flies:
//!
//!   wire = [dt, ramp_s, lead_s, tail_s, shape floats ... (ShapeSpec::to_floats)]
//!
//! so a random shape's per-episode tables are never shipped from Python (100 tables × ~21k rows), and a
//! floored cell's pool selection (scoring/stress_cells.floor_args) never has to select them: flown
//! episode j flies draw j, the same path for every unit and controller. A waypoint mission also arms
//! the per-episode mission record (mission_record.rs) on the same wire.

use std::sync::Arc;

use crate::mission_record::MissionSteps;
use crate::ref_shape_spec::ShapeSpec;
use crate::ref_table::{RefTable, ScorerRef};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ShapeWire
{
	pub(crate) dt: f64,
	pub(crate) ramp_s: f64,
	pub(crate) lead_s: f64,
	pub(crate) tail_s: f64,
	pub(crate) spec: ShapeSpec,
}

impl ShapeWire
{
	pub(crate) fn to_floats(&self) -> Vec<f64>
	{
		[vec![self.dt, self.ramp_s, self.lead_s, self.tail_s], self.spec.to_floats()].concat()
	}

	pub(crate) fn from_floats(f: &[f64]) -> Result<Self, String>
	{
		if f.len() < 5
		{
			return Err(format!("track shape wire: {} floats, need [dt, ramp_s, lead_s, tail_s, shape...]", f.len()));
		}
		if !(f[0].is_finite() && f[0] > 0.0 && f[1].is_finite() && f[1] >= 0.0)
		{
			return Err(format!("track shape wire: dt {} must be > 0 and ramp {} >= 0", f[0], f[1]));
		}
		Ok(ShapeWire { dt: f[0], ramp_s: f[1], lead_s: f[2], tail_s: f[3], spec: ShapeSpec::from_floats(&f[4..])? })
	}

	/// (steps, w0) of this shape's TEST episode.
	pub(crate) fn steps(&self) -> Result<(usize, usize), String>
	{
		crate::track_pyapi::shape_steps(&self.spec, self.ramp_s, self.dt)
	}

	/// The scorer reference for `episodes` × `steps`: the tables built here (one shared, or one per flown
	/// episode), and the mission record armed for a waypoint mission. `lead` / `w0` / `crash_m` are the
	/// tuple's own; the lead must be this wire's.
	pub(crate) fn scorer_ref(&self, episodes: usize, steps: usize, lead: usize, w0: usize, crash_m: f64) -> Result<ScorerRef, String>
	{
		let want = RefTable::lead_steps(self.lead_s, self.dt)?;
		if lead != want
		{
			return Err(format!("track shape: the tuple's lead {lead} != the wire's {want} steps"));
		}
		let tail = RefTable::tail_steps(self.tail_s, self.dt)?;
		let (table, per_episode) = crate::track_pyapi::shape_tables(&self.spec, episodes, steps, self.dt, lead, self.ramp_s, tail)?;
		let r = ScorerRef::from_kwargs(&table, per_episode, episodes, steps, lead, w0, crash_m)?;
		match self.spec.mission()
		{
			Some(plan) => r.with_mission(Arc::new(MissionSteps::new(plan.clone(), self.dt)?), steps),
			None => Ok(r),
		}
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn wire_round_trips_and_the_lead_is_checked()
	{
		let w = ShapeWire { dt: 0.01, ramp_s: 1.0, lead_s: 0.15, tail_s: 0.0, spec: ShapeSpec::parse("waypoints").unwrap() };
		assert_eq!(ShapeWire::from_floats(&w.to_floats()).unwrap(), w);
		let (steps, w0) = w.steps().unwrap();
		assert_eq!((steps, w0), (3000, 0));
		let r = w.scorer_ref(3, steps, 15, w0, 1.0).unwrap();
		assert!(r.has_mission() && !r.per_episode());
		assert!(w.scorer_ref(3, steps, 14, w0, 1.0).is_err(), "a lead that is not the wire's");
		assert!(w.scorer_ref(3, steps - 1, 15, w0, 1.0).is_err(), "the mission must fill the episode");
		let z = ShapeWire { spec: ShapeSpec::parse("zigzag").unwrap(), ..w };
		let (zs, zw) = z.steps().unwrap();
		let r = z.scorer_ref(4, zs, 15, zw, 1.0).unwrap();
		assert!(r.per_episode() && !r.has_mission() && *r.for_episode(1) != *r.for_episode(2));
	}
}
