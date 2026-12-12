//! CTRL-101 Phase A (ABI 78): the PyO3 surface that BUILDS reference tables. Python never
//! re-derives the reference (CLAUDE.md "no Python shortcuts"): it asks for the f32 table
//! here and hands it back to the scorers as their `track` kwarg.
//!
//!   track_reference_table — ONE figure-8 table (TEST / VAL: phase 0, d = +1, ψ_r = 0 by
//!                           default), rows = steps + 1 + lead, flat [p, v, a] × rows;
//!   track_fold_tables     — one table PER EPISODE, drawn from the TRAIN spec (track_spec.rs)
//!                           on a counter-seeded rng per episode — a randomised scorer fold.
//!                           Scorer episodes start from hover, so every draw is a RAMP start.
//!
//! CTRL-146 (ABI 90): the SHAPE reference kind (ref_shape_spec.rs) — SimpleFlight's pentagram /
//! zigzag / polynomial and the waypoint mission, named "pentagram:<v>[:<laps>]" | "zigzag[:<seed>]"
//! | "poly[:<seed>]" | "waypoints":
//!   track_shape_steps   — (steps, w0) of a shape's TEST episode (ramp + its scored length);
//!   track_shape_wire    — the scorers' 6th `track` element (shape_wire.rs): the host builds the
//!                         tables for its own episodes and arms the mission record;
//!   track_shape_tables  — the table(s) themselves (ONE shared, or one per episode for the random
//!                         shapes) — for a caller that needs the rows (a training host, the PPO env);
//!   track_shape_floats / track_shape_tag / track_mission_layout — the wire, the cache tag and the
//!                         mission record's layout (0 floats when not a mission).

use pyo3::prelude::*;
use rand::SeedableRng;

use std::sync::Arc;

use crate::ref_shape_spec::ShapeSpec;
use crate::ref_table::RefTable;
use crate::ref_traj::{Fig8, RefTraj};
use crate::track_spec::TrackSpec;

/// Salt of the per-episode fold-table seeds (disturbance_episode_seed(seed ^ salt, e)).
const FOLD_TRACK_SALT: u64 = 0xC101_F01D_7AB1_E578;

fn verr(e: String) -> PyErr
{
	pyo3::exceptions::PyValueError::new_err(e)
}

/// One figure-8 reference table for an episode of `steps` physical steps. CTRL-110 (ABI 84):
/// `tail_s` > 0 appends that many seconds of preview rows (RefTable::build_tail) — the rows a
/// reference-preview reader (ref_preview.rs) needs past the lead; 0 ⇒ the ABI-83 table.
#[pyfunction]
#[pyo3(signature = (period_s, steps, dt = 0.001, lead_s = 0.15, ramp_s = 1.0, phase_s = 0.0, direction = 1.0, rotation_rad = 0.0, tail_s = 0.0))]
#[allow(clippy::too_many_arguments)]
pub fn track_reference_table(
	period_s: f64,
	steps: usize,
	dt: f64,
	lead_s: f64,
	ramp_s: f64,
	phase_s: f64,
	direction: f64,
	rotation_rad: f64,
	tail_s: f64,
) -> PyResult<Vec<f32>>
{
	let f = Fig8::new(period_s, phase_s, direction, rotation_rad, ramp_s).map_err(verr)?;
	let lead = RefTable::lead_steps(lead_s, dt).map_err(verr)?;
	let tail = RefTable::tail_steps(tail_s, dt).map_err(verr)?;
	RefTable::checked_rows(steps, lead + tail).map_err(verr)?;
	Ok(RefTable::build_tail(&RefTraj::Fig8(f), steps, dt, lead, tail).flat())
}

/// CTRL-110 (ABI 84): a preview tail in rows (RefTable::tail_steps) — Python sizes a zero (hold)
/// table with it instead of re-rounding.
#[pyfunction]
pub fn track_tail_steps(tail_s: f64, dt: f64) -> PyResult<usize>
{
	RefTable::tail_steps(tail_s, dt).map_err(verr)
}

/// THE lead rounding (RefTable::lead_steps, half away from zero, bounded) — Python's TrackConfig
/// asks this instead of re-rounding (Python's round() is half-to-even).
#[pyfunction]
pub fn track_lead_steps(lead_s: f64, dt: f64) -> PyResult<usize>
{
	RefTable::lead_steps(lead_s, dt).map_err(verr)
}

/// THE duration → steps rounding (half away from zero) for the window start / episode length.
#[pyfunction]
pub fn track_step_count(seconds: f64, dt: f64) -> PyResult<usize>
{
	RefTable::step_count(seconds, dt).map_err(verr)
}

/// `episodes` per-episode tables drawn from the TRAIN spec `spec` (the 7 track floats),
/// episode e from its own counter seed — the order of episodes never changes a draw.
#[pyfunction]
#[pyo3(signature = (spec, seed, episodes, steps, dt = 0.001, tail_s = 0.0))]
pub fn track_fold_tables(spec: Vec<f32>, seed: u64, episodes: usize, steps: usize, dt: f64, tail_s: f64) -> PyResult<Vec<f32>>
{
	let spec = TrackSpec::from_kwarg(Some(&spec)).map_err(verr)?.expect("Some in, Some out");
	let lead = RefTable::lead_steps(spec.lead_s(), dt).map_err(verr)?;
	let tail = RefTable::tail_steps(tail_s, dt).map_err(verr)?;
	let rows = RefTable::checked_rows(steps, lead + tail).map_err(verr)?;
	let total = episodes.checked_mul(rows * crate::ref_table::REF_COLS).filter(|&t| t <= u32::MAX as usize);
	let mut out = Vec::with_capacity(total.ok_or_else(|| verr(format!("track_fold_tables: {episodes} × {rows} rows exceed the kernel's u32 indexing")))?);
	for e in 0..episodes
	{
		let s = crate::controller::disturbance_episode_seed(seed ^ FOLD_TRACK_SALT, e as u64);
		let draw = spec.draw(&mut rand::rngs::SmallRng::seed_from_u64(s), true);
		out.extend(RefTable::build_tail(&draw.traj, steps, dt, lead, tail).flat());
	}
	Ok(out)
}

/// The TEST reference's (steps, window start w0) for `laps` laps after a `ramp_s` ramp at
/// period `period_s` — one definition of the §6.1 window for every Python caller.
#[pyfunction]
#[pyo3(signature = (period_s, laps = 4.0, ramp_s = 1.0, dt = 0.001))]
pub fn track_test_steps(period_s: f64, laps: f64, ramp_s: f64, dt: f64) -> PyResult<(usize, usize)>
{
	let f = Fig8::test(period_s, ramp_s).map_err(verr)?;
	if !(laps > 0.0 && dt > 0.0)
	{
		return Err(verr(format!("track_test_steps: laps and dt must be > 0 (got {laps}, {dt})")));
	}
	let steps = RefTable::step_count(f.episode_s(laps), dt).map_err(verr)?;
	Ok((steps, RefTable::step_count(f.ramp_s(), dt).map_err(verr)?))
}

/// CTRL-146: a shape's TEST (steps, w0): the effective ramp (none for the mission) plus its scored length.
pub(crate) fn shape_steps(spec: &ShapeSpec, ramp_s: f64, dt: f64) -> Result<(usize, usize), String>
{
	let ramp = spec.ramp_s(ramp_s);
	Ok((RefTable::step_count(ramp + spec.duration_s(), dt)?, RefTable::step_count(ramp, dt)?))
}

/// CTRL-146: the table(s) of `spec` for `episodes` × `steps` (episode e flies draw e) and whether
/// they are per episode. Shared by the PyO3 builder and the scorers' shape wire.
pub(crate) fn shape_tables(
	spec: &ShapeSpec,
	episodes: usize,
	steps: usize,
	dt: f64,
	lead: usize,
	ramp_s: f64,
	tail: usize,
) -> Result<(Vec<f32>, bool), String>
{
	let rows = RefTable::checked_rows(steps, lead + tail)?;
	let per = spec.per_episode();
	let n = if per { episodes } else { 1 };
	if n.checked_mul(rows * crate::ref_table::REF_COLS).is_none_or(|t| t > u32::MAX as usize)
	{
		return Err(format!("track_shape_tables: {n} × {rows} rows exceed the kernel's u32 indexing"));
	}
	let mut out = Vec::with_capacity(n * rows * crate::ref_table::REF_COLS);
	for e in 0..n
	{
		let traj = RefTraj::Shape(Arc::new(spec.traj(e as u64, ramp_s)?));
		out.extend(RefTable::build_tail(&traj, steps, dt, lead, tail).flat());
	}
	Ok((out, per))
}

fn shape(name: &str) -> PyResult<ShapeSpec>
{
	ShapeSpec::parse(name).map_err(verr)
}

/// CTRL-146: (steps, window start) of a shape's TEST episode.
#[pyfunction]
#[pyo3(signature = (shape_name, ramp_s = 1.0, dt = 0.001))]
pub fn track_shape_steps(shape_name: &str, ramp_s: f64, dt: f64) -> PyResult<(usize, usize)>
{
	shape_steps(&shape(shape_name)?, ramp_s, dt).map_err(verr)
}

/// CTRL-146: a shape's (table, per_episode) (see shape_tables).
#[pyfunction]
#[pyo3(signature = (shape_name, episodes, steps, dt = 0.001, lead_s = 0.15, ramp_s = 1.0, tail_s = 0.0))]
pub fn track_shape_tables(
	shape_name: &str,
	episodes: usize,
	steps: usize,
	dt: f64,
	lead_s: f64,
	ramp_s: f64,
	tail_s: f64,
) -> PyResult<(Vec<f32>, bool)>
{
	let lead = RefTable::lead_steps(lead_s, dt).map_err(verr)?;
	let tail = RefTable::tail_steps(tail_s, dt).map_err(verr)?;
	shape_tables(&shape(shape_name)?, episodes, steps, dt, lead, ramp_s, tail).map_err(verr)
}

/// CTRL-146: the scorers' 6th `track` element for a shape (shape_wire.rs) — the tuple is then
/// ([], lead_steps, per_episode, w0, crash_m, wire) and the host builds the tables itself.
#[pyfunction]
#[pyo3(signature = (shape_name, dt = 0.001, lead_s = 0.15, ramp_s = 1.0, tail_s = 0.0))]
pub fn track_shape_wire(shape_name: &str, dt: f64, lead_s: f64, ramp_s: f64, tail_s: f64) -> PyResult<(Vec<f64>, bool)>
{
	let spec = shape(shape_name)?;
	let per = spec.per_episode();
	let w = crate::shape_wire::ShapeWire { dt, ramp_s, lead_s, tail_s, spec };
	RefTable::lead_steps(lead_s, dt).map_err(verr)?;
	RefTable::tail_steps(tail_s, dt).map_err(verr)?;
	Ok((w.to_floats(), per))
}

/// CTRL-146: the shape's wire floats (the row-B fixture's `track_shape` line).
#[pyfunction]
pub fn track_shape_floats(shape_name: &str) -> PyResult<Vec<f64>>
{
	Ok(shape(shape_name)?.to_floats())
}

/// CTRL-146: the shape's canonical cache tag (pentagram-v1-l2, zigzag-s146001-d20, poly-..., waypoints).
#[pyfunction]
pub fn track_shape_tag(shape_name: &str) -> PyResult<String>
{
	Ok(shape(shape_name)?.tag())
}

/// CTRL-146: the mission record's layout — (floats per episode after the TRACK_SINK tracking floats, number of
/// waypoints, radii); (0, 0, []) when the shape is not a mission.
#[pyfunction]
pub fn track_mission_layout(shape_name: &str) -> PyResult<(usize, usize, Vec<f64>)>
{
	let s = shape(shape_name)?;
	Ok(s.mission().map_or((0, 0, Vec::new()), |m| (m.wps.len() * (m.radii.len() + 2), m.wps.len(), m.radii.clone())))
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// CTRL-146: a shared shape table is the shape's RefTable; a random shape draws per episode; the
	/// shape wire arms a ScorerRef whose records carry the mission floats.
	#[test]
	fn shape_tables_and_the_shape_wire()
	{
		let (st, w0) = track_shape_steps("pentagram:1", 1.0, 0.001).unwrap();
		let want = RefTable::step_count(1.0 + 2.0 * 5.0 * crate::ref_shape_spec::pentagram_chord(0.7), 0.001).unwrap();
		assert_eq!((st, w0), (want, 1000));
		let (t, per) = track_shape_tables("pentagram:1", 7, 500, 0.001, 0.15, 1.0, 0.0).unwrap();
		assert!(!per && t.len() == 651 * 6);
		let (z, per) = track_shape_tables("zigzag", 3, 500, 0.001, 0.15, 1.0, 0.0).unwrap();
		assert!(per && z.len() == 3 * 651 * 6 && z[..651 * 6] != z[651 * 6..2 * 651 * 6]);
		let (z2, ..) = track_shape_tables("zigzag", 2, 500, 0.001, 0.15, 1.0, 0.0).unwrap();
		assert_eq!(&z[..z2.len()], &z2[..], "episode e's path does not depend on the fold size");
		let (steps, w0) = track_shape_steps("waypoints", 1.0, 0.01).unwrap();
		assert_eq!((steps, w0), (3000, 0), "the mission flies no ramp");
		let (wire, per) = track_shape_wire("waypoints", 0.01, 0.15, 1.0, 0.0).unwrap();
		let kw = Some(crate::track_arg::TrackArg { table: vec![], lead: 15, per_episode: per, w0, crash_m: 1.0, shape: Some(wire.clone()) });
		let r = crate::stage1::scorer_track(&kw, 2, steps, "t").unwrap().unwrap();
		assert_eq!(r.record(1).flat().len(), crate::ref_table::TRACK_SINK + track_mission_layout("waypoints").unwrap().0);
		let (m, _) = track_shape_tables("waypoints", 2, steps, 0.01, 0.15, 1.0, 0.0).unwrap();
		assert_eq!(r.flat(), m, "the host-built table is the builder's");
		assert!(crate::stage1::scorer_track(&kw, 2, steps - 1, "t").is_err());
		let bad = Some(crate::track_arg::TrackArg { table: m, lead: 15, per_episode: per, w0, crash_m: 1.0, shape: Some(wire) });
		assert!(crate::stage1::scorer_track(&bad, 2, steps, "t").is_err(), "a wire with a table is refused");
		assert_eq!(track_shape_tag("waypoints").unwrap(), "waypoints");
	}

	#[test]
	fn test_table_is_the_definition_and_fold_tables_are_per_episode()
	{
		let t = track_reference_table(5.5, 100, 0.001, 0.15, 1.0, 0.0, 1.0, 0.0, 0.0).unwrap();
		assert_eq!(t, RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 1.0).unwrap()), 100, 0.001, 150).flat());
		let tt = track_reference_table(5.5, 100, 0.001, 0.15, 1.0, 0.0, 1.0, 0.0, 0.5).unwrap();
		assert_eq!((tt.len(), &tt[..t.len()]), ((251 + 500) * 6, &t[..]), "CTRL-110: the tail appends rows only");
		assert_eq!(track_tail_steps(0.5, 0.001).unwrap(), 500);
		assert!(track_tail_steps(20.0, 0.001).is_err());
		let spec = vec![3.5, 20.0, 0.25, 0.25, 1.0, 1.0, 0.15];
		let a = track_fold_tables(spec.clone(), 7, 5, 100, 0.001, 0.0).unwrap();
		let b = track_fold_tables(spec.clone(), 7, 3, 100, 0.001, 0.0).unwrap();
		let c = track_fold_tables(spec.clone(), 7, 2, 100, 0.001, 0.05).unwrap();
		assert_eq!(c.len(), 2 * (251 + 50) * 6);
		assert_eq!(&c[..251 * 6], &a[..251 * 6], "a tailed fold draws the same episode");
		assert_eq!(a.len(), 5 * 251 * 6);
		assert_eq!(&a[..b.len()], &b[..], "episode e's table does not depend on the fold size");
		assert_eq!(track_test_steps(3.5, 4.0, 1.0, 0.001).unwrap(), (15_000, 1000));
		assert_eq!(track_test_steps(15.0, 4.0, 1.0, 0.001).unwrap(), (61_000, 1000));
	}
}
