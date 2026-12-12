//! CTRL-146 (ABI 90): the scorers' `track` kwarg as a value. Python passes the ABI-78 5-tuple
//! (flat table, lead steps, per_episode, window start w0, crash_m) — unchanged — or, for a SHAPE
//! reference, a 6-tuple ([], lead, per_episode, w0, crash_m, shape wire) whose wire (shape_wire.rs)
//! makes the host build the tables itself and, for the waypoint mission, arms the per-episode mission
//! record (track_record.rs) on every CPU host.

use pyo3::prelude::*;
use pyo3::types::PyTuple;

#[derive(Clone, Debug, PartialEq)]
pub struct TrackArg
{
	pub table: Vec<f32>,
	pub lead: usize,
	pub per_episode: bool,
	pub w0: usize,
	pub crash_m: f64,
	/// CTRL-146: the shape wire (shape_wire.rs); the table is then empty.
	pub shape: Option<Vec<f64>>,
}

impl From<(Vec<f32>, usize, bool, usize, f64)> for TrackArg
{
	fn from(t: (Vec<f32>, usize, bool, usize, f64)) -> Self
	{
		TrackArg { table: t.0, lead: t.1, per_episode: t.2, w0: t.3, crash_m: t.4, shape: None }
	}
}

impl<'py> FromPyObject<'py> for TrackArg
{
	fn extract_bound(ob: &Bound<'py, PyAny>) -> PyResult<Self>
	{
		let t = ob.downcast::<PyTuple>()?;
		match t.len()
		{
			5 => Ok(t.extract::<(Vec<f32>, usize, bool, usize, f64)>()?.into()),
			6 =>
			{
				let (table, lead, per_episode, w0, crash_m, shape) = t.extract::<(Vec<f32>, usize, bool, usize, f64, Vec<f64>)>()?;
				Ok(TrackArg { table, lead, per_episode, w0, crash_m, shape: Some(shape) })
			}
			n => Err(pyo3::exceptions::PyValueError::new_err(format!(
				"track: expected (table, lead, per_episode, w0, crash_m[, shape wire]) — got a {n}-tuple"
			))),
		}
	}
}
