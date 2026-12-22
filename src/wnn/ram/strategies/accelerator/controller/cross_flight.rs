//! CTRL-175 (ABI 116): CrossFlight — whole TEST units of a CTRL-172 cell flown inside Rust or Metal, with no
//! host crossing per physics step. It takes the FlightStackBatch objects a scorer call builds
//! (`flight_stack_out=`), so the controller, the draws, the sensors and the reductions are the ones the
//! step-by-step Python loop (control_bench/crossflow/home_loop.py) flies; the plant is xplant_kind.rs.

use std::sync::{Arc, Mutex};

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::flight_stack_batch::FlightStackBatch;
use crate::flight_stack_shared::StackShared;
use crate::metal_controller::ControllerRolloutEvaluator;
use crate::plant_rescale::PlantRescale;
use crate::xp_episode::XpEpisode;
use crate::xp_merge::XpUnit;
use crate::xplant_kind::XPlantKind;

#[pyclass]
pub struct CrossFlight
{
	/// The Metal evaluator (compiled pipelines are reused across calls); None = the CPU backend.
	gpu: Option<Mutex<ControllerRolloutEvaluator>>,
}

fn verr(e: String) -> PyErr
{
	pyo3::exceptions::PyValueError::new_err(e)
}

impl CrossFlight
{
	fn fly_core(&self, shared: &[Arc<StackShared>], nominal: &[(f64, f64)], kind: XPlantKind, chunk: usize) -> Result<Vec<Vec<XpEpisode>>, String>
	{
		let Some(m) = self.gpu.as_ref()
		else
		{
			return shared.iter().zip(nominal).map(|(s, n)| crate::xp_cpu::fly_cpu(s, kind, *n)).collect();
		};
		let units: Vec<XpUnit<'_>> = shared.iter().zip(nominal).map(|(s, n)| XpUnit { shared: s, nominal: *n }).collect();
		let ev = m.lock().map_err(|_| "CrossFlight: the Metal evaluator is poisoned".to_string())?;
		crate::xp_gpu::fly_gpu(&ev, &units, kind, chunk)
	}
}

/// One unit's episodes as flat lists (episode order), the fields score.py records.
fn unit_dict<'py>(py: Python<'py>, s: &StackShared, eps: &[XpEpisode]) -> PyResult<Bound<'py, PyDict>>
{
	let d = PyDict::new(py);
	let flat = |f: &dyn Fn(&XpEpisode) -> Vec<f64>| eps.iter().flat_map(|e| f(e)).collect::<Vec<f64>>();
	let scores: Vec<f64> = eps.iter().enumerate().flat_map(|(i, e)| std::iter::once(i as f64).chain(e.score)).collect();
	d.set_item("episode_scores", scores)?;
	d.set_item("track_sinks", flat(&|e| e.sink.clone()))?;
	d.set_item("fail_episodes", flat(&|e| e.fail.to_vec()))?;
	d.set_item("lit_episodes", flat(&|e| e.lit.to_vec()))?;
	d.set_item("terminal", flat(&|e| e.terminal.iter().map(|v| *v as f64).collect()))?;
	d.set_item("alt_steady", flat(&|e| vec![e.alt_steady]))?;
	d.set_item("episode_plant", crate::xp_merge::episode_plants(s).into_iter().flatten().collect::<Vec<f64>>())?;
	Ok(d)
}

#[pymethods]
impl CrossFlight
{
	/// backend: "metal" (the WNN and its MLP / SF-PPO heads) or "cpu" (the bit-identical twin; also the rivals).
	#[new]
	fn new(backend: &str) -> PyResult<Self>
	{
		match backend
		{
			"cpu" => Ok(Self { gpu: None }),
			"metal" => ControllerRolloutEvaluator::new().map(|e| Self { gpu: Some(Mutex::new(e)) }).map_err(pyo3::exceptions::PyRuntimeError::new_err),
			_ => Err(verr(format!("CrossFlight: backend {backend:?} (metal | cpu)"))),
		}
	}

	/// Fly every episode of every stack. nominal: per stack (airframe mass kg, nominal motor lag s). rescale:
	/// home_h2's factors [mass, Jx, Jy, Jz, thrust, k_drag, lag_up, lag_down, rotor_drag]. chunk: episodes per
	/// Metal command buffer. Returns one dict of flat lists per stack.
	#[pyo3(signature = (stacks, plant, nominal, rescale = None, chunk = 400))]
	fn fly<'py>(&self, py: Python<'py>, stacks: Vec<PyRef<'py, FlightStackBatch>>, plant: &str, nominal: Vec<(f64, f64)>, rescale: Option<[f32; 9]>, chunk: usize) -> PyResult<Vec<Bound<'py, PyDict>>>
	{
		if stacks.len() != nominal.len()
		{
			return Err(verr(format!("CrossFlight.fly: {} stacks, {} nominal pairs", stacks.len(), nominal.len())));
		}
		let r = rescale.map(|v| PlantRescale { mass: v[0], inertia: [v[1], v[2], v[3]], thrust: v[4], k_drag: v[5], lag_up: v[6], lag_down: v[7], rotor_drag: v[8] });
		let kind = XPlantKind::parse(plant, r).map_err(verr)?;
		let shared: Vec<Arc<StackShared>> = stacks.iter().map(|s| s.shared_arc()).collect();
		let flown = py.allow_threads(|| self.fly_core(&shared, &nominal, kind, chunk)).map_err(verr)?;
		shared.iter().zip(&flown).map(|(s, eps)| unit_dict(py, s, eps)).collect()
	}
}
