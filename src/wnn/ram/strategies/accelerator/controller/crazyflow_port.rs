//! CTRL-175 (ABI 116): the Rust Crazyflow plant under the per-step loop's plant protocol (home_loop.py: truth / step),
//! one per world of a FlightStackBatch, with its whole state readable and writable. The PORT GATE steps it beside the
//! real simulator from identical states (control_bench/crossflow/port_gap.py); no scorer uses it.

use pyo3::prelude::*;

use crate::cf_episode::CfEpisode;
use crate::cf_nominal::CfNominal;
use crate::cf_plant::{CfPlant, CfState};
use crate::cf_rate_loop::CfRateLoop;
use crate::flight_stack_batch::FlightStackBatch;
use crate::xplant_kind::XPlantKind;

fn verr(e: String) -> PyErr
{
	pyo3::exceptions::PyValueError::new_err(e)
}

/// Floats per world of `state` / `set_state`: q (x, y, z, w), ω, p (their lifted world), v, rotor rpm.
const STATE: usize = 17;

#[pyclass(module = "ram_controller")]
pub struct CrazyflowPort
{
	worlds: Vec<(CfPlant, CfRateLoop)>,
	rate: bool,
}

impl CrazyflowPort
{
	fn sized(&self, v: &[f32], width: usize, what: &str) -> PyResult<()>
	{
		if v.len() == width * self.worlds.len()
		{
			return Ok(());
		}
		Err(verr(format!("CrazyflowPort: {what} has {} floats, need {} x {width}", v.len(), self.worlds.len())))
	}
}

#[pymethods]
impl CrazyflowPort
{
	/// Armed on the stack's current batch. plant: crazyflow | crazyflow_rate | crazyflow_rate_shipped; nominal =
	/// (airframe mass kg, nominal motor lag s).
	#[new]
	fn new(stack: PyRef<'_, FlightStackBatch>, plant: &str, nominal: (f64, f64)) -> PyResult<Self>
	{
		let kind = XPlantKind::parse(plant, None).map_err(verr)?;
		if matches!(kind, XPlantKind::Home(_))
		{
			return Err(verr("CrazyflowPort: a Crazyflow plant, not OUR plant".into()));
		}
		let shared = stack.shared_arc();
		let arm = |w: &crate::flight_world::StackWorld| {
			let ep = CfEpisode::from_row(&w.episode_plant(), nominal.0, nominal.1);
			CfPlant::new(CfNominal::for_sim(&shared.sim), ep, &w.truth()).map(|p| (p, CfRateLoop::new(kind == XPlantKind::RateShipped)))
		};
		let worlds = stack.worlds().iter().map(arm).collect::<Result<Vec<_>, _>>().map_err(verr)?;
		Ok(Self { worlds, rate: kind.takes_setpoint() })
	}

	fn truth(&self) -> Vec<f32>
	{
		self.worlds.iter().flat_map(|(p, _)| p.truth()).collect()
	}

	/// One physical step: arm A reads `pwm` (4 per world), arm B `setpoint` ([p, q, r, collective pwm] per world).
	fn step(&mut self, pwm: Vec<f32>, dist_body: Vec<f32>, setpoint: Vec<f32>) -> PyResult<()>
	{
		self.sized(&pwm, 4, "pwm")?;
		self.sized(&dist_body, 3, "dist_body")?;
		self.sized(&setpoint, 4, "setpoint")?;
		for (i, (p, inner)) in self.worlds.iter_mut().enumerate()
		{
			let d = std::array::from_fn(|a| dist_body[3 * i + a]);
			match self.rate
			{
				true => p.step_rate(inner, std::array::from_fn(|a| setpoint[4 * i + a]), d),
				false => p.step_rotor(std::array::from_fn(|a| pwm[4 * i + a]), d),
			}
		}
		Ok(())
	}

	fn state(&self) -> Vec<f32>
	{
		let flat = |s: CfState| s.q.into_iter().chain(s.w).chain(s.p).chain(s.v).chain(s.r);
		self.worlds.iter().flat_map(|(p, _)| flat(p.state())).collect()
	}

	fn set_state(&mut self, v: Vec<f32>) -> PyResult<()>
	{
		self.sized(&v, STATE, "state")?;
		for ((p, _), s) in self.worlds.iter_mut().zip(v.chunks_exact(STATE))
		{
			let at = |k: usize| std::array::from_fn(|i| s[k + i]);
			p.set_state(CfState { q: std::array::from_fn(|i| s[i]), w: at(4), p: at(7), v: at(10), r: std::array::from_fn(|i| s[13 + i]) });
		}
		Ok(())
	}
}
