//! CTRL-172 (ABI 109): OUR plant exposed as a stepping plant for a FlightStackBatch — the home
//! side of the bit-exact identity gate. Each world is the scorer's plant armed for its episode
//! (episode_arm::arm_sim_episode) with ONE difference: the control latency is disarmed here, because
//! the flight stack holds it in front of every plant (AttitudeSim::delay_only), as it must in front
//! of a foreign simulator. Driving this through the stack reproduces the scorers' rollouts bit for bit
//! (ctrl172_flight_stack_tests; tests/test_ctrl172_flight_stack.py).

use std::sync::Arc;

use numpy::{PyArray1, PyReadonlyArray1, ToPyArray};
use pyo3::prelude::*;

use crate::controller::{AttitudeSim, TRUTH_LEN};
use crate::flight_stack_shared::StackShared;

#[pyclass]
pub struct HomePlantBatch
{
	shared: Arc<StackShared>,
	plants: Vec<AttitudeSim>,
	eps: Vec<usize>,
	t: Vec<usize>,
}

impl HomePlantBatch
{
	/// One plant per world, armed on `eps` (the stack's current episodes).
	pub(crate) fn new(shared: Arc<StackShared>, eps: &[usize]) -> Self
	{
		let s1 = shared.s1.as_ref().expect("StackShared requires translation");
		let plants = eps
			.iter()
			.map(|&ep| {
				let mut sim = shared.sim.clone();
				let (q, om) = crate::episode_arm::episode_ic(&shared.q0, &shared.omega0, ep);
				crate::episode_arm::arm_sim_episode(&mut sim, Some(s1), ep, q, om, shared.dist.as_ref(), shared.dist_seed);
				sim.disarm_latency();
				sim
			})
			.collect();
		Self { shared, plants, eps: eps.to_vec(), t: vec![0; eps.len()] }
	}

	pub(crate) fn truth_core(&self) -> Vec<f32>
	{
		self.plants.iter().flat_map(|p| p.export_truth()).collect()
	}

	/// Step every world whose command is finite (a NaN row = the stack ended that episode): the
	/// scorers' payload step at the start of step t, then the plant step.
	/// Per world, the BODY disturbance torque the plant adds in its next step (3 floats per world).
	pub(crate) fn disturbance_core(&self) -> Vec<f32>
	{
		self.plants.iter().flat_map(|p| p.disturbance_torque_body()).collect()
	}

	pub(crate) fn step_core(&mut self, pwm: &[f32]) -> Result<(), String>
	{
		if pwm.len() != 4 * self.plants.len()
		{
			return Err(format!("HomePlantBatch.step: expected {} floats (4 per world), got {}", 4 * self.plants.len(), pwm.len()));
		}
		let s1 = self.shared.s1.as_ref().expect("StackShared requires translation");
		for (w, p) in self.plants.iter_mut().enumerate()
		{
			let c = &pwm[4 * w..4 * w + 4];
			if !c.iter().all(|v| v.is_finite())
			{
				continue;
			}
			let ep = self.eps[w];
			if let Some(m) = s1.stress.payload.mass_at(self.t[w], s1.mass[ep])
			{
				p.set_mass_core(m);
			}
			p.step([c[0], c[1], c[2], c[3]]);
			self.t[w] += 1;
		}
		Ok(())
	}
}

#[pymethods]
impl HomePlantBatch
{
	#[getter]
	fn num_worlds(&self) -> usize
	{
		self.plants.len()
	}

	/// The worlds' truth, TRUTH_LEN floats per world (AttitudeSim::export_truth layout).
	fn truth<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>>
	{
		self.truth_core().to_pyarray(py)
	}

	/// Step the worlds under the stack's commands (4 per world; NaN rows are skipped).
	fn step(&mut self, pwm: PyReadonlyArray1<'_, f32>) -> PyResult<()>
	{
		let v = pwm.as_slice().map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
		self.step_core(v).map_err(pyo3::exceptions::PyValueError::new_err)
	}

	#[classattr]
	const TRUTH_LEN: usize = TRUTH_LEN;
}
