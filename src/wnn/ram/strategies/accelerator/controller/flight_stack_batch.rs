//! CTRL-172 (ABI 110): FlightStackBatch — our full flight stack as a batched step API, so an
//! EXTERNAL simulator can fly the WNN controller (and the MLP / SF-PPO heads it carries) and every
//! classical rival (PID, LQI, MPCOF rows A / B / B88 / C, est-fed or oracle-fed) at the physics rate.
//!
//! Built ONLY by a scorer call with `flight_stack_out=[]` (score_controllers_cpu: one stack per
//! controller; score_classical_baseline: one stack) — the call parses and validates its kwargs as it
//! always does, then hands the configuration over instead of flying it. Nothing is re-derived.
//!
//! Driving loop (Python, any plant; steps + 1 calls per episode — the last one samples the final
//! post-step state):
//!   stack.reset(episodes, keep_rows)        # one world per listed episode
//!   x = stack.truth()                        # the episodes' initial states → write into the plant
//!   loop: u = stack.act(x)  (NaN rows = the episode ended)  → plant steps under u → x = plant truth
//! The truth layout is AttitudeSim::export_truth (OUR conventions: quaternion w-first body→world,
//! BODY rates, WORLD position / velocity z up, BODY specific force). The command is the '+' motor
//! pwm AFTER the control latency (the stack holds the latency ring; the plant owns clamp, rotor
//! dynamics and the thrust curve). Scores come from THE trace scorer (trace_score.rs) on the same
//! rows the scorers trace (episode_scores / trace_rows), plus the tracking sink and track-fail sums.
//!
//! Home gate: home_plant() is OUR plant as a stepping plant (latency disarmed there); the loop above
//! reproduces score_controllers_cpu / score_classical_baseline traces bit for bit.

use std::sync::Arc;

use numpy::{PyArray1, PyReadonlyArray1, ToPyArray};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::controller::TRUTH_LEN;
use crate::flight_stack_shared::{StackKind, StackShared, EPISODE_PLANT_LEN};
use crate::flight_world::{StackWorld, WorldPhase};
use crate::home_plant_batch::HomePlantBatch;
use crate::trace_score::EPISODE_SCORE_LEN;

#[pyclass]
pub struct FlightStackBatch
{
	shared: Arc<StackShared>,
	worlds: Vec<StackWorld>,
	eps: Vec<usize>,
}

fn verr(e: String) -> PyErr
{
	pyo3::exceptions::PyValueError::new_err(e)
}

impl FlightStackBatch
{
	pub(crate) fn from_shared(shared: StackShared) -> Self
	{
		Self::from_arc(Arc::new(shared))
	}

	pub(crate) fn from_arc(shared: Arc<StackShared>) -> Self
	{
		Self { shared, worlds: Vec::new(), eps: Vec::new() }
	}

	/// CTRL-175: the current batch's worlds (CrazyflowPort arms on them).
	pub(crate) fn worlds(&self) -> &[StackWorld]
	{
		&self.worlds
	}

	/// CTRL-175: the shared configuration (CrossFlight flies it without worlds of its own here).
	pub(crate) fn shared_arc(&self) -> Arc<StackShared>
	{
		self.shared.clone()
	}

	/// One world per listed episode (worlds are reused when the count is unchanged: a WNN world
	/// owns a controller clone, cells included).
	pub(crate) fn reset_core(&mut self, episodes: &[usize], keep_rows: bool) -> Result<(), String>
	{
		let n_eps = self.shared.num_episodes();
		if let Some(&bad) = episodes.iter().find(|&&e| e >= n_eps)
		{
			return Err(format!("FlightStackBatch.reset: episode {bad} >= the call's {n_eps} episodes"));
		}
		if self.worlds.len() != episodes.len()
		{
			self.worlds = (0..episodes.len()).map(|_| StackWorld::new(&self.shared)).collect::<Result<_, _>>()?;
		}
		let shared = &self.shared;
		self.worlds
			.par_iter_mut()
			.zip(episodes.par_iter())
			.try_for_each(|(w, &ep)| w.begin(shared, ep, keep_rows))?;
		self.eps = episodes.to_vec();
		Ok(())
	}

	pub(crate) fn truth_core(&self) -> Vec<f32>
	{
		self.worlds.iter().flat_map(|w| w.truth()).collect()
	}

	pub(crate) fn act_core(&mut self, truth: &[f32]) -> Result<Vec<f32>, String>
	{
		if truth.len() != TRUTH_LEN * self.worlds.len()
		{
			return Err(format!("FlightStackBatch.act: expected {} floats ({TRUTH_LEN} per world), got {}", TRUTH_LEN * self.worlds.len(), truth.len()));
		}
		let shared = &self.shared;
		let cmds: Vec<[f32; 4]> = self
			.worlds
			.par_iter_mut()
			.zip(truth.par_chunks(TRUTH_LEN))
			.map(|(w, s)| w.act(shared, s))
			.collect::<Result<_, _>>()?;
		Ok(cmds.into_iter().flatten().collect())
	}

	pub(crate) fn done_core(&self) -> Vec<bool>
	{
		self.worlds.iter().map(|w| w.phase() == WorldPhase::Done).collect()
	}

	pub(crate) fn home_plant_core(&self) -> HomePlantBatch
	{
		HomePlantBatch::new(self.shared.clone(), &self.eps)
	}

	/// The finished episodes' kept trace rows, world order (drained).
	pub(crate) fn disturbance_core(&self) -> Vec<f32>
	{
		self.worlds.iter().flat_map(|w| w.disturbance_torque_body()).collect()
	}

	pub(crate) fn take_rows(&mut self) -> Vec<f64>
	{
		self.worlds.iter_mut().flat_map(|w| w.recorder().take_rows()).collect()
	}

	/// [episode, TraceEpisodeScore::flat] per finished episode, world order (drained).
	pub(crate) fn take_scores(&mut self) -> Vec<f64>
	{
		self.worlds.iter_mut().flat_map(|w| w.recorder().take_scores()).collect()
	}
}

#[pymethods]
impl FlightStackBatch
{
	/// Episodes the scorer call carried (worlds may fly any of them).
	#[getter]
	fn num_episodes(&self) -> usize
	{
		self.shared.num_episodes()
	}

	#[getter]
	fn num_worlds(&self) -> usize
	{
		self.worlds.len()
	}

	/// Physical steps per episode (the call's `steps`).
	#[getter]
	fn steps(&self) -> usize
	{
		self.shared.steps
	}

	/// The physics step (s) the stack's controllers run at.
	#[getter]
	fn dt(&self) -> f32
	{
		self.shared.dt
	}

	/// "wnn" (a WnnController: the WNN, an MLP or the SF-PPO head) or "rival".
	#[getter]
	fn kind(&self) -> &'static str
	{
		match self.shared.kind
		{
			StackKind::Wnn { .. } => "wnn",
			StackKind::Rival { .. } => "rival",
		}
	}

	/// The stable bar (deg) of the episode verdict.
	#[getter]
	fn stable_deg(&self) -> f64
	{
		self.shared.stable_deg
	}

	/// The episodes' target altitude (m; the hold setpoint's z, the reference's z_ref).
	#[getter]
	fn target_altitude(&self) -> f32
	{
		self.shared.s1.as_ref().map_or(f32::NAN, |s| s.target_altitude)
	}

	/// Arm one world per listed episode. keep_rows: keep every finished episode's trace rows
	/// (TRACE_ROW floats per physical step) for trace_rows(); the scores are kept either way.
	#[pyo3(signature = (episodes, keep_rows = false))]
	fn reset(&mut self, py: Python<'_>, episodes: Vec<usize>, keep_rows: bool) -> PyResult<()>
	{
		py.allow_threads(|| self.reset_core(&episodes, keep_rows)).map_err(verr)
	}

	/// The worlds' current truth (after reset: the episodes' initial states), TRUTH_LEN per world.
	fn truth<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>>
	{
		self.truth_core().to_pyarray(py)
	}

	/// One physical step for every world: the plant's truth in (TRUTH_LEN per world), the '+' motor
	/// command out (4 per world, after the control latency; NaN = that world's episode has ended).
	fn act<'py>(&mut self, py: Python<'py>, truth: PyReadonlyArray1<'py, f32>) -> PyResult<Bound<'py, PyArray1<f32>>>
	{
		let s = truth.as_slice().map_err(|e| verr(e.to_string()))?.to_vec();
		let out = py.allow_threads(|| self.act_core(&s)).map_err(verr)?;
		Ok(out.to_pyarray(py))
	}

	/// Per world: the episode has ended (horizon reached, or the instability break).
	fn done(&self) -> Vec<bool>
	{
		self.done_core()
	}

	/// The episode each world flies.
	fn episodes(&self) -> Vec<usize>
	{
		self.eps.clone()
	}

	/// Per world, this episode's drawn plant (EPISODE_PLANT_LEN floats; flight_stack_shared.rs
	/// layout): what an external plant applies to its own parameters for the same perturbation.
	fn episode_plant<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>>
	{
		let v: Vec<f64> = self.worlds.iter().flat_map(|w| w.episode_plant()).collect();
		v.to_pyarray(py)
	}

	/// Per world, the BODY disturbance torque (N·m, 3 floats) the plant must add in the step that
	/// follows the last act(): our D1 τ-bias + D2 OU gust, from the shadow's seeded draws (so a
	/// foreign plant flies the scorer's gust realisation; the D7 torque scale is in episode_plant).
	fn disturbance_torque_body<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>>
	{
		self.disturbance_core().to_pyarray(py)
	}

	/// OUR plant as a stepping plant on the current episodes (the home gate's plant).
	fn home_plant(&self) -> HomePlantBatch
	{
		self.home_plant_core()
	}

	/// The kept trace rows of the finished episodes (TRACE_ROW floats per row; drained).
	fn trace_rows<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<f64>>
	{
		self.take_rows().to_pyarray(py)
	}

	/// Per finished episode [episode, mean_err rad, steady rad, pos m, hold_pos m, stable, diverged,
	/// rows] (trace_score.rs; drained).
	fn episode_scores<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<f64>>
	{
		self.take_scores().to_pyarray(py)
	}

	/// The tracking sinks of the finished tracking episodes (ref_table TRACK_SINK+ floats each; drained).
	fn track_sinks<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<f64>>
	{
		let v: Vec<f64> = self.worlds.iter_mut().flat_map(|w| w.recorder().take_sinks()).collect();
		v.to_pyarray(py)
	}

	/// [lost, episodes] summed over the worlds (track_fail.rs; cumulative since the worlds were built).
	fn fail_flat(&self) -> [f64; 2]
	{
		self.worlds.iter().fold([0.0; 2], |a, w| {
			let f = w.recorder_ref().fail_flat();
			[a[0] + f[0], a[1] + f[1]]
		})
	}

	/// The literature sums (track_fail.rs lit_flat) summed over the worlds (cumulative).
	fn lit_flat(&self) -> Vec<f64>
	{
		self.worlds.iter().fold(vec![0.0; crate::track_fail::LIT_FLOATS], |mut a, w| {
			for (x, y) in a.iter_mut().zip(w.recorder_ref().lit_flat())
			{
				*x += y;
			}
			a
		})
	}

	/// Report-only arm B: per world the held CTBR setpoint of the last act() behind the control
	/// latency, [p_sp, q_sp, r_sp (rad/s, BODY), collective pwm] (4 floats; NaN = ended, or a
	/// motor-level controller with no CTBR setpoint). setpoint_delay.rs.
	fn setpoint<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>>
	{
		let v: Vec<f64> = self.worlds.iter().flat_map(|w| w.setpoint()).collect();
		v.to_pyarray(py)
	}

	/// Report-only outside anchor: per world the reference row of the last act() [p_x, p_y, v_x,
	/// v_y, a_x, a_y (WORLD), z_target] (REFERENCE_LEN floats; NaN = ended).
	fn reference_now<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>>
	{
		let v: Vec<f32> = self.worlds.iter().flat_map(|w| w.reference_now()).collect();
		v.to_pyarray(py)
	}

	/// Per world [lost, episodes] (track_fail.rs), cumulative since the worlds were built: the
	/// per-episode read of fail_flat (one world flies one episode per batch).
	fn fail_per_world<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>>
	{
		let v: Vec<f64> = self.worlds.iter().flat_map(|w| w.recorder_ref().fail_flat()).collect();
		v.to_pyarray(py)
	}

	/// CTRL-172 arm B (ABI 113): a rival stack's flown law and cascade hold, e.g. ("lqi lag12", 1); None for a WNN / MLP
	/// stack. hold 0 = motor-level (no rate setpoint), >= 1 = the CTBR cascade (setpoint() carries its decision).
	fn rival_law(&self) -> PyResult<Option<(String, usize)>>
	{
		match &self.shared.kind
		{
			StackKind::Rival { recipe, law, .. } =>
			{
				let (pilot, _) = recipe.pilot(self.shared.dt).map_err(pyo3::exceptions::PyValueError::new_err)?;
				Ok(Some((pilot.teacher.law_name(), law.ctbr_outer_hold)))
			}
			_ => Ok(None),
		}
	}

	/// Per world the literature sums (LIT_FLOATS each), cumulative: the per-episode read of lit_flat.
	fn lit_per_world<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>>
	{
		let v: Vec<f64> = self.worlds.iter().flat_map(|w| w.recorder_ref().lit_flat()).collect();
		v.to_pyarray(py)
	}

	#[classattr]
	const SETPOINT_LEN: usize = crate::setpoint_delay::SETPOINT_LEN;
	#[classattr]
	const REFERENCE_LEN: usize = crate::flight_world::REFERENCE_LEN;
	#[classattr]
	const LIT_FLOATS: usize = crate::track_fail::LIT_FLOATS;
	#[classattr]
	const TRUTH_LEN: usize = TRUTH_LEN;
	#[classattr]
	const EPISODE_PLANT_LEN: usize = EPISODE_PLANT_LEN;
	#[classattr]
	const EPISODE_SCORE_LEN: usize = EPISODE_SCORE_LEN;
	#[classattr]
	const TRACE_ROW: usize = crate::track_trace::TRACE_ROW;
}
