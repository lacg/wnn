//! CTRL-172 (ABI 108): what a flight stack shares across its worlds — the configuration a scorer
//! call parsed (score_controllers_cpu / score_classical_baseline with `flight_stack_out=`), handed
//! over instead of flown. Every world's shadow sim and controller are built from it, so a world
//! flies exactly the scorer's episode e: the same plant draws, sensors, reference and controller.

use crate::altitude_integrator::AltitudeIntegrator;
use crate::controller::{AttitudeSim, WnnController};
use crate::episode_arm::DistSpec;
use crate::rival_pilot::{RivalLaw, RivalRecipe};
use crate::stage1::Stage1Cfg;
use crate::wnn_pilot::WnnAnchor;

/// Floats per world in FlightStackBatch.episode_plant (AttitudeSim::episode_plant_row):
///  0 mass (kg)            1..3 inertia scale vs nominal (x, y, z)
///  4 lag up T (s, 2 % settling; 0 = off)  5 lag down T (s; 0 = symmetric)  6 pwm idle floor
///  7..10 per-motor thrust factor (wear, '+' motor order)  11 control latency (physics steps)
/// 12..14 torque scale (D7)  15 gust sigma  16 gust tau_c  17..19 constant torque bias (N·m, BODY)
pub(crate) const EPISODE_PLANT_LEN: usize = 20;

/// A rival scorer call's configuration (dagger_train::score_classical_baseline_core, stack_out).
pub(crate) struct RivalStackParts
{
	pub(crate) recipe: RivalRecipe,
	pub(crate) law: RivalLaw,
	/// The call's plant as built (before any episode arming).
	pub(crate) sim: AttitudeSim,
	pub(crate) s1: Option<Stage1Cfg>,
	pub(crate) init_qs: Vec<f32>,
	pub(crate) init_omegas: Vec<f32>,
	pub(crate) steps: usize,
	pub(crate) dt: f32,
	pub(crate) dist: Option<DistSpec>,
	pub(crate) dist_seed: u64,
	pub(crate) stable_deg: f64,
	/// The nominal hover the teacher is anchored at (the trace's anchor column).
	pub(crate) hover_anchor: Option<f64>,
}

/// A WNN scorer call's configuration for ONE controller (cpu_score::score_controllers_cpu).
pub(crate) struct WnnStackParts
{
	/// The controller, its observer actuator already armed on the call's plant.
	pub(crate) controller: WnnController,
	/// Its index in the call (the trace's ctrl column).
	pub(crate) ctrl_index: usize,
	pub(crate) sim: AttitudeSim,
	pub(crate) s1: Option<Stage1Cfg>,
	pub(crate) q0: Vec<f32>,
	pub(crate) omega0: Vec<f32>,
	pub(crate) steps: usize,
	pub(crate) dt: f32,
	pub(crate) dist: Option<DistSpec>,
	pub(crate) dist_seed: u64,
	pub(crate) target: [f32; 3],
	pub(crate) anchor: WnnAnchor,
}

/// Which controller the worlds fly.
pub(crate) enum StackKind
{
	Wnn
	{
		controller: WnnController,
		ctrl_index: usize,
		target: [f32; 3],
		anchor: WnnAnchor,
		alt_int0: AltitudeIntegrator,
	},
	Rival
	{
		recipe: RivalRecipe,
		law: RivalLaw,
		hover_anchor: Option<f64>,
	},
}

/// The shared, read-only part of a FlightStackBatch.
pub(crate) struct StackShared
{
	pub(crate) kind: StackKind,
	pub(crate) sim: AttitudeSim,
	pub(crate) s1: Option<Stage1Cfg>,
	pub(crate) q0: Vec<f32>,
	pub(crate) omega0: Vec<f32>,
	pub(crate) steps: usize,
	pub(crate) dt: f32,
	pub(crate) dist: Option<DistSpec>,
	pub(crate) dist_seed: u64,
	/// The stable bar of the episode verdict (deg): 5 for a WNN (the CPU scorer's), the call's
	/// stable_deg for a rival.
	pub(crate) stable_deg: f64,
}

impl StackShared
{
	/// Episodes the call carries (worlds may fly any of them).
	pub(crate) fn num_episodes(&self) -> usize
	{
		self.q0.len() / 4
	}

	/// The flight stack needs the translation plant: a foreign simulator flies a free body.
	fn require_translation(s1: &Option<Stage1Cfg>) -> Result<(), String>
	{
		match s1
		{
			Some(_) => Ok(()),
			None => Err("flight_stack_out: the flight stack needs translation=True (a foreign plant flies a free body)".into()),
		}
	}

	pub(crate) fn from_rival(p: RivalStackParts) -> Result<Self, String>
	{
		Self::require_translation(&p.s1)?;
		Ok(Self {
			kind: StackKind::Rival { recipe: p.recipe, law: p.law, hover_anchor: p.hover_anchor },
			sim: p.sim,
			s1: p.s1,
			q0: p.init_qs,
			omega0: p.init_omegas,
			steps: p.steps,
			dt: p.dt,
			dist: p.dist,
			dist_seed: p.dist_seed,
			stable_deg: p.stable_deg,
		})
	}

	pub(crate) fn from_wnn(p: WnnStackParts) -> Result<Self, String>
	{
		Self::require_translation(&p.s1)?;
		let alt_int0 = p.s1.as_ref().map_or(AltitudeIntegrator::OFF, |s| s.alt_int);
		Ok(Self {
			kind: StackKind::Wnn { controller: p.controller, ctrl_index: p.ctrl_index, target: p.target, anchor: p.anchor, alt_int0 },
			sim: p.sim,
			s1: p.s1,
			q0: p.q0,
			omega0: p.omega0,
			steps: p.steps,
			dt: p.dt,
			dist: p.dist,
			dist_seed: p.dist_seed,
			stable_deg: 5.0,
		})
	}
}
