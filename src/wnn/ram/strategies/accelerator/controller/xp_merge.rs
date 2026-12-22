//! CTRL-175 (ABI 116): several flight stacks (one per TEST unit) as ONE Metal dispatch. Units of a cell differ
//! only in their per-episode draws and their seed; everything the kernel reads per episode is concatenated and
//! the rest must be equal (`same_dispatch`). Stacks that differ fly in dispatches of their own (`groups`).

use crate::cf_episode::CfEpisode;
use crate::cf_nominal::CfNominal;
use crate::controller::{disturbance_episode_seed, AttitudeSim, Disturbance, WnnController};
use crate::flight_stack_shared::{StackKind, StackShared, EPISODE_PLANT_LEN};
use crate::stage1::Stage1Cfg;
use crate::xp_batch::{XpBatch, XP_PLANT, XP_STRIDE};
use crate::xplant_kind::XPlantKind;

/// One stack of a batch and the nominal (mass kg, motor lag s) its call's draws are relative to.
#[derive(Clone, Copy)]
pub(crate) struct XpUnit<'a>
{
	pub(crate) shared: &'a StackShared,
	pub(crate) nominal: (f64, f64),
}

/// The merged call of one group.
pub(crate) struct XpDispatch
{
	pub(crate) q0: Vec<f32>,
	pub(crate) omega0: Vec<f32>,
	pub(crate) s1: Stage1Cfg,
	pub(crate) dist: Option<Disturbance>,
	pub(crate) batch: XpBatch,
}

fn s1_of(s: &StackShared) -> &Stage1Cfg
{
	s.s1.as_ref().expect("StackShared requires translation")
}

/// The WNN (or MLP / SF-PPO head) a stack flies; a classical rival has no kernel.
pub(crate) fn controller_of(s: &StackShared) -> Result<(&WnnController, [f32; 3]), String>
{
	match &s.kind
	{
		StackKind::Wnn { controller, target, .. } => Ok((controller, *target)),
		StackKind::Rival { .. } => Err("cross flight: a classical rival has no Metal kernel (fly it with backend \"cpu\")".into()),
	}
}

/// Everything a dispatch holds ONCE, spelled out: two stacks share a dispatch only when these agree.
fn uniform_key(s: &StackShared) -> Result<String, String>
{
	let (c, target) = controller_of(s)?;
	let s1 = s1_of(s);
	let d = s.dist.map(|d| crate::episode_arm::DistSpec { tau_bias: [0.0; 3], motor_asym: [1.0; 4], ..d });
	// obs_params is a 13-tuple (Debug stops at 12).
	let (a, b0, b1, b2, b3, b4, x, y, b5, b6, b7, b8, ctrl_dt) = c.obs_params();
	let obs = (a, [b0, b1, b2, b3, b4, b5, b6, b7, b8], x, y);
	let trk = s1.track.as_ref().map(|t| (t.rows(), t.lead(), t.per_episode(), t.has_mission(), t.w0, t.crash_m));
	Ok(format!(
		"{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {trk:?} {:?} {:?} {:?} {:?} {target:?} {ctrl_dt:?}",
		s.steps, s.sim.call_constants(), s1.target_altitude, s1.lambda_alt, s1.lambda_pos, s1.plant, s1.att_ref, s1.alt_int, s1.stress, s1.pos_sensor, d,
		(s1.has_horizontal(), s1.ep_lag_on(), s1.ep_jit_on()), c.gpu_dims(), obs, c.delta_params(),
	))
}

fn same_controller(a: &WnnController, b: &WnnController) -> bool
{
	// As bits: a DWC blob carries wiring and LUT words, and those that read as NaN never equal themselves.
	let head = |c: &WnnController| c.mlp_head_ref().map(|h| h.gpu_blob().iter().map(|v| v.to_bits()).collect::<Vec<u32>>());
	let ((sa, oa, ka, va), (sb, ob, kb, vb)) = (a.gpu_export(), b.gpu_export());
	a.thresholds_ref() == b.thresholds_ref() && head(a) == head(b) && sa == sb && oa == ob
		&& (&ka.keys, &ka.values, &ka.counts) == (&kb.keys, &kb.values, &kb.counts)
		&& (&va.keys, &va.values, &va.counts) == (&vb.keys, &vb.values, &vb.counts)
}

/// `a` and `b` may fly in one dispatch. A per-episode reference table or a mission never merges.
pub(crate) fn same_dispatch(a: &StackShared, b: &StackShared) -> Result<bool, String>
{
	let (ta, tb) = (s1_of(a).track.as_ref(), s1_of(b).track.as_ref());
	if ta.is_some_and(|t| t.per_episode() || t.has_mission()) || uniform_key(a)? != uniform_key(b)?
	{
		return Ok(false);
	}
	Ok(ta.map(|t| t.flat()) == tb.map(|t| t.flat()) && same_controller(controller_of(a)?.0, controller_of(b)?.0))
}

/// Consecutive units that share a dispatch, as index ranges.
pub(crate) fn groups(units: &[XpUnit<'_>]) -> Result<Vec<std::ops::Range<usize>>, String>
{
	let mut out: Vec<std::ops::Range<usize>> = Vec::new();
	for i in 0..units.len()
	{
		match out.last_mut()
		{
			Some(r) if same_dispatch(units[r.start].shared, units[i].shared)? => r.end = i + 1,
			_ => out.push(i..i + 1),
		}
	}
	Ok(out)
}

/// The stack's plant armed on episode `ep`, as every scorer arms it.
fn armed(s: &StackShared, ep: usize) -> AttitudeSim
{
	let mut sim = s.sim.clone();
	let (q, om) = crate::episode_arm::episode_ic(&s.q0, &s.omega0, ep);
	crate::episode_arm::arm_sim_episode(&mut sim, s.s1.as_ref(), ep, q, om, s.dist.as_ref(), s.dist_seed);
	sim
}

/// Every episode's drawn plant (AttitudeSim::episode_plant_row), episode order.
pub(crate) fn episode_plants(s: &StackShared) -> Vec<[f64; EPISODE_PLANT_LEN]>
{
	(0..s.num_episodes()).map(|ep| armed(s, ep).episode_plant_row()).collect()
}

/// One episode's kernel record (xp_batch.rs layout).
fn record(u: &XpUnit<'_>, ep: usize, kind: XPlantKind) -> Vec<f32>
{
	let mut sim = armed(u.shared, ep);
	let row = sim.episode_plant_row();
	let mut v = vec![f32::from_bits(disturbance_episode_seed(u.shared.dist_seed, ep as u64) as u32)];
	v.extend(row[17..20].iter().chain(&row[7..11]).map(|x| *x as f32));
	let mut plant = match kind
	{
		XPlantKind::Home(r) =>
		{
			if let Some(r) = r
			{
				sim.rescale_plant_core(&r);
			}
			sim.home_record()
		}
		_ => CfEpisode::from_row(&row, u.nominal.0, u.nominal.1).flat(),
	};
	plant.resize(XP_PLANT, 0.0);
	v.extend(plant);
	debug_assert_eq!(v.len(), XP_STRIDE);
	v
}

/// The units' stage-1 episodes, one after another (the uniform fields are the first unit's).
fn merge_s1(units: &[XpUnit<'_>]) -> Stage1Cfg
{
	let mut m = s1_of(units[0].shared).clone();
	for u in &units[1..]
	{
		let s = s1_of(u.shared);
		for (a, b) in [
			(&mut m.init_z, &s.init_z),
			(&mut m.init_vz, &s.init_vz),
			(&mut m.mass, &s.mass),
			(&mut m.collective_frac, &s.collective_frac),
			(&mut m.init_x, &s.init_x),
			(&mut m.init_y, &s.init_y),
			(&mut m.ep_motor_lag, &s.ep_motor_lag),
		]
		{
			a.extend_from_slice(b);
		}
		m.ep_plant.extend(&s.ep_plant);
	}
	m
}

impl XpDispatch
{
	/// One group's merged call.
	pub(crate) fn build(units: &[XpUnit<'_>], kind: XPlantKind, chunk: usize) -> Result<Self, String>
	{
		let first = units[0].shared;
		let mut blob = CfNominal::for_sim(&first.sim).flat();
		for u in units
		{
			blob.extend((0..u.shared.num_episodes()).flat_map(|ep| record(u, ep, kind)));
		}
		Ok(XpDispatch {
			q0: units.iter().flat_map(|u| u.shared.q0.iter().copied()).collect(),
			omega0: units.iter().flat_map(|u| u.shared.omega0.iter().copied()).collect(),
			s1: merge_s1(units),
			dist: first.dist.map(|d| d.disturbance(first.dist_seed)),
			batch: XpBatch { kind: kind.code(), blob, chunk, out: Vec::new() },
		})
	}
}
