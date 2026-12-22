//! CTRL-175 (ABI 116): a flight stack's episodes on a cross-simulator plant, on the CPU: rayon over the
//! episodes, no host crossing per step. The Metal path's twin (bit for bit, ctrl175_twin_tests.rs) and the fast
//! path of the classical rivals, which have no kernel. Same loop as home_loop.py `fly`.

use std::sync::Arc;

use rayon::prelude::*;

use crate::controller::TRUTH_LEN;
use crate::flight_stack_shared::StackShared;
use crate::flight_world::{StackWorld, WorldPhase};
use crate::trace_score::TraceEpisodeScore;
use crate::xp_episode::{alt_mean, XpEpisode};
use crate::xp_plant::XpPlant;
use crate::xplant_kind::XPlantKind;

/// Every episode of the call, episode order.
pub(crate) fn fly_cpu(shared: &Arc<StackShared>, kind: XPlantKind, nominal: (f64, f64)) -> Result<Vec<XpEpisode>, String>
{
	(0..shared.num_episodes())
		.into_par_iter()
		.map_init(|| StackWorld::new(shared), |w, ep| fly_episode(w.as_mut().map_err(|e| e.clone())?, shared, ep, kind, nominal))
		.collect()
}

fn fly_episode(world: &mut StackWorld, shared: &Arc<StackShared>, ep: usize, kind: XPlantKind, nominal: (f64, f64)) -> Result<XpEpisode, String>
{
	if ram_core::cancel::check_cancel()
	{
		return Err("cross flight: cancelled".into());
	}
	world.begin(shared, ep, false)?;
	let mut plant = XpPlant::arm(kind, shared, world, ep, nominal)?;
	let target = shared.s1.as_ref().expect("StackShared requires translation").target_altitude;
	let tail = TraceEpisodeScore::tail_start(shared.steps);
	let (mut sum, mut n) = (0.0f32, 0u32);
	for t in 0..=shared.steps
	{
		let x = plant.truth();
		let u = world.act(shared, &x)?;
		if world.phase() == WorldPhase::Done
		{
			return finish(world, x, alt_mean(sum, n));
		}
		if t >= tail
		{
			sum += x[9] - target;
			n += 1;
		}
		plant.step(world, u)?;
	}
	Err(format!("cross flight: episode {ep} did not end within steps + 1 acts"))
}

fn finish(world: &mut StackWorld, terminal: [f32; TRUTH_LEN], alt_steady: f64) -> Result<XpEpisode, String>
{
	let rec = world.recorder();
	let s = rec.take_scores();
	let (fail, lit) = rec.take_fail();
	Ok(XpEpisode { score: std::array::from_fn(|i| s[1 + i]), sink: rec.take_sinks(), fail, lit, terminal, alt_steady })
}
