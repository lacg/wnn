//! CTRL-175 (ABI 116): flight stacks on a cross-simulator plant, on Metal — the units merged (xp_merge.rs),
//! one score_impl call per group with FC_XPLANT armed, the kernel's episode records split back per unit.

use crate::allin_sinks::AllinSinks;
use crate::metal_controller::ControllerRolloutEvaluator;
use crate::track_fail::TRACK_FAIL_M;
use crate::xp_episode::XpEpisode;
use crate::xp_merge::{controller_of, groups, XpDispatch, XpUnit};
use crate::xplant_kind::XPlantKind;

/// Every unit's episodes, unit order. `chunk` = episodes per command buffer.
pub(crate) fn fly_gpu(ev: &ControllerRolloutEvaluator, units: &[XpUnit<'_>], kind: XPlantKind, chunk: usize) -> Result<Vec<Vec<XpEpisode>>, String>
{
	let mut out = Vec::with_capacity(units.len());
	for r in groups(units)?
	{
		let mut eps = fly_group(ev, &units[r.clone()], kind, chunk)?.into_iter();
		out.extend(units[r].iter().map(|u| eps.by_ref().take(u.shared.num_episodes()).collect::<Vec<_>>()));
	}
	Ok(out)
}

fn fly_group(ev: &ControllerRolloutEvaluator, units: &[XpUnit<'_>], kind: XPlantKind, chunk: usize) -> Result<Vec<XpEpisode>, String>
{
	let first = units[0].shared;
	let (c, target) = controller_of(first)?;
	let k = first.sim.call_constants();
	let mut d = XpDispatch::build(units, kind, chunk)?;
	let n = d.q0.len() / 4;
	let (mut rows, mut ain) = (Vec::with_capacity(n), AllinSinks::new(TRACK_FAIL_M));
	ev.score_cross(c, &d.q0, &d.omega0, first.steps, &k, target, d.dist, &d.s1, &mut rows, &mut ain, &mut d.batch)?;
	if rows.len() != n || d.batch.out.len() != n
	{
		return Err(format!("cross flight: {} of {n} episodes came back (cancelled)", rows.len()));
	}
	Ok(rows.iter().zip(&d.batch.out).map(|(r, (f, x))| XpEpisode::from_kernel(r, f, x)).collect())
}
