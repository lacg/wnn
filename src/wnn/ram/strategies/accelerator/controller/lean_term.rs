//! CTRL-227 (31/12/2026): the opt-in lean term of the R3 TRAINING reward: its weight, its curve and what it measures.
//! It measures the angle between the TRUE thrust axis and the one the target path needs, a + k_d v + g: the angle the tilt vs path column
//! scores (control_bench/scoring/path_attitude.py). Geometry of the reference and the nominal rotor drag only: no controller, no gain, no teacher.
//! On a hold (no reference, or a zero one) it is the tilt from level. The heading cannot move it.
//! The curve is the GA fitness's own (`ram_core::half_life_shape`, "exp"). The term itself is sf_reward.rs `lean_reward`. `None` everywhere =
//! off = bit-identical to a reward without it.

use crate::controller::AttitudeSim;
use ram_core::half_life_shape::HalfLifeShape;

#[derive(Clone, Copy, Debug)]
pub(crate) struct LeanTerm
{
	pub(crate) weight: f32,
	/// The utility of a lean error (rad): 1 at the path's lean, 0.5 at the half-anchor.
	pub(crate) curve: HalfLifeShape<f32>,
}

impl LeanTerm
{
	/// The term at `weight` with its half-anchor at `half` rad; weight 0 = no term (a `half` without a weight is refused).
	pub(crate) fn new(weight: f32, half: f32) -> Result<Option<Self>, String>
	{
		if !(weight.is_finite() && weight >= 0.0)
		{
			return Err(format!("R3: lean_weight {weight} must be finite and >= 0"));
		}
		if weight == 0.0
		{
			return if half == 0.0 { Ok(None) } else { Err("R3: lean_half needs a lean_weight > 0".into()) };
		}
		let curve = HalfLifeShape::new("exp", half).map_err(|e| format!("R3: lean_half (rad) is needed with a lean_weight: {e}"))?;
		Ok(Some(LeanTerm { weight, curve }))
	}

	/// The lean error (rad) of the TRUE state after a step.
	pub(crate) fn measure(&self, sim: &AttitudeSim) -> f32
	{
		let need = sim.reference().map_or([0.0, 0.0, 1.0], |(tab, k)| {
			let r = tab.row(k.min(tab.len() - 1));
			path_axis([r[2], r[3]], [r[4], r[5]], sim.rotor_drag_rs(), sim.gravity_rs())
		});
		lean_error(sim.quaternion(), need)
	}
}

/// The thrust axis (world, unit) a path with horizontal speed `v` and acceleration `a` needs.
pub(crate) fn path_axis(v: [f32; 2], a: [f32; 2], drag: f32, gravity: f32) -> [f32; 3]
{
	let (x, y) = (a[0] + drag * v[0], a[1] + drag * v[1]);
	let n = (x * x + y * y + gravity * gravity).sqrt();
	[x / n, y / n, gravity / n]
}

/// The angle (rad) between the thrust axis of attitude `q` (w, x, y, z; body to world) and the unit axis `need`; exact near 0.
pub(crate) fn lean_error(q: [f32; 4], need: [f32; 3]) -> f32
{
	let [w, x, y, z] = q;
	let up = [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)];
	let c = [up[1] * need[2] - up[2] * need[1], up[2] * need[0] - up[0] * need[2], up[0] * need[1] - up[1] * need[0]];
	(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().atan2(up[0] * need[0] + up[1] * need[1] + up[2] * need[2])
}
