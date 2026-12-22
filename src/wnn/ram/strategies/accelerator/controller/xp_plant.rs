//! CTRL-175 (ABI 116): the external plant of ONE cross-simulator episode on the CPU — the twin of the kernel's
//! FC_XPLANT block. Home = OUR HomePlantBatch (one world, the CTRL-172 home gate's plant), else Crazyflow.

use std::sync::Arc;

use crate::cf_episode::CfEpisode;
use crate::cf_nominal::CfNominal;
use crate::cf_plant::CfPlant;
use crate::cf_rate_loop::CfRateLoop;
use crate::controller::TRUTH_LEN;
use crate::flight_stack_shared::StackShared;
use crate::flight_world::StackWorld;
use crate::home_plant_batch::HomePlantBatch;
use crate::xplant_kind::XPlantKind;

pub(crate) enum XpPlant
{
	Home(HomePlantBatch),
	Rotor(CfPlant),
	Rate(CfPlant, CfRateLoop),
}

impl XpPlant
{
	/// Armed on the world's current episode. `nominal` = (mass kg, motor lag s) our draws are relative to.
	pub(crate) fn arm(kind: XPlantKind, shared: &Arc<StackShared>, world: &StackWorld, ep: usize, nominal: (f64, f64)) -> Result<Self, String>
	{
		if let XPlantKind::Home(r) = kind
		{
			let mut p = HomePlantBatch::new(shared.clone(), &[ep]);
			r.map_or(Ok(()), |r| p.rescale_core(&r))?;
			return Ok(Self::Home(p));
		}
		let cf = CfPlant::new(CfNominal::for_sim(&shared.sim), CfEpisode::from_row(&world.episode_plant(), nominal.0, nominal.1), &world.truth())?;
		Ok(match kind
		{
			XPlantKind::Rotor => Self::Rotor(cf),
			k => Self::Rate(cf, CfRateLoop::new(k == XPlantKind::RateShipped)),
		})
	}

	pub(crate) fn truth(&self) -> [f32; TRUTH_LEN]
	{
		match self
		{
			Self::Home(p) =>
			{
				let v = p.truth_core();
				std::array::from_fn(|i| v[i])
			}
			Self::Rotor(p) | Self::Rate(p, _) => p.truth(),
		}
	}

	/// One physical step under the world's last act (`pwm` = its motor command after the latency).
	pub(crate) fn step(&mut self, world: &StackWorld, pwm: [f32; 4]) -> Result<(), String>
	{
		match self
		{
			Self::Home(p) => p.step_core(&pwm),
			Self::Rotor(p) =>
			{
				p.step_rotor(pwm, world.disturbance_torque_body());
				Ok(())
			}
			Self::Rate(p, inner) =>
			{
				let sp = world.setpoint().map(|v| v as f32);
				if !sp.iter().all(|v| v.is_finite())
				{
					return Err("cross flight: a body-rate plant needs a finite rate setpoint (a CTBR controller)".into());
				}
				p.step_rate(inner, sp, world.disturbance_torque_body());
				Ok(())
			}
		}
	}
}
