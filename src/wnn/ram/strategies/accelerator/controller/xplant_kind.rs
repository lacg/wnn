//! CTRL-175 (ABI 116): which plant a cross-simulator flight stack flies on — one enum for the CPU twin
//! (xp_plant.rs) and the kernel (`FC_XPLANT(20)` in controller_rollout.metal takes `code()`). The Python names
//! are the specs' `plant:` kinds (control_bench/crossflow/score.py).

use crate::plant_rescale::PlantRescale;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum XPlantKind
{
	/// OUR plant (`home`), times the H2 factors when given (`home_h2`).
	Home(Option<PlantRescale>),
	/// Crazyflow under our motor commands (`crazyflow`, arm A).
	Rotor,
	/// Crazyflow behind its Mellinger body-rate loop, attitude terms off (`crazyflow_rate`, arm B).
	Rate,
	/// The same loop as shipped (`crazyflow_rate_shipped`).
	RateShipped,
}

impl XPlantKind
{
	pub(crate) fn parse(name: &str, rescale: Option<PlantRescale>) -> Result<Self, String>
	{
		match (name, rescale)
		{
			("home", None) => Ok(Self::Home(None)),
			("home_h2", Some(r)) => r.validate().map(|()| Self::Home(Some(r))),
			("crazyflow", None) => Ok(Self::Rotor),
			("crazyflow_rate", None) => Ok(Self::Rate),
			("crazyflow_rate_shipped", None) => Ok(Self::RateShipped),
			_ => Err(format!("CrossFlight: plant {name:?} with rescale = {} (home | home_h2 + rescale | crazyflow | crazyflow_rate | crazyflow_rate_shipped)", rescale.is_some())),
		}
	}

	/// The kernel's FC_XPLANT value (0 = no cross-simulator plant).
	pub(crate) fn code(self) -> u32
	{
		match self
		{
			Self::Home(_) => 1,
			Self::Rotor => 2,
			Self::Rate => 3,
			Self::RateShipped => 4,
		}
	}

	/// The plant takes the held rate setpoint instead of the motor command (arm B).
	pub(crate) fn takes_setpoint(self) -> bool
	{
		matches!(self, Self::Rate | Self::RateShipped)
	}
}
