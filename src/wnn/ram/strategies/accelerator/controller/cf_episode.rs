//! CTRL-175 (ABI 116): one episode's Crazyflow parameters — OUR drawn plant (AttitudeSim::episode_plant_row,
//! flight_stack_shared.rs EPISODE_PLANT layout) applied RELATIVE to their nominal, exactly as
//! crazyflow_plant.py `_params` does it (f64, then f32): mass × m/m_nom, J × inertia / torque scale,
//! the thrust and torque curves × the motor's wear, the rotor rates × T_nom / T, the idle floor.

use crate::cf_nominal::{J, MASS, ROTOR_DYN, RPM2THRUST, RPM2TORQUE};
use crate::flight_stack_shared::EPISODE_PLANT_LEN;

/// Floats of `CfEpisode::flat` (shaders/crazyflow.metal CFE_*).
pub(crate) const CF_EPISODE_LEN: usize = 36;

#[derive(Clone, Copy, Debug)]
pub(crate) struct CfEpisode
{
	pub(crate) mass: f32,
	pub(crate) j: [f32; 3],
	pub(crate) j_inv: [f32; 3],
	/// Per motor [k0, k1, k2].
	pub(crate) thrust: [[f32; 3]; 4],
	pub(crate) torque: [[f32; 3]; 4],
	pub(crate) rotor_dyn: [f32; 4],
	pub(crate) pwm_min: f32,
}

/// T_nom / T; 1 when either lag is off (crazyflow_plant.py lag_ratios).
fn rate_ratio(t: f64, nominal: f64) -> f64
{
	if t > 0.0 && nominal > 0.0 { nominal / t } else { 1.0 }
}

fn worn(curve: [f32; 3], asym: &[f64]) -> [[f32; 3]; 4]
{
	std::array::from_fn(|m| curve.map(|k| (k as f64 * asym[m]) as f32))
}

impl CfEpisode
{
	/// `nominal_mass` / `nominal_lag_s`: the airframe's nominal mass and the call's nominal motor lag, what
	/// the row's draws are relative to.
	pub(crate) fn from_row(row: &[f64; EPISODE_PLANT_LEN], nominal_mass: f64, nominal_lag_s: f64) -> Self
	{
		let j: [f64; 3] = std::array::from_fn(|a| J[a] as f64 * row[1 + a] / row[12 + a]);
		let up = rate_ratio(row[4], nominal_lag_s);
		let down = rate_ratio(if row[5] > 0.0 { row[5] } else { row[4] }, nominal_lag_s);
		let rate = [up, up, down, down];
		CfEpisode {
			mass: (MASS as f64 * row[0] / nominal_mass) as f32,
			j: j.map(|v| v as f32),
			j_inv: j.map(|v| (1.0 / v) as f32),
			thrust: worn(RPM2THRUST, &row[7..11]),
			torque: worn(RPM2TORQUE, &row[7..11]),
			rotor_dyn: std::array::from_fn(|k| (ROTOR_DYN[k] as f64 * rate[k]) as f32),
			pwm_min: row[6] as f32,
		}
	}

	/// The kernel's record.
	pub(crate) fn flat(&self) -> Vec<f32>
	{
		let mut v = vec![self.mass];
		v.extend(self.j);
		v.extend(self.j_inv);
		v.extend(self.thrust.iter().flatten());
		v.extend(self.torque.iter().flatten());
		v.extend(self.rotor_dyn);
		v.push(self.pwm_min);
		debug_assert_eq!(v.len(), CF_EPISODE_LEN);
		v
	}
}
