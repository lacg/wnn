//! CTRL-204 (docs/ctrl204_fair_pid_prereg.md): the classical rivals WITHOUT a planner, given what R3-B is given: a PID cascade
//! and a geometric controller, and the stock firmware position PID as the "what the drone ships with" row.
//!
//! OPT-IN: score_classical_baseline(fair_rival=FairRival.pid(..)). None (default) builds nothing and moves no bit
//! (fair_rival_tests.rs). This file is the typed configuration; the flight is fair_pilot.rs.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The horizontal law and the altitude-independent part both controllers share (fair_outer.rs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OuterGains
{
	/// Horizontal position loop: k_p = omega², k_d = 2·zeta·omega, k_i = ki_ratio·omega³.
	pub(crate) omega: f64,
	pub(crate) zeta: f64,
	pub(crate) ki_ratio: f64,
	/// How far ahead of the scored instant the path's a and v are read (s); at most the scorer's own lead (R3-B's 0.15 s).
	pub(crate) lead_s: f64,
	/// Share of the path's own tilt rate fed forward to the rate loop (0 = none, 1 = all of it).
	pub(crate) rate_ff: f64,
	/// The nominal rotor-drag constant in the feed-forward, as MPCOF has it.
	pub(crate) drag: bool,
	/// Physical ticks per outer decision (10 = 100 Hz: the firmware's POSITION_RATE and R3-B's decision rate).
	pub(crate) every: usize,
}

/// Factors on the firmware's own cascade gains (1 = as shipped).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CascadeGains
{
	pub(crate) att_kp: f64,
	pub(crate) att_ki: f64,
	pub(crate) yaw_kp: f64,
	pub(crate) rate: f64,
}

/// The geometric attitude law's gains (geometric_att.rs): omega (rad/s), zeta and the integral ratio of roll/pitch, omega of yaw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GeometricGains
{
	pub(crate) omega: f64,
	pub(crate) zeta: f64,
	pub(crate) ki_ratio: f64,
	pub(crate) yaw_omega: f64,
}

/// The attitude half of a rival.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum FairLaw
{
	/// Euler-angle PID -> rate PID (the firmware cascade).
	Pid(CascadeGains),
	/// Lee's moment law on SE(3), straight to the motors.
	GeometricMoment(GeometricGains),
	/// The same rotation error over the firmware rate PID: rate setpoint = -omega·e_R (+ integral).
	GeometricRate(GeometricGains, f64),
	/// position_controller_pid.c as shipped.
	Firmware,
}

#[pyclass(frozen)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FairRival
{
	pub(crate) outer: OuterGains,
	pub(crate) law: FairLaw,
}

impl FairRival
{
	/// CTRL-215: the thrust is a feed-forward from the assumed hover command (hover_error.rs). Not the moment law (its thrust is a force) nor the
	/// stock firmware (its own thrust base).
	pub(crate) fn assumes_hover_command(&self) -> bool
	{
		matches!(self.law, FairLaw::Pid(_) | FairLaw::GeometricRate(..))
	}
}

fn non_negative(name: &str, v: f64) -> PyResult<f64>
{
	if v.is_finite() && v >= 0.0 { Ok(v) } else { Err(PyValueError::new_err(format!("FairRival: {name} must be finite and >= 0, got {v}"))) }
}

fn positive(name: &str, v: f64) -> PyResult<f64>
{
	if v.is_finite() && v > 0.0 { Ok(v) } else { Err(PyValueError::new_err(format!("FairRival: {name} must be finite and > 0, got {v}"))) }
}

impl OuterGains
{
	fn checked(self) -> PyResult<OuterGains>
	{
		positive("xy_omega", self.omega)?;
		positive("xy_zeta", self.zeta)?;
		non_negative("xy_ki", self.ki_ratio)?;
		non_negative("lead_s", self.lead_s)?;
		non_negative("rate_ff", self.rate_ff)?;
		if self.every == 0
		{
			return Err(PyValueError::new_err("FairRival: outer_every must be >= 1"));
		}
		Ok(self)
	}
}

impl GeometricGains
{
	fn checked(self) -> PyResult<GeometricGains>
	{
		positive("att_omega", self.omega)?;
		positive("att_zeta", self.zeta)?;
		non_negative("att_ki", self.ki_ratio)?;
		positive("yaw_omega", self.yaw_omega)?;
		Ok(self)
	}
}

#[pymethods]
impl FairRival
{
	/// The PID cascade; att_kp .. rate_gain are factors on the firmware's gains.
	#[staticmethod]
	#[pyo3(signature = (*, xy_omega, xy_zeta, xy_ki, lead_s, rate_ff, att_kp, att_ki, yaw_kp, rate_gain, drag, outer_every))]
	#[allow(clippy::too_many_arguments)]
	fn pid(xy_omega: f64, xy_zeta: f64, xy_ki: f64, lead_s: f64, rate_ff: f64, att_kp: f64, att_ki: f64, yaw_kp: f64, rate_gain: f64, drag: bool, outer_every: usize) -> PyResult<FairRival>
	{
		let outer = OuterGains { omega: xy_omega, zeta: xy_zeta, ki_ratio: xy_ki, lead_s, rate_ff, drag, every: outer_every }.checked()?;
		let c = CascadeGains { att_kp: positive("att_kp", att_kp)?, att_ki: non_negative("att_ki", att_ki)?, yaw_kp: positive("yaw_kp", yaw_kp)?, rate: positive("rate_gain", rate_gain)? };
		Ok(FairRival { outer, law: FairLaw::Pid(c) })
	}

	/// The geometric controller. rate_gain = 0: the moment law straight to the motors; > 0: over the firmware rate PID, its gains times this.
	#[staticmethod]
	#[pyo3(signature = (*, xy_omega, xy_zeta, xy_ki, lead_s, rate_ff, att_omega, att_zeta, att_ki, yaw_omega, rate_gain, drag, outer_every))]
	#[allow(clippy::too_many_arguments)]
	fn geometric(xy_omega: f64, xy_zeta: f64, xy_ki: f64, lead_s: f64, rate_ff: f64, att_omega: f64, att_zeta: f64, att_ki: f64, yaw_omega: f64, rate_gain: f64, drag: bool, outer_every: usize) -> PyResult<FairRival>
	{
		let outer = OuterGains { omega: xy_omega, zeta: xy_zeta, ki_ratio: xy_ki, lead_s, rate_ff, drag, every: outer_every }.checked()?;
		let g = GeometricGains { omega: att_omega, zeta: att_zeta, ki_ratio: att_ki, yaw_omega }.checked()?;
		let law = if non_negative("rate_gain", rate_gain)? > 0.0 { FairLaw::GeometricRate(g, rate_gain) } else { FairLaw::GeometricMoment(g) };
		Ok(FairRival { outer, law })
	}

	/// The stock Crazyflie position PID, nothing chosen here.
	#[staticmethod]
	fn firmware() -> FairRival
	{
		FairRival { outer: OuterGains { omega: 1.0, zeta: 1.0, ki_ratio: 0.0, lead_s: 0.0, rate_ff: 0.0, drag: false, every: 10 }, law: FairLaw::Firmware }
	}

	fn __repr__(&self) -> String
	{
		format!("{self:?}")
	}
}
