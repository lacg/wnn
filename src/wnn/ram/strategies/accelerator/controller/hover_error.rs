//! CTRL-215 (docs/ctrl215_classical_thrust_error.md): a wrong hover thrust guess for the classical rivals, the one R3-B carries.
//!
//! The learned controllers start every flight from `nominal hover command x (1 + c)`, c drawn per flight (Stage1Cfg::collective_frac), and add
//! their thrust increments to it (ctbr.rs `transport`). The rivals' scorer receives the same c and ignores it. OPT-IN
//! (score_classical_baseline(hover_thrust_error=True)): the hover command a rival ASSUMES is multiplied by the same (1 + c), wherever it is the
//! rival's thrust feed-forward, i.e. h·√(n/g), h = the command that carries g, n = the specific thrust it wants to feed forward (n = g at level).
//! Nothing else moves: the altitude loop's gain, its integral, the rate mixer's operating point and every attitude law keep the nominal plant.
//! The shift is added like R3-B's: the same amount on all four motors, after the mixer (RateStageFw::step's collective deviation).

/// One rival's assumed hover command and this flight's error on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HoverError
{
	/// The nominal hover command (pwm).
	hover_pwm: f64,
	/// This flight's c; the assumed command is hover_pwm·(1 + c).
	frac: f64,
}

impl HoverError
{
	pub(crate) fn new(hover_pwm: f64) -> HoverError
	{
		HoverError { hover_pwm, frac: 0.0 }
	}

	pub(crate) fn begin_episode(&mut self, frac: f32)
	{
		self.frac = frac as f64;
	}

	/// What the error adds to the collective deviation when the exact feed-forward is `ff` = h·(√(n/g) − 1): c·h·√(n/g). Exactly 0 at c = 0.
	pub(crate) fn shift(&self, ff: f64) -> f64
	{
		self.frac * (self.hover_pwm + ff)
	}
}
