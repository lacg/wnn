//! CTRL-172 (ABI 109, report-only arm B): the stack's held CTBR setpoint [p, q, r (rad/s, BODY),
//! collective pwm] behind the SAME control latency the stack puts in front of the motor command
//! (AttitudeSim::delay_only: the output at step k is the input of step k − n; the first n outputs
//! repeat the episode's first input). Arm B hands it to a foreign body-rate loop instead of our
//! firmware rate loop. Measurement-side export: nothing here feeds back into a decision.

use std::collections::VecDeque;

/// Floats per world: [p_sp, q_sp, r_sp, collective pwm].
pub(crate) const SETPOINT_LEN: usize = 4;

#[derive(Clone, Debug, Default)]
pub(crate) struct SetpointDelay
{
	delay: usize,
	buf: VecDeque<[f64; SETPOINT_LEN]>,
	out: Option<[f64; SETPOINT_LEN]>,
}

impl SetpointDelay
{
	/// Episode start with a latency of `delay` physics steps.
	pub(crate) fn begin(&mut self, delay: usize)
	{
		self.delay = delay;
		self.buf.clear();
		self.out = None;
	}

	/// This step's setpoint in; the delayed one is then `current()`.
	pub(crate) fn push(&mut self, sp: [f64; SETPOINT_LEN])
	{
		self.buf.push_back(sp);
		if self.buf.len() > self.delay + 1
		{
			self.buf.pop_front();
		}
		self.out = self.buf.front().copied();
	}

	/// The delayed setpoint of the last push (NaN before the first push).
	pub(crate) fn current(&self) -> [f64; SETPOINT_LEN]
	{
		self.out.unwrap_or([f64::NAN; SETPOINT_LEN])
	}

	/// The CTBR held setpoint [collective deviation, p, q, r] + the collective anchor (pwm) →
	/// [p, q, r, anchor + deviation] (ctbr.rs: the inner stage flies hover + transport + deviation
	/// = anchor + deviation as a uniform pwm offset).
	pub(crate) fn from_held(held: [f64; 4], anchor: f64) -> [f64; SETPOINT_LEN]
	{
		[held[1], held[2], held[3], anchor + held[0]]
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn delay_matches_the_command_ring_semantics()
	{
		let mut d = SetpointDelay::default();
		d.begin(2);
		let outs: Vec<f64> = (0..6).map(|k| {
			d.push([k as f64; 4]);
			d.current()[0]
		}).collect();
		assert_eq!(outs, vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
		d.begin(0);
		d.push([7.0; 4]);
		assert_eq!(d.current(), [7.0; 4]);
	}

	#[test]
	fn from_held_puts_rates_first_and_adds_the_anchor()
	{
		assert_eq!(SetpointDelay::from_held([0.25, 1.0, 2.0, 3.0], 0.5), [1.0, 2.0, 3.0, 0.75]);
	}
}
