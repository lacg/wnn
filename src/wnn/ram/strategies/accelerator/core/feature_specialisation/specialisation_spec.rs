//! The typed FSN knobs (Python twin: a frozen dataclass).

use crate::neuron_memory::WIDE_ADDRESS_THRESHOLD;

use super::spill_policy::SpillPolicy;

/// Which thermometer levels a quantum takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelSpread
{
	/// Evenly spaced levels with a random phase: the most resolution per bit (default).
	Stratified,
	/// A uniform subset of the levels.
	Random,
}

#[derive(Clone, Copy, Debug)]
pub struct SpecialisationSpec
{
	/// The width FLOOR every neuron grows to. The controller default is the configured width
	/// (`--grid-bits`), but it is its own knob, so a narrower floor (e.g. 12 under a 24-bit grid)
	/// is expressible; the only coupling is that one growth step from below it fits `max_bits`.
	pub min_bits: u16,
	/// Hard cap (the controller ships <= 32 for its uint32 MCU keys; ram_core allows the raw
	/// 64-bit address regime).
	pub max_bits: u16,
	/// Probability that a FRESH neuron is drawn a specialist (sampled, never enforced).
	pub specialist_fraction: f32,
	/// A specialist only adds units with C >= floor (else the best available).
	pub corr_floor: f32,
	pub level_spread: LevelSpread,
	/// A specialist's fallback when no correlated unit is left (default: the P1 Spill rule).
	pub spill_policy: SpillPolicy,
}

impl SpecialisationSpec
{
	/// Refuses knobs that cannot hold. `max_step` is the map's largest growth step (a quantum, or a
	/// co-occur group's quanta): from any width below `min_bits` one more step must fit `max_bits`.
	pub fn validate(&self, max_step: usize) -> Result<(), String>
	{
		let (min, max) = (self.min_bits as usize, self.max_bits as usize);
		if min == 0 || max > WIDE_ADDRESS_THRESHOLD
		{
			return Err(format!("fsn spec: need 1 <= min_bits and max_bits <= {WIDE_ADDRESS_THRESHOLD} (got {min}, {max})"));
		}
		if max + 1 < min + max_step
		{
			return Err(format!("fsn spec: max_bits {max} < min_bits {min} + max step {max_step} - 1"));
		}
		let unit = 0.0..=1.0;
		if !unit.contains(&self.specialist_fraction) || !unit.contains(&self.corr_floor)
		{
			return Err("fsn spec: specialist_fraction and corr_floor must be in [0, 1]".into());
		}
		Ok(())
	}
}
