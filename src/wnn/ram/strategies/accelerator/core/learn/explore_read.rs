//! `ExploreRead` — the reward-write rule's STOCHASTIC read of a cell: per (row, unit) a
//! counter-RNG coin u = uniform(seed, row, 0, channel, unit, 0) (`channel` = the substrate's
//! counter_rng layer for this coin, e.g. the controller's DIST_CH_RW_EXPLORE = 13).
//!
//!   * QUAD family: fire iff u < clamp(weight(cell), ε, 1 − ε) — the 2-bit pRAM read with an
//!     ε-floor so saturated cells keep exploring;
//!   * BINARY:      fire iff fire_bit(cell) XOR (u < ε) — the ε-flip on read.
//!
//! ε = 0 on BINARY is the greedy read bit for bit. Moved verbatim from the controller's
//! `ExploreDecode` (WNN-15 a1). A GPU twin belongs in core/shaders/common.metal when a Metal
//! rollout needs it (never a per-shader copy).

use crate::cell_mode::CellMode;
use crate::counter_rng::uniform;
use crate::neuron_memory::{cell_to_weight, BINARY, PLN_U_EXPECTED, QUAD_WEIGHTED};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExploreRead
{
	pub eps: f32,
	pub seed: u64,
	pub channel: u64,
}

impl ExploreRead
{
	/// The read's substrate: QUAD_WEIGHTED or BINARY, ε ∈ [0, 0.5].
	pub fn validate(&self, mode: u8) -> Result<(), String>
	{
		if mode != QUAD_WEIGHTED && mode != BINARY
		{
			return Err(format!("explore decode: memory_mode {mode} — CTRL-147 arm R is QUAD_WEIGHTED (2) or BINARY (3)"));
		}
		if !(self.eps.is_finite() && (0.0..=0.5).contains(&self.eps))
		{
			return Err(format!("explore decode: eps {} must be in [0, 0.5]", self.eps));
		}
		Ok(())
	}

	#[inline]
	fn coin(&self, row: u32, unit: usize) -> f32
	{
		uniform(self.seed, row as u64, 0, self.channel, unit as u64, 0) as f32
	}

	/// P(fire) of a cell under this read — what [`Self::fired`] fires with (up to the coin's f32
	/// resolution): QUAD clamp(weight, ε, 1 − ε); BINARY 1 − ε on a firing cell, else ε. R2's
	/// centred eligibility (fired − P(fire)) subtracts it (centered_eligibility.rs).
	#[inline]
	pub fn fire_prob(&self, cell: u8, mode: u8) -> f32
	{
		let cm = CellMode::of(mode);
		if cm.is_quad_family()
		{
			cell_to_weight(cell as i64, mode, PLN_U_EXPECTED).clamp(self.eps, 1.0 - self.eps)
		}
		else if cm.fire_bit(cell)
		{
			1.0 - self.eps
		}
		else
		{
			self.eps
		}
	}

	/// Whether `unit` (cell value `cell`, memory mode `mode`) fires at coin row `row`.
	#[inline]
	pub fn fired(&self, cell: u8, mode: u8, row: u32, unit: usize) -> bool
	{
		let u = self.coin(row, unit);
		let cm = CellMode::of(mode);
		if cm.is_quad_family()
		{
			u < cell_to_weight(cell as i64, mode, PLN_U_EXPECTED).clamp(self.eps, 1.0 - self.eps)
		}
		else
		{
			cm.fire_bit(cell) ^ (u < self.eps)
		}
	}
}
