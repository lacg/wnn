//! `VariationKey` — the counter-RNG coordinates of one genome's variation in one generation:
//! (seed, generation, genome). Every draw arm G makes is `counter_rng(seed, generation, genome,
//! layer, index, sub)` with one of the layers below, so a result is a pure function of the key and
//! the cell — the thread count and the evaluation order cannot move it.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariationKey
{
	pub seed: u64,
	pub generation: u64,
	pub genome: u64,
}

impl VariationKey
{
	/// Which cells a visit-weighted mutation picks (index = the pick).
	pub const LAYER_PICK: u64 = 0x4701;
	/// A QUAD mutation's direction (index = the cell).
	pub const LAYER_DIRECTION: u64 = 0x4702;
	/// Uniform crossover's per-cell coin (index = the cell).
	pub const LAYER_CROSS: u64 = 0x4703;
	/// Parent selection (index = the tournament draw).
	pub const LAYER_SELECT: u64 = 0x4704;
	/// Whether an offspring is a crossover child (index 0).
	pub const LAYER_CROSS_GATE: u64 = 0x4705;
	/// Random cell values (index = the cell).
	pub const LAYER_RANDOM: u64 = 0x4706;

	pub fn new(seed: u64, generation: u64, genome: u64) -> VariationKey
	{
		VariationKey { seed, generation, genome }
	}

	#[inline]
	pub fn uniform(&self, layer: u64, index: u64) -> f64
	{
		crate::counter_rng::uniform(self.seed, self.generation, self.genome, layer, index, 0)
	}

	#[inline]
	pub fn below(&self, n: u64, layer: u64, index: u64) -> u64
	{
		crate::counter_rng::below(n, self.seed, self.generation, self.genome, layer, index, 0)
	}
}
