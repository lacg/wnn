//! [`Draw`] over the counter RNG (the controller's coordinate contract, `counter_rng`).
//!
//! Every draw is a pure function of (seed, generation, genome, layer, index, sub). `seek_neuron(n)`
//! sets `index = index_base + n` and restarts `sub`, so neuron n's draws are identical whatever
//! order (or thread) the neurons are visited in. The index base keeps FSN draws disjoint from the
//! other operators sharing the same genome coordinates (design: 0x5000, RF uses 0x4000).

use super::draw::Draw;
use crate::counter_rng;

#[derive(Clone, Copy, Debug)]
pub struct CounterDraw
{
	seed: u64,
	generation: u64,
	genome: u64,
	layer: u64,
	index_base: u64,
	index: u64,
	sub: u64,
}

impl CounterDraw
{
	pub fn new(seed: u64, generation: u64, genome: u64, layer: u64, index_base: u64) -> Self
	{
		Self { seed, generation, genome, layer, index_base, index: index_base, sub: 0 }
	}
}

impl Draw for CounterDraw
{
	fn below(&mut self, n: usize) -> usize
	{
		let v = counter_rng::below(n as u64, self.seed, self.generation, self.genome, self.layer, self.index, self.sub);
		self.sub = self.sub.wrapping_add(1);
		v as usize
	}

	fn seek_neuron(&mut self, neuron: usize)
	{
		self.index = self.index_base.wrapping_add(neuron as u64);
		self.sub = 0;
	}
}
