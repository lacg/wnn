//! The one random-draw contract the sampler and the projection are written against.
//!
//! The two substrates draw differently: IDS threads an `impl Rng` stream ([`super::RngDraw`]); the
//! controller uses order-free counter coordinates ([`super::CounterDraw`]). Everything above this
//! trait is written once.

/// 2^53: the f64 mantissa grid used for every continuous draw.
const UNIT_GRID: usize = 1 << 53;

pub trait Draw
{
	/// Uniform integer in [0, n); 0 when n == 0.
	fn below(&mut self, n: usize) -> usize;

	/// Re-key the draws for neuron `neuron`. A counter draw jumps to that neuron's coordinates so a
	/// neuron's draws never depend on how many its predecessors consumed; a stream draw ignores it.
	fn seek_neuron(&mut self, _neuron: usize) {}

	/// Uniform f64 in [0, 1) on the 2^-53 grid.
	fn uniform(&mut self) -> f64
	{
		self.below(UNIT_GRID) as f64 / UNIT_GRID as f64
	}

	/// True with probability `p` (one draw, also for p = 0 or 1, so the draw count is fixed).
	fn bernoulli(&mut self, p: f64) -> bool
	{
		self.uniform() < p
	}

	/// An index of `weights` drawn with probability proportional to its weight; a uniform index
	/// when every weight is zero; None when `weights` is empty.
	fn pick_weighted(&mut self, weights: &[f64]) -> Option<usize>
	{
		if weights.is_empty()
		{
			return None;
		}
		let total: f64 = weights.iter().sum();
		if total <= 0.0
		{
			return Some(self.below(weights.len()));
		}
		Some(ticket_index(weights, self.uniform() * total))
	}
}

/// The index whose cumulative weight first exceeds `ticket` (the last positive one on round-off).
fn ticket_index(weights: &[f64], mut ticket: f64) -> usize
{
	let last_positive = weights.iter().rposition(|&w| w > 0.0).unwrap_or(0);
	for (i, &w) in weights.iter().enumerate()
	{
		if w > 0.0 && ticket < w
		{
			return i;
		}
		ticket -= w;
	}
	last_positive
}
