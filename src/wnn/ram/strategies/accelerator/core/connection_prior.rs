//! Connectivity prior (flow param `ids_connectivity_prior`, worker ABI 35; Plane IDS-97).
//!
//! A weight per ENCODED input bit (IDS: Random-Forest impurity importance fitted on
//! the TRAIN partition, wnn/ids/connectivity_prior_fit.py). Every fresh input draw a
//! genome operator makes (a new neuron's bits, a widened neuron's added bits, a
//! connection mutation, a crossover refit / dedupe refill, the Python creators via
//! the pyapi bridge) picks bit `i` with probability w_i / sum(w), WITHOUT
//! duplicating a bit already wired into the same neuron (sequential sampling without
//! replacement — the distribution numpy's `choice(p=, replace=False)` uses, which is
//! what the IDS-97 fixed-genome probes measured).
//!
//! Off (`InputDraw.prior == None`) makes exactly the original `gen_range(0..total)`
//! calls, one per drawn bit, so every default-path RNG stream is bit-identical.

use rand::Rng;

/// Rejection tries before the exact (renormalised) draw over the non-excluded bits.
const REJECTION_TRIES: usize = 64;

/// Per-bit sampling weights as a cumulative table (draw = binary search).
#[derive(Clone, Debug)]
pub struct ConnectionPrior
{
	weights: Vec<f64>,
	cdf: Vec<f64>,
}

impl ConnectionPrior
{
	/// Refuses an empty table, a negative / non-finite weight, or an all-zero table.
	pub fn new(weights: Vec<f64>) -> Result<Self, String>
	{
		if weights.is_empty()
		{
			return Err("connection prior: empty weight table".into());
		}
		if let Some(i) = weights.iter().position(|w| !w.is_finite() || *w < 0.0)
		{
			return Err(format!("connection prior: weight {i} = {} (must be finite and >= 0)", weights[i]));
		}
		let mut acc = 0.0;
		let cdf: Vec<f64> = weights.iter().map(|w| { acc += w; acc }).collect();
		if acc <= 0.0
		{
			return Err("connection prior: every weight is zero".into());
		}
		Ok(ConnectionPrior { weights, cdf })
	}

	pub fn total_input_bits(&self) -> usize
	{
		self.weights.len()
	}

	pub fn weights(&self) -> &[f64]
	{
		&self.weights
	}

	fn total(&self) -> f64
	{
		self.cdf[self.cdf.len() - 1]
	}

	/// One bit, P(i) = w_i / sum(w). A zero-weight bit is never drawn.
	pub fn draw(&self, rng: &mut impl Rng) -> i64
	{
		let u = rng.gen::<f64>() * self.total();
		let i = self.cdf.partition_point(|&c| c <= u);
		i.min(self.cdf.len() - 1) as i64
	}

	/// One bit not in `exclude`, P(i) = w_i / sum over non-excluded w. Rejection is
	/// exact (each try is a draw from w; acceptance conditions on "not excluded"),
	/// and the fallback is the same conditional distribution computed directly. If
	/// every positive-weight bit is excluded a duplicate is allowed (as uniform does).
	pub fn draw_excluding(&self, exclude: &[i64], rng: &mut impl Rng) -> i64
	{
		for _ in 0..REJECTION_TRIES
		{
			let c = self.draw(rng);
			if !exclude.contains(&c)
			{
				return c;
			}
		}
		self.draw_exact_excluding(exclude, rng)
	}

	fn draw_exact_excluding(&self, exclude: &[i64], rng: &mut impl Rng) -> i64
	{
		let eligible = |i: usize| self.weights[i] > 0.0 && !exclude.contains(&(i as i64));
		let mass: f64 = (0..self.weights.len()).filter(|&i| eligible(i)).map(|i| self.weights[i]).sum();
		if mass <= 0.0
		{
			return self.draw(rng);
		}
		let mut u = rng.gen::<f64>() * mass;
		let mut last = 0;
		for i in (0..self.weights.len()).filter(|&i| eligible(i))
		{
			if u < self.weights[i]
			{
				return i as i64;
			}
			u -= self.weights[i];
			last = i;
		}
		last as i64
	}

	/// `width` distinct bits (sequential weighted sampling without replacement).
	pub fn draw_neuron(&self, width: usize, rng: &mut impl Rng) -> Vec<i64>
	{
		let mut out = Vec::with_capacity(width);
		for _ in 0..width
		{
			let c = self.draw_excluding(&out, rng);
			out.push(c);
		}
		out
	}
}

/// How a genome operator draws a fresh input bit: uniform over `total_input_bits`
/// (prior None — the original call, same RNG consumption) or from the prior.
#[derive(Clone, Copy)]
pub struct InputDraw<'a>
{
	pub total_input_bits: usize,
	pub prior: Option<&'a ConnectionPrior>,
}

impl<'a> InputDraw<'a>
{
	pub fn uniform(total_input_bits: usize) -> Self
	{
		InputDraw { total_input_bits, prior: None }
	}

	/// One more bit for a neuron that already holds `neuron`.
	pub fn one(&self, neuron: &[i64], rng: &mut impl Rng) -> i64
	{
		match self.prior
		{
			None => rng.gen_range(0..self.total_input_bits as i64),
			Some(p) => p.draw_excluding(neuron, rng),
		}
	}

	/// A fresh neuron's `width` bits.
	pub fn neuron(&self, width: usize, rng: &mut impl Rng) -> Vec<i64>
	{
		match self.prior
		{
			None => (0..width).map(|_| rng.gen_range(0..self.total_input_bits as i64)).collect(),
			Some(p) => p.draw_neuron(width, rng),
		}
	}

	/// A whole genome's connections, neuron by neuron (flat, `sum(bits_per_neuron)`).
	pub fn connections(&self, bits_per_neuron: &[usize], rng: &mut impl Rng) -> Vec<i64>
	{
		let mut out = Vec::with_capacity(bits_per_neuron.iter().sum());
		for &w in bits_per_neuron
		{
			out.extend(self.neuron(w, rng));
		}
		out
	}
}

#[cfg(test)]
#[path = "connection_prior_tests.rs"]
mod tests;
