//! `RewardWriteParams` — one reward-write iteration's substrate-neutral parameters, and the
//! per-(iteration, pair) seeds the rule derives from them (counter RNG: order-free).

use crate::counter_rng::draw_u64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RewardWriteParams
{
	pub iteration: u64,
	pub seed: u64,
	/// Antithetic twin pairs (2 episodes each).
	pub n_pairs: usize,
	/// Exploration ε of the stochastic read.
	pub eps: f32,
	pub gamma: f64,
	/// Hysteresis: a cell commits only where |tally| ≥ κ.
	pub kappa: i64,
	pub w_scale: f64,
	pub w_max: u32,
	/// D8 (pre-approved 12/12/2026): at most this fraction of the cells VISITED in the iteration may change.
	pub write_cap: f64,
	pub threads: usize,
}

impl RewardWriteParams
{
	/// counter_rng layer of the per-(iteration, pair) episode seeds. Substrates deriving other
	/// episode draws from the same layer must use a distinct `index` (the rule uses 0).
	pub const LAYER_EPISODE: u64 = 0x4943;
	/// counter_rng layer of the per-(iteration, pair, twin) exploration coin seeds.
	pub const LAYER_COIN: u64 = 0x434e;

	pub fn validate(&self) -> Result<(), String>
	{
		if self.n_pairs == 0 || self.n_pairs > 65_536 || self.threads == 0 || self.threads > 64
		{
			return Err(format!("reward writes: n_ics {} (1..=65536), threads {} (1..=64)", self.n_pairs, self.threads));
		}
		if !(self.gamma.is_finite() && (0.0..=1.0).contains(&self.gamma))
		{
			return Err(format!("reward writes: gamma {} must be in [0, 1]", self.gamma));
		}
		if self.kappa < 1 || self.w_max == 0 || !(self.w_scale.is_finite() && self.w_scale > 0.0)
		{
			return Err(format!("reward writes: kappa {} >= 1, w_max {} >= 1, w_scale {} > 0", self.kappa, self.w_max, self.w_scale));
		}
		if !(self.write_cap.is_finite() && self.write_cap > 0.0 && self.write_cap <= 1.0)
		{
			return Err(format!("reward writes: write_cap {} must be in (0, 1]", self.write_cap));
		}
		Ok(())
	}

	/// The episode draw seed of pair `i` (both twins).
	pub fn episode_seed(&self, i: usize) -> u64
	{
		draw_u64(self.seed, self.iteration, i as u64, Self::LAYER_EPISODE, 0, 0)
	}

	/// The exploration coin seed of pair `i`, twin `k`.
	pub fn coin_seed(&self, i: usize, k: usize) -> u64
	{
		draw_u64(self.seed, self.iteration, i as u64, Self::LAYER_COIN, k as u64, 0)
	}
}
