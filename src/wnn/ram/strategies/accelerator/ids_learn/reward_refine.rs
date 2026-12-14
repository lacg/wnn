//! `IdsRewardRefine` — the IDS cost-aware reward-write refinement pass (WNN-15 b, flow params
//! `ids_rw_*`): after the supervised write of a genome on its TRAIN rows, `iterations` rounds
//! of the substrate-neutral reward-write rule (`ram_core::learn::reward_write_iteration`) over
//! those same rows. One row = one decision (γ = 0); the row's reward is −cost[true][predicted].

use ram_core::learn::{ExploreRead, RewardWriteParams};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

#[derive(Clone, Debug, PartialEq)]
pub struct IdsRewardRefine
{
	/// K × K row-major: cost[t × K + p] of predicting p on a row of true class t (K = classes;
	/// 2 for a single-cluster cache). The row's reward is −cost; the diagonal is usually 0.
	pub cost: Vec<f64>,
	/// Reward-write iterations (each = n_pairs twin episodes, then ONE commit).
	pub iterations: u32,
	/// Antithetic twin pairs per iteration.
	pub n_pairs: usize,
	/// Train rows per episode (drawn with replacement from the trainer's rows by the counter RNG).
	pub rows_per_episode: usize,
	/// Exploration ε of the stochastic read.
	pub eps: f32,
	/// Commit hysteresis κ (|tally| ≥ κ).
	pub kappa: i64,
	pub w_scale: f64,
	pub w_max: u32,
	/// D8: at most this fraction of the iteration's visited cells may change.
	pub write_cap: f64,
	pub seed: u64,
}

impl IdsRewardRefine
{
	/// Most rows one episode may read (an episode's trace holds rows × units addresses).
	pub const MAX_ROWS_PER_EPISODE: usize = 1 << 16;

	/// The pass on a cache of `num_classes` classes in `memory_mode`.
	pub fn validate(&self, num_classes: usize, memory_mode: u8) -> Result<(), String>
	{
		if memory_mode != QUAD_WEIGHTED && memory_mode != BINARY
		{
			return Err(format!(
				"ids_rw: reward writes run on QUAD_WEIGHTED (2) or BINARY (3) memory only (memory_mode {memory_mode})"
			));
		}
		if self.cost.len() != num_classes * num_classes
		{
			return Err(format!(
				"ids_rw_cost: {} entries, expected {num_classes} x {num_classes} = {} (row = true class, column = predicted)",
				self.cost.len(),
				num_classes * num_classes
			));
		}
		if self.cost.iter().any(|c| !c.is_finite() || *c < 0.0)
		{
			return Err("ids_rw_cost: every entry must be a finite cost >= 0".to_string());
		}
		if self.iterations == 0 || self.rows_per_episode == 0 || self.rows_per_episode > Self::MAX_ROWS_PER_EPISODE
		{
			return Err(format!(
				"ids_rw: iterations {} >= 1, rows per episode {} in 1..={}",
				self.iterations,
				self.rows_per_episode,
				Self::MAX_ROWS_PER_EPISODE
			));
		}
		ExploreRead { eps: self.eps, seed: 0, channel: 0 }.validate(memory_mode)?;
		self.params(0).validate()
	}

	/// The rule's parameters of iteration `iteration` (γ = 0: one decision per row; the rule's
	/// own pool is single-threaded, the env parallelises over rows).
	pub fn params(&self, iteration: u64) -> RewardWriteParams
	{
		RewardWriteParams {
			iteration,
			seed: self.seed,
			n_pairs: self.n_pairs,
			eps: self.eps,
			gamma: 0.0,
			kappa: self.kappa,
			w_scale: self.w_scale,
			w_max: self.w_max,
			write_cap: self.write_cap,
			threads: 1,
		}
	}

	/// The classes a cache with `num_clusters` genome clusters decides between.
	#[inline]
	pub fn classes_of(num_clusters: usize) -> usize
	{
		if num_clusters == 1 { 2 } else { num_clusters }
	}
}
