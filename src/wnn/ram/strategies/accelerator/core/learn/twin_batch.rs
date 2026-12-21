//! `TwinBatch` — the evidence-gathering half of a reward-write iteration, shared by arm R
//! (`reward_write_iteration`, per-iteration tally) and arm R2 (`evidence_write_iteration`,
//! persistent ledger): `n_pairs` antithetic TWINS of the FROZEN memory (same episode draw,
//! different exploration coins), per episode the discounted returns, per pair the twin advantages
//! A = G − G(twin), and the batch SD that normalises them.

use super::credit::{batch_sd, discounted_returns, twin_advantages};
use super::episode_outcome::EpisodeOutcome;
use super::explore_read::ExploreRead;
use super::indexed_map::map_indexed;
use super::reward_env::RewardEnv;
use super::reward_trace::RewardTrace;
use super::reward_write_params::RewardWriteParams;
use super::reward_write_stats::RewardWriteStats;

pub struct TwinBatch
{
	/// Episode j = pair j / 2, twin j % 2.
	pub flights: Vec<(EpisodeOutcome, RewardTrace)>,
	/// Per episode, per row: the twin advantage.
	pub advs: Vec<Vec<f64>>,
	/// The population SD of every advantage of the batch.
	pub sd: f64,
}

impl TwinBatch
{
	/// Fly the iteration's twins through `env` (arms R / R2: independent exploration coins per twin)
	/// and credit them.
	pub fn fly(env: &impl RewardEnv, p: &RewardWriteParams) -> Result<TwinBatch, String>
	{
		let channel = env.explore_channel();
		Self::fly_with(p, |i, k| env.rollout(p.episode_seed(i), ExploreRead { eps: p.eps, seed: p.coin_seed(i, k), channel }))
	}

	/// Fly the iteration's twins with `rollout(pair, twin)` (episode j = pair j / 2, twin j % 2; the
	/// caller derives the seeds from `p`) and credit them — THE crediting of every twin rule
	/// (R, R2, and CTRL-170 R3's antithetic perturbation twins).
	pub fn fly_with(p: &RewardWriteParams, rollout: impl Fn(usize, usize) -> (EpisodeOutcome, RewardTrace) + Sync + Send) -> Result<TwinBatch, String>
	{
		let flights = map_indexed(p.threads, p.n_pairs * 2, |j| rollout(j / 2, j % 2))?;
		let returns: Vec<Vec<f64>> = flights.iter().map(|(_, tr)| discounted_returns(&tr.rewards, p.gamma)).collect();
		let mut advs: Vec<Vec<f64>> = vec![Vec::new(); flights.len()];
		for i in 0..p.n_pairs
		{
			let (a, b) = twin_advantages(&returns[2 * i], &returns[2 * i + 1]);
			advs[2 * i] = a;
			advs[2 * i + 1] = b;
		}
		let sd = batch_sd(&advs);
		Ok(TwinBatch { flights, advs, sd })
	}

	/// The batch's flight statistics (the commit fields left at 0).
	pub fn stats(&self) -> RewardWriteStats
	{
		let count = self.flights.len() as f64;
		RewardWriteStats {
			mean_return: self.flights.iter().map(|(o, _)| o.ret).sum::<f64>() / count,
			mean_decisions: self.flights.iter().map(|(o, _)| o.decisions as f64).sum::<f64>() / count,
			lost_frac: self.flights.iter().filter(|(o, _)| o.lost).count() as f64 / count,
			adv_sd: self.sd,
			..RewardWriteStats::default()
		}
	}

	/// Zero SD: every advantage equal, nothing to learn (the memory stays unchanged).
	#[inline]
	pub fn is_flat(&self) -> bool
	{
		!(self.sd > 1e-12)
	}
}
