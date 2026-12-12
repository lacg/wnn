//! The reward-write iteration (arm R, A_R-P — Barto & Anandan 1985 — on RAM cells as stochastic
//! binary units), written ONCE for every substrate:
//!
//!   1. run `n_pairs` antithetic TWINS (same episode draw, different exploration coins) of the
//!      FROZEN memory through the substrate's [`RewardEnv`];
//!   2. per episode the discounted returns; per pair the twin advantages A = G − G(twin); the
//!      batch SD (zero SD ⇒ nothing to learn, the memory is unchanged);
//!   3. the ORDER-FREE tally (per-episode [`RewardTally`]s merged by integer addition);
//!   4. ONE commit into the [`CellStore`] under the hysteresis κ and the D8 write cap.
//!
//! The rule controls the order-independence (seeds from the counter RNG, integer tally, a commit
//! plan that is a pure function of the tally), so no adapter can break it.

use super::cell_store::CellStore;
use super::credit::{batch_sd, discounted_returns, twin_advantages};
use super::explore_read::ExploreRead;
use super::indexed_map::map_indexed;
use super::reward_commit::{commit_plan, write_cap_cells};
use super::reward_env::RewardEnv;
use super::reward_tally::RewardTally;
use super::reward_write_params::RewardWriteParams;
use super::reward_write_stats::RewardWriteStats;

/// One reward-write iteration: `env` runs the episodes on the frozen memory, `store` is written at
/// the commit.
pub fn reward_write_iteration(env: &impl RewardEnv, store: &mut impl CellStore, p: &RewardWriteParams) -> Result<RewardWriteStats, String>
{
	p.validate()?;
	let channel = env.explore_channel();
	// 1. The twins (episode j = pair j / 2, twin j % 2).
	let flights = map_indexed(p.threads, p.n_pairs * 2, |j| {
		let (i, k) = (j / 2, j % 2);
		env.rollout(p.episode_seed(i), ExploreRead { eps: p.eps, seed: p.coin_seed(i, k), channel })
	})?;
	// 2. Returns and twin advantages; the batch SD.
	let returns: Vec<Vec<f64>> = flights.iter().map(|(_, tr)| discounted_returns(&tr.rewards, p.gamma)).collect();
	let mut advs: Vec<Vec<f64>> = vec![Vec::new(); flights.len()];
	for i in 0..p.n_pairs
	{
		let (a, b) = twin_advantages(&returns[2 * i], &returns[2 * i + 1]);
		advs[2 * i] = a;
		advs[2 * i + 1] = b;
	}
	let sd = batch_sd(&advs);
	let count = flights.len() as f64;
	let mut stats = RewardWriteStats {
		mean_return: flights.iter().map(|(o, _)| o.ret).sum::<f64>() / count,
		mean_decisions: flights.iter().map(|(o, _)| o.decisions as f64).sum::<f64>() / count,
		lost_frac: flights.iter().filter(|(o, _)| o.lost).count() as f64 / count,
		adv_sd: sd,
		..RewardWriteStats::default()
	};
	if !(sd > 1e-12)
	{
		return Ok(stats); // zero advantage everywhere: nothing to learn, the memory is unchanged
	}
	// 3. Tally (per-episode tallies, merged by integer addition — order-independent).
	let parts = map_indexed(p.threads, flights.len(), |j| {
		let mut t = RewardTally::new();
		t.add(&flights[j].1.visits, &advs[j], sd, p.w_scale, p.w_max);
		t
	})?;
	let mut tally = RewardTally::new();
	for t in parts
	{
		tally.merge(t);
	}
	stats.keys = tally.len();
	// 4. Commit once, under the hysteresis κ and the D8 write cap.
	let plan = commit_plan(&tally, store, p.kappa, write_cap_cells(tally.len(), p.write_cap));
	plan.apply(store);
	stats.committed = plan.committed;
	stats.changed = plan.changes.len();
	stats.cap = plan.cap;
	stats.capped = plan.withheld;
	Ok(stats)
}
