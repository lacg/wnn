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
use super::indexed_map::map_indexed;
use super::reward_commit::{commit_plan, write_cap_cells};
use super::reward_env::RewardEnv;
use super::reward_tally::RewardTally;
use super::reward_write_params::RewardWriteParams;
use super::reward_write_stats::RewardWriteStats;
use super::twin_batch::TwinBatch;

/// One reward-write iteration: `env` runs the episodes on the frozen memory, `store` is written at
/// the commit.
pub fn reward_write_iteration(env: &impl RewardEnv, store: &mut impl CellStore, p: &RewardWriteParams) -> Result<RewardWriteStats, String>
{
	p.validate()?;
	// 1–2. The twins (episode j = pair j / 2, twin j % 2), their returns, advantages and batch SD.
	let batch = TwinBatch::fly(env, p)?;
	let mut stats = batch.stats();
	if batch.is_flat()
	{
		return Ok(stats); // zero advantage everywhere: nothing to learn, the memory is unchanged
	}
	let (flights, advs, sd) = (&batch.flights, &batch.advs, batch.sd);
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
