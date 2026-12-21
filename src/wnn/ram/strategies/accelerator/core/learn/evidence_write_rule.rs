//! The R2 iteration — evidence-ACCUMULATING reward writes (CTRL-147 arm R2,
//! docs/ctrl147_r2_prereg.md), written ONCE for every substrate:
//!
//!   1. the twins, returns, advantages and batch SD exactly as arm R ([`TwinBatch`]);
//!   2. per episode the raw evidence (F, W) per visited cell ([`EpisodeEvidence`], R's vote weight);
//!   3. merged with each cell's fire probability under the FROZEN memory into the CENTRED evidence
//!      x = D·F − p_D·W per pair half ([`IterationEvidence`]);
//!   4. folded into the run-long [`EvidenceLedger`] (no decay; a cell's commit accumulator resets only
//!      when a commit changes it);
//!   5. ONE commit: |z| = |S| / √Q ≥ z_commit with n ≥ min_iters, under the D8 cap ranked by |z|.
//!
//! κ of `RewardWriteParams` is not read. Integer evidence + counter-RNG seeds + a commit plan that is
//! a pure function of the ledger: the thread count and the episode order cannot move the result.

use super::cell_store::CellStore;
use super::episode_evidence::EpisodeEvidence;
use super::evidence_commit::evidence_commit_plan;
use super::evidence_ledger::EvidenceLedger;
use super::evidence_params::EvidenceParams;
use super::evidence_stats::EvidenceStats;
use super::explore_read::ExploreRead;
use super::indexed_map::map_indexed;
use super::iteration_evidence::IterationEvidence;
use super::reward_commit::write_cap_cells;
use super::reward_env::RewardEnv;
use super::reward_write_params::RewardWriteParams;
use super::reward_write_stats::RewardWriteStats;
use super::twin_batch::TwinBatch;

/// One R2 iteration: `env` runs the episodes on the frozen memory, `ledger` carries the evidence
/// across iterations, `store` is written at the commit.
pub fn evidence_write_iteration(env: &impl RewardEnv, store: &mut impl CellStore, p: &RewardWriteParams, e: &EvidenceParams, ledger: &mut EvidenceLedger) -> Result<(RewardWriteStats, EvidenceStats), String>
{
	p.validate()?;
	e.validate()?;
	let batch = TwinBatch::fly(env, p)?;
	let read = ExploreRead { eps: p.eps, seed: 0, channel: env.explore_channel() };
	commit_iteration(&batch, store, p, e, ledger, |b, s| {
		let episodes = map_indexed(p.threads, b.flights.len(), |j| EpisodeEvidence::from_visits(&b.flights[j].1.visits, &b.advs[j], b.sd, p.w_scale, p.w_max))?;
		Ok(IterationEvidence::merge(&episodes, s, &read))
	})
}

/// Steps 4-5 of every evidence rule (R2, CTRL-170 R3), written ONCE: `evidence` turns the credited
/// twins into the iteration's centred evidence (reading the FROZEN `store`); fold it into `ledger`;
/// ONE commit under the D8 cap ranked by |z|. A flat batch (zero SD) adds nothing and writes nothing.
pub(super) fn commit_iteration<S: CellStore>(
	batch: &TwinBatch,
	store: &mut S,
	p: &RewardWriteParams,
	e: &EvidenceParams,
	ledger: &mut EvidenceLedger,
	evidence: impl FnOnce(&TwinBatch, &S) -> Result<IterationEvidence, String>,
) -> Result<(RewardWriteStats, EvidenceStats), String>
{
	let mut stats = batch.stats();
	let mut ev = EvidenceStats { ledger_cells: ledger.len(), ..EvidenceStats::default() };
	if batch.is_flat()
	{
		ev.split_half = e.diag.then(|| ledger.split_half(e.diag_z));
		return Ok((stats, ev)); // zero advantage everywhere: no evidence, the memory is unchanged
	}
	let it = evidence(batch, store)?;
	stats.keys = it.len();
	let candidates = ledger.absorb(&it);
	let commit = evidence_commit_plan(ledger, &candidates, store, e, write_cap_cells(it.len(), p.write_cap));
	commit.plan.apply(store);
	ledger.settle(&commit);
	stats.committed = commit.plan.committed;
	stats.saturated = commit.saturated;
	stats.changed = commit.plan.changes.len();
	stats.cap = commit.plan.cap;
	stats.capped = commit.plan.withheld;
	ev.ledger_cells = ledger.len();
	ev.candidates = candidates.len();
	ev.max_z = commit.max_z;
	ev.split_half = e.diag.then(|| ledger.split_half(e.diag_z));
	Ok((stats, ev))
}
