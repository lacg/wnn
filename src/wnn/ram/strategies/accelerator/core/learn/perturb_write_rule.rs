//! The CTRL-170 R3 iteration — PERTURBATION writes (docs/ctrl170_teacher_free_design.md Rank 2;
//! the fallback declared in docs/ctrl147_r2_prereg.md §6 and docs/ctrl147_r_failure_diagnosis.md §4),
//! written ONCE for every substrate:
//!
//!   1. `n_pairs` antithetic twins of the FROZEN memory: same episode draw, same perturbation coin,
//!      twin 0 sign +1, twin 1 sign −1 ([`PerturbEnv`]); returns, twin advantages and batch SD exactly
//!      as arms R / R2 ([`TwinBatch::fly_with`]);
//!   2. per episode x = Σ_t sw_t · e_t per visited cell ([`SignedEpisodeEvidence`]: the visit's signed
//!      eligibility, which already carries the coin, so it is centred without a fire probability);
//!   3. steps 4-5 of R2 unchanged (`commit_iteration`): the persistent [`EvidenceLedger`], ONE commit at
//!      |z| = |S| / √Q ≥ z_commit after ≥ min_iters visited iterations, the D8 cap ranked by |z|, the
//!      split-half diagnostic.
//!
//! What R3 changes against R2 is the NOISE SOURCE: one perturbation per output GROUP (bank) per
//! decision instead of one coin per cell, so the direction a cell is credited with is the group's —
//! the E and I cells of a bank move coherently by construction (diagnosis §1: R / R2's memories
//! were direction-free). `eps` and `kappa` of `RewardWriteParams` are not read.

use super::cell_store::CellStore;
use super::evidence_ledger::EvidenceLedger;
use super::evidence_params::EvidenceParams;
use super::evidence_stats::EvidenceStats;
use super::evidence_write_rule::commit_iteration;
use super::indexed_map::map_indexed;
use super::iteration_evidence::IterationEvidence;
use super::perturb_env::PerturbEnv;
use super::reward_write_params::RewardWriteParams;
use super::reward_write_stats::RewardWriteStats;
use super::signed_episode_evidence::SignedEpisodeEvidence;
use super::twin_batch::TwinBatch;

/// The perturbation sign of twin `k` of a pair (twin 0 the coin, twin 1 its negation).
#[inline]
pub fn antithetic_sign(k: usize) -> i8
{
	if k == 0 { 1 } else { -1 }
}

/// One R3 iteration: `env` runs the antithetic twins on the frozen memory, `ledger` carries the
/// evidence across iterations, `store` is written at the commit.
pub fn perturb_write_iteration(env: &impl PerturbEnv, store: &mut impl CellStore, p: &RewardWriteParams, e: &EvidenceParams, ledger: &mut EvidenceLedger) -> Result<(RewardWriteStats, EvidenceStats), String>
{
	p.validate()?;
	e.validate()?;
	let batch = TwinBatch::fly_with(p, |i, k| env.rollout(p.episode_seed(i), p.coin_seed(i, 0), antithetic_sign(k)))?;
	commit_iteration(&batch, store, p, e, ledger, |b, _| {
		let episodes = map_indexed(p.threads, b.flights.len(), |j| SignedEpisodeEvidence::from_visits(&b.flights[j].1.visits, &b.advs[j], b.sd, p.w_scale, p.w_max))?;
		Ok(IterationEvidence::from_signed(&episodes))
	})
}
