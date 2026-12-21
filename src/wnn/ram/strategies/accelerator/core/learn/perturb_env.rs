//! `PerturbEnv` — a substrate's side of the CTRL-170 R3 rule (perturbation writes,
//! docs/ctrl170_teacher_free_design.md Rank 2): run ONE episode of the FROZEN memory under an
//! ANTITHETIC perturbation coin and report its outcome and its trace.
//!
//! The rule owns the seeds: both twins of a pair share the episode draw AND the coin seed, twin 0
//! flies `sign` = +1, twin 1 flies `sign` = −1 (the coin's perturbation negated). The substrate owns
//! what a perturbation is (the controller: ±δ on each output bank's decode, bank_perturb.rs) and
//! records per decision, per visited unit, the SIGNED eligibility (`trace.visits.elig`: the direction
//! the unit's cell would have to move to move its group's output WITH this twin's perturbation;
//! +1 toward TRUE, −1 toward FALSE, 0 for a unit the perturbation does not reach). Its mean under
//! "the perturbation does not matter" is 0 by construction (the coin is independent of the return).

use super::episode_outcome::EpisodeOutcome;
use super::reward_trace::RewardTrace;

pub trait PerturbEnv: Sync
{
	/// Run the episode drawn from `episode_seed` under perturbation coin `coin_seed`, sign `sign` (±1).
	fn rollout(&self, episode_seed: u64, coin_seed: u64, sign: i8) -> (EpisodeOutcome, RewardTrace);
}
