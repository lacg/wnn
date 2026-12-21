//! WNN-15: learning rules as substrate-neutral plugs (docs/wnn15_learning_rule_plugs_design.md).
//!
//! A learning rule = an EVIDENCE source × a COMMIT policy over a substrate's cells. This module
//! holds the pure rule; a substrate (the drone controller today, IDS later) plugs in through two
//! small interfaces:
//!
//!   * [`CellStore`]  — read / write one (unit, address) cell of the layer the rule trains, and the
//!                      layer's memory mode. The only coupling to a substrate's memory.
//!   * [`RewardEnv`]  — fly / forward one explored episode from an episode seed and an exploration
//!                      read, and return its outcome, visited cells, fired bits and paid rewards.
//!
//! Slice a1 holds arm R (CTRL-147 reward-modulated writes, A_R-P on the RAM cells as stochastic
//! binary units), extracted VERBATIM from controller/reward_writes.rs (bit-identity pinned by
//! controller/wnn15_learn_pins.rs):
//!
//!   explore read      [`ExploreRead`]: QUAD fire iff u < clamp(weight, ε, 1 − ε); BINARY fire_bit ⊕ (u < ε)
//!   credit            [`discounted_returns`], [`twin_advantages`], [`batch_sd`], [`vote_weight`]
//!   tally             [`RewardTally`]: VoteShare::MAJORITY integer sums — order-free
//!   commit            [`commit_plan`]: κ hysteresis (CellMode::signed_commit) + the D8 write cap
//!   the iteration     [`reward_write_iteration`]: twins → credit → tally → κ/cap commit, written ONCE
//!
//! Slice a2 holds arm G (GA-Memory v2: evolution of the cell VALUES over a growing address universe),
//! substrate-neutral over one more interface:
//!
//!   * [`FitnessEnv`] — score a batch of memory genomes (CRN pool) and capture the cells a batch
//!                      visits on fresh draws (the universe grows from the elites' OWN visits).
//!
//!   genome            [`MemoryGenome`] over an [`AddressUniverse`] (grown from [`VisitCounts`],
//!                     re-indexed by [`GrowDelta`]; growth is behaviour-neutral by construction)
//!   variation         [`mutate_visit_weighted`] ([`VisitSampler`]), [`crossover_uniform`],
//!                     [`random_genome`] — per-CellMode (QUAD ±1 step, BINARY flip), counter-RNG
//!                     keyed ([`VariationKey`]); the v1 operators ([`mutate_values`] & co.) moved here
//!   the GA            [`MemoryGa`] ([`MemoryGaParams`], [`MemoryGaStats`]): seed U₀, score/breed,
//!                     the 1/5 rule, growth rounds, written ONCE
//!
//! CTRL-147 arm R2 (docs/ctrl147_r2_prereg.md) shares R's twins and credit ([`TwinBatch`]) and
//! replaces the per-iteration tally + κ by PERSISTENT, centred, noise-normalised evidence:
//!
//!   centred evidence  [`EpisodeEvidence`] → [`IterationEvidence`]: x = Σ ±w·(fired − p), per pair half
//!   ledger            [`EvidenceLedger`] of [`CellEvidence`]: S, Q, n per cell across iterations
//!   commit            [`evidence_commit_plan`]: |S|/√Q ≥ z and n ≥ min_iters; D8 cap ranked by |z|
//!   diagnostic        [`SplitHalfAgreement`]: select on one pair half, read the other
//!   the iteration     [`evidence_write_iteration`]
//!
//! CTRL-170 arm R3 (docs/ctrl170_teacher_free_design.md Rank 2) keeps R2's credit, ledger, commit and
//! diagnostic and replaces the noise source: one ANTITHETIC perturbation per output group per decision
//! ([`PerturbEnv`]), credited through the visit's signed eligibility:
//!
//!   evidence          [`SignedEpisodeEvidence`] → [`IterationEvidence::from_signed`] (centred by the coin)
//!   the iteration     [`perturb_write_iteration`] (shares R2's commit, `commit_iteration`)
//!   R3-Q fix          [`can_move`] (the QUAD eligibility's saturation test), [`StepEvidence`] (what
//!                     a change does to the accumulator), `saturated` beside `committed`

mod address_universe;
mod cell_evidence;
mod cell_headroom;
mod cell_store;
mod centered_eligibility;
mod commit_plan;
mod credit;
mod episode_evidence;
mod episode_outcome;
mod evidence_commit;
mod evidence_ledger;
mod evidence_params;
mod evidence_stats;
mod evidence_write_rule;
mod explore_read;
mod fitness_env;
mod grow_delta;
mod indexed_map;
mod memory_ga;
mod memory_ga_params;
mod memory_ga_stats;
mod memory_genome;
mod memory_values;
mod memory_variation;
mod iteration_evidence;
mod perturb_env;
mod perturb_write_rule;
mod reward_commit;
mod reward_env;
mod reward_tally;
mod reward_trace;
mod reward_write_params;
mod reward_write_rule;
mod reward_write_stats;
mod signed_episode_evidence;
mod variation_key;
mod split_half_agreement;
mod step_evidence;
mod twin_batch;
mod visit_batch;
mod visit_counts;
mod visit_sampler;

pub use address_universe::AddressUniverse;
pub use cell_evidence::CellEvidence;
pub use cell_headroom::can_move;
pub use cell_store::CellStore;
pub use centered_eligibility::{centered_evidence, scaled_fire_prob, ELIGIBILITY_SCALE};
pub use commit_plan::CommitPlan;
pub use credit::{batch_sd, discounted_returns, twin_advantages, vote_weight};
pub use episode_evidence::EpisodeEvidence;
pub use episode_outcome::EpisodeOutcome;
pub use evidence_commit::{evidence_commit_plan, EvidenceCommit};
pub use evidence_ledger::EvidenceLedger;
pub use evidence_params::EvidenceParams;
pub use evidence_stats::EvidenceStats;
pub use evidence_write_rule::evidence_write_iteration;
pub use explore_read::ExploreRead;
pub use fitness_env::FitnessEnv;
pub use grow_delta::GrowDelta;
pub use indexed_map::map_indexed;
pub use memory_ga::MemoryGa;
pub use memory_ga_params::MemoryGaParams;
pub use memory_ga_stats::MemoryGaStats;
pub use memory_genome::MemoryGenome;
pub use memory_values::{crossover_values_keyed, mutate_values};
pub use memory_variation::{crossover_uniform, mutate_cell, mutate_visit_weighted, random_genome, variation_mode};
pub use iteration_evidence::{CellIterEvidence, IterationEvidence};
pub use perturb_env::PerturbEnv;
pub use perturb_write_rule::{antithetic_sign, perturb_write_iteration};
pub use reward_commit::{commit_plan, write_cap_cells};
pub use reward_env::RewardEnv;
pub use reward_tally::RewardTally;
pub use reward_trace::RewardTrace;
pub use reward_write_params::RewardWriteParams;
pub use reward_write_rule::reward_write_iteration;
pub use reward_write_stats::RewardWriteStats;
pub use signed_episode_evidence::SignedEpisodeEvidence;
pub use variation_key::VariationKey;
pub use split_half_agreement::SplitHalfAgreement;
pub use step_evidence::StepEvidence;
pub use twin_batch::TwinBatch;
pub use visit_batch::VisitBatch;
pub use visit_counts::VisitCounts;
pub use visit_sampler::VisitSampler;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod memory_ga_tests;
#[cfg(test)]
mod evidence_tests;
#[cfg(test)]
mod perturb_tests;
#[cfg(test)]
mod r3q_fix_tests;
