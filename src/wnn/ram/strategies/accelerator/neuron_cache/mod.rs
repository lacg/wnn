//! IDS neuron vote cache (flow param `ids_neuron_cache`, worker ABI 31).
//!
//! Under the K-fold GA fitness, ~99% of a generation's neurons were already
//! trained and scored in an earlier generation: a neuron's trained memory and
//! therefore its held-out output depend only on its own identity (cluster,
//! bits, connections), its occurrence ordinal among identical copies of its
//! genome (the row-sampling mask is keyed on both), the fold and the cache's
//! training settings — never on the rest of the genome.
//!
//! The cache keeps, per (`NeuronKey`, ordinal, fold), ONE BIT per held-out row
//! of that fold: did the neuron fire. A K-fold call then
//!   1. trains only the neurons it has no bits for, packed as synthetic
//!      genomes through the production trainer + export
//!      (`adaptive::train_genomes_each_export`), and reads their cells with
//!      the production cell reader (`GenomeExport::neuron_cells`);
//!   2. scores every genome from the bits through the production scorer
//!      (`GenomeExport::from_neuron_votes` + `evaluate_genome_hybrid`).
//! Results are bit-identical to the uncached path (neuron_cache_tests.rs).
//!
//! Opt-in and scoped: `VoteCacheScope` refuses every configuration outside
//! the proven one. OFF (the default) never enters this module.

mod cached_kfold;
mod neuron_vote_cache;
mod search_refusal;
mod synthetic_genomes;
mod vote_bits;
mod vote_cache_context;
mod vote_cache_scope;
mod vote_cache_stats;
mod vote_slot;

pub(crate) use cached_kfold::evaluate_kfold_cached;
pub(crate) use neuron_vote_cache::NeuronVoteCache;
pub(crate) use search_refusal::SearchRefusal;
pub(crate) use vote_cache_scope::VoteCacheScope;
pub use vote_cache_stats::VoteCacheStats;

#[cfg(all(test, target_os = "macos"))]
mod neuron_cache_tests;
#[cfg(test)]
mod neuron_vote_cache_tests;
