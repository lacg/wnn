//! `VoteCacheContext`: everything OUTSIDE a neuron's own identity that decides
//! its trained memory and held-out output. Cached bits are valid only under
//! the context they were trained in; a call under another context drops them.
//!
//! The dataset itself is not in here: the cache is owned by the `IDSCache`
//! that holds the (immutable) encoded rows and labels, so "same cache" is
//! "same dataset + encoding". The fold partition is (`fold_seed`, `num_parts`).

use crate::ids_cache::IDSCache;
use ram_core::vote_share::VoteShare;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoteCacheContext
{
	fold_seed: u64,
	num_parts: usize,
	num_train: usize,
	num_negatives: usize,
	memory_mode: u8,
	write_vote: Option<VoteShare>,
	coverage_aware: bool,
	run_seed: u64,
	empty_value_bits: u32,
	sample_rate_bits: u32,
	rng_seed: u64,
	class_weights: Option<Vec<u32>>,
}

impl VoteCacheContext
{
	pub(crate) fn of(cache: &IDSCache, empty_value: f32, neuron_sample_rate: f32, rng_seed: u64) -> Self
	{
		Self {
			fold_seed: cache.fold_seed(),
			num_parts: cache.num_parts(),
			num_train: cache.full_train().num_examples,
			num_negatives: cache.num_negatives(),
			memory_mode: cache.memory_mode,
			write_vote: cache.write_vote,
			coverage_aware: cache.coverage_aware,
			run_seed: cache.run_seed,
			empty_value_bits: empty_value.to_bits(),
			sample_rate_bits: neuron_sample_rate.to_bits(),
			rng_seed,
			class_weights: cache.class_weights().map(|w| w.to_vec()),
		}
	}
}
