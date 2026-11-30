//! `NeuronVoteCache` storage rules: exact keys, byte cap, context.

use super::neuron_vote_cache::NeuronVoteCache;
use super::vote_bits::VoteBits;
use super::vote_cache_context::VoteCacheContext;
use super::vote_slot::VoteSlot;
use crate::ids_cache::IDSCache;
use ram_core::neuron_key::NeuronKey;
use ram_core::neuron_memory::BINARY;
use ram_core::packed_bits::PackedBits;
use ram_core::vote_share::VoteShare;
use std::sync::Arc;

const TIB: usize = 16;

fn ids_cache(seed: u64, theta: f64, balance: bool) -> IDSCache
{
	let rows = |n: usize| PackedBits::from_bool_slice(&vec![false; n * TIB], TIB);
	let labels = |n: usize| (0..n).map(|r| (r % 2) as i64).collect::<Vec<i64>>();
	let mut cache =
		IDSCache::new(rows(40), labels(40), rows(10), labels(10), None, None, 2, TIB, 5, 1, seed, balance, false, false, 1.0);
	cache.memory_mode = BINARY;
	cache.write_vote = Some(VoteShare::from_theta(theta).expect("theta"));
	cache
}

fn context(seed: u64, theta: f64, rate: f32) -> VoteCacheContext
{
	VoteCacheContext::of(&ids_cache(seed, theta, false), 0.0, rate, 0)
}

fn slot(tag: i64, ordinal: u32, fold: u32) -> VoteSlot
{
	VoteSlot { key: NeuronKey::of(0, 14, &[tag; 14]), ordinal, fold }
}

fn bits(rows: usize, phase: usize) -> Arc<VoteBits>
{
	Arc::new(VoteBits::from_fn(rows, |r| (r + phase) % 3 == 0))
}

#[test]
fn a_slot_is_its_full_key_ordinal_and_fold()
{
	let mut cache = NeuronVoteCache::new(1 << 20);
	cache.begin_call(context(1, 0.02, 0.25));
	cache.insert(slot(7, 0, 0), bits(100, 0));
	assert!(cache.get(&slot(7, 0, 0)).is_some());
	assert!(cache.get(&slot(7, 1, 0)).is_none(), "another ordinal is another slot");
	assert!(cache.get(&slot(7, 0, 1)).is_none(), "another fold is another slot");
	assert!(cache.get(&slot(8, 0, 0)).is_none(), "another connection list is another slot");
	let other_cluster = VoteSlot { key: NeuronKey::of(1, 14, &[7; 14]), ordinal: 0, fold: 0 };
	assert!(cache.get(&other_cluster).is_none(), "another cluster is another slot");
}

#[test]
fn a_changed_context_drops_every_entry()
{
	let base = context(1, 0.02, 0.25);
	let changed = [
		context(2, 0.02, 0.25),
		context(1, 0.5, 0.25),
		context(1, 0.02, 0.5),
		VoteCacheContext::of(&ids_cache(1, 0.02, false), 0.0, 0.25, 9),
		VoteCacheContext::of(&ids_cache(1, 0.02, false), 0.5, 0.25, 0),
		VoteCacheContext::of(&ids_cache(1, 0.02, true), 0.0, 0.25, 0),
	];
	for (i, other) in changed.into_iter().enumerate()
	{
		assert_ne!(base, other, "context {i} must differ");
		let mut cache = NeuronVoteCache::new(1 << 20);
		cache.begin_call(base.clone());
		cache.insert(slot(7, 0, 0), bits(100, 0));
		cache.begin_call(base.clone());
		assert!(cache.get(&slot(7, 0, 0)).is_some(), "same context keeps the entry");
		cache.begin_call(other);
		assert!(cache.get(&slot(7, 0, 0)).is_none(), "context {i}: stale bits must be gone");
		assert_eq!((cache.stats().entries, cache.stats().bytes, cache.stats().invalidations), (0, 0, 1));
	}
}

/// A rotated fold partition is another context (the cache refuses rotation
/// before it gets here; the context still separates it).
#[test]
fn a_rotated_partition_is_another_context()
{
	let mut rotated = ids_cache(1, 0.02, false);
	assert!(rotated.set_fold_generation(3));
	assert_ne!(context(1, 0.02, 0.25), VoteCacheContext::of(&rotated, 0.0, 0.25, 0));
}

#[test]
fn the_byte_cap_evicts_the_least_recently_used()
{
	let one = {
		let mut probe = NeuronVoteCache::new(usize::MAX);
		probe.begin_call(context(1, 0.02, 0.25));
		probe.insert(slot(0, 0, 0), bits(640, 0));
		probe.stats().bytes as usize
	};
	let mut cache = NeuronVoteCache::new(one * 5);
	cache.begin_call(context(1, 0.02, 0.25));
	(0..4).for_each(|t| cache.insert(slot(t, 0, 0), bits(640, t as usize)));
	cache.evict_to_cap();
	assert_eq!(cache.stats().entries, 4, "at the cap nothing is dropped");
	cache.begin_call(context(1, 0.02, 0.25));
	assert!(cache.get(&slot(0, 0, 0)).is_some() && cache.get(&slot(1, 0, 0)).is_some());
	(4..6).for_each(|t| cache.insert(slot(t, 0, 0), bits(640, t as usize)));
	cache.evict_to_cap();
	let stats = cache.stats();
	assert_eq!((stats.entries, stats.evictions), (4, 2), "{stats:?}");
	assert_eq!(stats.bytes, stats.entries * one as u64, "the byte count follows the entries");
	assert!(cache.get(&slot(2, 0, 0)).is_none() && cache.get(&slot(3, 0, 0)).is_none(), "the unused entries go first");
	assert!(cache.get(&slot(5, 0, 0)).is_some(), "this call's entries stay");
}

#[test]
fn reinserting_a_slot_does_not_double_count_it()
{
	let mut cache = NeuronVoteCache::new(usize::MAX);
	cache.begin_call(context(1, 0.02, 0.25));
	cache.insert(slot(1, 0, 0), bits(640, 0));
	let once = cache.stats().bytes;
	cache.insert(slot(1, 0, 0), bits(640, 1));
	assert_eq!((cache.stats().bytes, cache.stats().entries), (once, 1));
	assert!(cache.get(&slot(1, 0, 0)).expect("entry").bit(2), "the newer bits replace the older");
}
