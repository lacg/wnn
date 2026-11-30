//! `NeuronVoteCache`: (`VoteSlot` -> `VoteBits`) under one `VoteCacheContext`,
//! least-recently-used eviction under a byte cap.
//!
//! Recency is the K-fold call that last read or wrote an entry (`tick`).
//! Eviction only drops the cache's own reference: a call keeps an `Arc` to
//! every entry it still has to score, so a cap smaller than one call's
//! working set costs retraining, never correctness.

use super::vote_bits::VoteBits;
use super::vote_cache_context::VoteCacheContext;
use super::vote_cache_stats::VoteCacheStats;
use super::vote_slot::VoteSlot;
use std::collections::HashMap;
use std::sync::Arc;

struct CachedVotes
{
	bits: Arc<VoteBits>,
	last_used: u64,
}

pub(crate) struct NeuronVoteCache
{
	context: Option<VoteCacheContext>,
	entries: HashMap<VoteSlot, CachedVotes>,
	bytes: usize,
	cap_bytes: usize,
	tick: u64,
	stats: VoteCacheStats,
}

/// Eviction stops this far below the cap, so a cache at its cap does not
/// re-sort its entries on every call.
const EVICT_TO: f64 = 0.9;

impl NeuronVoteCache
{
	pub(crate) fn new(cap_bytes: usize) -> Self
	{
		Self { context: None, entries: HashMap::new(), bytes: 0, cap_bytes, tick: 0, stats: VoteCacheStats::default() }
	}

	pub(crate) fn cap_bytes(&self) -> usize
	{
		self.cap_bytes
	}

	pub(crate) fn stats(&self) -> VoteCacheStats
	{
		VoteCacheStats { entries: self.entries.len() as u64, bytes: self.bytes as u64, ..self.stats }
	}

	pub(crate) fn stats_mut(&mut self) -> &mut VoteCacheStats
	{
		&mut self.stats
	}

	/// Start a K-fold call under `context`: a context other than the one the
	/// entries were trained in drops them all.
	pub(crate) fn begin_call(&mut self, context: VoteCacheContext)
	{
		if self.context.as_ref() != Some(&context)
		{
			if !self.entries.is_empty()
			{
				self.stats.invalidations += 1;
			}
			self.entries.clear();
			self.bytes = 0;
			self.context = Some(context);
		}
		self.tick += 1;
		self.stats.calls += 1;
	}

	/// The cached bits of `slot` (marks it used by this call).
	pub(crate) fn get(&mut self, slot: &VoteSlot) -> Option<Arc<VoteBits>>
	{
		let entry = self.entries.get_mut(slot)?;
		entry.last_used = self.tick;
		Some(entry.bits.clone())
	}

	pub(crate) fn insert(&mut self, slot: VoteSlot, bits: Arc<VoteBits>)
	{
		let added = Self::entry_bytes(&slot, &bits);
		let entry = CachedVotes { bits, last_used: self.tick };
		if let Some(old) = self.entries.insert(slot.clone(), entry)
		{
			self.bytes -= Self::entry_bytes(&slot, &old.bits);
		}
		self.bytes += added;
	}

	/// Drop least-recently-used entries until the cache fits its cap.
	pub(crate) fn evict_to_cap(&mut self)
	{
		if self.bytes <= self.cap_bytes
		{
			return;
		}
		let target = (self.cap_bytes as f64 * EVICT_TO) as usize;
		let mut by_age: Vec<(u64, VoteSlot)> = self.entries.iter().map(|(s, e)| (e.last_used, s.clone())).collect();
		by_age.sort_by_key(|(used, _)| *used);
		for (_, slot) in by_age
		{
			if self.bytes <= target
			{
				break;
			}
			self.remove(&slot);
		}
	}

	fn remove(&mut self, slot: &VoteSlot)
	{
		if let Some(old) = self.entries.remove(slot)
		{
			self.bytes -= Self::entry_bytes(slot, &old.bits);
			self.stats.evictions += 1;
		}
	}

	fn entry_bytes(slot: &VoteSlot, bits: &VoteBits) -> usize
	{
		slot.bytes() + bits.bytes() + std::mem::size_of::<CachedVotes>()
	}
}
