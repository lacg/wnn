//! `AddressUniverse` — arm G's genome coordinates: the sorted (unit, address) cells a memory genome
//! holds values for, with each cell's visit count at the LAST capture (the mutation weight) and the
//! growth round it was last visited in (the pruning age).
//!
//! GROWTH (`grow`) unions a capture's visited cells into the universe. It is behaviour-neutral by
//! construction: a new cell enters every genome as the unwritten value, which reads exactly like
//! an absent cell. PRUNING (`prune`) drops cells that the caller says are removable (unwritten in
//! every genome) and that no capture has visited for `keep_rounds` rounds, oldest / least visited
//! / lowest key first — a pure function of the universe, so deterministic.

use super::grow_delta::GrowDelta;
use super::visit_counts::VisitCounts;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AddressUniverse
{
	keys: Vec<(u32, u64)>,
	visits: Vec<u32>,
	last_round: Vec<u32>,
}

impl AddressUniverse
{
	/// The empty universe.
	pub fn new() -> AddressUniverse
	{
		AddressUniverse::default()
	}

	#[inline]
	pub fn len(&self) -> usize
	{
		self.keys.len()
	}

	#[inline]
	pub fn is_empty(&self) -> bool
	{
		self.keys.is_empty()
	}

	/// Sorted (unit, address) per cell index.
	#[inline]
	pub fn keys(&self) -> &[(u32, u64)]
	{
		&self.keys
	}

	/// Visits per cell at the last capture (0 = not visited by it).
	#[inline]
	pub fn visits(&self) -> &[u32]
	{
		&self.visits
	}

	/// The growth round each cell was last visited in.
	#[inline]
	pub fn last_round(&self) -> &[u32]
	{
		&self.last_round
	}

	/// The cell index of `key`.
	pub fn index_of(&self, key: (u32, u64)) -> Option<usize>
	{
		self.keys.binary_search(&key).ok()
	}

	/// Union `v` (the capture of growth round `round`) into the universe; every cell's visit count
	/// becomes this capture's (0 when not visited by it). Returns the re-indexing.
	pub fn grow(&mut self, v: &VisitCounts, round: u32) -> GrowDelta
	{
		let (n_old, n_new) = (self.keys.len(), v.keys.len());
		let mut keys = Vec::with_capacity(n_old + n_new);
		let mut visits = Vec::with_capacity(n_old + n_new);
		let mut last = Vec::with_capacity(n_old + n_new);
		let mut map = Vec::with_capacity(n_old);
		let (mut i, mut j) = (0usize, 0usize);
		while i < n_old || j < n_new
		{
			let take_old = j >= n_new || (i < n_old && self.keys[i] <= v.keys[j]);
			let take_new = i >= n_old || (j < n_new && v.keys[j] <= self.keys[i]);
			let key = if take_old { self.keys[i] } else { v.keys[j] };
			let count = if take_new { v.visits[j] } else { 0 };
			keys.push(key);
			visits.push(count);
			last.push(if take_new { round } else { self.last_round[i] });
			if take_old
			{
				map.push((keys.len() - 1) as u32);
				i += 1;
			}
			if take_new
			{
				j += 1;
			}
		}
		let added = keys.len() - n_old;
		*self = AddressUniverse { keys, visits, last_round: last };
		GrowDelta { map, new_len: self.keys.len(), added, dropped: 0 }
	}

	/// Shrink toward `max_cells` (module doc). `removable(i)` = cell i is unwritten in every genome.
	pub fn prune(&mut self, max_cells: usize, round: u32, keep_rounds: u32, removable: impl Fn(usize) -> bool) -> GrowDelta
	{
		let n = self.keys.len();
		if n <= max_cells
		{
			return GrowDelta::identity(n);
		}
		let mut cand: Vec<usize> = (0..n).filter(|&i| round.saturating_sub(self.last_round[i]) >= keep_rounds && removable(i)).collect();
		cand.sort_unstable_by_key(|&i| (self.last_round[i], self.visits[i], self.keys[i]));
		let mut drop = vec![false; n];
		for &i in cand.iter().take(n - max_cells)
		{
			drop[i] = true;
		}
		let mut map = Vec::with_capacity(n);
		let mut kept = AddressUniverse::default();
		for i in 0..n
		{
			if drop[i]
			{
				map.push(GrowDelta::DROPPED);
				continue;
			}
			map.push(kept.keys.len() as u32);
			kept.keys.push(self.keys[i]);
			kept.visits.push(self.visits[i]);
			kept.last_round.push(self.last_round[i]);
		}
		let dropped = n - kept.keys.len();
		*self = kept;
		GrowDelta { map, new_len: self.keys.len(), added: 0, dropped }
	}
}
