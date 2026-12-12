//! `VisitCounts` — the cells a set of closed-loop flights (or forward passes) visited: sorted
//! unique (unit, address) keys and how often each was visited. Built from per-flight partial
//! counts in any order (the merge is a saturating sum, the result sorted), so the thread count and
//! the flight order cannot move it. Arm G grows its address universe from these.

use rustc_hash::FxHashMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct VisitCounts
{
	/// Sorted, unique (unit, address).
	pub keys: Vec<(u32, u64)>,
	/// Visits per key (saturating).
	pub visits: Vec<u32>,
}

impl VisitCounts
{
	/// The sum of `parts` (one map per flight / per worker, any order), sorted by key.
	pub fn from_parts(parts: impl IntoIterator<Item = FxHashMap<(u32, u64), u32>>) -> VisitCounts
	{
		let mut all: FxHashMap<(u32, u64), u32> = FxHashMap::default();
		for part in parts
		{
			for (k, v) in part
			{
				let e = all.entry(k).or_insert(0);
				*e = e.saturating_add(v);
			}
		}
		let mut rows: Vec<((u32, u64), u32)> = all.into_iter().collect();
		rows.sort_unstable_by_key(|r| r.0);
		VisitCounts { keys: rows.iter().map(|r| r.0).collect(), visits: rows.iter().map(|r| r.1).collect() }
	}

	/// Distinct cells visited.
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

	/// The count for `key` (0 when not visited).
	pub fn get(&self, key: (u32, u64)) -> u32
	{
		self.keys.binary_search(&key).map_or(0, |i| self.visits[i])
	}

	/// As a map (to merge with other counts through `from_parts`).
	pub fn to_map(&self) -> FxHashMap<(u32, u64), u32>
	{
		self.keys.iter().copied().zip(self.visits.iter().copied()).collect()
	}
}
