//! `VoteAccum` — THE signed vote tally storage of the workspace (CTRL-171, 20/12/2026): one i64 per
//! (neuron, address), committed through `vote_share::vote_net_to_cell`.
//!
//! Two callers used to keep their own copy of this storage: `train::SparseTrainer`'s TERNARY / PLN votes
//! (`Vec<DashMap<u64, i64>>`, ±weight per example) and the drone's DAgger round tally
//! (ram_controller `vote_tally.rs`, an `FxHashMap<(u32, u64), i64>` per layer fed by
//! `VoteShare::delta`). Both now hold this type; each keeps only its own DELTA rule (what one visit is
//! worth), the storage, the merge and the commit live here once.
//!
//! ORDER-INDEPENDENT by construction: an integer sum per key, and the commit writes distinct keys, so
//! visit order, thread scheduling and the commit's parallel neuron split cannot change the cells.
//!
//! The commit writes a key only when the verdict differs from what the memory reads there
//! (`read_cell_or_default`), and reports how many cells it changed. On a canonical memory
//! (`SparseLayerMemory::new_with_default`, every caller's contract) that is exactly the memory an
//! unconditional `write_cell` produces: an equal stored value is left as is, and a verdict equal to the
//! default neither creates nor keeps an entry.

use crate::sparse_memory::SparseLayerMemory;
use crate::vote_share::vote_net_to_cell;
use dashmap::DashMap;
use rayon::prelude::*;
use rustc_hash::FxHasher;
use std::hash::BuildHasherDefault;

type FxBuildHasher = BuildHasherDefault<FxHasher>;

#[derive(Clone, Debug)]
pub struct VoteAccum
{
	maps: Vec<DashMap<u64, i64, FxBuildHasher>>,
}

impl VoteAccum
{
	/// An empty tally over `num_neurons` neurons.
	pub fn new(num_neurons: usize) -> Self
	{
		Self { maps: (0..num_neurons).map(|_| DashMap::with_hasher(FxBuildHasher::default())).collect() }
	}

	pub fn num_neurons(&self) -> usize
	{
		self.maps.len()
	}

	/// Add `delta` to (neuron, address). `&self`: rayon callers add concurrently.
	#[inline]
	pub fn add(&self, neuron: usize, address: u64, delta: i64)
	{
		*self.maps[neuron].entry(address).or_insert(0) += delta;
	}

	/// Number of (neuron, address) keys touched so far.
	pub fn len(&self) -> usize
	{
		self.maps.iter().map(|m| m.len()).sum()
	}

	pub fn is_empty(&self) -> bool
	{
		self.maps.iter().all(|m| m.is_empty())
	}

	/// Every key as (neuron, address, tally), sorted — the complete state.
	pub fn export(&self) -> Vec<(u32, u64, i64)>
	{
		let mut out: Vec<(u32, u64, i64)> = self
			.maps
			.iter()
			.enumerate()
			.flat_map(|(n, m)| m.iter().map(move |e| (n as u32, *e.key(), *e.value())).collect::<Vec<_>>())
			.collect();
		out.sort_unstable();
		out
	}

	/// Fold exported entries in (the inverse of `export`, MERGING: tallies add). Rejects a neuron index
	/// outside the tally.
	pub fn import(&self, entries: &[(u32, u64, i64)]) -> Result<(), String>
	{
		let n = self.maps.len();
		if let Some(bad) = entries.iter().find(|(neuron, _, _)| *neuron as usize >= n)
		{
			return Err(format!("vote tally neuron {} outside the layout ({n} neurons)", bad.0));
		}
		entries.iter().for_each(|&(neuron, address, v)| self.add(neuron as usize, address, v));
		Ok(())
	}

	/// Commit every key into `memory` as `vote_net_to_cell(tally, tie)` (sign → TRUE / FALSE, 0 → `tie`).
	/// Returns the number of cells whose read value changed.
	pub fn commit(&self, memory: &SparseLayerMemory, tie: u8) -> usize
	{
		self.maps
			.par_iter()
			.enumerate()
			.map(|(neuron, map)| {
				let mut changed = 0usize;
				for entry in map.iter()
				{
					let cell = vote_net_to_cell(*entry.value(), tie);
					if memory.read_cell_or_default(neuron, *entry.key()) != cell
					{
						memory.write_cell(neuron, *entry.key(), cell, true);
						changed += 1;
					}
				}
				changed
			})
			.sum()
	}
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::neuron_memory::{EMPTY_U8, FALSE_U8, TRUE_U8};

	fn ternary_mem() -> SparseLayerMemory
	{
		SparseLayerMemory::new_with_default(2, 8, EMPTY_U8)
	}

	#[test]
	fn sign_commit_and_change_count()
	{
		let m = ternary_mem();
		m.write_cell(0, 5, TRUE_U8, true);
		let t = VoteAccum::new(2);
		t.add(0, 5, 2); // TRUE, already TRUE: unchanged
		t.add(0, 6, -1); // FALSE: changed
		t.add(1, 7, 1);
		t.add(1, 7, -1); // tie -> EMPTY = default: unchanged, not stored
		assert_eq!(t.len(), 3);
		assert_eq!(t.commit(&m, EMPTY_U8), 1);
		assert_eq!(m.read_cell_or_default(0, 5), TRUE_U8);
		assert_eq!(m.read_cell_or_default(0, 6), FALSE_U8);
		assert_eq!(m.read_cell_or_default(1, 7), EMPTY_U8);
		assert_eq!(m.total_cells(), 2, "a tie must not be stored");
	}

	/// On a canonical memory the change-only commit equals an unconditional write of every verdict.
	#[test]
	fn change_only_commit_equals_unconditional_write()
	{
		let t = VoteAccum::new(2);
		for i in 0..300u64
		{
			t.add((i % 2) as usize, i % 17, if (i * 7919) % 5 < 2 { 1 } else { -1 });
		}
		let (a, b) = (ternary_mem(), ternary_mem());
		for m in [&a, &b]
		{
			m.write_cell(0, 3, TRUE_U8, true);
			m.write_cell(1, 4, FALSE_U8, true);
		}
		t.commit(&a, EMPTY_U8);
		for (n, addr, v) in t.export()
		{
			b.write_cell(n as usize, addr, vote_net_to_cell(v, EMPTY_U8), true);
		}
		let (mut ea, mut eb) = (a.export(), b.export());
		ea.sort();
		eb.sort();
		assert_eq!(ea, eb);
	}

	#[test]
	fn export_import_merges()
	{
		let a = VoteAccum::new(3);
		a.add(2, 9, 4);
		a.add(0, 1, -2);
		let b = VoteAccum::new(3);
		b.add(2, 9, -1);
		b.import(&a.export()).unwrap();
		assert_eq!(b.export(), vec![(0, 1, -2), (2, 9, 3)]);
		assert!(b.import(&[(3, 0, 1)]).is_err());
	}
}
