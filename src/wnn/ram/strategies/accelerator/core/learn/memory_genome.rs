//! `MemoryGenome` — arm G's genome: one cell value per `AddressUniverse` index (mode-native cells).
//! `apply` writes it into a substrate's `CellStore`, skipping the unwritten value, so a genome's
//! store holds exactly its informative cells and a cell left unwritten reads like an absent one.

use super::address_universe::AddressUniverse;
use super::cell_store::CellStore;
use super::grow_delta::GrowDelta;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryGenome
{
	pub values: Vec<u8>,
}

impl MemoryGenome
{
	/// `n` cells, all `unwritten`.
	pub fn unwritten(n: usize, unwritten: u8) -> MemoryGenome
	{
		MemoryGenome { values: vec![unwritten; n] }
	}

	#[inline]
	pub fn len(&self) -> usize
	{
		self.values.len()
	}

	#[inline]
	pub fn is_empty(&self) -> bool
	{
		self.values.is_empty()
	}

	/// Cells holding a value other than `unwritten`.
	pub fn written(&self, unwritten: u8) -> usize
	{
		self.values.iter().filter(|&&v| v != unwritten).count()
	}

	/// This genome on the universe after `d`: kept cells move to their new index, new cells read
	/// `unwritten`, dropped cells disappear.
	pub fn remap(&self, d: &GrowDelta, unwritten: u8) -> MemoryGenome
	{
		debug_assert_eq!(d.map.len(), self.values.len(), "remap: the delta is for another universe");
		let mut out = vec![unwritten; d.new_len];
		for (old, &new) in d.map.iter().enumerate()
		{
			if new != GrowDelta::DROPPED
			{
				out[new as usize] = self.values[old];
			}
		}
		MemoryGenome { values: out }
	}

	/// Write the genome's informative cells into `store` (cells equal to `unwritten` are skipped).
	pub fn apply(&self, u: &AddressUniverse, store: &mut impl CellStore, unwritten: u8)
	{
		assert_eq!(u.len(), self.values.len(), "apply: genome and universe disagree in length");
		for (&(unit, addr), &v) in u.keys().iter().zip(&self.values)
		{
			if v != unwritten
			{
				store.write(unit, addr, v);
			}
		}
	}
}
