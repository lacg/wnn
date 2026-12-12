//! `GrowDelta` — how one change of an `AddressUniverse` (growth or pruning) re-indexes its cells:
//! `map[old index]` is the cell's new index, or `DROPPED`. Every genome indexed by the universe is
//! re-indexed through it (`MemoryGenome::remap`); a new index no old cell maps to is a NEW cell and
//! enters as the unwritten value.

#[derive(Clone, Debug, PartialEq)]
pub struct GrowDelta
{
	/// Old index → new index (`GrowDelta::DROPPED` when the cell was pruned).
	pub map: Vec<u32>,
	/// The universe's size after the change.
	pub new_len: usize,
	/// Cells that entered.
	pub added: usize,
	/// Cells that were pruned.
	pub dropped: usize,
}

impl GrowDelta
{
	pub const DROPPED: u32 = u32::MAX;

	/// The no-op delta over `len` cells.
	pub fn identity(len: usize) -> GrowDelta
	{
		GrowDelta { map: (0..len as u32).collect(), new_len: len, added: 0, dropped: 0 }
	}

	/// Whether nothing moved.
	pub fn is_identity(&self) -> bool
	{
		self.added == 0 && self.dropped == 0
	}
}
