//! `CommitPlan` — the cell changes one reward-write commit makes, in the order they are applied,
//! with the commit's counts: cells at/above κ, the D8 cap, and the changes the cap withheld.

use super::cell_store::CellStore;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CommitPlan
{
	/// (unit, addr, new cell), largest |tally| first, ties by (unit, addr) ascending.
	pub changes: Vec<(u32, u64, u8)>,
	/// Arm R: cells whose |tally| reached κ (changed or already at the committed value). The evidence
	/// rules (R2, R3; CTRL-170 R3-Q fix): passing cells that would CHANGE (EvidenceCommit::saturated
	/// counts the passing cells already at their commit value).
	pub committed: usize,
	/// The D8 cap (most changes allowed).
	pub cap: usize,
	/// Changes the cap withheld.
	pub withheld: usize,
}

impl CommitPlan
{
	/// Write the plan's changes into `store`.
	pub fn apply(&self, store: &mut impl CellStore)
	{
		for &(n, addr, v) in &self.changes
		{
			store.write(n, addr, v);
		}
	}
}
