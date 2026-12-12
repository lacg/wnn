//! The reward-write COMMIT policy: once per iteration, only where |tally| ≥ κ (hysteresis), the
//! cell moves by `CellMode::signed_commit` (QUAD one lattice step toward sign(net); BINARY the
//! 1-bit overwrite). D8 (pre-approved 12/12/2026): at most floor(write_cap · cells visited) cells
//! change; when the cap binds the largest |tally| win, ties by (unit, address) ascending — a pure
//! function of the tally, so the thread count and the episode order cannot move it.

use super::cell_store::CellStore;
use super::commit_plan::CommitPlan;
use super::reward_tally::RewardTally;
use crate::cell_mode::CellMode;

/// D8: the write cap of an iteration that visited `visited` cells — floor(cap · visited) changes.
#[inline]
pub fn write_cap_cells(visited: usize, cap: f64) -> usize
{
	(cap * visited as f64).floor() as usize
}

/// The commit plan of `tally` against `store`'s current cells under κ and at most `cap` changes.
pub fn commit_plan(tally: &RewardTally, store: &impl CellStore, kappa: i64, cap: usize) -> CommitPlan
{
	let cm = CellMode::of(store.memory_mode());
	let mut committed = 0usize;
	let mut changes: Vec<(i64, u32, u64, u8)> = Vec::new();
	for ((n, addr), net) in tally.iter()
	{
		let cur = store.read(n, addr);
		if let Some(v) = cm.signed_commit(cur, net, kappa)
		{
			committed += 1;
			if v != cur
			{
				changes.push((net.abs(), n, addr, v));
			}
		}
	}
	changes.sort_unstable_by(|a, b| b.0.cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
	let withheld = changes.len().saturating_sub(cap);
	changes.truncate(cap);
	CommitPlan { changes: changes.into_iter().map(|(_, n, a, v)| (n, a, v)).collect(), committed, cap, withheld }
}
