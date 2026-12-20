//! CTRL-170 (ABI 103): ONE output-cell visit of the DAgger write rule, shared by the DAgger walk
//! (bptt_walk_cpu.rs step (d), moved here verbatim) and route 1's self-rollout labels
//! (rollout_improvement.rs) — so the teacher-free trainer writes through the SAME rule as DAgger:
//!
//!   * a vote round open (CTRL-46 `--write-rule vote`, BINARY / TERNARY / PLN): the visit is tallied
//!     toward `target_true`, nothing is written now (the round commits once, vote_tally.rs);
//!   * else the mode's nudge (`CellMode::nudge_step`: QUAD one lattice step toward the target, the
//!     2-state modes the overwrite), skipped under `protect_learned` when a trained cell disagrees.

use crate::vote_tally::VoteTally;
use ram_core::cell_mode::CellMode;
use ram_core::sparse_memory::SparseLayerMemory;

/// One visit of output neuron `n` at `addr` toward `target_true`. Returns the new cell value when
/// the visit WROTE (the nudge path changed the cell), None otherwise (tallied, unchanged, protected).
#[inline]
pub(crate) fn output_visit_write(mem: &SparseLayerMemory, mode: u8, vote: Option<&mut VoteTally>, n: usize, addr: u64, target_true: bool, protect_learned: bool) -> Option<u8>
{
	if let Some(t) = vote
	{
		t.visit(false, n, addr, target_true);
		return None;
	}
	let cur = mem.read_cell(n, addr);
	if protect_learned && cur != ram_core::neuron_memory::EMPTY_U8 && CellMode::of(mode).fire_bit(cur) != target_true
	{
		return None;
	}
	let nv = CellMode::of(mode).nudge_step(cur, target_true);
	if nv != cur
	{
		mem.write_cell(n, addr, nv, true);
		return Some(nv);
	}
	None
}
