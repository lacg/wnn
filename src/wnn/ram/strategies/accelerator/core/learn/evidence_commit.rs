//! The R2 COMMIT policy (docs/ctrl147_r2_prereg.md §2.3): a candidate cell whose persistent evidence
//! passes (n ≥ min_iters and |z| ≥ z_commit) moves by `CellMode::signed_commit` toward sign(S) (QUAD
//! one lattice step; BINARY the 1-bit overwrite). D8 as in R: at most floor(write_cap · cells visited
//! this iteration) cells change; when the cap binds, the largest |z| win (NOT the largest |S|, which
//! under noise ranks by visit count), ties by (unit, address) ascending — a pure function of the
//! integer ledger, so the thread count and the episode order cannot move it.

use super::cell_store::CellStore;
use super::commit_plan::CommitPlan;
use super::evidence_ledger::EvidenceLedger;
use super::evidence_params::EvidenceParams;
use crate::cell_mode::CellMode;

/// One R2 commit: the plan, the cells it withheld (they stay candidates), and the counts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvidenceCommit
{
	pub plan: CommitPlan,
	/// The changes the cap withheld, in rank order.
	pub withheld_keys: Vec<(u32, u64)>,
	/// The largest |z| among the candidates (0 with none).
	pub max_z: f64,
}

/// The commit of `candidates` (each a ledger key) against `store`'s current cells, at most `cap` changes.
pub fn evidence_commit_plan(ledger: &EvidenceLedger, candidates: &[(u32, u64)], store: &impl CellStore, e: &EvidenceParams, cap: usize) -> EvidenceCommit
{
	let cm = CellMode::of(store.memory_mode());
	let mut committed = 0usize;
	let mut max_z2 = 0.0f64;
	let mut changes: Vec<(f64, u32, u64, u8)> = Vec::new();
	for &(n, addr) in candidates
	{
		let Some(ev) = ledger.get(n, addr) else { continue };
		let z2 = ev.z2();
		max_z2 = max_z2.max(z2);
		if !ev.passes(e.z_commit, e.min_iters)
		{
			continue;
		}
		let cur = store.read(n, addr);
		let v = cm.signed_commit(cur, ev.sum.signum(), 1).expect("|sign| = 1 >= kappa 1");
		committed += 1;
		if v != cur
		{
			changes.push((z2, n, addr, v));
		}
	}
	changes.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
	let withheld_keys: Vec<(u32, u64)> = changes.iter().skip(cap).map(|c| (c.1, c.2)).collect();
	let withheld = withheld_keys.len();
	changes.truncate(cap);
	EvidenceCommit {
		plan: CommitPlan { changes: changes.into_iter().map(|(_, n, a, v)| (n, a, v)).collect(), committed, cap, withheld },
		withheld_keys,
		max_z: max_z2.sqrt(),
	}
}
