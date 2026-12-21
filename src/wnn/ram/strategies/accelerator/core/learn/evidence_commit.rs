//! The R2 COMMIT policy (docs/ctrl147_r2_prereg.md §2.3): a candidate cell whose persistent evidence
//! passes (n ≥ min_iters and |z| ≥ z_commit) moves by `CellMode::signed_commit` toward sign(S) (QUAD
//! one lattice step; BINARY the 1-bit overwrite). D8 as in R: at most floor(write_cap · cells visited
//! this iteration) cells change; when the cap binds, the largest |z| win (NOT the largest |S|, which
//! under noise ranks by visit count), ties by (unit, address) ascending — a pure function of the
//! integer ledger, so the thread count and the episode order cannot move it.
//!
//! CTRL-170 R3-Q fix (21/12/2026): a passing cell ALREADY at its commit value is counted `saturated`,
//! not `committed` (it used to count as committed, and since only a change resets the accumulator it
//! re-passed every iteration — the R3-Q log's "committed 1119 changed 0"). The cells written and
//! the ledger are unchanged by that split; `reset_keys` (which changes drop the accumulator) follows
//! `EvidenceParams::step` (step_evidence.rs; `Reset` = every change, the declared rule).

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
	/// Passing cells already at their commit value (saturated in the evidence's direction).
	pub saturated: usize,
	/// The applied changes whose commit accumulator drops (`EvidenceParams::step`), in plan order.
	pub reset_keys: Vec<(u32, u64)>,
}

/// The commit of `candidates` (each a ledger key) against `store`'s current cells, at most `cap` changes.
pub fn evidence_commit_plan(ledger: &EvidenceLedger, candidates: &[(u32, u64)], store: &impl CellStore, e: &EvidenceParams, cap: usize) -> EvidenceCommit
{
	let cm = CellMode::of(store.memory_mode());
	let (mut committed, mut saturated) = (0usize, 0usize);
	let mut max_z2 = 0.0f64;
	let mut changes: Vec<(f64, u32, u64, u8, bool)> = Vec::new();
	for &(n, addr) in candidates
	{
		let Some(ev) = ledger.get(n, addr) else { continue };
		let z2 = ev.z2();
		max_z2 = max_z2.max(z2);
		if !ev.passes(e.z_commit, e.min_iters)
		{
			continue;
		}
		let (cur, sign) = (store.read(n, addr), ev.sum.signum());
		let v = cm.signed_commit(cur, sign, 1).expect("|sign| = 1 >= kappa 1");
		if v == cur
		{
			saturated += 1;
			continue;
		}
		committed += 1;
		let intermediate = cm.signed_commit(v, sign, 1).expect("|sign| = 1 >= kappa 1") != v;
		changes.push((z2, n, addr, v, intermediate));
	}
	changes.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
	let withheld_keys: Vec<(u32, u64)> = changes.iter().skip(cap).map(|c| (c.1, c.2)).collect();
	let withheld = withheld_keys.len();
	changes.truncate(cap);
	let reset_keys = changes.iter().filter(|c| e.step.resets(c.4)).map(|c| (c.1, c.2)).collect();
	EvidenceCommit {
		plan: CommitPlan { changes: changes.into_iter().map(|(_, n, a, v, _)| (n, a, v)).collect(), committed, cap, withheld },
		withheld_keys,
		max_z: max_z2.sqrt(),
		saturated,
		reset_keys,
	}
}
