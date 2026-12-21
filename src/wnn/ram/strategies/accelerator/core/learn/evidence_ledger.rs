//! `EvidenceLedger` — R2's evidence that PERSISTS across iterations: per (unit, address) a
//! `CellEvidence`, plus the cells a binding D8 cap withheld last iteration (they stay commit
//! candidates even when not visited again). Lives for the whole training run (the substrate's
//! trainer holds it between iterations).

use super::cell_evidence::CellEvidence;
use super::evidence_commit::EvidenceCommit;
use super::iteration_evidence::IterationEvidence;
use super::split_half_agreement::SplitHalfAgreement;
use rustc_hash::FxHashMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvidenceLedger
{
	cells: FxHashMap<(u32, u64), CellEvidence>,
	pending: Vec<(u32, u64)>,
}

impl EvidenceLedger
{
	pub fn new() -> EvidenceLedger
	{
		EvidenceLedger::default()
	}

	/// Fold one iteration in; returns this iteration's commit candidates: the cells it visited plus
	/// last iteration's withheld cells, sorted and deduplicated. A cell outside both has the same S,
	/// Q, n and cell value as when it last failed the test, so it cannot pass now.
	pub fn absorb(&mut self, it: &IterationEvidence) -> Vec<(u32, u64)>
	{
		let mut cand: Vec<(u32, u64)> = Vec::with_capacity(it.len() + self.pending.len());
		for (&k, c) in &it.cells
		{
			self.cells.entry(k).or_default().absorb(c);
			cand.push(k);
		}
		cand.extend(self.pending.drain(..));
		cand.sort_unstable();
		cand.dedup();
		cand
	}

	/// Apply a commit's bookkeeping: a CHANGED cell drops its commit accumulator (the plan's
	/// `reset_keys`: every change under the declared `StepEvidence::Reset`); the withheld cells become
	/// next iteration's extra candidates.
	pub fn settle(&mut self, commit: &EvidenceCommit)
	{
		for &(n, a) in &commit.reset_keys
		{
			if let Some(c) = self.cells.get_mut(&(n, a))
			{
				c.reset_commit();
			}
		}
		self.pending = commit.withheld_keys.clone();
	}

	/// The split-half diagnostic over every cell ever visited.
	pub fn split_half(&self, diag_z: f64) -> SplitHalfAgreement
	{
		let mut s = SplitHalfAgreement::default();
		for c in self.cells.values()
		{
			s.add_cell(c.half_sum, c.half_sq, diag_z);
		}
		s
	}

	pub fn get(&self, unit: u32, addr: u64) -> Option<&CellEvidence>
	{
		self.cells.get(&(unit, addr))
	}

	/// Cells ever visited.
	pub fn len(&self) -> usize
	{
		self.cells.len()
	}

	pub fn is_empty(&self) -> bool
	{
		self.cells.is_empty()
	}

	/// Cells withheld by the last commit's cap.
	pub fn pending(&self) -> &[(u32, u64)]
	{
		&self.pending
	}

	/// Every cell's evidence, sorted by (unit, address) — digests and tests.
	pub fn sorted(&self) -> Vec<((u32, u64), CellEvidence)>
	{
		let mut v: Vec<((u32, u64), CellEvidence)> = self.cells.iter().map(|(&k, &c)| (k, c)).collect();
		v.sort_unstable_by_key(|e| e.0);
		v
	}
}
