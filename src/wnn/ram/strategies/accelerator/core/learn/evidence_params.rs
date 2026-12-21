//! `EvidenceParams` — the R2 knobs on top of the shared `RewardWriteParams` (whose κ R2 does not
//! read). Declared values (docs/ctrl147_r2_prereg.md §2): z 3, min_iters 100, diag_z 2, every change
//! resets the cell's accumulator (`StepEvidence::Reset`; the CTRL-170 R3-Q fix adds the QUAD option
//! `KeepIntermediate`, step_evidence.rs).

use super::step_evidence::StepEvidence;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvidenceParams
{
	/// Commit when |S| / √Q ≥ z_commit.
	pub z_commit: f64,
	/// ...and the cell was visited in at least this many iterations since it last changed.
	pub min_iters: u32,
	/// The split-half diagnostic's selection threshold |z_half| ≥ diag_z.
	pub diag_z: f64,
	/// Compute the split-half diagnostic this iteration (a full ledger scan).
	pub diag: bool,
	/// What a commit that changes a cell does to its accumulator (step_evidence.rs).
	pub step: StepEvidence,
}

impl EvidenceParams
{
	pub const DECLARED: EvidenceParams = EvidenceParams { z_commit: 3.0, min_iters: 100, diag_z: 2.0, diag: false, step: StepEvidence::Reset };

	pub fn validate(&self) -> Result<(), String>
	{
		if !(self.z_commit.is_finite() && self.z_commit > 0.0) || !(self.diag_z.is_finite() && self.diag_z > 0.0)
		{
			return Err(format!("evidence writes: z_commit {} and diag_z {} must be finite and > 0", self.z_commit, self.diag_z));
		}
		if self.min_iters == 0
		{
			return Err("evidence writes: min_iters must be >= 1".into());
		}
		Ok(())
	}
}
