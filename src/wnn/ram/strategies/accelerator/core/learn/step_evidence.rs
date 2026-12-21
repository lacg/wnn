//! `StepEvidence` — what a commit that CHANGES a cell does to the cell's commit accumulator (CTRL-170
//! R3-Q fix, 21/12/2026; docs/ctrl170_prereg.md erratum E1 §3).
//!
//!   * `Reset` (the declared R2 rule, docs/ctrl147_r2_prereg.md §2): every change drops S, Q and n —
//!     the evidence was gathered under the old cell value, so the new value earns its own. A QUAD
//!     swing FALSE → TRUE then costs three commits, each after a fresh `min_iters` visits.
//!   * `KeepIntermediate`: a QUAD step that leaves the cell able to move FURTHER the same way (an
//!     intermediate lattice step) keeps the accumulator; a step that reaches the end of the lattice
//!     resets it (so moving back needs new evidence, exactly as the BINARY overwrite). Defensible
//!     because the antagonist decode is LINEAR in every cell weight: the credited question "should
//!     this cell's weight go up?" is the same question one lattice step later.
//!
//! BINARY: every change reaches the end of its 1-bit lattice, so both policies reset — identical.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StepEvidence
{
	#[default]
	Reset,
	KeepIntermediate,
}

impl StepEvidence
{
	/// Parse the wire name (`reset` | `keep`).
	pub fn parse(name: &str) -> Result<StepEvidence, String>
	{
		match name
		{
			"reset" => Ok(StepEvidence::Reset),
			"keep" => Ok(StepEvidence::KeepIntermediate),
			_ => Err(format!("step_evidence {name:?}: one of \"reset\", \"keep\"")),
		}
	}

	/// The wire name.
	pub fn name(self) -> &'static str
	{
		match self
		{
			StepEvidence::Reset => "reset",
			StepEvidence::KeepIntermediate => "keep",
		}
	}

	/// Whether a change that leaves the cell able to move further the same way (`intermediate`)
	/// drops the accumulator.
	#[inline]
	pub fn resets(self, intermediate: bool) -> bool
	{
		self == StepEvidence::Reset || !intermediate
	}
}
