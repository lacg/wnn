//! CTRL-147 arm R2 (ABI 93): the Python handle on one training run's `ram_core::learn::EvidenceLedger`
//! — R2's evidence persists across iterations, so the trainer (wnn/control/reward_write_trainer.py)
//! creates ONE ledger per run and hands it to every `reward_write_iteration_accumulate` call.

use pyo3::prelude::*;
use ram_core::learn::EvidenceLedger;

#[pyclass(module = "ram_controller")]
#[derive(Default)]
pub struct RewardEvidenceLedger
{
	pub(crate) ledger: EvidenceLedger,
}

#[pymethods]
impl RewardEvidenceLedger
{
	/// An empty ledger (a fresh run).
	#[new]
	fn py_new() -> RewardEvidenceLedger
	{
		RewardEvidenceLedger::default()
	}

	/// Cells ever visited.
	#[getter]
	fn cells(&self) -> usize
	{
		self.ledger.len()
	}

	/// Cells the last commit's D8 cap withheld (next iteration's extra candidates).
	#[getter]
	fn pending(&self) -> usize
	{
		self.ledger.pending().len()
	}

	/// The split-half diagnostic over the whole ledger at selection threshold `diag_z`:
	/// (tests, agree, agreement, heldout_z, signal_present).
	fn split_half(&self, diag_z: f64) -> (u64, u64, f64, f64, bool)
	{
		let s = self.ledger.split_half(diag_z);
		(s.tests, s.agree, s.agreement(), s.heldout_z(), s.signal_present())
	}
}
