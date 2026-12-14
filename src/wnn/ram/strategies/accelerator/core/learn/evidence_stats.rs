//! `EvidenceStats` — one R2 iteration's evidence statistics (beside the shared `RewardWriteStats`,
//! whose keys / committed / changed / cap / capped keep their R meaning).

use super::split_half_agreement::SplitHalfAgreement;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvidenceStats
{
	/// Cells ever visited (ledger size).
	pub ledger_cells: usize,
	/// This iteration's commit candidates (visited + last iteration's withheld).
	pub candidates: usize,
	/// The largest |z| among the candidates.
	pub max_z: f64,
	/// The split-half diagnostic, when asked for (EvidenceParams::diag).
	pub split_half: Option<SplitHalfAgreement>,
}
