//! Recorded rows for the dependence measures: raw feature values and the per-bank target (the
//! teacher's label) of the same row. Built host side from controller DAgger/student records or
//! IDS train-fold rows (never val/test); nothing here names a feature or a bank.

#[derive(Clone, Debug)]
pub struct TraceRecords
{
	/// Row-major `n_rows x n_feats` raw feature values.
	pub values: Vec<f32>,
	/// Row-major `n_rows x n_banks` targets (y per output bank; one bank = one target column).
	pub labels: Vec<f32>,
	pub n_rows: usize,
	pub n_feats: usize,
	pub n_banks: usize,
}

impl TraceRecords
{
	pub fn validate(&self) -> Result<(), String>
	{
		if self.n_rows == 0 || self.n_feats == 0
		{
			return Err("trace records: need >= 1 row and >= 1 feature".into());
		}
		if self.values.len() != self.n_rows * self.n_feats || self.labels.len() != self.n_rows * self.n_banks
		{
			return Err(format!(
				"trace records: {} values / {} labels for {} rows x {} feats / {} banks",
				self.values.len(),
				self.labels.len(),
				self.n_rows,
				self.n_feats,
				self.n_banks
			));
		}
		if self.values.iter().chain(&self.labels).any(|v| !v.is_finite())
		{
			return Err("trace records: non-finite value".into());
		}
		Ok(())
	}

	/// Column `f` of the feature values.
	pub fn feature(&self, f: usize) -> Vec<f32>
	{
		(0..self.n_rows).map(|r| self.values[r * self.n_feats + f]).collect()
	}

	/// Column `k` of the labels.
	pub fn label(&self, k: usize) -> Vec<f32>
	{
		(0..self.n_rows).map(|r| self.labels[r * self.n_banks + k]).collect()
	}
}
