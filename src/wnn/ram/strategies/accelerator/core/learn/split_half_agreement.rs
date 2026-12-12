//! `SplitHalfAgreement` — R2's built-in learning-signal diagnostic (docs/ctrl147_r2_prereg.md §4).
//!
//! Every cell keeps its evidence split by pair half (even pairs / odd pairs: independent episodes).
//! A cell is SELECTED on one half when that half's |z_half| ≥ `diag_z`, and then TESTED on the other
//! half (both directions, so a cell can count twice). Selecting on one half and reading the other
//! keeps the read free of selection bias (selecting on the total would force agreement):
//!
//!   * `agreement`  = the fraction of tests whose held-out half has the selected half's sign
//!                    (tests with a held-out sum of exactly 0 are not counted);
//!   * `heldout_z`  = Σ sign(S_sel)·S_test / √(Σ Q_test) — the held-out evidence in SD units.
//!                    Under "no per-cell signal" every held-out x_e has mean 0, so this is ≈ N(0, 1)
//!                    EXACTLY in the mean; the sign agreement can sit slightly off 0.5 under the null
//!                    when a held-out half has few, skewed (p ≠ ½) terms, which is why the z is the test
//!                    and the agreement the effect size.
//!
//! Integer accumulators: the read is order-free.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SplitHalfAgreement
{
	/// Selected (cell, direction) tests with a non-zero held-out sum.
	pub tests: u64,
	/// Of those, the tests whose held-out sign agreed.
	pub agree: u64,
	/// Σ sign(S_sel)·S_test.
	pub heldout_sum: i128,
	/// Σ Q_test.
	pub heldout_sq: u128,
}

impl SplitHalfAgreement
{
	/// Count one cell's two tests (halves (sum, sq) as stored).
	pub fn add_cell(&mut self, half_sum: [i64; 2], half_sq: [u128; 2], diag_z: f64)
	{
		for (sel, test) in [(0usize, 1usize), (1, 0)]
		{
			let (s, q) = (half_sum[sel], half_sq[sel]);
			if q == 0 || s == 0 || (s as f64) * (s as f64) < diag_z * diag_z * q as f64
			{
				continue;
			}
			let sign = s.signum() as i128;
			self.heldout_sum += sign * half_sum[test] as i128;
			self.heldout_sq += half_sq[test];
			if half_sum[test] != 0
			{
				self.tests += 1;
				self.agree += (half_sum[test].signum() == s.signum()) as u64;
			}
		}
	}

	/// The held-out sign agreement (NaN with no tests).
	pub fn agreement(&self) -> f64
	{
		if self.tests == 0
		{
			return f64::NAN;
		}
		self.agree as f64 / self.tests as f64
	}

	/// The held-out evidence in SD units (0 with no held-out variance).
	pub fn heldout_z(&self) -> f64
	{
		if self.heldout_sq == 0
		{
			return 0.0;
		}
		self.heldout_sum as f64 / (self.heldout_sq as f64).sqrt()
	}

	/// The pre-registered "learning signal present" (prereg §4): held-out z ≥ 3 AND agreement ≥ 0.55.
	pub fn signal_present(&self) -> bool
	{
		self.heldout_z() >= 3.0 && self.agreement() >= 0.55
	}
}
