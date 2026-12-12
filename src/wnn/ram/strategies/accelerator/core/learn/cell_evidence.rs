//! `CellEvidence` — one cell's PERSISTENT R2 evidence (docs/ctrl147_r2_prereg.md §2).
//!
//!   * the COMMIT accumulator: S = Σ x_e, Q = Σ x_e² over every episode e since the cell last
//!     changed, and n = the iterations that visited it since then. z = S / √Q is the
//!     self-normalised evidence: under "the cell does not matter" every x_e has conditional mean 0
//!     (centred eligibility), so √Q estimates the SD of S and z ~ N(0, 1). Reset to 0 when — and only
//!     when — a commit CHANGES the cell (its fire probability moved, so the old evidence was about
//!     another cell); no decay otherwise.
//!   * the DIAGNOSTIC halves: S and Q per pair half (even / odd pairs), NEVER reset — the split-half
//!     read (split_half_agreement.rs) needs the full history of the cell.

use super::iteration_evidence::CellIterEvidence;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellEvidence
{
	pub sum: i64,
	pub sq: u128,
	pub iters: u32,
	pub half_sum: [i64; 2],
	pub half_sq: [u128; 2],
}

impl CellEvidence
{
	/// Fold one iteration's evidence in.
	pub fn absorb(&mut self, it: &CellIterEvidence)
	{
		for h in 0..2
		{
			self.sum += it.half_sum[h];
			self.sq += it.half_sq[h];
			self.half_sum[h] += it.half_sum[h];
			self.half_sq[h] += it.half_sq[h];
		}
		self.iters += 1;
	}

	/// z² = S² / Q of the commit accumulator (0 when Q = 0) — a pure function of the integers.
	#[inline]
	pub fn z2(&self) -> f64
	{
		if self.sq == 0
		{
			return 0.0;
		}
		let s = self.sum as f64;
		s * s / self.sq as f64
	}

	/// The R2 commit test: n ≥ `min_iters` and |z| ≥ `z_commit`.
	#[inline]
	pub fn passes(&self, z_commit: f64, min_iters: u32) -> bool
	{
		self.iters >= min_iters && self.sq > 0 && self.z2() >= z_commit * z_commit
	}

	/// A commit changed the cell: drop the commit accumulator (the diagnostic halves stay).
	pub fn reset_commit(&mut self)
	{
		self.sum = 0;
		self.sq = 0;
		self.iters = 0;
	}
}
