//! `BinaryCredit` (CTRL-170, docs/ctrl170_prereg.md section 16): WHICH cells of a bank a BINARY R3 decision credits.
//!
//!   * `Window` (the declared R3): only the cells between the antagonist targets of d − δ and d + δ, so an untrained
//!     bank (d = 0.5) can learn on 2δ·levels of its cells (8 of 64 at δ = 1/16) and the next levels wait for them.
//!   * `Bank`: every cell of the bank, E +σ and I −σ. The antagonist decode is linear in every cell, so the coin's
//!     evidence belongs to all of them (the reasoning of erratum E1, which opened QUAD's window).
//!
//! Both signs are credited on EVERY cell, also on one that cannot move that way: the ledger's z test needs an
//! eligibility of mean 0 over the coin. Crediting an unwritten (FALSE) cell only upward would add the plain advantage of
//! the moments it is visited in, and E and I would fill together with no direction. A passing cell already at its
//! commit value is counted `saturated` and is not written (ram_core::learn EvidenceCommit).

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BinaryCredit
{
	#[default]
	Window,
	Bank,
}

impl BinaryCredit
{
	pub(crate) fn parse(s: &str) -> Result<BinaryCredit, String>
	{
		match s
		{
			"window" => Ok(BinaryCredit::Window),
			"bank" => Ok(BinaryCredit::Bank),
			_ => Err(format!("binary_credit {s:?}: window | bank")),
		}
	}
}

/// `Bank`: one bank's `levels` cells credited E +`dir`, I −`dir`.
pub(crate) fn whole_bank_eligibility(levels: usize, dir: i8, elig: &mut Vec<i8>)
{
	elig.extend((0..levels).map(|l| if l < levels / 2 { dir } else { -dir }));
}
