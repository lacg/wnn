//! What a SPECIALIST does when no new unit clears the correlation floor (WNN-11 P1b; Luiz flies
//! the variants in order: min width 12, DeepenFirst, Spill).

/// The specialist's fallback when every correlated (C >= floor) unit is held or does not fit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpillPolicy
{
	/// Take the best available unit below the floor (the P1 rule, the default): the neuron
	/// reaches `min_bits` with uncorrelated units and its DERIVED role may become generalist.
	#[default]
	Spill,
	/// First add levels to the units the neuron already holds, up to their allowed ladder (a
	/// specialist's held units are its correlated set); spill only when every held unit is at its
	/// full ladder (or the cap is reached). The neuron stays coherent and resolves its features
	/// more finely instead of diluting them.
	DeepenFirst,
}
