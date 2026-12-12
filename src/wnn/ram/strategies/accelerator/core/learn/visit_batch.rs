//! `VisitBatch` — the cells one episode visited, row-major [row × units]: a row is one decision
//! (controller) or one sample (IDS); per row, every unit's address and its fired bit under the
//! exploration read. v1 is one layer (the rule trains the output layer only).

#[derive(Clone, Debug, Default, PartialEq)]
pub struct VisitBatch
{
	/// Units per row (the layer's neurons).
	pub units: usize,
	/// rows × units addresses.
	pub addrs: Vec<u64>,
	/// rows × units fired bits.
	pub fired: Vec<bool>,
}

impl VisitBatch
{
	/// An empty batch over `units` units.
	pub fn new(units: usize) -> VisitBatch
	{
		VisitBatch { units, addrs: Vec::new(), fired: Vec::new() }
	}

	/// Complete rows recorded.
	#[inline]
	pub fn rows(&self) -> usize
	{
		self.addrs.len() / self.units.max(1)
	}
}
