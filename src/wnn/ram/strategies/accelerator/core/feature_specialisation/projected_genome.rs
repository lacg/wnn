//! Output of one quanta projection over a flat genome.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedGenome
{
	/// Per-neuron width after the repair (canonical, unpadded).
	pub widths: Vec<usize>,
	/// The concatenated per-neuron connections, laid out by `widths`.
	pub connections: Vec<i64>,
	/// Neurons whose connections changed: their cells must be dropped (the RF contract).
	pub changed: Vec<usize>,
}
