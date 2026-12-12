//! `CellStore` — a learning rule's ONLY coupling to a substrate's memory: one layer's cells by
//! (unit, address), and the layer's memory mode. Unwritten cells read as the mode's default.

pub trait CellStore
{
	/// The cell at (`unit`, `addr`) — the mode's unwritten default when never written.
	fn read(&self, unit: u32, addr: u64) -> u8;

	/// Set the cell at (`unit`, `addr`) to `value` (a mode-native cell).
	fn write(&mut self, unit: u32, addr: u64, value: u8);

	/// The layer's memory mode (the `neuron_memory` wire code).
	fn memory_mode(&self) -> u8;
}
