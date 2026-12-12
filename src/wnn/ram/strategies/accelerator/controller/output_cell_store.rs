//! WNN-15 a1: the controller's OUTPUT layer as a `ram_core::learn::CellStore` — what the
//! reward-write rule commits into. Reads the cell or the mode's unwritten default; writes go
//! through the controller's own output-cell writer (interior mutability, so a shared
//! `&WnnController` — the PyRef the trainer holds — is enough).

use crate::controller::WnnController;
use ram_core::learn::CellStore;

pub(crate) struct OutputCellStore<'a>
{
	pub(crate) c: &'a WnnController,
}

impl CellStore for OutputCellStore<'_>
{
	fn read(&self, unit: u32, addr: u64) -> u8
	{
		self.c.output_cell_or_default(unit as usize, addr)
	}

	fn write(&mut self, unit: u32, addr: u64, value: u8)
	{
		self.c.write_output_cell_internal(unit as usize, addr, value);
	}

	fn memory_mode(&self) -> u8
	{
		self.c.memory_mode_u8()
	}
}
