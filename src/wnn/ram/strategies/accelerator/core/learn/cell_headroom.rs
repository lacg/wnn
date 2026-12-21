//! `can_move` — whether one commit step can still move a cell toward a signed direction (CTRL-170
//! R3-Q fix, 21/12/2026): the cell's WEIGHT (`neuron_memory::cell_to_weight`, the read every CPU path
//! shares) is below the mode's fully-TRUE weight (dir > 0) or above its fully-FALSE weight (dir < 0).
//! A cell that cannot move is SATURATED in that direction: crediting it is evidence no commit can act
//! on (the R3-Q defect: the QUAD eligibility window credited saturated cells only).

use crate::cell_mode::CellMode;
use crate::neuron_memory::{cell_to_weight, PLN_U_EXPECTED};

/// The read weight of `cell` under `mode` (the empty value only matters to the ternary modes).
#[inline]
fn weight(cell: u8, mode: u8) -> f32
{
	cell_to_weight(cell as i64, mode, PLN_U_EXPECTED)
}

/// Whether a commit toward sign(`dir`) can still change `cell` (0 = no direction: false).
#[inline]
pub fn can_move(cell: u8, mode: u8, dir: i8) -> bool
{
	let cm = CellMode::of(mode);
	match dir.signum()
	{
		1 => weight(cell, mode) < weight(cm.true_cell(), mode),
		-1 => weight(cell, mode) > weight(cm.false_cell(), mode),
		_ => false,
	}
}
