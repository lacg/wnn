//! `ExportCellStore` — the IDS side of `ram_core::learn::CellStore`: the cells of one trained
//! `GenomeExport` by (unit, address), with the reward-write commits held in an OVERLAY until
//! `materialize` writes them into the export (sparse ranges merged, dense words + coverage set).
//! The export itself stays untouched while the rule runs, so every episode of an iteration reads
//! the same frozen memory (base + the overlay of the earlier iterations).

use super::unit_map::UnitMap;
use crate::adaptive::GenomeExport;
use ram_core::learn::CellStore;
use ram_core::neuron_memory::{BITS_PER_CELL, CELLS_PER_WORD, CELL_MASK};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;

pub(crate) type CellOverlay = FxHashMap<(u32, u64), u8>;

pub(crate) struct ExportCellStore<'a>
{
	export: &'a GenomeExport,
	units: &'a UnitMap,
	overlay: CellOverlay,
	memory_mode: u8,
	/// The unwritten cell (a sparse miss): the mode's default, never the coverage-aware 0.
	unwritten: u8,
}

impl<'a> ExportCellStore<'a>
{
	pub fn new(export: &'a GenomeExport, units: &'a UnitMap, memory_mode: u8) -> ExportCellStore<'a>
	{
		let unwritten = ram_core::metal_sparse::default_cell_for_mode(memory_mode) as u8;
		ExportCellStore { export, units, overlay: CellOverlay::default(), memory_mode, unwritten }
	}

	pub fn overlay(&self) -> &CellOverlay
	{
		&self.overlay
	}

	pub fn into_overlay(self) -> CellOverlay
	{
		self.overlay
	}

	/// The STORED cell of `unit` at `addr` in the export (no overlay).
	fn base(&self, unit: u32, addr: u64) -> u8
	{
		let site = self.units.site(unit as usize);
		let (is_sparse, sub, _) = &self.export.group_info[site.group];
		if *is_sparse
		{
			return self.export.sparse_exports[*sub].lookup(site.slot, addr, self.unwritten);
		}
		let words_per_neuron = self.export.groups[site.group].words_per_neuron;
		crate::adaptive::read_cell(&self.export.dense_exports[*sub], site.slot, addr as usize, words_per_neuron) as u8
	}
}

impl CellStore for ExportCellStore<'_>
{
	fn read(&self, unit: u32, addr: u64) -> u8
	{
		self.overlay.get(&(unit, addr)).copied().unwrap_or_else(|| self.base(unit, addr))
	}

	fn write(&mut self, unit: u32, addr: u64, value: u8)
	{
		self.overlay.insert((unit, addr), value);
	}

	fn memory_mode(&self) -> u8
	{
		self.memory_mode
	}
}

/// Write `overlay` into `export`: every member site of each written unit gets the cell (sparse:
/// the slot's sorted range merged with its writes, a written key replacing the stored one;
/// dense: the packed cell and its coverage bit). Deterministic: one value per (slot, address).
pub(crate) fn materialize(export: &mut GenomeExport, units: &UnitMap, overlay: &CellOverlay)
{
	// (sparse sub-export) → slot → address → cell, all ordered.
	let mut by_unit: FxHashMap<u32, Vec<(u64, u8)>> = FxHashMap::default();
	for (&(u, a), &v) in overlay
	{
		by_unit.entry(u).or_default().push((a, v));
	}
	let mut sparse: BTreeMap<usize, BTreeMap<usize, BTreeMap<u64, u8>>> = BTreeMap::new();
	for (l, site) in units.sites.iter().enumerate()
	{
		let Some(writes) = by_unit.get(&units.unit_of[l])
		else
		{
			continue;
		};
		let (is_sparse, sub) = (export.group_info[site.group].0, export.group_info[site.group].1);
		if is_sparse
		{
			sparse.entry(sub).or_default().entry(site.slot).or_default().extend(writes.iter().copied());
			continue;
		}
		let group = &export.groups[site.group];
		let (wpn, per_neuron) = (group.words_per_neuron, 1usize << group.bits);
		for &(addr, v) in writes
		{
			write_dense(export, sub, site.slot, addr as usize, v, wpn, per_neuron);
		}
	}
	for (sub, slots) in sparse
	{
		let old = &export.sparse_exports[sub];
		let merged: Vec<(Vec<u64>, Vec<u8>)> = (0..old.num_neurons)
			.map(|slot| merge_range(old.neuron_range(slot), slots.get(&slot)))
			.collect();
		export.sparse_exports[sub] =
			ram_core::sparse_gpu_export::SparseGpuExport::from_ranges(merged.iter().map(|(k, v)| (&k[..], &v[..])));
	}
}

/// One sparse slot's sorted range with `writes` applied (a written key replaces the stored cell).
fn merge_range((keys, values): (&[u64], &[u8]), writes: Option<&BTreeMap<u64, u8>>) -> (Vec<u64>, Vec<u8>)
{
	let Some(w) = writes
	else
	{
		return (keys.to_vec(), values.to_vec());
	};
	let mut cells: BTreeMap<u64, u8> = keys.iter().copied().zip(values.iter().copied()).collect();
	cells.extend(w.iter().map(|(&a, &v)| (a, v)));
	cells.into_iter().unzip()
}

fn write_dense(export: &mut GenomeExport, sub: usize, slot: usize, addr: usize, v: u8, wpn: usize, per_neuron: usize)
{
	let word = &mut export.dense_exports[sub][slot * wpn + addr / CELLS_PER_WORD];
	let shift = (addr % CELLS_PER_WORD) * BITS_PER_CELL;
	*word = (*word & !(CELL_MASK << shift)) | ((v as i64 & CELL_MASK) << shift);
	if let Some(coverage) = export.dense_coverage.get_mut(sub).filter(|c| !c.is_empty())
	{
		let idx = slot * per_neuron + addr;
		coverage[idx / 64] |= 1u64 << (idx % 64);
	}
}
