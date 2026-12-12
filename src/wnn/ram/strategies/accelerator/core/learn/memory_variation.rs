//! Arm G's variation operators over `MemoryGenome`s that share one `AddressUniverse` (design §3):
//!
//!   * `variation_mode` — the cell modes G varies: the QUAD family (one ±1 lattice step through
//!     the shared `cell_write::quad_step`, clamped to 0..3) and BINARY (the 1-bit flip); any other
//!     mode is refused (loud, never a silent default);
//!   * `mutate_visit_weighted` — k cells drawn in proportion to the last capture's visits
//!     (`VisitSampler`), each distinct pick mutated once; the QUAD direction is keyed on the cell;
//!   * `crossover_uniform` — per-cell coin between two parents (the universe is shared, so the cell
//!     index IS the (unit, address) key: this is `memory_crossover_keyed` on aligned universes);
//!   * `random_genome` — uniform cell values in the mode's lattice (the random-cell controllers
//!     that seed U₀).
//!
//! Every draw is counter-RNG keyed (`VariationKey`): a pure function of (seed, generation, genome,
//! cell). Every result stays in the mode's lattice (QUAD 0..=3, BINARY {0, 1}).

use super::memory_genome::MemoryGenome;
use super::variation_key::VariationKey;
use super::visit_sampler::VisitSampler;
use crate::cell_mode::CellMode;
use crate::cell_write::quad_step;

/// The cell modes arm G varies (module doc).
pub fn variation_mode(memory_mode: u8) -> Result<CellMode, String>
{
	match CellMode::from_u8(memory_mode)
	{
		Some(m) if m.uses_oi_counters() || m == CellMode::Binary => Ok(m),
		Some(m) => Err(format!("GA-Memory v2: cell mode {m} has no variation operator (QUAD family or BINARY)")),
		None => Err(format!("GA-Memory v2: unknown memory mode {memory_mode}")),
	}
}

/// One mutation of `cell` in `mode` (`up` = the QUAD direction).
#[inline]
pub fn mutate_cell(cell: u8, mode: CellMode, up: bool) -> u8
{
	if mode == CellMode::Binary
	{
		1 - (cell & 1)
	}
	else
	{
		quad_step(cell, up)
	}
}

/// Mutate `k` visit-weighted cells of `g` (module doc). Returns the mutated cell indices (the
/// distinct picks; a clamped QUAD step that cannot move is still listed — it was tried).
pub fn mutate_visit_weighted(g: &mut MemoryGenome, sampler: &VisitSampler, k: usize, mode: CellMode, key: VariationKey) -> Vec<usize>
{
	let picks = sampler.picks(&key, k);
	for &i in &picks
	{
		let up = key.uniform(VariationKey::LAYER_DIRECTION, i as u64) < 0.5;
		g.values[i] = mutate_cell(g.values[i], mode, up);
	}
	picks
}

/// Per-cell uniform crossover of two genomes on one universe.
pub fn crossover_uniform(a: &MemoryGenome, b: &MemoryGenome, key: VariationKey) -> MemoryGenome
{
	assert_eq!(a.len(), b.len(), "crossover: parents on different universes");
	MemoryGenome {
		values: a
			.values
			.iter()
			.zip(&b.values)
			.enumerate()
			.map(|(i, (&x, &y))| if key.uniform(VariationKey::LAYER_CROSS, i as u64) < 0.5 { x } else { y })
			.collect(),
	}
}

/// `n` uniform cells in `mode`'s lattice.
pub fn random_genome(n: usize, mode: CellMode, key: VariationKey) -> MemoryGenome
{
	let hi = if mode == CellMode::Binary { 2 } else { 4 };
	MemoryGenome { values: (0..n).map(|i| key.below(hi, VariationKey::LAYER_RANDOM, i as u64) as u8).collect() }
}
