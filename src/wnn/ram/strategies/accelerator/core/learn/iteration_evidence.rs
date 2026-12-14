//! `IterationEvidence` — one R2 iteration's centred evidence per visited (unit, address), split by
//! the HALF of the pair it came from (half = pair index mod 2; both twins of a pair land in the same
//! half): per half the sum Σ x_e and the sum of squares Σ x_e² over the iteration's episodes e,
//! x_e = D·F − p_D·W (centered_eligibility.rs). Integer sums, so the episode order cannot move them.

use super::cell_store::CellStore;
use super::centered_eligibility::{centered_evidence, scaled_fire_prob};
use super::episode_evidence::EpisodeEvidence;
use super::explore_read::ExploreRead;
use rustc_hash::FxHashMap;

/// One cell's evidence of one iteration: per half (sum, sum of squares).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellIterEvidence
{
	pub half_sum: [i64; 2],
	pub half_sq: [u128; 2],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct IterationEvidence
{
	pub cells: FxHashMap<(u32, u64), CellIterEvidence>,
}

impl IterationEvidence
{
	/// Merge the iteration's episodes (episode j = pair j / 2) under the read `explore` of the
	/// FROZEN `store` — each visited cell's fire probability is read once.
	pub fn merge(episodes: &[EpisodeEvidence], store: &impl CellStore, explore: &ExploreRead) -> IterationEvidence
	{
		let mode = store.memory_mode();
		let mut p_scaled: FxHashMap<(u32, u64), i64> = FxHashMap::default();
		let mut cells: FxHashMap<(u32, u64), CellIterEvidence> = FxHashMap::default();
		for (j, ep) in episodes.iter().enumerate()
		{
			let half = (j / 2) % 2;
			for (&(n, addr), &(f, w)) in &ep.cells
			{
				let pd = *p_scaled.entry((n, addr)).or_insert_with(|| scaled_fire_prob(explore.fire_prob(store.read(n, addr), mode)));
				let x = centered_evidence(f, w, pd);
				let c = cells.entry((n, addr)).or_default();
				c.half_sum[half] += x;
				c.half_sq[half] += (x as i128 * x as i128) as u128;
			}
		}
		IterationEvidence { cells }
	}

	/// Cells visited in the iteration.
	pub fn len(&self) -> usize
	{
		self.cells.len()
	}

	pub fn is_empty(&self) -> bool
	{
		self.cells.is_empty()
	}
}
