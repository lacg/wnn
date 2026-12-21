//! `IterationEvidence` — one R2 iteration's centred evidence per visited (unit, address), split by
//! the HALF of the pair it came from (half = pair index mod 2; both twins of a pair land in the same
//! half): per half the sum Σ x_e and the sum of squares Σ x_e² over the iteration's episodes e,
//! x_e = D·F − p_D·W (centered_eligibility.rs). Integer sums, so the episode order cannot move them.

use super::cell_store::CellStore;
use super::centered_eligibility::{centered_evidence, scaled_fire_prob};
use super::episode_evidence::EpisodeEvidence;
use super::explore_read::ExploreRead;
use super::signed_episode_evidence::SignedEpisodeEvidence;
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
		let mut it = IterationEvidence::default();
		for (j, ep) in episodes.iter().enumerate()
		{
			for (&(n, addr), &(f, w)) in &ep.cells
			{
				let pd = *p_scaled.entry((n, addr)).or_insert_with(|| scaled_fire_prob(explore.fire_prob(store.read(n, addr), mode)));
				it.add(j, (n, addr), centered_evidence(f, w, pd));
			}
		}
		it
	}

	/// CTRL-170 R3: merge the iteration's episodes whose evidence is ALREADY centred (the signed
	/// eligibility of an antithetic perturbation coin has mean 0 under the null by construction, so
	/// no fire probability is read). Episodes 2i and 2i + 1 are the twins of pair i.
	///
	/// ONE sample per PAIR (x = x_twin0 + x_twin1), not per episode: the twins fly the same coin with
	/// opposite signs, so both the eligibility and the twin advantage flip and the two episodes carry
	/// the SAME evidence (identical while both fly). Counting them as two samples would inflate
	/// z = S / √Q by √2 and the commit test would run at |z| ≥ 2.1, not 3.
	pub fn from_signed(episodes: &[SignedEpisodeEvidence]) -> IterationEvidence
	{
		let mut it = IterationEvidence::default();
		for (i, pair) in episodes.chunks(2).enumerate()
		{
			let mut x: FxHashMap<(u32, u64), i64> = FxHashMap::default();
			for ep in pair
			{
				for (&key, &v) in &ep.cells
				{
					*x.entry(key).or_insert(0) += v;
				}
			}
			for (key, v) in x
			{
				it.add(2 * i, key, v);
			}
		}
		it
	}

	/// Fold one episode's evidence `x` of cell `key` into its pair half (episode `j`).
	fn add(&mut self, j: usize, key: (u32, u64), x: i64)
	{
		let half = (j / 2) % 2;
		let c = self.cells.entry(key).or_default();
		c.half_sum[half] += x;
		c.half_sq[half] += (x as i128 * x as i128) as u128;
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
