//! `VisitSampler` — draws universe cells in proportion to their visit counts at the last capture
//! (design §3: mutating unvisited cells is neutral drift across 10⁶ dimensions). Built once per
//! universe (a cumulative sum), so a pick is one counter-RNG draw and a binary search.

use super::address_universe::AddressUniverse;
use super::variation_key::VariationKey;

#[derive(Clone, Debug, Default)]
pub struct VisitSampler
{
	cum: Vec<u64>,
}

impl VisitSampler
{
	pub fn new(u: &AddressUniverse) -> VisitSampler
	{
		let mut acc = 0u64;
		VisitSampler {
			cum: u
				.visits()
				.iter()
				.map(|&v| {
					acc += v as u64;
					acc
				})
				.collect(),
		}
	}

	/// Total visit weight (0 ⇒ nothing can be drawn).
	pub fn total(&self) -> u64
	{
		self.cum.last().copied().unwrap_or(0)
	}

	/// The cell of pick `j` under `key`.
	pub fn pick(&self, key: &VariationKey, j: u64) -> Option<usize>
	{
		let t = self.total();
		if t == 0
		{
			return None;
		}
		let x = key.below(t, VariationKey::LAYER_PICK, j);
		Some(self.cum.partition_point(|&c| c <= x))
	}

	/// The distinct cells of picks 0..k, ascending (a cell drawn twice mutates once).
	pub fn picks(&self, key: &VariationKey, k: usize) -> Vec<usize>
	{
		let mut v: Vec<usize> = (0..k as u64).filter_map(|j| self.pick(key, j)).collect();
		v.sort_unstable();
		v.dedup();
		v
	}
}
