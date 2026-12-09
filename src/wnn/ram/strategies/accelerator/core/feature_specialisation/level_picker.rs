//! Which levels of ONE unit a quantum (or a top-up) takes.
//!
//! Plain unit: `k` of the free allowed levels, evenly spaced with a random phase (Stratified) or a
//! uniform subset (Random). Mirrored unit (centre c): the sign pair (c-1, c) first, then mirrored
//! pairs (c-1-d, c+d) chosen by the same spread over the distances d, then single levels for an odd
//! remainder or when no pair is left.

use super::draw::Draw;
use super::level_rules::LevelRules;
use super::specialisation_spec::LevelSpread;

pub struct LevelPicker<'a>
{
	rules: &'a LevelRules,
	unit: usize,
	size: usize,
	spread: LevelSpread,
}

impl<'a> LevelPicker<'a>
{
	pub fn new(rules: &'a LevelRules, unit: usize, size: usize, spread: LevelSpread) -> Self
	{
		Self { rules, unit, size, spread }
	}

	/// `k` levels not in `held` (fewer only when the unit runs out), ascending.
	pub fn pick(&self, held: &[usize], k: usize, draw: &mut impl Draw) -> Vec<usize>
	{
		let free: Vec<usize> = (0..self.size).filter(|&l| self.rules.allowed(self.unit, l) && !held.contains(&l)).collect();
		let mut picked = match self.rules.mirror_centre(self.unit)
		{
			Some(c) => self.mirrored(&free, c, k, draw),
			None => choose_levels(&free, k, self.spread, draw),
		};
		picked.sort_unstable();
		picked
	}

	fn mirrored(&self, free: &[usize], c: usize, k: usize, draw: &mut impl Draw) -> Vec<usize>
	{
		let mut picked: Vec<usize> = [c - 1, c].into_iter().filter(|l| free.contains(l)).take(k).collect();
		let pairs: Vec<(usize, usize)> = (1..c).filter(|&d| c + d < self.size).map(|d| (c - 1 - d, c + d)).filter(|(a, b)| free.contains(a) && free.contains(b)).collect();
		let n_pairs = ((k - picked.len()) / 2).min(pairs.len());
		let chosen = choose_levels(&(0..pairs.len()).collect::<Vec<_>>(), n_pairs, self.spread, draw);
		chosen.iter().for_each(|&i| picked.extend([pairs[i].0, pairs[i].1]));
		let singles: Vec<usize> = free.iter().copied().filter(|l| !picked.contains(l)).collect();
		let rest = k - picked.len();
		picked.extend(choose_levels(&singles, rest, self.spread, draw));
		picked
	}
}

/// `k` of the `free` levels (ascending input): evenly spaced with a random phase, or a uniform subset.
pub(super) fn choose_levels(free: &[usize], k: usize, spread: LevelSpread, draw: &mut impl Draw) -> Vec<usize>
{
	let (n, k) = (free.len(), k.min(free.len()));
	if k == 0
	{
		return Vec::new();
	}
	match spread
	{
		LevelSpread::Stratified =>
		{
			let phase = draw.below(n);
			(0..k).map(|i| free[(i * n + phase) / k]).collect()
		}
		LevelSpread::Random => uniform_subset(free, k, draw),
	}
}

/// Partial Fisher-Yates over a copy of `free`, returned in ascending order.
fn uniform_subset(free: &[usize], k: usize, draw: &mut impl Draw) -> Vec<usize>
{
	let mut pool = free.to_vec();
	for t in 0..k
	{
		let pick = t + draw.below(pool.len() - t);
		pool.swap(t, pick);
	}
	pool.truncate(k);
	pool.sort_unstable();
	pool
}
