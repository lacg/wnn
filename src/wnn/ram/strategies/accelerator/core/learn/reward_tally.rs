//! `RewardTally` — the ORDER-FREE evidence of one reward-write iteration: per visited (unit,
//! address) the signed integer sum of VoteShare::MAJORITY.delta(toward, w), toward = fired bit
//! XOR (A < 0), w = vote_weight(A / sd). An integer sum, so the episode order, the thread count and
//! the row order cannot move it. Every VISITED cell is a key (a zero-weight visit adds 0), so
//! `len()` is the number of cells visited (the D8 cap's base).

use super::credit::vote_weight;
use super::visit_batch::VisitBatch;
use crate::vote_share::VoteShare;
use rustc_hash::FxHashMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RewardTally
{
	nets: FxHashMap<(u32, u64), i64>,
}

impl RewardTally
{
	pub fn new() -> RewardTally
	{
		RewardTally::default()
	}

	/// Tally one episode's visits under its per-row advantages `adv` (normalised by `sd`).
	pub fn add(&mut self, visits: &VisitBatch, adv: &[f64], sd: f64, w_scale: f64, w_max: u32)
	{
		let units = visits.units;
		for (t, &a) in adv.iter().enumerate()
		{
			let w = vote_weight(a / sd, w_scale, w_max);
			let row = t * units;
			for n in 0..units
			{
				let e = self.nets.entry((n as u32, visits.addrs[row + n])).or_insert(0);
				if w > 0
				{
					let toward = visits.fired[row + n] ^ (a < 0.0);
					*e += VoteShare::MAJORITY.delta(toward, w) as i64;
				}
			}
		}
	}

	/// Add another tally's sums (integer addition — order-free).
	pub fn merge(&mut self, other: RewardTally)
	{
		for (k, v) in other.nets
		{
			*self.nets.entry(k).or_insert(0) += v;
		}
	}

	/// Set one cell's net directly (tests, and substrates that build evidence themselves).
	pub fn insert(&mut self, unit: u32, addr: u64, net: i64)
	{
		self.nets.insert((unit, addr), net);
	}

	/// The net of (`unit`, `addr`), None when never visited.
	pub fn net(&self, unit: u32, addr: u64) -> Option<i64>
	{
		self.nets.get(&(unit, addr)).copied()
	}

	/// Cells visited.
	pub fn len(&self) -> usize
	{
		self.nets.len()
	}

	pub fn is_empty(&self) -> bool
	{
		self.nets.is_empty()
	}

	/// ((unit, addr), net) in arbitrary order (callers must not depend on it).
	pub fn iter(&self) -> impl Iterator<Item = ((u32, u64), i64)> + '_
	{
		self.nets.iter().map(|(&k, &v)| (k, v))
	}
}
