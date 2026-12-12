//! `IdsRewardEnv` — the IDS side of `ram_core::learn::RewardEnv`. An episode is
//! `rows_per_episode` TRAIN rows drawn (with replacement, counter RNG keyed by the episode seed)
//! from the rows the genome was just trained on; the twins of a pair read the SAME rows with
//! different exploration coins, so the twin advantage is the coin's effect only. Per row every
//! unit reads its effective cell (frozen export + overlay) through the core `ExploreRead`; a
//! cluster's score is the fired fraction of its logical neurons; the decision is the production
//! one (single cluster: score ≥ τ → class 1; K clusters: the LAST max, as `max_by`); the row's
//! reward is −cost[true][decision]. γ = 0: one decision per row, no temporal credit.

use super::export_cell_store::CellOverlay;
use super::unit_map::UnitMap;
use crate::adaptive::GenomeExport;
use ram_core::counter_rng::below;
use ram_core::learn::{EpisodeOutcome, ExploreRead, RewardEnv, RewardTrace};
use ram_core::packed_bits::PackedBits;
use rayon::prelude::*;

pub(crate) struct IdsRewardEnv<'a>
{
	pub export: &'a GenomeExport,
	pub units: &'a UnitMap,
	/// The commits of the earlier iterations (the frozen memory = export + overlay).
	pub overlay: &'a CellOverlay,
	pub rows: &'a PackedBits,
	pub targets: &'a [i64],
	pub memory_mode: u8,
	pub coverage_aware: bool,
	/// K × K, row = true class.
	pub cost: &'a [f64],
	pub num_classes: usize,
	/// Single-cluster decision threshold (unused with K clusters).
	pub threshold: f64,
	pub rows_per_episode: usize,
}

/// One explored row: every unit's address and fired bit, and the row's reward.
struct RowRead
{
	addrs: Vec<u64>,
	fired: Vec<bool>,
	reward: f32,
}

impl IdsRewardEnv<'_>
{
	/// counter_rng layer of the IDS exploration coin ("IR").
	pub const CHANNEL_EXPLORE: u64 = 0x4952;
	/// counter_rng layer of an episode's row draw ("ID").
	pub const LAYER_ROWS: u64 = 0x4944;

	fn read_row(&self, row: usize, t: u32, explore: &ExploreRead) -> RowRead
	{
		let bytes = self.rows.packed_row(row);
		let miss = ram_core::metal_sparse::default_cell_for_coverage(self.memory_mode, self.coverage_aware) as u8;
		let units = self.units.units();
		let (mut addrs, mut fired) = (Vec::with_capacity(units), Vec::with_capacity(units));
		for u in 0..units
		{
			let site = self.units.site(u);
			let addr = self.export.site_address(site, bytes);
			let cell = match self.overlay.get(&(u as u32, addr as u64))
			{
				Some(&c) => c,
				None => self.export.effective_cell_at(site, addr, miss, self.coverage_aware),
			};
			addrs.push(addr as u64);
			fired.push(explore.fired(cell, self.memory_mode, t, u));
		}
		let pred = self.decide(&fired);
		let truth = self.targets[row] as usize;
		RowRead { addrs, fired, reward: -(self.cost[truth * self.num_classes + pred] as f32) }
	}

	/// The production decision over the fired bits (logical neurons read their unit's bit).
	fn decide(&self, fired: &[bool]) -> usize
	{
		let mut l = 0usize;
		let scores: Vec<f64> = self
			.units
			.neurons_per_cluster
			.iter()
			.map(|&n| {
				let on = (l..l + n).filter(|&j| fired[self.units.unit_of[j] as usize]).count();
				l += n;
				on as f64 / n.max(1) as f64
			})
			.collect();
		if scores.len() == 1
		{
			return (scores[0] >= self.threshold) as usize;
		}
		let mut best = 0usize;
		for (c, &s) in scores.iter().enumerate()
		{
			if s >= scores[best]
			{
				best = c;
			}
		}
		best
	}
}

impl RewardEnv for IdsRewardEnv<'_>
{
	fn explore_channel(&self) -> u64
	{
		Self::CHANNEL_EXPLORE
	}

	fn rollout(&self, episode_seed: u64, explore: ExploreRead) -> (EpisodeOutcome, RewardTrace)
	{
		let n = self.targets.len() as u64;
		let reads: Vec<RowRead> = (0..self.rows_per_episode)
			.into_par_iter()
			.map(|t| {
				let row = below(n, episode_seed, 0, 0, Self::LAYER_ROWS, t as u64, 0) as usize;
				self.read_row(row, t as u32, &explore)
			})
			.collect();
		let mut trace = RewardTrace::new(self.units.units());
		let mut ret = 0.0f64;
		for r in reads
		{
			trace.visits.addrs.extend(r.addrs);
			trace.visits.fired.extend(r.fired);
			trace.rewards.push(r.reward);
			ret += r.reward as f64;
		}
		(EpisodeOutcome { ret, decisions: self.rows_per_episode as u32, lost: false }, trace)
	}
}
