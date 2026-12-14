//! `EpisodeEvidence` — one explored episode's raw R2 evidence per visited (unit, address):
//! F = Σ sw·fired and W = Σ sw over the episode's visits of the cell, sw = ±w the signed vote
//! weight of the visit (w = vote_weight(A / sd) exactly as arm R, sign = sign(A)). The centred
//! evidence x = D·F − p_D·W needs the cell's fire probability, applied when the iteration merges
//! the episodes (iteration_evidence.rs). Every VISITED cell is a key (a zero-weight visit adds
//! (0, 0)), so the merged key count is the cells visited (the D8 cap's base, as in R).

use super::credit::vote_weight;
use super::visit_batch::VisitBatch;
use rustc_hash::FxHashMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EpisodeEvidence
{
	/// (unit, addr) → (F, W).
	pub cells: FxHashMap<(u32, u64), (i64, i64)>,
}

impl EpisodeEvidence
{
	/// The evidence of one episode's `visits` under its per-row advantages `adv` (normalised by `sd`).
	pub fn from_visits(visits: &VisitBatch, adv: &[f64], sd: f64, w_scale: f64, w_max: u32) -> EpisodeEvidence
	{
		let units = visits.units;
		let mut cells: FxHashMap<(u32, u64), (i64, i64)> = FxHashMap::default();
		for (t, &a) in adv.iter().enumerate()
		{
			let w = vote_weight(a / sd, w_scale, w_max) as i64;
			let sw = if a < 0.0 { -w } else { w };
			let row = t * units;
			for n in 0..units
			{
				let e = cells.entry((n as u32, visits.addrs[row + n])).or_insert((0, 0));
				if w > 0
				{
					e.0 += if visits.fired[row + n] { sw } else { 0 };
					e.1 += sw;
				}
			}
		}
		EpisodeEvidence { cells }
	}
}
