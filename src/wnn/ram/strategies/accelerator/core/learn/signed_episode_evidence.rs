//! `SignedEpisodeEvidence` — one perturbed episode's CTRL-170 R3 evidence per visited (unit,
//! address): x = Σ_t sw_t · e_t over the episode's visits of the cell, sw_t = ±w the signed vote
//! weight of decision t (w = vote_weight(A_t / sd) exactly as arms R / R2, sign = sign(A_t)) and e_t
//! the visit's signed eligibility (perturb_env.rs). Already centred (the eligibility carries the
//! antithetic coin), so the iteration merges it without a fire probability
//! (IterationEvidence::from_signed). Every VISITED cell is a key, as in R2 (the D8 cap's base).

use super::credit::vote_weight;
use super::visit_batch::VisitBatch;
use rustc_hash::FxHashMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SignedEpisodeEvidence
{
	/// (unit, addr) → x.
	pub cells: FxHashMap<(u32, u64), i64>,
}

impl SignedEpisodeEvidence
{
	/// The evidence of one episode's `visits` (with `elig`) under its per-row advantages `adv`
	/// (normalised by `sd`).
	pub fn from_visits(visits: &VisitBatch, adv: &[f64], sd: f64, w_scale: f64, w_max: u32) -> SignedEpisodeEvidence
	{
		let units = visits.units;
		debug_assert_eq!(visits.elig.len(), visits.addrs.len(), "R3 visits carry one eligibility per address");
		let mut cells: FxHashMap<(u32, u64), i64> = FxHashMap::default();
		for (t, &a) in adv.iter().enumerate()
		{
			let w = vote_weight(a / sd, w_scale, w_max) as i64;
			let sw = if a < 0.0 { -w } else { w };
			let row = t * units;
			for n in 0..units
			{
				*cells.entry((n as u32, visits.addrs[row + n])).or_insert(0) += sw * visits.elig[row + n] as i64;
			}
		}
		SignedEpisodeEvidence { cells }
	}
}
