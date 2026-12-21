//! CTRL-170 route 1 (ABI 103): the parameters of one rollout-policy-improvement round
//! (docs/ctrl170_teacher_free_design.md Rank 1; declared values: docs/ctrl170_prereg.md), and the
//! counter-RNG keys the round derives from them (order-free: a point's draws depend on its index only).

use ram_core::counter_rng::{draw_u64, uniform};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RpiParams
{
	pub(crate) round: u64,
	pub(crate) seed: u64,
	/// Branch points per round (one student-visited state each).
	pub(crate) points: usize,
	/// The branch step δ, RAW decode units (the k = ±1 branches hold u_b ± δ).
	pub(crate) delta: f32,
	/// W: decisions the branched bank is held.
	pub(crate) hold: usize,
	/// H: decisions each branch flies from the branch decision on (inclusive), or to its end.
	pub(crate) horizon: usize,
	/// K_draw: independent futures per branch point (1, or 2 = a second per-step noise key; a
	/// label needs every draw to agree on its direction).
	pub(crate) draws: usize,
	/// ε_R: a label needs R_best − R_0 > dead_band in every draw (return units).
	pub(crate) dead_band: f64,
	/// Physical steps per episode, initial tilt (rad), rayon workers.
	pub(crate) steps: usize,
	pub(crate) tilt_rad: f64,
	pub(crate) threads: usize,
	/// false (declared): write only the branched bank's cells; true: also every other bank toward
	/// its own current decode (the design's "plus the other banks' current commands").
	pub(crate) write_all_banks: bool,
}

impl RpiParams
{
	/// counter_rng layer of the round's per-point draws (branch decision, bank, noise re-key).
	pub(crate) const LAYER_RPI: u64 = 0x5250;
	/// Index on reward_writes LAYER_IC of the points' episode draws (1, 2, 3 are taken).
	pub(crate) const IC_INDEX: u64 = 4;

	pub(crate) fn validate(&self) -> Result<(), String>
	{
		if self.points == 0 || self.points > 1_000_000 || self.threads == 0 || self.threads > 64
		{
			return Err(format!("rollout improvement: points {} (1..=1e6), threads {} (1..=64)", self.points, self.threads));
		}
		if !(self.delta.is_finite() && self.delta > 0.0 && self.delta <= 0.5)
		{
			return Err(format!("rollout improvement: delta {} must be in (0, 0.5]", self.delta));
		}
		if self.hold == 0 || self.horizon < self.hold
		{
			return Err(format!("rollout improvement: hold {} >= 1 and horizon {} >= hold", self.hold, self.horizon));
		}
		if !(self.draws == 1 || self.draws == 2)
		{
			return Err(format!("rollout improvement: draws {} must be 1 or 2", self.draws));
		}
		if !(self.dead_band.is_finite() && self.dead_band >= 0.0) || !(self.tilt_rad.is_finite() && self.tilt_rad >= 0.0) || self.steps == 0
		{
			return Err("rollout improvement: dead_band >= 0, tilt >= 0 (finite), steps >= 1".into());
		}
		Ok(())
	}

	/// The episode draw of point `i`.
	pub(crate) fn episode_seed(&self, i: usize) -> u64
	{
		draw_u64(self.seed, self.round, i as u64, crate::reward_writes::LAYER_IC, Self::IC_INDEX, 0)
	}

	/// The branch decision of point `i` among `decisions` greedy decisions (uniform).
	pub(crate) fn branch_decision(&self, i: usize, decisions: u32) -> u32
	{
		let u = uniform(self.seed, self.round, i as u64, Self::LAYER_RPI, 0, 0);
		((u * decisions as f64) as u32).min(decisions.saturating_sub(1))
	}

	/// The branched bank of point `i` among `banks` (coordinate-wise, uniform).
	pub(crate) fn branch_bank(&self, i: usize, banks: usize) -> usize
	{
		let u = uniform(self.seed, self.round, i as u64, Self::LAYER_RPI, 1, 0);
		((u * banks as f64) as usize).min(banks - 1)
	}

	/// The per-step noise key of point `i`'s second draw.
	pub(crate) fn noise_seed(&self, i: usize) -> u64
	{
		draw_u64(self.seed, self.round, i as u64, Self::LAYER_RPI, 2, 0)
	}
}
