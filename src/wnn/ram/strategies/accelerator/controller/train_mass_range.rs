//! CTRL-207 (28/12/2026, OPT-IN): the TRAINING mass of an episode drawn uniformly between two factors of the nominal mass that need not lie
//! the same distance from it (x0.5 to x1.6), in place of af_mass·(1 + U(-j, j)).
//!
//! One uniform draw from the loop rng, as the symmetric draw takes, so every later draw of the episode (starts, thrust offset, reference,
//! weather seed) keeps its value: an episode of the wider mix differs from the parent's by its drone only. Off (None) = the symmetric draw, bit
//! for bit. The nominal mass (`af_mass`: the anchor, every design model) does not move, and the controller is told nothing.

use crate::dagger_train::RewardGatedConfigPacked;
use crate::episode_regime::jitter_sym;
use rand::rngs::SmallRng;
use rand::Rng;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TrainMassRange
{
	/// Lightest / heaviest mass, as a factor of the nominal one.
	lo: f32,
	hi: f32,
}

impl TrainMassRange
{
	pub(crate) fn new(lo: f32, hi: f32) -> Result<Self, String>
	{
		if !(lo.is_finite() && hi.is_finite() && lo > 0.0 && lo < hi)
		{
			return Err(format!("train_mass_range ({lo}, {hi}) must be finite factors of the nominal mass with 0 < lo < hi"));
		}
		Ok(TrainMassRange { lo, hi })
	}

	pub(crate) fn kwarg(&self) -> (f32, f32)
	{
		(self.lo, self.hi)
	}
}

/// This episode's mass (kg), drawn from the loop rng.
pub(crate) fn draw_mass(cfg: &RewardGatedConfigPacked, rng: &mut SmallRng) -> f32
{
	match cfg.train_mass_range
	{
		None => cfg.af_mass * (1.0 + jitter_sym(rng, cfg.mass_jitter)),
		Some(r) => cfg.af_mass * rng.gen_range(r.lo..r.hi),
	}
}
