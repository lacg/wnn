//! `RewardWriteStats` — one reward-write iteration's statistics.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RewardWriteStats
{
	pub mean_return: f64,
	pub mean_decisions: f64,
	pub lost_frac: f64,
	pub adv_sd: f64,
	/// Cells visited (tally keys).
	pub keys: usize,
	pub committed: usize,
	pub changed: usize,
	/// D8: changes the cap allowed / changes it withheld.
	pub cap: usize,
	pub capped: usize,
}
