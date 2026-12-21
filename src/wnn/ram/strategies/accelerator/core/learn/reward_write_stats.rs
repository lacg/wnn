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
	/// Cells the commit test passed. Arm R (κ): changed or already at the committed value. The
	/// evidence rules (R2, R3; CTRL-170 R3-Q fix): passed AND would change — `saturated` holds the rest.
	pub committed: usize,
	/// The evidence rules only (0 for arm R): passing cells already at their commit value.
	pub saturated: usize,
	pub changed: usize,
	/// D8: changes the cap allowed / changes it withheld.
	pub cap: usize,
	pub capped: usize,
}
