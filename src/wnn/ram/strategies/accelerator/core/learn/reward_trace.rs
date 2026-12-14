//! `RewardTrace` — one explored episode's record: the visited cells with their fired bits, and the
//! reward paid to each row (a row left unpaid by the episode's end pays 0).

use super::visit_batch::VisitBatch;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RewardTrace
{
	pub visits: VisitBatch,
	/// One reward per row.
	pub rewards: Vec<f32>,
}

impl RewardTrace
{
	/// An empty trace over `units` units.
	pub fn new(units: usize) -> RewardTrace
	{
		RewardTrace { visits: VisitBatch::new(units), rewards: Vec::new() }
	}

	/// Pad (or cut) the rewards to one per recorded row: an unpaid row pays 0.
	pub fn settle(&mut self)
	{
		let n = self.visits.rows();
		self.rewards.resize(n, 0.0);
	}
}
