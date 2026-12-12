//! WNN-15 a1: the controller's `ram_core::learn::RewardEnv` — one explored student flight
//! (reward_writes.rs StudentFlight: the teacher-free episode, SimpleFlight's reward under THE
//! RETURN RULE) on a fresh clone of the FROZEN controller, its output layer read through the
//! exploration decode (coin layer DIST_CH_RW_EXPLORE).

use crate::controller::WnnController;
use crate::reward_writes::{ExploreDecode, FlightSink, StudentFlight, DIST_CH_RW_EXPLORE};
use ram_core::learn::{EpisodeOutcome, ExploreRead, RewardEnv, RewardTrace};

pub(crate) struct StudentRewardEnv<'a>
{
	pub(crate) c: &'a WnnController,
	pub(crate) flight: StudentFlight<'a>,
	/// Output units (motors × levels per motor).
	pub(crate) num_out: usize,
}

impl RewardEnv for StudentRewardEnv<'_>
{
	fn explore_channel(&self) -> u64
	{
		DIST_CH_RW_EXPLORE
	}

	fn rollout(&self, episode_seed: u64, explore: ExploreRead) -> (EpisodeOutcome, RewardTrace)
	{
		let mut cc = self.c.clone();
		cc.set_explore(Some(ExploreDecode { read: explore })).expect("validated by the trainer");
		let mut tr = RewardTrace::new(self.num_out);
		let out = self.flight.fly(&mut cc, episode_seed, FlightSink::Trace(&mut tr));
		(out, tr)
	}
}
