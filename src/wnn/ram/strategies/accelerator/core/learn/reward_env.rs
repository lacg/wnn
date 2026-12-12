//! `RewardEnv` — a substrate's side of the reward-write rule: run ONE explored episode of the
//! FROZEN memory (the rule commits only after every episode of the iteration has run) and report
//! its outcome and its trace. The rule owns the seeds (the twins share `episode_seed` and differ
//! in the exploration coin) and the order-independence; the env owns the physics / forward and the
//! reward definition.

use super::episode_outcome::EpisodeOutcome;
use super::explore_read::ExploreRead;
use super::reward_trace::RewardTrace;

pub trait RewardEnv: Sync
{
	/// The counter_rng layer of this substrate's exploration coin.
	fn explore_channel(&self) -> u64;

	/// Run the episode drawn from `episode_seed` with the exploration read `explore`.
	fn rollout(&self, episode_seed: u64, explore: ExploreRead) -> (EpisodeOutcome, RewardTrace);
}
