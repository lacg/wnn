//! `FitnessEnv` — a substrate's side of GA-Memory v2 (arm G): score a batch of memory genomes on
//! one universe (higher is better; the same episode pool for every genome of a call — common
//! random numbers) and capture the cells a batch visits on FRESH draws of growth round `round`
//! (the universe grows from the elites' own closed-loop visits). The env owns the physics /
//! forward, the reward and the draws; the GA (`MemoryGa`) owns the genomes, the variation and the
//! determinism.

use super::address_universe::AddressUniverse;
use super::memory_genome::MemoryGenome;
use super::visit_counts::VisitCounts;

pub trait FitnessEnv: Sync
{
	/// One fitness per genome, in order.
	fn score(&self, genomes: &[&MemoryGenome], universe: &AddressUniverse) -> Result<Vec<f64>, String>;

	/// The cells `genomes` visit on growth round `round`'s fresh draws.
	fn capture(&self, genomes: &[&MemoryGenome], universe: &AddressUniverse, round: u32) -> Result<VisitCounts, String>;
}
