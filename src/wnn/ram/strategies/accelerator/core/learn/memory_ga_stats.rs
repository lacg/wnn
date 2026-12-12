//! `MemoryGaStats` — one generation of arm G, including the learning-signal diagnostics (asked for
//! after the CTRL-147 R failure diagnosis): how often an offspring beats its parent, and what
//! fraction of the generation's mutated cells survive into the elites.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemoryGaStats
{
	/// The generation that was scored (0 = the seeded population).
	pub generation: u64,
	pub best: f64,
	pub mean: f64,
	/// Population index of the best genome (before breeding).
	pub best_index: usize,
	/// Cells the best genome holds that differ from the unwritten value.
	pub best_written: usize,
	/// Offspring that beat their better parent / offspring with a parent (NaN in generation 0).
	pub success_rate: f64,
	/// Offspring among the elites.
	pub elite_offspring: usize,
	/// Mutated cells carried by offspring that became elites / mutated cells of all offspring.
	pub mutation_survival: f64,
	/// Cells mutated per offspring for the NEXT generation (after the 1/5 rule).
	pub k_next: f64,
	pub universe: usize,
}
