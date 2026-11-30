//! `VoteCacheStats`: running counters of an IDS neuron vote cache.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoteCacheStats
{
	/// K-fold calls served.
	pub calls: u64,
	/// Genomes scored from cached bits.
	pub genomes_scored: u64,
	/// Synthetic genomes trained to fill misses (each replaces the per-genome
	/// train dispatches of the genomes it serves).
	pub genomes_trained: u64,
	/// Distinct (neuron, ordinal, fold) slots found in the cache.
	pub hits: u64,
	/// Distinct slots that had to be trained.
	pub misses: u64,
	/// Neurons trained (misses + lower-ordinal copies + cluster fillers).
	pub neurons_trained: u64,
	/// Entries dropped by the byte cap.
	pub evictions: u64,
	/// Times the whole cache was dropped because the training context changed.
	pub invalidations: u64,
	/// Entries held now.
	pub entries: u64,
	/// Bytes held now.
	pub bytes: u64,
}
