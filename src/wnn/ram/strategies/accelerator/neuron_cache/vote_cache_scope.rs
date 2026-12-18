//! `VoteCacheScope`: the configurations the neuron vote cache is PROVEN
//! bit-identical for — everything else is refused with an error, never
//! served by a silent fallback to the uncached path.
//!
//! In scope: memory_mode BINARY, write rule "vote" (any share), two or more
//! clusters, neuron_sample_rate in (0, 1), caller-supplied connections, one
//! bit width per genome above the dense threshold, the K-fold fitness path.
//!
//! Refusals (each names itself in the error):
//!  - memory mode other than BINARY: a cached bit is a 0/1 output. The graded
//!    modes (QUAD_WEIGHTED, TERNARY's empty value) need a weight per row, and
//!    QSR / PLN read a coin keyed on the neuron's POSITION in the genome, so
//!    their outputs are not a function of the neuron alone.
//!  - write rule other than vote: only the vote tally was audited as
//!    per-neuron independent at rate < 1 (BINARY "set" sizes its slot regions
//!    from the positive rows only — a different capacity law).
//!  - single cluster: its fitness calibrates a threshold on TRAIN-row scores,
//!    which the cache does not hold.
//!  - coverage-aware scoring: a miss and a learned FALSE both read 0 in
//!    BINARY, but the flag is outside the audited configuration.
//!  - ids_fold_rotation (a partition other than generation 0): every
//!    generation would invalidate the whole cache.
//!  - receptive fields (refused at the PyO3 search entry points and in the
//!    flow param resolver): outside the audited configuration.
//!  - neuron_sample_rate >= 1: the multiplicity layer trains duplicate
//!    neurons as one unit there — another training route, not audited here.
//!  - kernel-random connections (none supplied): a neuron has no identity.
//!  - mixed bit widths inside a genome: the trained export pads such clusters
//!    to their widest neuron and the slot capacity follows the widest neuron.
//!  - a width at or below the dense threshold: dense groups are scored by a
//!    different kernel than the one the cached bits are replayed through.
//!  - a cluster without neurons: its score is 0 / 0.
//!  - WNN_COALESCE_GROUPS (neuron-count bucketing): the masked scorer kernel
//!    is not part of the parity proof.

use crate::adaptive::{cell_to_weight, SPARSE_THRESHOLD};
use crate::ids_cache::IDSCache;
use ram_core::neuron_memory::{BINARY, FALSE, TRUE};
use ram_core::super_genome::FlatGenome;

pub(crate) struct VoteCacheScope;

const WHO: &str = "ids_neuron_cache";

impl VoteCacheScope
{
	/// Why `cache`'s configuration is out of scope, if it is.
	pub(crate) fn cache(cache: &IDSCache) -> Result<(), String>
	{
		if cache.memory_mode != BINARY
		{
			return Err(format!("{WHO}: memory_mode {} is out of scope (BINARY only)", cache.memory_mode));
		}
		if !cache.eval_settings(0.0).write_rule().is_vote()
		{
			return Err(format!("{WHO}: the write rule is out of scope (ids_write_rule=\"vote\" only)"));
		}
		if cache.num_genome_clusters() < 2
		{
			return Err(format!("{WHO}: a single-cluster cache is out of scope (needs 2+ clusters)"));
		}
		// ids_search_threshold (IDS-98): the cached scorer runs the cache's rule
		// (`score_search_export`); "heldout_f1opt" reaches a multi-cluster cache only when it is
		// binary two-cluster (IDSCache::set_search_threshold), the one rule it supports.
		if cache.coverage_aware
		{
			return Err(format!("{WHO}: coverage-aware scoring is out of scope"));
		}
		if crate::adaptive::use_coalesced_groups()
		{
			return Err(format!("{WHO}: WNN_COALESCE_GROUPS is out of scope"));
		}
		if cache.fold_rotated()
		{
			return Err(format!("{WHO}: ids_fold_rotation is out of scope (the folds must stay at generation 0)"));
		}
		Self::binary_read(cache.memory_mode)
	}

	/// Why this call's genomes / rate are out of scope, if they are.
	pub(crate) fn call(genomes: &[FlatGenome], neuron_sample_rate: f32) -> Result<(), String>
	{
		if !(neuron_sample_rate > 0.0 && neuron_sample_rate < 1.0)
		{
			return Err(format!("{WHO}: neuron_sample_rate {neuron_sample_rate} is out of scope (needs 0 < rate < 1)"));
		}
		genomes.iter().enumerate().try_for_each(|(g, genome)| Self::genome(g, genome))
	}

	fn genome(g: usize, genome: &FlatGenome) -> Result<(), String>
	{
		if genome.connections.is_empty()
		{
			return Err(format!("{WHO}: genome {g} has no connections (kernel-random wiring is out of scope)"));
		}
		if genome.neurons_per_cluster.contains(&0)
		{
			return Err(format!("{WHO}: genome {g} has a cluster without neurons"));
		}
		let bits = genome.bits[0];
		if genome.bits.iter().any(|&b| b != bits)
		{
			return Err(format!("{WHO}: genome {g} mixes bit widths (one width per genome only)"));
		}
		if bits <= SPARSE_THRESHOLD
		{
			return Err(format!("{WHO}: genome {g} is {bits} bits wide (dense widths <= {SPARSE_THRESHOLD} are out of scope)"));
		}
		Ok(())
	}

	/// The mode reads TRUE as exactly 1 and FALSE as exactly 0 (what a cached
	/// bit replays), by the one cell-semantics definition.
	fn binary_read(memory_mode: u8) -> Result<(), String>
	{
		let (t, f) = (cell_to_weight(TRUE, memory_mode, 0.0), cell_to_weight(FALSE, memory_mode, 0.0));
		if t != 1.0 || f != 0.0
		{
			return Err(format!("{WHO}: memory_mode {memory_mode} reads TRUE={t} FALSE={f}, not 1/0"));
		}
		Ok(())
	}
}
