//! `VoteSlot`: the identity of one cached neuron output — the FULL key, never
//! a hash of it.
//!
//! `ordinal` is the neuron's occurrence index among identical neurons
//! (`NeuronKey`-equal) of its genome, in logical (cluster-major) order — the
//! same count `neuron_sample_key::SampleKeyBuilder` keys the rate < 1 sampling
//! mask on, so two copies of one neuron are two different slots.

use ram_core::neuron_key::NeuronKey;
use ram_core::super_genome::FlatGenome;
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VoteSlot
{
	pub key: NeuronKey,
	pub ordinal: u32,
	pub fold: u32,
}

impl VoteSlot
{
	/// The slot of every neuron of `genome`, in logical order.
	pub(crate) fn of_genome(genome: &FlatGenome, fold: u32) -> Vec<VoteSlot>
	{
		let mut seen: HashMap<NeuronKey, u32> = HashMap::new();
		NeuronKey::genome_keys(genome.bits, genome.neurons_per_cluster, genome.connections)
			.map(|key| {
				let next = seen.entry(key.clone()).or_insert(0);
				let ordinal = *next;
				*next += 1;
				VoteSlot { key, ordinal, fold }
			})
			.collect()
	}

	/// Heap + inline bytes of the key (cache accounting).
	pub(crate) fn bytes(&self) -> usize
	{
		std::mem::size_of::<VoteSlot>() + self.key.connections.len() * std::mem::size_of::<i64>()
	}
}
