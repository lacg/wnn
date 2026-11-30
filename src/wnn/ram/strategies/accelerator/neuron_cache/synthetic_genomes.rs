//! `SyntheticGenomes`: the neurons a K-fold call still has to train, packed
//! as ordinary flat genomes for the production trainer.
//!
//! A neuron trains identically in ANY genome that keeps (a) its cluster,
//! (b) its occurrence ordinal among identical copies — the trainer derives
//! the ordinal from the genome it is handed, so a neuron wanted at ordinal k
//! is packed as k + 1 consecutive copies (ordinals 0..=k) — and (c) the bit
//! width of the dispatch (slot capacity follows the dispatch's widest neuron):
//! one `SyntheticGenomes` holds ONE bit width.
//!
//! Genomes are filled greedily, cluster by cluster, up to `max_neurons` (the
//! largest real genome of the call, so a synthetic genome fits the memory
//! budget a real one fits). A cluster left empty gets its `filler` neuron (any
//! neuron of that cluster and width): the trainer is only ever handed genomes
//! with a neuron in every cluster, exactly like real ones.

use ram_core::neuron_key::NeuronKey;

/// A neuron to train: its key and how many copies (ordinals 0..copies).
pub(crate) struct WantedNeuron
{
	pub key: NeuronKey,
	pub copies: u32,
}

pub(crate) struct SyntheticGenomes
{
	pub bits: Vec<usize>,
	pub neurons: Vec<usize>,
	pub connections: Vec<i64>,
	pub num_genomes: usize,
	/// Per genome: (key, ordinal) of every neuron, in logical order.
	pub slots: Vec<Vec<(NeuronKey, u32)>>,
}

impl SyntheticGenomes
{
	/// Pack `wanted` (all one bit width). `fillers[c]` = some neuron of
	/// cluster c with that width.
	pub(crate) fn pack(wanted: &[WantedNeuron], fillers: &[NeuronKey], max_neurons: usize) -> Self
	{
		let num_clusters = fillers.len();
		let mut out = Self { bits: Vec::new(), neurons: Vec::new(), connections: Vec::new(), num_genomes: 0, slots: Vec::new() };
		for genome in Self::split(wanted, num_clusters, max_neurons)
		{
			out.push_genome(&genome, fillers);
		}
		out
	}

	/// Greedy split into genomes: per genome, per cluster, the wanted neurons.
	fn split(wanted: &[WantedNeuron], num_clusters: usize, max_neurons: usize) -> Vec<Vec<Vec<&WantedNeuron>>>
	{
		let mut by_cluster: Vec<&WantedNeuron> = wanted.iter().collect();
		by_cluster.sort_by_key(|w| w.key.cluster);
		let mut genomes = Vec::new();
		let (mut current, mut size) = (vec![Vec::new(); num_clusters], 0usize);
		for w in by_cluster
		{
			if size > 0 && size + w.copies as usize > max_neurons
			{
				genomes.push(std::mem::replace(&mut current, vec![Vec::new(); num_clusters]));
				size = 0;
			}
			current[w.key.cluster as usize].push(w);
			size += w.copies as usize;
		}
		if size > 0
		{
			genomes.push(current);
		}
		genomes
	}

	fn push_genome(&mut self, clusters: &[Vec<&WantedNeuron>], fillers: &[NeuronKey])
	{
		let mut slots = Vec::new();
		for (c, wanted) in clusters.iter().enumerate()
		{
			let before = slots.len();
			for w in wanted
			{
				slots.extend((0..w.copies).map(|ordinal| (w.key.clone(), ordinal)));
			}
			if wanted.is_empty()
			{
				slots.push((fillers[c].clone(), 0));
			}
			self.neurons.push(slots.len() - before);
		}
		for (key, _) in &slots
		{
			self.bits.push(key.bits as usize);
			self.connections.extend_from_slice(&key.connections);
		}
		self.slots.push(slots);
		self.num_genomes += 1;
	}
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::neuron_cache::vote_slot::VoteSlot;
	use ram_core::super_genome::FlatGenome;

	fn key(cluster: u32, tag: i64) -> NeuronKey
	{
		NeuronKey::of(cluster, 3, &[tag, tag + 1, tag + 2])
	}

	/// The trainer derives ordinals from the genome it is handed: a packed
	/// genome must hand every neuron the (key, ordinal) it was packed for.
	#[test]
	fn packed_genomes_reproduce_their_slots()
	{
		let wanted = vec![
			WantedNeuron { key: key(1, 10), copies: 3 },
			WantedNeuron { key: key(0, 20), copies: 1 },
			WantedNeuron { key: key(1, 30), copies: 2 },
			WantedNeuron { key: key(1, 40), copies: 2 },
		];
		let fillers = vec![key(0, 90), key(1, 91)];
		let packed = SyntheticGenomes::pack(&wanted, &fillers, 4);
		assert_eq!(packed.num_genomes, 2, "1+3 | 2+2: a key's copies are never split");
		let genomes = FlatGenome::split_batch(&packed.bits, &packed.neurons, &packed.connections, packed.num_genomes, 2);
		for (g, genome) in genomes.iter().enumerate()
		{
			assert!(!genome.neurons_per_cluster.contains(&0), "genome {g}: every cluster has a neuron");
			let derived: Vec<(NeuronKey, u32)> = VoteSlot::of_genome(genome, 0).into_iter().map(|s| (s.key, s.ordinal)).collect();
			assert_eq!(derived, packed.slots[g], "genome {g}");
		}
		let all: Vec<&(NeuronKey, u32)> = packed.slots.iter().flatten().collect();
		for w in &wanted
		{
			assert!((0..w.copies).all(|o| all.contains(&&(w.key.clone(), o))), "every wanted ordinal is trained");
		}
		assert_eq!(packed.slots[1][0], (key(0, 90), 0), "an empty cluster gets its filler");
	}

	/// One key's copies exceed the genome size: they still stay together.
	#[test]
	fn oversized_key_gets_its_own_genome()
	{
		let wanted = vec![WantedNeuron { key: key(0, 1), copies: 2 }, WantedNeuron { key: key(0, 2), copies: 9 }];
		let packed = SyntheticGenomes::pack(&wanted, &[key(0, 5), key(1, 6)], 4);
		assert_eq!(packed.neurons, vec![2, 1, 9, 1]);
	}
}
