//! Training-time adaptation (*genesis) evaluation path.
//!
//! Split out of adaptive.rs (D3, 11/06/2026).

use super::*;

// =============================================================================
// Training-Time Adaptation for Adaptive Path (*genesis)
// =============================================================================

/// One genome after the genesis passes: its (possibly modified) architecture and what the
/// passes did. `unchanged` = the input genome, all counters 0.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AdaptedGenome
{
	pub bits: Vec<usize>,
	pub neurons: Vec<usize>,
	pub connections: Vec<i64>,
	pub pruned: usize,
	pub grown: usize,
	pub added: usize,
	pub removed: usize,
	pub rewired: usize,
}

impl AdaptedGenome
{
	/// The genome as given, no pass applied.
	pub fn unchanged(genome: &ram_core::super_genome::FlatGenome) -> Self
	{
		Self {
			bits: genome.bits.to_vec(),
			neurons: genome.neurons_per_cluster.to_vec(),
			connections: genome.connections.to_vec(),
			..Self::default()
		}
	}

	/// A genome list as the flat triple (bits, neurons, connections), genome-major.
	pub fn flatten(genomes: &[AdaptedGenome]) -> (Vec<usize>, Vec<usize>, Vec<i64>)
	{
		let bits = genomes.iter().flat_map(|g| g.bits.iter().copied()).collect();
		let neurons = genomes.iter().flat_map(|g| g.neurons.iter().copied()).collect();
		let connections = genomes.iter().flat_map(|g| g.connections.iter().copied()).collect();
		(bits, neurons, connections)
	}
}

/// Compute NeuronStats from adaptive training state (GroupMemory-based).
///
/// For each neuron: fill_rate (from memory), connection_entropy (from input bits),
/// and error_rate (forward pass on sample checking target/negative agreement).
pub(crate) fn compute_neuron_stats_adaptive(
	per_neuron_bits: &[usize],
	neurons_per_cluster: &[usize],
	connections: &[i64],
	export: &GenomeExport,
	cluster_to_group: &[(usize, usize)],
	cluster_neuron_starts: &[usize],
	neuron_conn_offsets: &[usize],
	packed_input: &[u64],
	words_per_example: usize,
	train_targets: &[i64],
	num_train: usize,
	num_clusters: usize,
	config: &crate::adaptation::AdaptationConfig,
	memory_mode: u8,
	empty_value: f32,
) -> Vec<crate::adaptation::NeuronStats>
{
	let total_neurons: usize = neurons_per_cluster.iter().sum();

	// Sample examples for stats
	let sample_indices =
		crate::adaptation::build_sample_indices(num_train, config.stats_sample_size, 42);
	let n_sample = sample_indices.len();

	// Precompute bit ones for connection entropy
	let bit_ones = crate::adaptation::precompute_bit_ones(
		packed_input,
		words_per_example,
		&sample_indices,
		config.total_input_bits,
	);

	// Build neuron-to-cluster mapping
	let mut neuron_to_cluster = vec![0usize; total_neurons];
	for cluster in 0..num_clusters
	{
		let base = cluster_neuron_starts[cluster];
		for local_n in 0..neurons_per_cluster[cluster]
		{
			neuron_to_cluster[base + local_n] = cluster;
		}
	}

	// Parallel per-neuron stats computation
	(0..total_neurons)
		.into_par_iter()
		.map(|global_n| {
			let n_bits = per_neuron_bits[global_n];
			let conn_start = neuron_conn_offsets[global_n];
			let neuron_conns = &connections[conn_start..conn_start + n_bits];
			let cluster = neuron_to_cluster[global_n];

			// Connection entropy (from precomputed bit counts)
			let conn_entropy: Vec<f32> = neuron_conns
				.iter()
				.map(|&conn_idx| {
					let ones = bit_ones[conn_idx as usize];
					let p = ones as f32 / n_sample.max(1) as f32;
					if p > 0.0 && p < 1.0
					{
						-(p * p.ln() + (1.0 - p) * (1.0 - p).ln()) / std::f32::consts::LN_2
					}
					else
					{
						0.0
					}
				})
				.collect();

			// Fill rate from GenomeExport (sparse or dense, handled uniformly).
			let (group_idx, local_cluster) = cluster_to_group[cluster];
			let local_n = global_n - cluster_neuron_starts[cluster];
			let neuron_in_group = local_cluster * export.groups[group_idx].neurons + local_n;
			let fill_rate = export.neuron_fill_rate(group_idx, neuron_in_group, n_bits);

			// Error rate: check neuron output against expected label on sampled examples.
			// For examples where this neuron's cluster is the target: expect TRUE.
			// For all other examples: expect FALSE (this neuron's cluster is a negative).
			let mut errors = 0u32;
			let mut seen = 0u32;
			for &ex in &sample_indices
			{
				let target = train_targets[ex] as usize;
				let expected_true = target == cluster;

				// Compute address from packed input
				let mut addr = 0usize;
				for (bit_i, &conn_idx) in neuron_conns.iter().enumerate()
				{
					let idx = conn_idx as usize;
					let word_idx = ex * words_per_example + idx / 64;
					let bit_idx = idx % 64;
					if packed_input[word_idx] >> bit_idx & 1 == 1
					{
						addr |= 1 << (n_bits - 1 - bit_i);
					}
				}

				let cell = export.read_cell_at(
					group_idx,
					neuron_in_group,
					addr as u64,
					ram_core::metal_sparse::default_cell_for_mode(memory_mode) as u8,
				);
				let weight = cell_to_weight(cell, memory_mode, empty_value);
				let predicted_true = weight >= 0.5;

				if predicted_true != expected_true
				{
					errors += 1;
				}
				seen += 1;
			}
			let error_rate = if seen > 0
			{
				errors as f32 / seen as f32
			}
			else
			{
				0.0
			};

			crate::adaptation::NeuronStats {
				fill_rate,
				error_rate,
				connection_entropy: conn_entropy,
			}
		})
		.collect()
}

/// Compute ClusterStats from adaptive training state.
///
/// For each cluster: error_rate (majority vote vs target), mean_fill_rate,
/// neuron_uniqueness (disagrees with majority), neuron_accuracy (matches target).
pub(crate) fn compute_cluster_stats_adaptive(
	neuron_stats: &[crate::adaptation::NeuronStats],
	per_neuron_bits: &[usize],
	neurons_per_cluster: &[usize],
	connections: &[i64],
	export: &GenomeExport,
	cluster_to_group: &[(usize, usize)],
	cluster_neuron_starts: &[usize],
	neuron_conn_offsets: &[usize],
	packed_input: &[u64],
	words_per_example: usize,
	train_targets: &[i64],
	num_train: usize,
	num_clusters: usize,
	config: &crate::adaptation::AdaptationConfig,
	memory_mode: u8,
	empty_value: f32,
) -> Vec<crate::adaptation::ClusterStats>
{
	let sample_indices =
		crate::adaptation::build_sample_indices(num_train, config.stats_sample_size, 43);
	let n_sample = sample_indices.len();

	(0..num_clusters)
		.into_par_iter()
		.map(|cluster| {
			let n_neurons = neurons_per_cluster[cluster];
			let neuron_base = cluster_neuron_starts[cluster];
			let (group_idx, local_cluster) = cluster_to_group[cluster];
			let group = &export.groups[group_idx];

			// Mean fill rate from pre-computed neuron stats
			let mean_fill = if n_neurons > 0
			{
				(0..n_neurons)
					.map(|i| neuron_stats[neuron_base + i].fill_rate)
					.sum::<f32>()
					/ n_neurons as f32
			}
			else
			{
				0.0
			};

			// Per-example: compute neuron votes, check cluster majority
			let mut cluster_errors = 0u32;
			let mut neuron_votes: Vec<Vec<bool>> = vec![Vec::with_capacity(n_sample); n_neurons];

			for &ex in &sample_indices
			{
				let target = train_targets[ex] as usize;
				let target_is_this_cluster = target == cluster;
				let mut votes_true = 0u32;

				for local_n in 0..n_neurons
				{
					let global_n = neuron_base + local_n;
					let n_bits = per_neuron_bits[global_n];
					let conn_start = neuron_conn_offsets[global_n];
					let neuron_conns = &connections[conn_start..conn_start + n_bits];
					let neuron_in_group = local_cluster * group.neurons + local_n;

					let mut addr = 0usize;
					for (bit_i, &conn_idx) in neuron_conns.iter().enumerate()
					{
						let idx = conn_idx as usize;
						let word_idx = ex * words_per_example + idx / 64;
						let bit_idx = idx % 64;
						if packed_input[word_idx] >> bit_idx & 1 == 1
						{
							addr |= 1 << (n_bits - 1 - bit_i);
						}
					}

					let cell = export.read_cell_at(
						group_idx,
						neuron_in_group,
						addr as u64,
						ram_core::metal_sparse::default_cell_for_mode(memory_mode) as u8,
					);
					let weight = cell_to_weight(cell, memory_mode, empty_value);
					let is_true = weight >= 0.5;
					if is_true
					{
						votes_true += 1;
					}
					neuron_votes[local_n].push(is_true);
				}

				// Majority vote for cluster
				let majority_true = votes_true > (n_neurons as u32 / 2);
				if majority_true != target_is_this_cluster
				{
					cluster_errors += 1;
				}
			}

			let cluster_error_rate = if n_sample > 0
			{
				cluster_errors as f32 / n_sample as f32
			}
			else
			{
				0.0
			};

			// Precompute majority per sample
			let majority_votes: Vec<bool> = (0..n_sample)
				.map(|s| {
					let v: u32 = (0..n_neurons).map(|j| neuron_votes[j][s] as u32).sum();
					v > (n_neurons as u32 / 2)
				})
				.collect();

			// Neuron uniqueness + accuracy
			let mut uniqueness = vec![0.0f32; n_neurons];
			let mut accuracy = vec![0.0f32; n_neurons];

			if n_sample > 0
			{
				for local_n in 0..n_neurons
				{
					let mut disagree = 0u32;
					let mut correct = 0u32;
					for s in 0..n_sample
					{
						let ex = sample_indices[s];
						let my_vote = neuron_votes[local_n][s];
						let target_is_this_cluster = train_targets[ex] as usize == cluster;
						if my_vote != majority_votes[s]
						{
							disagree += 1;
						}
						if my_vote == target_is_this_cluster
						{
							correct += 1;
						}
					}
					uniqueness[local_n] = disagree as f32 / n_sample as f32;
					accuracy[local_n] = correct as f32 / n_sample as f32;
				}
			}

			crate::adaptation::ClusterStats {
				error_rate: cluster_error_rate,
				mean_fill_rate: mean_fill,
				neuron_uniqueness: uniqueness,
				neuron_accuracy: accuracy,
			}
		})
		.collect()
}

/// Axonogenesis for the adaptive (GroupMemory) path.
///
/// Rewires low-value connections to high-entropy input bits using the same 3-stage
/// algorithm as `adaptation::axonogenesis_pass`, but reads from GroupMemory instead
/// of ClusterStorage and uses class-label targets instead of target_bits.
///
/// Returns the number of rewired connections.
#[allow(clippy::too_many_arguments)]
pub(crate) fn axonogenesis_pass_adaptive(
	bits_per_neuron: &[usize],
	neurons_per_cluster: &[usize],
	connections: &mut Vec<i64>,
	neuron_stats: &[crate::adaptation::NeuronStats],
	export: &GenomeExport,
	cluster_to_group: &[(usize, usize)],
	_cluster_neuron_starts: &[usize],
	config: &crate::adaptation::AdaptationConfig,
	packed_input: &[u64],
	words_per_example: usize,
	train_targets: &[i64],
	num_examples: usize,
	_num_clusters: usize,
	memory_mode: u8,
	empty_value: f32,
	rate: f32,
	rng: &mut impl rand::Rng,
) -> usize
{
	use crate::adaptation::{build_sample_indices, precompute_bit_ones};

	let total_neurons = bits_per_neuron.len();
	let mut rewired = 0usize;
	let max_candidates = 20usize;

	// Build connection offsets per neuron
	let mut conn_offsets = vec![0usize];
	for &b in bits_per_neuron.iter()
	{
		conn_offsets.push(conn_offsets.last().unwrap() + b);
	}

	// Build neuron → cluster mapping
	let mut neuron_cluster = Vec::with_capacity(total_neurons);
	let mut neuron_local_idx = Vec::with_capacity(total_neurons);
	for (c, &nc) in neurons_per_cluster.iter().enumerate()
	{
		for local in 0..nc
		{
			neuron_cluster.push(c);
			neuron_local_idx.push(local);
		}
	}

	// Stage 1: Pre-compute marginal entropy for all input bits
	let sample_indices = build_sample_indices(num_examples, config.stats_sample_size, 77);
	let n_sample = sample_indices.len();
	let bit_ones = precompute_bit_ones(
		packed_input,
		words_per_example,
		&sample_indices,
		config.total_input_bits,
	);
	let bit_entropy: Vec<f32> = bit_ones
		.iter()
		.map(|&ones| {
			let p = ones as f32 / n_sample.max(1) as f32;
			if p > 0.0 && p < 1.0
			{
				-(p * p.ln() + (1.0 - p) * (1.0 - p).ln()) / std::f32::consts::LN_2
			}
			else
			{
				0.0
			}
		})
		.collect();

	let entropy_floor = 0.1f32;

	// Pre-compute bit values for sampled examples (for Stage 3 redundancy)
	let mut bit_vals: Vec<Option<Vec<u8>>> = vec![None; config.total_input_bits];
	for bit_idx in 0..config.total_input_bits
	{
		if bit_entropy[bit_idx] >= entropy_floor
		{
			let mut vals = Vec::with_capacity(n_sample);
			for &ex in &sample_indices
			{
				let row_start = ex * words_per_example;
				let word_idx = bit_idx / 64;
				let bit_pos = bit_idx % 64;
				let bit = ((packed_input[row_start + word_idx] >> bit_pos) & 1) as u8;
				vals.push(bit);
			}
			bit_vals[bit_idx] = Some(vals);
		}
	}

	// Process each neuron
	for n in 0..total_neurons
	{
		let n_bits = bits_per_neuron[n];
		if n_bits < 2
		{
			continue;
		}

		let stats = &neuron_stats[n];
		let conn_start = conn_offsets[n];
		let cluster = neuron_cluster[n];
		let local_n = neuron_local_idx[n];

		// Resolve memory location for this neuron via GenomeExport
		let (group_idx, local_cluster) = cluster_to_group[cluster];
		let group = &export.groups[group_idx];
		let neuron_in_group = local_cluster * group.neurons + local_n;

		// Stage 1a: Find weak connections (entropy < median × threshold)
		let median_ent = crate::adaptation::median_of(&stats.connection_entropy);
		let rewire_threshold = median_ent * config.axon_entropy_threshold;

		let mut weak_conns: Vec<(usize, f32)> = stats
			.connection_entropy
			.iter()
			.enumerate()
			.filter(|(_, &ent)| ent < rewire_threshold)
			.map(|(idx, &ent)| (idx, ent))
			.collect();
		weak_conns.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
		weak_conns.truncate(config.axon_rewire_count);

		if weak_conns.is_empty()
		{
			continue;
		}

		// Stage 1b: Get candidate unused bits sorted by marginal entropy (desc)
		let used: std::collections::HashSet<i64> = connections[conn_start..conn_start + n_bits]
			.iter()
			.copied()
			.collect();

		let mut candidates: Vec<(i64, f32)> = (0..config.total_input_bits)
			.filter(|&b| !used.contains(&(b as i64)) && bit_entropy[b] >= entropy_floor)
			.map(|b| (b as i64, bit_entropy[b]))
			.collect();
		candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
		candidates.truncate(max_candidates);

		if candidates.is_empty()
		{
			continue;
		}

		// Pre-compute base addresses for this neuron on sampled examples
		let neuron_conns = &connections[conn_start..conn_start + n_bits];
		// THE shared address definition (a private MSB-first loop here
		// overflowed above 64 bits, where names are hashes, not integers).
		let row = |ex: usize| &packed_input[ex * words_per_example..(ex + 1) * words_per_example];
		let base_addresses: Vec<u64> = sample_indices
			.iter()
			.map(|&ex| ram_core::neuron_memory::compute_address_packed(row(ex), neuron_conns, n_bits) as u64)
			.collect();

		// Stage 3 prep: existing connection bit values
		let existing_bit_vals: Vec<Option<&Vec<u8>>> = (0..n_bits)
			.map(|i| {
				let conn = neuron_conns[i] as usize;
				if conn < config.total_input_bits
				{
					bit_vals[conn].as_ref()
				}
				else
				{
					None
				}
			})
			.collect();

		// For each weak connection, find the best replacement via accuracy delta + redundancy
		for &(local_idx, _old_entropy) in &weak_conns
		{
			if rng.gen::<f32>() >= rate
			{
				continue;
			}

			let old_conn = connections[conn_start + local_idx];
			let mut best_candidate: Option<(i64, f32)> = None;

			for &(cand_conn, _cand_entropy) in &candidates
			{
				if connections[conn_start..conn_start + n_bits].contains(&cand_conn)
				{
					continue;
				}
				let mut swapped_conns = connections[conn_start..conn_start + n_bits].to_vec();
				swapped_conns[local_idx] = cand_conn;

				// Stage 2: Accuracy delta — measure per-neuron accuracy from swapping
				let mut delta = 0i32;
				for (si, &ex) in sample_indices.iter().enumerate()
				{
					let old_addr = base_addresses[si];
					// Target: is this cluster the correct one for this example?
					let target_is_this = train_targets[ex] as usize == cluster;

					// Old prediction (current connection)
					let old_cell = export.read_cell_at(
						group_idx,
						neuron_in_group,
						old_addr,
						ram_core::metal_sparse::default_cell_for_mode(memory_mode) as u8,
					);
					let old_weight = cell_to_weight(old_cell, memory_mode, empty_value);
					let old_correct = (old_weight >= 0.5) == target_is_this;

					// Flip address bit at local_idx if old/new input bits differ
					let row_start = ex * words_per_example;
					let old_bit =
						(packed_input[row_start + old_conn as usize / 64] >> (old_conn as usize % 64)) & 1;
					let new_bit =
						(packed_input[row_start + cand_conn as usize / 64] >> (cand_conn as usize % 64)) & 1;
					let new_addr = if old_bit == new_bit
					{
						old_addr
					}
					else if n_bits <= ram_core::neuron_memory::WIDE_ADDRESS_THRESHOLD
					{
						old_addr ^ (1u64 << (n_bits - 1 - local_idx))
					}
					else
					{
						// Wide names are hashes: no bit to flip, rename the tuple.
						ram_core::neuron_memory::compute_address_packed(row(ex), &swapped_conns, n_bits) as u64
					};

					// New prediction
					let new_cell = export.read_cell_at(
						group_idx,
						neuron_in_group,
						new_addr,
						ram_core::metal_sparse::default_cell_for_mode(memory_mode) as u8,
					);
					let new_weight = cell_to_weight(new_cell, memory_mode, empty_value);
					let new_correct = (new_weight >= 0.5) == target_is_this;

					delta += new_correct as i32 - old_correct as i32;
				}

				if delta <= 0
				{
					continue;
				}

				// Stage 3: Redundancy penalty (Jaccard similarity)
				let mut max_jaccard = 0.0f32;
				if let Some(cand_vals) = &bit_vals[cand_conn as usize]
				{
					for (i, existing) in existing_bit_vals.iter().enumerate()
					{
						if i == local_idx
						{
							continue;
						}
						if let Some(existing_vals) = existing
						{
							let mut both = 0u32;
							let mut either = 0u32;
							for si in 0..n_sample
							{
								let a = cand_vals[si];
								let b = existing_vals[si];
								both += (a & b) as u32;
								either += (a | b) as u32;
							}
							let jaccard = if either > 0
							{
								both as f32 / either as f32
							}
							else
							{
								0.0
							};
							if jaccard > max_jaccard
							{
								max_jaccard = jaccard;
							}
						}
					}
				}

				let redundancy_weight = 0.5f32;
				let adjusted_score = delta as f32 * (1.0 - redundancy_weight * max_jaccard);

				if best_candidate.is_none() || adjusted_score > best_candidate.unwrap().1
				{
					best_candidate = Some((cand_conn, adjusted_score));
				}
			}

			if let Some((new_conn, score)) = best_candidate
			{
				if score > 0.0
				{
					connections[conn_start + local_idx] = new_conn;
					rewired += 1;
				}
			}
		}
	}

	if rewired > 0
	{
		eprintln!(
			"[Adapt] Axonogenesis: rewired={} (rate={:.2})",
			rewired, rate
		);
	}

	rewired
}

/// The train rows one genesis adaptation computes its statistics on and trains with — always a
/// slice of the 80 % TRAIN partition (a K-fold training set, or the full train), never the
/// eval (test) or val rows (IDS-100).
pub struct GenesisTrainRows<'a>
{
	pub input_bits: &'a ram_core::packed_bits::PackedBits,
	pub targets: &'a [i64],
	pub negatives: &'a [i64],
	pub num_train: usize,
	pub num_negatives: usize,
	/// The cache's balance_classes weights — the same training the K-fold scorer applies.
	pub class_weights: Option<&'a [u32]>,
}

/// The knobs shared by every adaptation of one genesis call.
pub struct GenesisKnobs<'a>
{
	pub num_clusters: usize,
	pub total_input_bits: usize,
	pub settings: ram_core::neuron_memory::EvalSettings,
	pub neuron_sample_rate: f32,
	pub rng_seed: u64,
	pub adapt_config: &'a crate::adaptation::AdaptationConfig,
	pub generation: usize,
}

/// One genome's trained memory plus the layout the stats passes read.
struct TrainedState
{
	export: GenomeExport,
	cluster_to_group: Vec<(usize, usize)>,
	cluster_neuron_starts: Vec<usize>,
	neuron_conn_offsets: Vec<usize>,
	per_neuron_bits: Vec<usize>,
	neurons_per_cluster: Vec<usize>,
	connections: Vec<i64>,
	genome_idx: usize,
}

/// The genesis cycle's first half on `rows`: train each genome, compute its neuron / cluster
/// statistics from the trained memory, apply the enabled passes (synaptogenesis,
/// neurogenesis, axonogenesis) and the receptive-field projection. Returns the adapted
/// architectures, one per genome in order; NO scoring happens here (IDS-100: the caller
/// scores through the shared K-fold scorer). Outside the active schedule window (adaptation
/// rate 0) or with no pass enabled, every genome comes back unchanged. A cancel request
/// leaves the not-yet-adapted genomes unchanged (the vector is always complete).
pub fn adapt_genomes_on_train(
	genomes: &[ram_core::super_genome::FlatGenome],
	rows: &GenesisTrainRows,
	knobs: &GenesisKnobs,
) -> Vec<AdaptedGenome>
{
	let rate = crate::adaptation::adaptation_rate(knobs.generation, knobs.adapt_config);
	if rate == 0.0 || !genesis_enabled(knobs.adapt_config)
	{
		return genomes.iter().map(AdaptedGenome::unchanged).collect();
	}
	let (packed, words) = ram_core::neuron_memory::pack_packed_to_u64(rows.input_bits);
	let batch_size = genesis_batch_size(genomes, rows, knobs);
	let mut out: Vec<AdaptedGenome> = Vec::with_capacity(genomes.len());
	for (batch_idx, chunk) in genomes.chunks(batch_size).enumerate()
	{
		// Cooperative SIGTERM cancellation at the batch boundary.
		if ram_core::cancel::check_cancel()
		{
			break;
		}
		let start = batch_idx * batch_size;
		let trained: Vec<TrainedState> =
			chunk.par_iter().enumerate().map(|(i, g)| train_for_stats(g, start + i, rows, knobs, &packed, words)).collect();
		out.extend(trained.par_iter().map(|s| adapt_trained(s, rows, knobs, &packed, words, rate)).collect::<Vec<_>>());
	}
	out.extend(genomes[out.len()..].iter().map(AdaptedGenome::unchanged));
	out
}

/// Any genesis pass enabled. Axonogenesis alone counts (before IDS-100 an axonogenesis-only
/// phase fell through to the unadapted path and never rewired).
fn genesis_enabled(config: &crate::adaptation::AdaptationConfig) -> bool
{
	config.synaptogenesis_enabled || config.neurogenesis_enabled || config.axonogenesis_enabled
}

/// Genomes per batch: WNN_BATCH_SIZE, else a 40 % memory budget (adaptation keeps the trained
/// memories alive through the stats passes); worst genome, trained shape.
fn genesis_batch_size(genomes: &[ram_core::super_genome::FlatGenome], rows: &GenesisTrainRows, knobs: &GenesisKnobs) -> usize
{
	let explicit = std::env::var("WNN_BATCH_SIZE").ok().and_then(|s| s.parse::<usize>().ok());
	let size = explicit.unwrap_or_else(|| {
		let budget_gb = get_available_memory_gb() * 0.4;
		let settings = knobs.settings;
		budget_batch_size(
			genomes,
			budget_gb,
			rayon::current_num_threads(),
			rows.num_train,
			knobs.neuron_sample_rate,
			settings.memory_mode,
			settings.write_rule(),
		)
	});
	size.max(1)
}

/// Phase 1 for one genome: its layout, its connections and its trained memory.
fn train_for_stats(
	genome: &ram_core::super_genome::FlatGenome,
	genome_idx: usize,
	rows: &GenesisTrainRows,
	knobs: &GenesisKnobs,
	packed: &[u64],
	words: usize,
) -> TrainedState
{
	let neurons_per_cluster = genome.neurons_per_cluster.to_vec();
	let per_neuron_bits = genome.bits.to_vec();
	let (cluster_neuron_starts, neuron_conn_offsets) = build_neuron_metadata(&per_neuron_bits, &neurons_per_cluster);
	let groups = build_groups(&per_cluster_max_bits(&per_neuron_bits, &neurons_per_cluster), &neurons_per_cluster);
	let cluster_to_group = cluster_to_group_map(&groups, knobs.num_clusters);
	let connections = genome_connections(genome, genome_idx, knobs.total_input_bits);
	let layout = TrainLayout {
		bits: &per_neuron_bits,
		neurons: &neurons_per_cluster,
		connections: &connections,
		groups: &groups,
		cluster_neuron_starts: &cluster_neuron_starts,
		neuron_conn_offsets: &neuron_conn_offsets,
		cluster_to_group: &cluster_to_group,
	};
	let export = train_genome_export(&layout, genome_idx, rows, knobs, packed, words);
	TrainedState {
		export,
		cluster_to_group,
		cluster_neuron_starts,
		neuron_conn_offsets,
		per_neuron_bits,
		neurons_per_cluster,
		connections,
		genome_idx,
	}
}

/// Cluster id -> (group index, local index).
fn cluster_to_group_map(groups: &[ConfigGroup], num_clusters: usize) -> Vec<(usize, usize)>
{
	let mut map = vec![(0, 0); num_clusters];
	for (gi, group) in groups.iter().enumerate()
	{
		for (li, &cid) in group.cluster_ids.iter().enumerate()
		{
			map[cid] = (gi, li);
		}
	}
	map
}

/// The genome's connections; an empty flat (kernel-generated wiring) draws them from a
/// per-genome seed, as the pre-IDS-100 path did.
fn genome_connections(genome: &ram_core::super_genome::FlatGenome, genome_idx: usize, total_input_bits: usize) -> Vec<i64>
{
	if !genome.connections.is_empty()
	{
		return genome.connections.to_vec();
	}
	use rand::{Rng, SeedableRng};
	let mut rng = rand::rngs::SmallRng::seed_from_u64((genome_idx * 12345) as u64);
	let total: usize = genome.bits.iter().sum();
	(0..total).map(|_| rng.gen_range(0..total_input_bits as i64)).collect()
}

/// One genome's layout, borrowed for training.
struct TrainLayout<'a>
{
	bits: &'a [usize],
	neurons: &'a [usize],
	connections: &'a [i64],
	groups: &'a [ConfigGroup],
	cluster_neuron_starts: &'a [usize],
	neuron_conn_offsets: &'a [usize],
	cluster_to_group: &'a [(usize, usize)],
}

/// Train one genome via Option B (Path 2); on an Option B error, the dense path.
fn train_genome_export(
	layout: &TrainLayout,
	genome_idx: usize,
	rows: &GenesisTrainRows,
	knobs: &GenesisKnobs,
	packed: &[u64],
	words: usize,
) -> GenomeExport
{
	let settings = knobs.settings;
	train_single_via_marker(
		layout.bits,
		layout.neurons,
		layout.connections,
		knobs.num_clusters,
		rows.input_bits,
		rows.targets,
		rows.negatives,
		rows.num_train,
		rows.num_negatives,
		knobs.total_input_bits,
		settings.empty_value,
		knobs.neuron_sample_rate,
		knobs.rng_seed, // IDS-50: one seed per call, never the genome's batch position
		rows.class_weights,
		settings.memory_mode,
		settings.write_rule(),
	)
	.unwrap_or_else(|reason| {
		eprintln!("[PATH2_FALLBACK] adapt_genomes_on_train g={genome_idx} → dense: {reason}");
		train_genome_export_dense(layout, rows, knobs, packed, words)
	})
}

/// The dense training fallback → GenomeExport.
fn train_genome_export_dense(
	layout: &TrainLayout,
	rows: &GenesisTrainRows,
	knobs: &GenesisKnobs,
	packed: &[u64],
	words: usize,
) -> GenomeExport
{
	let settings = knobs.settings;
	let mut memories: Vec<GroupMemory> =
		layout.groups.iter().map(|g| GroupMemory::new(g.total_neurons(), g.bits, settings.memory_mode)).collect();
	let gpu_addresses =
		try_gpu_addresses_adaptive(packed, words, layout.bits, layout.neuron_conn_offsets, layout.connections, rows.num_train);
	train_genome_in_slot(
		&mut memories,
		layout.groups,
		layout.connections,
		layout.bits,
		layout.cluster_neuron_starts,
		layout.neuron_conn_offsets,
		layout.cluster_to_group,
		rows.input_bits,
		rows.targets,
		rows.negatives,
		rows.num_train,
		rows.num_negatives,
		knobs.total_input_bits,
		gpu_addresses.as_deref(),
		knobs.neuron_sample_rate,
		knobs.rng_seed,
		settings.memory_mode,
		settings.write_rule(),
		rows.class_weights,
		true,
	);
	let gpu_connections = reorganize_connections_for_gpu(layout.connections, layout.bits, layout.neurons, layout.groups);
	export_genome_for_gpu(&memories, layout.groups, &gpu_connections)
}

/// Phase 2 for one genome: stats from the ORIGINAL trained state (they must match the trained
/// memory's architecture), then the enabled passes and the receptive-field projection.
fn adapt_trained(
	state: &TrainedState,
	rows: &GenesisTrainRows,
	knobs: &GenesisKnobs,
	packed: &[u64],
	words: usize,
	rate: f32,
) -> AdaptedGenome
{
	let config = knobs.adapt_config;
	let mode = knobs.settings.memory_mode;
	let empty = knobs.settings.empty_value;
	let neuron_stats = compute_neuron_stats_adaptive(
		&state.per_neuron_bits,
		&state.neurons_per_cluster,
		&state.connections,
		&state.export,
		&state.cluster_to_group,
		&state.cluster_neuron_starts,
		&state.neuron_conn_offsets,
		packed,
		words,
		rows.targets,
		rows.num_train,
		knobs.num_clusters,
		config,
		mode,
		empty,
	);
	let cluster_stats = config.neurogenesis_enabled.then(|| {
		compute_cluster_stats_adaptive(
			&neuron_stats,
			&state.per_neuron_bits,
			&state.neurons_per_cluster,
			&state.connections,
			&state.export,
			&state.cluster_to_group,
			&state.cluster_neuron_starts,
			&state.neuron_conn_offsets,
			packed,
			words,
			rows.targets,
			rows.num_train,
			knobs.num_clusters,
			config,
			mode,
			empty,
		)
	});
	let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(
		knobs.rng_seed.wrapping_add(state.genome_idx as u64 * 777),
	);
	let mut out = AdaptedGenome {
		bits: state.per_neuron_bits.clone(),
		neurons: state.neurons_per_cluster.clone(),
		connections: state.connections.clone(),
		..AdaptedGenome::default()
	};
	let mut cooldowns = vec![0usize; knobs.num_clusters];
	for _pass in 0..config.passes_per_eval
	{
		run_passes(&mut out, state, &neuron_stats, cluster_stats.as_ref(), &mut cooldowns, rows, knobs, packed, words, rate, &mut rng);
	}
	// Receptive fields (ABI 27): the adapted genome — grown/rewired connections,
	// neurogenesis' fresh neurons — re-projected, so the scored genome satisfies the constraint.
	if let Some(rf) = &config.receptive_fields
	{
		rf.project(&out.bits, &mut out.connections, &mut rng).expect("receptive fields: adapted layout");
	}
	out
}

/// One pass set: synaptogenesis, neurogenesis, axonogenesis (each when enabled), in that order.
#[allow(clippy::too_many_arguments)]
fn run_passes(
	out: &mut AdaptedGenome,
	state: &TrainedState,
	neuron_stats: &[crate::adaptation::NeuronStats],
	cluster_stats: Option<&Vec<crate::adaptation::ClusterStats>>,
	cooldowns: &mut Vec<usize>,
	rows: &GenesisTrainRows,
	knobs: &GenesisKnobs,
	packed: &[u64],
	words: usize,
	rate: f32,
	rng: &mut rand::rngs::StdRng,
)
{
	let config = knobs.adapt_config;
	if config.synaptogenesis_enabled
	{
		let (p, g) = crate::adaptation::synaptogenesis_pass(
			&mut out.bits, &mut out.connections, neuron_stats, config, packed, words, rows.num_train, rate, rng,
		);
		out.pruned += p;
		out.grown += g;
	}
	if let Some(cluster_stats) = cluster_stats
	{
		let (a, r) = crate::adaptation::neurogenesis_pass(
			&mut out.bits,
			&mut out.neurons,
			&mut out.connections,
			cluster_stats,
			config,
			knobs.generation,
			cooldowns,
			&state.neurons_per_cluster,
			rows.num_train,
			rate,
			rng,
		);
		out.added += a;
		out.removed += r;
	}
	if config.axonogenesis_enabled
	{
		out.rewired += axonogenesis_pass_adaptive(
			&out.bits,
			&out.neurons,
			&mut out.connections,
			neuron_stats,
			&state.export,
			&state.cluster_to_group,
			&state.cluster_neuron_starts,
			config,
			packed,
			words,
			rows.targets,
			rows.num_train,
			knobs.num_clusters,
			knobs.settings.memory_mode,
			knobs.settings.empty_value,
			rate,
			rng,
		);
	}
}
