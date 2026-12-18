//! The K-fold fitness of a genome batch through the neuron vote cache:
//! look every neuron up, train the missing ones, score from the bits.

use super::neuron_vote_cache::NeuronVoteCache;
use super::synthetic_genomes::{SyntheticGenomes, WantedNeuron};
use super::vote_bits::VoteBits;
use super::vote_cache_context::VoteCacheContext;
use super::vote_cache_scope::VoteCacheScope;
use super::vote_slot::VoteSlot;
use crate::adaptive::{score_search_export, GenomeExport, TRAIN_CANCELLED};
use crate::ids_cache::IDSCache;
use ram_core::neuron_key::NeuronKey;
use ram_core::neuron_memory::{EvalSettings, FALSE_U8, TRUE_U8};
use ram_core::packed_bits::PackedBits;
use ram_core::super_genome::FlatGenome;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// (ce, acc, f1, fpr, threshold, eval_time_ms) — the K-fold result row.
type Row = (f64, f64, f64, f64, f64, u32);

/// A genome the call could not score (cooperative cancel): the uncached
/// path's own "not evaluated" row (`assemble_sorted_results`).
const NOT_EVALUATED: Row = (0.0, 0.0, 0.0, 0.0, 0.5, 0);

/// The bits a call holds: every slot it scores, kept alive past eviction.
type Held = HashMap<VoteSlot, Arc<VoteBits>>;

/// One K-fold call's fixed inputs.
struct FoldCall<'a>
{
	cache: &'a IDSCache,
	held_out: usize,
	settings: EvalSettings,
	neuron_sample_rate: f32,
	rng_seed: u64,
	/// Seconds spent reading trained cells into bits (inside the train phase).
	harvest_secs: std::cell::Cell<f64>,
}

/// `evaluate_genomes_ids_kfold_hybrid` through `store`: same rows, bit for
/// bit, for every in-scope call; `Err` (never a fallback) for the rest.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_kfold_cached(
	cache: &IDSCache,
	store: &Mutex<NeuronVoteCache>,
	genomes_bits_flat: &[usize],
	genomes_neurons_flat: &[usize],
	genomes_connections_flat: &[i64],
	num_genomes: usize,
	held_out: usize,
	empty_value: f32,
	neuron_sample_rate: f32,
	rng_seed: u64,
) -> Result<Vec<Row>, String>
{
	VoteCacheScope::cache(cache)?;
	if held_out >= cache.num_parts()
	{
		return Err(format!("ids_neuron_cache: held-out fold {held_out} >= {} folds", cache.num_parts()));
	}
	let genomes = FlatGenome::split_batch(
		genomes_bits_flat,
		genomes_neurons_flat,
		genomes_connections_flat,
		num_genomes,
		cache.num_genome_clusters(),
	);
	VoteCacheScope::call(&genomes, neuron_sample_rate)?;
	let settings = cache.eval_settings(empty_value);
	let call = FoldCall { cache, held_out, settings, neuron_sample_rate, rng_seed, harvest_secs: Default::default() };
	let mut store = store.lock().map_err(|_| "ids_neuron_cache: the cache lock is poisoned".to_string())?;
	store.begin_call(VoteCacheContext::of(cache, empty_value, neuron_sample_rate, rng_seed));
	store.stats_mut().genomes_scored += num_genomes as u64;
	let started = std::time::Instant::now();
	let slots: Vec<Vec<VoteSlot>> = genomes.iter().map(|g| VoteSlot::of_genome(g, held_out as u32)).collect();
	let (mut held, missing) = lookup(&mut store, &slots);
	let trained = match call.train_missing(&mut store, &mut held, &missing, &genomes)
	{
		Ok(n) => n,
		Err(e) if e == TRAIN_CANCELLED => return Ok(vec![NOT_EVALUATED; num_genomes]),
		Err(e) => return Err(e),
	};
	let train_secs = started.elapsed().as_secs_f64();
	let rows = call.score(&genomes, &slots, &held, train_secs * 1000.0 / num_genomes.max(1) as f64)?;
	store.evict_to_cap();
	let secs = [train_secs, call.harvest_secs.get(), started.elapsed().as_secs_f64() - train_secs];
	log_call(&store, held_out, num_genomes, &held, &missing, trained, secs);
	Ok(rows)
}

/// Every distinct slot of the call: its cached bits, or listed as missing
/// (first-appearance order).
fn lookup(store: &mut NeuronVoteCache, slots: &[Vec<VoteSlot>]) -> (Held, Vec<VoteSlot>)
{
	let (mut held, mut missing) = (Held::new(), Vec::new());
	let mut seen: std::collections::HashSet<&VoteSlot> = std::collections::HashSet::new();
	for slot in slots.iter().flatten().filter(|s| seen.insert(*s))
	{
		match store.get(slot)
		{
			Some(bits) =>
			{
				held.insert(slot.clone(), bits);
			}
			None => missing.push(slot.clone()),
		}
	}
	store.stats_mut().hits += held.len() as u64;
	store.stats_mut().misses += missing.len() as u64;
	(held, missing)
}

impl FoldCall<'_>
{
	/// Train every missing slot (one production train pass per bit width) and
	/// put its bits in `store` and `held`. Returns the synthetic genomes trained.
	fn train_missing(
		&self,
		store: &mut NeuronVoteCache,
		held: &mut Held,
		missing: &[VoteSlot],
		genomes: &[FlatGenome],
	) -> Result<usize, String>
	{
		if missing.is_empty()
		{
			return Ok(0);
		}
		let (_, train) = self.cache.kfold_train_set_with_rows(self.held_out);
		let eval = self.cache.train_subset(self.held_out);
		let max_neurons = genomes.iter().map(|g| g.bits.len()).max().unwrap_or(1);
		let mut trained = 0usize;
		for (bits, wanted) in wanted_by_bits(missing)
		{
			let packed = SyntheticGenomes::pack(&wanted, &fillers(genomes, bits)?, max_neurons);
			self.train_packed(&packed, &train, &eval.input_bits, store, held)?;
			trained += packed.num_genomes;
		}
		store.stats_mut().genomes_trained += trained as u64;
		Ok(trained)
	}

	/// Train `packed` through the production trainer; harvest each export.
	fn train_packed(
		&self,
		packed: &SyntheticGenomes,
		train: &crate::ids_cache::IDSSubset,
		eval_rows: &PackedBits,
		store: &mut NeuronVoteCache,
		held: &mut Held,
	) -> Result<(), String>
	{
		let k = self.cache.num_genome_clusters();
		let mut harvest = |g: usize, export: &GenomeExport| -> Result<(), String> {
			let npc = &packed.neurons[g * k..(g + 1) * k];
			let columns = self.neuron_columns(export, eval_rows, npc)?;
			store.stats_mut().neurons_trained += columns.len() as u64;
			for ((key, ordinal), bits) in packed.slots[g].iter().zip(columns)
			{
				let slot = VoteSlot { key: key.clone(), ordinal: *ordinal, fold: self.held_out as u32 };
				let bits = Arc::new(bits);
				store.insert(slot.clone(), bits.clone());
				held.insert(slot, bits);
			}
			store.evict_to_cap();
			Ok(())
		};
		crate::adaptive::train_genomes_each_export(
			&packed.bits,
			&packed.neurons,
			&packed.connections,
			packed.num_genomes,
			k,
			&train.input_bits,
			&train.targets,
			&train.negatives,
			train.num_examples,
			self.cache.num_negatives(),
			self.cache.total_features(),
			self.settings,
			self.neuron_sample_rate,
			self.rng_seed,
			self.cache.class_weights(),
			&mut harvest,
		)
	}

	/// Each neuron's fired-bit per held-out row, read from the trained export
	/// by the production cell reader. Any cell other than FALSE / TRUE is an
	/// error: a cached bit could not replay it.
	fn neuron_columns(&self, export: &GenomeExport, eval_rows: &PackedBits, npc: &[usize]) -> Result<Vec<VoteBits>, String>
	{
		let started = std::time::Instant::now();
		let rows = eval_rows.num_rows();
		let total: usize = npc.iter().sum();
		let cells = export.neuron_cells(eval_rows, rows, npc, self.settings, false)?;
		if cells.par_iter().any(|&c| c != FALSE_U8 && c != TRUE_U8)
		{
			return Err("ids_neuron_cache: a trained cell is neither FALSE nor TRUE (not a BINARY output)".to_string());
		}
		let columns = (0..total).into_par_iter().map(|j| VoteBits::from_fn(rows, |r| cells[r * total + j] == TRUE_U8)).collect();
		self.harvest_secs.set(self.harvest_secs.get() + started.elapsed().as_secs_f64());
		Ok(columns)
	}

	/// Score every genome from its held bits through the production scorer (the K-fold
	/// scorer of the cache's `ids_search_threshold` rule: the default argmax, or the binary
	/// two-cluster held-out margin τ — IDS-98, worker ABI 38).
	fn score(&self, genomes: &[FlatGenome], slots: &[Vec<VoteSlot>], held: &Held, train_ms: f64) -> Result<Vec<Row>, String>
	{
		let targets = self.cache.fold_targets(self.held_out);
		let (metal, sparse_metal) = (crate::adaptive::get_metal_evaluator(), crate::adaptive::get_sparse_metal_evaluator());
		let mut rows = Vec::with_capacity(genomes.len());
		for (genome, genome_slots) in genomes.iter().zip(slots)
		{
			let started = std::time::Instant::now();
			let columns: Vec<&VoteBits> =
				genome_slots.iter().map(|s| held_bits(held, s, targets.len())).collect::<Result<_, _>>()?;
			let matrix = vote_matrix(&columns, targets.len());
			let export = GenomeExport::from_neuron_votes(genome.neurons_per_cluster, genome.bits[0]);
			let (ce, acc, f1, fpr, threshold) = score_search_export(
				self.cache.search_threshold(),
				&export,
				&matrix,
				targets,
				targets.len(),
				genome.neurons_per_cluster.len(),
				columns.len(),
				self.settings,
				metal.as_deref(),
				sparse_metal.as_deref(),
				None,
			);
			let ms = (train_ms + started.elapsed().as_secs_f64() * 1000.0).round().clamp(0.0, u32::MAX as f64) as u32;
			rows.push((ce, acc, f1, fpr, threshold, ms));
		}
		Ok(rows)
	}
}

/// `slot`'s bits, which must cover exactly the fold's `rows` held-out rows.
fn held_bits<'a>(held: &'a Held, slot: &VoteSlot, rows: usize) -> Result<&'a VoteBits, String>
{
	let bits = held.get(slot).ok_or("ids_neuron_cache: a slot was neither cached nor trained")?;
	if bits.rows() != rows
	{
		return Err(format!("ids_neuron_cache: cached bits cover {} rows, the fold has {rows}", bits.rows()));
	}
	Ok(bits.as_ref())
}

/// Missing slots as neurons to train, per bit width (ascending): a key missing
/// at ordinal k trains copies 0..=k (the trainer counts ordinals itself).
fn wanted_by_bits(missing: &[VoteSlot]) -> Vec<(usize, Vec<WantedNeuron>)>
{
	let mut index: HashMap<&NeuronKey, usize> = HashMap::new();
	let mut wanted: Vec<WantedNeuron> = Vec::new();
	for slot in missing
	{
		let at = *index.entry(&slot.key).or_insert_with(|| {
			wanted.push(WantedNeuron { key: slot.key.clone(), copies: 0 });
			wanted.len() - 1
		});
		wanted[at].copies = wanted[at].copies.max(slot.ordinal + 1);
	}
	let mut by_bits: std::collections::BTreeMap<usize, Vec<WantedNeuron>> = std::collections::BTreeMap::new();
	for w in wanted
	{
		by_bits.entry(w.key.bits as usize).or_default().push(w);
	}
	by_bits.into_iter().collect()
}

/// For every cluster, the first neuron of that cluster in a `bits`-wide
/// genome of the call (in scope every genome has a neuron in every cluster).
fn fillers(genomes: &[FlatGenome], bits: usize) -> Result<Vec<NeuronKey>, String>
{
	let genome = genomes
		.iter()
		.find(|g| g.bits.first() == Some(&bits))
		.ok_or_else(|| format!("ids_neuron_cache: no {bits}-bit genome to take filler neurons from"))?;
	let keys: Vec<NeuronKey> = NeuronKey::genome_keys(genome.bits, genome.neurons_per_cluster, genome.connections).collect();
	let mut start = 0usize;
	let mut out = Vec::with_capacity(genome.neurons_per_cluster.len());
	for &n in genome.neurons_per_cluster
	{
		out.push(keys.get(start).cloned().ok_or("ids_neuron_cache: a genome has a cluster without neurons")?);
		start += n;
	}
	Ok(out)
}

/// The vote matrix of a genome: row = held-out example, column j = logical
/// neuron j's bit. Filled 64 rows (one `VoteBits` word) at a time.
fn vote_matrix(columns: &[&VoteBits], rows: usize) -> PackedBits
{
	let bytes_per_row = columns.len().div_ceil(8);
	let mut bytes = vec![0u8; rows * bytes_per_row];
	bytes.par_chunks_mut(bytes_per_row * 64).enumerate().for_each(|(word, chunk)| {
		for (j, column) in columns.iter().enumerate()
		{
			let mut fired = column.words()[word];
			while fired != 0
			{
				let row = fired.trailing_zeros() as usize;
				chunk[row * bytes_per_row + j / 8] |= 1u8 << (j % 8);
				fired &= fired - 1;
			}
		}
	});
	PackedBits::from_packed_bytes(bytes, columns.len())
}

/// One line per call. `secs` = [train (harvest included), harvest, score].
fn log_call(
	store: &NeuronVoteCache,
	fold: usize,
	genomes: usize,
	held: &Held,
	missing: &[VoteSlot],
	trained: usize,
	secs: [f64; 3],
)
{
	let stats = store.stats();
	eprintln!(
		"[NEURON_CACHE] fold={fold} genomes={genomes} slots={} missing={} trained_genomes={trained} \
		 train={:.2}s (harvest {:.2}s) score={:.2}s entries={} mb={:.1}/{:.0} evictions={}",
		held.len(),
		missing.len(),
		secs[0],
		secs[1],
		secs[2],
		stats.entries,
		stats.bytes as f64 / 1e6,
		store.cap_bytes() as f64 / 1e6,
		stats.evictions
	);
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// The matrix holds column j's bit r at (row r, bit j) — the layout the
	/// vote export's connections (`column j`) read.
	#[test]
	fn vote_matrix_transposes_columns()
	{
		let rows = 131usize;
		let fired = |j: usize, r: usize| (r * 7 + j * 13) % 5 < 2;
		let columns: Vec<VoteBits> = (0..19).map(|j| VoteBits::from_fn(rows, |r| fired(j, r))).collect();
		let matrix = vote_matrix(&columns.iter().collect::<Vec<_>>(), rows);
		assert_eq!((matrix.num_rows(), matrix.total_bits()), (rows, 19));
		for r in 0..rows
		{
			for j in 0..19
			{
				assert_eq!(matrix.bit(r, j), fired(j, r), "row {r} column {j}");
				assert_eq!(columns[j].bit(r), fired(j, r));
			}
		}
	}

	#[test]
	fn a_key_missing_at_a_high_ordinal_trains_every_lower_copy()
	{
		let key = NeuronKey::of(1, 14, &[3; 14]);
		let other = NeuronKey::of(0, 20, &[4; 20]);
		let slot = |key: &NeuronKey, ordinal: u32| VoteSlot { key: key.clone(), ordinal, fold: 0 };
		let wanted = wanted_by_bits(&[slot(&key, 2), slot(&other, 0), slot(&key, 1)]);
		assert_eq!(wanted.len(), 2, "one group per width");
		assert_eq!((wanted[0].0, wanted[0].1[0].copies), (14, 3));
		assert_eq!((wanted[1].0, wanted[1].1[0].copies), (20, 1));
	}
}
