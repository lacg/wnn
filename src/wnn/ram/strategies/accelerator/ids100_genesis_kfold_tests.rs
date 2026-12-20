//! IDS-100 (worker ABI 39): the genesis (synaptogenesis / neurogenesis / axonogenesis) fitness
//! is K-fold cross-validation on the 80 % TRAIN partition, scored by the SAME K-fold scorer as
//! grid / GA / TS. Before ABI 39 the genesis evaluation trained one train subset and scored the
//! eval (TEST) partition, so the test set drove genesis selection.
//!
//! - the test (eval) and val rows are never read: swapping them leaves every row and every
//!   carried genome bit-identical;
//! - fold f's adaptation never reads fold f's rows (poisoning them leaves it unchanged);
//! - the score IS `try_evaluate_genomes_ids_kfold_per_fold_mean_hybrid` on the per-fold
//!   adaptations, under both ids_search_threshold rules, single- and two-cluster;
//! - outside the schedule window (rate 0) it is `evaluate_genomes_ids_kfold_mean_hybrid` bit
//!   for bit and the genome comes back unchanged;
//! - CPU fallback vs Metal on the fold-adapted genomes' held-out scoring.

use crate::adaptation::AdaptationConfig;
use crate::adaptive::{evaluate_genome_hybrid, AdaptedGenome, SearchThreshold};
use crate::ids_cache::{
	evaluate_genomes_ids_kfold_mean_hybrid, genesis_fold_flats, try_evaluate_genomes_ids_kfold_adaptive,
	try_evaluate_genomes_ids_kfold_per_fold_mean_hybrid, FoldGenomes, GenesisKfoldResult, IDSCache,
};
use ram_core::neuron_memory::{EvalSettings, QUAD_WEIGHTED};
use ram_core::packed_bits::PackedBits;
use ram_core::super_genome::FlatGenome;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const TIB: usize = 24;
const PARTS: usize = 5;
const SEED: u64 = 100;
const RNG: u64 = 7;

/// Row bools + labels: the label is a noisy rule over bits 0..4 (~25 % attacks); bits 18..24
/// are near-constant (low entropy), the inputs axonogenesis rewires away from.
fn split(n: usize, rng: &mut SmallRng) -> (Vec<bool>, Vec<i64>)
{
	let mut bools = Vec::with_capacity(n * TIB);
	let mut labels = Vec::with_capacity(n);
	for _ in 0..n
	{
		let row: Vec<bool> = (0..TIB).map(|b| rng.gen_bool(if b < 18 { 0.5 } else { 0.02 })).collect();
		let signal = row[0] && row[1] || row[2] && row[3] && row[4];
		labels.push((if rng.gen_bool(0.85) { signal } else { rng.gen_bool(0.3) }) as i64);
		bools.extend(row);
	}
	(bools, labels)
}

struct Data
{
	train: (Vec<bool>, Vec<i64>),
	eval: (Vec<bool>, Vec<i64>),
	val: (Vec<bool>, Vec<i64>),
}

impl Data
{
	fn new(n_train: usize, seed: u64) -> Self
	{
		let mut rng = SmallRng::seed_from_u64(seed);
		Self { train: split(n_train, &mut rng), eval: split(n_train / 3, &mut rng), val: split(n_train / 4, &mut rng) }
	}

	/// A binary cache (single- or two-cluster), QUAD_WEIGHTED, val partition present.
	fn cache(&self, single_cluster: bool, rule: SearchThreshold) -> IDSCache
	{
		let packed = |b: &Vec<bool>| PackedBits::from_bool_slice(b, TIB);
		let mut cache = IDSCache::new(
			packed(&self.train.0),
			self.train.1.clone(),
			packed(&self.eval.0),
			self.eval.1.clone(),
			Some(packed(&self.val.0)),
			Some(self.val.1.clone()),
			2,
			TIB,
			PARTS,
			1,
			SEED,
			false,
			single_cluster,
			false,
			1.0,
		);
		cache.memory_mode = QUAD_WEIGHTED;
		cache.set_search_threshold(rule).unwrap();
		cache
	}
}

/// Two genomes per cluster count: 16 neurons x 10 bits and 8 neurons x 14 bits per cluster.
fn genomes(clusters: usize) -> (Vec<usize>, Vec<usize>, Vec<i64>)
{
	let mut rng = SmallRng::seed_from_u64(11 + clusters as u64);
	let (mut bits, mut neurons) = (Vec::new(), Vec::new());
	for (n, w) in [(16usize, 10usize), (8, 14)]
	{
		bits.extend(std::iter::repeat(w).take(n * clusters));
		neurons.extend(std::iter::repeat(n).take(clusters));
	}
	let conns = (0..bits.iter().sum::<usize>()).map(|_| rng.gen_range(0..TIB as i64)).collect();
	(bits, neurons, conns)
}

fn config(syn: bool, neuro: bool, axon: bool, warmup: usize) -> AdaptationConfig
{
	AdaptationConfig {
		synaptogenesis_enabled: syn,
		neurogenesis_enabled: neuro,
		axonogenesis_enabled: axon,
		warmup_generations: warmup,
		cooldown_iterations: 0,
		total_generations: 100,
		min_bits: 4,
		max_bits: 16,
		total_input_bits: TIB,
		stats_sample_size: 0,
		..Default::default()
	}
}

fn run(cache: &IDSCache, cfg: &AdaptationConfig) -> Vec<GenesisKfoldResult>
{
	let (b, n, c) = genomes(cache.num_genome_clusters());
	let folds: Vec<usize> = (0..PARTS).collect();
	try_evaluate_genomes_ids_kfold_adaptive(cache, &b, &n, &c, 2, &folds, 0.5, 1.0, RNG, cfg, 1).expect("in-scope genesis")
}

type RowBits = ([u64; 5], AdaptedGenome);

fn row_bits(rows: &[GenesisKfoldResult]) -> Vec<RowBits>
{
	rows.iter()
		.map(|r| {
			let m = r.metrics;
			([m.0, m.1, m.2, m.3, m.4].map(f64::to_bits), r.genome.clone())
		})
		.collect()
}

fn changed(rows: &[GenesisKfoldResult]) -> usize
{
	rows.iter().map(|r| r.genome.pruned + r.genome.grown + r.genome.added + r.genome.removed + r.genome.rewired).sum()
}

#[test]
fn genesis_never_reads_the_test_or_val_rows()
{
	let data = Data::new(900, 0x100);
	let other = Data::new(1200, 0x200);
	let swapped = Data { train: data.train.clone(), eval: other.eval.clone(), val: other.val.clone() };
	for single in [true, false]
	{
		for rule in [SearchThreshold::TrainCalib, SearchThreshold::HeldoutF1Opt]
		{
			let cfg = config(true, true, false, 0);
			let a = run(&data.cache(single, rule), &cfg);
			assert!(changed(&a) > 0, "single={single}: genesis never adapted — the test would prove nothing");
			let b = run(&swapped.cache(single, rule), &cfg);
			assert_eq!(row_bits(&a), row_bits(&b), "single={single} {rule:?}: test/val rows reached genesis");
		}
	}
}

#[test]
fn a_folds_adaptation_never_reads_its_held_out_fold()
{
	let data = Data::new(900, 0x300);
	let base = data.cache(true, SearchThreshold::TrainCalib);
	let cfg = config(true, true, false, 0);
	let (b, n, c) = genomes(1);
	let flat = FlatGenome::split_batch(&b, &n, &c, 2, 1);
	let knobs = base.genesis_knobs(0.5, 1.0, RNG, &cfg, 1);
	for fold in 0..PARTS
	{
		// Same labels (so the same stratified folds), fold `fold`'s rows' features inverted.
		let mut poisoned = Data { train: data.train.clone(), eval: data.eval.clone(), val: data.val.clone() };
		for &row in base.fold_rows(fold)
		{
			let r = row as usize;
			poisoned.train.0[r * TIB..(r + 1) * TIB].iter_mut().for_each(|x| *x = !*x);
		}
		let cache = poisoned.cache(true, SearchThreshold::TrainCalib);
		assert_eq!(cache.fold_rows(fold), base.fold_rows(fold), "labels unchanged -> same partition");
		assert_eq!(
			genesis_fold_flats(&base, &flat, fold, &knobs),
			genesis_fold_flats(&cache, &flat, fold, &knobs),
			"fold {fold}'s own rows reached its adaptation"
		);
	}
}

#[test]
fn genesis_score_is_the_shared_kfold_scorer_on_the_per_fold_adaptations()
{
	let data = Data::new(900, 0x400);
	let cfg = config(true, true, false, 0);
	let folds: Vec<usize> = (0..PARTS).collect();
	for single in [true, false]
	{
		for rule in [SearchThreshold::TrainCalib, SearchThreshold::HeldoutF1Opt]
		{
			let cache = data.cache(single, rule);
			let rows = run(&cache, &cfg);
			let (b, n, c) = genomes(cache.num_genome_clusters());
			let flat = FlatGenome::split_batch(&b, &n, &c, 2, cache.num_genome_clusters());
			let knobs = cache.genesis_knobs(0.5, 1.0, RNG, &cfg, 1);
			let per_fold: Vec<_> = folds.iter().map(|&f| genesis_fold_flats(&cache, &flat, f, &knobs)).collect();
			let refs: Vec<FoldGenomes> = per_fold.iter().map(|(b, n, c)| (b.as_slice(), n.as_slice(), c.as_slice())).collect();
			let (want, _) = try_evaluate_genomes_ids_kfold_per_fold_mean_hybrid(&cache, &refs, 2, &folds, 0.5, 1.0, RNG).unwrap();
			for (g, (r, w)) in rows.iter().zip(&want).enumerate()
			{
				let (got, want) = (r.metrics, *w);
				let bits = |m: (f64, f64, f64, f64, f64, u32)| [m.0, m.1, m.2, m.3, m.4].map(f64::to_bits);
				assert_eq!(bits(got), bits(want), "single={single} {rule:?} genome {g}");
			}
			let carried = crate::adaptive::adapt_genomes_on_train(&flat, &cache.genesis_rows(cache.full_train()), &knobs);
			assert_eq!(rows.iter().map(|r| r.genome.clone()).collect::<Vec<_>>(), carried, "carried = adapted on full train");
		}
	}
}

#[test]
fn inactive_genesis_is_the_kfold_mean_bit_for_bit()
{
	let data = Data::new(900, 0x500);
	let cfg = config(true, true, true, 1000); // generation 1 < warmup -> rate 0
	let folds: Vec<usize> = (0..PARTS).collect();
	for single in [true, false]
	{
		for rule in [SearchThreshold::TrainCalib, SearchThreshold::HeldoutF1Opt]
		{
			let cache = data.cache(single, rule);
			let rows = run(&cache, &cfg);
			let (b, n, c) = genomes(cache.num_genome_clusters());
			let want = evaluate_genomes_ids_kfold_mean_hybrid(&cache, &b, &n, &c, 2, &folds, 0.5, 1.0, RNG);
			let flat = FlatGenome::split_batch(&b, &n, &c, 2, cache.num_genome_clusters());
			for (g, (r, w)) in rows.iter().zip(&want).enumerate()
			{
				let five = |m: (f64, f64, f64, f64, f64, u32)| [m.0, m.1, m.2, m.3, m.4].map(f64::to_bits);
				assert_eq!(five(r.metrics), five(*w), "single={single} {rule:?} genome {g}: rate 0 = the plain K-fold mean");
				assert_eq!(r.genome, AdaptedGenome::unchanged(&flat[g]));
			}
		}
	}
}

#[test]
fn axonogenesis_alone_adapts()
{
	let data = Data::new(900, 0x600);
	let rows = run(&data.cache(true, SearchThreshold::TrainCalib), &config(false, false, true, 0));
	let rewired: usize = rows.iter().map(|r| r.genome.rewired).sum();
	assert!(rewired > 0, "an axonogenesis-only phase must rewire (it fell through before IDS-100)");
}

#[test]
fn genesis_refuses_the_reward_write_refinement()
{
	let data = Data::new(300, 0x700);
	let mut cache = data.cache(true, SearchThreshold::TrainCalib);
	let refine = crate::ids_learn::IdsRewardRefine {
		cost: vec![0.0, 1.0, 1.0, 0.0],
		iterations: 1,
		n_pairs: 4,
		rows_per_episode: 32,
		eps: 0.1,
		kappa: 1,
		w_scale: 1.0,
		w_max: 4,
		write_cap: 0.05,
		seed: 1,
	};
	cache.set_reward_refine(Some(refine)).unwrap();
	let (b, n, c) = genomes(1);
	let cfg = config(true, false, false, 0);
	assert!(try_evaluate_genomes_ids_kfold_adaptive(&cache, &b, &n, &c, 2, &[0, 1], 0.5, 1.0, RNG, &cfg, 1).is_err());
	assert!(try_evaluate_genomes_ids_kfold_adaptive(&data.cache(true, SearchThreshold::TrainCalib), &b, &n, &c, 2, &[], 0.5, 1.0, RNG, &cfg, 1).is_err());
}

fn metal_off() -> bool
{
	std::env::var("WNN_NO_METAL").is_ok()
}

/// CPU fallback vs Metal for the genesis held-out scoring: each fold's adapted genome
/// (synaptogenesis: neuron counts unchanged, power-of-two so the GPU's `sum * rcp(n)` is
/// exact) trained on the fold's training set and scored on its held-out fold (the held-out F1
/// sweep, as ids98's parity test) must agree bit for bit.
#[test]
fn cpu_fallback_matches_gpu_genesis_heldout()
{
	if !crate::marker_train::batched_path::trainer_available() || metal_off()
	{
		eprintln!("[ids100] no Metal device — skipping");
		return;
	}
	let (gpu_dense, gpu_sparse) =
		(crate::metal_ramlm::MetalRAMLMEvaluator::new().ok(), ram_core::metal_sparse::MetalSparseEvaluator::new().ok());
	assert!(gpu_dense.is_some() && gpu_sparse.is_some(), "GPU scorers unavailable");
	let data = Data::new(3000, 0x800);
	let cache = data.cache(true, SearchThreshold::HeldoutF1Opt);
	let cfg = config(true, false, false, 0);
	let (b, n, c) = genomes(1);
	let flat = FlatGenome::split_batch(&b, &n, &c, 2, 1);
	let knobs = cache.genesis_knobs(0.5, 1.0, RNG, &cfg, 1);
	let base = EvalSettings { memory_mode: QUAD_WEIGHTED, empty_value: 0.5, ..Default::default() };
	let (_, settings) = SearchThreshold::HeldoutF1Opt.scoring(None, base);
	let mut adapted = 0;
	for fold in 0..PARTS
	{
		let (fb, fnc, fc) = genesis_fold_flats(&cache, &flat, fold, &knobs);
		adapted += (fb != b || fc != c) as usize;
		let (_, train) = cache.kfold_train_set_with_rows(fold);
		let held = cache.train_subset(fold);
		let (mut n0, mut c0) = (0usize, 0usize);
		for g in 0..2
		{
			let gb = fb[n0..n0 + fnc[g]].to_vec();
			let width: usize = gb.iter().sum();
			let export = crate::marker_train::batched_path::batched_train_offspring_plain(
				&gb, &[fnc[g]], &fc[c0..c0 + width], 1, 1, &train.input_bits, &train.targets, &[],
				train.num_examples, 0, TIB, 0.5, 1.0, 42, None, QUAD_WEIGHTED,
				ram_core::cell_mode::WriteRule::of_code(QUAD_WEIGHTED),
			)
			.expect("gpu train")
			.remove(0);
			n0 += fnc[g];
			c0 += width;
			let nh = held.num_examples;
			let gpu = evaluate_genome_hybrid(&export, &held.input_bits, &held.targets, nh, 1, TIB, settings, gpu_dense.as_ref(), gpu_sparse.as_ref(), None);
			let cpu = evaluate_genome_hybrid(&export, &held.input_bits, &held.targets, nh, 1, TIB, settings, None, None, None);
			let as_bits = |r: (f64, f64, f64, f64, f64)| [r.0, r.1, r.2, r.3, r.4].map(f64::to_bits);
			assert_eq!(as_bits(gpu), as_bits(cpu), "fold {fold} genome {g}: CPU and Metal must agree bit for bit");
		}
	}
	assert!(adapted > 0, "synaptogenesis never changed a genome — the parity would cover unadapted genomes only");
}
