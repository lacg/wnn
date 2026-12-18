//! IDS-98 fix 2, two-cluster extension (worker ABI 38): `ids_search_threshold="heldout_f1opt"`
//! on a binary TWO-cluster cache.
//!
//! - "train_calib" (default) is today's two-cluster fitness: argmax of the attack vs normal
//!   memories (= benign-margin τ fixed at 0). Pinned against row digests recorded on the
//!   UNCHANGED ABI-37 source (1bf107fab) BEFORE the change.
//! - "heldout_f1opt": each genome x fold τ is the `margin_val_cal` rule
//!   (`find_optimal_margin_tau`, 2-class macro F1) on THAT fold's held-out margins; acc / f1 /
//!   fpr at τ, CE unchanged (τ-free). No val row, no test row.
//!
//! TERNARY / BINARY: they train deterministically on every route, so bit-identity is a
//! meaningful assertion.

use crate::adaptive::{
	compute_per_example_scores, evaluate_genome_two_cluster_heldout, multiclass_ce_acc, search_f1_fpr,
	two_cluster_heldout_metrics, GenomeExport, SearchThreshold,
};
use crate::ids_cache::{
	evaluate_genomes_ids_cached_hybrid, evaluate_genomes_ids_kfold_hybrid, evaluate_genomes_ids_kfold_mean_hybrid,
	IDSCache,
};
use ram_core::neuron_memory::{EvalSettings, BINARY, QUAD_WEIGHTED, TERNARY};
use ram_core::packed_bits::PackedBits;
use ram_core::vote_share::VoteShare;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const TIB: usize = 24;
const PARTS: usize = 5;
const SEED: u64 = 98;
const WEIGHTS: (f32, f32, f32, f32) = (0.1, 0.35, 0.35, 0.2);
const SAMPLE_RATE: f32 = 0.25;

type Row = (f64, f64, f64, f64, f64, u32);

/// Binary rows whose label is a noisy function of bits 0..4 (~25 % attacks).
fn split(n: usize, rng: &mut SmallRng) -> (PackedBits, Vec<i64>)
{
	let mut bools = Vec::with_capacity(n * TIB);
	let mut labels = Vec::with_capacity(n);
	for _ in 0..n
	{
		let row: Vec<bool> = (0..TIB).map(|_| rng.gen_bool(0.5)).collect();
		let signal = row[0] && row[1] || row[2] && row[3] && row[4];
		let attack = if rng.gen_bool(0.85) { signal } else { rng.gen_bool(0.3) };
		labels.push(attack as i64);
		bools.extend(row);
	}
	(PackedBits::from_bool_slice(&bools, TIB), labels)
}

struct Data
{
	train: (PackedBits, Vec<i64>),
	eval: (PackedBits, Vec<i64>),
}

/// One two-cluster configuration: (memory mode, vote write rule θ — None = the lattice, attack-class
/// fitness F1).
#[derive(Clone, Copy, Debug)]
struct Config
{
	mode: u8,
	vote: Option<f64>,
	attack_f1: bool,
}

impl Data
{
	fn new(n_train: usize) -> Self
	{
		let mut rng = SmallRng::seed_from_u64(0x2C_98 + n_train as u64);
		Self { train: split(n_train, &mut rng), eval: split(n_train / 3, &mut rng) }
	}

	fn raw_cache(&self, eval: &(PackedBits, Vec<i64>), val: Option<&(PackedBits, Vec<i64>)>) -> IDSCache
	{
		IDSCache::new(
			self.train.0.clone(),
			self.train.1.clone(),
			eval.0.clone(),
			eval.1.clone(),
			val.map(|v| v.0.clone()),
			val.map(|v| v.1.clone()),
			2,
			TIB,
			PARTS,
			1,
			SEED,
			false,
			false,
			false,
			1.0,
		)
	}

	/// A binary TWO-cluster cache (single_cluster=false) configured like IDSEvaluator's.
	fn cache(&self, c: Config) -> IDSCache
	{
		configure(self.raw_cache(&self.eval, None), c)
	}
}

fn configure(mut cache: IDSCache, c: Config) -> IDSCache
{
	cache.memory_mode = c.mode;
	cache.fitness_weights = Some(WEIGHTS);
	cache.write_vote = c.vote.map(|theta| VoteShare::from_theta(theta).unwrap());
	cache.fitness_attack_f1 = c.attack_f1;
	cache
}

/// Three two-cluster genomes: 6 dense 8-bit neurons per cluster, 5 sparse 14-bit neurons per
/// cluster (one sparse group: the sparse CE fast path), and a mixed 10/16-bit genome.
fn genomes() -> (Vec<usize>, Vec<usize>, Vec<i64>)
{
	let wire = |n: usize, w: usize, a: usize, b: usize| -> Vec<i64> {
		(0..n).flat_map(|i| (0..w).map(move |k| ((i * a + k * b) % TIB) as i64)).collect()
	};
	let mut bits = vec![8; 12];
	bits.extend([14; 10]);
	bits.extend([10, 16, 10, 16, 16, 10, 16, 10]);
	let mixed: Vec<i64> = bits[22..].iter().enumerate().flat_map(|(i, &w)| (0..w).map(move |k| ((i * 11 + k * 7) % TIB) as i64)).collect();
	(bits, vec![6, 6, 5, 5, 4, 4], [wire(12, 8, 5, 3), wire(10, 14, 7, 5), mixed].concat())
}

const NUM_GENOMES: usize = 3;

fn row_bits(r: &Row) -> [u64; 5]
{
	[r.0, r.1, r.2, r.3, r.4].map(f64::to_bits)
}

/// Every K-fold route of the cache for all genomes: each fold, then the 5-fold mean.
fn search_rows(cache: &IDSCache) -> Vec<[u64; 5]>
{
	let (b, npc, conns) = genomes();
	let mut out = Vec::new();
	for fold in 0..PARTS
	{
		out.extend(fold_rows(cache, fold).iter().map(row_bits));
	}
	let folds: Vec<usize> = (0..PARTS).collect();
	out.extend(
		evaluate_genomes_ids_kfold_mean_hybrid(cache, &b, &npc, &conns, NUM_GENOMES, &folds, 0.5, SAMPLE_RATE, 0)
			.iter()
			.map(row_bits),
	);
	out
}

fn fold_rows(cache: &IDSCache, fold: usize) -> Vec<Row>
{
	let (b, npc, conns) = genomes();
	evaluate_genomes_ids_kfold_hybrid(cache, &b, &npc, &conns, NUM_GENOMES, fold, 0.5, SAMPLE_RATE, 0)
}

/// The non-K-fold route (train subset scored on the eval set), which the flag never changes.
fn subset_rows(cache: &IDSCache) -> Vec<[u64; 5]>
{
	let (b, npc, conns) = genomes();
	(0..PARTS)
		.flat_map(|i| evaluate_genomes_ids_cached_hybrid(cache, &b, &npc, &conns, NUM_GENOMES, i, 0.5, SAMPLE_RATE, 0))
		.map(|r| row_bits(&r))
		.collect()
}

/// FNV-1a over the row bits: a stable digest, independent of the toolchain's hasher.
fn digest(rows: &[[u64; 5]]) -> u64
{
	let mut h: u64 = 0xcbf2_9ce4_8422_2325;
	for v in rows.iter().flatten()
	{
		for byte in v.to_le_bytes()
		{
			h ^= byte as u64;
			h = h.wrapping_mul(0x0100_0000_01b3);
		}
	}
	h
}

/// The configurations the flag-off pins cover.
fn configs() -> Vec<Config>
{
	let mut out = Vec::new();
	for mode in [TERNARY, BINARY]
	{
		for vote in [None, Some(0.5), Some(0.02)]
		{
			for attack_f1 in [false, true]
			{
				out.push(Config { mode, vote, attack_f1 });
			}
		}
	}
	out
}

#[test]
#[ignore = "recorder: prints the two-cluster K-fold / train-subset digests of the current source"]
fn ids98_record_two_cluster_digests()
{
	let data = Data::new(900);
	for c in configs()
	{
		let cache = data.cache(c);
		eprintln!(
			"DIGEST2C mode={} vote={:?} attack_f1={}: kfold=0x{:016x} subset=0x{:016x}",
			c.mode,
			c.vote,
			c.attack_f1,
			digest(&search_rows(&cache)),
			digest(&subset_rows(&cache))
		);
	}
}


/// The digests `ids98_record_two_cluster_digests` printed on the UNCHANGED ABI-37 source
/// (1bf107fab + this file only, Metal on, three identical runs): (mode, vote θ, attack_f1) ->
/// (k-fold rows, train-subset rows). θ = 0.02 trains like the lattice on this fixture (a TRUE
/// share of 2 % wins), θ = 0.5 is the plain majority vote.
const ABI37_DIGESTS: [(u8, Option<f64>, bool, u64, u64); 12] = [
	(TERNARY, None, false, 0x2988c12eb022f469, 0x250bfdc1c6433567),
	(TERNARY, None, true, 0xa469b9382515fd3f, 0x2ad128f23ba9c73a),
	(TERNARY, Some(0.5), false, 0xc79c705bfb922232, 0xdc12a9053111596e),
	(TERNARY, Some(0.5), true, 0x3f6e58742efb1cc8, 0x69ed8a07ee5ce4ee),
	(TERNARY, Some(0.02), false, 0x2988c12eb022f469, 0x250bfdc1c6433567),
	(TERNARY, Some(0.02), true, 0xa469b9382515fd3f, 0x2ad128f23ba9c73a),
	(BINARY, None, false, 0x47f0048ff9292a3e, 0xbe0b9489cbb82f16),
	(BINARY, None, true, 0x40a5f1b1690075bd, 0x70c9b23e1a7a339e),
	(BINARY, Some(0.5), false, 0xed14c55da5c03dac, 0x9dd3042cc0c4e944),
	(BINARY, Some(0.5), true, 0x1a7be8ebb386f871, 0xff309422f255058c),
	(BINARY, Some(0.02), false, 0x47f0048ff9292a3e, 0xbe0b9489cbb82f16),
	(BINARY, Some(0.02), true, 0x40a5f1b1690075bd, 0x70c9b23e1a7a339e),
];

fn metal_off() -> bool
{
	std::env::var("WNN_NO_METAL").is_ok()
}

/// Flag off == ABI 37, bit for bit, on two-cluster caches: a cache that never heard of the
/// setter AND one set to "train_calib" explicitly reproduce the pre-change digests of every
/// K-fold and train-subset row (lattice, majority vote and θ = 0.02 vote; macro and attack F1).
#[test]
fn train_calib_reproduces_the_abi37_two_cluster_rows_bit_for_bit()
{
	if metal_off()
	{
		eprintln!("[ids98-2c] the ABI-37 pins were recorded with Metal on — skipping under WNN_NO_METAL");
		return;
	}
	let data = Data::new(900);
	for c in configs()
	{
		let &(.., want_kfold, want_subset) = ABI37_DIGESTS
			.iter()
			.find(|d| d.0 == c.mode && d.1 == c.vote && d.2 == c.attack_f1)
			.expect("a pinned digest per config");
		let default = data.cache(c);
		let mut explicit = data.cache(c);
		explicit.set_search_threshold(SearchThreshold::TrainCalib).unwrap();
		for (what, cache) in [("never set", &default), ("set train_calib", &explicit)]
		{
			assert_eq!(digest(&search_rows(cache)), want_kfold, "k-fold rows, {c:?} ({what})");
			assert_eq!(digest(&subset_rows(cache)), want_subset, "train-subset rows, {c:?} ({what})");
		}
	}
}

/// Each genome's trained export on `fold`'s K-1 train folds, from the production trainer
/// (independently of the fitness path).
fn trained_exports(cache: &IDSCache, fold: usize) -> Vec<GenomeExport>
{
	let (b, npc, conns) = genomes();
	let train = cache.kfold_train_set(fold);
	let mut out: Vec<Option<GenomeExport>> = (0..NUM_GENOMES).map(|_| None).collect();
	let mut sink = |g: usize, e: &GenomeExport| -> Result<(), String> {
		out[g] = Some(e.clone());
		Ok(())
	};
	crate::adaptive::train_genomes_each_export(
		&b, &npc, &conns, NUM_GENOMES, 2, &train.input_bits, &train.targets, &train.negatives, train.num_examples,
		cache.num_negatives(), TIB, cache.eval_settings(0.5), SAMPLE_RATE, 0, cache.class_weights(), &mut sink,
	)
	.unwrap();
	out.into_iter().map(|e| e.expect("every genome trained")).collect()
}

/// Flat K = 2 scores of `export` on `bits` (the report's scorer).
fn flat_scores(cache: &IDSCache, export: &GenomeExport, bits: &PackedBits, gpu: bool) -> Vec<f64>
{
	let s = cache.eval_settings(0.5);
	let (metal, sparse) = (crate::adaptive::get_metal_evaluator(), crate::adaptive::get_sparse_metal_evaluator());
	let (m, sp) = if gpu { (metal.as_deref(), sparse.as_deref()) } else { (None, None) };
	compute_per_example_scores(export, bits, bits.num_rows(), 2, TIB, 0.5, s.memory_mode, s.run_seed, s.coverage_aware, m, sp)
		.into_iter()
		.flatten()
		.collect()
}

/// The `margin_val_cal` mode of the report, fed `scores` as the VAL partition (and as eval, so
/// its metrics are those of the same rows): THE rule the fitness must reproduce.
fn margin_val_cal(scores: &[f64], targets: &[i64], benign: usize) -> crate::multiclass_metrics::MulticlassModeResult
{
	crate::multiclass_metrics::modes_from_scores(scores, targets, scores, targets, Some(scores), Some(targets), 2, benign)
		.into_iter()
		.find(|m| m.mode == "margin_val_cal")
		.expect("margin_val_cal with a val partition")
}

/// heldout_f1opt on a two-cluster cache: every K-fold row's τ is bit-for-bit the report's
/// `margin_val_cal` τ on that fold's held-out margins; acc / fpr are that mode's metrics and
/// f1 is `search_f1_fpr` at τ (macro = the mode's macro F1; attack = the attack class's);
/// CE is the train_calib row's CE bit for bit; the 5-fold mean is the mean of the fold rows.
#[test]
fn heldout_f1opt_is_the_margin_val_cal_optimum_of_each_folds_held_out_margins()
{
	let data = Data::new(900);
	for c in configs().into_iter().filter(|c| c.vote != Some(0.02))
	{
		let calib = data.cache(c);
		let mut held = data.cache(c);
		held.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
		let mut moved = 0usize;
		let mut per_fold = Vec::new();
		for fold in 0..PARTS
		{
			moved += assert_fold_rows(&held, &calib, fold, c);
			per_fold.push(fold_rows(&held, fold));
		}
		assert!(moved > 0, "{c:?}: τ never left 0 — the test would prove nothing");
		assert_mean_of_folds(&held, &per_fold, c);
	}
}

/// One fold's checks; returns how many genomes got τ != 0 (the default operating point).
fn assert_fold_rows(held: &IDSCache, calib: &IDSCache, fold: usize, c: Config) -> usize
{
	let (rows, base) = (fold_rows(held, fold), fold_rows(calib, fold));
	let subset = held.train_subset(fold);
	let settings = held.eval_settings(0.5);
	let mut moved = 0;
	for (g, export) in trained_exports(held, fold).iter().enumerate()
	{
		let tag = format!("{c:?} fold {fold} genome {g}");
		let scores = flat_scores(held, export, &subset.input_bits, true);
		let mode = margin_val_cal(&scores, &subset.targets, held.normal_class);
		let r = rows[g];
		assert_eq!(r.4.to_bits(), mode.tau.to_bits(), "{tag}: τ {} vs margin_val_cal {}", r.4, mode.tau);
		assert_eq!(r.1.to_bits(), mode.metrics.accuracy.to_bits(), "{tag}: acc");
		assert_eq!(r.3.to_bits(), mode.metrics.benign_fpr.to_bits(), "{tag}: fpr");
		let preds = crate::multiclass_metrics::margin_decode(
			&crate::multiclass_metrics::benign_margins(&scores, 2, held.normal_class).0,
			&vec![(1 - held.normal_class) as u32; subset.targets.len()],
			mode.tau,
			held.normal_class,
		);
		assert_eq!(r.2.to_bits(), search_f1_fpr(&preds, &subset.targets, 2, &settings).0.to_bits(), "{tag}: f1");
		if !c.attack_f1
		{
			assert!((r.2 - mode.metrics.macro_f1).abs() <= 1e-12, "{tag}: macro f1 {} vs mode {}", r.2, mode.metrics.macro_f1);
		}
		assert_eq!(r.0.to_bits(), base[g].0.to_bits(), "{tag}: CE is τ-free and unchanged");
		assert_eq!(base[g].4, 0.5, "{tag}: the default row keeps its placeholder threshold");
		moved += (r.4 != 0.0) as usize;
	}
	moved
}

fn assert_mean_of_folds(held: &IDSCache, per_fold: &[Vec<Row>], c: Config)
{
	let (b, npc, conns) = genomes();
	let folds: Vec<usize> = (0..PARTS).collect();
	let mean = evaluate_genomes_ids_kfold_mean_hybrid(held, &b, &npc, &conns, NUM_GENOMES, &folds, 0.5, SAMPLE_RATE, 0);
	for g in 0..NUM_GENOMES
	{
		let f1 = per_fold.iter().map(|r| r[g].2).sum::<f64>() / PARTS as f64;
		let tau = per_fold.iter().map(|r| r[g].4).sum::<f64>() / PARTS as f64;
		assert_eq!(mean[g].2.to_bits(), f1.to_bits(), "{c:?} genome {g}: the mean of the fold rows");
		assert_eq!(mean[g].4.to_bits(), tau.to_bits(), "{c:?} genome {g}: the mean τ");
	}
}

/// heldout_f1opt touches the 80 % train partition only: replacing the eval (test) rows and
/// adding a val partition leaves every two-cluster K-fold row bit-identical.
#[test]
fn heldout_f1opt_two_cluster_never_reads_the_test_or_val_rows()
{
	let data = Data::new(900);
	let other = Data::new(1500);
	let c = Config { mode: BINARY, vote: Some(0.5), attack_f1: false };
	let mut plain = data.cache(c);
	plain.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
	let mut swapped = configure(data.raw_cache(&other.eval, Some(&other.train)), c);
	swapped.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
	assert!(swapped.full_val().is_some());
	assert_eq!(search_rows(&plain), search_rows(&swapped));
}

/// The rule is refused on a K >= 3 multi-class cache (a K-class argmax has no single τ) and by
/// the non-K-fold search calls; a binary two-cluster cache accepts it, with the neuron vote
/// cache in either order, and train_calib is always accepted.
#[test]
fn heldout_f1opt_two_cluster_refusals()
{
	let mut rng = SmallRng::seed_from_u64(0x2C_3C);
	let (bits, labels) = split(300, &mut rng);
	let three: Vec<i64> = labels.iter().enumerate().map(|(i, &l)| if l == 1 { 1 + (i % 2) as i64 } else { 0 }).collect();
	let mut multi = IDSCache::new(
		bits.clone(), three.clone(), bits, three, None, None, 3, TIB, PARTS, 1, SEED, false, false, false, 1.0,
	);
	assert!(multi.set_search_threshold(SearchThreshold::HeldoutF1Opt).is_err(), "K = 3 refused");
	assert!(multi.set_search_threshold(SearchThreshold::TrainCalib).is_ok());
	let data = Data::new(300);
	let c = Config { mode: BINARY, vote: Some(0.5), attack_f1: false };
	let mut two = data.cache(c);
	assert!(two.require_train_calib_search("t").is_ok());
	two.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
	assert_eq!(two.search_threshold(), SearchThreshold::HeldoutF1Opt);
	assert!(two.require_train_calib_search("t").is_err(), "non-K-fold calls refuse it");
	two.set_neuron_cache(Some(1 << 20)).expect("the vote cache under the rule");
	let mut first = data.cache(c);
	first.set_neuron_cache(Some(1 << 20)).unwrap();
	first.set_search_threshold(SearchThreshold::HeldoutF1Opt).expect("the rule under the vote cache");
}

/// Vote-cache-scope genomes (uniform sparse widths > 12; equal and unequal cluster sizes, so
/// both CE tails) with a neuron repeated inside and across genomes.
fn wide_genomes() -> (Vec<usize>, Vec<usize>, Vec<i64>, usize)
{
	let mut rng = SmallRng::seed_from_u64(0x2C_CA);
	let pool: Vec<Vec<i64>> = (0..6).map(|_| (0..20).map(|_| rng.gen_range(0..TIB as i64)).collect()).collect();
	let (mut bits, mut conns) = (Vec::new(), Vec::new());
	let shapes: [(usize, [usize; 2]); 4] = [(16, [9, 9]), (16, [9, 5]), (20, [12, 12]), (14, [7, 10])];
	for (g, &(w, npc)) in shapes.iter().enumerate()
	{
		for i in 0..npc[0] + npc[1]
		{
			bits.push(w);
			conns.extend(&pool[(g + i * 5) % pool.len()][..w]);
		}
	}
	(bits, shapes.iter().flat_map(|s| s.1).collect(), conns, shapes.len())
}

/// `search_rows` over `wide_genomes`.
fn wide_search_rows(cache: &IDSCache) -> Vec<[u64; 5]>
{
	let (b, npc, conns, n) = wide_genomes();
	let mut out = Vec::new();
	for fold in 0..PARTS
	{
		out.extend(evaluate_genomes_ids_kfold_hybrid(cache, &b, &npc, &conns, n, fold, 0.5, SAMPLE_RATE, 0).iter().map(row_bits));
	}
	let folds: Vec<usize> = (0..PARTS).collect();
	out.extend(evaluate_genomes_ids_kfold_mean_hybrid(cache, &b, &npc, &conns, n, &folds, 0.5, SAMPLE_RATE, 0).iter().map(row_bits));
	out
}

/// The neuron vote cache route under heldout_f1opt: cold and warm cached K-fold rows are
/// bit-identical to the uncached heldout_f1opt rows on every fold and for the 5-fold mean
/// (the cached scorer runs the same `score_search_export`).
#[test]
fn heldout_f1opt_through_the_neuron_vote_cache_is_bit_identical()
{
	if metal_off() || !crate::marker_train::batched_path::trainer_available()
	{
		eprintln!("[ids98-2c] no Metal device — skipping");
		return;
	}
	let data = Data::new(900);
	for vote in [Some(0.5), Some(0.02)]
	{
		let c = Config { mode: BINARY, vote, attack_f1: false };
		let mut off = data.cache(c);
		off.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
		let mut on = data.cache(c);
		on.set_neuron_cache(Some(1 << 30)).unwrap();
		on.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
		let want = wide_search_rows(&off);
		assert_eq!(wide_search_rows(&on), want, "{c:?}: cold");
		assert_eq!(wide_search_rows(&on), want, "{c:?}: warm");
		let stats = on.neuron_cache_stats().expect("on");
		assert!(stats.hits > 0, "{c:?}: the warm pass must hit the cache: {stats:?}");
		assert!(want.iter().any(|r| f64::from_bits(r[4]) != 0.0), "{c:?}: τ must move somewhere");
	}
}

/// The pure rule, either benign index (flip_labels) and either fitness F1: τ = the
/// `find_optimal_margin_tau` optimum, acc / fpr / f1 are those of the margin decode at τ.
#[test]
fn two_cluster_heldout_metrics_is_the_margin_sweep_at_either_benign_index()
{
	let mut rng = SmallRng::seed_from_u64(0x2C_F1);
	let n = 400usize;
	let targets: Vec<i64> = (0..n).map(|_| rng.gen_bool(0.3) as i64).collect();
	for benign in [0usize, 1]
	{
		let scores: Vec<f64> = targets
			.iter()
			.flat_map(|&t| {
				let attack_row = t as usize != benign;
				let (b, a) = (rng.gen_range(0..=8) as f64 / 8.0, rng.gen_range(0..=8) as f64 / 8.0 + if attack_row { 0.2 } else { 0.0 });
				if benign == 0 { [b, a] } else { [a, b] }
			})
			.collect();
		for attack_f1 in [false, true]
		{
			let settings = EvalSettings { normal_class: benign, fitness_attack_f1: attack_f1, ..Default::default() };
			let (acc, f1, fpr, tau) = two_cluster_heldout_metrics(&scores, &targets, &settings);
			let mode = margin_val_cal(&scores, &targets, benign);
			assert_eq!(tau.to_bits(), mode.tau.to_bits(), "benign {benign}: τ");
			assert_eq!((acc.to_bits(), fpr.to_bits()), (mode.metrics.accuracy.to_bits(), mode.metrics.benign_fpr.to_bits()));
			let attack = mode.metrics.f1[1 - benign];
			let want = if attack_f1 { attack } else { mode.metrics.macro_f1 };
			assert!((f1 - want).abs() <= 1e-12, "benign {benign} attack_f1 {attack_f1}: f1 {f1} vs {want}");
		}
	}
}

/// CPU fallback vs Metal for the two-cluster heldout_f1opt scorer, QUAD_WEIGHTED, dense and
/// sparse widths. The CPU side is exactly what the scorer computes under WNN_NO_METAL: CE =
/// `multiclass_ce_acc` of the CPU scores (`evaluate_genome_hybrid`'s CPU fallback), τ / acc /
/// f1 / fpr = `two_cluster_heldout_metrics` of the CPU scores. Power-of-two neuron counts: the
/// GPU's fast-math `sum * rcp(n)` is exact, so τ / acc / f1 / fpr must be bit-identical; CE is
/// within the IDS-93 bound (1e-6 relative: fast-math exp/log and the f32 GPU reduction). Other
/// counts (IDS-93: scores within 1 ulp, tied margins may cross τ): CE within the bound and each
/// side's τ is the margin_val_cal optimum of its OWN scores.
#[test]
fn cpu_fallback_matches_gpu_two_cluster_heldout_f1opt()
{
	if !crate::marker_train::batched_path::trainer_available() || metal_off()
	{
		eprintln!("[ids98-2c] no Metal device — skipping");
		return;
	}
	let (gpu_dense, gpu_sparse) = (
		crate::metal_ramlm::MetalRAMLMEvaluator::new().ok(),
		ram_core::metal_sparse::MetalSparseEvaluator::new().ok(),
	);
	assert!(gpu_dense.is_some() && gpu_sparse.is_some(), "GPU scorers unavailable");
	let data = Data::new(3000);
	let mut rng = SmallRng::seed_from_u64(0x2C_9A);
	let mut cache = data.cache(Config { mode: QUAD_WEIGHTED, vote: None, attack_f1: false });
	cache.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
	let (o, settings) = SearchThreshold::HeldoutF1Opt.scoring(None, cache.eval_settings(0.5));
	assert!(o.is_some_and(|t| t < 0.0));
	let held = cache.train_subset(0);
	for (neurons, width, exact) in [(8usize, 8usize, true), (16, 14, true), (32, 20, true), (37, 14, false), (125, 18, false)]
	{
		let export = parity_export(&cache, neurons, width, &mut rng);
		let n = held.num_examples;
		let gpu = evaluate_genome_two_cluster_heldout(
			&export, &held.input_bits, &held.targets, n, TIB, settings, gpu_dense.as_ref(), gpu_sparse.as_ref(),
		);
		let cpu_scores = flat_scores(&cache, &export, &held.input_bits, false);
		let rows: Vec<Vec<f64>> = cpu_scores.chunks(2).map(<[f64]>::to_vec).collect();
		let cpu_ce = multiclass_ce_acc(&rows, &held.targets).0;
		let (acc, f1, fpr, tau) = two_cluster_heldout_metrics(&cpu_scores, &held.targets, &settings);
		let tag = format!("{neurons} neurons/cluster x {width} bits");
		eprintln!("{tag}: gpu {gpu:?} cpu {:?}", (cpu_ce, acc, f1, fpr, tau));
		assert!(((gpu.0 - cpu_ce) / cpu_ce).abs() <= 1e-6, "{tag}: CE {} vs {cpu_ce} beyond the IDS-93 bound", gpu.0);
		if exact
		{
			let b = |r: (f64, f64, f64, f64)| [r.0, r.1, r.2, r.3].map(f64::to_bits);
			assert_eq!(b((gpu.1, gpu.2, gpu.3, gpu.4)), b((acc, f1, fpr, tau)), "{tag}: CPU and Metal must agree bit for bit");
		}
		let gpu_scores = flat_scores(&cache, &export, &held.input_bits, true);
		let own = margin_val_cal(&gpu_scores, &held.targets, cache.normal_class).tau;
		assert_eq!(gpu.4.to_bits(), own.to_bits(), "{tag} gpu: τ = the margin_val_cal optimum of its own scores");
	}
}

/// One random two-cluster genome (`neurons` per cluster x `width` bits) trained on fold 0's
/// K-1 train folds by the production trainer.
fn parity_export(cache: &IDSCache, neurons: usize, width: usize, rng: &mut SmallRng) -> GenomeExport
{
	let bits = vec![width; 2 * neurons];
	let conns: Vec<i64> = (0..2 * neurons * width).map(|_| rng.gen_range(0..TIB as i64)).collect();
	let train = cache.kfold_train_set(0);
	let mut out = None;
	let mut sink = |_: usize, e: &GenomeExport| -> Result<(), String> {
		out = Some(e.clone());
		Ok(())
	};
	crate::adaptive::train_genomes_each_export(
		&bits, &[neurons, neurons], &conns, 1, 2, &train.input_bits, &train.targets, &train.negatives,
		train.num_examples, cache.num_negatives(), TIB, cache.eval_settings(0.5), 1.0, 42, cache.class_weights(), &mut sink,
	)
	.unwrap();
	out.expect("trained")
}
