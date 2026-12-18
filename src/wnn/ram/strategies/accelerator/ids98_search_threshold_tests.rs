//! IDS-98 fix 2 (worker ABI 37): `ids_search_threshold` — where the single-cluster K-fold
//! GA fitness puts each genome's threshold.
//!
//! - "train_calib" (default) is today's path: the threshold is swept on the K-1 TRAIN folds
//!   (or the `ids_calib_sample` rows) with the fitness-weighted sweep when weights are set.
//!   Pinned against digests recorded on the ABI-36 source BEFORE the change, and against a
//!   cache that never called the setter.
//! - "heldout_f1opt": the threshold is the F1-optimal one (`find_optimal_threshold_f1`, F1
//!   only — never the fitness-weighted sweep) on THAT fold's held-out scores; ce / acc / f1 /
//!   fpr are all computed on the held-out fold at that threshold. The held-out fold is part
//!   of the 80 % train partition: no val row and no test row is touched.
//!
//! TERNARY / BINARY: they train deterministically on every route (no
//! WNN_ORDER_INDEPENDENT_TRAIN needed), so bit-identity is a meaningful assertion.

use crate::adaptive::{
	compute_binary_metrics_at_threshold, compute_per_example_scores, evaluate_genome_hybrid, find_optimal_threshold_f1,
	GenomeExport, SearchThreshold,
};
use crate::ids_cache::{
	evaluate_genomes_ids_cached_hybrid, evaluate_genomes_ids_kfold_hybrid, evaluate_genomes_ids_kfold_mean_hybrid,
	IDSCache,
};
use ram_core::neuron_memory::{EvalSettings, BINARY, QUAD_WEIGHTED, TERNARY};
use ram_core::packed_bits::PackedBits;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const TIB: usize = 24;
const PARTS: usize = 5;
const SEED: u64 = 98;
const WEIGHTS: (f32, f32, f32, f32) = (0.0, 0.2, 0.8, 0.0);

type Row = (f64, f64, f64, f64, f64, u32);

/// Binary rows whose label is a noisy function of bits 0..4 (~25 % attacks), plus a
/// category per row (0 benign, 1..=2 attack kinds) for the calibration strata.
fn split(n: usize, rng: &mut SmallRng) -> (PackedBits, Vec<i64>, Vec<i64>)
{
	let mut bools = Vec::with_capacity(n * TIB);
	let (mut labels, mut kinds) = (Vec::with_capacity(n), Vec::with_capacity(n));
	for _ in 0..n
	{
		let row: Vec<bool> = (0..TIB).map(|_| rng.gen_bool(0.5)).collect();
		let signal = row[0] && row[1] || row[2] && row[3] && row[4];
		let attack = if rng.gen_bool(0.85) { signal } else { rng.gen_bool(0.3) };
		labels.push(attack as i64);
		kinds.push(if attack { 1 + rng.gen_range(0..2) } else { 0 });
		bools.extend(row);
	}
	(PackedBits::from_bool_slice(&bools, TIB), labels, kinds)
}

struct Data
{
	train: (PackedBits, Vec<i64>, Vec<i64>),
	eval: (PackedBits, Vec<i64>, Vec<i64>),
}

impl Data
{
	fn new(n_train: usize) -> Self
	{
		let mut rng = SmallRng::seed_from_u64(0x1D5_98 + n_train as u64);
		Self { train: split(n_train, &mut rng), eval: split(n_train / 3, &mut rng) }
	}

	/// A single-cluster binary cache configured like IDSEvaluator's.
	fn cache(&self, mode: u8, weights: Option<(f32, f32, f32, f32)>, calib: usize) -> IDSCache
	{
		let mut cache = IDSCache::new(
			self.train.0.clone(),
			self.train.1.clone(),
			self.eval.0.clone(),
			self.eval.1.clone(),
			None,
			None,
			2,
			TIB,
			PARTS,
			1,
			SEED,
			false,
			true,
			false,
			1.0,
		);
		cache.memory_mode = mode;
		cache.fitness_weights = weights;
		cache.set_calib_sample(calib, SEED, Some(self.train.2.clone())).unwrap();
		cache
	}
}

/// Two genomes in one batch: 6 dense 8-bit neurons, and 5 sparse 14-bit neurons.
fn genomes() -> (Vec<usize>, Vec<usize>, Vec<i64>)
{
	let dense: Vec<i64> = (0..6).flat_map(|n| (0..8).map(move |k| ((n * 5 + k * 3) % TIB) as i64)).collect();
	let sparse: Vec<i64> = (0..5).flat_map(|n| (0..14).map(move |k| ((n * 7 + k * 5) % TIB) as i64)).collect();
	let mut bits = vec![8; 6];
	bits.extend([14; 5]);
	(bits, vec![6, 5], [dense, sparse].concat())
}

fn row_bits(r: &Row) -> [u64; 5]
{
	[r.0, r.1, r.2, r.3, r.4].map(f64::to_bits)
}

/// Every K-fold route of the cache for both genomes: each fold, then the 5-fold mean, then
/// each train subset (the non-K-fold route, which the flag never changes).
fn search_rows(cache: &IDSCache) -> Vec<[u64; 5]>
{
	let (b, npc, conns) = genomes();
	let mut out = Vec::new();
	for fold in 0..PARTS
	{
		out.extend(evaluate_genomes_ids_kfold_hybrid(cache, &b, &npc, &conns, 2, fold, 0.5, 1.0, 0).iter().map(row_bits));
	}
	let folds: Vec<usize> = (0..PARTS).collect();
	out.extend(evaluate_genomes_ids_kfold_mean_hybrid(cache, &b, &npc, &conns, 2, &folds, 0.5, 1.0, 0).iter().map(row_bits));
	out
}

fn subset_rows(cache: &IDSCache) -> Vec<[u64; 5]>
{
	let (b, npc, conns) = genomes();
	(0..PARTS)
		.flat_map(|i| evaluate_genomes_ids_cached_hybrid(cache, &b, &npc, &conns, 2, i, 0.5, 1.0, 0))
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

/// The configurations the flag-off pins cover: (mode, weights, calib_sample).
fn configs() -> Vec<(u8, Option<(f32, f32, f32, f32)>, usize)>
{
	let mut out = Vec::new();
	for mode in [TERNARY, BINARY]
	{
		for weights in [None, Some(WEIGHTS)]
		{
			for calib in [0usize, 150]
			{
				out.push((mode, weights, calib));
			}
		}
	}
	out
}

/// The digests `ids98_record_abi36_digests` printed on the UNCHANGED ABI-36 source (commit
/// 9bd15ba71, Metal on, three identical runs): (mode, weights set, calib_sample) -> (k-fold
/// rows, train-subset rows).
const ABI36_DIGESTS: [(u8, bool, usize, u64, u64); 8] = [
	(TERNARY, false, 0, 0xeefb9e825b484578, 0x5fed64fafd9c0981),
	(TERNARY, false, 150, 0x7bd0e3f4355d9965, 0x01d3590e074a75dd),
	(TERNARY, true, 0, 0x2a283acd439ddf39, 0x5fed64fafd9c0981),
	(TERNARY, true, 150, 0x91776e078e19b063, 0x01d3590e074a75dd),
	(BINARY, false, 0, 0x3c8c5a05b37c9a78, 0x1e0e373121190764),
	(BINARY, false, 150, 0xdd1da6eeda3e9b43, 0x7334766e59efd3a6),
	(BINARY, true, 0, 0xf23ed33d9c88bdb4, 0x1e0e373121190764),
	(BINARY, true, 150, 0xfca21ca72185ea52, 0x7334766e59efd3a6),
];

fn metal_off() -> bool
{
	std::env::var("WNN_NO_METAL").is_ok()
}

/// Flag off == ABI 36, bit for bit: a cache that never heard of the setter AND one set to
/// "train_calib" explicitly reproduce the pre-change digests of every K-fold and train-subset
/// row, with and without fitness weights and ids_calib_sample.
#[test]
fn train_calib_reproduces_the_abi36_rows_bit_for_bit()
{
	if metal_off()
	{
		eprintln!("[ids98] the ABI-36 pins were recorded with Metal on — skipping under WNN_NO_METAL");
		return;
	}
	let data = Data::new(900);
	for (mode, weights, calib) in configs()
	{
		let &(.., want_kfold, want_subset) = ABI36_DIGESTS
			.iter()
			.find(|d| d.0 == mode && d.1 == weights.is_some() && d.2 == calib)
			.expect("a pinned digest per config");
		let default = data.cache(mode, weights, calib);
		let mut explicit = data.cache(mode, weights, calib);
		explicit.set_search_threshold(SearchThreshold::TrainCalib).unwrap();
		for (what, cache) in [("never set", &default), ("set train_calib", &explicit)]
		{
			let tag = format!("mode {mode} weights {} calib {calib} ({what})", weights.is_some());
			assert_eq!(digest(&search_rows(cache)), want_kfold, "k-fold rows, {tag}");
			assert_eq!(digest(&subset_rows(cache)), want_subset, "train-subset rows, {tag}");
		}
	}
}

/// Each genome's held-out scores on `fold`, trained independently of the fitness path (the
/// production trainer on the fold's K-1 train folds, the production scorer on the fold).
fn held_out_scores(cache: &IDSCache, fold: usize) -> Vec<Vec<f64>>
{
	let (b, npc, conns) = genomes();
	let train = cache.kfold_train_set(fold);
	let held = cache.train_subset(fold);
	let settings = cache.eval_settings(0.5);
	let (metal, sparse) = (crate::adaptive::get_metal_evaluator(), crate::adaptive::get_sparse_metal_evaluator());
	let mut out = vec![Vec::new(); 2];
	let mut sink = |g: usize, e: &GenomeExport| -> Result<(), String> {
		let scores = compute_per_example_scores(
			e, &held.input_bits, held.num_examples, 1, TIB, 0.5, settings.memory_mode, settings.run_seed,
			settings.coverage_aware, metal.as_deref(), sparse.as_deref(),
		);
		out[g] = scores.iter().map(|s| s[0]).collect();
		Ok(())
	};
	crate::adaptive::train_genomes_each_export(
		&b, &npc, &conns, 2, 1, &train.input_bits, &train.targets, &train.negatives, train.num_examples,
		cache.num_negatives(), TIB, settings, 1.0, 0, cache.class_weights(), &mut sink,
	)
	.unwrap();
	out
}

/// heldout_f1opt: every K-fold row's threshold is `find_optimal_threshold_f1` of that genome's
/// held-out scores (NOT the fitness-weighted sweep, which the cache has weights for), and its
/// ce / acc / f1 / fpr are the held-out metrics at that threshold. Against train_calib on the
/// same fold: CE identical (threshold-free), F1 never lower (it is the held-out optimum), and
/// the 5-fold mean is the mean of those rows.
#[test]
fn heldout_f1opt_is_the_f1_optimum_of_each_folds_held_out_scores()
{
	let data = Data::new(900);
	let (b, npc, conns) = genomes();
	for mode in [TERNARY, BINARY]
	{
		let calib = data.cache(mode, Some(WEIGHTS), 150);
		let mut held = data.cache(mode, Some(WEIGHTS), 150);
		held.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
		let mut per_fold = Vec::new();
		let mut moved = 0usize;
		for fold in 0..PARTS
		{
			let rows = evaluate_genomes_ids_kfold_hybrid(&held, &b, &npc, &conns, 2, fold, 0.5, 1.0, 0);
			let base = evaluate_genomes_ids_kfold_hybrid(&calib, &b, &npc, &conns, 2, fold, 0.5, 1.0, 0);
			let targets = held.train_subset(fold).targets;
			for (g, scores) in held_out_scores(&held, fold).iter().enumerate()
			{
				let tag = format!("mode {mode} fold {fold} genome {g}");
				let (t, ..) = find_optimal_threshold_f1(scores, &targets);
				let (ce, acc, f1, fpr) = compute_binary_metrics_at_threshold(scores, &targets, t, 0);
				let r = rows[g];
				assert_eq!(r.4.to_bits(), t.to_bits(), "{tag}: threshold {} vs F1-optimum {t}", r.4);
				for (got, want, what) in [(r.0, ce, "ce"), (r.1, acc, "acc"), (r.2, f1, "f1"), (r.3, fpr, "fpr")]
				{
					assert!((got - want).abs() <= 1e-12, "{tag}: {what} {got} vs {want}");
				}
				assert_eq!(r.0.to_bits(), base[g].0.to_bits(), "{tag}: CE is threshold-free");
				assert!(r.2 >= base[g].2 - 1e-12, "{tag}: held-out F1 {} < train-calibrated {}", r.2, base[g].2);
				moved += (r.4 != base[g].4) as usize;
			}
			per_fold.push(rows);
		}
		assert!(moved > 0, "mode {mode}: the rule never moved a threshold — the test would prove nothing");
		let folds: Vec<usize> = (0..PARTS).collect();
		let mean = evaluate_genomes_ids_kfold_mean_hybrid(&held, &b, &npc, &conns, 2, &folds, 0.5, 1.0, 0);
		for g in 0..2
		{
			let f1: f64 = per_fold.iter().map(|r| r[g].2).sum::<f64>() / PARTS as f64;
			assert_eq!(mean[g].2.to_bits(), f1.to_bits(), "mode {mode} genome {g}: the mean of the fold rows");
		}
	}
}

/// heldout_f1opt touches the 80 % train partition only: replacing the eval (test) rows and
/// adding a val partition leaves every K-fold row bit-identical.
#[test]
fn heldout_f1opt_never_reads_the_test_or_val_rows()
{
	let data = Data::new(900);
	let other = Data::new(1500);
	let mut plain = data.cache(BINARY, None, 0);
	plain.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
	let mut swapped = IDSCache::new(
		data.train.0.clone(),
		data.train.1.clone(),
		other.eval.0.clone(),
		other.eval.1.clone(),
		Some(other.train.0.clone()),
		Some(other.train.1.clone()),
		2,
		TIB,
		PARTS,
		1,
		SEED,
		false,
		true,
		false,
		1.0,
	);
	swapped.memory_mode = BINARY;
	swapped.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
	assert_eq!(search_rows(&plain), search_rows(&swapped));
}

/// The rule is refused where "the held-out fold" does not exist (the non-K-fold search calls);
/// train_calib is always ok. A binary TWO-cluster cache accepts it since worker ABI 38 (its
/// refusals — K >= 3 — live in ids98_two_cluster_tests).
#[test]
fn heldout_f1opt_refusals()
{
	let data = Data::new(300);
	let mut two_cluster = IDSCache::new(
		data.train.0.clone(),
		data.train.1.clone(),
		data.eval.0.clone(),
		data.eval.1.clone(),
		None,
		None,
		2,
		TIB,
		PARTS,
		1,
		SEED,
		false,
		false,
		false,
		1.0,
	);
	assert!(two_cluster.set_search_threshold(SearchThreshold::HeldoutF1Opt).is_ok(), "binary two-cluster: ABI 38");
	assert!(two_cluster.set_search_threshold(SearchThreshold::TrainCalib).is_ok());
	let mut single = data.cache(BINARY, None, 0);
	assert!(single.require_train_calib_search("t").is_ok());
	single.set_search_threshold(SearchThreshold::HeldoutF1Opt).unwrap();
	assert_eq!(single.search_threshold(), SearchThreshold::HeldoutF1Opt);
	assert!(single.require_train_calib_search("t").is_err());
	single.set_search_threshold(SearchThreshold::TrainCalib).unwrap();
	assert!(single.require_train_calib_search("t").is_ok());
}

/// The eval-in-place route (WNN_EVAL_IN_PLACE=1): `score_vote_sums` with the rule's scoring
/// settings puts the threshold at `find_optimal_threshold_f1` of the eval (held-out) scores,
/// even with fitness weights set, and never needs train scores.
#[test]
fn eval_in_place_scorer_takes_the_held_out_f1_optimum()
{
	let mut rng = SmallRng::seed_from_u64(0x98_1A);
	let eval_scores: Vec<f32> = (0..400).map(|_| (rng.gen_range(0..=16) as f32) / 16.0).collect();
	let targets: Vec<i64> =
		eval_scores.iter().map(|&s| (rng.gen_bool(0.15) ^ (s > 0.55 && rng.gen_bool(0.8))) as i64).collect();
	let votes = crate::marker_train::ChunkedVoteSums { eval_scores: eval_scores.clone(), train_scores: None };
	let settings = EvalSettings { fitness_weights: Some(WEIGHTS), memory_mode: QUAD_WEIGHTED, ..Default::default() };
	let (o, score_settings) = SearchThreshold::HeldoutF1Opt.scoring(None, settings);
	let (ce, acc, f1, fpr, t) = crate::adaptive::score_vote_sums(&votes, &targets, &[], score_settings, o);
	let flat: Vec<f64> = eval_scores.iter().map(|&x| x as f64).collect();
	let (want_t, ..) = find_optimal_threshold_f1(&flat, &targets);
	assert_eq!(t.to_bits(), want_t.to_bits());
	assert_eq!((ce, acc, f1, fpr), compute_binary_metrics_at_threshold(&flat, &targets, want_t, 0));
	let weighted = crate::adaptive::find_optimal_threshold_auto(&flat, &targets, Some(WEIGHTS)).0;
	assert_ne!(want_t, weighted, "the fixture must separate the F1 optimum from the weighted sweep");
}

/// CPU fallback vs Metal for the heldout_f1opt scorer (`evaluate_genome_hybrid` with the
/// rule's scoring settings and no override = the held-out F1 sweep), QUAD_WEIGHTED, sparse
/// widths. Power-of-two neuron counts: the GPU's fast-math `sum * rcp(n)` is exact, so the
/// scores and therefore (ce, acc, f1, fpr, threshold) must be bit-identical. Other counts
/// (IDS-93: scores within 1 ulp, ties may flip): each side's threshold is the F1 optimum of
/// its OWN scores.
#[test]
fn cpu_fallback_matches_gpu_heldout_f1opt()
{
	if !crate::marker_train::batched_path::trainer_available() || metal_off()
	{
		eprintln!("[ids98] no Metal device — skipping");
		return;
	}
	let data = Data::new(3000);
	let mut rng = SmallRng::seed_from_u64(0x98_9A);
	let (gpu_dense, gpu_sparse) = (
		crate::metal_ramlm::MetalRAMLMEvaluator::new().ok(),
		ram_core::metal_sparse::MetalSparseEvaluator::new().ok(),
	);
	assert!(gpu_dense.is_some() && gpu_sparse.is_some(), "GPU scorers unavailable");
	let base = EvalSettings { fitness_weights: Some(WEIGHTS), memory_mode: QUAD_WEIGHTED, empty_value: 0.5, ..Default::default() };
	let (o, settings) = SearchThreshold::HeldoutF1Opt.scoring(None, base);
	assert!(o.is_some_and(|t| t < 0.0));
	let (train, targets) = (&data.train.0, &data.train.1);
	let (held, held_targets) = (&data.eval.0, &data.eval.1);
	for (neurons, width, exact) in [(16usize, 14usize, true), (32, 20, true), (64, 16, true), (37, 14, false), (250, 18, false)]
	{
		let bits = vec![width; neurons];
		let conns: Vec<i64> = (0..neurons * width).map(|_| rng.gen_range(0..TIB as i64)).collect();
		let export = crate::marker_train::batched_path::batched_train_offspring_plain(
			&bits, &[neurons], &conns, 1, 1, train, targets, &[], targets.len(), 0, TIB, 0.5, 1.0, 42, None,
			QUAD_WEIGHTED, ram_core::cell_mode::WriteRule::of_code(QUAD_WEIGHTED),
		)
		.expect("gpu train")
		.remove(0);
		let n = held.num_rows();
		let gpu = evaluate_genome_hybrid(&export, held, held_targets, n, 1, TIB, settings, gpu_dense.as_ref(), gpu_sparse.as_ref(), None);
		let cpu = evaluate_genome_hybrid(&export, held, held_targets, n, 1, TIB, settings, None, None, None);
		let tag = format!("{neurons} neurons x {width} bits");
		eprintln!("{tag}: gpu {gpu:?} cpu {cpu:?}");
		if exact
		{
			let as_bits = |r: (f64, f64, f64, f64, f64)| [r.0, r.1, r.2, r.3, r.4].map(f64::to_bits);
			assert_eq!(as_bits(gpu), as_bits(cpu), "{tag}: CPU and Metal must agree bit for bit");
		}
		for (side, r, dense, sparse) in
			[("gpu", gpu, gpu_dense.as_ref(), gpu_sparse.as_ref()), ("cpu", cpu, None, None)]
		{
			let scores: Vec<f64> =
				compute_per_example_scores(&export, held, n, 1, TIB, 0.5, QUAD_WEIGHTED, 0, false, dense, sparse)
					.iter()
					.map(|s| s[0])
					.collect();
			let (t, ..) = find_optimal_threshold_f1(&scores, held_targets);
			assert_eq!(r.4.to_bits(), t.to_bits(), "{tag} {side}: threshold = the F1 optimum of its own scores");
		}
	}
}
