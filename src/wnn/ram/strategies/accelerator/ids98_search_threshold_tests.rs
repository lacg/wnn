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

use crate::ids_cache::{
	evaluate_genomes_ids_cached_hybrid, evaluate_genomes_ids_kfold_hybrid, evaluate_genomes_ids_kfold_mean_hybrid,
	IDSCache,
};
use ram_core::neuron_memory::{BINARY, TERNARY};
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

#[test]
fn ids98_record_abi36_digests()
{
	let data = Data::new(900);
	for (mode, weights, calib) in configs()
	{
		let cache = data.cache(mode, weights, calib);
		eprintln!(
			"DIGEST mode={mode} weights={} calib={calib}: kfold=0x{:016x} subset=0x{:016x}",
			weights.is_some(),
			digest(&search_rows(&cache)),
			digest(&subset_rows(&cache))
		);
	}
}
