//! WNN-15 (b) IDS reward-write refinement: the CellStore over a trained export (overlay →
//! materialize round trip, sparse + dense), the pass's determinism and thread invariance, the
//! duplicate-neuron (multiplicity) invariant, CPU/GPU scorer parity on a refined export, the
//! cache-level flag-off identity and the refusals.

use super::export_cell_store::{materialize, ExportCellStore};
use super::refine_export::refine_export;
use super::unit_map::UnitMap;
use super::*;
use crate::adaptive::{compute_per_example_scores, get_metal_evaluator, get_sparse_metal_evaluator, train_genome_export, GenomeExport};
use crate::ids_cache::{evaluate_at_thresholds_ids_cached, evaluate_genomes_ids_kfold_mean_hybrid, IDSCache};
use ram_core::learn::CellStore;
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED, TERNARY};
use ram_core::packed_bits::PackedBits;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const TIB: usize = 64;
const SIGNAL: usize = 24;
const PARTS: usize = 5;
const SEED: u64 = 1515;

fn split(n: usize, rng: &mut SmallRng) -> (PackedBits, Vec<i64>)
{
	let mut bools = Vec::with_capacity(n * TIB);
	let mut labels = Vec::with_capacity(n);
	for _ in 0..n
	{
		let row: Vec<bool> = (0..TIB).map(|_| rng.gen_bool(0.5)).collect();
		let signal = row[0] && row[7] || row[13] && row[19] && !row[3];
		labels.push(if rng.gen_bool(0.85) { signal } else { rng.gen_bool(0.3) } as i64);
		bools.extend(row);
	}
	(PackedBits::from_bool_slice(&bools, TIB), labels)
}

fn cache(mode: u8, single_cluster: bool) -> IDSCache
{
	let mut rng = SmallRng::seed_from_u64(0x15B);
	let (tr, ev, va) = (split(3000, &mut rng), split(800, &mut rng), split(600, &mut rng));
	let mut c = IDSCache::new(tr.0, tr.1, ev.0, ev.1, Some(va.0), Some(va.1), 2, TIB, PARTS, 1, SEED, false, single_cluster, false, 1.0);
	c.memory_mode = mode;
	c
}

/// `genomes` genomes of `clusters` clusters × 8 neurons: mostly narrow widths (dense groups),
/// every 4th neuron 14..20 bits (sparse groups), the last neuron a duplicate of the first
/// (the multiplicity layer at rate 1.0).
fn population(genomes: usize, clusters: usize) -> (Vec<usize>, Vec<usize>, Vec<i64>)
{
	let mut rng = SmallRng::seed_from_u64(SEED);
	let (mut bits, mut npc, mut conns) = (Vec::new(), Vec::new(), Vec::new());
	for _ in 0..genomes * clusters
	{
		npc.push(8);
		let mut first: Vec<i64> = Vec::new();
		for n in 0..8
		{
			let c: Vec<i64> = if n == 7
			{
				first.clone()
			}
			else
			{
				let b = if n % 4 == 3 { rng.gen_range(14..=20) } else { rng.gen_range(4..=8) };
				(0..b).map(|_| rng.gen_range(0..SIGNAL) as i64).collect()
			};
			if n == 0
			{
				first = c.clone();
			}
			bits.push(c.len());
			conns.extend(c);
		}
	}
	(bits, npc, conns)
}

fn cfg(classes: usize) -> IdsRewardRefine
{
	let mut cost = vec![1.0; classes * classes];
	(0..classes).for_each(|k| cost[k * classes + k] = 0.0);
	IdsRewardRefine { cost, iterations: 3, n_pairs: 16, rows_per_episode: 96, eps: 0.1, kappa: 1, w_scale: 1.0, w_max: 4, write_cap: 0.05, seed: 77 }
}

fn trained(c: &IDSCache, g: &(Vec<usize>, Vec<usize>, Vec<i64>), rate: f32) -> GenomeExport
{
	let (train, settings) = (c.full_train(), c.eval_settings(0.5));
	train_genome_export(
		&g.0, &g.1, &g.2, c.num_genome_clusters(), &train.input_bits, &train.targets, &train.negatives, train.num_examples,
		c.num_negatives(), TIB, settings, rate, 0, c.class_weights(), None,
	)
}

fn cpu_scores(c: &IDSCache, e: &GenomeExport) -> Vec<u64>
{
	let (eval, s) = (c.full_eval(), c.eval_settings(0.5));
	compute_per_example_scores(e, &eval.input_bits, eval.num_examples, c.num_genome_clusters(), TIB, 0.5, s.memory_mode, s.run_seed, s.coverage_aware, None, None)
		.into_iter()
		.flatten()
		.map(f64::to_bits)
		.collect()
}

fn refined(c: &IDSCache, e: &GenomeExport, npc: &[usize], threads: usize) -> (GenomeExport, usize)
{
	let train = c.full_train();
	let k = IdsRewardRefine::classes_of(c.num_genome_clusters());
	let mut out = e.clone();
	let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
	let stats = pool
		.install(|| refine_export(&mut out, npc, &train.input_bits, &train.targets, TIB, c.eval_settings(0.5), &cfg(k)))
		.expect("refine");
	(out, stats.iter().map(|s| s.changed).sum())
}

/// Every (mode, layout) the pass admits: QUAD single-cluster, BINARY two-cluster.
fn cases() -> Vec<(&'static str, u8, bool)>
{
	vec![("quad_single", QUAD_WEIGHTED, true), ("binary_two", BINARY, false)]
}

#[test]
fn materialize_round_trips_sparse_and_dense_cells()
{
	for (name, mode, single) in cases()
	{
		let c = cache(mode, single);
		let g = population(1, c.num_genome_clusters());
		let mut e = trained(&c, &g, 1.0);
		let units = UnitMap::new(&e, &g.1).unwrap();
		let mut store = ExportCellStore::new(&e, &units, mode);
		let mut writes = Vec::new();
		for u in 0..units.units() as u32
		{
			for addr in [0u64, 5, 9]
			{
				let v = (store.read(u, addr) + 1 + (u as u8 % 2)) % 4;
				let v = if mode == BINARY { v % 2 } else { v };
				store.write(u, addr, v);
				writes.push((u, addr, v));
			}
		}
		let overlay = store.into_overlay();
		let untouched: Vec<u8> = {
			let s = ExportCellStore::new(&e, &units, mode);
			(0..units.units() as u32).map(|u| s.read(u, 3)).collect()
		};
		materialize(&mut e, &units, &overlay);
		let after = ExportCellStore::new(&e, &units, mode);
		for &(u, addr, v) in &writes
		{
			assert_eq!(after.read(u, addr), v, "{name}: unit {u} addr {addr}");
		}
		for u in 0..units.units() as u32
		{
			assert_eq!(after.read(u, 3), untouched[u as usize], "{name}: untouched cell of unit {u}");
		}
	}
}

#[test]
fn refinement_is_deterministic_thread_invariant_and_writes()
{
	for (name, mode, single) in cases()
	{
		let c = cache(mode, single);
		let g = population(1, c.num_genome_clusters());
		let e = trained(&c, &g, 1.0);
		let (a, changed) = refined(&c, &e, &g.1, 1);
		let (b, _) = refined(&c, &e, &g.1, 4);
		assert!(changed > 0, "{name}: the pass committed nothing");
		assert_eq!(cpu_scores(&c, &a), cpu_scores(&c, &b), "{name}: 1 vs 4 threads");
		assert_ne!(cpu_scores(&c, &a), cpu_scores(&c, &e), "{name}: refined scores equal supervised");
	}
}

#[test]
fn duplicate_neurons_keep_one_cell_after_refinement()
{
	let c = cache(QUAD_WEIGHTED, true);
	let g = population(1, 1);
	let (e, _) = refined(&c, &trained(&c, &g, 1.0), &g.1, 2);
	let train = c.full_train();
	let cells = e.neuron_cells(&train.input_bits, train.num_examples, &g.1, c.eval_settings(0.5), false).unwrap();
	for r in 0..train.num_examples
	{
		assert_eq!(cells[r * 8], cells[r * 8 + 7], "row {r}: neuron 7 duplicates neuron 0");
	}
}

#[test]
fn refined_export_scores_cpu_gpu_identically()
{
	let (Some(metal), Some(sparse)) = (get_metal_evaluator(), get_sparse_metal_evaluator())
	else
	{
		eprintln!("no Metal device: CPU/GPU parity skipped");
		return;
	};
	for (name, mode, single) in cases()
	{
		let c = cache(mode, single);
		let g = population(1, c.num_genome_clusters());
		let (e, _) = refined(&c, &trained(&c, &g, 1.0), &g.1, 2);
		let (eval, s) = (c.full_eval(), c.eval_settings(0.5));
		let gpu: Vec<u64> = compute_per_example_scores(
			&e, &eval.input_bits, eval.num_examples, c.num_genome_clusters(), TIB, 0.5, s.memory_mode, s.run_seed, s.coverage_aware,
			Some(metal.as_ref()), Some(sparse.as_ref()),
		)
		.into_iter()
		.flatten()
		.map(f64::to_bits)
		.collect();
		assert_eq!(gpu, cpu_scores(&c, &e), "{name}: CPU vs GPU scorer on the refined export");
	}
}

fn digest(rows: &[(f64, f64, f64, f64, f64, u32)]) -> Vec<u64>
{
	rows.iter().flat_map(|r| [r.0, r.1, r.2, r.3, r.4]).map(f64::to_bits).collect()
}

#[test]
fn cache_flag_off_is_identical_and_on_is_deterministic()
{
	for (name, mode, single) in cases()
	{
		let g = population(2, if single { 1 } else { 2 });
		let folds: Vec<usize> = (0..PARTS).collect();
		let run = |refine: Option<IdsRewardRefine>, explicit_off: bool| {
			let mut c = cache(mode, single);
			if explicit_off || refine.is_some()
			{
				c.set_reward_refine(refine).expect("admitted");
			}
			let cv = evaluate_genomes_ids_kfold_mean_hybrid(&c, &g.0, &g.1, &g.2, 2, &folds, 0.5, 1.0, 7);
			(digest(&cv), c)
		};
		let (fresh, c) = run(None, false);
		let (off, _) = run(None, true);
		assert_eq!(fresh, off, "{name}: set_reward_refine(None) moved the K-fold fitness");
		let k = IdsRewardRefine::classes_of(c.num_genome_clusters());
		let (on_a, ca) = run(Some(cfg(k)), false);
		let (on_b, _) = run(Some(cfg(k)), false);
		assert_eq!(on_a, on_b, "{name}: the refined K-fold fitness is not deterministic");
		assert_ne!(on_a, fresh, "{name}: the refinement did not reach the K-fold fitness");
		if single
		{
			// The test / val route trains through train_genome_export: refined too.
			let n = g.1.len() / 2;
			let one = |cc: &IDSCache| {
				let bits_n: usize = g.1[..n].iter().sum();
				let conns_n: usize = g.0[..bits_n].iter().sum();
				evaluate_at_thresholds_ids_cached(cc, &g.0[..bits_n], &g.1[..n], &g.2[..conns_n], &[0.5], 0.5, 1.0, 7)
			};
			assert_ne!(format!("{:?}", one(&ca)), format!("{:?}", one(&c)), "{name}: the test route ignored the refinement");
		}
	}
}

#[test]
fn refusals()
{
	let mut c = cache(TERNARY, true);
	assert!(c.set_reward_refine(Some(cfg(2))).is_err(), "TERNARY is not a reward-write substrate");
	let mut c = cache(QUAD_WEIGHTED, true);
	assert!(c.set_reward_refine(Some(cfg(3))).is_err(), "a 3 x 3 cost on a binary cache");
	let mut bad = cfg(2);
	bad.cost[1] = -1.0;
	assert!(c.set_reward_refine(Some(bad)).is_err(), "a negative cost");
	let mut bad = cfg(2);
	bad.eps = 0.7;
	assert!(c.set_reward_refine(Some(bad)).is_err(), "eps outside [0, 0.5]");
	let mut c = cache(BINARY, false);
	c.write_vote = Some(ram_core::vote_share::VoteShare::MAJORITY);
	c.set_neuron_cache(Some(1 << 30)).expect("the vote cache's own scope");
	assert!(c.set_reward_refine(Some(cfg(2))).is_err(), "refused with the neuron vote cache");
	c.set_neuron_cache(None).unwrap();
	c.set_reward_refine(Some(cfg(2))).expect("admitted once the vote cache is off");
	assert!(c.set_neuron_cache(Some(1 << 30)).is_err(), "the vote cache is refused with the refinement");
}
