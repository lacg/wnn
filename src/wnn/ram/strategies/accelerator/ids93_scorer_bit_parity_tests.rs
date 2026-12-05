//! IDS-93 (05/12/2026): the CPU scorer must equal the Metal scorer BIT for bit.
//!
//! The older parity sweeps compared at 1e-4 / 1e-6 on clusters of 3-5 neurons,
//! where `sum / n` happens to be exact. At 250 neurons the Metal kernels'
//! fast-math `sum * rcp(n)` and the CPU's IEEE `sum / n` differed in the last
//! bit of ~25-55% of the scores (187.5 / 250: CPU 0.75, GPU 0.75 + 1 ulp), so
//! a `WNN_NO_METAL=1` digest moved every score hash, CE and margin tau.
//! The CPU twins now take the GPU's mean (`ram_core::metal_div::metal_mean`).
//!
//! Shapes: the digest's (`scripts/ids57_abi_equivalence.py`) — one sparse
//! group (K=1 and K=2, 250 neurons), a dense group, mixed widths 4..64 bits at
//! 250 / 137 neurons — trained once on the GPU, scored on the CPU and on the
//! GPU in every memory mode, coverage-aware off and on.
//!
//! The multi-cluster CE is a GPU f32 reduction with Metal's fast-math exp/log;
//! its CPU twin (`metal_ce_twin`) matches predictions and accuracy exactly and
//! the CE to the transcendental's ulps (the documented Metal precision limit).

use crate::adaptive::{compute_per_example_scores, evaluate_genome_hybrid, GenomeExport};
use crate::marker_train::batched_path::{batched_train_offspring_plain, trainer_available};
use ram_core::neuron_memory::{EvalSettings, BINARY, PLN, QSR, QUAD_BINARY, QUAD_WEIGHTED, TERNARY};
use ram_core::packed_bits::PackedBits;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const TIB: usize = 96;
const RUN_SEED: u64 = 93;
const EMPTY: f32 = 0.5;
const ALL_MODES: [u8; 6] = [QUAD_WEIGHTED, BINARY, QUAD_BINARY, QSR, TERNARY, PLN];

struct Data
{
	train: PackedBits,
	targets: Vec<i64>,
	negatives: Vec<i64>,
	eval: PackedBits,
	eval_targets: Vec<i64>,
	num_clusters: usize,
}

impl Data
{
	/// 3000 train rows; eval = 1000 trained rows (hits) + 1000 fresh (misses).
	fn new(num_clusters: usize, rng: &mut SmallRng) -> Self
	{
		let (n_train, n_seen, n_fresh) = (3000, 1000, 1000);
		let bools: Vec<bool> = (0..n_train * TIB).map(|_| rng.gen_bool(0.5)).collect();
		let mut eval_bools = bools[..n_seen * TIB].to_vec();
		eval_bools.extend((0..n_fresh * TIB).map(|_| rng.gen_bool(0.5)));
		let targets: Vec<i64> = (0..n_train).map(|_| rng.gen_range(0..2)).collect();
		let mut eval_targets = targets[..n_seen].to_vec();
		eval_targets.extend((0..n_fresh).map(|_| rng.gen_range(0..2i64)));
		let negatives = if num_clusters < 2 { Vec::new() } else { targets.iter().map(|&t| 1 - t).collect() };
		Self {
			train: PackedBits::from_bool_slice(&bools, TIB),
			targets,
			negatives,
			eval: PackedBits::from_bool_slice(&eval_bools, TIB),
			eval_targets,
			num_clusters,
		}
	}
}

/// A genome of the given per-neuron widths, trained once on the GPU.
fn train(bits: &[usize], npc: &[usize], data: &Data, mode: u8, rng: &mut SmallRng) -> GenomeExport
{
	let conns: Vec<i64> =
		bits.iter().flat_map(|&b| (0..b).map(|_| rng.gen_range(0..TIB as i64)).collect::<Vec<_>>()).collect();
	let negatives = (data.num_clusters > 1) as usize;
	batched_train_offspring_plain(
		bits, npc, &conns, 1, data.num_clusters, &data.train, &data.targets, &data.negatives, data.targets.len(),
		negatives, TIB, EMPTY, 1.0, 42, None, mode, ram_core::cell_mode::WriteRule::of_code(mode),
	)
	.expect("gpu train")
	.remove(0)
}

struct Scorers
{
	dense: Option<crate::metal_ramlm::MetalRAMLMEvaluator>,
	sparse: Option<ram_core::metal_sparse::MetalSparseEvaluator>,
}

impl Scorers
{
	fn gpu() -> Self
	{
		let s = Self { dense: crate::metal_ramlm::MetalRAMLMEvaluator::new().ok(), sparse: ram_core::metal_sparse::MetalSparseEvaluator::new().ok() };
		assert!(s.dense.is_some() && s.sparse.is_some(), "GPU scorers unavailable");
		s
	}

	fn cpu() -> Self
	{
		Self { dense: None, sparse: None }
	}

	fn scores(&self, e: &GenomeExport, data: &Data, mode: u8, coverage_aware: bool) -> Vec<Vec<f64>>
	{
		compute_per_example_scores(
			e, &data.eval, data.eval.num_rows(), data.num_clusters, TIB, EMPTY, mode, RUN_SEED, coverage_aware,
			self.dense.as_ref(), self.sparse.as_ref(),
		)
	}
}

/// Number of (example, cluster) scores whose bits differ; prints the first few.
fn bit_mismatches(cpu: &[Vec<f64>], gpu: &[Vec<f64>], what: &str) -> usize
{
	let mut bad = 0;
	for (ex, (c, g)) in cpu.iter().zip(gpu).enumerate()
	{
		for (k, (a, b)) in c.iter().zip(g).enumerate()
		{
			if a.to_bits() != b.to_bits()
			{
				if bad < 3
				{
					eprintln!("{what} ex={ex} c={k}: cpu={a:e} gpu={b:e}");
				}
				bad += 1;
			}
		}
	}
	bad
}

/// The digest's shapes: (label, widths per neuron, neurons per cluster, K).
fn shapes() -> Vec<(&'static str, Vec<usize>, Vec<usize>, usize)>
{
	let mixed: Vec<usize> = (0..387).map(|i| 4 + (i * 7) % 61).collect(); // 4..=64 bits
	vec![
		("sparse34 K=1", vec![34; 250], vec![250], 1),
		("sparse34 K=2", vec![34; 500], vec![250, 250], 2),
		("dense8 K=2", vec![8; 500], vec![250, 250], 2),
		("mixed4-64 K=2 250/137", mixed, vec![250, 137], 2),
	]
}

#[test]
fn cpu_fallback_matches_gpu_scores_bit_for_bit()
{
	if !trainer_available()
	{
		eprintln!("[ids93] no Metal device — skipping");
		return;
	}
	let (gpu, cpu) = (Scorers::gpu(), Scorers::cpu());
	let mut rng = SmallRng::seed_from_u64(0x1D5_93);
	let data = [Data::new(1, &mut rng), Data::new(2, &mut rng)];
	let mut total = 0;
	for mode in ALL_MODES
	{
		for (label, bits, npc, k) in shapes()
		{
			let d = &data[k - 1];
			let e = train(&bits, &npc, d, mode, &mut rng);
			for coverage_aware in [false, true]
			{
				let what = format!("{label} mode={mode} cov={coverage_aware}");
				let bad = bit_mismatches(&cpu.scores(&e, d, mode, coverage_aware), &gpu.scores(&e, d, mode, coverage_aware), &what);
				if bad > 0
				{
					eprintln!("{what}: {bad} of {} scores differ", d.eval.num_rows() * k);
				}
				total += bad;
			}
		}
	}
	assert_eq!(total, 0, "CPU and GPU scores must agree bit for bit");
}

/// `evaluate_genome_hybrid`'s K=2 CE: the GPU kernel (fast path for one sparse
/// group, ce_reduce otherwise) vs `metal_ce_twin` over the CPU scores.
#[test]
fn cpu_ce_twin_matches_gpu_ce_kernels()
{
	if !trainer_available()
	{
		return;
	}
	let (gpu, cpu) = (Scorers::gpu(), Scorers::cpu());
	let mut rng = SmallRng::seed_from_u64(0xCE_93);
	let d = Data::new(2, &mut rng);
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		for (label, bits, npc, k) in shapes().into_iter().filter(|s| s.3 == 2)
		{
			let e = train(&bits, &npc, &d, mode, &mut rng);
			let settings = EvalSettings { memory_mode: mode, empty_value: EMPTY, ..Default::default() };
			let n = d.eval.num_rows();
			let (ce_g, acc_g, ..) = evaluate_genome_hybrid(
				&e, &d.eval, &d.eval_targets, n, k, TIB, settings, gpu.dense.as_ref(), gpu.sparse.as_ref(), None,
			);
			let scores = cpu.scores(&e, &d, mode, false);
			let (ce_c, acc_c, _) = crate::adaptive::metal_ce_twin::metal_ce_twin(&e, &scores, &d.eval_targets, k);
			let (ce_f64, ..) = crate::adaptive::multiclass_ce_acc(&scores, &d.eval_targets);
			eprintln!(
				"{label} mode={mode}: ce gpu={ce_g:e} twin={ce_c:e} (rel {:e}; the f64 reference {:e}), acc {acc_g} / {acc_c}",
				(ce_g - ce_c).abs() / ce_g,
				(ce_g - ce_f64).abs() / ce_g
			);
			assert_eq!(acc_g.to_bits(), acc_c.to_bits(), "{label}: accuracy is integer arithmetic");
			assert!((ce_g - ce_c).abs() <= 1e-6 * ce_g, "{label}: CE beyond the exp/log ulps");
		}
	}
}
