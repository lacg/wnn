//! IDS-93 (Luiz, 05/12/2026), CPU/Metal score discrepancy: ACCEPTED and documented.
//! The Metal shaders compile with fast math (Metal's default), kept on purpose for
//! speed. The final per-score `sum / count` is therefore computed as
//! `sum * rcp(count)`, which is 1 ulp off for some counts (the first is 33; 53,729
//! of the odd counts below 2^20 on the M4 Max). Fast-math `exp`/`log` in the CE
//! kernels are not correctly rounded either (up to 16 / 3 ulp). The CPU fallback
//! divides exactly, so it can differ from Metal by 1 ulp per score and by about
//! 5e-8 relative in CE. Impact: margin scores are quantised, so many examples tie,
//! and a 1-ulp shift can move a tied group across the calibrated threshold.
//! Measured in the 05/12 gate on case b34_s0, margin_val_cal: FPR 0.907% on Metal
//! vs 0.202% with exact division, acc +0.14 pp; usually the difference is about
//! 0.01 pp F1. All production/paper numbers are computed on Metal and are
//! self-consistent. Results from the CPU fallback, a non-Apple machine or
//! exact-arithmetic hardware (the FPGA) can differ on those tie plateaus.
//! Reference: Plane IDS-93.
//!
//! So this file pins the documented BOUND, not bit equality:
//!   - per-example scores within 1 ulp of f32 (the `rcp(count)` rounding);
//!   - CE within 1e-6 relative (fast-math exp/log ulps and the GPU's f32
//!     reduction vs the CPU fallback's f64 `multiclass_ce_acc`);
//!   - accuracy / F1 / FPR are NOT asserted equal: a 1-ulp shift can flip a
//!     tie, which is exactly the documented impact.
//!
//! Shapes: the digest's (`scripts/ids57_abi_equivalence.py`) — one sparse
//! group (K=1 and K=2, 250 neurons), a dense group, mixed widths 4..64 bits at
//! 250 / 137 neurons — trained once on the GPU, scored on the CPU and on the
//! GPU in every memory mode, coverage-aware off and on.

use crate::adaptive::{compute_per_example_scores, evaluate_genome_hybrid, multiclass_ce_acc, GenomeExport};
use crate::marker_train::batched_path::{batched_train_offspring_plain, trainer_available};
use ram_core::neuron_memory::{EvalSettings, BINARY, PLN, QSR, QUAD_BINARY, QUAD_WEIGHTED, TERNARY};
use ram_core::packed_bits::PackedBits;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const TIB: usize = 96;
const RUN_SEED: u64 = 93;
const EMPTY: f32 = 0.5;
const ALL_MODES: [u8; 6] = [QUAD_WEIGHTED, BINARY, QUAD_BINARY, QSR, TERNARY, PLN];

/// Score bound: the fast-math `sum * rcp(count)` vs the exact `sum / count`
/// is at most 1 f32 ulp (see the header).
const MAX_SCORE_ULPS: u32 = 1;

/// CE bound, relative: ~5e-8 measured (fast-math exp/log up to 16 / 3 ulp and
/// the GPU's f32 reduction); 1e-6 leaves headroom without hiding a real bug.
const MAX_CE_REL: f64 = 1e-6;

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

/// Distance in f32 ulps (the scores are f32 widened to f64; sign-aware order).
fn f32_ulps(a: f64, b: f64) -> u32
{
	let key = |x: f64| {
		let i = (x as f32).to_bits() as i32;
		if i < 0 { i32::MIN.wrapping_sub(i) } else { i }
	};
	key(a).abs_diff(key(b))
}

/// Largest f32-ulp gap over every (example, cluster) score; logs how many differ.
fn max_ulps(cpu: &[Vec<f64>], gpu: &[Vec<f64>], what: &str) -> u32
{
	let gaps: Vec<u32> = cpu.iter().zip(gpu).flat_map(|(c, g)| c.iter().zip(g)).map(|(&a, &b)| f32_ulps(a, b)).collect();
	let differ = gaps.iter().filter(|&&d| d > 0).count();
	let worst = gaps.iter().copied().max().unwrap_or(0);
	if differ > 0
	{
		eprintln!("{what}: {differ} of {} scores differ (max {worst} ulp)", gaps.len());
	}
	worst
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

/// Worst f32-ulp gap of one trained genome, coverage-aware off and on.
fn genome_max_ulps(e: &GenomeExport, d: &Data, mode: u8, label: &str) -> u32
{
	let (gpu, cpu) = (Scorers::gpu(), Scorers::cpu());
	let gap = |cov: bool| {
		max_ulps(&cpu.scores(e, d, mode, cov), &gpu.scores(e, d, mode, cov), &format!("{label} mode={mode} cov={cov}"))
	};
	gap(false).max(gap(true))
}

#[test]
fn cpu_fallback_matches_gpu_scores_within_one_ulp()
{
	if !trainer_available()
	{
		eprintln!("[ids93] no Metal device — skipping");
		return;
	}
	let mut rng = SmallRng::seed_from_u64(0x1D5_93);
	let data = [Data::new(1, &mut rng), Data::new(2, &mut rng)];
	let mut worst = 0;
	for mode in ALL_MODES
	{
		for (label, bits, npc, k) in shapes()
		{
			let e = train(&bits, &npc, &data[k - 1], mode, &mut rng);
			worst = worst.max(genome_max_ulps(&e, &data[k - 1], mode, label));
		}
	}
	assert!(worst <= MAX_SCORE_ULPS, "CPU and GPU scores beyond the documented {MAX_SCORE_ULPS}-ulp bound ({worst} ulp)");
}

/// One genome: the GPU CE kernel (fast path for one sparse group, ce_reduce
/// otherwise) vs the CPU fallback's CE over the CPU scores. Accuracy is logged,
/// NOT asserted: a 1-ulp score shift can flip a tie (the documented impact).
fn check_ce(e: &GenomeExport, d: &Data, mode: u8, label: &str)
{
	let (gpu, cpu) = (Scorers::gpu(), Scorers::cpu());
	let settings = EvalSettings { memory_mode: mode, empty_value: EMPTY, ..Default::default() };
	let n = d.eval.num_rows();
	let (ce_g, acc_g, ..) =
		evaluate_genome_hybrid(e, &d.eval, &d.eval_targets, n, 2, TIB, settings, gpu.dense.as_ref(), gpu.sparse.as_ref(), None);
	let (ce_c, acc_c, _) = multiclass_ce_acc(&cpu.scores(e, d, mode, false), &d.eval_targets);
	let rel = (ce_g - ce_c).abs() / ce_g;
	eprintln!("{label} mode={mode}: ce gpu={ce_g:e} cpu={ce_c:e} (rel {rel:e}), acc {acc_g} / {acc_c} (ties: not asserted)");
	assert!(rel <= MAX_CE_REL, "{label} mode={mode}: CE beyond the documented {MAX_CE_REL:e} relative bound ({rel:e})");
}

#[test]
fn cpu_ce_matches_gpu_ce_within_documented_bound()
{
	if !trainer_available()
	{
		return;
	}
	let mut rng = SmallRng::seed_from_u64(0xCE_93);
	let d = Data::new(2, &mut rng);
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		for (label, bits, npc, _) in shapes().into_iter().filter(|s| s.3 == 2)
		{
			let e = train(&bits, &npc, &d, mode, &mut rng);
			check_ce(&e, &d, mode, label);
		}
	}
}
