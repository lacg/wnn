//! WNN-11 P1b: NMI / synergy / Spearman on synthetic rows with known structure.

use super::{DependenceSpec, DependenceTables, TraceRecords};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Builds records from per-row feature and label vectors.
fn records(rows: &[(Vec<f32>, Vec<f32>)]) -> TraceRecords
{
	TraceRecords {
		values: rows.iter().flat_map(|r| r.0.clone()).collect(),
		labels: rows.iter().flat_map(|r| r.1.clone()).collect(),
		n_rows: rows.len(),
		n_feats: rows[0].0.len(),
		n_banks: rows[0].1.len(),
	}
}

fn singleton_spec(cuts: Vec<Vec<f32>>, bins: usize) -> DependenceSpec
{
	let units = (0..cuts.len()).map(|f| vec![f]).collect();
	DependenceSpec { cuts, units, label_bins: bins }
}

fn even_cuts(lo: f32, hi: f32, n: usize) -> Vec<f32>
{
	(0..n).map(|i| lo + (hi - lo) * (i as f32 + 0.5) / n as f32).collect()
}

/// [x, x-dot, independent] over many episodes of a sinusoid with random amplitude and phase;
/// y = x + 0.5 x-dot (a PD law) — the control coupling a rank correlation cannot see.
fn oscillator(n_eps: usize, steps: usize) -> TraceRecords
{
	let mut rng = StdRng::seed_from_u64(31);
	let mut rows = Vec::with_capacity(n_eps * steps);
	for _ in 0..n_eps
	{
		let (amp, phase): (f32, f32) = (rng.gen_range(0.1..1.0), rng.gen_range(0.0..6.283));
		for t in 0..steps
		{
			let th = phase + t as f32 * 0.05;
			let (x, v) = (amp * th.sin(), amp * th.cos());
			rows.push((vec![x, v, rng.gen_range(-1.0..1.0)], vec![x + 0.5 * v]));
		}
	}
	records(&rows)
}

#[test]
fn x_and_x_dot_are_dependent_and_synergistic_but_uncorrelated()
{
	let r = oscillator(300, 200);
	let t = DependenceTables::measure(&r, &singleton_spec(vec![even_cuts(-1.0, 1.0, 10); 3], 8)).unwrap();
	let at = |v: &[f32], a: usize, b: usize| v[a * 3 + b];
	assert!(at(&t.spearman, 0, 1) < 0.05, "x / x-dot rank correlation ~ 0: {}", at(&t.spearman, 0, 1));
	assert!(at(&t.nmi, 0, 1) > 5.0 * at(&t.nmi, 0, 2), "NMI sees x / x-dot: {} vs independent {}", at(&t.nmi, 0, 1), at(&t.nmi, 0, 2));
	assert!(at(&t.synergy, 0, 1) > 0.3, "PD label: the pair is synergistic ({} bits)", at(&t.synergy, 0, 1));
	assert!(at(&t.synergy, 0, 1) > 10.0 * at(&t.synergy, 0, 2).abs(), "vs a noise partner {}", at(&t.synergy, 0, 2));
}

#[test]
fn xor_is_pure_synergy_and_a_copy_is_pure_redundancy()
{
	let mut rng = StdRng::seed_from_u64(32);
	let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..40_000)
		.map(|_| {
			let (a, b) = (rng.gen_bool(0.5) as u8 as f32, rng.gen_bool(0.5) as u8 as f32);
			(vec![a, b, a], vec![((a != b) as u8) as f32, a])
		})
		.collect();
	let t = DependenceTables::measure(&records(&rows), &singleton_spec(vec![vec![0.5]; 3], 2)).unwrap();
	let (u, k_xor, k_copy) = (3, 0, 1);
	let syn = |k: usize, a: usize, b: usize| t.synergy[k * u * u + a * u + b];
	assert!((syn(k_xor, 0, 1) - 1.0).abs() < 0.02, "xor: 1 bit of synergy, got {}", syn(k_xor, 0, 1));
	assert!(t.label_mi[k_xor * u] < 0.01 && t.nmi[1] < 0.01, "xor: each input alone says nothing");
	assert!((syn(k_copy, 0, 2) + 1.0).abs() < 0.02, "a copy of the label's source is redundant (-1 bit): {}", syn(k_copy, 0, 2));
	assert!((t.nmi[2] - 1.0).abs() < 1e-3, "a copy has NMI 1");
}

#[test]
fn a_merged_twin_unit_is_one_scalar()
{
	let r = oscillator(50, 100);
	// Feature 1 replaced by a copy of feature 0 on a coarser outer ladder: one unit.
	let mut r2 = r.clone();
	(0..r2.n_rows).for_each(|i| r2.values[i * 3 + 1] = r2.values[i * 3]);
	let cuts = vec![even_cuts(-0.5, 0.5, 10), vec![-0.9, -0.7, 0.7, 0.9], even_cuts(-1.0, 1.0, 10)];
	let merged = DependenceSpec { cuts: cuts.clone(), units: vec![vec![0, 1], vec![2]], label_bins: 8 };
	let t = DependenceTables::measure(&r2, &merged).unwrap();
	assert_eq!(t.n_units, 2);
	let source_only = DependenceTables::measure(&r2, &DependenceSpec { cuts, units: vec![vec![0], vec![2]], label_bins: 8 }).unwrap();
	assert!(t.unit_entropy[0] > source_only.unit_entropy[0], "the twin adds outer resolution, not a product");
	assert!(t.unit_entropy[0] < (15f32).log2() + 0.01, "at most 10 + 4 + 1 levels");
}

#[test]
fn tables_are_symmetric_and_bounded()
{
	let r = oscillator(40, 100);
	let t = DependenceTables::measure(&r, &singleton_spec(vec![even_cuts(-1.0, 1.0, 6); 3], 6)).unwrap();
	for a in 0..3
	{
		for b in 0..3
		{
			assert_eq!(t.nmi[a * 3 + b], t.nmi[b * 3 + a]);
			assert_eq!(t.synergy[a * 3 + b], t.synergy[b * 3 + a]);
			assert!((0.0..=1.0).contains(&t.nmi[a * 3 + b]));
		}
		assert_eq!(t.nmi[a * 4], 1.0);
		assert_eq!(t.synergy[a * 4], 0.0);
	}
	assert_eq!(t.unit_entropy.len(), 3);
	assert_eq!(t.label_entropy.len(), 1);
}

#[test]
fn dependence_refuses_bad_input()
{
	let r = oscillator(2, 10);
	let ok = singleton_spec(vec![vec![0.0]; 3], 4);
	assert!(DependenceTables::measure(&r, &ok).is_ok());
	assert!(DependenceTables::measure(&r, &singleton_spec(vec![vec![0.0]; 2], 4)).is_err(), "cuts per feature");
	assert!(DependenceTables::measure(&r, &DependenceSpec { units: vec![vec![0], vec![0]], ..ok.clone() }).is_err(), "feature twice");
	assert!(DependenceTables::measure(&r, &DependenceSpec { units: vec![vec![5]], ..ok.clone() }).is_err(), "out of range");
	assert!(DependenceTables::measure(&r, &DependenceSpec { label_bins: 1, ..ok.clone() }).is_err(), "bins");
	let mut nan = r.clone();
	nan.labels[0] = f32::NAN;
	assert!(DependenceTables::measure(&nan, &ok).is_err(), "non-finite");
}
