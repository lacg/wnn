//! WNN-11 P1b: unit-unit dependence on recorded rows, three measures (docs/wnn11_flight_dynamics_review.md §4).
//!
//! Each unit is discretised at its features' thermometer cuts (the run's address function), each
//! bank's label into equal-frequency bins. All entropies are Miller–Madow corrected (entropy.rs).
//!   * NMI(a, b)       = I(a; b) / sqrt(H(a) H(b)) in [0, 1]: label-blind dependence. Unlike a rank
//!                       correlation it sees non-monotone dependence (x and x-dot are uncorrelated
//!                       but not independent once amplitudes vary).
//!   * synergy_k(a, b) = I(a, b; y_k) - I(a; y_k) - I(b; y_k), bits: what the PAIR says about bank
//!                       k's target beyond the sum of its parts (> 0 = the two must share a neuron;
//!                       < 0 = redundant). The quantity a static RAM lookup can only use jointly.
//!   * label_mi_k(a)   = I(a; y_k) and joint_mi_k(a, b) = I(a, b; y_k), bits (relevance).
//!   * spearman(a, b)  = |Spearman rho| of the units' first features (a reported diagnostic only).

use rayon::prelude::*;

use super::dependence_spec::DependenceSpec;
use super::discrete_columns::DiscreteColumn;
use super::entropy::joint_entropy;
use super::trace_dependence::feature_trace_dependence;
use super::trace_records::TraceRecords;

/// Every table is row-major: `u x u` (pairs) or `banks x u x u` / `banks x u`.
#[derive(Clone, Debug)]
pub struct DependenceTables
{
	pub n_units: usize,
	pub n_banks: usize,
	pub nmi: Vec<f32>,
	pub spearman: Vec<f32>,
	pub synergy: Vec<f32>,
	pub joint_mi: Vec<f32>,
	pub label_mi: Vec<f32>,
	/// H(unit) and H(y_k), bits (Miller–Madow).
	pub unit_entropy: Vec<f32>,
	pub label_entropy: Vec<f32>,
}

/// The discretised rows the measures read.
struct Discrete
{
	units: Vec<DiscreteColumn>,
	labels: Vec<DiscreteColumn>,
}

impl DependenceTables
{
	pub fn measure(records: &TraceRecords, spec: &DependenceSpec) -> Result<Self, String>
	{
		records.validate()?;
		spec.validate(records.n_feats)?;
		let d = discretise(records, spec);
		let (u, k) = (d.units.len(), d.labels.len());
		let h_unit: Vec<f64> = d.units.par_iter().map(|c| joint_entropy(&[c])).collect();
		let h_label: Vec<f64> = d.labels.par_iter().map(|c| joint_entropy(&[c])).collect();
		let label_mi = label_relevance(&d, &h_unit, &h_label);
		let pairs = pair_entropies(&d, u, k);
		Ok(Self {
			n_units: u,
			n_banks: k,
			nmi: (0..u * u).map(|i| nmi_at(&h_unit, &pairs, u, i)).collect(),
			spearman: spearman(records, spec)?,
			synergy: (0..k * u * u).map(|i| synergy_at(&h_label, &label_mi, &pairs, u, i)).collect(),
			joint_mi: (0..k * u * u).map(|i| joint_mi_at(&h_label, &pairs, u, i) as f32).collect(),
			label_mi: label_mi.iter().map(|&v| v as f32).collect(),
			unit_entropy: h_unit.iter().map(|&v| v as f32).collect(),
			label_entropy: h_label.iter().map(|&v| v as f32).collect(),
		})
	}
}

fn discretise(records: &TraceRecords, spec: &DependenceSpec) -> Discrete
{
	let units = spec
		.units
		.par_iter()
		.map(|feats| {
			let cols: Vec<Vec<f32>> = feats.iter().map(|&f| records.feature(f)).collect();
			let cuts: Vec<Vec<f32>> = feats.iter().map(|&f| spec.cuts[f].clone()).collect();
			DiscreteColumn::thermometer(&cols, &cuts)
		})
		.collect();
	let labels = (0..records.n_banks).into_par_iter().map(|k| DiscreteColumn::quantile(&records.label(k), spec.label_bins)).collect();
	Discrete { units, labels }
}

/// I(a; y_k) per (bank, unit), bits.
fn label_relevance(d: &Discrete, h_unit: &[f64], h_label: &[f64]) -> Vec<f64>
{
	let u = d.units.len();
	(0..d.labels.len() * u)
		.into_par_iter()
		.map(|i| h_unit[i % u] + h_label[i / u] - joint_entropy(&[&d.units[i % u], &d.labels[i / u]]))
		.collect()
}

/// Per unordered pair a < b: H(a, b) and, per bank, H(a, b, y_k).
struct PairEntropies
{
	h_ab: Vec<f64>,
	h_aby: Vec<Vec<f64>>,
}

fn pair_entropies(d: &Discrete, u: usize, k: usize) -> PairEntropies
{
	let rows: Vec<(f64, Vec<f64>)> = (0..u * u)
		.into_par_iter()
		.map(|i| {
			let (a, b) = (i / u, i % u);
			if a >= b
			{
				return (0.0, vec![0.0; k]);
			}
			let pair = [&d.units[a], &d.units[b]];
			let triple = (0..k).map(|y| joint_entropy(&[pair[0], pair[1], &d.labels[y]])).collect();
			(joint_entropy(&pair), triple)
		})
		.collect();
	let (h_ab, h_aby) = rows.into_iter().unzip();
	PairEntropies { h_ab, h_aby }
}

/// The upper-triangle index of an unordered pair (a != b).
fn upper(u: usize, a: usize, b: usize) -> usize
{
	a.min(b) * u + a.max(b)
}

fn nmi_at(h_unit: &[f64], pairs: &PairEntropies, u: usize, i: usize) -> f32
{
	let (a, b) = (i / u, i % u);
	if a == b
	{
		return 1.0;
	}
	let denom = (h_unit[a] * h_unit[b]).sqrt();
	if denom <= 1e-12
	{
		return 0.0;
	}
	let mi = h_unit[a] + h_unit[b] - pairs.h_ab[upper(u, a, b)];
	(mi / denom).clamp(0.0, 1.0) as f32
}

/// I(a, b; y_k) = H(a, b) + H(y_k) - H(a, b, y_k); 0 on the diagonal.
fn joint_mi_at(h_label: &[f64], pairs: &PairEntropies, u: usize, i: usize) -> f64
{
	let (k, a, b) = (i / (u * u), (i / u) % u, i % u);
	if a == b
	{
		return 0.0;
	}
	let p = upper(u, a, b);
	pairs.h_ab[p] + h_label[k] - pairs.h_aby[p][k]
}

fn synergy_at(h_label: &[f64], label_mi: &[f64], pairs: &PairEntropies, u: usize, i: usize) -> f32
{
	let (k, a, b) = (i / (u * u), (i / u) % u, i % u);
	if a == b
	{
		return 0.0;
	}
	(joint_mi_at(h_label, pairs, u, i) - label_mi[k * u + a] - label_mi[k * u + b]) as f32
}

/// |Spearman| between the units' first features (diagnostic).
fn spearman(records: &TraceRecords, spec: &DependenceSpec) -> Result<Vec<f32>, String>
{
	let firsts: Vec<usize> = spec.units.iter().map(|f| f[0]).collect();
	let u = firsts.len();
	let values: Vec<f32> = (0..records.n_rows).flat_map(|r| firsts.iter().map(move |&f| records.values[r * records.n_feats + f])).collect();
	feature_trace_dependence(&values, records.n_rows, u)
}
