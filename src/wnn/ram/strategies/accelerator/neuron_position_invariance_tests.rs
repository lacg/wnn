//! IDS-85 (30/11/2026): is a neuron's training position-invariant?
//!
//! Abstain-gates side finding 1 (docs/ids_abstain_gates.md): on the E7591
//! genome, reversing cluster 0 changed the per-position cells of 194/493
//! neurons and a 100+100 subset changed 87/200, while retraining the SAME
//! genome was bit-exact. E7591 has only 98 DISTINCT neurons per cluster (217 of
//! 250 cluster-0 neurons are copies). The IDS-50 sampling key is the neuron's
//! identity PLUS its occurrence ordinal among identical copies
//! (`SampleKeyBuilder::key`), so the k-th copy in genome order trains on mask
//! k. Reordering or subsetting copies moves masks between them: per POSITION
//! cells change, but the multiset of trained neurons, and therefore the
//! fitness, does not. Distinct neurons are fully position-invariant.
//!
//! Production shape of the cut-E unswr genomes: binary IDS as TWO clusters,
//! 80-bit (wide-address) neurons, rate 0.25, BINARY + min-share vote θ = 0.02
//! (and QUAD_WEIGHTED), through the production entry
//! `export_neuron_outputs_ids_cached` (Metal marker trainer when present).
//! Low-entropy rows shared by all partitions so val rows HIT trained cells
//! (with all-miss reads every comparison passes vacuously).

use crate::ids_cache::{export_neuron_outputs_ids_cached, IDSCache};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};
use ram_core::packed_bits::PackedBits;
use ram_core::vote_share::VoteShare;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

const TIB: usize = 1104;
const BITS: usize = 80;
const N0: usize = 24;
const N1: usize = 21;
const RATE: f32 = 0.25;

fn split(n: usize, protos: &[Vec<bool>], rng: &mut SmallRng) -> (PackedBits, Vec<i64>)
{
	let mut bools = Vec::with_capacity(n * TIB);
	let mut labels = Vec::with_capacity(n);
	for _ in 0..n
	{
		let p = rng.gen_range(0..protos.len());
		bools.extend(protos[p].iter().map(|&b| b ^ rng.gen_bool(0.001)));
		labels.push((p % 8 == 0) as i64 ^ rng.gen_bool(0.05) as i64);
	}
	(PackedBits::from_bool_slice(&bools, TIB), labels)
}

fn cache(mode: u8, vote: Option<VoteShare>) -> IDSCache
{
	let mut rng = SmallRng::seed_from_u64(0x1D5_85);
	let protos: Vec<Vec<bool>> = (0..400).map(|_| (0..TIB).map(|_| rng.gen_bool(0.5)).collect()).collect();
	let (train, eval, val) = (split(3_000, &protos, &mut rng), split(500, &protos, &mut rng), split(1_000, &protos, &mut rng));
	let mut cache = IDSCache::new(
		train.0, train.1, eval.0, eval.1, Some(val.0), Some(val.1), 2, TIB, 5, 1, 11, false, false, false, 1.0,
	);
	cache.memory_mode = mode;
	cache.write_vote = vote;
	cache
}

fn vote() -> Option<VoteShare>
{
	Some(VoteShare::from_theta(0.02).unwrap())
}

/// The base genome's neurons (cluster-major). `copies`: like E7591, neuron i
/// is distinct neuron `7i mod D` of its cluster (D = 40% of the cluster), so
/// copies are interleaved; else every neuron is distinct.
fn base_neurons(copies: bool) -> Vec<Vec<i64>>
{
	let mut rng = SmallRng::seed_from_u64(0xE7591);
	let distinct: Vec<Vec<i64>> = (0..N0 + N1).map(|_| (0..BITS).map(|_| rng.gen_range(0..TIB) as i64).collect()).collect();
	if !copies
	{
		return distinct;
	}
	let pick = |local: usize, n: usize, base: usize| base + (local * 7) % (n * 2 / 5);
	(0..N0).map(|i| distinct[pick(i, N0, 0)].clone()).chain((0..N1).map(|i| distinct[pick(i, N1, N0)].clone())).collect()
}

struct Trained
{
	sel: Vec<usize>,
	rows: usize,
	cells: Vec<u8>,
	scores: Vec<f64>,
}

impl Trained
{
	fn cell(&self, row: usize, pos: usize) -> u8
	{
		self.cells[row * self.sel.len() + pos]
	}
}

/// Train the genome of base neurons `sel` (cluster sizes `npc`); val cells + scores.
fn train(c: &IDSCache, copies: bool, sel: &[usize], npc: [usize; 2]) -> Trained
{
	let base = base_neurons(copies);
	let conns: Vec<i64> = sel.iter().flat_map(|&i| base[i].clone()).collect();
	let out = export_neuron_outputs_ids_cached(c, &vec![BITS; sel.len()], &npc, &conns, 0.5, RATE, 0, "val", None, false)
		.expect("export");
	Trained { sel: sel.to_vec(), rows: out.num_rows, cells: out.cells, scores: out.scores }
}

/// Position -> (cluster, connections, k-th occurrence of that neuron): the
/// copy's identity in genome order, which is exactly what keys its mask.
fn copy_ids(t: &Trained, copies: bool) -> Vec<(bool, Vec<i64>, usize)>
{
	let base = base_neurons(copies);
	let mut seen: std::collections::HashMap<(bool, Vec<i64>), usize> = Default::default();
	t.sel
		.iter()
		.map(|&n| {
			let id = (n < N0, base[n].clone());
			let k = seen.entry(id.clone()).or_insert(0);
			*k += 1;
			(id.0, id.1, *k - 1)
		})
		.collect()
}

/// Positions of `other` whose cells differ from the reference neuron they are
/// matched to: by BASE INDEX (the probe's mapping) or, `by_copy`, by
/// (identity, occurrence ordinal). Returns (differing, read fraction).
fn diff(reference: &Trained, other: &Trained, copies: bool, by_copy: bool) -> (usize, f64)
{
	let ref_ids = copy_ids(reference, copies);
	let oth_ids = copy_ids(other, copies);
	let (mut differing, mut reads) = (0usize, 0usize);
	for (pos, &n) in other.sel.iter().enumerate()
	{
		let ref_pos = if by_copy
		{
			ref_ids.iter().position(|id| *id == oth_ids[pos]).expect("copy in reference")
		}
		else
		{
			reference.sel.iter().position(|&m| m == n).unwrap()
		};
		let d = (0..other.rows).filter(|&r| reference.cell(r, ref_pos) != other.cell(r, pos)).count();
		differing += (d > 0) as usize;
		reads += d;
	}
	(differing, reads as f64 / (other.rows * other.sel.len()) as f64)
}

fn all() -> Vec<usize>
{
	(0..N0 + N1).collect()
}

fn reversed_cluster0() -> Vec<usize>
{
	(0..N0).rev().chain(N0..N0 + N1).collect()
}

/// A seeded random subset of each cluster (12 + 10), kept in genome order.
fn subset() -> (Vec<usize>, [usize; 2])
{
	let mut rng = SmallRng::seed_from_u64(1);
	let mut pick = |range: std::ops::Range<usize>, k: usize| {
		let mut v: Vec<usize> = range.collect();
		v.shuffle(&mut rng);
		let mut s = v[..k].to_vec();
		s.sort();
		s
	};
	([pick(0..N0, 12), pick(N0..N0 + N1, 10)].concat(), [12, 10])
}

fn naive(mode: u8, vote: Option<VoteShare>, copies: bool, what: &str)
{
	let c = cache(mode, vote);
	let reference = train(&c, copies, &all(), [N0, N1]);
	let again = train(&c, copies, &all(), [N0, N1]);
	assert_eq!(diff(&reference, &again, copies, false).0, 0, "{what}: same genome twice differs");
	let perm = diff(&reference, &train(&c, copies, &reversed_cluster0(), [N0, N1]), copies, false);
	let (s, npc) = subset();
	let sub = diff(&reference, &train(&c, copies, &s, npc), copies, false);
	eprintln!(
		"[IDS-85] {what}: reversed cluster 0 -> {}/{} neurons differ ({:.2}% reads); subset -> {}/{} ({:.2}% reads)",
		perm.0, N0 + N1, 100.0 * perm.1, sub.0, s.len(), 100.0 * sub.1,
	);
	assert_eq!(perm.0, 0, "{what}: reversing cluster 0 changed {} neurons (by base index)", perm.0);
	assert_eq!(sub.0, 0, "{what}: training a subset changed {} neurons (by base index)", sub.0);
}

/// THE PROBE'S COMPARISON on a duplicate-heavy genome: per base-index cells.
/// Expected to fail (masks follow occurrence order among copies), kept
/// `#[ignore]` as the documented reproduction of side finding 1.
#[test]
#[ignore = "reproduction of abstain-gates side finding 1: copies swap masks by design (IDS-50 ordinal)"]
fn probe_mapping_with_copies_binary_vote()
{
	naive(BINARY, vote(), true, "copies, BINARY vote θ=.02");
}

/// Distinct neurons: per base-index cells are invariant (the IDS-50 claim).
#[test]
fn distinct_neurons_are_position_invariant()
{
	naive(BINARY, vote(), false, "distinct, BINARY vote θ=.02");
	naive(QUAD_WEIGHTED, None, false, "distinct, QUAD_WEIGHTED");
}

/// Copies matched by (identity, occurrence ordinal) train identically under
/// any reorder or subset: the k-th copy always draws mask k.
#[test]
fn copies_match_by_occurrence_ordinal()
{
	for (mode, v, what) in [(BINARY, vote(), "BINARY vote"), (QUAD_WEIGHTED, None, "QUAD_WEIGHTED")]
	{
		let c = cache(mode, v);
		let reference = train(&c, true, &all(), [N0, N1]);
		let perm = train(&c, true, &reversed_cluster0(), [N0, N1]);
		let (s, npc) = subset();
		let sub = train(&c, true, &s, npc);
		assert_eq!(diff(&reference, &perm, true, true).0, 0, "{what}: reversed, by copy ordinal");
		assert_eq!(diff(&reference, &sub, true, true).0, 0, "{what}: subset, by copy ordinal");
	}
}

/// Fitness is a function of the neuron MULTISET: reversing a duplicate-heavy
/// cluster leaves every row's cluster scores bit-identical.
#[test]
fn scores_are_permutation_invariant_with_copies()
{
	for (mode, v, what) in [(BINARY, vote(), "BINARY vote"), (QUAD_WEIGHTED, None, "QUAD_WEIGHTED")]
	{
		let c = cache(mode, v);
		let reference = train(&c, true, &all(), [N0, N1]);
		let perm = train(&c, true, &reversed_cluster0(), [N0, N1]);
		let bits = |t: &Trained| t.scores.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
		assert_eq!(bits(&reference), bits(&perm), "{what}: cluster scores moved under a within-cluster permutation");
	}
}
