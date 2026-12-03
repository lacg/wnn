//! Mixed-width genomes with a neuron WIDER than 64 bits (30/11/2026).
//!
//! A cluster whose neurons have different widths is one ConfigGroup at the
//! cluster's MAX width; each narrower neuron is prefix-padded with -1 slots
//! (`reorganize_connections_for_gpu`). Training names an address from the
//! neuron's OWN tuple (`per_neuron_bits[n]`, unpadded); the scorers name it
//! from the padded tuple at `group.bits`. Up to 64 bits the two agree (pads are
//! leading zeros of the same integer). Above 64 bits the name is a hash seeded
//! with the width, so an 80b neuron scored inside a 160b group (or a 48b neuron
//! inside a 100b group) looked up a name it was never trained on: every read
//! missed and the narrow neurons read the miss cell.
//!
//! Invariant pinned here: with no row sampling (rate 1.0) a neuron's memory
//! depends only on its own tuple and the data, and a single cluster's score is
//! the mean of its neurons' cell weights, so the score of a genome mixing two
//! parts equals the neuron-weighted mean of the two parts scored alone — on the
//! production threshold path (`evaluate_at_thresholds_ids_cached`), for every
//! eval, train and val row.

use crate::ids_cache::{evaluate_at_thresholds_ids_cached, IDSCache};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};
use ram_core::packed_bits::PackedBits;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const TIB: usize = 200;
/// Connections draw from the first inputs, where the label signal lives.
const SIGNAL_INPUTS: usize = 40;

struct Split
{
	rows: PackedBits,
	labels: Vec<i64>,
}

fn split(n: usize, rng: &mut SmallRng) -> Split
{
	let mut bools = Vec::with_capacity(n * TIB);
	let mut labels = Vec::with_capacity(n);
	for _ in 0..n
	{
		// Low-entropy rows (mostly 0) so wide tuples still repeat across rows
		// and trained cells are actually hit at scoring time.
		let row: Vec<bool> = (0..TIB).map(|i| i < SIGNAL_INPUTS && rng.gen_bool(0.08)).collect();
		let signal = row[0] || row[7];
		labels.push(if rng.gen_bool(0.9) { signal } else { rng.gen_bool(0.3) } as i64);
		bools.extend(row);
	}
	Split { rows: PackedBits::from_bool_slice(&bools, TIB), labels }
}

fn cache(mode: u8, vote_theta: Option<f64>) -> IDSCache
{
	let mut rng = SmallRng::seed_from_u64(0x3D_A1DE);
	let (train, eval, val) = (split(3000, &mut rng), split(800, &mut rng), split(600, &mut rng));
	let mut cache = IDSCache::new(
		train.rows, train.labels, eval.rows, eval.labels, Some(val.rows), Some(val.labels), 2, TIB, 5, 1, 11, false,
		true, false, 1.0,
	);
	cache.memory_mode = mode;
	cache.write_vote = vote_theta.map(|t| ram_core::vote_share::VoteShare::from_theta(t).expect("theta"));
	cache
}

/// One single-cluster genome: `parts` = [(neurons, width)], random wiring.
fn genome(parts: &[(usize, usize)], seed: u64) -> (Vec<usize>, Vec<usize>, Vec<i64>)
{
	let mut rng = SmallRng::seed_from_u64(seed);
	let bits: Vec<usize> = parts.iter().flat_map(|&(n, w)| std::iter::repeat(w).take(n)).collect();
	let conns = bits.iter().flat_map(|&b| (0..b).map(|_| rng.gen_range(0..SIGNAL_INPUTS as i64)).collect::<Vec<_>>()).collect();
	(bits.clone(), vec![bits.len()], conns)
}

/// The neurons of part `which` only, wiring preserved.
fn part(g: &(Vec<usize>, Vec<usize>, Vec<i64>), parts: &[(usize, usize)], which: usize) -> (Vec<usize>, Vec<usize>, Vec<i64>)
{
	let (mut bits, mut conns, mut pos, mut n) = (Vec::new(), Vec::new(), 0usize, 0usize);
	for (pi, &(count, _)) in parts.iter().enumerate()
	{
		for _ in 0..count
		{
			let b = g.0[n];
			if pi == which
			{
				bits.push(b);
				conns.extend_from_slice(&g.2[pos..pos + b]);
			}
			pos += b;
			n += 1;
		}
	}
	(bits.clone(), vec![bits.len()], conns)
}

/// (eval, train, val) scores on the production threshold path.
fn scores(cache: &IDSCache, g: &(Vec<usize>, Vec<usize>, Vec<i64>)) -> [Vec<f64>; 3]
{
	let (e, t, v, _m, _fp) = evaluate_at_thresholds_ids_cached(cache, &g.0, &g.1, &g.2, &[0.5], 0.5, 1.0, 7);
	[e, t, v.expect("val")]
}

fn mean(xs: &[f64]) -> f64
{
	xs.iter().sum::<f64>() / xs.len() as f64
}

/// Mixed score == neuron-weighted mean of the parts, row by row.
fn assert_mixed_is_weighted_mean(cache: &IDSCache, parts: &[(usize, usize)], what: &str)
{
	let g = genome(parts, 0xC0FFEE ^ parts[1].1 as u64);
	let mixed = scores(cache, &g);
	let alone: Vec<[Vec<f64>; 3]> = (0..parts.len()).map(|p| scores(cache, &part(&g, parts, p))).collect();
	let total: usize = parts.iter().map(|p| p.0).sum();
	for (s, set) in ["eval", "train", "val"].iter().enumerate()
	{
		// Every part must carry signal on its own, or the identity is vacuous.
		for (p, a) in alone.iter().enumerate()
		{
			assert!(mean(&a[s]) > 0.01, "{what} {set}: part {p} {:?} reads ~nothing alone (mean {})", parts[p], mean(&a[s]));
		}
		for ex in 0..mixed[s].len()
		{
			let want: f64 = parts.iter().zip(&alone).map(|(&(n, _), a)| n as f64 * a[s][ex]).sum::<f64>() / total as f64;
			assert!(
				(mixed[s][ex] - want).abs() < 1e-5,
				"{what} {set} ex={ex}: mixed {parts:?} = {} but parts alone combine to {want} (parts: {:?})",
				mixed[s][ex],
				alone.iter().map(|a| a[s][ex]).collect::<Vec<_>>(),
			);
		}
	}
}

/// The 4th mix is IDS-89's T ladder grafted into an 80-bit host (32/48/64-bit neurons next to 80).
const WIDE_MIXES: [&[(usize, usize)]; 4] =
	[&[(6, 80), (6, 160)], &[(6, 48), (6, 100)], &[(4, 16), (4, 70), (4, 130)], &[(3, 32), (3, 48), (3, 64), (6, 80)]];
/// Control: every width <= 64 (scored correctly before the fix too).
const NARROW_MIX: &[(usize, usize)] = &[(6, 32), (6, 48)];

#[test]
fn mixed_width_wide_scores_like_its_parts_quad()
{
	let cache = cache(QUAD_WEIGHTED, None);
	assert_mixed_is_weighted_mean(&cache, NARROW_MIX, "QUAD narrow control");
	for parts in WIDE_MIXES
	{
		assert_mixed_is_weighted_mean(&cache, parts, "QUAD");
	}
}

#[test]
fn mixed_width_wide_scores_like_its_parts_binary_vote()
{
	let cache = cache(BINARY, Some(0.02));
	assert_mixed_is_weighted_mean(&cache, NARROW_MIX, "BINARY vote narrow control");
	for parts in WIDE_MIXES
	{
		assert_mixed_is_weighted_mean(&cache, parts, "BINARY vote");
	}
}

#[test]
fn mixed_width_wide_scores_like_its_parts_binary_lattice()
{
	let cache = cache(BINARY, None);
	assert_mixed_is_weighted_mean(&cache, NARROW_MIX, "BINARY lattice narrow control");
	for parts in WIDE_MIXES
	{
		assert_mixed_is_weighted_mean(&cache, parts, "BINARY lattice");
	}
}
