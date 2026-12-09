//! WNN-11 quanta-aware mutation: mutate -> project keeps every invariant, moves are real, the
//! width varies inside [min, max] under the BITS kind and only there, and counter draws are
//! order-free.

use super::tests::{assert_invariants, block_corr, neurons, project_rng, spec, INPUT_BITS, LEVELS, UNITS};
use super::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn fsn() -> FeatureSpecialisation
{
	let unit_bits = (0..UNITS).map(|u| (0..LEVELS).map(|l| (u * LEVELS + l) as i64).collect()).collect();
	let quanta = (0..UNITS).map(|u| if u < 4 { 5 } else { 2 }).collect();
	FeatureSpecialisation::new(FeatureMap::new(unit_bits, quanta, None, INPUT_BITS).unwrap(), block_corr(), spec()).unwrap()
}

/// A satisfied population: empty neurons projected to fresh ones.
fn population(fs: &FeatureSpecialisation, n: usize, seed: u64) -> ProjectedGenome
{
	project_rng(fs, &vec![0; n], &[], &[AllowedUnits::all(UNITS)], seed)
}

fn mutate(fs: &FeatureSpecialisation, g: &ProjectedGenome, kind: MutationKind, rate: f64, seed: u64) -> ProjectedGenome
{
	let mut rng = StdRng::seed_from_u64(seed);
	QuantaMutation::new(fs).mutate(&g.widths, &g.connections, &[AllowedUnits::all(UNITS)], kind, rate, &mut RngDraw::new(&mut rng)).unwrap()
}

#[test]
fn rate_zero_changes_nothing()
{
	let fs = fsn();
	let g = population(&fs, 64, 1);
	for kind in [MutationKind::Connections, MutationKind::Bits]
	{
		let m = mutate(&fs, &g, kind, 0.0, 2);
		assert_eq!((m.widths.as_slice(), m.connections.as_slice()), (g.widths.as_slice(), g.connections.as_slice()));
		assert!(m.changed.is_empty());
	}
}

#[test]
fn mutate_then_project_keeps_every_invariant()
{
	let fs = fsn();
	let all = AllowedUnits::all(UNITS);
	let g = population(&fs, 200, 3);
	for (i, kind) in [MutationKind::Connections, MutationKind::Bits].into_iter().enumerate()
	{
		let m = mutate(&fs, &g, kind, 1.0, 10 + i as u64);
		// A move with nothing to act on is a no-op (e.g. `thin` on a neuron whose units all sit at
		// their quantum, as fresh neurons do), so not every picked neuron moves.
		assert!(m.changed.len() > 120, "{kind:?}: only {} of 200 neurons moved at rate 1", m.changed.len());
		let p = project_rng(&fs, &m.widths, &m.connections, &[all.clone()], 20 + i as u64);
		neurons(&p.widths, &p.connections).iter().for_each(|s| assert_invariants(&fs, s, &all));
	}
}

#[test]
fn relevel_keeps_the_units_and_bits_kind_varies_the_width()
{
	let fs = fsn();
	let all = [AllowedUnits::all(UNITS)];
	let g = population(&fs, 300, 4);
	let units = |s: &[i64]| {
		let mut u: Vec<usize> = s.iter().map(|&b| fs.map().unit_of(b).unwrap()).collect();
		u.sort_unstable();
		u
	};
	let m = mutate(&fs, &g, MutationKind::Connections, 1.0, 5);
	let same_units = neurons(&g.widths, &g.connections).iter().zip(neurons(&m.widths, &m.connections)).filter(|(a, b)| units(a) == units(b) && a != &b).count();
	assert!(same_units > 50, "re-level moves keep the unit multiset ({same_units} of 300)");
	let b = project_rng(&fs, &mutate(&fs, &g, MutationKind::Bits, 1.0, 6).widths, &mutate(&fs, &g, MutationKind::Bits, 1.0, 6).connections, &all, 7);
	let widths: std::collections::BTreeSet<usize> = b.widths.iter().copied().collect();
	assert!(widths.len() > 2, "BITS moves must vary the width (got {widths:?})");
}

#[test]
fn counter_draw_mutation_is_order_free()
{
	let fs = fsn();
	let g = population(&fs, 40, 8);
	let all = [AllowedUnits::all(UNITS)];
	let whole = QuantaMutation::new(&fs).mutate(&g.widths, &g.connections, &all, MutationKind::Bits, 0.5, &mut CounterDraw::new(9, 1, 2, 3, 0x6000)).unwrap();
	let mut start = 0;
	let mut by_neuron: Vec<Vec<i64>> = Vec::new();
	for (n, &w) in g.widths.iter().enumerate().rev()
	{
		let off: usize = g.widths[..n].iter().sum();
		let mut d = CounterDraw::new(9, 1, 2, 3, 0x6000);
		d.seek_neuron(n);
		by_neuron.push(QuantaMutation::new(&fs).mutate_neuron(&g.connections[off..off + w], &all[0], MutationKind::Bits, 0.5, &mut d).unwrap());
		start += w;
	}
	by_neuron.reverse();
	assert_eq!(start, g.connections.len());
	assert_eq!(whole.connections, by_neuron.concat(), "neuron n's mutation depends only on its own coordinate");
}
