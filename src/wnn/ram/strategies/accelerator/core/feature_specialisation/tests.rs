//! WNN-11 P1 unit tests: the sampler and the quanta projection.

use super::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub(super) const UNITS: usize = 12;
pub(super) const LEVELS: usize = 10;
/// Encoded input width for the test maps (every test bit is below it; the merged-ladder test uses 100..110).
pub(super) const INPUT_BITS: usize = 128;
const MIN: u16 = 24;
const CAP: u16 = 32;

/// Wraps a stream draw and counts every `below` call (the zero-draw proofs).
pub(super) struct CountingDraw
{
	rng: StdRng,
	pub(super) calls: usize,
}

impl CountingDraw
{
	pub(super) fn new(seed: u64) -> Self
	{
		Self { rng: StdRng::seed_from_u64(seed), calls: 0 }
	}
}

impl Draw for CountingDraw
{
	fn below(&mut self, n: usize) -> usize
	{
		self.calls += 1;
		RngDraw::new(&mut self.rng).below(n)
	}
}

/// 12 thermometer units of 10 levels; units 0-3 have quantum 5 (the "magnified" block), the rest 2.
pub(super) fn map() -> FeatureMap
{
	let unit_bits = (0..UNITS).map(|u| (0..LEVELS).map(|l| (u * LEVELS + l) as i64).collect()).collect();
	let quanta = (0..UNITS).map(|u| if u < 4 { 5 } else { 2 }).collect();
	FeatureMap::new(unit_bits, quanta, None, INPUT_BITS).unwrap()
}

/// Three blocks of four units: 0.9 inside a block, 0.05 across.
pub(super) fn block_corr() -> CorrelationTable
{
	let v = (0..UNITS * UNITS).map(|i| if (i / UNITS) / 4 == (i % UNITS) / 4 { 0.9 } else { 0.05 }).collect();
	CorrelationTable::new(UNITS, v).unwrap()
}

pub(super) fn spec() -> SpecialisationSpec
{
	SpecialisationSpec {
		min_bits: MIN,
		max_bits: CAP,
		specialist_fraction: 0.7,
		corr_floor: 0.3,
		level_spread: LevelSpread::Stratified,
		spill_policy: SpillPolicy::Spill,
	}
}

pub(super) fn fsn(corr: CorrelationTable) -> FeatureSpecialisation
{
	FeatureSpecialisation::new(map(), corr, spec()).unwrap()
}

/// Arbitrary operator output: random widths 0..40, random mapped bits, repeats and -1 pads.
pub(super) fn scrambled_genome(seed: u64, neurons: usize) -> (Vec<usize>, Vec<i64>)
{
	let mut rng = StdRng::seed_from_u64(seed);
	let widths: Vec<usize> = (0..neurons).map(|_| rng.gen_range(0..40)).collect();
	let total = (UNITS * LEVELS) as i64;
	let conns = widths.iter().flat_map(|&w| (0..w).map(|_| if rng.gen_bool(0.05) { -1 } else { rng.gen_range(0..total) }).collect::<Vec<_>>()).collect();
	(widths, conns)
}

pub(super) fn neurons<'a>(widths: &'a [usize], conns: &'a [i64]) -> Vec<&'a [i64]>
{
	let mut start = 0;
	widths.iter().map(|&w| {
		let s = &conns[start..start + w];
		start += w;
		s
	}).collect()
}

/// Every invariant the projection promises, on one neuron.
pub(super) fn assert_invariants(fs: &FeatureSpecialisation, slots: &[i64], allowed: &AllowedUnits)
{
	let h = NeuronHolding::parse(fs.map(), slots).unwrap();
	assert_eq!(h.bits(), slots, "canonical: no pads, no repeats");
	assert!((MIN as usize..=CAP as usize).contains(&slots.len()), "width {} outside [{MIN}, {CAP}]", slots.len());
	for (u, c) in h.units(fs.map())
	{
		assert!(c >= fs.map().quantum(u), "unit {u} holds {c} < quantum {}", fs.map().quantum(u));
	}
	assert!(h.cross_bits(fs.map(), allowed) <= allowed.cross_budget_bits(), "cross budget exceeded");
	assert!(fs.satisfied(slots, &h, allowed));
}

pub(super) fn project_rng(fs: &FeatureSpecialisation, widths: &[usize], conns: &[i64], allowed: &[AllowedUnits], seed: u64) -> ProjectedGenome
{
	let mut rng = StdRng::seed_from_u64(seed);
	QuantaProjection::new(fs).project(widths, conns, allowed, &mut RngDraw::new(&mut rng)).unwrap()
}

#[test]
fn fresh_neurons_hold_quanta_and_width_bounds()
{
	let fs = fsn(block_corr());
	let all = AllowedUnits::all(UNITS);
	let mut rng = StdRng::seed_from_u64(1);
	for _ in 0..500
	{
		let (_, slots) = SpecialistSampler::new(&fs).fresh_neuron(&all, &mut RngDraw::new(&mut rng)).unwrap();
		assert_invariants(&fs, &slots, &all);
	}
}

#[test]
fn projection_restores_every_invariant()
{
	let fs = fsn(block_corr());
	let all = [AllowedUnits::all(UNITS)];
	let (widths, conns) = scrambled_genome(2, 300);
	let out = project_rng(&fs, &widths, &conns, &all, 3);
	assert_eq!(out.widths.len(), widths.len());
	for slots in neurons(&out.widths, &out.connections)
	{
		assert_invariants(&fs, slots, &all[0]);
	}
	assert!(!out.changed.is_empty(), "a scrambled genome must need repair");
}

#[test]
fn projection_is_idempotent_and_a_second_pass_draws_nothing()
{
	let fs = fsn(block_corr());
	let all = [AllowedUnits::all(UNITS)];
	let (widths, conns) = scrambled_genome(4, 300);
	let once = project_rng(&fs, &widths, &conns, &all, 5);
	let mut draw = CountingDraw::new(6);
	let twice = QuantaProjection::new(&fs).project(&once.widths, &once.connections, &all, &mut draw).unwrap();
	assert_eq!((twice.widths, twice.connections), (once.widths, once.connections));
	assert!(twice.changed.is_empty());
	assert_eq!(draw.calls, 0, "a satisfied genome must not draw");
}

#[test]
fn quanta_kept_where_the_cap_allows_and_dropped_where_not()
{
	let fs = fsn(block_corr());
	let all = AllowedUnits::all(UNITS);
	// 30 bits of unit 4..6 at quantum (2 each = 6 b) + 24 b of unit 0..2 (8 each), then 1 bit of
	// unit 3 (quantum 5): 30 + 4 > 32, so unit 3 cannot be topped up and is dropped.
	let mut slots: Vec<i64> = (0..3).flat_map(|u| (0..8).map(move |l| (u * LEVELS + l) as i64)).collect();
	slots.extend((4..7).flat_map(|u| (0..2).map(move |l| (u * LEVELS + l) as i64)));
	slots.push(3 * LEVELS as i64);
	let mut rng = StdRng::seed_from_u64(7);
	let out = QuantaProjection::new(&fs).project_neuron(&slots, &all, &mut RngDraw::new(&mut rng)).unwrap();
	assert_eq!(out, slots[..30].to_vec(), "under-quantum unit dropped, survivors keep their order");
	// The same stray bit on a narrow neuron is topped up to the quantum instead.
	let narrow: Vec<i64> = (4..11).flat_map(|u| [(u * LEVELS) as i64, (u * LEVELS + 1) as i64]).chain([30]).collect();
	let out = QuantaProjection::new(&fs).project_neuron(&narrow, &all, &mut RngDraw::new(&mut rng)).unwrap();
	assert_invariants(&fs, &out, &all);
	assert!(NeuronHolding::parse(fs.map(), &out).unwrap().count(fs.map(), 3) >= 5, "unit 3 topped up to its quantum");
}

#[test]
fn receptive_field_budget_is_respected()
{
	let fs = fsn(block_corr());
	let family = AllowedUnits::family(UNITS, &[0, 1, 2, 3, 4, 5], 4).unwrap();
	let mut rng = StdRng::seed_from_u64(8);
	for _ in 0..300
	{
		let (role, slots) = SpecialistSampler::new(&fs).fresh_neuron(&family, &mut RngDraw::new(&mut rng)).unwrap();
		assert_invariants(&fs, &slots, &family);
		if role == NeuronRole::Specialist
		{
			assert_eq!(NeuronHolding::parse(fs.map(), &slots).unwrap().cross_bits(fs.map(), &family), 0, "specialists stay home");
		}
	}
	let (widths, conns) = scrambled_genome(9, 200);
	let out = project_rng(&fs, &widths, &conns, std::slice::from_ref(&family), 10);
	neurons(&out.widths, &out.connections).iter().for_each(|s| assert_invariants(&fs, s, &family));
}

#[test]
fn determinism_under_a_fixed_seed()
{
	let fs = fsn(block_corr());
	let all = [AllowedUnits::all(UNITS)];
	let (widths, conns) = scrambled_genome(11, 100);
	assert_eq!(project_rng(&fs, &widths, &conns, &all, 12), project_rng(&fs, &widths, &conns, &all, 12));
	assert_ne!(project_rng(&fs, &widths, &conns, &all, 12).connections, project_rng(&fs, &widths, &conns, &all, 13).connections);
}

/// Counter draws are order-free: neuron n projected alone equals neuron n inside the genome.
#[test]
fn counter_draw_is_order_free()
{
	let fs = fsn(block_corr());
	let all = [AllowedUnits::all(UNITS)];
	let (widths, conns) = scrambled_genome(14, 60);
	let whole = QuantaProjection::new(&fs).project(&widths, &conns, &all, &mut CounterDraw::new(99, 3, 7, 1, 0x5000)).unwrap();
	let expect = neurons(&whole.widths, &whole.connections);
	for (n, slots) in neurons(&widths, &conns).iter().enumerate().rev()
	{
		let mut draw = CounterDraw::new(99, 3, 7, 1, 0x5000);
		draw.seek_neuron(n);
		let alone = QuantaProjection::new(&fs).project_neuron(slots, &all[0], &mut draw).unwrap();
		assert_eq!(alone.as_slice(), expect[n], "neuron {n}");
	}
}

#[test]
fn generalists_ignore_correlation()
{
	let (a, b) = (fsn(block_corr()), fsn(CorrelationTable::zeros(UNITS)));
	let all = AllowedUnits::all(UNITS);
	for seed in 0..50
	{
		let draw_a = &mut CounterDraw::new(seed, 0, 0, 0, 0);
		let draw_b = &mut CounterDraw::new(seed, 0, 0, 0, 0);
		let na = SpecialistSampler::new(&a).fresh_with_role(NeuronRole::Generalist, &all, draw_a);
		let nb = SpecialistSampler::new(&b).fresh_with_role(NeuronRole::Generalist, &all, draw_b);
		assert_eq!(na, nb, "seed {seed}: a generalist must not read C");
	}
}

/// Two blocks of six units, every quantum 4: each block holds exactly 24 b of quanta, so a
/// specialist can reach min_bits without leaving its block.
fn two_block_fsn() -> FeatureSpecialisation
{
	let unit_bits = (0..UNITS).map(|u| (0..LEVELS).map(|l| (u * LEVELS + l) as i64).collect()).collect();
	let m = FeatureMap::new(unit_bits, vec![4; UNITS], None, INPUT_BITS).unwrap();
	let v = (0..UNITS * UNITS).map(|i| if (i / UNITS) / 6 == (i % UNITS) / 6 { 0.9 } else { 0.05 }).collect();
	FeatureSpecialisation::new(m, CorrelationTable::new(UNITS, v).unwrap(), spec()).unwrap()
}

pub(super) fn blocks_of(fs: &FeatureSpecialisation, slots: &[i64], block: usize) -> std::collections::BTreeSet<usize>
{
	NeuronHolding::parse(fs.map(), slots).unwrap().units(fs.map()).iter().map(|&(u, _)| u / block).collect()
}

#[test]
fn specialists_grow_inside_their_correlated_block()
{
	let fs = two_block_fsn();
	let all = AllowedUnits::all(UNITS);
	for seed in 0..200
	{
		let slots = SpecialistSampler::new(&fs).fresh_with_role(NeuronRole::Specialist, &all, &mut CounterDraw::new(seed, 0, 0, 0, 0));
		assert_eq!(blocks_of(&fs, &slots, 6).len(), 1, "seed {seed}: specialist left its block");
		assert_eq!(fs.derive_role(&NeuronHolding::parse(fs.map(), &slots).unwrap()), Some(NeuronRole::Specialist));
	}
}

/// The design's floor rule: when the correlated units cannot reach min_bits, a specialist takes
/// the best available unit below the floor, and its DERIVED role is then generalist (reported).
#[test]
fn specialist_spills_to_best_available_when_its_block_is_too_small()
{
	let fs = fsn(block_corr());
	let all = AllowedUnits::all(UNITS);
	for seed in 0..100
	{
		let slots = SpecialistSampler::new(&fs).fresh_with_role(NeuronRole::Specialist, &all, &mut CounterDraw::new(seed, 0, 0, 0, 0));
		assert_invariants(&fs, &slots, &all);
		assert!(blocks_of(&fs, &slots, 4).len() > 1, "seed {seed}: 4-unit blocks hold < 24 b of quanta");
	}
}

#[test]
fn empty_correlation_table_degenerates_to_the_weight_prior()
{
	let fs = fsn(CorrelationTable::zeros(UNITS));
	let all = AllowedUnits::all(UNITS);
	let mut rng = StdRng::seed_from_u64(15);
	let mut multi_unit = 0;
	for _ in 0..300
	{
		let slots = SpecialistSampler::new(&fs).fresh_with_role(NeuronRole::Specialist, &all, &mut RngDraw::new(&mut rng));
		assert_invariants(&fs, &slots, &all);
		let h = NeuronHolding::parse(fs.map(), &slots).unwrap();
		multi_unit += (h.units(fs.map()).len() > 1) as usize;
		let expect = if h.units(fs.map()).len() > 1 { NeuronRole::Generalist } else { NeuronRole::Specialist };
		assert_eq!(fs.derive_role(&h), Some(expect), "no correlation: only a one-unit neuron is coherent");
	}
	assert!(multi_unit > 250, "24 b from 10-level units needs several units");
}

#[test]
fn role_draw_matches_the_specialist_fraction()
{
	let fs = fsn(block_corr());
	let n = 4000.0;
	let hits = (0..4000u64).filter(|&i| SpecialistSampler::new(&fs).draw_role(&mut CounterDraw::new(5, 0, 0, 0, i)) == NeuronRole::Specialist).count();
	let sd = (n * 0.7 * 0.3_f64).sqrt();
	assert!((hits as f64 - 0.7 * n).abs() < 4.0 * sd, "{hits} specialists of {n}");
}

#[test]
fn realised_share_is_reported_from_the_derived_role()
{
	let fs = two_block_fsn();
	let all = AllowedUnits::all(UNITS);
	let mut rng = StdRng::seed_from_u64(16);
	let (mut widths, mut conns) = (Vec::new(), Vec::new());
	for _ in 0..400
	{
		let (_, s) = SpecialistSampler::new(&fs).fresh_neuron(&all, &mut RngDraw::new(&mut rng)).unwrap();
		widths.push(s.len());
		conns.extend(s);
	}
	let share = fs.realised_specialist_share(&widths, &conns).unwrap();
	assert!((0.6..0.8).contains(&share), "realised share {share}: drawn 0.7, generalists rarely coherent");
}

#[test]
fn stratified_quantum_is_evenly_spaced()
{
	let fs = fsn(block_corr());
	let all = AllowedUnits::family(UNITS, &[0, 1, 2, 3], 0).unwrap();
	let slots = SpecialistSampler::new(&fs).fresh_with_role(NeuronRole::Specialist, &all, &mut CounterDraw::new(3, 0, 0, 0, 0));
	let anchor: Vec<i64> = slots[..5].to_vec();
	let levels: Vec<i64> = anchor.iter().map(|b| b % LEVELS as i64).collect();
	assert!(levels.windows(2).all(|w| w[1] - w[0] == 2), "5 of 10 levels at stride 2: {levels:?}");
}

#[test]
fn reachable_bits_and_cooccurrence_are_exact()
{
	let m = map();
	let fs = fsn(block_corr());
	// neuron 0: units 0 (6 b) and 1 (6 b); neuron 1: units 0 (5 b) and 4 (2 b), plus a pad.
	let n0: Vec<i64> = (0..6).chain(10..16).collect();
	let n1: Vec<i64> = [-1].into_iter().chain(0..5).chain(40..42).collect();
	let (widths, conns) = (vec![n0.len(), n1.len()], [n0, n1].concat());
	let r = fs.reachable_bits(&widths, &conns).unwrap();
	assert!((r[0] - 2.0 * 7f64.log2()).abs() < 1e-12 && (r[1] - (6f64.log2() + 3f64.log2())).abs() < 1e-12);
	let lift = feature_cooccurrence(&m, &widths, &conns).unwrap();
	assert_eq!(lift[1], 2.0 * 1.0 / (2.0 * 1.0), "units 0,1: N=2, n01=1, n0=2, n1=1");
	assert_eq!(lift[4 * UNITS + 1], 0.0, "units 4,1 never together");
	assert_eq!(lift[0], 0.0, "diagonal unused");
}

#[test]
fn flag_off_is_never_reached()
{
	let (widths, conns) = scrambled_genome(17, 50);
	let mut draw = CountingDraw::new(18);
	let out = project_genome(None, &widths, &conns, &[AllowedUnits::all(UNITS)], &mut draw).unwrap();
	assert!(out.is_none(), "off returns no genome: the caller keeps its own");
	assert_eq!(draw.calls, 0, "off must not draw");
	let fs = fsn(block_corr());
	let on = project_genome(Some(&fs), &widths, &conns, &[AllowedUnits::all(UNITS)], &mut draw).unwrap();
	assert!(on.is_some() && draw.calls > 0, "on reaches the projection");
}

#[test]
fn bad_configurations_are_refused()
{
	let bits = || vec![vec![0i64, 1, 2], vec![3, 4]];
	assert!(FeatureMap::new(bits(), vec![0, 1], None, INPUT_BITS).is_err(), "quantum 0");
	assert!(FeatureMap::new(bits(), vec![4, 1], None, INPUT_BITS).is_err(), "quantum > unit");
	assert!(FeatureMap::new(vec![vec![0, 1], vec![1, 2]], vec![1, 1], None, INPUT_BITS).is_err(), "shared bit");
	assert!(FeatureMap::new(vec![vec![-1, 1]], vec![1], None, INPUT_BITS).is_err(), "negative bit");
	assert!(FeatureMap::new(bits(), vec![1, 1], None, 5).is_ok(), "bits 0..4 fit a 5-bit input");
	assert!(FeatureMap::new(bits(), vec![1, 1], None, 4).is_err(), "bit 4 is outside a 4-bit input");
	assert!(FeatureMap::new(vec![vec![0, 1, 2], vec![1 << 36]], vec![1, 1], None, INPUT_BITS).is_err(), "huge bit: error, not a 512 GB allocation");
	assert!(FeatureMap::new(vec![vec![i64::MAX]], vec![1], None, INPUT_BITS).is_err(), "i64::MAX: error, not a capacity-overflow panic");
	assert!(FeatureMap::new(bits(), vec![1, 1], Some(vec![1.0, -1.0]), INPUT_BITS).is_err(), "negative weight");
	assert!(CorrelationTable::new(2, vec![0.0; 3]).is_err());
	assert!(CorrelationTable::new(1, vec![1.5]).is_err());
	assert!(FeatureSpecialisation::new(map(), CorrelationTable::zeros(3), spec()).is_err(), "table size");
	let tight = SpecialisationSpec { min_bits: 30, ..spec() };
	assert!(FeatureSpecialisation::new(map(), block_corr(), tight).is_err(), "30 + 5 - 1 > 32");
	let wide = SpecialisationSpec { max_bits: 65, ..spec() };
	assert!(FeatureSpecialisation::new(map(), block_corr(), wide).is_err(), "above the raw-address regime");
	let fs = fsn(block_corr());
	let small = AllowedUnits::family(UNITS, &[4, 5], 8).unwrap();
	assert!(fs.check_allowed(&small).is_err(), "20 home bits < min 24");
	assert!(QuantaProjection::new(&fs).project(&[3], &[0, 1, 999], &[AllowedUnits::all(UNITS)], &mut CountingDraw::new(0)).is_err(), "unmapped bit");
}
