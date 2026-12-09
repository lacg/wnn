//! WNN-11 flight-dynamics review rules: merged ladders, level masks, sign mirrors, co-occur groups.

use super::tests::{assert_invariants, block_corr, neurons, project_rng, scrambled_genome, spec, CountingDraw, INPUT_BITS, LEVELS, UNITS};
use super::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

/// The base map plus: unit 8 may only use its outer levels {0, 9}; units 6 and 7 are sign-symmetric
/// around level 5 (quanta 2 and 4); units 10 and 11 must co-occur.
fn rich_fsn() -> FeatureSpecialisation
{
	let unit_bits = (0..UNITS).map(|u| (0..LEVELS).map(|l| (u * LEVELS + l) as i64).collect()).collect();
	let quanta = vec![5, 5, 5, 5, 2, 2, 2, 4, 2, 2, 2, 2];
	let masks = (0..UNITS).map(|u| (u == 8).then(|| vec![0, 9])).collect();
	let mirrors = (0..UNITS).map(|u| (u == 6 || u == 7).then_some(5)).collect();
	let m = FeatureMap::new(unit_bits, quanta, None, INPUT_BITS).unwrap().with_level_masks(masks).unwrap().with_mirror_centres(mirrors).unwrap();
	let m = m.with_co_groups(vec![vec![10, 11]]).unwrap();
	FeatureSpecialisation::new(m, block_corr(), spec()).unwrap()
}

fn held_levels(fs: &FeatureSpecialisation, slots: &[i64], unit: usize) -> Vec<usize>
{
	let mut l = NeuronHolding::parse(fs.map(), slots).unwrap().held_levels(fs.map(), unit);
	l.sort_unstable();
	l
}

/// Every rule, explicitly (assert_invariants checks them through `satisfied` too).
fn assert_rich_rules(fs: &FeatureSpecialisation, slots: &[i64])
{
	assert_invariants(fs, slots, &AllowedUnits::all(UNITS));
	let l8 = held_levels(fs, slots, 8);
	assert!(l8.iter().all(|&l| l == 0 || l == 9), "unit 8 outer levels only: {l8:?}");
	for u in [6, 7]
	{
		let l = held_levels(fs, slots, u);
		assert!(l.is_empty() || (l.contains(&4) && l.contains(&5)), "unit {u} holds {l:?} without its sign pair");
	}
	assert_eq!(held_levels(fs, slots, 10).is_empty(), held_levels(fs, slots, 11).is_empty(), "10 and 11 must co-occur");
}

#[test]
fn rich_rules_hold_for_fresh_neurons()
{
	let fs = rich_fsn();
	let all = AllowedUnits::all(UNITS);
	let mut rng = StdRng::seed_from_u64(21);
	let mut seen = [0usize; UNITS];
	for _ in 0..600
	{
		let (_, slots) = SpecialistSampler::new(&fs).fresh_neuron(&all, &mut RngDraw::new(&mut rng)).unwrap();
		assert_rich_rules(&fs, &slots);
		NeuronHolding::parse(fs.map(), &slots).unwrap().units(fs.map()).iter().for_each(|&(u, _)| seen[u] += 1);
	}
	assert!([6, 7, 8, 10].iter().all(|&u| seen[u] > 0), "every ruled unit is exercised: {seen:?}");
}

#[test]
fn rich_rules_hold_after_projection_and_stay_idempotent()
{
	let fs = rich_fsn();
	let all = AllowedUnits::all(UNITS);
	let (widths, conns) = scrambled_genome(22, 300);
	let once = project_rng(&fs, &widths, &conns, std::slice::from_ref(&all), 23);
	neurons(&once.widths, &once.connections).iter().for_each(|s| assert_rich_rules(&fs, s));
	let mut draw = CountingDraw::new(24);
	let twice = QuantaProjection::new(&fs).project(&once.widths, &once.connections, &[all], &mut draw).unwrap();
	assert_eq!((twice.connections, draw.calls), (once.connections, 0), "idempotent under the rich rules");
}

fn pick(fs: &FeatureSpecialisation, u: usize, k: usize, seed: u64) -> Vec<usize>
{
	let mut h = NeuronHolding::default();
	SpecialistSampler::new(fs).take_levels(&mut h, u, k, &mut CounterDraw::new(seed, 0, 0, 0, 0));
	held_levels(fs, h.bits(), u)
}

#[test]
fn sign_symmetric_quanta_mirror_around_zero()
{
	let fs = rich_fsn();
	for seed in 0..50
	{
		assert_eq!(pick(&fs, 6, 2, seed), vec![4, 5], "q=2 on a mirrored unit = the sign pair");
		let l = pick(&fs, 7, 4, seed);
		assert!(l.contains(&4) && l.contains(&5) && l.iter().all(|&x| l.contains(&(9 - x))), "q=4 mirrored: {l:?}");
	}
}

#[test]
fn projection_repairs_the_sign_pair_and_drops_masked_levels()
{
	let fs = rich_fsn();
	let all = AllowedUnits::all(UNITS);
	// units 0..3 at their quantum (20 b) + unit 6 at levels 0, 9 (no sign pair) + unit 8 at level 4 (masked).
	let mut slots: Vec<i64> = (0..4).flat_map(|u| (0..5).map(move |l| (u * LEVELS + 2 * l) as i64)).collect();
	slots.extend([60, 69, 84]);
	let out = QuantaProjection::new(&fs).project_neuron(&slots, &all, &mut CounterDraw::new(1, 0, 0, 0, 0)).unwrap();
	assert_rich_rules(&fs, &out);
	assert_eq!(&out[..22], &slots[..22], "survivors keep their order");
	assert_eq!(held_levels(&fs, &out, 6)[..], [0, 4, 5, 9], "sign pair topped up");
}

#[test]
fn co_occur_partner_counts_as_coherent_for_the_role()
{
	let fs = rich_fsn();
	let pair = NeuronHolding::parse(fs.map(), &[100, 101, 110, 111]).unwrap();
	let no_corr = FeatureSpecialisation::new(fs.map().clone(), CorrelationTable::zeros(UNITS), spec()).unwrap();
	assert_eq!(no_corr.derive_role(&pair), Some(NeuronRole::Specialist), "the group is coherent without C");
}

#[test]
fn merged_ladder_from_two_blocks_is_one_unit()
{
	// One feature = outer twin negative cuts (bits 100..104), source (0..9), outer positive (105..109).
	let ladder: Vec<i64> = (100..105).chain(0..10).chain(105..110).collect();
	let m = FeatureMap::new(vec![ladder.clone(), (10..40).collect()], vec![8, 2], None, INPUT_BITS).unwrap();
	assert!(ladder.iter().all(|&b| m.unit_of(b) == Some(0)));
	assert_eq!((m.level_of(100), m.level_of(0), m.level_of(109)), (0, 5, 19), "threshold order across blocks");
	let spec = SpecialisationSpec { min_bits: 8, max_bits: 16, ..spec() };
	let fs = FeatureSpecialisation::new(m, CorrelationTable::zeros(2), spec).unwrap();
	let only = AllowedUnits::family(2, &[0], 0).unwrap();
	let slots = SpecialistSampler::new(&fs).fresh_with_role(NeuronRole::Specialist, &only, &mut CounterDraw::new(4, 0, 0, 0, 0));
	assert_eq!(slots.len(), 8);
	assert!(slots.iter().any(|&b| b >= 100) && slots.iter().any(|&b| b < 10), "a stratified quantum spans both blocks: {slots:?}");
	let r = fs.reachable_bits(&[8], &slots).unwrap();
	assert!((r[0] - 9f64.log2()).abs() < 1e-12, "8 bits on one merged ladder reach 9 patterns, not a product");
}

#[test]
fn bad_rules_are_refused()
{
	let base = || FeatureMap::new(vec![(0..10).collect(), (10..20).collect(), (20..30).collect()], vec![3, 2, 2], None, INPUT_BITS).unwrap();
	assert!(base().with_level_masks(vec![Some(vec![0, 9]), None, None]).is_err(), "quantum 3 > 2 allowed levels");
	assert!(base().with_level_masks(vec![None, Some(vec![10]), None]).is_err(), "mask level outside the ladder");
	let masked = base().with_level_masks(vec![None, Some(vec![0, 9]), None]).unwrap();
	assert!(masked.with_mirror_centres(vec![None, Some(5), None]).is_err(), "sign pair masked out");
	assert!(FeatureMap::new(vec![(0..10).collect()], vec![1], None, INPUT_BITS).unwrap().with_mirror_centres(vec![Some(5)]).is_err(), "q=1 cannot hold the sign pair");
	assert!(base().with_mirror_centres(vec![Some(0), None, None]).is_err(), "centre 0 has no negative side");
	assert!(base().with_co_groups(vec![vec![0, 1], vec![1, 2]]).is_err(), "overlapping groups");
	assert!(base().with_co_groups(vec![vec![0]]).is_err(), "singleton group");
	let grouped = base().with_co_groups(vec![vec![0, 1, 2]]).unwrap();
	let tight = SpecialisationSpec { min_bits: 6, max_bits: 8, ..spec() };
	assert!(FeatureSpecialisation::new(grouped, CorrelationTable::zeros(3), tight).is_err(), "group step 7 > 8 - 6 + 1");
}
