//! WNN-11 P1b: the specialist spill policies and the configurable width floor.

use super::tests::{assert_invariants, block_corr, blocks_of, map, neurons, project_rng, scrambled_genome, spec, CountingDraw, UNITS};
use super::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn with_policy(policy: SpillPolicy) -> FeatureSpecialisation
{
	FeatureSpecialisation::new(map(), block_corr(), SpecialisationSpec { spill_policy: policy, ..spec() }).unwrap()
}

fn specialist(fs: &FeatureSpecialisation, seed: u64) -> Vec<i64>
{
	SpecialistSampler::new(fs).fresh_with_role(NeuronRole::Specialist, &AllowedUnits::all(UNITS), &mut CounterDraw::new(seed, 0, 0, 0, 0))
}

/// FNV-1a over 300 drawn neurons (role + connections) and one projected scrambled genome.
fn digest(fs: &FeatureSpecialisation) -> u64
{
	let mut h: u64 = 0xcbf2_9ce4_8422_2325;
	let mut mix = |v: i64| h = (h ^ v as u64).wrapping_mul(0x0000_0100_0000_01b3);
	let mut rng = StdRng::seed_from_u64(21);
	for _ in 0..300
	{
		let (role, slots) = SpecialistSampler::new(fs).fresh_neuron(&AllowedUnits::all(UNITS), &mut RngDraw::new(&mut rng)).unwrap();
		mix(role as i64);
		slots.iter().for_each(|&b| mix(b));
	}
	let (widths, conns) = scrambled_genome(22, 200);
	project_rng(fs, &widths, &conns, &[AllowedUnits::all(UNITS)], 23).connections.iter().for_each(|&b| mix(b));
	h
}

/// The default is Spill, and Spill draws exactly what the P1 sampler drew (pin computed on the
/// P1 commit ecb04435 with the same test body).
#[test]
fn spill_is_the_default_and_bit_identical_to_p1()
{
	assert_eq!(SpillPolicy::default(), SpillPolicy::Spill);
	assert_eq!(digest(&with_policy(SpillPolicy::Spill)), P1_DIGEST);
}

const P1_DIGEST: u64 = 6_553_916_787_448_026_075;

#[test]
fn deepen_first_keeps_every_invariant()
{
	let fs = with_policy(SpillPolicy::DeepenFirst);
	let all = AllowedUnits::all(UNITS);
	let mut rng = StdRng::seed_from_u64(24);
	for _ in 0..500
	{
		let (_, slots) = SpecialistSampler::new(&fs).fresh_neuron(&all, &mut RngDraw::new(&mut rng)).unwrap();
		assert_invariants(&fs, &slots, &all);
	}
	let (widths, conns) = scrambled_genome(25, 300);
	let once = project_rng(&fs, &widths, &conns, std::slice::from_ref(&all), 26);
	neurons(&once.widths, &once.connections).iter().for_each(|s| assert_invariants(&fs, s, &all));
	let mut draw = CountingDraw::new(27);
	let twice = QuantaProjection::new(&fs).project(&once.widths, &once.connections, &[all], &mut draw).unwrap();
	assert_eq!(twice.connections, once.connections, "idempotent");
	assert_eq!(draw.calls, 0, "a satisfied genome draws nothing");
}

/// 4-unit blocks: block 1/2 quanta (4 x 2 b) cannot reach 24 b, so Spill leaves the block
/// (P1 test), while DeepenFirst deepens the held block (40 levels) and stays coherent.
#[test]
fn deepen_first_stays_in_its_correlated_block()
{
	let (deep, spill) = (with_policy(SpillPolicy::DeepenFirst), with_policy(SpillPolicy::Spill));
	let mut spilled = 0;
	for seed in 0..200
	{
		let slots = specialist(&deep, seed);
		assert_eq!(blocks_of(&deep, &slots, 4).len(), 1, "seed {seed}: DeepenFirst left its block");
		assert_eq!(deep.derive_role(&NeuronHolding::parse(deep.map(), &slots).unwrap()), Some(NeuronRole::Specialist));
		spilled += (blocks_of(&spill, &specialist(&spill, seed), 4).len() > 1) as usize;
	}
	assert!(spilled > 100, "Spill leaves the small blocks ({spilled}/200)");
}

/// Deepening adds whole held levels only: no unit beyond its allowed ladder, and every unit of
/// the block is at or above its quantum (the deepened ones above).
#[test]
fn deepen_first_deepens_held_units_only()
{
	let fs = with_policy(SpillPolicy::DeepenFirst);
	for seed in 0..100
	{
		let h = NeuronHolding::parse(fs.map(), &specialist(&fs, seed)).unwrap();
		let units = h.units(fs.map());
		assert!(units.iter().all(|&(u, c)| c <= fs.map().allowed_levels(u) && c >= fs.map().quantum(u)));
		assert!(units.iter().any(|&(u, c)| c > fs.map().quantum(u)) || h.width() == units.iter().map(|&(u, _)| fs.map().quantum(u)).sum::<usize>());
	}
}

#[test]
fn deepen_first_is_deterministic()
{
	let fs = with_policy(SpillPolicy::DeepenFirst);
	assert_eq!(digest(&fs), digest(&fs));
	assert_eq!(specialist(&fs, 3), specialist(&fs, 3));
	assert_ne!(specialist(&fs, 3), specialist(&fs, 4));
}

/// Roles are drawn at 0.7 either way; the REALISED (derived) share is what moves: Spill turns most
/// small-block specialists into derived generalists, DeepenFirst keeps them coherent.
#[test]
fn realised_specialist_share_by_policy()
{
	let share = |policy| {
		let fs = with_policy(policy);
		let mut rng = StdRng::seed_from_u64(28);
		let (mut widths, mut conns) = (Vec::new(), Vec::new());
		for _ in 0..600
		{
			let (_, s) = SpecialistSampler::new(&fs).fresh_neuron(&AllowedUnits::all(UNITS), &mut RngDraw::new(&mut rng)).unwrap();
			widths.push(s.len());
			conns.extend(s);
		}
		fs.realised_specialist_share(&widths, &conns).unwrap()
	};
	let (deep, spill) = (share(SpillPolicy::DeepenFirst), share(SpillPolicy::Spill));
	assert!((0.62..0.78).contains(&deep), "DeepenFirst realises the drawn 0.7: {deep}");
	assert!(spill < deep - 0.2, "Spill dilutes the share: {spill} vs {deep}");
}

/// The 12-bit-minimum variant: the floor is its own knob under the same 32-bit cap.
#[test]
fn min_width_twelve_is_expressible()
{
	for policy in [SpillPolicy::Spill, SpillPolicy::DeepenFirst]
	{
		let fs = FeatureSpecialisation::new(map(), block_corr(), SpecialisationSpec { min_bits: 12, spill_policy: policy, ..spec() }).unwrap();
		let all = AllowedUnits::all(UNITS);
		let mut rng = StdRng::seed_from_u64(29);
		let mut narrow = 0;
		for _ in 0..400
		{
			let (_, slots) = SpecialistSampler::new(&fs).fresh_neuron(&all, &mut RngDraw::new(&mut rng)).unwrap();
			let h = NeuronHolding::parse(fs.map(), &slots).unwrap();
			assert!((12..=32).contains(&slots.len()) && fs.satisfied(&slots, &h, &all), "{policy:?}: width {}", slots.len());
			narrow += (slots.len() < 24) as usize;
		}
		assert!(narrow > 300, "{policy:?}: a 12-bit floor must yield neurons below 24 b ({narrow}/400)");
	}
	let inverted = SpecialisationSpec { min_bits: 33, ..spec() };
	assert!(FeatureSpecialisation::new(map(), block_corr(), inverted).is_err(), "min above the cap");
}
