//! Per-cluster neuron caps (flow param `max_neurons_per_cluster`, 29/11/2026):
//! cluster c is bounded by `caps[c]` instead of the one global `max_neurons`.
//! (Bit-identity with the caps unset is neighbor_search_golden.rs, whose digests
//! predate this knob; `caps_equal_to_the_global_cap_change_nothing` pins the
//! capped path against the uncapped one.)

use super::golden::{fake_eval, ga_config, Genome};
use super::*;
use crate::crossover_bits::CrossoverBits;

const TIB: usize = 128;
const MIN_NEURONS: usize = 5;
const CAP_SETS: [[usize; 2]; 2] = [[500, 250], [250, 500]];

/// Two-cluster genome, every neuron `bits` wide, random connections.
fn genome(neurons: [usize; 2], bits: usize, fit: f64, rng: &mut StdRng) -> Genome
{
	let total: usize = neurons.iter().sum();
	let conns = (0..total * bits).map(|_| rng.gen_range(0..TIB as i64)).collect();
	(vec![bits; total], neurons.to_vec(), conns, fit)
}

/// 8 parents inside `caps`, several sitting ON a cap or on the floor; widths
/// 6 / 8 so the blend rules have something to blend.
fn population(caps: [usize; 2]) -> Vec<Genome>
{
	let mut rng = StdRng::seed_from_u64(29);
	(0..8)
		.map(|i| {
			let at = |cap: usize| match i % 4
			{
				0 => cap,
				1 => cap - cap / 10,
				2 => cap / 2,
				_ => MIN_NEURONS + i,
			};
			genome([at(caps[0]), at(caps[1])], 6 + 2 * (i % 2), 1.0 + i as f64 * 0.1, &mut rng)
		})
		.collect()
}

fn capped_config(pop: &[Genome], phase: PhaseType, ratios: (f64, f64, f64), caps: Option<Vec<usize>>) -> GAConfig
{
	let mut cfg = ga_config(pop, phase, TIB, ratios);
	(cfg.min_neurons, cfg.max_neurons, cfg.neurons_mutation_rate) = (MIN_NEURONS, 500, 1.0);
	cfg.max_neurons_per_cluster = caps;
	cfg
}

fn mutation_config(caps: Option<Vec<usize>>, total: Option<usize>) -> MutationConfig
{
	MutationConfig {
		num_clusters: 2,
		mutable_clusters: None,
		min_bits: 4,
		max_bits: 34,
		min_neurons: MIN_NEURONS,
		max_neurons: 500,
		bits_mutation_rate: 0.1,
		neurons_mutation_rate: 1.0,
		total_input_bits: TIB,
		phase_type: PhaseType::Neurons,
		max_neurons_total: total,
		max_neurons_per_cluster: caps,
		max_bit_delta: 0,
		receptive_fields: None,
		connection_prior: None,
	}
}

fn assert_layout(bits: &[usize], neurons: &[usize], conns: &[i64])
{
	assert_eq!(bits.len(), neurons.iter().sum::<usize>(), "bits vs neuron counts");
	assert_eq!(conns.len(), bits.iter().sum::<usize>(), "conns vs bits");
}

fn assert_within(neurons: &[usize], caps: &[usize], what: &str)
{
	for (c, (&n, &cap)) in neurons.iter().zip(caps).enumerate()
	{
		assert!(n <= cap, "{what}: cluster {c} has {n} neurons > cap {cap} ({neurons:?})");
		assert!(n >= MIN_NEURONS, "{what}: cluster {c} has {n} neurons < min {MIN_NEURONS}");
	}
}

/// Every (cluster-swap, pool-shuffle) mix x width rule x dedupe the GA can run.
fn crossover_modes() -> Vec<(&'static str, (f64, f64, f64), CrossoverBits, bool)>
{
	let mut out = Vec::new();
	for (name, ratios) in [("uniform", (0.0, 0.0, 0.85)), ("pool_shuffle", (0.0, 1.0, 0.85)), ("cluster", (1.0, 0.0, 0.0))]
	{
		for xb in [CrossoverBits::Inherit, CrossoverBits::BlendNeuron, CrossoverBits::BlendCluster]
		{
			for dedupe in [false, true]
			{
				out.push((name, ratios, xb, dedupe));
			}
		}
	}
	out
}

fn offspring(pop: &[Genome], cfg: &GAConfig, seed: u64) -> Vec<CandidateResult>
{
	search_offspring(pop, 16, 48, 0.0, cfg, &fake_eval, seed, None, None, None, true, None).candidates
}

#[test]
fn mutation_walk_never_leaves_the_cluster_caps()
{
	for caps in CAP_SETS
	{
		let cfg = mutation_config(Some(caps.to_vec()), None);
		let mut clamped = [false; 2];
		for seed in 0..20u64
		{
			let mut rng = StdRng::seed_from_u64(seed);
			// Start ON the caps: every upward step is a clamp.
			let start = genome(caps, 6, 1.0, &mut rng);
			let (mut b, mut n, mut c) = (start.0, start.1, start.2);
			for step in 0..60
			{
				(b, n, c) = mutate_genome(&b, &n, &c, &cfg, &mut rng);
				assert_layout(&b, &n, &c);
				assert_within(&n, &caps, "mutation");
				(0..2).for_each(|k| clamped[k] |= step == 0 && n[k] == caps[k]);
			}
		}
		assert!(clamped.iter().all(|&t| t), "no first step was held at its cap ({caps:?})");
	}
}

#[test]
fn mutation_walk_holds_the_global_floor_under_caps()
{
	let caps = [500usize, 250];
	let cfg = mutation_config(Some(caps.to_vec()), None);
	for seed in 0..20u64
	{
		let mut rng = StdRng::seed_from_u64(1000 + seed);
		let start = genome([MIN_NEURONS, MIN_NEURONS + 1], 6, 1.0, &mut rng);
		let (mut b, mut n, mut c) = (start.0, start.1, start.2);
		for _ in 0..80
		{
			(b, n, c) = mutate_genome(&b, &n, &c, &cfg, &mut rng);
			assert_within(&n, &caps, "floor walk");
		}
	}
}

#[test]
fn every_crossover_mode_keeps_offspring_inside_the_cluster_caps()
{
	for caps in CAP_SETS
	{
		let pop = population(caps);
		for (name, ratios, xb, dedupe) in crossover_modes()
		{
			for phase in [PhaseType::Neurons, PhaseType::Joint]
			{
				let mut cfg = capped_config(&pop, phase, ratios, Some(caps.to_vec()));
				(cfg.crossover_bits, cfg.dedupe_neurons, cfg.crossover_rate) = (xb, dedupe, 0.9);
				for seed in 0..6u64
				{
					let kids = offspring(&pop, &cfg, seed);
					assert!(!kids.is_empty());
					for k in &kids
					{
						assert_layout(&k.bits_per_neuron, &k.neurons_per_cluster, &k.connections);
						assert_within(&k.neurons_per_cluster, &caps, name);
					}
				}
			}
		}
	}
}

#[test]
fn offspring_of_over_cap_parents_are_cut_to_the_caps()
{
	// A resumed / hand-seeded population above the caps: crossover hands the
	// parents' counts on, so only the mutate_genome fit keeps the children legal.
	let caps = [500usize, 250];
	let pop = population([500, 500]);
	assert!(pop.iter().any(|g| g.1[1] > caps[1]), "fixture must start over the cap");
	for (name, ratios, xb, dedupe) in crossover_modes()
	{
		let mut cfg = capped_config(&pop, PhaseType::Neurons, ratios, Some(caps.to_vec()));
		(cfg.crossover_bits, cfg.dedupe_neurons, cfg.neurons_mutation_rate) = (xb, dedupe, 0.0);
		for seed in 0..4u64
		{
			for k in &offspring(&pop, &cfg, seed)
			{
				assert_layout(&k.bits_per_neuron, &k.neurons_per_cluster, &k.connections);
				assert_within(&k.neurons_per_cluster, &caps, name);
			}
		}
	}
}

#[test]
fn total_budget_applies_on_top_of_the_cluster_caps()
{
	for caps in CAP_SETS
	{
		let pop = population(caps);
		let total = 600;
		for (name, ratios, xb, dedupe) in crossover_modes()
		{
			let mut cfg = capped_config(&pop, PhaseType::Neurons, ratios, Some(caps.to_vec()));
			(cfg.crossover_bits, cfg.dedupe_neurons, cfg.max_neurons_total) = (xb, dedupe, Some(total));
			let kids = offspring(&pop, &cfg, 3);
			assert!(kids.iter().any(|k| k.neurons_per_cluster.iter().sum::<usize>() == total), "{name}: budget never bound");
			for k in &kids
			{
				assert_within(&k.neurons_per_cluster, &caps, name);
				assert!(k.neurons_per_cluster.iter().sum::<usize>() <= total, "{name}: {:?} > {total}", k.neurons_per_cluster);
			}
		}
	}
}

#[test]
fn caps_equal_to_the_global_cap_change_nothing()
{
	// caps = [max_neurons; K] is the global rule spelled per cluster: the capped
	// path must give the same offspring, draw for draw, as the caps unset.
	let pop = population([500, 500]);
	for (name, ratios, xb, dedupe) in crossover_modes()
	{
		for total in [None, Some(700)]
		{
			let mut off = capped_config(&pop, PhaseType::Neurons, ratios, None);
			(off.crossover_bits, off.dedupe_neurons, off.max_neurons_total) = (xb, dedupe, total);
			let on = GAConfig { max_neurons_per_cluster: Some(vec![500, 500]), ..off.clone() };
			for seed in 0..4u64
			{
				let (a, b) = (offspring(&pop, &off, seed), offspring(&pop, &on, seed));
				assert_eq!(a.len(), b.len(), "{name}");
				for (x, y) in a.iter().zip(&b)
				{
					assert_eq!(x.neurons_per_cluster, y.neurons_per_cluster, "{name} seed {seed}");
					assert_eq!(x.bits_per_neuron, y.bits_per_neuron, "{name} seed {seed}");
					assert_eq!(x.connections, y.connections, "{name} seed {seed}");
				}
			}
		}
	}
}

#[test]
fn asymmetric_caps_bind_only_their_own_cluster()
{
	// One step from [250, 250] under [500, 250] vs [250, 500], over many seeds:
	// the small cap follows the cluster it was given to; the other may grow.
	for caps in CAP_SETS
	{
		let cfg = mutation_config(Some(caps.to_vec()), None);
		let mut peak = [0usize; 2];
		for seed in 0..200u64
		{
			let mut rng = StdRng::seed_from_u64(seed);
			let start = genome([250, 250], 6, 1.0, &mut rng);
			let (_, n, _) = mutate_genome(&start.0, &start.1, &start.2, &cfg, &mut rng);
			(0..2).for_each(|k| peak[k] = peak[k].max(n[k]));
		}
		let (small, large) = if caps[0] < caps[1] { (0, 1) } else { (1, 0) };
		assert_eq!(peak[small], 250, "the capped cluster stops exactly at its cap");
		assert!(peak[large] > 250, "the other cluster is free to pass 250 (peak {})", peak[large]);
	}
}
