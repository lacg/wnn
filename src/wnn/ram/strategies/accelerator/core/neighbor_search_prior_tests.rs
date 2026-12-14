//! Connectivity prior through the GA/TS operators (flow param ids_connectivity_prior,
//! worker ABI 35). Off-mode bit-identity is GOLDEN_SEARCH / GOLDEN_OPERATORS /
//! GOLDEN_DEDUPE_OPERATORS in neighbor_search_golden.rs (connection_prior: None).
//!
//! Setup: parents wired only to bits [0, 50); the prior's support is [150, 200).
//! Every bit a child holds is either inherited (< 50) or freshly drawn, so a bit in
//! [50, 150) can only be a uniform draw (or a ±2 step) the prior should have replaced.

use super::golden::{fake_eval, ga_config, population_ids, Genome};
use super::*;
use crate::connection_prior::ConnectionPrior;
use crate::crossover_bits::CrossoverBits;
use std::sync::Arc;

const TIB: usize = 200;
const PARENT_BITS: i64 = 50;
const SUPPORT_FROM: i64 = 150;

fn prior() -> Arc<ConnectionPrior>
{
	Arc::new(ConnectionPrior::new((0..TIB).map(|i| if i as i64 >= SUPPORT_FROM { 1.0 + i as f64 } else { 0.0 }).collect()).unwrap())
}

fn low_wired_population() -> Vec<Genome>
{
	population_ids().into_iter().map(|(b, n, c, f)| (b, n, c.iter().map(|x| x % PARENT_BITS).collect(), f)).collect()
}

fn knob_variants(base: &GAConfig) -> Vec<GAConfig>
{
	let mut out = Vec::new();
	for xb in [CrossoverBits::Inherit, CrossoverBits::BlendNeuron, CrossoverBits::BlendCluster]
	{
		for (dedupe, fill) in [(false, true), (true, true)]
		{
			out.push(GAConfig { crossover_bits: xb, dedupe_neurons: dedupe, dedupe_fill: fill, bits_mutation_rate: 0.5, ..base.clone() });
		}
	}
	out
}

/// (fresh bits seen, violations): a violation is a bit outside parents ∪ support,
/// or a fresh (support) bit repeated inside one neuron.
fn audit(bits: &[usize], conns: &[i64]) -> (usize, usize)
{
	let (mut fresh, mut bad, mut start) = (0, 0, 0);
	for &w in bits
	{
		let neuron = &conns[start..start + w];
		let mut seen = std::collections::HashSet::new();
		for &c in neuron
		{
			if c >= SUPPORT_FROM
			{
				fresh += 1;
				bad += usize::from(!seen.insert(c));
			}
			else if c >= PARENT_BITS
			{
				bad += 1;
			}
		}
		start += w;
	}
	(fresh, bad)
}

#[test]
fn ga_offspring_draw_fresh_bits_from_the_prior_only()
{
	let pop = low_wired_population();
	let mut fresh_total = 0;
	for phase in [PhaseType::Neurons, PhaseType::Bits, PhaseType::Connections, PhaseType::Joint]
	{
		let base = GAConfig { connection_prior: Some(prior()), ..ga_config(&pop, phase, TIB, (0.3, 0.5, 0.5)) };
		for cfg in knob_variants(&base)
		{
			let res = search_offspring(&pop, 12, 60, 0.0, &cfg, &fake_eval, 7, None, Some(0), Some(1), true, None);
			for c in &res.candidates
			{
				let (fresh, bad) = audit(&c.bits_per_neuron, &c.connections);
				assert_eq!(bad, 0, "{phase:?} xb={:?} dedupe={}: a fresh bit escaped the prior", cfg.crossover_bits, cfg.dedupe_neurons);
				fresh_total += fresh;
			}
		}
	}
	assert!(fresh_total > 0, "the operators must draw fresh bits for this test to mean anything");
}

#[test]
fn uniform_operators_do_escape_on_the_same_setup()
{
	// The negative control: without the prior the same breeding lands bits in [50, 150).
	let pop = low_wired_population();
	let base = ga_config(&pop, PhaseType::Joint, TIB, (0.3, 0.5, 0.5));
	let cfg = GAConfig { bits_mutation_rate: 0.5, ..base };
	let res = search_offspring(&pop, 12, 60, 0.0, &cfg, &fake_eval, 7, None, Some(0), Some(1), true, None);
	let bad: usize = res.candidates.iter().map(|c| audit(&c.bits_per_neuron, &c.connections).1).sum();
	assert!(bad > 0);
}

#[test]
fn ts_neighbours_draw_fresh_bits_from_the_prior_only()
{
	let pop = low_wired_population();
	for phase in [PhaseType::Neurons, PhaseType::Bits, PhaseType::Connections, PhaseType::Joint]
	{
		let cfg = GAConfig { connection_prior: Some(prior()), bits_mutation_rate: 0.5, ..ga_config(&pop, phase, TIB, (0.0, 0.0, 0.0)) };
		let mcfg = MutationConfig {
			num_clusters: 1,
			mutable_clusters: None,
			min_bits: cfg.min_bits,
			max_bits: cfg.max_bits,
			min_neurons: 1,
			max_neurons: 500,
			bits_mutation_rate: 0.5,
			neurons_mutation_rate: 0.5,
			total_input_bits: TIB,
			phase_type: phase,
			max_neurons_total: None,
			max_neurons_per_cluster: None,
			max_bit_delta: 0,
			receptive_fields: None,
			connection_prior: Some(prior()),
		};
		let res = search_neighbors_best_n(&pop[0].0, &pop[0].1, &pop[0].2, 20, 40, 0.0, &mcfg, &fake_eval, 5, None, None, None, None);
		assert!(!res.is_empty());
		for c in &res
		{
			assert_eq!(audit(&c.bits_per_neuron, &c.connections).1, 0, "{phase:?}: TS neighbour escaped the prior");
		}
	}
}

#[test]
fn connection_mutation_resamples_with_the_same_gate()
{
	// rate 0 draws only the gate per connection and changes nothing; rate 1 re-draws all.
	let pop = low_wired_population();
	let g = &pop[0];
	let mk = |rate: f64| MutationConfig {
		num_clusters: 1,
		mutable_clusters: None,
		min_bits: 4,
		max_bits: 34,
		min_neurons: 1,
		max_neurons: 500,
		bits_mutation_rate: rate,
		neurons_mutation_rate: 0.0,
		total_input_bits: TIB,
		phase_type: PhaseType::Connections,
		max_neurons_total: None,
		max_neurons_per_cluster: None,
		max_bit_delta: 0,
		receptive_fields: None,
		connection_prior: Some(prior()),
	};
	let mut rng = StdRng::seed_from_u64(1);
	assert_eq!(mutate_genome(&g.0, &g.1, &g.2, &mk(0.0), &mut rng).2, g.2);
	let all = mutate_genome(&g.0, &g.1, &g.2, &mk(1.0), &mut rng).2;
	assert!(all.iter().all(|&c| c >= SUPPORT_FROM));
	assert_eq!(audit(&g.0, &all).1, 0, "re-drawn neurons keep distinct bits");
}
