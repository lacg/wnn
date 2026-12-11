//! ConnectionPrior: draws follow the weights (chi-square), exclusion is exact,
//! determinism by seed, and the off path is the original uniform stream.

use super::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

/// Chi-square critical value, df = 19, p = 0.001.
const CHI2_DF19_P001: f64 = 43.82;

fn skewed(n: usize) -> Vec<f64>
{
	(0..n).map(|i| 1.0 + (i * i) as f64).collect()
}

fn chi_square(counts: &[usize], expected_p: &[f64], n: usize) -> f64
{
	counts.iter().zip(expected_p).map(|(&c, &p)| {
		let e = p * n as f64;
		(c as f64 - e).powi(2) / e
	}).sum()
}

fn normalised(w: &[f64]) -> Vec<f64>
{
	let s: f64 = w.iter().sum();
	w.iter().map(|x| x / s).collect()
}

#[test]
fn single_draws_follow_the_weights()
{
	let w = skewed(20);
	let prior = ConnectionPrior::new(w.clone()).unwrap();
	let mut rng = StdRng::seed_from_u64(97);
	let n = 400_000;
	let mut counts = vec![0usize; 20];
	for _ in 0..n
	{
		counts[prior.draw(&mut rng) as usize] += 1;
	}
	let chi = chi_square(&counts, &normalised(&w), n);
	assert!(chi < CHI2_DF19_P001, "chi2 = {chi:.2} >= {CHI2_DF19_P001}");
}

#[test]
fn excluding_draws_follow_the_conditional_weights()
{
	let w = skewed(24);
	let prior = ConnectionPrior::new(w.clone()).unwrap();
	let exclude = [23i64, 22, 21, 0];   // the three heaviest + one light
	let kept: Vec<usize> = (0..24).filter(|i| !exclude.contains(&(*i as i64))).collect();
	let kept_w: Vec<f64> = kept.iter().map(|&i| w[i]).collect();
	let mut rng = StdRng::seed_from_u64(5);
	let n = 400_000;
	let mut counts = vec![0usize; kept.len()];
	for _ in 0..n
	{
		let c = prior.draw_excluding(&exclude, &mut rng);
		counts[kept.iter().position(|&k| k as i64 == c).expect("drew an excluded bit")] += 1;
	}
	let chi = chi_square(&counts, &normalised(&kept_w), n);
	assert!(chi < CHI2_DF19_P001, "chi2 = {chi:.2} >= {CHI2_DF19_P001}");
}

#[test]
fn exact_fallback_matches_the_conditional_weights()
{
	// 99.9 % of the mass excluded: rejection almost always exhausts, so the
	// exact path carries the draws.
	let mut w = vec![1.0; 21];
	w[20] = 1e6;
	let prior = ConnectionPrior::new(w.clone()).unwrap();
	let mut rng = StdRng::seed_from_u64(11);
	let n = 100_000;
	let mut counts = vec![0usize; 20];
	for _ in 0..n
	{
		let c = prior.draw_excluding(&[20], &mut rng);
		counts[c as usize] += 1;
	}
	let chi = chi_square(&counts, &vec![0.05; 20], n);
	assert!(chi < CHI2_DF19_P001, "chi2 = {chi:.2} >= {CHI2_DF19_P001}");
}

#[test]
fn neuron_bits_are_distinct_and_first_bit_follows_the_weights()
{
	let w = skewed(20);
	let prior = ConnectionPrior::new(w.clone()).unwrap();
	let mut rng = StdRng::seed_from_u64(3);
	let n = 200_000;
	let mut counts = vec![0usize; 20];
	for _ in 0..n
	{
		let neuron = prior.draw_neuron(8, &mut rng);
		let mut sorted = neuron.clone();
		sorted.sort_unstable();
		sorted.dedup();
		assert_eq!(sorted.len(), 8, "duplicate bit in {neuron:?}");
		counts[neuron[0] as usize] += 1;
	}
	let chi = chi_square(&counts, &normalised(&w), n);
	assert!(chi < CHI2_DF19_P001, "chi2 = {chi:.2} >= {CHI2_DF19_P001}");
}

#[test]
fn zero_weight_bits_are_never_drawn()
{
	let w: Vec<f64> = (0..50).map(|i| if i % 5 == 0 { 1.0 } else { 0.0 }).collect();
	let prior = ConnectionPrior::new(w).unwrap();
	let mut rng = StdRng::seed_from_u64(1);
	for _ in 0..10_000
	{
		assert_eq!(prior.draw(&mut rng) % 5, 0);
	}
	// 10 positive bits: a 10-wide neuron uses all of them, an 11th must duplicate.
	let neuron = prior.draw_neuron(10, &mut rng);
	assert!(neuron.iter().all(|c| c % 5 == 0));
	assert_eq!(prior.draw_neuron(11, &mut rng).len(), 11);
}

#[test]
fn draws_are_deterministic_in_the_seed()
{
	let prior = ConnectionPrior::new(skewed(300)).unwrap();
	let draw = InputDraw { total_input_bits: 300, prior: Some(&prior) };
	let bits = vec![80usize; 50];
	let a = draw.connections(&bits, &mut StdRng::seed_from_u64(20421));
	let b = draw.connections(&bits, &mut StdRng::seed_from_u64(20421));
	let c = draw.connections(&bits, &mut StdRng::seed_from_u64(20422));
	assert_eq!(a, b);
	assert_ne!(a, c);
}

#[test]
fn uniform_draw_is_the_original_stream()
{
	let bits = vec![34usize, 48, 64, 80, 7];
	let ours = InputDraw::uniform(1311).connections(&bits, &mut StdRng::seed_from_u64(57));
	let original = crate::neighbor_search::generate_random_connections(&bits, 1311, &mut StdRng::seed_from_u64(57));
	assert_eq!(ours, original);
	let mut r1 = StdRng::seed_from_u64(9);
	let mut r2 = StdRng::seed_from_u64(9);
	for _ in 0..1000
	{
		assert_eq!(InputDraw::uniform(77).one(&[1, 2, 3], &mut r1), r2.gen_range(0..77i64));
	}
}

#[test]
fn bad_tables_are_refused()
{
	assert!(ConnectionPrior::new(vec![]).is_err());
	assert!(ConnectionPrior::new(vec![0.0, 0.0]).is_err());
	assert!(ConnectionPrior::new(vec![1.0, -0.1]).is_err());
	assert!(ConnectionPrior::new(vec![1.0, f64::NAN]).is_err());
}
