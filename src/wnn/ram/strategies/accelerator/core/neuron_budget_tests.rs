//! Unit tests for the whole-genome neuron budget.

use super::*;

#[test]
fn within_budget_is_unchanged()
{
	assert_eq!(budget_counts(&[200, 250], 500, 1), vec![200, 250]);
	assert_eq!(budget_counts(&[500], 500, 1), vec![500]);
}

#[test]
fn over_budget_shrinks_proportionally_to_exactly_total()
{
	let out = budget_counts(&[500, 500], 500, 1);
	assert_eq!(out, vec![250, 250]);
	let out = budget_counts(&[600, 300], 500, 1);
	assert_eq!(out.iter().sum::<usize>(), 500);
	assert_eq!(out, vec![333, 167]); // 333.3 / 166.7 → the larger remainder gets the spare
	let out = budget_counts(&[281, 219, 317, 181].map(|x| x * 2), 997, 1);
	assert_eq!(out.iter().sum::<usize>(), 997);
}

#[test]
fn floors_hold_and_excess_comes_from_the_largest()
{
	// 10 x 1000/1010 = 9.9 → floored to min 10; the excess comes off the big cluster.
	let out = budget_counts(&[1000, 10], 500, 10);
	assert_eq!(out, vec![490, 10]);
	// A cluster already below min is left alone.
	assert_eq!(budget_counts(&[1000, 3], 500, 10), vec![497, 3]);
}

#[test]
fn infeasible_budget_returns_floors()
{
	assert_eq!(budget_counts(&[100, 100, 100], 20, 10), vec![10, 10, 10]);
}

#[test]
fn fit_genome_truncates_each_cluster_from_its_end()
{
	// cluster 0: 4 neurons (widths 2,3,2,2), cluster 1: 4 neurons width 1
	let bits = vec![2, 3, 2, 2, 1, 1, 1, 1];
	let neurons = vec![4, 4];
	let conns: Vec<i64> = (0..13).collect();
	let (b, n, c) = fit_genome(&bits, &neurons, &conns, 4, 1);
	assert_eq!(n, vec![2, 2]);
	assert_eq!(b, vec![2, 3, 1, 1]);
	assert_eq!(c, vec![0, 1, 2, 3, 4, 9, 10]);
}

#[test]
fn fit_genome_without_connections()
{
	let (b, n, c) = fit_genome(&[5, 5, 5, 5], &[3, 1], &[], 2, 1);
	assert_eq!((b, n, c), (vec![5, 5], vec![1, 1], vec![]));
}

// ---- per-cluster caps (max_neurons_per_cluster, 29/11/2026) -------------------

#[test]
fn cap_counts_cut_each_cluster_to_its_own_cap()
{
	assert_eq!(cap_counts(&[600, 600], &[500, 250]), vec![500, 250]);
	assert_eq!(cap_counts(&[600, 600], &[250, 500]), vec![250, 500]);
	assert_eq!(cap_counts(&[100, 200], &[500, 250]), vec![100, 200]);
}

#[test]
#[should_panic(expected = "max_neurons_per_cluster")]
fn cap_counts_refuse_a_cap_list_of_the_wrong_length()
{
	cap_counts(&[10, 10], &[500]);
}

#[test]
fn caps_apply_before_the_total_budget_and_survive_it()
{
	// Capped to [500, 250] = 750, then 600 shared in proportion: 400 / 200.
	assert_eq!(capped_budget_counts(&[900, 900], Some(&[500, 250]), Some(600), 5), vec![400, 200]);
	// Budget first would give [300, 300] — over the second cluster's cap.
	assert_eq!(budget_counts(&[900, 900], 600, 5), vec![300, 300]);
	// Either knob alone, and neither.
	assert_eq!(capped_budget_counts(&[900, 900], Some(&[500, 250]), None, 5), vec![500, 250]);
	assert_eq!(capped_budget_counts(&[900, 900], None, Some(600), 5), vec![300, 300]);
	assert_eq!(capped_budget_counts(&[900, 900], None, None, 5), vec![900, 900]);
}

#[test]
fn capped_budget_never_exceeds_a_cap_over_many_shapes()
{
	let caps = [500usize, 250, 40];
	for a in (5..1200).step_by(97)
	{
		for b in (5..700).step_by(61)
		{
			for total in [60usize, 300, 600, 790, 5000]
			{
				let out = capped_budget_counts(&[a, b, 33], Some(&caps), Some(total), 5);
				assert!(out.iter().zip(&caps).all(|(n, cap)| n <= cap), "{out:?} over {caps:?}");
				assert!(out.iter().sum::<usize>() <= total.max(15), "{out:?} over total {total}");
			}
		}
	}
}

#[test]
fn fit_genome_capped_truncates_bits_and_connections_per_cluster()
{
	// 2 clusters x 3 neurons, bits 2: connections 0..12.
	let (bits, neurons) = (vec![2usize; 6], vec![3usize, 3]);
	let conns: Vec<i64> = (0..12).collect();
	let (b, n, c) = fit_genome_capped(&bits, &neurons, &conns, Some(&[3, 1]), None, 1);
	assert_eq!((b, n), (vec![2; 4], vec![3, 1]));
	assert_eq!(c, vec![0, 1, 2, 3, 4, 5, 6, 7]);
	let same = fit_genome_capped(&bits, &neurons, &conns, None, None, 1);
	assert_eq!(same, (bits.clone(), neurons.clone(), conns.clone()));
	let total_only = fit_genome_capped(&bits, &neurons, &conns, None, Some(4), 1);
	assert_eq!(total_only, fit_genome(&bits, &neurons, &conns, 4, 1));
}
