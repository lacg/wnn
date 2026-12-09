//! feature_trace_dependence: |Spearman| on raw traces.

use super::feature_trace_dependence;

/// Columns: x, 3x+1 (monotone), -x^3 (anti-monotone), a constant, a shuffled independent column.
fn traces(n: usize) -> Vec<f32>
{
	(0..n)
		.flat_map(|r| {
			let x = r as f32 / n as f32 - 0.5;
			let independent = ((r * 7919) % n) as f32;
			[x, 3.0 * x + 1.0, -x * x * x, 2.5, independent]
		})
		.collect()
}

#[test]
fn spearman_table_ranks_monotone_pairs_at_one()
{
	let n = 997;
	let t = feature_trace_dependence(&traces(n), n, 5).unwrap();
	let at = |a: usize, b: usize| t[a * 5 + b];
	assert!((at(0, 1) - 1.0).abs() < 1e-6 && (at(0, 2) - 1.0).abs() < 1e-6, "monotone and anti-monotone = 1");
	assert_eq!(at(0, 3), 0.0, "a constant column carries no dependence");
	assert!(at(0, 4) < 0.1, "independent column {}", at(0, 4));
	assert!((0..5).all(|a| (0..5).all(|b| at(a, b) == at(b, a))), "symmetric");
	assert!((0..5).all(|a| at(a, a) == 1.0), "unit diagonal");
}

#[test]
fn trace_dependence_refuses_bad_input()
{
	assert!(feature_trace_dependence(&[1.0, 2.0, 3.0], 2, 2).is_err());
	assert!(feature_trace_dependence(&[1.0, f32::NAN], 1, 2).is_err());
}
