//! Joint entropies of discrete columns, in bits, with the Miller–Madow bias correction
//! H = H_plugin + (m - 1) / (2 N ln 2), m = occupied cells. The plug-in estimator under-states
//! a joint entropy by about that much, which would inflate every mutual information (and most of
//! all the three-way terms of the synergy) in proportion to the cell count.

use super::discrete_columns::DiscreteColumn;

/// H(columns jointly), bits (Miller–Madow).
pub fn joint_entropy(columns: &[&DiscreteColumn]) -> f64
{
	let n = columns.first().map_or(0, |c| c.codes.len());
	if n == 0
	{
		return 0.0;
	}
	let cells: usize = columns.iter().map(|c| c.arity.max(1)).product();
	let mut counts = vec![0u32; cells];
	for r in 0..n
	{
		counts[cell_index(columns, r)] += 1;
	}
	entropy_of_counts(&counts, n)
}

fn cell_index(columns: &[&DiscreteColumn], row: usize) -> usize
{
	columns.iter().fold(0usize, |acc, c| acc * c.arity.max(1) + c.codes[row] as usize)
}

fn entropy_of_counts(counts: &[u32], n: usize) -> f64
{
	let nf = n as f64;
	let (mut h, mut occupied) = (0.0f64, 0usize);
	for &c in counts.iter().filter(|&&c| c > 0)
	{
		let p = c as f64 / nf;
		h -= p * p.log2();
		occupied += 1;
	}
	h + (occupied.saturating_sub(1)) as f64 / (2.0 * nf * std::f64::consts::LN_2)
}
