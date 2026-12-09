//! Measured unit-unit dependence on recorded feature traces: |Spearman rho| per pair (the
//! SECONDARY correlation source, design section 3 item 2). The caller decides which rows go in
//! (controller DAgger/rollout records; IDS train-fold rows only, never val/test).

use rayon::prelude::*;

/// `values` is row-major `n_rows x n_units` raw feature values. Returns the symmetric
/// `n_units x n_units` table of |rho| in [0, 1]; the diagonal is 1 and a constant column is 0
/// against every other column.
pub fn feature_trace_dependence(values: &[f32], n_rows: usize, n_units: usize) -> Result<Vec<f32>, String>
{
	if values.len() != n_rows * n_units
	{
		return Err(format!("trace dependence: {} values for {n_rows} x {n_units}", values.len()));
	}
	if values.iter().any(|v| !v.is_finite())
	{
		return Err("trace dependence: non-finite value in the traces".into());
	}
	let ranks: Vec<Vec<f64>> = (0..n_units).into_par_iter().map(|u| standard_ranks(values, n_rows, n_units, u)).collect();
	let out: Vec<f32> = (0..n_units * n_units).into_par_iter().map(|i| pair_rho(&ranks, i / n_units, i % n_units)).collect();
	Ok(out)
}

fn pair_rho(ranks: &[Vec<f64>], a: usize, b: usize) -> f32
{
	if a == b
	{
		return 1.0;
	}
	let n = ranks[a].len().max(1) as f64;
	let dot: f64 = ranks[a].iter().zip(&ranks[b]).map(|(x, y)| x * y).sum();
	(dot / n).abs().min(1.0) as f32
}

/// Column `u`'s average ranks (ties share their mean rank), standardised to mean 0 and unit
/// variance; all zeros for a constant column.
fn standard_ranks(values: &[f32], n_rows: usize, n_units: usize, u: usize) -> Vec<f64>
{
	let ranks = average_ranks(&(0..n_rows).map(|r| values[r * n_units + u]).collect::<Vec<f32>>());
	let mean = ranks.iter().sum::<f64>() / n_rows.max(1) as f64;
	let var = ranks.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / n_rows.max(1) as f64;
	if var <= 0.0
	{
		return vec![0.0; n_rows];
	}
	let sd = var.sqrt();
	ranks.iter().map(|r| (r - mean) / sd).collect()
}

/// 0-based ranks, ties sharing their mean rank.
pub(super) fn average_ranks(column: &[f32]) -> Vec<f64>
{
	let mut order: Vec<usize> = (0..column.len()).collect();
	order.sort_by(|&i, &j| column[i].total_cmp(&column[j]));
	let mut ranks = vec![0.0; column.len()];
	let mut start = 0;
	while start < order.len()
	{
		let end = (start..order.len()).find(|&k| column[order[k]] != column[order[start]]).unwrap_or(order.len());
		let mean_rank = (start + end - 1) as f64 / 2.0;
		order[start..end].iter().for_each(|&i| ranks[i] = mean_rank);
		start = end;
	}
	ranks
}
