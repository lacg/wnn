//! CPU twins of the two Metal multi-cluster CE kernels (IDS-93, 05/12/2026).
//!
//! With Metal, `evaluate_genome_hybrid` reduces K-cluster scores to CE on the
//! GPU, in f32, with one of two kernels:
//!  - `sparse_forward_with_ce_online` (shaders/sparse_ce.metal) when the genome
//!    is ONE sparse, uncoalesced group covering clusters 0..K in order (the
//!    fast path), an online softmax from max = -1e10, sum_exp = 0;
//!  - `reduce_scores_to_ce` (shaders/ce_reduce.metal) otherwise, an online
//!    softmax seeded with cluster 0 (max = s0, sum_exp = 1).
//! The host then sums the per-example f32 CE as f64 in example order and
//! divides by the example count.
//!
//! The CPU fallback used to reduce in f64 (`multiclass_ce_acc`), a different
//! arithmetic. These twins run each kernel's f32 operations in its order, so
//! the fallback reproduces the GPU's CE except where Metal's fast-math
//! `exp` / `log` / `/` on non-integer operands round differently from Rust's
//! (`ram_core::metal_div_tests::metal_exp_log_are_not_rusts`: up to 16 ulp for
//! exp, 3 for log) — the one documented precision limit of the Metal stack.
//! Accuracy and predictions are integer and match exactly.

use super::GenomeExport;

/// Which GPU CE kernel `evaluate_genome_hybrid` runs for `export`: true =
/// the sparse fast path (`sparse_forward_with_ce_online`).
pub(crate) fn uses_sparse_ce_fast_path(export: &GenomeExport, num_clusters: usize) -> bool
{
	if export.group_info.len() != 1 || export.sparse_exports.len() != 1 || export.groups[0].is_coalesced()
	{
		return false;
	}
	let (is_sparse, _, cluster_ids) = &export.group_info[0];
	*is_sparse && cluster_ids.len() == num_clusters && cluster_ids.iter().enumerate().all(|(i, &c)| c == i)
}

/// `sparse_forward_with_ce_online`'s per-example (ce, predicted) in f32.
fn online_ce(scores: &[f32], target: usize) -> (f32, u32)
{
	let (mut max_score, mut sum_exp) = (-1e10f32, 0.0f32);
	let (mut target_score, mut predicted, mut predicted_score) = (0.0f32, 0u32, -1e10f32);
	for (c, &score) in scores.iter().enumerate()
	{
		if score >= predicted_score
		{
			predicted_score = score;
			predicted = c as u32;
		}
		if c == target
		{
			target_score = score;
		}
		if score > max_score
		{
			sum_exp *= (max_score - score).exp();
			max_score = score;
		}
		sum_exp += (score - max_score).exp();
	}
	(softmax_ce(target_score, max_score, sum_exp), predicted)
}

/// `reduce_scores_to_ce`'s per-example (ce, predicted) in f32.
fn reduce_ce(scores: &[f32], target: usize) -> (f32, u32)
{
	let (mut max_score, mut predicted, mut sum_exp) = (scores[0], 0u32, 1.0f32);
	for (c, &score) in scores.iter().enumerate().skip(1)
	{
		if score >= max_score
		{
			sum_exp *= (max_score - score).exp();
			max_score = score;
			predicted = c as u32;
		}
		sum_exp += (score - max_score).exp();
	}
	(softmax_ce(scores[target], max_score, sum_exp), predicted)
}

/// Both kernels' tail: -log(exp(target - max) / sum_exp + 1e-10f).
fn softmax_ce(target_score: f32, max_score: f32, sum_exp: f32) -> f32
{
	let target_prob = (target_score - max_score).exp() / sum_exp;
	-(target_prob + 1e-10f32).ln()
}

/// (mean CE, accuracy, predictions) of `all_scores` as the GPU CE kernel for
/// this export computes them (see the module doc).
pub(crate) fn metal_ce_twin(
	export: &GenomeExport,
	all_scores: &[Vec<f64>],
	eval_targets: &[i64],
	num_clusters: usize,
) -> (f64, f64, Vec<u32>)
{
	if all_scores.is_empty()
	{
		return (0.0, 0.0, Vec::new()); // the GPU paths' empty result
	}
	let fast_path = uses_sparse_ce_fast_path(export, num_clusters);
	let (mut total_ce, mut correct) = (0.0f64, 0u64);
	let mut predictions = Vec::with_capacity(all_scores.len());
	let mut row = vec![0.0f32; num_clusters];
	for (scores, &target) in all_scores.iter().zip(eval_targets)
	{
		// Scores are f32 values held in f64: the narrowing is exact.
		row.iter_mut().zip(scores).for_each(|(r, &s)| *r = s as f32);
		let target = target as usize;
		let (ce, predicted) = if fast_path { online_ce(&row, target) } else { reduce_ce(&row, target) };
		total_ce += ce as f64;
		correct += (predicted as usize == target) as u64;
		predictions.push(predicted);
	}
	let n = all_scores.len() as f64;
	(total_ce / n, correct as f64 / n, predictions)
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// Ties go to the LAST max cluster in both kernels; a lone cluster scores
	/// CE -ln(1 + 1e-10f) = 0.
	#[test]
	fn ties_and_single_cluster()
	{
		assert_eq!(online_ce(&[0.5, 0.5], 0).1, 1);
		assert_eq!(reduce_ce(&[0.5, 0.5], 0).1, 1);
		assert_eq!(reduce_ce(&[0.25], 0), (-(1.0f32 + 1e-10).ln(), 0));
		let (a, b) = (online_ce(&[0.2, 0.7, 0.1], 2), reduce_ce(&[0.2, 0.7, 0.1], 2));
		assert_eq!((a.1, b.1), (1, 1));
		assert!((a.0 - b.0).abs() < 1e-6);
	}
}
