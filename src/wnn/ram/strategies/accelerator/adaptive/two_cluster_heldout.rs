//! The binary TWO-cluster K-fold fitness under `ids_search_threshold="heldout_f1opt"`
//! (IDS-98 fix 2, two-cluster extension, worker ABI 38).
//!
//! Default two-cluster fitness = argmax of the attack vs normal memories, i.e. a benign-margin
//! decode at τ fixed at 0, while the report's `margin_val_cal` re-picks τ on VAL margins. Under
//! `heldout_f1opt` each genome x fold τ is instead chosen with EXACTLY the `margin_val_cal`
//! rule — `multiclass_metrics::find_optimal_margin_tau` (the 2-class MACRO-F1 optimum of the
//! benign-margin sweep) — on THAT fold's held-out margins, and acc / f1 / fpr are computed at
//! that τ (f1 per `ids_two_cluster_fitness_f1`: macro | attack, via `search_f1_fpr`).
//!
//! - Margins: `multiclass_metrics::benign_margins` of the per-example K-vector scores from
//!   `compute_per_example_scores`, the scorer the report's margin decodes read
//!   (`train_and_score_sets_flat`).
//! - CE: the K-class softmax CE does not depend on τ, so it is today's value, unchanged: the
//!   very `evaluate_genome_hybrid` call of the default rule (bit-identical on every route).
//! - The held-out fold is part of the 80 % train partition: no val row, no test row.

use super::*;
use crate::multiclass_metrics::{benign_margins, find_optimal_margin_tau, margin_decode};

/// The (acc, f1, fpr, τ) of the two-cluster held-out rule from one fold's flat K = 2 scores
/// (row-major, `scores_flat[2 * ex + c]`). τ = the `margin_val_cal` optimum of these margins.
pub fn two_cluster_heldout_metrics(
	scores_flat: &[f64],
	targets: &[i64],
	settings: &ram_core::neuron_memory::EvalSettings,
) -> (f64, f64, f64, f64)
{
	let benign = settings.normal_class;
	let (margins, attack) = benign_margins(scores_flat, 2, benign);
	let (tau, _macro_f1) = find_optimal_margin_tau(&margins, &attack, targets, 2, benign);
	let predictions = margin_decode(&margins, &attack, tau, benign);
	let correct = predictions.iter().zip(targets).filter(|(&p, &t)| p as i64 == t).count();
	let acc = correct as f64 / targets.len().max(1) as f64;
	let (f1, fpr) = search_f1_fpr(&predictions, targets, 2, settings);
	(acc, f1, fpr, tau)
}

/// One trained two-cluster genome scored on a K-fold held-out fold under `heldout_f1opt`:
/// (ce, acc, f1, fpr, τ). CE is the default rule's `evaluate_genome_hybrid` CE (τ-free);
/// the margins come from `compute_per_example_scores` on the same Metal scorers (or the CPU
/// fallback when they are None).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_genome_two_cluster_heldout(
	export: &GenomeExport,
	eval_input_bits: &ram_core::packed_bits::PackedBits,
	eval_targets: &[i64],
	num_eval: usize,
	total_input_bits: usize,
	settings: ram_core::neuron_memory::EvalSettings,
	metal: Option<&crate::metal_ramlm::MetalRAMLMEvaluator>,
	sparse_metal: Option<&ram_core::metal_sparse::MetalSparseEvaluator>,
) -> (f64, f64, f64, f64, f64)
{
	let (ce, ..) = evaluate_genome_hybrid(
		export, eval_input_bits, eval_targets, num_eval, 2, total_input_bits, settings, metal, sparse_metal, None,
	);
	let scores = compute_per_example_scores(
		export, eval_input_bits, num_eval, 2, total_input_bits, settings.empty_value, settings.memory_mode,
		settings.run_seed, settings.coverage_aware, metal, sparse_metal,
	);
	let flat: Vec<f64> = scores.iter().flatten().copied().collect();
	let (acc, f1, fpr, tau) = two_cluster_heldout_metrics(&flat, eval_targets, &settings);
	(ce, acc, f1, fpr, tau)
}

/// The K-fold scorer of one trained export under `search`: the two-cluster held-out rule when
/// it applies (`SearchThreshold::sweeps_two_cluster_margins`), `evaluate_genome_hybrid`
/// otherwise (every default call, and the single-cluster rule, whose threshold rides in
/// `override_threshold` / `settings` from `SearchThreshold::scoring`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_search_export(
	search: SearchThreshold,
	export: &GenomeExport,
	eval_input_bits: &ram_core::packed_bits::PackedBits,
	eval_targets: &[i64],
	num_eval: usize,
	num_clusters: usize,
	total_input_bits: usize,
	settings: ram_core::neuron_memory::EvalSettings,
	metal: Option<&crate::metal_ramlm::MetalRAMLMEvaluator>,
	sparse_metal: Option<&ram_core::metal_sparse::MetalSparseEvaluator>,
	override_threshold: Option<f64>,
) -> (f64, f64, f64, f64, f64)
{
	if search.sweeps_two_cluster_margins(num_clusters)
	{
		return evaluate_genome_two_cluster_heldout(
			export, eval_input_bits, eval_targets, num_eval, total_input_bits, settings, metal, sparse_metal,
		);
	}
	evaluate_genome_hybrid(
		export, eval_input_bits, eval_targets, num_eval, num_clusters, total_input_bits, settings, metal, sparse_metal,
		override_threshold,
	)
}
