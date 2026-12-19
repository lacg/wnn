//! Where the binary K-fold GA fitness puts each genome's threshold (IDS-98 fix 2, flow param
//! `ids_search_threshold`; single-cluster worker ABI 37, binary two-cluster ABI 38).
//!
//! - `TrainCalib` (default, bit-identical to ABI 36): swept on the K-1 TRAIN folds (or the
//!   `ids_calib_sample` rows) with `find_optimal_threshold_auto`, i.e. the fitness-weighted
//!   sweep when the flow set fitness weights, then applied to the held-out fold.
//! - `HeldoutF1Opt`: the F1-optimal threshold (`find_optimal_threshold_f1`, F1 ONLY — never
//!   the fitness-weighted sweep) on THAT fold's held-out scores; ce / acc / f1 / fpr are all
//!   computed on the held-out fold at that threshold. The GA then cannot earn fitness by
//!   moving the operating point (which the report's val_cal re-picks anyway): every genome
//!   is judged at its own best-F1 point. The held-out fold is part of the 80 % train
//!   partition, so no val row and no test row is touched.
//! - Binary TWO-cluster caches (ABI 38): `TrainCalib` is the argmax of the two memories
//!   (benign-margin τ = 0, bit-identical to ABI 37). `HeldoutF1Opt` = τ chosen by the
//!   `margin_val_cal` rule (`find_optimal_margin_tau`, 2-class macro F1) on that fold's
//!   held-out margins, acc / f1 / fpr at τ, CE unchanged (τ-free); see
//!   `adaptive::two_cluster_heldout`.

use ram_core::neuron_memory::EvalSettings;

/// The binary search threshold rule of a K-fold fitness evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchThreshold
{
	#[default]
	TrainCalib,
	HeldoutF1Opt,
}

/// The "sweep on the eval set" threshold sentinel of `evaluate_genomes_parallel_hybrid_impl`
/// / `score_vote_sums` (any negative value).
const EVAL_SET_SWEEP: f64 = -1.0;

impl SearchThreshold
{
	/// The flow-param value ("train_calib" | "heldout_f1opt").
	pub fn parse(value: &str) -> Result<Self, String>
	{
		match value
		{
			"train_calib" => Ok(Self::TrainCalib),
			"heldout_f1opt" => Ok(Self::HeldoutF1Opt),
			other => Err(format!("ids_search_threshold={other:?}: expected \"train_calib\" or \"heldout_f1opt\"")),
		}
	}

	pub fn name(self) -> &'static str
	{
		match self
		{
			Self::TrainCalib => "train_calib",
			Self::HeldoutF1Opt => "heldout_f1opt",
		}
	}

	/// The (threshold override, SCORING settings) a K-fold evaluation runs with.
	///
	/// `TrainCalib` returns its inputs unchanged. `HeldoutF1Opt` asks the scorer to sweep the
	/// eval (= held-out) scores, with the fitness weights CLEARED in the scoring settings so the
	/// sweep is `find_optimal_threshold_auto(.., None)` = `find_optimal_threshold_f1`. The
	/// scoring settings feed only the threshold choice and the metrics: training and the
	/// reward-write refinement keep the caller's settings.
	pub fn scoring(self, override_threshold: Option<f64>, settings: EvalSettings) -> (Option<f64>, EvalSettings)
	{
		match self
		{
			Self::TrainCalib => (override_threshold, settings),
			Self::HeldoutF1Opt =>
			{
				assert!(override_threshold.is_none(), "heldout_f1opt is a search rule: no fixed threshold override");
				(Some(EVAL_SET_SWEEP), EvalSettings { fitness_weights: None, ..settings })
			}
		}
	}

	/// Whether a K-fold evaluation with `num_clusters` genome clusters scores through the
	/// two-cluster held-out margin rule (`adaptive::two_cluster_heldout`).
	pub fn sweeps_two_cluster_margins(self, num_clusters: usize) -> bool
	{
		self == Self::HeldoutF1Opt && num_clusters == 2
	}

	/// Whether the search threshold is calibrated on train rows (so the calibration set —
	/// every train row or the `ids_calib_sample` subsample — is needed at all).
	pub fn calibrates_on_train(self) -> bool
	{
		self == Self::TrainCalib
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn parse_round_trips_and_refuses_unknown_values()
	{
		for v in [SearchThreshold::TrainCalib, SearchThreshold::HeldoutF1Opt]
		{
			assert_eq!(SearchThreshold::parse(v.name()), Ok(v));
		}
		assert!(SearchThreshold::parse("val_cal").is_err());
		assert_eq!(SearchThreshold::default(), SearchThreshold::TrainCalib);
	}

	#[test]
	fn train_calib_scoring_is_the_identity()
	{
		let s = EvalSettings { fitness_weights: Some((0.1, 0.2, 0.3, 0.4)), ..Default::default() };
		for o in [None, Some(0.5), Some(-1.0)]
		{
			let (t, got) = SearchThreshold::TrainCalib.scoring(o, s);
			assert_eq!(t, o);
			assert_eq!(got.fitness_weights, s.fitness_weights);
		}
	}

	#[test]
	fn heldout_f1opt_scoring_sweeps_the_eval_set_on_f1_only()
	{
		let s = EvalSettings { fitness_weights: Some((0.1, 0.2, 0.3, 0.4)), memory_mode: 3, ..Default::default() };
		let (t, got) = SearchThreshold::HeldoutF1Opt.scoring(None, s);
		assert!(t.is_some_and(|t| t < 0.0), "the eval-set sweep sentinel");
		assert_eq!(got.fitness_weights, None, "F1 only, never the weighted sweep");
		assert_eq!(got.memory_mode, 3, "every other setting is kept");
	}

	#[test]
	fn only_heldout_f1opt_on_two_clusters_sweeps_margins()
	{
		assert!(SearchThreshold::HeldoutF1Opt.sweeps_two_cluster_margins(2));
		for k in [1, 3, 5]
		{
			assert!(!SearchThreshold::HeldoutF1Opt.sweeps_two_cluster_margins(k));
		}
		for k in [1, 2, 3]
		{
			assert!(!SearchThreshold::TrainCalib.sweeps_two_cluster_margins(k));
		}
	}
}
