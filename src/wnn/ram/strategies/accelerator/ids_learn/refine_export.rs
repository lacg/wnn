//! `refine_export` — the IDS reward-write refinement of ONE supervised-trained genome export on
//! the rows it was trained on (the K−1 train folds in the K-fold fitness, the full train
//! partition for test / val scoring). Never reads an eval, val or test row: R is a TRAINER and
//! sits exactly where the supervised write sits, so the fold protocol above it is unchanged.

use super::export_cell_store::{materialize, ExportCellStore};
use super::ids_reward_env::IdsRewardEnv;
use super::reward_refine::IdsRewardRefine;
use super::unit_map::UnitMap;
use crate::adaptive::{compute_per_example_scores, find_optimal_threshold_auto, GenomeExport};
use ram_core::learn::{reward_write_iteration, CellStore, RewardWriteStats};
use ram_core::neuron_memory::EvalSettings;
use ram_core::packed_bits::PackedBits;

/// The pass's per-iteration statistics.
pub type IdsRefineStats = Vec<RewardWriteStats>;

/// The single-cluster decision threshold the pass explores against: the production train
/// calibration (`find_optimal_threshold_auto` over the train rows' scores) of the SUPERVISED
/// export. Unused with K clusters.
fn supervised_threshold(export: &GenomeExport, rows: &PackedBits, targets: &[i64], total_input_bits: usize, s: EvalSettings) -> f64
{
	let (metal, sparse_metal) = (crate::adaptive::get_metal_evaluator(), crate::adaptive::get_sparse_metal_evaluator());
	let scores = compute_per_example_scores(
		export, rows, targets.len(), 1, total_input_bits, s.empty_value, s.memory_mode, s.run_seed, s.coverage_aware,
		metal.as_deref(), sparse_metal.as_deref(),
	);
	let flat: Vec<f64> = scores.iter().map(|r| r[0]).collect();
	find_optimal_threshold_auto(&flat, targets, s.fitness_weights).0
}

/// Run `cfg.iterations` reward-write iterations on `export` (genome `neurons_per_cluster`) over
/// the train `rows` / `targets`, then write the committed cells into the export.
pub(crate) fn refine_export(
	export: &mut GenomeExport,
	neurons_per_cluster: &[usize],
	rows: &PackedBits,
	targets: &[i64],
	total_input_bits: usize,
	settings: EvalSettings,
	cfg: &IdsRewardRefine,
) -> Result<IdsRefineStats, String>
{
	let num_classes = IdsRewardRefine::classes_of(neurons_per_cluster.len());
	cfg.validate(num_classes, settings.memory_mode)?;
	if targets.is_empty()
	{
		return Ok(Vec::new());
	}
	let threshold = if neurons_per_cluster.len() == 1
	{
		supervised_threshold(export, rows, targets, total_input_bits, settings)
	}
	else
	{
		0.0
	};
	let units = UnitMap::new(export, neurons_per_cluster)?;
	let mut stats = Vec::with_capacity(cfg.iterations as usize);
	let overlay = {
		let export: &GenomeExport = export;
		let mut store = ExportCellStore::new(export, &units, settings.memory_mode);
		for it in 0..cfg.iterations as u64
		{
			let frozen = store.overlay().clone();
			let env = IdsRewardEnv {
				export,
				units: &units,
				overlay: &frozen,
				rows,
				targets,
				memory_mode: store.memory_mode(),
				coverage_aware: settings.coverage_aware,
				cost: &cfg.cost,
				num_classes,
				threshold,
				rows_per_episode: cfg.rows_per_episode,
			};
			stats.push(reward_write_iteration(&env, &mut store, &cfg.params(it))?);
		}
		store.into_overlay()
	};
	materialize(export, &units, &overlay);
	Ok(stats)
}

/// `refine_export` when `refine` is set (a no-op otherwise — every flag-off path returns before
/// touching the export). The cache validated the config when it took it, so a failure is a
/// broken invariant: it panics loudly, never a silently unrefined score.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_or_panic(
	export: &mut GenomeExport,
	refine: Option<&IdsRewardRefine>,
	neurons_per_cluster: &[usize],
	rows: &PackedBits,
	targets: &[i64],
	total_input_bits: usize,
	settings: EvalSettings,
)
{
	let Some(cfg) = refine
	else
	{
		return;
	};
	if let Err(e) = refine_export(export, neurons_per_cluster, rows, targets, total_input_bits, settings, cfg)
	{
		panic!("ids_rw reward-write refinement: {e}");
	}
}
