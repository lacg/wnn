//! WNN-15 (b): the IDS adapter of the substrate-neutral learning-rule plugs (`ram_core::learn`,
//! docs/wnn15_learning_rule_plugs_design.md §3). Arm R as a COST-AWARE REFINEMENT PASS: after
//! the supervised write of a genome on its train rows, the reward-write rule explores those rows
//! and commits through `CellStore` into the trained export. Opt-in per cache
//! (`IDSCache::set_reward_refine`, flow params `ids_rw_*`); off, no path enters this module.
//!
//!   reward_refine      `IdsRewardRefine`: the pass's typed config (cost matrix, budget, rule knobs)
//!   unit_map           `UnitMap`: reward-write units = the export's physical units, their sites
//!   export_cell_store  `ExportCellStore`: CellStore over a GenomeExport (overlay + materialize)
//!   ids_reward_env     `IdsRewardEnv`: RewardEnv over cached train rows (explore read, decision, cost)
//!   refine_export      `refine_export`: the pass on one export

mod export_cell_store;
mod ids_reward_env;
mod refine_export;
mod reward_refine;
mod unit_map;

pub(crate) use refine_export::refine_or_panic;
pub use reward_refine::IdsRewardRefine;

#[cfg(test)]
mod tests;
