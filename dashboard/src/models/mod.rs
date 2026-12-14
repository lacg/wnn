//! Data models for experiment tracking
//!
//! Unified models (no V1/V2 distinction)

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// =============================================================================
// Status Enums
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FlowStatus
{
	Pending,
	Queued,
	Running,
	Paused,
	Completed,
	Failed,
	Cancelled,
}

impl Default for FlowStatus
{
	fn default() -> Self
	{
		FlowStatus::Pending
	}
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentStatus
{
	Pending,
	Queued,
	Running,
	Paused,
	Completed,
	Failed,
	Cancelled,
}

impl Default for ExperimentStatus
{
	fn default() -> Self
	{
		ExperimentStatus::Pending
	}
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FitnessCalculator
{
	Ce,
	HarmonicRank,
	WeightedHarmonic,
	Normalized,
	NormalizedHarmonic,
	IdsSecurity,
	IdsRecall,
}

impl Default for FitnessCalculator
{
	fn default() -> Self
	{
		FitnessCalculator::HarmonicRank
	}
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum GenomeRole
{
	Elite,
	Offspring,
	Init,
	// TS-specific roles
	TopK,
	Neighbor,
	Current,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointType
{
	Auto,
	User,
	ExperimentEnd,
}

impl Default for CheckpointType
{
	fn default() -> Self
	{
		CheckpointType::Auto
	}
}

// =============================================================================
// Architecture Type
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ArchitectureType
{
	Tiered,
	Bitwise,
	MultiStage,
	Ids,
	Controller,
}

impl Default for ArchitectureType
{
	fn default() -> Self
	{
		ArchitectureType::Tiered
	}
}

// =============================================================================
// Flow Models
// =============================================================================

/// A flow is a sequence of experiments (like a multi-pass search)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Flow
{
	pub id: i64,
	pub name: String,
	pub description: Option<String>,
	pub config: FlowConfig,
	pub created_at: DateTime<Utc>,
	pub started_at: Option<DateTime<Utc>>,
	pub completed_at: Option<DateTime<Utc>>,
	pub status: FlowStatus,
	pub seed_checkpoint_id: Option<i64>,
	pub pid: Option<i64>,
	/// Last heartbeat from worker (for detecting stale running flows)
	pub last_heartbeat: Option<DateTime<Utc>>,
	/// Real-time status message (e.g., "Loading checkpoints...", "Starting experiment S0: GA Neurons")
	pub status_message: Option<String>,
	/// Pause-request flag: when set to 1 by the API, the worker pauses the flow
	/// at the end of the current GA generation (saves checkpoint + sets status='paused').
	/// Resume clears this flag and flips status back to 'queued'.
	#[serde(default)]
	pub pause_requested: i64,
	/// Rows in the experiments table for this flow (GET /api/flows list only; experiments are not in config_json)
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub experiment_count: Option<i64>,
}

/// Flow configuration - flow-level settings only
/// Experiments are stored in the experiments table, not here (normalized design)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowConfig
{
	/// Template name (e.g., "standard-6-phase")
	pub template: Option<String>,
	/// Additional parameters (tier_config, generations, patience, etc)
	#[serde(default)]
	pub params: HashMap<String, crate::yaml::Value>,
}

impl Default for FlowConfig
{
	fn default() -> Self
	{
		Self {
			template: None,
			params: HashMap::new(),
		}
	}
}

/// Specification for a single experiment within a flow
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentSpec
{
	pub name: String,
	pub experiment_type: ExperimentType,
	#[serde(default)]
	pub phase_type: Option<String>,
	#[serde(default)]
	pub optimize_bits: bool,
	#[serde(default)]
	pub optimize_neurons: bool,
	#[serde(default)]
	pub optimize_connections: bool,
	#[serde(default)]
	pub params: HashMap<String, crate::yaml::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentType
{
	Ga,
	Ts,
	GridSearch,
	Neurogenesis,
	Synaptogenesis,
	Axonogenesis,
	LambdaSweep,
	/// IDS focused-graft phase (post-GA, K-fold TRAIN search; Python ExperimentType.GRAFT = 8)
	Graft,
	/// IDS fixed-rule ensemble of completed flows (eval-only; Python ExperimentType.ENSEMBLE = 9)
	Ensemble,
	/// CTRL-124: one controller run (arm x seed) of a controller experiment flow (driver-flown, never the worker)
	ControllerRun,
	/// CTRL-124: the lineage (determinism) gate row of a controller experiment flow
	LineageGate,
}

impl ExperimentType
{
	/// The derived phase_type: fixed for the single-purpose types, `<search>_<opt_target>` (ga_neurons, ts_bits, ...)
	/// for the searched ones. ONE place (it was duplicated in db::create_flow and api::add_experiment_to_flow).
	pub fn phase_type_for(&self, opt_target: &str) -> String
	{
		let search = match self
		{
			ExperimentType::GridSearch => return "grid_search".to_string(),
			ExperimentType::LambdaSweep => return "lambda_sweep".to_string(),
			ExperimentType::Graft => return "graft".to_string(),
			ExperimentType::Ensemble => return "ensemble".to_string(),
			ExperimentType::ControllerRun => return "controller_run".to_string(),
			ExperimentType::LineageGate => return "lineage_gate".to_string(),
			ExperimentType::Ga => "ga",
			ExperimentType::Ts => "ts",
			ExperimentType::Neurogenesis => "neurogenesis",
			ExperimentType::Synaptogenesis => "synaptogenesis",
			ExperimentType::Axonogenesis => "axonogenesis",
		};
		format!("{}_{}", search, opt_target)
	}

	/// The max_iterations a searched type takes from the flow / experiment params when the experiment names none
	pub fn default_max_iterations(
		&self,
		flow_params: &HashMap<String, crate::yaml::Value>,
		exp_params: &HashMap<String, crate::yaml::Value>,
	) -> Option<i32>
	{
		let get = |m: &HashMap<String, crate::yaml::Value>, k: &str| m.get(k).and_then(|v| v.as_i64()).map(|v| v as i32);
		match self
		{
			ExperimentType::Ga => get(flow_params, "ga_generations"),
			ExperimentType::Ts => get(flow_params, "ts_iterations"),
			ExperimentType::Neurogenesis | ExperimentType::Synaptogenesis | ExperimentType::Axonogenesis =>
			{
				get(exp_params, "iterations")
			}
			ExperimentType::ControllerRun => None,
			_ if self.is_single_step() => Some(1),
			_ => None,
		}
	}

	/// Single-step types: max_iterations is always 1
	pub fn is_single_step(&self) -> bool
	{
		matches!(
			self,
			ExperimentType::GridSearch
				| ExperimentType::LambdaSweep
				| ExperimentType::Graft
				| ExperimentType::Ensemble
				| ExperimentType::LineageGate
		)
	}
}

// =============================================================================
// Experiment Models
// =============================================================================

/// An experiment is a single optimization run (e.g., "GA Neurons", "TS Bits")
/// In the simplified model, each config spec becomes its own experiment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Experiment
{
	pub id: i64,
	pub flow_id: Option<i64>,
	pub sequence_order: Option<i32>,
	pub name: String,
	pub status: ExperimentStatus,
	pub fitness_calculator: FitnessCalculator,
	pub fitness_weight_ce: f64,
	pub fitness_weight_acc: f64,
	pub tier_config: Option<String>,
	pub context_size: i32,
	pub population_size: i32,
	pub pid: Option<i32>,
	pub last_iteration: Option<i32>,
	pub resume_checkpoint_id: Option<i64>,
	pub created_at: DateTime<Utc>,
	pub started_at: Option<DateTime<Utc>>,
	pub ended_at: Option<DateTime<Utc>>,
	pub paused_at: Option<DateTime<Utc>>,
	/// Experiment type (e.g., "ga_neurons", "ts_bits")
	pub phase_type: Option<String>,
	pub max_iterations: Option<i32>,
	pub current_iteration: Option<i32>,
	pub best_ce: Option<f64>,
	pub best_accuracy: Option<f64>,
	/// Real-time status message (e.g., "Iter 3/50: source 2/10, 10/50 offspring")
	pub status_message: Option<String>,
	/// Architecture type: tiered or bitwise
	#[serde(default)]
	pub architecture_type: ArchitectureType,
	/// Gating analysis status: NULL (not run), 'pending', 'running', 'completed', 'failed'
	pub gating_status: Option<GatingStatus>,
	/// Gating analysis results (JSON blob)
	pub gating_results: Option<GatingResults>,
	/// Per-experiment params (lambda_sweep etc.)
	#[serde(skip_serializing_if = "Option::is_none")]
	pub params: Option<std::collections::HashMap<String, crate::yaml::Value>>,
	/// Extra metrics (IDS: F1, FPR, confusion matrix; stored as JSON)
	#[serde(skip_serializing_if = "Option::is_none")]
	pub extra_metrics: Option<crate::yaml::Value>,
}

/// Status of gating analysis for an experiment
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum GatingStatus
{
	Pending,
	Running,
	Completed,
	Failed,
}

/// Results of gating analysis
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatingResults
{
	pub completed_at: Option<DateTime<Utc>>,
	pub genomes_tested: usize,
	pub results: Vec<GatingResult>,
	pub error: Option<String>,
}

/// A single gating analysis run
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatingRun
{
	pub id: i64,
	pub experiment_id: i64,
	pub status: GatingStatus,
	pub config: Option<GatingConfig>,
	pub genomes_tested: Option<i32>,
	pub results: Option<Vec<GatingResult>>,
	pub error: Option<String>,
	pub created_at: DateTime<Utc>,
	pub started_at: Option<DateTime<Utc>>,
	pub completed_at: Option<DateTime<Utc>>,
}

/// Result for a single genome in gating analysis
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatingResult
{
	pub genome_type: String, // "best_ce", "best_acc", "best_fitness"
	pub ce: f64,
	pub acc: f64,
	pub gated_ce: f64,
	pub gated_acc: f64,
	pub gating_config: GatingConfig,
}

/// Configuration used for gating
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatingConfig
{
	pub neurons_per_gate: usize,
	pub bits_per_neuron: usize,
	pub threshold: f64,
}

// =============================================================================
// Iteration Models
// =============================================================================

/// A generation/iteration within an experiment
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Iteration
{
	pub id: i64,
	pub experiment_id: i64,
	pub iteration_num: i32,
	pub best_ce: f64,
	pub best_accuracy: Option<f64>,
	pub avg_ce: Option<f64>,
	pub avg_accuracy: Option<f64>,
	// IDS metrics (None for LM experiments)
	pub best_f1: Option<f64>,
	pub best_fpr: Option<f64>,
	// Controller metric (None for IDS/LM): mean attitude error in degrees
	pub mean_attitude_error_deg: Option<f64>,
	pub elite_count: Option<i32>,
	pub offspring_count: Option<i32>,
	pub offspring_viable: Option<i32>,
	pub fitness_threshold: Option<f64>,
	pub elapsed_secs: Option<f64>,
	// Delta and patience tracking
	pub baseline_ce: Option<f64>,
	pub delta_baseline: Option<f64>,
	pub delta_previous: Option<f64>,
	// f64 since 12/07/2026: magnitude-aware patience records FRACTIONAL
	// counters (e.g. 4.618/5); older rows are INTEGER — read via
	// try_get::<f64> fallback in db/iterations.rs (sqlite REAL/INTEGER both
	// decode as f64 there).
	pub patience_counter: Option<f64>,
	pub patience_max: Option<i32>,
	pub candidates_total: Option<i32>,
	/// CTRL-124: the controller GA stage of this generation (GRID / NEURONS / MEMORY ...); NULL for IDS/LM
	#[serde(default)]
	pub stage: Option<String>,
	pub created_at: DateTime<Utc>,
}

// =============================================================================
// Genome Models
// =============================================================================

/// Unique genome configuration (deduplicated by config hash)
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct Genome
{
	pub id: i64,
	pub experiment_id: i64,
	pub config_hash: String,
	/// Connection-inclusive hash (NULL for architecture-only rows, set for leaderboard genomes)
	#[serde(skip_serializing_if = "Option::is_none")]
	pub genome_hash: Option<String>,
	pub tiers_json: String,
	pub total_clusters: i32,
	pub total_neurons: i32,
	/// DEPRECATED: dense 2^bits fiction (caps at i64::MAX for high-bit genomes).
	pub total_memory_bytes: i64,
	/// Real footprint primitive: materialized cell count (sparse: distinct trained
	/// addresses; dense: full array). NULL until measured at eval-time / backfilled.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub materialized_cells: Option<i64>,
	/// Architecture type: tiered or bitwise
	#[serde(default)]
	pub architecture_type: ArchitectureType,
	/// Serialized connections for HF export (compressed JSON)
	#[serde(skip_serializing_if = "Option::is_none")]
	pub connections_json: Option<String>,
	/// Full WNNConfig as JSON (for direct HF export)
	#[serde(skip_serializing_if = "Option::is_none")]
	pub hf_config_json: Option<String>,
	/// Path to exported HF model directory
	#[serde(skip_serializing_if = "Option::is_none")]
	pub hf_export_path: Option<String>,
	pub created_at: DateTime<Utc>,
}

/// Tier configuration for a genome
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct TierConfig
{
	pub tier: i32,
	pub clusters: i32,
	pub neurons: i32,
	pub bits: i32,
}

/// Per-iteration evaluation results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenomeEvaluation
{
	pub id: i64,
	pub iteration_id: i64,
	pub genome_id: i64,
	pub position: i32,
	pub role: GenomeRole,
	pub elite_rank: Option<i32>,
	pub ce: f64,
	pub accuracy: f64,
	pub fitness_score: Option<f64>,
	pub f1_macro: Option<f64>,
	pub fpr: Option<f64>,
	pub eval_time_ms: Option<i32>,
	pub created_at: DateTime<Utc>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub tiers_json: Option<String>,
}

// =============================================================================
// Health Check Models
// =============================================================================

/// Periodic full evaluation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthCheck
{
	pub id: i64,
	pub iteration_id: i64,
	pub k: i32,
	pub top_k_ce: f64,
	pub top_k_accuracy: f64,
	pub best_ce: Option<f64>,
	pub best_ce_accuracy: Option<f64>,
	pub best_acc_ce: Option<f64>,
	pub best_acc_accuracy: Option<f64>,
	pub patience_remaining: Option<i32>,
	pub patience_status: Option<String>,
	pub created_at: DateTime<Utc>,
}

// =============================================================================
// Test Summary Models
// =============================================================================

/// Test point in the experiment flow
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TestPoint
{
	Init,
	Final,
}

/// Type of genome being tested
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum GenomeTestType
{
	BestCe,
	BestAcc,
	BestF1,
	BestFpr,
	BestFitness,
	BestOverallCe,
	BestOverallAcc,
	/// IDS-90 ensemble subset row (stored genome_type 'ens_m<m>_<flows>'; never a single model)
	Ensemble,
}

/// Full-dataset test result for a single genome at a checkpoint
/// Deduplication: genome_hash is used to skip re-testing already-tested genomes
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestSummary
{
	pub id: i64,
	pub flow_id: Option<i64>,
	pub experiment_id: i64,
	pub test_point: TestPoint,
	pub genome_type: GenomeTestType,
	pub genome_hash: String,
	pub ce: f64,
	pub accuracy: f64,
	pub f1_macro: Option<f64>,
	pub fpr: Option<f64>,
	pub threshold_metadata: Option<crate::yaml::Value>,
	/// Logical + physical size of the tested genome (IDS-37); None for rows
	/// written before worker ABI 17 or by non-IDS test evaluations.
	#[serde(default)]
	pub footprint: Option<TestFootprint>,
	pub created_at: DateTime<Utc>,
}

/// What a tested genome costs, LOGICAL (what the genome says, copies
/// included) and PHYSICAL (distinct neurons actually trained and held) —
/// always both (docs/ids_multiplicity_layer_design.md §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestFootprint
{
	pub logical_neurons: i64,
	pub physical_neurons: i64,
	pub logical_cells: i64,
	pub physical_cells: i64,
}

impl TestFootprint
{
	/// All four columns or nothing: a partial footprint is never reported.
	pub fn from_parts(
		logical_neurons: Option<i64>,
		physical_neurons: Option<i64>,
		logical_cells: Option<i64>,
		physical_cells: Option<i64>,
	) -> Option<Self>
	{
		Some(Self {
			logical_neurons: logical_neurons?,
			physical_neurons: physical_neurons?,
			logical_cells: logical_cells?,
			physical_cells: physical_cells?,
		})
	}
}

// =============================================================================
// Combined Test Models (multi-stage end-to-end metrics)
// =============================================================================

/// Combined (end-to-end) test result for a multi-stage flow.
/// Pairs S0's best_X genome with S1's best_X genome and runs both stages together.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombinedTestSummary
{
	pub id: i64,
	pub flow_id: i64,
	pub genome_type: GenomeTestType,
	pub combined_ce: f64,
	pub combined_accuracy: f64,
	/// Per-stage CE breakdown as JSON array, e.g. [1.23, 3.45]
	pub per_stage_ce: Option<Vec<f64>>,
	/// Per-stage accuracy breakdown as JSON array, e.g. [0.45, 0.32]
	pub per_stage_acc: Option<Vec<f64>>,
	/// Unigram interpolation lambda (only set for lambda sweep results)
	pub unigram_lambda: Option<f64>,
	pub created_at: DateTime<Utc>,
}

// =============================================================================
// Best Genome Models (Leaderboard)
// =============================================================================

fn default_threshold_mode() -> String
{
	"train_cal".to_string()
}

/// A best genome entry in the leaderboard
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BestGenome
{
	pub id: i64,
	pub task_type: String,
	pub stage: String,
	pub metric: String,
	pub genome_id: i64,
	pub genome_hash: String,
	pub rank: Option<i32>,
	pub ce: f64,
	pub accuracy: f64,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub f1_macro: Option<f64>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub fpr: Option<f64>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub flow_id: Option<i64>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub experiment_id: Option<i64>,
	#[serde(default = "default_threshold_mode")]
	pub threshold_mode: String,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub hf_repo_id: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub hf_exported_at: Option<String>,
	pub created_at: DateTime<Utc>,
	pub updated_at: DateTime<Utc>,
	// Joined from genomes table
	#[serde(skip_serializing_if = "Option::is_none")]
	pub tiers_json: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub total_clusters: Option<i32>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub total_neurons: Option<i32>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub architecture_type_str: Option<String>,
}

// =============================================================================
// Checkpoint Models
// =============================================================================

/// Saved state for resume
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint
{
	pub id: i64,
	pub experiment_id: i64,
	pub iteration_id: Option<i64>,
	pub name: String,
	pub file_path: String,
	pub file_size_bytes: Option<i64>,
	pub checkpoint_type: CheckpointType,
	pub best_ce: Option<f64>,
	pub best_accuracy: Option<f64>,
	/// Genome statistics including per-tier stats
	pub genome_stats: Option<crate::yaml::Value>,
	pub created_at: DateTime<Utc>,
	/// Flow info (from joined experiment)
	#[serde(skip_serializing_if = "Option::is_none")]
	pub flow_id: Option<i64>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub flow_name: Option<String>,
}

// =============================================================================
// WebSocket Messages
// =============================================================================

// =============================================================================
// Controller experiments (CTRL-124): stored reports and the history import
// =============================================================================

/// A stored report document (flow_reports). Computed by the ONE Python implementation
/// (wnn.control_bench.tables / .dashboard); the dashboard only stores and serves it.
/// flow_id NULL = a global report (the controller catalog); experiment_id = a per-run report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowReport
{
	pub id: i64,
	pub flow_id: Option<i64>,
	pub experiment_id: Option<i64>,
	pub kind: String,
	pub json: crate::yaml::Value,
	pub created_at: DateTime<Utc>,
}

/// One report in an import / report POST body
#[derive(Debug, Clone, Deserialize)]
pub struct ReportSpec
{
	pub kind: String,
	pub json: crate::yaml::Value,
}

/// One generation of an imported controller run (parsed from the run's .out gen lines)
#[derive(Debug, Clone, Deserialize)]
pub struct ImportIteration
{
	pub iteration_num: i32,
	/// best fitness
	pub best_ce: f64,
	/// stable % of the best genome
	pub best_accuracy: Option<f64>,
	/// stable % of the offspring
	pub avg_accuracy: Option<f64>,
	/// err (degrees) of the best genome
	pub mean_attitude_error_deg: Option<f64>,
	pub patience_counter: Option<f64>,
	pub patience_max: Option<i32>,
	pub elapsed_secs: Option<f64>,
	pub stage: Option<String>,
	pub created_at: Option<String>,
}

/// One imported run (or lineage-gate) row, keyed by its sequence_order within the flow
#[derive(Debug, Clone, Deserialize)]
pub struct ImportExperiment
{
	pub name: String,
	pub experiment_type: ExperimentType,
	pub status: ExperimentStatus,
	pub started_at: Option<String>,
	pub ended_at: Option<String>,
	pub status_message: Option<String>,
	#[serde(default)]
	pub params: HashMap<String, crate::yaml::Value>,
	pub extra_metrics: Option<crate::yaml::Value>,
	pub best_accuracy: Option<f64>,
	#[serde(default)]
	pub iterations: Vec<ImportIteration>,
	#[serde(default)]
	pub reports: Vec<ReportSpec>,
}

/// POST /api/flows/import: one finished (or snapshot) controller experiment from runs.log, idempotent on
/// config.params.import_key. Terminal flow statuses only: an imported flow is never runnable.
#[derive(Debug, Clone, Deserialize)]
pub struct ImportFlowRequest
{
	pub name: String,
	pub description: Option<String>,
	pub config: FlowConfig,
	pub status: FlowStatus,
	pub created_at: Option<String>,
	pub started_at: Option<String>,
	pub completed_at: Option<String>,
	pub status_message: Option<String>,
	#[serde(default)]
	pub experiments: Vec<ImportExperiment>,
	#[serde(default)]
	pub reports: Vec<ReportSpec>,
}

/// What an import did (all zero on a re-import of unchanged data, apart from the counts)
#[derive(Debug, Clone, Serialize, Default)]
pub struct ImportOutcome
{
	pub flow_id: i64,
	pub created: bool,
	pub experiments: usize,
	pub iterations: usize,
	pub reports: usize,
	/// rows inserted, updated or deleted (0 = the re-import changed nothing)
	pub changed_rows: usize,
}

/// Real-time update message for WebSocket
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data")]
pub enum WsMessage
{
	/// Full state snapshot for new clients
	Snapshot(DashboardSnapshot),
	/// New iteration completed
	IterationCompleted(Iteration),
	/// Genome evaluations for an iteration
	GenomeEvaluations
	{
		iteration_id: i64,
		evaluations: Vec<GenomeEvaluation>,
	},
	/// Health check result
	HealthCheck(HealthCheck),
	/// Experiment status changed
	ExperimentStatusChanged(Experiment),
	/// Flow lifecycle events
	FlowStarted(Flow),
	FlowCompleted(Flow),
	FlowFailed
	{
		flow: Flow,
		error: String,
	},
	FlowCancelled(Flow),
	FlowQueued(Flow),
	/// Checkpoint events
	CheckpointCreated(Checkpoint),
	CheckpointDeleted
	{
		id: i64,
	},
	/// Gating run events
	GatingRunCreated(GatingRun),
	GatingRunUpdated(GatingRun),
}

/// Full dashboard state snapshot for new clients
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DashboardSnapshot
{
	pub current_experiment: Option<Experiment>,
	pub iterations: Vec<Iteration>,
	pub best_ce: f64,
	pub best_accuracy: f64,
}
