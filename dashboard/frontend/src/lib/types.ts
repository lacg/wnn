// TypeScript types matching Rust models (unified schema)

// =============================================================================
// Status types
// =============================================================================

export type FlowStatus = 'pending' | 'queued' | 'running' | 'paused' | 'completed' | 'failed' | 'cancelled'

export type ExperimentStatus =
	| 'pending'
	| 'queued'
	| 'running'
	| 'paused'
	| 'completed'
	| 'failed'
	| 'cancelled'

export type FitnessCalculator = 'ce' | 'harmonic_rank' | 'weighted_harmonic'

export type GenomeRole =
	| 'elite'
	| 'offspring'
	| 'init'
	// TS-specific roles
	| 'top_k'
	| 'neighbor'
	| 'current'

export type CheckpointType = 'auto' | 'user' | 'experiment_end'

export type PhaseStatus = 'pending' | 'running' | 'completed' | 'failed'

// =============================================================================
// Phase types (used by watcher for multi-phase experiment tracking)
// =============================================================================

export interface Phase
{
	id: number
	experiment_id: number
	name: string
	phase_type: string
	sequence_order: number
	max_iterations: number
	status: PhaseStatus
	started_at: string | null
	ended_at: string | null
}

// =============================================================================
// Flow types
// =============================================================================

export interface Flow
{
	id: number
	name: string
	description: string | null
	config: FlowConfig
	created_at: string
	started_at: string | null
	completed_at: string | null
	status: FlowStatus
	seed_checkpoint_id: number | null
	pid: number | null
	status_message: string | null
	/** Rows in the experiments table (GET /api/flows list only) */
	experiment_count?: number
}

// Flow-level configuration (normalized: experiments stored in experiments table, not here)
export interface FlowConfig
{
	template: string | null
	// eslint-disable-next-line @typescript-eslint/no-explicit-any
	params: Record<string, any>
	// Legacy: some older flows stored experiments inline in config
	experiments?: ExperimentSpec[]
}

export interface ExperimentSpec
{
	name: string
	experiment_type: 'ga' | 'ts' | 'grid_search' | 'graft' | 'ensemble' | 'controller_run' | 'lineage_gate'
	optimize_bits: boolean
	optimize_neurons: boolean
	optimize_connections: boolean
	params: Record<string, unknown>
}

// =============================================================================
// Experiment types
// =============================================================================

export type GatingStatus = 'pending' | 'running' | 'completed' | 'failed'

export interface GatingConfig
{
	neurons_per_gate: number
	bits_per_neuron: number
	threshold: number
}

export interface GatingResult
{
	genome_type: string  // 'best_ce', 'best_acc', 'best_fitness'
	ce: number
	acc: number
	gated_ce: number
	gated_acc: number
	gating_config: GatingConfig
}

export interface GatingResults
{
	completed_at: string | null
	genomes_tested: number
	results: GatingResult[]
	error: string | null
}

export interface GatingRun
{
	id: number
	experiment_id: number
	status: GatingStatus
	config: GatingConfig | null
	genomes_tested: number | null
	results: GatingResult[] | null
	error: string | null
	created_at: string
	started_at: string | null
	completed_at: string | null
}

export interface Experiment
{
	id: number
	flow_id: number | null
	sequence_order: number | null
	name: string
	status: ExperimentStatus
	fitness_calculator: FitnessCalculator
	fitness_weight_ce: number
	fitness_weight_acc: number
	tier_config: string | null
	context_size: number
	population_size: number
	pid: number | null
	last_iteration: number | null
	resume_checkpoint_id: number | null
	created_at: string
	started_at: string | null
	ended_at: string | null
	paused_at: string | null
	// Experiment type (e.g., "ga_neurons", "ts_bits")
	phase_type: string | null
	max_iterations: number | null
	current_iteration: number | null
	best_ce: number | null
	best_accuracy: number | null
	// Real-time status message (e.g., "Iter 3/50: source 2/10, 10/50 offspring")
	status_message: string | null
	// Architecture type
	architecture_type?: 'tiered' | 'bitwise' | 'ids' | 'controller'
	// Gating analysis
	gating_status: GatingStatus | null
	gating_results: GatingResults | null
	// Cluster architecture type (legacy, prefer architecture_type)
	cluster_type?: 'tiered' | 'bitwise'
	// Extra metrics (IDS: F1, FPR, confusion matrix; controller: see ControllerRunMetrics)
	extra_metrics?: IDSMetrics | null
	// Per-experiment params (lambda_sweep, controller run: see ControllerRunParams)
	params?: Record<string, unknown> | null
}

// =============================================================================
// IDS metrics types
// =============================================================================

export interface IDSMetrics
{
	accuracy: number
	f1_macro: number
	fpr?: number
	per_class_f1?: Record<string, number>
	per_class_recall?: Record<string, number>
	per_class_precision?: Record<string, number>
	confusion_matrix?: number[][]
	class_names?: string[]
}

// =============================================================================
// Iteration types
// =============================================================================

export interface Iteration
{
	id: number
	experiment_id: number
	phase_id?: number
	iteration_num: number
	best_ce: number
	best_accuracy: number | null
	avg_ce: number | null
	avg_accuracy: number | null
	// IDS metrics (null for LM experiments)
	best_f1: number | null
	best_fpr: number | null
	// Controller metric (null for IDS/LM): mean attitude error in degrees
	mean_attitude_error_deg?: number | null
	elite_count: number | null
	offspring_count: number | null
	offspring_viable: number | null
	fitness_threshold: number | null
	elapsed_secs: number | null
	// Delta and patience tracking
	baseline_ce: number | null
	delta_baseline: number | null
	delta_previous: number | null
	patience_counter: number | null
	patience_max: number | null
	candidates_total: number | null
	// Controller: phased_ga stage name for this gen (null for IDS/LM)
	stage?: string | null
	created_at: string
}

// =============================================================================
// Genome types
// =============================================================================

export interface Genome
{
	id: number
	experiment_id: number
	config_hash: string
	tiers_json: string
	total_clusters: number
	total_neurons: number
	total_memory_bytes: number
	created_at: string
}

export interface TierConfig
{
	tier: number
	clusters: number
	neurons: number
	bits: number
}

export interface TierStats
{
	tier_index: number
	cluster_count: number
	start_cluster: number
	end_cluster: number
	avg_bits: number
	avg_neurons: number
	min_bits: number
	max_bits: number
	min_neurons: number
	max_neurons: number
	total_neurons: number
	total_connections: number
}

export interface GenomeTier
{
	tier: number
	clusters: number
	neurons: number
	bits: number
}

export interface GenomeEvaluation
{
	id: number
	iteration_id: number
	genome_id: number
	position: number
	role: GenomeRole
	elite_rank: number | null
	ce: number
	accuracy: number
	fitness_score: number | null
	f1_macro: number | null
	fpr: number | null
	eval_time_ms: number | null
	created_at: string
	tiers_json?: string
}

// =============================================================================
// Health check types
// =============================================================================

export interface HealthCheck
{
	id: number
	iteration_id: number
	k: number
	top_k_ce: number
	top_k_accuracy: number
	best_ce: number | null
	best_ce_accuracy: number | null
	best_acc_ce: number | null
	best_acc_accuracy: number | null
	patience_remaining: number | null
	patience_status: string | null
	created_at: string
}

// =============================================================================
// Test Summary types
// =============================================================================

export type TestPoint = 'init' | 'final'
export type GenomeTestType =
	| 'best_ce'
	| 'best_acc'
	| 'best_f1'
	| 'best_fpr'
	| 'best_fitness'
	| 'best_overall_ce'
	| 'best_overall_acc'
	| `unigram_l${string}`  // lambda-sweep variants emitted by the server (e.g. 'unigram_l0.5')
	| 'ensemble'  // IDS-90 ensemble subset rows (stored 'ens_m<m>_<flows>'; never a single model)

export interface ThresholdResult
{
	f1: number
	fpr: number
	acc?: number
	threshold?: number
}

export interface PerClassEntry
{
	count: number
	predicted_attack: number
	rate: number  // recall for attack classes; FPR for Benign
}

export interface MulticlassPerClassEntry
{
	f1: number
	precision: number
	recall: number
	support: number
}

// Multiclass (ids_classification='multi') decode-mode payload. Each mode also
// carries f1/fpr compat aliases (f1 == macro_f1, fpr == benign_fpr) so the
// generic threshold-cell accessors keep working. Binary TWO-cluster rows
// (ids_classification='binary', ids_single_cluster=false; 16/10/2026) use the
// same payload; f1 stays the 2-class macro F1 (what single-cluster reports) and
// attack_f1 carries the attack-class F1.
export interface MulticlassModeResult
{
	acc: number
	benign_fpr: number
	ce: number
	macro_f1: number
	weighted_f1: number
	f1: number
	fpr: number
	tau?: number
	attack_f1?: number  // binary two-cluster only
	per_class: Record<string, MulticlassPerClassEntry>
	confusion: number[][]  // KxK, rows = true class in label-index order
}

export interface ThresholdMetadata
{
	// Binary threshold modes (absent on multiclass rows)
	train_cal?: ThresholdResult
	fixed_05?: ThresholdResult
	platt?: ThresholdResult
	beta?: ThresholdResult
	empirical?: ThresholdResult
	per_class?: Record<string, PerClassEntry>
	empirical_cumulative?: ThresholdResult
	val_cal?: ThresholdResult
	test_cal?: ThresholdResult  // Legacy — equals val_cal in 80/20 setup
	// Multiclass decode modes (absent on binary rows)
	argmax?: MulticlassModeResult
	margin_fixed0?: MulticlassModeResult
	margin_train_cal?: MulticlassModeResult
	margin_val_cal?: MulticlassModeResult
	// Binary two-cluster (K=2) only: macro-F1-optimal tau on train / val —
	// the single-cluster train_cal / val_cal twins (margin_val_f1 = val-calibrated;
	// at K=2 identical to margin_train_cal / margin_val_cal).
	margin_train_f1?: MulticlassModeResult
	margin_val_f1?: MulticlassModeResult
	// Per-class one-vs-rest calibrated argmax (fit on val under Protocol v2)
	argmax_platt?: MulticlassModeResult
	argmax_beta?: MulticlassModeResult
	// Per-class z-normalized decode (MCST support tiering; fit on val under Protocol v2)
	argmax_classnorm?: MulticlassModeResult
	margin_classnorm?: MulticlassModeResult
}

export interface TestSummary
{
	id: number
	flow_id: number | null
	experiment_id: number
	test_point: TestPoint
	genome_type: GenomeTestType
	genome_hash: string
	ce: number
	accuracy: number
	f1_macro: number | null
	fpr: number | null
	threshold_metadata: ThresholdMetadata | null
	// Logical + physical size of the validated genome (IDS-37); null on rows
	// written before worker ABI 17.
	footprint: TestFootprint | null
	created_at: string
}

/** What a validated genome costs — logical (copies included) AND physical
 *  (distinct neurons trained and held), always both. */
export interface TestFootprint
{
	logical_neurons: number
	physical_neurons: number
	logical_cells: number
	physical_cells: number
}

// =============================================================================
// Combined Test types (multi-stage end-to-end metrics)
// =============================================================================

export interface CombinedTestSummary
{
	id: number
	flow_id: number
	genome_type: GenomeTestType
	combined_ce: number
	combined_accuracy: number
	per_stage_ce: number[] | null
	per_stage_acc: number[] | null
	unigram_lambda: number | null
	created_at: string
}

// =============================================================================
// Checkpoint types
// =============================================================================

export interface BitwiseClusterStat
{
	cluster: number
	bits: number
	neurons: number
	connections: number
	memory_words: number
}

export interface GenomeStats
{
	num_clusters: number
	total_neurons: number
	total_connections: number
	bits_range: [number, number]
	neurons_range: [number, number]
	tier_stats?: TierStats[]
	cluster_stats?: BitwiseClusterStat[]
}

export interface Checkpoint
{
	id: number
	experiment_id: number
	iteration_id: number | null
	name: string
	file_path: string
	file_size_bytes: number | null
	checkpoint_type: CheckpointType
	best_ce: number | null
	best_accuracy: number | null
	genome_stats: GenomeStats | null
	created_at: string
	// Flow info (from joined experiment)
	flow_id?: number | null
	flow_name?: string | null
	// Optional fields used by checkpoints page
	is_final?: boolean
	final_fitness?: number | null
	final_accuracy?: number | null
	iterations_run?: number | null
	reference_count?: number
}

// =============================================================================
// Best Genome (Leaderboard)
// =============================================================================

export interface BestGenome
{
	id: number
	task_type: string
	stage: string
	metric: string
	genome_id: number
	genome_hash: string
	rank: number | null
	ce: number
	accuracy: number
	f1_macro: number | null
	fpr: number | null
	flow_id: number | null
	experiment_id: number | null
	threshold_mode: string
	hf_repo_id: string | null
	hf_exported_at: string | null
	created_at: string
	updated_at: string
	// Joined from genomes table
	tiers_json: string | null
	total_clusters: number | null
	total_neurons: number | null
	architecture_type_str: string | null
}

// =============================================================================
// Dashboard snapshot
// =============================================================================

export interface DashboardSnapshot
{
	current_experiment: Experiment | null
	iterations: Iteration[]
	best_ce: number
	best_accuracy: number
	// Phase tracking (sent by watcher when multi-phase experiments are active)
	phases?: Phase[]
	current_phase?: Phase | null
}

// =============================================================================
// WebSocket messages
// =============================================================================

export type WsMessage =
	| { type: 'Snapshot', data: DashboardSnapshot }
	| { type: 'IterationCompleted', data: Iteration }
	| { type: 'HealthCheck', data: HealthCheck }
	| { type: 'ExperimentStatusChanged', data: Experiment }
	| { type: 'PhaseStarted', data: Phase }
	| { type: 'PhaseCompleted', data: Phase }
	| { type: 'FlowStarted', data: Flow }
	| { type: 'FlowCompleted', data: Flow }
	| { type: 'FlowFailed', data: { flow: Flow, error: string } }
	| { type: 'FlowCancelled', data: Flow }
	| { type: 'FlowQueued', data: Flow }
	| { type: 'CheckpointCreated', data: Checkpoint }
	| { type: 'CheckpointDeleted', data: { id: number } }
	| { type: 'GatingRunCreated', data: GatingRun }
	| { type: 'GatingRunUpdated', data: GatingRun }

// =============================================================================
// Controller types (CTRL-124: read-only mirror of controller experiments)
// =============================================================================

/** One arm of a controller experiment (flow.config.params.arms[]). */
export interface ControllerArm
{
	id: string
	registry_arm?: string
	/** The arm's hypothesis. */
	what?: string
}

/** 'x of y': one arm over its seeds, one step of a pilot, or one IDS experiment over its seeds. */
export interface ProgressPart
{
	label: string
	unit: string
	done: number
	running: number
	failed: number
	total: number
	started_at?: string | null
	/** The longest items ran first, so an estimate from the pace so far is an upper bound */
	longest_first?: boolean
	/** Nothing works on this part now: the experiment waits for something else (a training) */
	waiting?: boolean
	/** seed -> status, when the part is counted in seeds */
	seed_states?: Record<string, string>
}

/** An experiment decided but not launched (the global 'planned' report). */
export interface PlannedExperiment
{
	story: string
	log_tag: string
	title: string
	waits_for: string
	progress: ProgressPart[]
}

/** One arm's all-in read: the table's own cells. */
export interface ArmResult
{
	arm: string
	n: string
	stable?: string
	err?: string
	pos?: string
	succ?: string
}

/** flow.config.params of a controller flow (all fields optional on the wire). */
export interface ControllerFlowParams
{
	architecture_type: 'controller'
	imported?: boolean
	import_key?: string
	log_tag?: string
	story?: string
	prereg?: string
	parent_arm?: string
	abi?: number | null
	seeds?: number[]
	end_note?: string
	arms?: ControllerArm[]
	/** Seed-aggregated progress: one part per arm (or per pilot step) */
	progress?: ProgressPart[]
	/** The arms' rows of the standard all-in table, mean over every finished seed of the story (cells as printed) */
	results?: ArmResult[]
	/** One line the page shows where the results would be (e.g. a sealed pilot) */
	note?: string
	controller_spec?: Record<string, unknown>
	/** The experiment's status as runs.log reads it ('running' while a run flies); flow.status stays terminal */
	log_status?: FlowStatus
}

/** experiments.params for a controller run row. */
export interface ControllerRunParams
{
	tag?: string
	arm?: string
	seed?: number
	log_tag?: string
	abi?: number | null
	what?: string
	attempt?: number
	/** 'run' (START), 'recalc' (a RECALC-START re-pick), or a pilot row: 'step', 'gate' (a pre-check, not a flight), 'matrix' */
	kind?: string
	/** a runs.log VOID line voided this attempt (status 'cancelled', the VOID line as status_message) */
	void?: boolean
}

/** experiments.extra_metrics for a controller run row (END-line fields). */
export interface ControllerRunMetrics
{
	rc?: number | null
	stable?: number | null
	stable_sd?: number | null
	err?: number | null
	err_sd?: number | null
	steady?: number | null
	steady_sd?: number | null
	alt?: number | null
	pos?: number | null
	pos_hold?: number | null
	dz_hold?: number | null
	stable_fail?: number | null
	n_eps?: number | null
	maxrss_gb?: number | null
	wall_min?: number | null
	genome?: string | null
	end_note?: string | null
}

/** A stored report document (flow_reports row; YAML, WNN-13). `json` may arrive parsed or as a YAML string. */
export interface FlowReport
{
	id: number
	flow_id: number | null
	experiment_id: number | null
	kind: string
	json: unknown
	created_at: string
}

/** A column group: a header cell above the header spanning `span` columns from `start`. */
export interface ReportColumnGroup
{
	name: string
	start: number
	span: number
}

export type ReportRowKind = 'ref' | 'body' | 'foot' | 'tail'

export interface ReportTextBlock
{
	type: 'text'
	text: string
}

export interface ReportTableBlock
{
	type: 'table'
	style?: 'plain' | 'box' | 'pair'
	title?: string
	caption?: string[]
	groups?: ReportColumnGroup[]
	header: string[]
	rows: string[][]
	row_kinds?: ReportRowKind[]
	/** Row indices preceded by a rule. */
	rules?: number[]
	notes?: string[]
}

export type ReportBlock = ReportTextBlock | ReportTableBlock

/** Generic table document (report kinds allin, track, stage_table). */
export interface ReportDocumentData
{
	kind?: string
	blocks: ReportBlock[]
}

/** runs_log report: the flow's runs.log lines. */
export interface RunsLogLine
{
	ts?: string | null
	text: string
}
