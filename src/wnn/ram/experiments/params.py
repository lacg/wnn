"""
Flow-parameter registry + ingestion validation (task 3.2,
docs/ARCHITECTURE_REVIEW_2026-06.md).

The dashboard sends flows.config_json.params as a free-form dict; before this
module, ~50 scattered `.get(key, default)` reads meant a typo'd key silently
fell back to a default — invisible, and defaults DIFFERED between read sites
(ids_k_folds 5 vs 1; min_bits 10 vs 4 per architecture branch).

`validate_flow_params()` is called once at worker ingestion:
- WARNS LOUDLY on unknown keys (typos no longer vanish). Warning, not error —
  rejecting would break live dashboards on a registry gap; the log line makes
  the gap visible so it gets added.
- logs the subset of params that were explicitly provided (the run's
  effective config, for reproducibility).

KNOWN_PARAMS is the single registry. When adding a `.get()` read anywhere in
worker/flow, add the key here — unknown-key warnings in worker logs are the
reminder.
"""

# Every key legitimately read from flows.config_json.params (worker.py,
# flow.py, experiment.py). Grouped by domain for maintainability.
KNOWN_PARAMS: frozenset[str] = frozenset({
	# Core architecture/search
	"architecture_type", "num_clusters", "context_size", "memory_mode",
	"ids_coverage_aware", "ids_tier_bits_rule", "ids_suppress_negatives",
	# ids_write_rule (16/10/2026, worker ABI 19): "lattice" (default — BINARY
	# one-shot Set / TERNARY-PLN TRUE-wins lattice, bit-identical) | "vote"
	# (MAJORITY VOTE: signed class-weighted tally per cell, committed by sign).
	# BINARY/TERNARY/PLN only — "vote" on a QUAD-family mode is rejected.
	"ids_write_rule",
	# ids_vote_share (09/11/2026, IDS-56, worker ABI 28): float theta in (0, 0.5]
	# on a 1/100 grid, ONLY with ids_write_rule="vote" (raises otherwise). The
	# MIN-SHARE vote: an own-class visit weighs (1 - theta), any other theta
	# (times the class weight); TRUE iff the tally is > 0. Absent/None/0.5 = the
	# plain vote (bit-identical). docs/ids55_family_fix_decomposition.md Lever B.
	"ids_vote_share",
	# ids_two_cluster_fitness_f1 (16/10/2026, worker ABI 20): "macro" (default —
	# the 2-class macro F1, bit-identical) | "attack" (the attack class's F1)
	# feeds the GA fitness + patience of a binary TWO-cluster search. Rejected
	# (non-default) on single-cluster, multiclass and hierarchical flows.
	"ids_two_cluster_fitness_f1",
	# ids_offspring_folds (16/10/2026, worker ABI 20): "all" (default — every GA /
	# TS genome, offspring and immigrants included, is scored as the K-fold CV
	# mean, the paper's protocol; needs ids_kfold_per_gen == ids_k_folds) |
	# "phase" (legacy, bit-identical: offspring/immigrants/neighbours on ONE
	# phase-fixed fold; hierarchical stages single-fold).
	"ids_offspring_folds",
	# ids_fold_rotation (23/11/2026, IDS-76, worker ABI 30): bool, default false
	# (today's fixed folds, bit-identical). true = the K-fold partition of the
	# TRAIN rows is re-drawn every GA generation (Rust, stratified, seeded by the
	# flow seed + generation; generation 0 = today's partition) and the carried
	# elites + incumbent are re-scored on it. Still CV: train on 4, score the 5th.
	# Needs ids_offspring_folds="all", in-memory storage, flat classification,
	# fitness_aggregation="desirability". Steers the search only (not in the
	# test-cache key).
	"ids_fold_rotation",
	# ids_neuron_cache (29/11/2026, worker ABI 31): bool, default false (today's
	# path, bit-identical). true = the K-fold GA fitness keeps, per (neuron,
	# occurrence ordinal, fold), one bit per held-out row and trains only the
	# neurons no earlier call trained; every genome is scored from those bits by
	# the production scorer — SAME results, fewer train dispatches. Refused (never
	# a silent uncached run) outside the proven scope: memory_mode BINARY,
	# ids_write_rule="vote", 2+ clusters, flat classification, in-memory storage,
	# ids_k_folds > 1, neuron_sample_rate < 1, no coverage-aware scoring / fold
	# rotation / receptive fields, and ONE sparse bit width for the whole flow:
	# min_bits == max_bits > 12, bits_grid = [that width], no optimize_bits or
	# genesis experiment (ga_joint_mutation / a blending ga_crossover_bits are fine
	# at one width). Steers nothing (not in the test-cache key).
	"ids_neuron_cache",
	# ids_neuron_cache_gb: float GB, default 4.0 — byte cap of the cached bits
	# (least-recently-used entries dropped past it). Only with ids_neuron_cache.
	"ids_neuron_cache_gb",
	# ids_calib_sample (02/11/2026, worker ABI 24): int rows. The single-cluster
	# binary SEARCH fitness calibrates each genome x fold decision threshold on a
	# FIXED stratified subsample of the fold's train rows (by target and, where
	# the dataset has it, attack category; keyed on the flow seed + fold; drawn
	# in Rust, adaptive/calib_sample.rs) instead of every row — ~72% of cicids
	# scoring time. Absent / 0 / >= rows = every row (bit-identical). Validation
	# thresholds (train_cal, val_cal, platt, beta, empirical*) never subsample.
	# Rejected (non-zero) on two-cluster, multiclass and hierarchical flows.
	"ids_calib_sample",
	# ids_search_threshold (18/12/2026, IDS-98 fix 2; single-cluster worker ABI 37, binary
	# two-cluster ABI 38): "train_calib" (default — today's search threshold: single-cluster
	# swept on the K-1 train folds, fitness-weighted when fitness_weight_* are set; two-cluster
	# the argmax = benign-margin tau 0; bit-identical) | "heldout_f1opt" (single-cluster: each
	# genome x fold threshold = the F1-optimal one, F1 only, on that fold's held-out scores,
	# ce/acc/f1/fpr all computed there; two-cluster: tau = the margin_val_cal rule, 2-class
	# macro-F1 optimum, on that fold's held-out margins, acc/f1/fpr at tau, CE unchanged).
	# Binary K-fold flows only (ids_classification="binary", ids_k_folds > 1,
	# ids_offspring_folds="all", in-memory cache, no ids_calib_sample); genesis phases
	# refused. Search-only (not in the test-cache key).
	"ids_search_threshold",
	# ids_cell_trainer (12/12/2026, WNN-15 b, worker ABI 36): "supervised" (default —
	# today's label writes, bit-identical) | "reward_refine" (supervised, then the
	# ram_core::learn reward-write rule over the SAME train rows as a cost-aware
	# refinement pass; K-fold CV / TEST protocol unchanged). QUAD_WEIGHTED / BINARY,
	# flat classification, in-memory cache; refused with ids_neuron_cache and genesis
	# phases. Pinned in the test-cache key ("rw=", only when on).
	"ids_cell_trainer",
	# ids_rw_* (only with ids_cell_trainer="reward_refine", refused as inert otherwise):
	# ids_rw_cost = flat K x K cost list, row = true class, column = predicted (absent =
	# symmetric 1 - I; binary [0, false_alarm, miss, 0]); the rule's budget and knobs
	# (strategies/learn/reward_refine_config.py defaults): iterations 4, pairs 32, rows per
	# episode 256, eps 0.05, kappa 2, w_scale 1.0, w_max 4, write_cap 0.01, seed = flow seed.
	"ids_rw_cost", "ids_rw_iterations", "ids_rw_pairs", "ids_rw_rows", "ids_rw_eps",
	"ids_rw_kappa", "ids_rw_w_scale", "ids_rw_w_max", "ids_rw_write_cap", "ids_rw_seed",
	# max_bit_delta: wired 08/11/2026 (IDS-54, worker ABI 26) — before, only the
	# Python mutate read it; the Rust GA/TS search derived its own delta. Now
	# FlowConfig -> evaluator._max_bit_delta -> search_offspring/_neighbors ->
	# ram_core MutationConfig.max_bit_delta. 0 = auto (10% of min+max).
	"min_bits", "max_bits", "min_neurons", "max_neurons", "max_bit_delta",
	"neuron_sample_rate", "sparse_threshold", "seed",
	# GA / TS / SA / grid
	"population_size", "ga_generations", "ts_iterations", "neighbors_per_iter",
	# mutation_rate: wired 08/11/2026 (IDS-54) -> ExperimentConfig -> GAConfig /
	# TSConfig.mutation_rate (default 0.1 = the OptimizationConfig default).
	"patience", "check_interval", "mutation_rate", "magnitude_aware_patience",
	"random_search",
	"neurons_grid", "bits_grid", "grid_top_k", "grid_source", "top_m",
	"cluster_crossover_ratio", "pool_shuffle_ratio", "assortative_mating_ratio",
	# IDS-26 GA knobs (11/10/2026), all default OFF (absent = bit-identical GA):
	# ga_dedupe_neurons (bool), immigrant_fraction (float), ga_joint_mutation (bool).
	"ga_dedupe_neurons", "immigrant_fraction", "ga_joint_mutation",
	# ga_dedupe_fill (bool, default True): False = deduped children keep only their
	# distinct neurons (may shrink, floored at max(min_neurons, 1)). Needs ga_dedupe_neurons.
	"ga_dedupe_fill",
	# ga_crossover_bits (str, default "inherit"): crossover child width rule —
	# "blend_neuron" / "blend_cluster" draw the width U[min, max] of the parents'.
	"ga_crossover_bits",
	# max_neurons_total (int, default None): cap on the genome's SUM of neurons over
	# all clusters (max_neurons caps each cluster). Over-budget grid cells are excluded;
	# GA/TS genomes shrink every cluster in proportion (Rust neuron_budget.rs).
	"max_neurons_total",
	# max_neurons_per_cluster (list[int], default None): one neuron cap per cluster
	# (cluster 0 first) used instead of max_neurons by the grid, GA, TS and SA;
	# min_neurons stays global, max_neurons_total still applies on top. Validated
	# (one cap per cluster, min_neurons <= cap <= max_neurons, max(caps) ==
	# max_neurons); refused with neurons_grid / ids_tier_sizing. Rule + grid
	# shapes: wnn/ram/strategies/connectivity/neuron_caps.py.
	"max_neurons_per_cluster",
	"adaptation_iterations", "genesis_mode", "start_from_experiment",
	# Fitness
	"fitness_calculator", "fitness_percentile", "min_accuracy_floor",
	"fitness_weight_ce", "fitness_weight_acc", "fitness_weight_f1", "fitness_weight_fpr",
	# Rank-combine step (20/08/2026): harmonic (the banked WHM) | arithmetic | zscore.
	# Absent means harmonic, so every flow queued before this key stays comparable.
	"fitness_aggregation", "fitness_zrank_clamp",
	# DEPRECATED 27/08/2026: the CE anchor is now derived automatically per task
	# (ram_core NORMALIZED_CE_ANCHOR x the task's own base-rate entropy). Kept
	# registered ONLY so the 875 flows that carry it keep ingesting; nothing
	# reads it — ingestion logs "DEPRECATED and not applied" (inert_params.py).
	"fitness_ce_anchor_normalized",
	"fitness_f1_anchor", "fitness_acc_anchor",
	"threshold_start", "threshold_step",
	# Data partitioning
	"train_parts", "eval_parts", "full_train_parts", "full_eval_parts",
	# Tiers / stages (LM multistage + tiered)
	"tier_config", "tier0_only", "optimize_tier0_only",
	# Read at cli.py:353 (params.get("phase_order", "neurons_first")) and carried
	# by 5,670 flows (all default). Applied at flow CREATION (it orders the
	# experiment rows); ingestion refuses a non-default value whose rows do not
	# follow it (inert_params.enforce_phase_order, IDS-54).
	"phase_order",
	"num_stages", "stage_k", "stage_mode", "stage_context_size",
	"stage_cluster_type", "stage_min_bits", "stage_max_bits",
	"stage_min_neurons", "stage_max_neurons", "stage_neurons_grid", "stage_bits_grid",
	"tiered_neurons_grid", "tiered_bits_grid",
	"bigram_lambda", "unigram_lambda", "label_smoothing",
	"invalid_mode", "flip_labels",
	# IDS
	# ids_arch_type: REMOVED 08/11/2026 (IDS-54) — copied into an unread field;
	# "tiered" accepted with a note, "bitwise" REFUSED (inert_params.py).
	"ids_dataset", "ids_split", "ids_classification",
	"ids_n_bits", "ids_rest_bits", "ids_auto_max_bits", "ids_raw",
	"ids_num_parts", "ids_k_folds", "ids_kfold_per_gen", "ids_val_fraction",
	"ids_single_cluster", "ids_feature_selection", "ids_invalid_encoding",
	# MCST support tiering (27/08/2026): per-class neuron/bits centres from
	# train supports; classnorm decode modes are UNCONDITIONAL (no param —
	# same reasoning as the automatic CE anchor: a choice is a thing that
	# gets chosen wrong).
	"ids_tier_sizing", "ids_tier_neuron_cap", "ids_tier_bits_min", "ids_tier_bits_max",
	"ids_fitness_weight_f1", "ids_fitness_weight_fpr",
	"ids_streaming", "ids_streaming_chunk_size",
	# ids_encoding_dedupe (08/11/2026, IDS-52): "off" (default — bit-identical
	# encoding) | "on": the thermometer keeps only thresholds whose bit is
	# non-constant and distinct on the TRAIN partition (per-feature width shrinks
	# to what the feature's values support), drops features left with no
	# informative bit, and drops exact-duplicate feature columns (train only).
	# Pinned in the test-cache key. Refused with ids_streaming.
	"ids_encoding_dedupe",
	# ids_cut_method (20/11/2026, IDS-70): "quantile" (default — the thermometer's
	# own quantile cuts, bit-identical) | "info_gain_mc" (IDS-63 variant E:
	# best-first information-gain cuts vs the attack classes, same total bit
	# budget, categoricals as a thermometer over train attack-rate rank) |
	# "info_gain_mdl" (22/11/2026, IDS-72: the info_gain_mc search with no budget —
	# each split must pass the Fayyad-Irani MDLP test, so the data sets the total) |
	# "xgb_splits" (variant B: every split threshold of a train-fit XGBoost on the
	# numeric features). Fitted on the TRAIN partition only, seeded by the flow
	# seed. Pinned in the test-cache key ("cut="). Refused with ids_streaming and
	# feature_selection top20_split; with ids_encoding_dedupe="on" the cuts are
	# fitted first, then deduped (IDS-73, d4556ddc).
	"ids_cut_method",
	# ids_feature_ranking (08/11/2026, IDS-53): "legacy" (default — the
	# TOP20_RF_FEATURES constants, byte-identical) | "train_only" (the top-N
	# re-derived on the flow's OWN train split; wnn/ids/feature_ranking.py,
	# versioned files under wnn/ids/feature_rankings/). The legacy lists were
	# ranked on partitions holding 76% (cicids) / 84% (ciciot) of today's
	# random_3way test/val. Pinned in the test-cache key ("fr=").
	"ids_feature_ranking",
	# ids_receptive_fields (08/11/2026, worker ABI 27): "off" (default — no
	# projection, no RNG draw, bit-identical) | "family": every neuron holds at
	# most floor(ids_rf_cross x bits) connections outside its feature FAMILY
	# (versioned maps wnn/ids/feature_families/v2/<dataset>.yaml; a neuron's family
	# = the family holding the majority of its connections, a fresh neuron draws
	# one by its connections' families). Enforced in Rust after every GA/TS/genesis
	# operator and in Python on every grid / init / immigrant genome. IDS port of
	# the controller's CTRL-45. Pinned in the test-cache key ("rf=").
	# ids_rf_cross (float in [0, 0.5), default 0.2): the out-of-family share;
	# refused when set with receptive fields off.
	"ids_receptive_fields", "ids_rf_cross",
	# ids_connectivity_prior (11/12/2026, worker ABI 35, Plane IDS-97): "off" (default —
	# every fresh input bit drawn uniformly, bit-identical) | "rf_importance_train":
	# every fresh input bit (grid genomes, GA init + immigrants, every GA/TS mutation
	# and crossover refill) is drawn with probability proportional to its Random-Forest
	# impurity importance (RandomForestClassifier, 100 trees, random_state = the flow
	# seed, binary labels) fitted on the 80 % TRAIN rows only (never val/test), plus a
	# fixed 1e-7 floor; distinct bits within a neuron. Fixed, NOT tunable: no sharpness /
	# mix / top-k knob. | "rf_importance_train_shuffled": the same importance values
	# permuted over the bits (seed = flow seed ^ 0x53485546) — same sharpness, wrong bits,
	# the control arm. Scope: train-wide (genomes are shared by all K folds, so a per-fold
	# prior cannot exist); wnn/ids/connectivity_prior_fit.py. Pinned in the test-cache key ("cp=").
	"ids_connectivity_prior",
	# IDS-86 focused graft (30/11/2026, worker ABI 33; docs/ids_focused_graft_phase_design.md
	# §5): a last phase "graft" grafts TTL-anchored, stratum-focused neurons into the GA
	# winners, (W, q) per stratum searched on the 5-fold TRAIN CV (VAL-free), then reported
	# through the after-graft test checkpoint. ids_graft_strata_map "off" (default — no graft
	# object, no RNG draw, bit-identical) | "strata_v1" | "strata_t1" (IDS-87b, unswt TRAIN-derived)
	# | "strata_v2wide" (IDS-88) | "strata_x1" (IDS-95 cicids/ciciot, range rules)
	# | "strata_train_only_v1" (IDS-201, UNSW with the train-only top 20); graft_settings.STRATA_MAPS. Every other ids_graft_* key is
	# refused with the map off. ids_graft_source_flow: graft a COMPLETED flow's GA winners
	# (read-only; the new flow holds only the graft phase).
	"ids_graft_strata_map", "ids_graft_strata", "ids_graft_bit_rule", "ids_graft_widths", "ids_graft_qs",
	"ids_graft_search", "ids_graft_coarse_widths", "ids_graft_refine", "ids_graft_fine_step",
	"ids_graft_fine_radius", "ids_graft_select", "ids_graft_anchor_bits", "ids_graft_fpr_margin",
	"ids_graft_replace_rule", "ids_graft_pool", "ids_graft_seed", "ids_graft_source_flow",
	# IDS-87 B1-a: the fine pass's width step (default = ids_graft_fine_step, the q step).
	"ids_graft_fine_step_w",
	# IDS-89 (b): per stratum a {feature: n} dict ({} = none): each focused neuron draws up to n
	# of its non-anchor bits from that feature's bits in its source pool (TRAIN-fitted for
	# "focused"), the rest uniformly. Absent (default) = the IDS-86..88 draw, byte for byte.
	"ids_graft_feature_quota",
	# IDS-90 fixed-rule ensemble (03/12/2026, Python-only; ensemble_settings.py): a flow whose ONLY
	# phase is "ensemble" pools the final best_f1 genome of each COMPLETED flow in
	# ensemble_member_flows (its last completed phase; members FIXED by rule, never chosen on VAL).
	# ensemble_combine "mean_score" (default; mean K-vector score, then the single-model Rust decode,
	# tau on VAL). Every non-empty subset of the members (sizes m = 1..n) gets its own TEST row.
	# Every other ensemble_* key is refused without ensemble_member_flows.
	"ensemble_member_flows", "ensemble_combine",
	# decode_mode: REMOVED 08/11/2026 (IDS-54) — never read; "argmax" accepted
	# with a note, anything else REFUSED (inert_params.py).
	"ids_encoded_storage", "ids_encoded_storage_dir", "ids_memmap_prefetch",
	"balance_classes", "class_weight_multiplier", "undersample_majority",
	"reweight_rounds", "reweight_max_boost",
	# Leaderboard seeding
	"seed_from_leaderboard", "seed_leaderboard_count", "seed_leaderboard_metric",
	"seed_leaderboard_stage", "seed_leaderboard_task_type",
	# Env-forwarded knobs (worker maps these to WNN_* env vars)
	"wnn_batch_size", "wnn_grid_search_parallel", "wnn_hybrid_speed_ratio",
	"wnn_no_metal", "wnn_num_threads", "wnn_order_independent_train",
	# Controller (drone) flows — the shape/episode keys wnn.control.flow_adapter
	# builds (ADAPTER_KEYS; registered 08/11/2026, they tripped the UNKNOWN warning).
	"controller_num_motors", "controller_levels_per_motor", "controller_bits_per_feature",
	"controller_input_window_k", "controller_state_neurons", "controller_state_bits",
	"controller_output_bits", "controller_delta_control",
	"controller_eval_episodes", "controller_steps", "controller_tilt_deg",
	"controller_disturbance_level",
	"controller_memory_mode",  # ABI 12 granularity ablation (QUAD_WEIGHTED/TERNARY/BINARY)
	# Scope C stage 1 (13/08/2026): the vertical channel. Registered here so a
	# dashboard-launched controller flow can carry them; the phased_ga CLI takes
	# the same knobs as --translation / --obs-* / --fit-weight-alt.
	"controller_translation",         # integrate vertical dynamics in the sim
	"controller_obs_collective_cmd",  # feature: commanded collective from the outer loop
	"controller_obs_alt_err",         # feature: altitude error (target − z)
	"controller_obs_vz",              # feature: vertical velocity
	"controller_fit_weight_alt",      # reward weight on altitude error (sweep, never guessed)
	# Scope C stage 2 (14/08/2026): the horizontal channel, same rationale.
	"controller_obs_pos_err_xy",      # feature: horizontal position error (target − p), world frame
	"controller_obs_vel_xy",          # feature: horizontal velocity
	"controller_xy_offset",           # plant: max |initial xy offset| in m (0 ⇒ axis disarmed)
	"controller_fit_weight_pos",      # reward weight on radial position error (sweep, never guessed)
	# ABI 32 (31/10/2026): the real-life plant + G5, same knobs as phased_ga
	# --imu-specific-force/--imu-inclinometer, --rotor-drag/--no-rotor-drag,
	# --obs-att-estimator, --att-err-ref.
	"controller_imu_specific_force",  # plant: accelerometer reads specific force (default with translation)
	"controller_rotor_drag",          # plant: linear rotor drag k_d (1/s)
	"controller_obs_att_estimator",   # feature source: Mahony-estimated attitude (default with specific force)
	"controller_att_err_ref",         # scoring: attitude error vs level | tilt (position-loop reference)
	# ABI 38 (CTRL-27): the cascade controller, same knobs as phased_ga --output-mode /
	# --ctbr-rate-max / --ctbr-coll-max / --ctbr-gamma. The flow adapter reads
	# controller_output_mode and REFUSES "ctbr" (its EpisodeConfig carries no airframe
	# firmware cascade to be the inner loop); the CLI is the cascade's entry point.
	"controller_output_mode",         # "pwm" (motor-level) | "ctbr" (cascade)
	"controller_ctbr_rate_max",       # [p, q, r] body-rate range (rad/s)
	"controller_ctbr_coll_max",       # collective-deviation range (pwm)
	"controller_ctbr_gamma",          # [T, p, q, r] per-bank alphabet gamma
	"controller_ctbr_delta_law",      # ablation: delta-law decode instead of absolute
	# CTRL-38 (ABI 41): the cascade input blocks, same knobs as phased_ga --obs-rate-i /
	# --obs-cascade-dhat. Cascade-only, so the flow adapter REFUSES them (it refuses ctbr).
	"controller_obs_rate_i",          # cascade feature: inner rate PID integrator I/i_limit (+3)
	"controller_obs_cascade_dhat",    # cascade feature: the mpcof teacher's d̂ observer (+3)
	# Specialist programme (14/08/2026)
	"controller_conn_policy",         # connection-creation policy: spread | min1 | min2 | min3 (flow adapter; framed1 = CLI only)
	"controller_output_full_window",  # arm D: output layer samples ALL k frames, not just t-0
	"controller_frame_stride",        # K-window shifts every N pushes (spans N*K steps; 1 = legacy)
	# CTRL-45 (ABI 44): phased_ga --receptive-fields / --rf-cross. CTBR/decouple-only, so
	# the flow adapter REFUSES them (it builds motor-level PWM controllers only).
	"controller_receptive_fields",    # off | axis — output neurons keep to their bank's axis family
	"controller_rf_cross",            # cross-family connection budget, fraction of width
	# CTRL-48 (ABI 45): phased_ga --calib-episodes/--calib-regime/--calib-ladder,
	# --drop-features/--drop-constant-features, --obs-cascade-dhat-residual. The flow
	# adapter builds none of them (no training-cascade sampler, motor-level only): REFUSED.
	"controller_calib_episodes",      # thermometer calibration episodes (10 = ABI 44)
	"controller_calib_regime",        # flown | train_mix
	"controller_calib_ladder",        # quantile | centred
	"controller_drop_features",       # comma-separated layout names no connection may land on
	"controller_drop_constant_features",  # exclude features measured constant at calibration
	"controller_obs_cascade_dhat_residual",  # cascade feature: unabsorbed d̂ (+3)
	# ABI 62 (CTRL-69): phased_ga --obs-rate-i-axes / --obs-rate-err[-tau|-axes] — the
	# cascade's model-free rate-loop inputs. Cascade-only: the flow adapter REFUSES them.
	"controller_obs_rate_i_axes",       # rate-I axis subset (roll,pitch,yaw)
	"controller_obs_rate_err",          # cascade feature: rate-loop tracking error, LPF (+1/axis)
	"controller_obs_rate_err_tau",      # its one-pole time constant (s)
	"controller_obs_rate_err_axes",     # its axis subset (roll,pitch,yaw)
	# CTRL-46 (ABI 46): phased_ga --write-rule/--vote-share, --dagger-label-attitude,
	# --obs-att-bias-pred. The flow adapter builds none of them (no DAgger write rule,
	# no estimator plant): REFUSED by _refuse_unbuilt_keys.
	"controller_write_rule",          # last | vote (the IDS ids_write_rule vocabulary)
	"controller_vote_share",          # vote min-share θ in (0, 0.5], 1/100 grid
	"controller_dagger_label_attitude",  # true | estimate — the DAgger label's attitude
	"controller_obs_att_bias_pred",   # +2 features: onboard Mahony-bias prediction
	"controller_yaw_centred_ladder",  # ARM 2: yaw-error inputs on a 0-edged centred ladder
	"controller_yaw_integral_leak",   # ARM 3: separate leak for the yaw integral inputs
	# Trainer tilt curriculum (27/09/2026): phased_ga --rg-easy-tilt-deg / --rg-full-tilt-deg.
	"controller_rg_easy_tilt_deg",    # DAgger round-0 initial-tilt bound (deg; default 8)
	"controller_rg_full_tilt_deg",    # DAgger last-round + checkpoint-eval tilt (deg; default 30)
	# 09/11/2026 (docs/ctrl_dres_failures.md #3/#4): phased_ga --select-tail/--select-tail-deg
	# and --train-xy-offset/--train-init-vxy (ABI 48). Not built by the flow adapter:
	# REFUSED by _refuse_unbuilt_keys like the other phased_ga-only keys.
	"controller_select_tail",         # off | near_fail | p99 — stage-select tail term
	"controller_select_tail_deg",     # near_fail bound (deg, in (0, 5); default 4)
	# 10/11/2026 (docs/ctrl_select_tail_prereg.md): phased_ga --val-units. Phased_ga-only,
	# REFUSED by _refuse_unbuilt_keys like the select_tail keys.
	"controller_val_units",           # stage-select val units per candidate (default 5)
	# CTRL-118 (05/12/2026): phased_ga --stage-select-dedupe. Phased_ga-only, REFUSED by
	# _refuse_unbuilt_keys like the select_tail keys.
	"controller_stage_select_dedupe", # off | on — rank a genome listed by 2 stages once
	# CTRL-120 (05/12/2026): phased_ga --ga-dedupe-population. Phased_ga-only, REFUSED by
	# _refuse_unbuilt_keys (not an ADAPTER_KEYS entry).
	"controller_ga_dedupe_population", # off | on — one copy per fingerprint in GA populations
	"controller_train_xy_offset",     # DAgger trainer xy start bound (m; None = xy_offset)
	"controller_train_init_vxy",      # DAgger trainer initial v_xy bound (m/s; default 0)
	# Block 10 (14/11/2026, docs/ctrl48_block10_levers_spec.md, ABI 51): phased_ga
	# --obs-tilt-ref-err/--tilt-err-ladder (L1), --obs-yaw-trim-err (L2y), --alt-integral
	# (L3). Phased_ga-only: REFUSED by _refuse_unbuilt_keys like the keys above.
	"controller_obs_tilt_ref_err",    # L1: roll/pitch error vs the tilt reference, bias-corrected
	"controller_tilt_err_ladder",     # L1 ladder: dense | quantile
	"controller_gyro_z_ladder",       # CTRL-71: dense = fixed gyro_z rate cuts (phased_ga-only, refused here)
	"controller_gyro_xy_ladder",      # CTRL-75: dense = fixed gyro_x/y rate cuts (phased_ga-only, refused here)
	"controller_yaw_err_outer_cut",   # CTRL-76: fixed outer yaw-error cut, deg (phased_ga-only, refused here)
	"controller_yaw_integral_ladder", # CTRL-79: dense = fixed yaw_err_i cuts (phased_ga-only, refused here)
	"controller_track_input_range",   # CTRL-107: fixed physical-range ladder on the ev/ar tracking rows (phased_ga-only, refused here)
	"controller_input_outer_range",   # CTRL-128: outer cuts of abp/pos/vel/ev/ar rows reach the physical range (phased_ga-only, refused here)
	"controller_dense_inner_cuts",    # CTRL-149: new values for the fixed inner cuts of the gyro_xy / tilt dense ladders (phased_ga-only, refused here)
	"controller_rf_twin_share",       # CTRL-150 (ABI 96): outer-twin rows open to a share F of each axis bank's output neurons (phased_ga-only, refused here)
	"controller_ctbr_absolute_banks", # CTRL-155 A1 (ABI 101): CTBR banks T,R,P,Y decoded absolutely under the delta law (phased_ga-only, refused here)
	"controller_obs_ctbr_sp_prev",    # CTRL-155 A2 (ABI 101): the student's previous CTBR setpoint per bank as input (phased_ga-only, refused here)
	"controller_obs_mid_twins",       # CTRL-157/158 (ABI 101): mid-range twins of gyro / att / pos rows, fixed ladder inside (C, B) (phased_ga-only, refused here)
	"controller_track_T_dist",        # CTRL-107 lever 2 (ABI 83): TRAIN period distribution loguniform|freq|fastmix:P:LO:HI (phased_ga-only, refused here)
	"controller_track_att_ref",       # CTRL-117 (ABI 85): G5 tracking attitude-error reference led|now (phased_ga-only, refused here)
	"controller_track_val_T",         # CTRL-121: stage-select VAL figure periods "3.5,5.5" (selection only; phased_ga-only, refused here)
	"controller_obs_yaw_trim_err",    # L2y: yaw error vs the trim-shifted target
	"controller_obs_yaw_trim_err_p",  # L2y' (ABI 52): proportional-only trim shift, raw integral
	"controller_obs_yaw_from_att_est",
	"controller_obs_yaw_lead",      # ABI 64 (CTRL-80): yaw lead input yaw_err - tau*gyro_z (phased_ga-only, refused here)
	"controller_obs_yaw_lead_tau",  # ABI 64 (CTRL-80): its tau, s (default 0.10)
	"controller_motor_lag_down_s",  # ABI 65 (CTRL-86 S1): motor-lag spin-down settling time, s (phased_ga-only, refused here)
	"controller_pwm_min",           # ABI 65 (CTRL-86 S2): armed-idle pwm floor (phased_ga-only, refused here)
	"controller_train_motor_asym_mag",   # CTRL-87: training + search wear spread ±M (phased_ga-only, refused here)
	"controller_train_motor_lag_range",  # ABI 68 (CTRL-87): training + search lag spread [lo, hi] s (phased_ga-only, refused here)
	"controller_train_inertia_jitter",   # ABI 70 (CTRL-89): training + search joint inertia spread ±J (phased_ga-only, refused here)
	"controller_train_latency_range",    # ABI 70 (CTRL-89): training + search control latency [lo, hi] ms (phased_ga-only, refused here)
	"controller_train_mass_jitter",      # ABI 70: training + search mass spread ±M (phased_ga-only, refused here)
	"controller_train_noise_scale",      # ABI 70: training + search sensor-noise multiplier (phased_ga-only, refused here)
	"controller_train_motor_asym_range", # ABI 70: training + search per-motor wear factor U(lo, hi) (phased_ga-only, refused here)
	"controller_train_tw_tail_mix",      # ABI 89 (T/W-tail training): TRAINING-only T/W tail mix PLO:LO:PHI:HI (phased_ga-only, refused here)
	"controller_train_err_ref",          # CTRL-152 option B (ABI 97): the run's own G5 reference fixed | teacher (phased_ga-only, refused here)
	"controller_teacher_pos_omega",      # CTRL-152 (ABI 97, stiff teacher): the TEACHER's position-loop omega_n (phased_ga-only, refused here)
	"controller_teacher_privileged",     # ABI 72 (CTRL-92): privileged DAgger teacher (phased_ga-only, refused here)
	"controller_teacher_drop_infeasible",  # ABI 72 (CTRL-92): skip training on yaw-sacrifice T/W < 1 episodes (phased_ga-only, refused here)
	"controller_delta_leak_yaw",  # ABI 63 (CTRL-74): the yaw bank's own output leak (None = --delta-leak)
	"controller_delta_max_yaw",
	"controller_yaw_trim_ff",  # ABI 58: yaw-rate feed-forward cT*cresid_z on the CTBR yaw setpoint  # ABI 57: the yaw bank's own delta_max (None = --delta-max)  # lever 1 (ABI 55): yaw heading from the student's Mahony estimate
	"controller_zrank_pos_floor",     # pos-only ZRank scale floor (m | auto)
	"controller_alt_integral",        # L3: off | pi | pole3
	# CTRL-58 (18/11/2026, wnn.control.refine_config): phased_ga --refine-* staged-refinement
	# fitness. Phased_ga-only: REFUSED by _refuse_unbuilt_keys like the keys above.
	"controller_refine_fitness",      # master switch (one-way latch → refinement fitness)
	"controller_refine_select",       # stage-select on refinement score + p99 tail
	"controller_refine_trigger_frac", "controller_refine_trigger_stable",
	"controller_refine_trigger_err", "controller_refine_trigger_steady",
	"controller_refine_trigger_pos", "controller_refine_trigger_gens",
	"controller_refine_trigger_stage",
	"controller_refine_gate_stable", "controller_refine_gate_err",
	"controller_refine_gate_steady", "controller_refine_gate_pos",
	"controller_refine_w_steady", "controller_refine_w_reward",
	"controller_refine_w_tail", "controller_refine_w_pos",
	"controller_refine_w_mid",        # ABI 60: mid-window err column weight (0 = absent)
	"controller_refine_patience_steady_floor",
})


def validate_flow_params(params: dict, log=print, flow_id=None) -> list[str]:
	"""Validate a flow's params dict at ingestion. Returns unknown keys.

	- Unknown keys produce a LOUD warning naming the likely intent (a typo'd
	  key previously fell back to a default silently — the Rule-6 bug class).
	- The provided (non-default) config is logged once for reproducibility.
	- IDS-54: inert keys are noted at their default and REFUSED (ValueError) at
	  any other value; keys with no effect for the flow's architecture warn.
	"""
	from wnn.ram.experiments.inert_params import INERT_KEYS, enforce_inert_params, warn_inapplicable_params
	prefix = f"[PARAMS]{f' flow={flow_id}' if flow_id is not None else ''}"
	enforce_inert_params(params, log, prefix)
	warn_inapplicable_params(params, log, prefix)
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS and k not in INERT_KEYS)
	if unknown:
		import difflib
		for k in unknown:
			suggestion = difflib.get_close_matches(k, KNOWN_PARAMS, n=1)
			hint = f" — did you mean '{suggestion[0]}'?" if suggestion else ""
			log(
				f"{prefix} ⚠️  UNKNOWN PARAM '{k}'{hint} It will be IGNORED and "
				f"defaults will apply. If legitimate, add it to "
				f"wnn/ram/experiments/params.py KNOWN_PARAMS."
			)
	if params:
		provided = ", ".join(f"{k}={params[k]!r}" for k in sorted(params) if k in KNOWN_PARAMS)
		log(f"{prefix} resolved config ({len(params)} keys): {provided}")
	return unknown
