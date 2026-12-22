"""
Single import point for the controller Rust extension (``ram_controller``).

Mirror of :mod:`wnn.accel` (the IDS/LM worker facade), for the controller wheel.

Why this exists: the drone-controller hot-path used to live in the shared
``ram_accelerator`` wheel. On 2026-06-19 it was split into its own
``ram_controller`` wheel (crate split) so a controller-only change rebuilds ONLY
that wheel and never forces a worker swap. All of ``wnn.control`` imports the
controller surface from here instead of reaching into the extension directly, so
there is one place that:

- imports ``ram_controller`` (with a transition fallback to ``ram_accelerator``
  for the combined wheel, in case only the old build is installed),
- asserts the ABI version (a stale build fails at import, not mid-run),
- re-exports the controller surface (classes, decoders, dagger training, the
  per-process cancel flag).

IMPORTANT — the cancel flag here is the CONTROLLER process's flag
(``ram_controller``'s copy of the ``ram_core::cancel`` static), independent of
the worker's. ``wnn.accel`` must NOT be used for controller cancellation and
vice-versa.

Usage::

    from wnn.control._accel import AttitudeSim, WnnController
    from wnn.control import _accel as ra        # ra.dagger_train_inplace(...)
"""

import os

# ABI contract with the installed extension. Must equal the controller crate's
# ABI_VERSION (controller/lib.rs).
# 3 = W2 disturbances (AttitudeSim.set_disturbance / disturbance_episode_seed /
#     score_controllers_metal + eval_ensemble_closed_loop dist args).
# 4 = overactuated Phase 1 (AttitudeSim.set_geometry/step_n/perturb_geometry/
#     set_rotor_asym + geometry=/rotor_asym= on score_controllers_metal AND
#     score_controllers_cpu; None = legacy quad, bit-identical).
# 5 = overactuated Phase 2 step 1 (AllocLqrRs allocator-aware LQR teacher).
# 6 = mono/jerk semantics unified in score_controllers_cpu to the GPU kernel's
#     (mono = last decision step per episode; jerk = per-episode mean).
# 7 = overactuated Phase 2 step 2 (allocator-LQR residual baseline: alloc_*
#     kwargs on both scorers; AllocBaseline precomputed pinv).
# 8 = overactuated Phase 2 step 3 (AttitudeSim.geometry_rows exporter).
# 9 = allocation-effort metric (13-metric scorer rows; Σu² fitness input).
# 10 = effort on alloc runs = EXCESS vs the pinv optimum at equal realized
#      wrench (collective-shedding-proof); raw Σu² on non-alloc runs.
# 11 = residual anchor = NEUTRAL_DECODE (cell-semantics-derived; QUAD 0.75):
#      untrained residual exactly 0. Wheel exports NEUTRAL_DECODE.
# 12 = memory-mode-aware controller (granularity ablation): WnnController /
#      dagger_train_batch_inplace take memory_mode= (TERNARY=0 empty=0.5,
#      QUAD=2 default, BINARY=3 antagonist-pair E/I halves). Wheel exports
#      neutral_decode_for_mode(mode). QUAD bit-identical to 11.
# 13 = Phase-4 state-pressure: stateful teachers lqi (id 3) + mpcof (id 4,
#      observer fed by the rollout loop); D5 dropout / D6 latency / D7 torque
#      jitter disturbance levers + 4 RewardGatedConfigPacked dist fields.
#      Zero-default disturbances bit-identical to 12.
# 23 (19/08/2026): fitness_combine — generic ram_core fitness combines
# (harmonic|arithmetic|zscore); the fitness calculators delegate their math here.
# 24 (21/08/2026): gated_fitness_combine — viability gate (stable/err, Deb's
# rules) before the base combine. Additive; fitness_combine untouched.
# 25 (26/08/2026): desirability_fitness_combine — one continuous multiplicative
# utility (Cobb-Douglas; docs/DESIRABILITY_FITNESS_SHAPES.md); score = weighted
# half-lives of desirability lost. Additive; both prior combines untouched.
# 26 (29/08/2026): address naming above 64 bits (ram_core 64-bit word mix);
# identity at <= 64 bits, so every banked controller run reproduces.
# 27 (11/09/2026): D0 teacher hover anchoring — RewardGatedConfigPacked.
# teacher_hover_mode (0 legacy 0.5 | 1 derived nominal hover) + the label
# re-base it switches on. Default 0 bit-identical to 26; the bump lets the
# packed-config ctor be ASSERTED to accept the key (--teacher-hover derived).
# 30 (19/09/2026): AXIS F actuator lag plumbed to EVERY plant step — motor_lag_s
# (Molchanov eq. 7 2% settling time T, s; 0.0 = OFF) on RewardGatedConfigPacked
# (training rollout + per-round eval), score_controllers_cpu, trace_controller_cpu,
# score_classical_baseline, trace_classical_baseline, eval_ensemble_closed_loop,
# score_position_teacher, record_address_universe. score_controllers_metal had it
# since 12/08 while nothing else did (a lagged cohort would have TRAINED lag-free
# and SCORED lagged). 0.0 is bit-identical to 29. Python source: EpisodeConfig.
# motor_lag_s (phased_ga --motor-lag-s). STAGE THIS FILE WITH THE WHEEL.
# 31 (26/09/2026): CTRL-17 stage-2 trainer fixes — RESULTS-CHANGING for every
# TRANSLATION run (new lineage; attitude-only runs byte-identical, pinned by
# ctrl17_pins). New export sample_calibration_features (G1 fitter on the training
# cascade); record_address_universe(reference_cfg=) REQUIRED with stage-1 draws
# (G2); per-round checkpoint eval on live features + weighted reward (G3);
# RewardGatedConfigPacked.lambda_alt + lambda_pos READ by gate/checkpoint (G4).
# Python side: evaluator.reference_packed_config / _gate_lambda_kwargs,
# gate_lambdas.py, ga_memory reference_cfg. STAGE THIS FILE WITH THE WHEEL.
# 32 (31/10/2026): the real-life plant + stage-2 scoring (Luiz option A) —
# imu_specific_force / rotor_drag on every sim host (RewardGatedConfigPacked,
# both scorers, rivals, position scorer); G5 att_err_tilt_ref (+ pos_* shape on
# the scorers); WnnController(obs_att_estimator=) + seed_att_estimator +
# ReplayObs.att_up; dagger_train_batch_inplace(obs_att_estimator=); scorer rows
# 15 → 17 (dx_m, dy_m appended). OFF is bit-identical to 31. Python source:
# EpisodeConfig.imu_specific_force / rotor_drag / att_err_ref and
# ControllerSpec.obs_att_estimator (phased_ga). STAGE THIS FILE WITH THE WHEEL.
# ABI 33 (02/11/2026, 195563e9): exact box-QP MPC solver (active set + Cholesky) — new mpc/mpcof teacher lineage.
# ABI 34 (05/11/2026): motor lag on CPU AND GPU — one COMMANDED pwm convention
# for the observer's u (the Metal kernel had post-lag), lag-aware LQR/LQI/MPC/
# MPCOF on the TRUE T (PID unchanged), mpcof observer on the filtered actuator.
# New lineage for every --motor-lag-s > 0 run; T = 0 bit-identical to 33.
# ABI 35 (05/11/2026): GPU-resident sn>0 bptt walk (controller_bptt_walk, bit-exact;
# --bptt-device / WNN_CONTROLLER_GPU_BPTT, BPTT_DEVICE_DEFAULT), CPU walk quick wins
# (bit-identical), per-record GPU solve retired, lag-aware LQR/MPC cost on the
# delivered actuator + command share, student d-hat on the lagged actuator
# (set_observer_motor_lag), airframe-bound lag default (Python). T = 0 bit-identical to 34.
# ABI 36 (06/11/2026): under motor lag the --obs-pwm feature reports the student's
# DELIVERED actuator estimate u_a − anchor (plant-filter twin of its own applied
# commands, CPU + Metal), not the command — the lag-collapse fix (0%/82° at T=0.20).
# The twin advances whenever the lag is on (not only with d-hat). T = 0 bit-identical to 35.
# ABI 37 (06/11/2026): GPU scorer fixes — MAX_FEATURES 21→40 (the 26-feature
# production vector overflowed thread-private sensors[]) and --obs-collective-cmd
# fed the absolute collective pwm like the trainer/CPU scorer (was the fraction).
# Results-changing for GPU-scored --translation runs, lag 0 included.
# ABI 38 (06/11/2026, CTRL-27): per-episode TRAINING motor asymmetry
# (RewardGatedConfigPacked.dist_motor_asym_mag; mag 0 bit-identical to 37) and the
# cascade controller (WnnController(ctbr=CtbrSpec), output_mode "ctbr").
# ABI 39 (06/11/2026, CTRL-33): the cascade's mpcof outer teacher re-derived on the
# closed inner loop (rate PID + motor lag + rigid body); surface unchanged.
# ABI 40 (06/11/2026, CTRL-34): the cascade mpcof teacher plans from the flown rate
# loop under DAgger (ctbr_sync_inner) + --rg-gate {improvement,quantile,off}.
# ABI 41 (07/11/2026, CTRL-38): two default-OFF cascade input blocks carried on
# CtbrSpec (obs_rate_i=, obs_dhat_plant=) — the inner rate PID's integrator I/i_limit
# and the cascade mpcof teacher's own d̂ observer; ReplayObs(cascade=). Off ⇒ the
# ABI-40 cascade and motor path bit-identical.
# ABI 42 (07/11/2026, CTRL-39): the MEMORY recorder (and expert_drives) hand the
# student the command that FLEW — motor-level obs_dhat / obs_pwm universes move;
# WnnController.observe_applied for Python hosts; RECORDER_INPUTS = "flown".
# ABI 43 (07/11/2026, CTRL-40): the Metal state-split train/record path carries the
# motor-level d̂ and the CTRL-38 cascade blocks (recorded streams re-applied); obs_dhat
# trains through the state-split; ReplayObs(dhat=). Python surface otherwise unchanged.
# ABI 44 (08/11/2026, CTRL-45): bank-aware output neurogenesis (arch_output_segment_map,
# GenomeCells.reindex_output_neurons; NEURO_LAYOUT = "segment") + the axis receptive-field
# projection arch_project_receptive_fields (host-side GA operator; off draws nothing).
# ABI 45 (08/11/2026, CTRL-48): CtbrSpec(obs_dhat_residual_plant=) — the cascade
# unabsorbed-disturbance block; arch_project_receptive_fields mask 0 = excluded feature
# (--drop-features / --drop-constant-features). Default-off ⇒ ABI 44 bit-identical.
# ABI 46 (09/11/2026, CTRL-46): RewardGatedConfigPacked(write_vote=, vote_share=,
# dagger_label_estimate=) — the DAgger vote write rule and estimate-built labels;
# WnnController(obs_att_bias_pred=) + dagger_train_batch_inplace(obs_att_bias_pred=) +
# ReplayObs(att_bias=) — the Mahony-bias predictor block. Default-off ⇒ ABI 45 bit-identical.
# ABI 47 (09/11/2026): score-kernel FIX — the Metal scorer indexed the per-episode
# translational draws (z/vz/mass/collective/x/y) by the chunk-local episode, so GPU
# scores of translation runs with > 25 episodes replayed episodes 0..24's draws. GPU
# rows of those runs MOVE to the CPU scorer's value. No Python surface change.
# ABI 48 (09/11/2026, docs/ctrl_dres_failures.md idea #4): RewardGatedConfigPacked(
# init_vxy=) — the DAgger trainer's initial horizontal velocity bound (--train-init-vxy),
# drawn after x0/y0 (0 draws nothing). Default-off ⇒ ABI 47 bit-identical.
# ABI 49 (09/11/2026): additive export sample_student_features(controller, cfg,
# num_episodes, seed) — the trained student's own feature values on the training
# episodes (the --threshold-refit-from-student pool on translation runs; the Python
# collector refused the ABI-32 plant). Every existing path bit-identical.
# ABI 50 (12/11/2026): write-rule consolidation — cell semantics come from the shared
# ram_core cell_write.rs (+ common.metal wnn_*). No Python surface change; default
# flags bit-identical. GPU split-train (WNN_CONTROLLER_GPU_TRAIN=1) + PLN now matches
# the CPU's LastWrite (was the QUAD nudge). Ships with worker ABI 29 (shared ram_core).
# Same ABI 50: WnnController(yaw_integral_leak=) + dagger_train_batch_inplace(
# yaw_integral_leak=) — ARM 3 --yaw-integral-leak (None = integral_leak, bit-identical).
# ABI 51 (14/11/2026, block 10 — docs/ctrl48_block10_levers_spec.md), all default-off:
# WnnController / dagger_train_batch_inplace(obs_tilt_ref_err=(g, omega_n, zeta, max_tilt))
# — L1; RewardGatedConfigPacked / score_classical_baseline / score_position_teacher /
# score_controllers_cpu|metal(alt_integral=0|1|2; the WNN scorers also alt_pd_mass) — L3;
# additive outputs: rival scorers +2 values (hold pos, hold |dz|), WNN rows 17 -> 19.
# Same ABI 51 (round 2): WnnController / dagger_train_batch_inplace(obs_yaw_trim_err=bool)
# — L2y; WNN hold rows average the episodes that REACHED the hold window (NaN if none).
# ABI 52 (15/11/2026, Luiz): WnnController / dagger_train_batch_inplace(obs_yaw_trim_err_p=bool)
# — L2y' (proportional-only yaw trim shift, raw integral); default off = ABI 51.
# ABI 53 (16/11/2026, CTRL-48 yaw floor): score_classical_baseline(axis_out=list) — opt-in
# per-axis split of the rival's err/steady (classical_baseline.AXIS_FIELDS); None = ABI 52.
# ABI 54 (16/11/2026, lever 1): WnnController.set_yaw_from_att_est(bool) — anchored yaw heading
# from the student's own Mahony quaternion (CPU only; Metal refuses); default off = ABI 53.
# ABI 55 (16/11/2026, Luiz: lever 1 plumbing): WnnController / dagger_train_batch_inplace(
# obs_yaw_from_att_est=bool), ReplayObs(yaw_heading=), Metal score/train/record twins; off = ABI 54.
# ABI 56 (17/11/2026, Luiz): score_controllers_cpu(axis_out=list) — opt-in per-axis split of
# every flown flag's err/steady (incl. --alt-integral); None = ABI 55 bit-identical.
# ABI 57 (17/11/2026, Luiz): WnnController / dagger_train_batch_inplace(delta_max_yaw=None) —
# the yaw bank's own delta_max (--delta-max-yaw); None = ABI 56 bit-identical.
# ABI 58 (17/11/2026, Luiz): WnnController / dagger_train_batch_inplace(yaw_trim_ff=False) — the
# yaw-rate feed-forward (--yaw-trim-ff); False = ABI 57 bit-identical.
# ABI 59 (18/11/2026, Luiz: CTRL-58 Rust part): score_controllers_cpu|metal(episode_errs=,
# tail_diverged_err_deg=) tail export + episode_tail_p99_deg; gated_fitness_combine(gate_steady=,
# gate_steady_max=, gate_pos=, gate_pos_max=) native four-input gate. Defaults = ABI 58.
# ABI 60 (19/11/2026, Luiz: the CTRL-58 A2 mid-window amendment): scorer rows 19 -> 20 metrics,
# row 19 = `mid` (mean err over 15%..80% of the steps); the opt-in tail export follows the 20
# slots. Defaults = ABI 59 on every pre-existing row.
# ABI 61 (22/11/2026, Luiz plan "A + B"; NOT bit-identical, a NEW LINEAGE for every run with
# --obs-att-estimator): the WNN's Mahony estimator + the ABI-55 heading are f32 (mahony_f32.rs),
# CPU == Metal bit for bit; ATT_EST_PRECISION = "f32" (the MCU exporter emits WNN_EST_F32).
# SYMMETRIC: the classical rivals' estimator-fed rows (score/trace_classical_baseline,
# score_position_teacher; hence the MPCOF eq-info bias predictor) and MahonyEstimatorRs run
# the SAME f32 filter, so WNN and rivals read bit-identical estimates (rival [est] rows are a
# new lineage too; [oracle] rows and the oracle-fed DAgger labels are unchanged).
# ABI 62 (22/11/2026, Luiz, Plane CTRL-69; additive, defaults = ABI 61 bit-identical):
# CtbrSpec(obs_rate_err_tau=, obs_rate_err_axes=) — the MODEL-FREE cascade input: the flown
# firmware rate PID's tracking error (rate_sp - gyro) / bank range, one-pole low-passed
# (--obs-rate-err); CtbrSpec(obs_rate_i_axes=) — rate-I on an axis subset (7 = all);
# ReplayObs(rate_err=) its replay stream. Off / all-axes => the ABI-61 layout and pipelines.
# ABI 63 (25/11/2026, Luiz, Plane CTRL-74; additive, default = ABI 62 bit-identical):
# WnnController / dagger_train_batch_inplace(delta_leak_yaw=None) — the yaw bank's own output
# leak (--delta-leak-yaw), read by the decode AND the DAgger label baseline; None = delta_leak.
# ABI 64 (26/11/2026, Luiz, Plane CTRL-80; additive, default = ABI 63 bit-identical):
# WnnController / dagger_train_batch_inplace(obs_yaw_lead=None) — the yaw LEAD input
# yaw_err - tau * gyro_z (--obs-yaw-lead), one feature directly after the yaw-anchor pair
# (its ladder rows sit in the MIDDLE of the thresholds). None = the ABI-63 layout and pipelines.
# ABI 65 (27/11/2026, Luiz, Plane CTRL-86 S1+S2; additive, default = ABI 64 bit-identical):
# motor_lag_down_s=0.0 / pwm_min=0.0 on RewardGatedConfigPacked, score_controllers_cpu/metal,
# score_classical_baseline and score_position_teacher — the real-life plant's asymmetric motor
# lag (spin-down settling time; 0 = symmetric) and armed-idle floor (0 = none). Translation-only,
# carried by EpisodeConfig.imu_kwargs() with the rest of the ABI-32 plant.
# ABI 66 (28/11/2026, Luiz, CTRL-83 stress-panel fairness; additive, default = ABI 65
# bit-identical): model_motor_lag_s=None (D1: the lag every controller's MODEL is built on) and
# payload_step_s=None / payload_mass_scale=1.0 (D3: mid-episode payload step) on
# score_controllers_cpu/metal and score_classical_baseline, carried by
# EpisodeConfig.stress_kwargs(); anchor_mass=None on both WNN scorers and
# anchor_nominal_mass=False on RewardGatedConfigPacked (D2, --anchor-mass nominal).
# ABI 68 (28/11/2026, Luiz, CTRL-87 l2bnmw; additive, default = ABI 66 bit-identical; 67 is the
# per-bank-width branch's): train_motor_lag_range=None on RewardGatedConfigPacked (every
# training episode flies T ~ U(lo, hi), drawn from its weather seed; teachers + the student's
# actuator twin stay at motor_lag_s) and on score_controllers_cpu/metal (the GA SEARCH pools,
# drawn host-side; Metal FC_EP_LAG(8) + a 7-float buffer-30 record). Carried by
# EpisodeConfig.train_lag_kwargs(); the wear spread (--train-motor-asym-mag) is Python-only.
# ABI 69 (28/11/2026, Luiz, CTRL-83 cell `all`; additive, default = ABI 68 bit-identical):
# train_motor_lag_range=None on score_classical_baseline too — the rivals fly the WNN scorers'
# per-episode plant-lag draw. Carried at report time by EpisodeConfig.stress_kwargs()
# (stress_motor_lag_range), never by the trainer.
# ABI 70 (28/11/2026, Luiz, CTRL-89; additive, on top of 69, default = ABI 69 bit-identical;
# rebased as r69): inertia_jitter=0.0 / control_latency_ms=None on score_controllers_cpu/metal and
# score_classical_baseline (the stress plant, EpisodeConfig.stress_kwargs(); a GA-search pool's
# EpisodeConfig.search_jitter_kwargs() overrides it) and train_inertia_jitter=0.0 /
# train_latency_ms=None on RewardGatedConfigPacked (EpisodeConfig.train_jitter_kwargs()).
# Per-episode joint plant-inertia scale + command transport delay, drawn from the weather seed.
# ABI 71 (28/11/2026, Luiz, CTRL-84 MLP baseline; additive on top of 70, default = ABI 70
# bit-identical; rebased as r70): WnnController.set_mlp_head /
# clear_mlp_head / mlp_head_info / mlp_head_export / mlp_last_outputs (a dense head on the
# pre-thermometer features in place of the output-layer lookup, both scorers; Metal FC_MLP(10))
# and dagger_train_mlp (the DAgger loop with a PyTorch fit callback in place of the RAM write).
# Python: mlp_payload.py / mlp_fitter.py / mlp_dagger.py, ControllerEvaluator.score_mlp.
# ABI 72 (28/11/2026, Luiz, CTRL-92; additive, default = ABI 70 bit-identical): the PRIVILEGED
# DAgger teacher — teacher_privileged=False / teacher_drop_infeasible=False on
# RewardGatedConfigPacked (EpisodeConfig.teacher_priv_kwargs()) and teacher_privileged=False /
# episode_out=None on score_classical_baseline (the VAL probe of the teacher itself).
# ABI 73 (28/11/2026, Luiz, ctrl-v73): ONE controller version = 71 (MLP) + 72 (privileged
# teacher) merged; refuses --teacher-privileged with --expert-drives (episode_regime.rs).
# ABI 74 (29/11/2026, Luiz, CTRL-97 Amendment 1): CPU MLP head widths up to 4096 (was 1024) for
# the capped (b) head 2x1148; the Metal kernel stays at 1024 and refuses wider heads loudly.
# Nothing else moves: flag-off / MLP-off / every <=1024 head = ABI 73.
# ABI 75 (30/11/2026, Luiz, CTRL-100; additive, default = ABI 74 bit-identical): the POSITION
# SENSOR — pos_sensor=None (11 floats, wnn.control.training.PosSensorConfig.kwarg()) on both WNN
# scorers, score_classical_baseline and RewardGatedConfigPacked (EpisodeConfig.pos_sensor).
# ABI 76 (01/12/2026, WNN-3 Rust fixes): GPU state-splitting planters refuse a > 64-bit state
# layer (CPU-split fallback); neutral_decode derived from the untrained-bank decode
# (QUAD_BINARY 0.75 -> 1.0, never flown). BINARY recipes and <= 64-bit layers = ABI 75.
# ABI 77: reserved for CTRL-88 part 2.
# ABI 78 (01/12/2026, Luiz, CTRL-101 Phase A; additive, default = ABI 76 bit-identical):
# figure-8 TRACKING — track_reference_table / track_fold_tables / track_test_steps; the scorers'
# track=(table, lead, per_episode, w0, crash_m) + track_out (7 floats / episode) on
# score_controllers_cpu|metal, score_classical_baseline, score_position_teacher;
# RewardGatedConfigPacked(track=[7 floats]); WnnController / dagger_train_batch_inplace
# (obs_vel_err_xy=, obs_acc_ref_xy=); ReplayObs(ref_obs=). wnn.control.track builds the kwargs.
# ABI 79 (02/12/2026, CTRL-101 crash diagnosis; additive, default = ABI 78 bit-identical):
# score_controllers_cpu(track_trace_out=None, track_trace_eps=None) — opt-in per-physical-step
# trace of <= 32 tracking episodes, TRACK_TRACE_ROW (35) floats per row (controller/track_trace.rs).
# ABI 80 (02/12/2026, Luiz, CTRL-103; default = ABI 79 bit-identical): alt_integral composes with
# pos_sensor — the trainer runs the teacher's altitude integrator on the truth and the student's
# on its sensed z (episode_regime::AltitudeSensing); EpisodeConfig.pos_sensor_kwargs no longer
# refuses the combination.
# ABI 81 (03/12/2026, Luiz, CTRL-103 hold-fail diagnosis; trace off = ABI 80 bit-identical): the
# ABI-79 trace also runs on HOLD scoring (track=None, translation=True): reference = the hold
# setpoint, col 33 = steady/hold window, col 34 = the episode's NOT-STABLE verdict; TRACK_TRACE_ROW
# 35 -> 36 (col 35 = the scorer's per-step attitude error, rad; tracking cols 0..34 unchanged).
# ABI 82 (03/12/2026, CTRL-103 col-34 fix; trace off = ABI 81 bit-identical): TRACK_TRACE_ROW
# 36 -> 37, col 36 = the episode's NOT-STABLE verdict on BOTH tasks. A --track run's report pool
# is a TRACKING call on the zero table, where col 34 is the D7 crash flag — read col 36 there.
# ABI 83 (03/12/2026, Luiz, CTRL-107 lever 2; default = ABI 82 bit-identical): the TRAIN period
# distribution (--track-T-dist): TrackConfig.kwarg() is 7 floats (log-uniform, unchanged) or 11
# (+ [dist, p, lo, hi]) — controller/track_spec.rs PeriodDist; the draw stays six uniforms.
# ABI 84 (04/12/2026, Luiz, CTRL-110 SimpleFlight rival; default = ABI 83 bit-identical): CPU-only MLP
# heads — kind "elu" / "+ln" (LayerNorm), up to 4 hidden layers, an observation spec
# (set_mlp_head(..., obs="feat"|"sf"|...), mlp_obs_dim / mlp_obs_canonical / mlp_obs_preview_horizon_s /
# mlp_head_obs / mlp_last_input); the shared reference preview (controller/ref_preview.rs); preview
# TAIL rows on track_reference_table / track_fold_tables (tail_s=0.0) + track_tail_steps; the
# dagger_train_mlp fit callback gains a 7th arg `seg` (uint32 rollout id per record); PpoEnvBatch
# (CTRL-110 Step 2). Metal unchanged: it refuses every non-ABI-83 head.
# ABI 85 (05/12/2026, Luiz, CTRL-117; default = ABI 84 bit-identical): `track_att_ref="led"|"now"` on
# score_controllers_cpu|metal, score_classical_baseline, score_position_teacher and RewardGatedConfigPacked
# (+ its getter): the G5 TRACKING attitude-error reference reads the law's feed-forward at a(t + lead) (led)
# or a(t) (now) — every AttErrRef consumer (err / steady / stable rows, per-episode errs / select-tail, axis
# split, fail / lit tilt, trace err column, the trainer's gate / checkpoint / L4 priority); not the student's
# observation nor the teacher's labels. TrackConfig.track_att_ref_kwargs() passes it only when "now".
# Still 85 (CTRL-119, measurement only, rows bit-identical): score_classical_baseline(track_trace_out=None,
# track_trace_eps=None) — the rival scorer's opt-in per-step trace in the SAME TRACK_TRACE_ROW layout
# (col 0 = 0; cols 16..19 = the cascade rival's held CTBR label, NaN motor-level; col 30 = its hover anchor);
# the row-B cargo probe reads fixture keys track_trace_eps / track_att_ref (wnn.control_bench.scoring.rowb).
# ABI 86 (07/12/2026, Luiz, CTRL-131/132; default = ABI 85 bit-identical): WnnController /
# dagger_train_batch_inplace gain `obs_pos_err_xy_i=None` (the leaky position-error integral's leak)
# and `obs_outer_twins=[]` (outer twins' SOURCE indices) — the extra tail rows after the tracking rows
# (controller/tail_extra.rs; feature_layout._tail_extra_block builds them: pos_err_xy_i_kw /
# outer_twins_kw). Metal: FC_XTAIL(13), Params / TrainParams +17 words; needs the tracking rows.
# ABI 87 (09/12/2026, Luiz, WNN-11 P2; default = ABI 86 bit-identical): variable per-neuron OUTPUT width
# (leading -1 pads in a stride row; WnnController.output_widths), every EDRA solver treats a pad as a forced 0,
# GenomeCells.validate / filter_inherited take output_widths=None, and the feature-specialisation GA operators
# FsnBank / arch_fsn_project / arch_fsn_mutate / arch_fsn_stats (wnn/control/fsn_runtime.py drives them).
# The same ABI 87 also carries WNN-11 P1b (additive, ABI 86 bit-identical): sample_student_records(controller,
# cfg, num_episodes, seed) -> (features, labels, episode) at the student rollout's decision steps, and
# feature_dependence_tables(values, labels, cuts, units, label_bins) -> {nmi, spearman, synergy,
# joint_mi, label_mi, unit_entropy, label_entropy} (ram_core DependenceTables).
# ABI 88 (09/12/2026, Luiz, CTRL-144 arm B; default = ABI 87 bit-identical): WnnController /
# dagger_train_batch_inplace gain `obs_thrust_err=False` (+ getter) — the fz_err row, LAST in the extra
# tail block: acc_z - sqrt(a_cmd,x^2 + a_cmd,y^2 + g^2), a_cmd = the student's tracking tilt-law command
# (controller/tail_extra.rs, tilt_ref_err.rs thrust_ref_track; feature_layout.thrust_err_kw). Needs
# obs_tilt_ref_err + obs_vel_err_xy. Metal: xt_apply under FC_XTAIL(13), Params / TrainParams + 1 word (xt_fz).
# ABI 89 (10/12/2026, Luiz, "T/W-tail training"; default = ABI 88 bit-identical): RewardGatedConfigPacked gains
# `train_tw_tail=None` (+ getter) — (p_lo, lo, p_hi, hi), the TRAINING-only thrust-to-weight tail mix
# (controller/tw_tail.rs; EpisodeConfig.tw_tail_kwargs via _train_asym_kwargs). CPU only, no Metal / Params change.
# ABI 90 (11/12/2026, Luiz, CTRL-146; default = ABI 89 bit-identical): the SHAPE reference kind — SimpleFlight's
# pentagram / zigzag / polynomial and the waypoint mission (track_shape_tables / track_shape_steps / track_shape_floats /
# track_shape_tag / track_mission_layout; TrackConfig.eval_shape); the scorers' `track` kwarg also takes a 6-tuple whose
# last element is the mission wire, appending the per-episode mission record to track_out (CPU and Metal scorers).
# ABI 91 (11/12/2026, CTRL-147; default = ABI 90 bit-identical): opt-in `sf_out=` (SimpleFlight return) on
# score_controllers_cpu / score_controllers_metal; TEACHER_NONE (255) panics at every teacher builder; the teacher-free
# entry points reward_write_iteration / reward_write_greedy_eval / sample_self_flown_features / record_student_addresses.
# ABI 92 (12/12/2026, WNN-15 a2; default = ABI 91 bit-identical): arm G (GA-Memory v2) — MemoryGaPopulation
# (ram_core::learn::MemoryGa held in Rust: controllers / tell / breed / grow_round / score_cpu / export); the v1
# memory_* operator cores moved into ram_core::learn (pinned identical).
# ABI 93 (12/12/2026, CTRL-147 arm R2, renumbered from the branch's 92 at the deploy-1212 merge — a2 holds 92;
# default = ABI 92 bit-identical, the WNN-15 a1 pins hold): additive
# reward_write_iteration_accumulate(controller, cfg, ledger, ...) + class RewardEvidenceLedger (docs/ctrl147_r2_prereg.md).
# ABI 94 (12/12/2026, MEDxyz; rows and the first 7 sink floats = ABI 93 bit-identical, med3_pins CPU + Metal): the
# per-episode track_out sink widens 7 -> 8 floats (Σ‖e‖ over the window appended; tracking.summarize_sink -> med3), the
# mission record follows it; the module exports TRACK_SINK, asserted == wnn.control.tracking.SINK below.
# ABI 96 (13/12/2026, CTRL-150 A2 "twin share"; default = ABI 94 bit-identical — 95 is CTRL-147 r2long's, 97 the
# stiffer-teacher arm's): arch_project_receptive_fields(twin_features=, twin_share=) — the outer-twin rows open to the
# first ceil(F_b x n_bank) output neurons of bank b only (--rf-twin-share; recurrent_genome passes them only when on).
# ABI 97 (13/12/2026, CTRL-152 "stiff teacher"; 95 / 96 / 98 reserved for CTRL-147 / CTRL-150 A2 / CTRL-151 A3; default =
# ABI 94 bit-identical, controller/ctrl152_teacher_omega_tests.rs): RewardGatedConfigPacked(teacher_pos_omega=0.0)
# (+ getter) — the position-loop omega_n the TEACHER flies (pos_loop_for) and the student's obs_tilt_ref_err law carries,
# split from pos_omega (the G5 reference); score_classical_baseline(teacher_pos_omega=0.0) — the rival's flown loop,
# pos_omega_n staying its reference. EpisodeConfig.teacher_pos_omega / --teacher-pos-omega; track.py --rival-teacher-omega.
# ABI 98 (13/12/2026, CTRL-151 A3; 95-97 held by the CTRL-147 / CTRL-150 / CTRL-152 branches; default = ABI 94
# bit-identical): opt-in `tilt_wobble_out=` on score_controllers_cpu / score_controllers_metal — per (genome, episode)
# the HOLD 1-10 Hz steady tilt wobble in rad (controller/tilt_wobble.rs; NaN = diverged; hold only) — the stage-select
# hold term (wnn/control/hold_select.py); + tilt_wobble_band_rms(d_roll, d_pitch, dt) (validation export).
# ABI 99 (13/12/2026, WNN-18 merge — THE single controller ABI on main; default = ABI 94 bit-identical): 96 (CTRL-150
# twin share) + 97 (CTRL-152 teacher_pos_omega) + 98 (CTRL-151 select-hold tilt_wobble_out), each branch-only before
# this merge, all additive and default-off. 95 was CTRL-147 r2long's — never merged, never on main.
# ABI 100 (14/12/2026, CTRL-154 P1/P5): additive sample_imitation_records(controller, cfg, num_episodes, seed,
# teacher_drives) — the trained student's per-decision features / thermo bits / label / raw decode / trainer target /
# COMMAND (held setpoint) / majority (aliasing-floor) decode. Every existing path bit-identical to 99.
# ABI 102 (17/12/2026, CTRL-160; default = ABI 101 bit-identical): Metal ring 168 -> 192 floats (48 features x window 4);
# the capacities exported as METAL_MAX_FEATURES / METAL_MAX_RING_FLOATS.
# ABI 103 (20/12/2026, CTRL-170; default = ABI 102 bit-identical): additive reward_write_iteration_bank (arm R3, bank
# perturbation writes) + output_bank_asymmetry + rollout_improvement_round (route 1, rollout policy improvement).
# ABI 104 (20/12/2026, CTRL-171; no surface change, default = ABI 103 bit-identical): dedupe — bank decode in
# ram_core::bank_decode + common.metal (the rollout shader's copies removed), the vote round on ram_core VoteAccum,
# the counter_rng wrappers from ram_core::counter_rng_py.
# ABI 105 (20/12/2026, CTRL-171): the Metal bank decode runs strict FP (correctly rounded divide) — exact CPU twin
# for every level count; Metal scores at non-power-of-two bank sizes move (power-of-two banks bit-identical to 104).
# ABI 106 (20/12/2026, CTRL-171 item 4): the drone's legacy quantile ladder is the IDS rule
# (wnn.ram.quantile_cuts); no Rust change, a Python lineage change (cuts move in the last f64 ulp; tied
# cuts of constant features are nudged 1e-10 apart). STAGE wnn/ram/quantile_cuts.py WITH THE WHEEL.
# ABI 107 (20/12/2026, CTRL-171): memory_mutate_values / memory_random_values / memory_crossover_keyed / memory_crossover_values removed
# from the Python surface (no caller since the v1 ga_memory GA was deleted in 106); every other export unchanged.
# ABI 108 (20/12/2026, CTRL-168): the DWC rival head (dwc_head.rs) in the MLP head slot — WnnController.set_dwc_head /
# dwc_head_export / dwc_head_info; dagger_train_mlp's fit callback may return the DWC wire tuple; CPU only (gpu_fits
# refuses). No DWC head installed = ABI 107 bit-identical (Python: wnn/control_bench/rivals/dwc/dwc_payload.py).
# ABI 109 (21/12/2026, CTRL-168): the DWC head's Metal twin (FC_DWC) — a DWC population scores on the GPU; no Python
# surface change; every non-DWC pipeline is the ABI-108 specialization.
# ABI 110 (21/12/2026, CTRL-172): FlightStackBatch / HomePlantBatch / PlusToXRemix (the cross-simulator step API);
#   score_controllers_cpu / score_classical_baseline flight_stack_out=, the rival probe_* kwargs (rows B / B88).
#   Every default is ABI 109 bit-identical.
# ABI 112 (21/12/2026, CTRL-170 R3-Q fix; 110 CTRL-172, 111 CTRL-173): R3's QUAD eligibility credits every cell that can
# still move its bank's way; the evidence rules report `saturated` beside `committed` (which no longer counts them);
# reward_write_iteration_bank(step_evidence="reset"|"keep"). BINARY R3 / R2 / route 1 bit-identical to 110.
# ABI 113 (21/12/2026, CTRL-172 arm B): AttitudeLqiRs::rate_setpoint (the LQI's body-rate identity; Teacher::Lqi
#   answers ctbr_label at hold 1) + FlightStackBatch.rival_law(); every default is ABI 112 bit-identical.
# ABI 114 (21/12/2026, CTRL-173; drafted as 111 on its branch): CPU and Metal rollouts BIT-IDENTICAL —
# strict-FP rollout library, shared deterministic transcendentals (ram_core::det_math / common.metal wnn_det_*),
# f32 firmware PID on the CPU. No surface change; every CPU trajectory moves at the ulp level (lineage move).
#   + score_controllers_metal(axis_out=, fail_out=, fail_m=, lit_out=) — the all-in sinks on the GPU; every
#   scorer record (rows, episode tail, axes, fail, lit) byte-identical on CPU and Metal.
# ABI 115 (21/12/2026, CTRL-173 follow-up): score_controllers_cpu gains the E5 residual kwargs (residual_enabled,
#   pid_gains, af_pid_*); the tracking sink is byte-identical on CPU and Metal.
# ABI 117 (22/12/2026, CTRL-176): the attitude error (err / steady / reward) is accurate down to zero, and its hold
#   reference is the exact map for every controller; no trajectory moves.
# ABI 118 (22/12/2026, CTRL-177): one shared ideal-tilt formula in Rust + Metal (+ ideal_tilt() for the probes); no
#   result moves.
EXPECTED_ABI = 118

BUILD_HINT = (
	"Build the controller wheel: cd src/wnn/ram/strategies/accelerator && "
	"unset CONDA_PREFIX && maturin develop --release -m controller/Cargo.toml "
	"(use the wnn/ venv)"
)


def _fallback_allowed() -> bool:
	return os.environ.get("WNN_ALLOW_PY_FALLBACK", "0") == "1"


_ctl = None
_import_error: Exception | None = None
_via_fallback = False

try:
	import ram_controller as _ctl_mod
	_ctl = _ctl_mod
except ImportError as e:
	_import_error = e
	try:
		# Transition fallback: the controller symbols still live in the combined
		# ram_accelerator wheel if the split build hasn't been installed yet.
		import ram_accelerator as _ctl_mod
		_ctl = _ctl_mod
		_via_fallback = True
	except ImportError:
		pass

if _ctl is not None:
	_abi = getattr(_ctl, "ABI_VERSION", 0)
	if _abi != EXPECTED_ABI:
		_import_error = RuntimeError(
			f"ram_controller ABI mismatch: installed={_abi}, expected={EXPECTED_ABI}. "
			f"The installed extension is stale. {BUILD_HINT}"
		)
		_ctl = None

if _ctl is not None:
	from wnn.control.tracking import SINK as _SINK
	if int(getattr(_ctl, "TRACK_SINK", -1)) != _SINK:
		_import_error = RuntimeError(
			f"ram_controller TRACK_SINK={getattr(_ctl, 'TRACK_SINK', None)} != wnn.control.tracking.SINK={_SINK}. {BUILD_HINT}"
		)
		_ctl = None

AVAILABLE = _ctl is not None


def require_accel():
	"""Return the controller extension or raise loudly (no silent fallback)."""
	if _ctl is None:
		raise ImportError(
			f"ram_controller unavailable: {_import_error}. {BUILD_HINT}"
		) from _import_error
	return _ctl


# Eager re-export of the full controller surface so callers can write
# `from wnn.control._accel import AttitudeSim` or `import ... as ra; ra.X`.
# Raises loudly at import if the extension is missing (controller code cannot
# run without it — there is no Python fallback for the Rust hot-path).
_m = require_accel()
for _name in dir(_m):
	if not _name.startswith("_"):
		globals()[_name] = getattr(_m, _name)

if _via_fallback:
	print(
		"[WNN.CONTROL._ACCEL] note: ram_controller not found; using controller "
		"symbols from the combined ram_accelerator wheel (transition fallback).",
		flush=True,
	)
