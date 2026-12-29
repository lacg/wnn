//! Rust port of `src/wnn/control/reward_gated.py::reward_gated_train`.
//!
//! ## Why this exists
//!
//! The Python reward_gated_train is ~459 LOC of orchestration over Rust
//! primitives (AttitudeSim, AttitudePidRs, WnnController.step,
//! WnnController.bptt_train_window, compute_reward). Every step crosses the
//! Python↔Rust boundary, acquires/releases the GIL, marshals args. At 1500
//! steps/episode × 24 episodes/round × 8 rounds × 210 candidates per pop-build
//! = **60M GIL crossings per pop-build**.
//!
//! Phase B (29/05/2026 plan, RCA documented in
//! `project_controller_curriculum_29may.md`):
//!   B.1 — AttitudePidRs Rust port           ✓ DONE 24/05 (commit 3ff51d15)
//!   B.2 — dagger_train_inplace (THIS FILE)  ◄── in progress
//!   B.3 — PyO3 binding + ControllerEvaluator._train_genome wiring
//!   B.4 — Parity test vs reward_gated.py Python reference
//!   B.5 — (optional, follow-up) shape-grouped Rayon batching across genomes
//!
//! ## Design: in-place training, single-controller-per-call
//!
//! The Python ControllerEvaluator already builds WnnController instances and
//! writes warm-start cells via existing Python paths. This module exposes
//!     `dagger_train_inplace(controller, config, target_rpy, eval_episodes, seed)`
//! which takes a `&mut WnnController`, runs the full reward-gated training
//! loop natively, and returns `TrainStats`. ONE Python→Rust crossing per
//! genome, vs the current ~288K per-step crossings.
//!
//! Cross-genome parallelism is left to the Python ThreadPoolExecutor for now
//! (`max_train_workers`); a Rayon batched version is B.5, deferred because
//! WnnController's Send/Sync story needs separate auditing.
//!
//! ## Parity contract
//!
//! Every behavior gated below MUST match `reward_gated.py` exactly:
//!
//!   - RNG: numpy `default_rng(seed)` produces uint32; we use the same
//!     algorithm via `rand_pcg::Pcg64`-like or replicate per-call seeds.
//!     ACTUAL DECISION: receive a list of per-episode seeds from Python so we
//!     don't need to match numpy's RNG bit-for-bit. The OUTER seed produces
//!     a uniform stream of u32 sub-seeds in Python; we mirror that in Rust.
//!   - Quaternion-from-target: `_euler_to_quat_xyz` xyz Tait-Bryan order.
//!   - Gate: see `episode_passes_gate` Python — improvement/quantile modes,
//!     use_best/window/quantile/running flags.
//!   - Train: `_train_on_trajectory` chunks into BPTT windows; first chunk
//!     `reset_state=true`, subsequent chunks carry state. Uses
//!     `WnnController::bptt_train_window` with `topk_per_neuron` and
//!     `protect_learned`.
//!   - Curriculum tilt: `round_tilt_rad` linearly ramps `easy_tilt_deg` →
//!     `full_tilt_deg` across rounds.
//!   - Best-checkpoint: snapshot cells when round fitness > best_fit_so_far;
//!     restore at end if `keep_best_checkpoint`.
//!   - Eval: `eval_closed_loop_reset` with fresh recurrent state per episode,
//!     `seed + 5_000_000` (the magic number IS the contract; do NOT change).
//!
//! The parity test (`tests/test_dagger_train_rust_parity.py`) drives the same
//! genome+seed+config through both Python `reward_gated_train` and Rust
//! `dagger_train_inplace`, asserts the resulting cells match exactly and
//! per-round fitness matches within 1e-6.

#![allow(dead_code)] // Some helpers are used only by the parity test.

use ram_core::cell_mode::CellMode;
use pyo3::prelude::*;

// ----------------------------------------------------------------------------
// Config packed for Rust use. Mirrors RewardGatedConfig fields actually read
// in the reward-gated loop (some Python knobs like `progress` / `target_rpy`
// are loop-external and passed as method args instead).
// ----------------------------------------------------------------------------

#[pyclass]
#[derive(Clone)]
pub struct RewardGatedConfigPacked
{
	// Training loop sizing.
	#[pyo3(get, set)]
	pub num_rounds: usize,
	#[pyo3(get, set)]
	pub episodes_per_round: usize,
	#[pyo3(get, set)]
	pub steps_per_episode: usize,
	#[pyo3(get, set)]
	pub bptt_window: usize,
	#[pyo3(get, set)]
	pub topk_per_neuron: usize,
	#[pyo3(get, set)]
	pub protect_learned: bool,

	// Gate policy.
	/// 0 = improvement, 1 = quantile. String enum on Python side; integer here.
	#[pyo3(get, set)]
	pub gate_mode: u8,
	#[pyo3(get, set)]
	pub gate_use_best: bool,
	#[pyo3(get, set)]
	pub gate_window: usize,
	#[pyo3(get, set)]
	pub gate_quantile: f64,
	#[pyo3(get, set)]
	pub gate_running: bool,

	// Inner write rule: 0 = "pid" (C1), 1 = "student" (C2).
	#[pyo3(get, set)]
	pub target_source: u8,

	// DAGGER teacher (the expert whose action the WNN imitates): 0=PID, 1=LQR,
	// 2=MPC, 3=LQI. LQR/MPC are optimal-control teachers (controller/optimal.rs);
	// they are memoryless so their Option-A integral target is zero. LQI is the
	// STATEFUL optimal teacher (integral-augmented LQR) — integral target active.
	#[pyo3(get, set)]
	pub teacher: u8,
	// Hybrid teachers (both empty = OFF → the scalar `teacher` above, the
	// bit-exact legacy path). `teacher_schedule` = per-ROUND curriculum
	// (indexed min(round, last) — the last entry extends); `teacher_blend` =
	// per-episode round-robin WITHIN every round (episode % len) and overrides
	// schedule+teacher when non-empty. Selection is deterministic — it never
	// draws from the loop RNG, so enabling it cannot perturb episode ICs.
	#[pyo3(get, set)]
	pub teacher_schedule: Vec<u8>,
	#[pyo3(get, set)]
	pub teacher_blend: Vec<u8>,

	// Best-checkpoint snapshot.
	#[pyo3(get, set)]
	pub keep_best_checkpoint: bool,

	// Exploration (C2 only).
	#[pyo3(get, set)]
	pub explore_eps: f64,
	#[pyo3(get, set)]
	pub explore_scale: f64,

	// Curriculum.
	#[pyo3(get, set)]
	pub curriculum: bool,
	#[pyo3(get, set)]
	pub easy_tilt_deg: f64,
	#[pyo3(get, set)]
	pub full_tilt_deg: f64,

	// Episode-config (matches EpisodeConfig fields used inside the loop).
	#[pyo3(get, set)]
	pub dt: f64,
	#[pyo3(get, set)]
	pub max_initial_yaw_rad: f64,
	#[pyo3(get, set)]
	pub max_initial_body_rate: f64,
	#[pyo3(get, set)]
	pub max_initial_yaw_rate: f64,

	// Closed-loop eval after each round.
	#[pyo3(get, set)]
	pub eval_episodes: usize,

	// State-splitting trainer (Phase 6 Rust port). Active when env WNN_STATE_SPLIT=1;
	// then split_train_loop REPLACES the per-traj BPTT step on the gated batch.
	#[pyo3(get, set)]
	pub split_tau: f32,
	#[pyo3(get, set)]
	pub split_clean_gain: f32,
	#[pyo3(get, set)]
	pub split_accum_corr: f32,
	#[pyo3(get, set)]
	pub split_max_rounds: usize,
	#[pyo3(get, set)]
	pub split_k_start: usize,
	#[pyo3(get, set)]
	pub split_coarse_target: usize,
	#[pyo3(get, set)]
	pub split_selective_output: bool,
	// H4 axis curriculum: active attitude axes in the episode IC (inactive =>
	// that axis' initial tilt + body rate zeroed). All-true = full 3-axis (anchor).
	#[pyo3(get, set)]
	pub active_roll: bool,
	#[pyo3(get, set)]
	pub active_pitch: bool,
	#[pyo3(get, set)]
	pub active_yaw: bool,

	// W2 disturbances for the in-search training rollouts + per-round eval
	// (W2.3 train-under-weather). Disabled by default = pre-W2 behavior
	// (including the SmallRng draw sequence — the per-episode disturbance
	// seed is only drawn when enabled). Fields mirror controller::Disturbance;
	// dist_seed here is UNUSED by the training loop (per-episode seeds come
	// from the loop's SmallRng so every episode gets fresh weather).
	#[pyo3(get, set)]
	pub dist_enabled: bool,
	#[pyo3(get, set)]
	pub dist_tau_bias: [f32; 3],
	#[pyo3(get, set)]
	pub dist_gust_sigma: f32,
	#[pyo3(get, set)]
	pub dist_gust_tau_c: f32,
	#[pyo3(get, set)]
	pub dist_motor_asym: [f32; 4],
	#[pyo3(get, set)]
	pub dist_gyro_sigma: f32,
	#[pyo3(get, set)]
	pub dist_gyro_bias_walk: f32,
	#[pyo3(get, set)]
	pub dist_accel_sigma: f32,
	// W2.4 D5 sensor dropout/freeze + D6 observation latency + D7 dynamics
	// randomization (torque-scale jitter). 0-defaults = exactly-off =
	// bit-identical pre-W2.4 rollouts.
	#[pyo3(get, set)]
	pub dist_dropout_prob: f32,
	#[pyo3(get, set)]
	pub dist_dropout_len_steps: u32,
	#[pyo3(get, set)]
	pub dist_obs_delay_steps: u32,
	#[pyo3(get, set)]
	pub dist_torque_scale_jitter: f32,

	// Pure behavior cloning (19/07/2026, single-layer promotion): when true the
	// TEACHER's pwm drives sim.step (labels unchanged — C1 teacher targets), so
	// the student only ever trains on expert-visited states. Combined with
	// num_rounds=1 + gate-off this is classic one-pass BC — the fastest trainer
	// and the covariate-shift baseline. false = DAGGER (student drives), the
	// bit-identical legacy path.
	#[pyo3(get, set)]
	pub expert_drives: bool,

	// AIRFRAME (05/08/2026). The plant used to be hardcoded HERE and in
	// AttitudeSim::new's defaults — two copies, free to drift apart, and a
	// teacher whose linear model does not match the sim it controls produces
	// plausible wrong numbers rather than a crash. Now it arrives from
	// Python's Airframe registry (wnn/control/airframe.py), which carries the
	// citation. Defaults reproduce the pre-airframe synthetic plant EXACTLY so
	// every existing caller and parity anchor stays bit-identical until it
	// opts in.
	#[pyo3(get, set)]
	pub af_arm_length: f32,
	#[pyo3(get, set)]
	pub af_k_thrust: f32,
	#[pyo3(get, set)]
	pub af_k_drag: f32,
	#[pyo3(get, set)]
	pub af_inertia: [f32; 3],
	#[pyo3(get, set)]
	pub af_gravity: f32,
	// FIRMWARE-SOURCED PID CASCADE (05/08/2026). Already in SI — Python's
	// `_SiGains.from_firmware` is the single place degrees and actuator counts are
	// converted, so nothing here or downstream sees a foreign unit. Layout is
	// [roll, pitch, yaw] x [kp, ki, kd, i_limit].
	//
	// `af_pid_attitude_hz == 0.0` means "no cascade gains supplied" and the PID teacher
	// falls back to the legacy hand-tuned single loop — which is what keeps the
	// synthetic-plant parity anchors bit-identical. Any airframe run supplies them.
	#[pyo3(get, set)]
	pub af_pid_att: [f64; 12],
	#[pyo3(get, set)]
	pub af_pid_rate: [f64; 12],
	#[pyo3(get, set)]
	pub af_pid_out_limit_n: f64,
	#[pyo3(get, set)]
	pub af_pid_hover_n: f64,
	#[pyo3(get, set)]
	pub af_pid_attitude_hz: f64,
	#[pyo3(get, set)]
	pub af_pid_lpf_hz: f64,

	// L4 (magnitude-priority output writes, 07/08/2026). BINARY is last-writer-
	// wins, so WHICH record writes a contested cell last decides what it stores;
	// the legacy backward walk hands that to the window's EARLIEST record —
	// arbitrary w.r.t. error magnitude. Both default OFF = bit-identical legacy.
	// Single-layer (sn=0) only: sn>0 records are order-dependent (d's commits
	// feed d-1's solve) and the trainer ignores these flags there.
	/// Arm A: commit section-(d) writes in ascending-|err| order so the
	/// HIGHEST-error record writes last and owns contested cells.
	#[pyo3(get, set)]
	pub write_priority_err: bool,
	/// Arm B: skip output commits for records with |attitude err| below this
	/// floor (degrees) — near-hover mass cannot overwrite corrections. 0 = off.
	#[pyo3(get, set)]
	pub write_err_floor_deg: f32,

	// --- SCOPE C STAGE 1 (13/08/2026): the vertical channel in TRAINING. ---
	// The scorer already flies with translation; without these the trainer would
	// roll out with z frozen and the vertical features constant zero, i.e. the
	// student would learn addresses deploy never visits (the DOB divergence).
	// translation=false ⇒ every pre-stage-1 run is bit-identical.
	#[pyo3(get, set)]
	pub translation: bool,
	/// Vehicle mass (kg) and its per-episode randomization fraction. A PLANT
	/// parameter, never a feature (Luiz, 12/08).
	#[pyo3(get, set)]
	pub af_mass: f32,
	#[pyo3(get, set)]
	pub mass_jitter: f32,
	/// Episode axes: initial altitude offset (m), initial vertical velocity
	/// (m/s), commanded-collective jitter (fraction of hover).
	#[pyo3(get, set)]
	pub alt_offset: f32,
	#[pyo3(get, set)]
	pub init_vz: f32,
	#[pyo3(get, set)]
	pub collective_jitter: f32,
	/// The altitude every episode holds (m).
	#[pyo3(get, set)]
	pub target_altitude: f32,
	/// Outer altitude-PD shaping: closed-loop bandwidth (rad/s), damping, and
	/// the bound on the collective correction. Gains are DERIVED from the plant
	/// inside AltitudePd — these only shape the loop.
	#[pyo3(get, set)]
	pub alt_pd_omega: f32,
	#[pyo3(get, set)]
	pub alt_pd_zeta: f32,
	#[pyo3(get, set)]
	pub alt_pd_max_delta: f32,
	// --- SCOPE C STAGE 2 (14/08/2026): the horizontal channel in TRAINING. ---
	// xy_offset (m) is BOTH the episode axis and the enable: 0.0 draws NOTHING
	// from the rng, so every stage-1 run's random sequence — including the
	// lambda_alt sweep flying while this landed — is untouched.
	#[pyo3(get, set)]
	pub xy_offset: f32,
	/// ABI 48 (09/11/2026, docs/ctrl_dres_failures.md idea #4): per-axis bound (m/s)
	/// of the episode's INITIAL horizontal velocity, U(-v, v) on vx and vy, drawn
	/// right after x0/y0. 0.0 (default) draws NOTHING — every ABI-47 rng sequence
	/// is untouched. Python sets it on the TRAINING config only (--train-init-vxy);
	/// the scorers, the calibration sampler and the recorder never see it.
	#[pyo3(get, set)]
	pub init_vxy: f32,
	/// Reward weight on the RADIAL horizontal position error (0 ⇒ stage-1 reward).
	/// CTRL-17 G4 (26/09/2026): READ by the DAgger gate and the per-round
	/// checkpoint (episode_regime::step_reward). It was plumbed but never read, so
	/// the gate and the checkpoint ranked on attitude only.
	#[pyo3(get, set)]
	pub lambda_pos: f32,
	/// CTRL-17 G4: reward weight on altitude error, -λ_alt·alt_err², read by the
	/// same two consumers. 0.0 ⇒ the attitude-only gate, bit-identically. Python
	/// resolves it (wnn.control.gate_lambdas): the explicit --reward-lambda-alt when
	/// given, else DERIVED from the run's rank weights.
	#[pyo3(get, set)]
	pub lambda_alt: f32,
	/// Outer position-loop shape (gains DERIVED inside PositionLoop; b_xy = g).
	#[pyo3(get, set)]
	pub pos_omega: f32,
	#[pyo3(get, set)]
	pub pos_zeta: f32,
	#[pyo3(get, set)]
	pub pos_max_tilt_rad: f32,
	// --- D0 (11/09/2026): where the DAgger TRAINING teachers ids 1-4 (lqr, mpc,
	// lqi, mpcof) are anchored under translation. 0 = LEGACY: Teacher::from_id's
	// hard-coded 0.5, so the trainer's law is linearized and mixed at 0.5 while the
	// scorer's rival (trace_dagger_rivals) is built at the nominal hover — a 0.72x
	// probed b, a hotter mpc first move, and an mpcof observer that books
	// 0.28·b·u_student as disturbance. 1 = DERIVED: the bank's teacher is built at
	// nominal_hover_pwm() — the SAME function the scorer calls — and every label
	// is re-based on the teacher's own hover (label = neutral + (p − hover_teacher),
	// see teacher_label_f32), which is what also makes PidFw and the delta-label
	// path usable under translation. Off-translation the field is inert.
	#[pyo3(get, set)]
	pub teacher_hover_mode: u8,
	// --- AXIS F (19/09/2026): actuator lag in TRAINING. Molchanov eq. (7) 2%
	// settling time T (s), τ = T/4; 0.0 = OFF = bit-identical to every earlier
	// run. Read by AirframeRs::from_cfg, so the training rollout AND the
	// per-round closed-loop eval fly the same lagged plant the scorers
	// (score_controllers_metal/cpu motor_lag_s) and the classical baselines do.
	// Without this field a lagged cohort would TRAIN lag-free and SCORE lagged —
	// the stage-1 trainer-gap pattern, caught 19/09 before axis F flew.
	#[pyo3(get, set)]
	pub motor_lag_s: f32,
	// --- ABI 32 (31/10/2026): the real-life plant (Luiz option A). Read by
	// AirframeRs::from_cfg exactly like motor_lag_s, so the training rollout,
	// per-round eval, calibration sampler and recorder fly the plant the scorers
	// do. Translation-only (refused otherwise in validate_abi32). OFF ⇒ ABI 31.
	#[pyo3(get, set)]
	pub imu_specific_force: bool,
	#[pyo3(get, set)]
	pub rotor_drag: f32,
	// CTRL-17 G5: the DAgger gate's step_reward and the checkpoint eval measure
	// attitude error against the position loop's tilt reference (pos_omega /
	// pos_zeta / pos_max_tilt_rad — the teacher's own loop) instead of level.
	// Requires the horizontal channel (xy_offset > 0). false ⇒ legacy level.
	#[pyo3(get, set)]
	pub att_err_tilt_ref: bool,
	// ABI 38 (Luiz 06/11/2026, "train the same way, asymmetric"): the D3 per-
	// EPISODE motor-asymmetry magnitude. Each training episode flies
	// dist_motor_asym × (1 + U(−mag, +mag)) per motor — the scorer's distribution
	// (controller::train_motor_asym) — instead of the FIXED multipliers alone, which
	// left the trainer on an effectively symmetric plant while every scorer pool
	// flies a ±mag airframe (W2 shortcut 59c824c6, never a design decision).
	// Read wherever a training episode arms its weather (apply_cfg_disturbance:
	// DAgger rollouts, per-round eval, calibration sampler) and by the MEMORY
	// recorder. 0.0 ⇒ bit-identical to ABI 37.
	#[pyo3(get)]
	pub dist_motor_asym_mag: f32,
	// --- CTRL-46 (ABI 46), item 1: the DAgger walk's WRITE RULE for the direct-write
	// modes (`--write-rule {last,vote}` + `--vote-share θ`, the IDS ids_write_rule /
	// ids_vote_share vocabulary). false ⇒ `WriteRule::LastWrite` (BINARY/TERNARY/PLN) /
	// the QUAD nudge — today's writer, bit-identical. true ⇒ `WriteRule::Vote(share)`
	// (ram_core resolve_controller; QUAD refused at the first round): every visit of a
	// round goes to a signed tally committed once per round (vote_tally.rs).
	// vote_share None ⇒ θ = 0.5 (the plain majority); set only with write_vote.
	#[pyo3(get)]
	pub write_vote: bool,
	#[pyo3(get)]
	pub vote_share: Option<f64>,
	// --- CTRL-46 (ABI 46), item 2: the attitude the DAgger LABEL is built from
	// (`--dagger-label-attitude {true,estimate}`). false ⇒ the TRUE quaternion
	// (sim.quaternion(), bit-identical). true ⇒ the student's own Mahony estimate
	// (obs_att_estimator — the attitude it actually observes), so the label carries no
	// K_θ·(θ_true − θ_est) term the student cannot see (docs/ctrl_steady_gap_teacher.md
	// §4 H1). Only the label: the scorer's teacher rows, the calibration sampler and
	// the recorder are untouched; expert_drives (teacher flies on its label) is refused.
	#[pyo3(get)]
	pub dagger_label_estimate: bool,
	// --- L3 (ABI 51, `--alt-integral {off, pi, pole3}`): the altitude integrator in
	// front of the altitude PD (altitude_integrator.rs) — 0 off (bit-identical), 1 pi,
	// 2 pole3. Per episode the teacher's label / flown cascade (OuterLoops) integrates the
	// TRUE altitude and the student's `alt_err` observation (feed_live_obs) its own SENSED z
	// (ABI 80, episode_regime::AltitudeSensing — one value without a position sensor) in
	// every training rollout: DAgger, per-round eval, calibration sampler, recorder.
	// Translation only; pole3 needs alt_pd_zeta == 1.
	#[pyo3(get)]
	pub alt_integral: u8,
	// --- CTRL-86 S1/S2 (ABI 65): the real-life plant's actuator extras, read by
	// AirframeRs::from_cfg through plant_opts() exactly like rotor_drag — so every sim
	// it builds (DAgger rollouts, per-round eval, calibration sampler, recorder) flies
	// the plant the scorers do. motor_lag_down_s = the spin-down 2% settling time
	// (0 ⇒ symmetric, the ABI-64 lag); pwm_min = the armed-idle floor (0 ⇒ none).
	// Translation-only, like the rest of PlantOpts (validate_abi32).
	#[pyo3(get)]
	pub motor_lag_down_s: f32,
	#[pyo3(get)]
	pub pwm_min: f32,
	/// CTRL-83 D2 (ABI 66, OPT-IN): anchor every training episode's collective at the
	/// NOMINAL hover (af_mass) × (1 + collective jitter) instead of the TRUE mass draw's —
	/// the information a real outer loop has (it does not know the payload). The plant still
	/// flies the true mass and the rng draw order is unchanged. false ⇒ the ABI-65 trainer.
	/// The WNN scorers' twin is their `anchor_mass` kwarg: a lineage trained with this on
	/// must be scored with anchor_mass = af_mass, and vice versa.
	#[pyo3(get)]
	pub anchor_nominal_mass: bool,
	/// CTRL-87 (ABI 68, OPT-IN): the per-episode TRAINING motor-lag spread (lo, hi) in s —
	/// every training episode's plant flies T ~ U(lo, hi) drawn from its weather seed
	/// (train_lag_range.rs, armed in arm_cfg_disturbance: DAgger rollouts, per-round eval,
	/// calibration sampler, recorder) while the teachers and the student's actuator twin
	/// stay at the nominal `motor_lag_s`. None ⇒ the fixed lag, the ABI-66 trainer.
	#[pyo3(get)]
	pub train_motor_lag_range: Option<(f32, f32)>,
	/// CTRL-89 (ABI 70, OPT-IN): the TRAINING plant jitter — every training episode's plant
	/// flies inertia × s_e, s_e ~ U(1 − j, 1 + j) (joint diagonal), and a command delay of
	/// n_e steps drawn from `train_latency_ms` (lo, hi) ms, both from its weather seed
	/// (plant_jitter.rs, armed in arm_cfg_disturbance). Teachers / twins stay nominal.
	/// 0.0 / None ⇒ the ABI-68 trainer.
	#[pyo3(get)]
	pub train_inertia_jitter: f32,
	#[pyo3(get)]
	pub train_latency_ms: Option<(f32, f32)>,
	/// CTRL-92 (ABI 72, OPT-IN, `--teacher-privileged`): the DAgger teacher reads the
	/// episode's TRUE plant (per-motor thrust factor, mass, lag, inertia, torque scale)
	/// and governs saturation by priority allocation (privileged.rs). Teacher-only: the
	/// student, the scorers and the rivals never see it. Needs the mpcof cascade teacher,
	/// a CTBR student, translation and the weather. false ⇒ the ABI-70 trainer.
	#[pyo3(get)]
	pub teacher_privileged: bool,
	/// CTRL-92 (`--teacher-drop-infeasible`, needs teacher_privileged): a training
	/// episode whose yaw-sacrificing hover T/W is below 1 (physically infeasible for any
	/// allocator) is rolled out but never trained on.
	#[pyo3(get)]
	pub teacher_drop_infeasible: bool,
	/// CTRL-100 (ABI 75, OPT-IN, `--pos-sensor-*`): the POSITION SENSOR the STUDENT reads in
	/// every training host (DAgger rollouts + per-round eval, calibration sampler, MEMORY
	/// recorder) — armed in arm_cfg_disturbance on the episode's weather seed. The TEACHERS
	/// keep the truth (a privileged labeller: the label is what the cascade would command on
	/// the true state; the student learns it from what it can measure). Needs translation and
	/// the weather. With alt_integral the teacher and the student run separate integrators
	/// (ABI 80, AltitudeSensing: truth vs sensed z). None ⇒ the ABI-74 trainer.
	pub pos_sensor: Option<crate::pos_sensor::PosSensorSpec>,
	/// CTRL-101 Phase A (ABI 78, OPT-IN, `--track fig8`): every training episode (DAgger
	/// rollouts + per-round eval, calibration sampler) draws its reference (track_spec.rs,
	/// after the collective jitter) and arms it on the sim; the student's e_x/e_y read
	/// p_ref − p, the teacher flies the Amendment-1 tracking law. Needs the horizontal
	/// channel. None ⇒ the ABI-76 trainer (no draw, no table).
	pub(crate) track: Option<crate::track_spec::TrackSpec>,
	/// CTRL-117 (ABI 85, `--track-att-ref`): the G5 TRACKING attitude-error reference the gate,
	/// the checkpoint and the L4 priority read (episode_regime::att_err_ref_for) — the law's tilt
	/// on a(t + lead) (Led, ABI 84) or a(t) (Now). The teacher's law / labels and the student's
	/// observation keep the lead. Now needs `track` and att_err_tilt_ref.
	pub(crate) track_att_ref: crate::track_att_ref::TrackAttRef,
	/// T/W-tail training mix (ABI 89, OPT-IN, `--train-tw-tail-mix`; tw_tail.rs): a share of the
	/// TRAINING episodes (DAgger rollouts + per-round eval, calibration sampler, MEMORY recorder)
	/// fly a plant rejection-sampled from this config's own mass / wear prior, conditioned on a
	/// thrust-to-weight tail. Scorers never read it. Needs translation and the weather. None ⇒
	/// the ABI-88 trainer, byte-identical (no extra loop-rng draw).
	pub(crate) train_tw_tail: Option<crate::tw_tail::TwTailMix>,
	/// CTRL-152 (ABI 97, OPT-IN, `--teacher-pos-omega`): the position-loop ω_n (rad/s) the TEACHER
	/// flies (pos_loop_for: the label cascade, its tracking law, the calibration sampler and the
	/// MEMORY recorder) and that the student's obs_tilt_ref_err law must carry. `pos_omega` keeps
	/// its other job — the G5 attitude-error REFERENCE (att_err_ref_for: gate, checkpoint, L4
	/// priority), the scorers' reference. 0.0 ⇒ follows pos_omega: the ABI-96 trainer, bit-identical.
	#[pyo3(get)]
	pub teacher_pos_omega: f32,
	/// CTRL-207 (OPT-IN, `set_train_mass_range`): the training episodes' mass as a uniform draw between two factors of af_mass
	/// (train_mass_range.rs) in place of af_mass·(1 ± mass_jitter). None ⇒ the symmetric draw, bit for bit.
	pub(crate) train_mass_range: Option<crate::train_mass_range::TrainMassRange>,
	/// CTRL-207 (OPT-IN, `set_train_lag_delay_trade`): the training motor lag and command delay as a traded pair
	/// (lag_delay_trade.rs). false ⇒ the two independent draws, bit for bit.
	pub(crate) train_lag_delay_trade: bool,
	/// CTRL-219 (OPT-IN, `set_ordinary_day`): every training episode's ordinary day (ordinary_day.rs), from its weather seed. None ⇒ nothing.
	pub(crate) ordinary_day: Option<crate::ordinary_day::OrdinaryDay>,
}

#[pymethods]
impl RewardGatedConfigPacked
{
	#[new]
	#[pyo3(signature = (
		num_rounds = 8, episodes_per_round = 24, steps_per_episode = 2000,
		bptt_window = 32, topk_per_neuron = 4, protect_learned = false,
		gate_mode = 0, gate_use_best = false, gate_window = 0,
		gate_quantile = 0.5, gate_running = true, target_source = 0,
		teacher = 0, teacher_schedule = vec![], teacher_blend = vec![],
		keep_best_checkpoint = true, explore_eps = 0.0, explore_scale = 0.1,
		curriculum = true, easy_tilt_deg = 8.0, full_tilt_deg = 30.0,
		dt = 0.001, max_initial_yaw_rad = 0.5235987756, // ~30deg
		max_initial_body_rate = 0.5, max_initial_yaw_rate = 0.3,
		eval_episodes = 20,
		split_tau = 0.1, split_clean_gain = 0.999, split_accum_corr = 0.9,
		split_max_rounds = 5, split_k_start = 1, split_coarse_target = 32,
		split_selective_output = true,
		active_roll = true, active_pitch = true, active_yaw = true,
		dist_enabled = false, dist_tau_bias = [0.0, 0.0, 0.0],
		dist_gust_sigma = 0.0, dist_gust_tau_c = 0.1,
		dist_motor_asym = [1.0, 1.0, 1.0, 1.0],
		dist_gyro_sigma = 0.0, dist_gyro_bias_walk = 0.0, dist_accel_sigma = 0.0,
		dist_dropout_prob = 0.0, dist_dropout_len_steps = 0,
		dist_obs_delay_steps = 0, dist_torque_scale_jitter = 0.0,
		expert_drives = false,
		af_arm_length = 0.075, af_k_thrust = 2.4, af_k_drag = 0.05,
		af_inertia = [0.0023, 0.0023, 0.0046], af_gravity = 9.81,
		af_pid_att = [0.0; 12], af_pid_rate = [0.0; 12],
		af_pid_out_limit_n = 0.0, af_pid_hover_n = 0.0,
		af_pid_attitude_hz = 0.0, af_pid_lpf_hz = 0.0,
		write_priority_err = false, write_err_floor_deg = 0.0,
		translation = false, af_mass = 0.0, mass_jitter = 0.0,
		alt_offset = 0.0, init_vz = 0.0, collective_jitter = 0.0,
		target_altitude = 0.0,
		alt_pd_omega = 2.0, alt_pd_zeta = 1.0, alt_pd_max_delta = 0.25,
			xy_offset = 0.0, lambda_pos = 0.0, lambda_alt = 0.0,
		pos_omega = 1.0, pos_zeta = 1.0, pos_max_tilt_rad = 0.5236,
		teacher_hover_mode = 0,
		motor_lag_s = 0.0,
		imu_specific_force = false, rotor_drag = 0.0, att_err_tilt_ref = false,
		dist_motor_asym_mag = 0.0,
		write_vote = false, vote_share = None, dagger_label_estimate = false,
		init_vxy = 0.0,
		alt_integral = 0,
		motor_lag_down_s = 0.0, pwm_min = 0.0,
		anchor_nominal_mass = false,
		train_motor_lag_range = None,
		train_inertia_jitter = 0.0, train_latency_ms = None,
		teacher_privileged = false, teacher_drop_infeasible = false,
		pos_sensor = None,
		track = None,
		track_att_ref = "led",
		train_tw_tail = None,
		teacher_pos_omega = 0.0,
))]
	#[allow(clippy::too_many_arguments)]
	pub fn new(
		num_rounds: usize,
		episodes_per_round: usize,
		steps_per_episode: usize,
		bptt_window: usize,
		topk_per_neuron: usize,
		protect_learned: bool,
		gate_mode: u8,
		gate_use_best: bool,
		gate_window: usize,
		gate_quantile: f64,
		gate_running: bool,
		target_source: u8,
		teacher: u8,
		teacher_schedule: Vec<u8>,
		teacher_blend: Vec<u8>,
		keep_best_checkpoint: bool,
		explore_eps: f64,
		explore_scale: f64,
		curriculum: bool,
		easy_tilt_deg: f64,
		full_tilt_deg: f64,
		dt: f64,
		max_initial_yaw_rad: f64,
		max_initial_body_rate: f64,
		max_initial_yaw_rate: f64,
		eval_episodes: usize,
		split_tau: f32,
		split_clean_gain: f32,
		split_accum_corr: f32,
		split_max_rounds: usize,
		split_k_start: usize,
		split_coarse_target: usize,
		split_selective_output: bool,
		active_roll: bool,
		active_pitch: bool,
		active_yaw: bool,
		dist_enabled: bool,
		dist_tau_bias: [f32; 3],
		dist_gust_sigma: f32,
		dist_gust_tau_c: f32,
		dist_motor_asym: [f32; 4],
		dist_gyro_sigma: f32,
		dist_gyro_bias_walk: f32,
		dist_accel_sigma: f32,
		dist_dropout_prob: f32,
		dist_dropout_len_steps: u32,
		dist_obs_delay_steps: u32,
		dist_torque_scale_jitter: f32,
		expert_drives: bool,
		af_arm_length: f32,
		af_k_thrust: f32,
		af_k_drag: f32,
		af_inertia: [f32; 3],
		af_gravity: f32,
		af_pid_att: [f64; 12],
		af_pid_rate: [f64; 12],
		af_pid_out_limit_n: f64,
		af_pid_hover_n: f64,
		af_pid_attitude_hz: f64,
		af_pid_lpf_hz: f64,
		write_priority_err: bool,
		write_err_floor_deg: f32,
		translation: bool,
		af_mass: f32,
		mass_jitter: f32,
		alt_offset: f32,
		init_vz: f32,
		collective_jitter: f32,
		target_altitude: f32,
		alt_pd_omega: f32,
		alt_pd_zeta: f32,
		alt_pd_max_delta: f32,
		xy_offset: f32,
		lambda_pos: f32,
		lambda_alt: f32,
		pos_omega: f32,
		pos_zeta: f32,
		pos_max_tilt_rad: f32,
		teacher_hover_mode: u8,
		motor_lag_s: f32,
		imu_specific_force: bool,
		rotor_drag: f32,
		att_err_tilt_ref: bool,
		dist_motor_asym_mag: f32,
		write_vote: bool,
		vote_share: Option<f64>,
		dagger_label_estimate: bool,
		init_vxy: f32,
		alt_integral: u8,
		motor_lag_down_s: f32,
		pwm_min: f32,
		anchor_nominal_mass: bool,
		train_motor_lag_range: Option<(f32, f32)>,
		train_inertia_jitter: f32,
		train_latency_ms: Option<(f32, f32)>,
		teacher_privileged: bool,
		teacher_drop_infeasible: bool,
		pos_sensor: Option<Vec<f32>>,
		track: Option<Vec<f32>>,
		track_att_ref: &str,
		train_tw_tail: Option<(f32, f32, f32, f32)>,
		teacher_pos_omega: f32,
	) -> PyResult<Self>
	{
		let train_tw_tail = crate::tw_tail::TwTailMix::from_kwarg(train_tw_tail).map_err(pyo3::exceptions::PyValueError::new_err)?;
		let pos_sensor = crate::pos_sensor::PosSensorSpec::from_kwarg(pos_sensor.as_deref(), dt as f32)
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
		let track = crate::track_spec::TrackSpec::from_kwarg(track.as_deref()).map_err(pyo3::exceptions::PyValueError::new_err)?;
		let track_att_ref = crate::stage1::parse_track_att_ref(track_att_ref, "RewardGatedConfigPacked")
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
		let cfg = Self {
			num_rounds,
			episodes_per_round,
			steps_per_episode,
			bptt_window,
			topk_per_neuron,
			protect_learned,
			gate_mode,
			gate_use_best,
			gate_window,
			gate_quantile,
			gate_running,
			target_source,
			teacher,
			teacher_schedule,
			teacher_blend,
			keep_best_checkpoint,
			explore_eps,
			explore_scale,
			curriculum,
			easy_tilt_deg,
			full_tilt_deg,
			dt,
			max_initial_yaw_rad,
			max_initial_body_rate,
			max_initial_yaw_rate,
			eval_episodes,
			split_tau,
			split_clean_gain,
			split_accum_corr,
			split_max_rounds,
			split_k_start,
			split_coarse_target,
			split_selective_output,
			active_roll,
			active_pitch,
			active_yaw,
			dist_enabled,
			dist_tau_bias,
			dist_gust_sigma,
			dist_gust_tau_c,
			dist_motor_asym,
			dist_gyro_sigma,
			dist_gyro_bias_walk,
			dist_accel_sigma,
			dist_dropout_prob,
			dist_dropout_len_steps,
			dist_obs_delay_steps,
			dist_torque_scale_jitter,
			expert_drives,
			af_arm_length,
			af_k_thrust,
			af_k_drag,
			af_inertia,
			af_gravity,
			af_pid_att,
			af_pid_rate,
			af_pid_out_limit_n,
			af_pid_hover_n,
			af_pid_attitude_hz,
			af_pid_lpf_hz,
			translation,
			af_mass,
			mass_jitter,
			alt_offset,
			init_vz,
			collective_jitter,
			target_altitude,
			alt_pd_omega,
			alt_pd_zeta,
			alt_pd_max_delta,
			write_priority_err,
			write_err_floor_deg,
			xy_offset,
			lambda_pos,
			lambda_alt,
			pos_omega,
			pos_zeta,
			pos_max_tilt_rad,
			teacher_hover_mode,
			motor_lag_s,
			imu_specific_force,
			rotor_drag,
			att_err_tilt_ref,
			dist_motor_asym_mag,
			write_vote,
			vote_share,
			dagger_label_estimate,
			init_vxy,
			alt_integral,
			motor_lag_down_s,
			pwm_min,
			anchor_nominal_mass,
			train_motor_lag_range,
			train_inertia_jitter,
			train_latency_ms,
			teacher_privileged,
			teacher_drop_infeasible,
			pos_sensor,
			track,
			track_att_ref,
			train_tw_tail,
			teacher_pos_omega,
			train_mass_range: None,
			train_lag_delay_trade: false,
			ordinary_day: None,
		};
		cfg.validate_teacher_pos_omega().map_err(pyo3::exceptions::PyValueError::new_err)?;
		cfg.validate_tw_tail().map_err(pyo3::exceptions::PyValueError::new_err)?;
		cfg.validate_pos_sensor().map_err(pyo3::exceptions::PyValueError::new_err)?;
		cfg.validate_track().map_err(pyo3::exceptions::PyValueError::new_err)?;
		cfg.validate_privileged().map_err(pyo3::exceptions::PyValueError::new_err)?;
		if anchor_nominal_mass && !translation
		{
			return Err(pyo3::exceptions::PyValueError::new_err(
				"anchor_nominal_mass needs translation (there is no collective anchor without it)",
			));
		}
		cfg.validate_abi32().map_err(pyo3::exceptions::PyValueError::new_err)?;
		cfg.validate_lag_range().map_err(pyo3::exceptions::PyValueError::new_err)?;
		cfg.validate_plant_jitter().map_err(pyo3::exceptions::PyValueError::new_err)?;
		cfg.validate_alt_integral().map_err(pyo3::exceptions::PyValueError::new_err)?;
		cfg.write_vote_share().map_err(pyo3::exceptions::PyValueError::new_err)?;
		cfg.validate_init_vxy().map_err(pyo3::exceptions::PyValueError::new_err)?;
		if !(dist_motor_asym_mag.is_finite() && (0.0..1.0).contains(&dist_motor_asym_mag))
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"dist_motor_asym_mag = {dist_motor_asym_mag} must be in [0, 1) (a multiplier 1 + U(−mag, mag))"
			)));
		}
		Ok(cfg)
	}

	/// CTRL-207: the training mass drawn uniformly in [lo, hi) x the nominal mass (train_mass_range.rs). A setter, not a constructor
	/// argument, so every existing call builds the same config.
	fn set_train_mass_range(&mut self, lo: f32, hi: f32) -> PyResult<()>
	{
		let refuse = |e: String| pyo3::exceptions::PyValueError::new_err(e);
		let range = crate::train_mass_range::TrainMassRange::new(lo, hi).map_err(refuse)?;
		if !self.translation
		{
			return Err(refuse("train_mass_range needs translation (the mass is a plant draw)".into()));
		}
		if self.train_tw_tail.is_some()
		{
			return Err(refuse("train_mass_range: the T/W-tail mix samples the symmetric mass prior (tw_tail.rs); the two are not combined".into()));
		}
		self.train_mass_range = Some(range);
		Ok(())
	}

	/// CTRL-207: slow motors only with short delays (lag_delay_trade.rs); needs both training ranges.
	fn set_train_lag_delay_trade(&mut self) -> PyResult<()>
	{
		crate::lag_delay_trade::validate(self.lag_range(), &self.plant_jitter()).map_err(pyo3::exceptions::PyValueError::new_err)?;
		self.train_lag_delay_trade = true;
		Ok(())
	}

	/// CTRL-219: fly every training episode on an ordinary day; `fields` = the scorers' `ordinary_day` kwarg (ordinary_day_fields()).
	fn set_ordinary_day(&mut self, fields: Vec<f32>) -> PyResult<()>
	{
		let refuse = |e: String| pyo3::exceptions::PyValueError::new_err(e);
		if !(self.translation && self.dist_enabled)
		{
			return Err(refuse("ordinary_day needs translation and the weather on (its per-episode seed keys the draws)".into()));
		}
		self.ordinary_day = crate::ordinary_day::OrdinaryDay::from_kwarg(Some(&fields), self.dt as f32, self.af_k_thrust).map_err(refuse)?;
		Ok(())
	}

	/// CTRL-207: whether the training lag and delay are a traded pair.
	#[getter]
	fn train_lag_delay_trade(&self) -> bool
	{
		self.train_lag_delay_trade
	}

	/// CTRL-207: the training mass range (factors of the nominal mass); None = the symmetric draw.
	#[getter]
	fn train_mass_range(&self) -> Option<(f32, f32)>
	{
		self.train_mass_range.map(|r| r.kwarg())
	}

	/// CTRL-101 (ABI 78): the TRAIN tracking spec as its 7 kwarg floats (None = off).
	#[getter]
	fn track(&self) -> Option<Vec<f32>>
	{
		self.track.map(|t| t.to_kwarg())
	}

	/// CTRL-117 (ABI 85): the G5 tracking reference's feed-forward row ("led" | "now").
	#[getter]
	fn track_att_ref(&self) -> &'static str
	{
		self.track_att_ref.as_str()
	}

	/// ABI 89: the T/W-tail training mix as its kwarg (p_lo, lo, p_hi, hi); None = off.
	#[getter]
	fn train_tw_tail(&self) -> Option<(f32, f32, f32, f32)>
	{
		self.train_tw_tail.map(|t| t.kwarg())
	}
}

impl RewardGatedConfigPacked
{
	/// CTRL-152 (ABI 97): the position-loop ω_n the teacher flies — teacher_pos_omega when set,
	/// else pos_omega (the ABI-96 single-ω config).
	pub(crate) fn teacher_omega(&self) -> f32
	{
		if self.teacher_pos_omega > 0.0 { self.teacher_pos_omega } else { self.pos_omega }
	}

	/// CTRL-152 (ABI 97): teacher_pos_omega is 0 (off) or a finite ω > 0, and only where a
	/// teacher position loop exists (translation with the horizontal channel) — never inert.
	pub(crate) fn validate_teacher_pos_omega(&self) -> Result<(), String>
	{
		let w = self.teacher_pos_omega;
		if w == 0.0
		{
			return Ok(());
		}
		if !(w.is_finite() && w > 0.0)
		{
			return Err(format!("teacher_pos_omega = {w} must be 0 (off: follow pos_omega) or a finite omega_n > 0 rad/s"));
		}
		if !self.translation || self.xy_offset <= 0.0
		{
			return Err("teacher_pos_omega needs translation with xy_offset > 0: without the horizontal channel \
			            the teacher flies no position loop, so the flag would be inert"
				.into());
		}
		Ok(())
	}

	/// ABI 89: the TRAINING plant prior the T/W-tail mix rejection-samples — the trainer's own
	/// mass draw (af_mass, mass_jitter) and per-episode wear draw (dist_motor_asym, _mag).
	pub(crate) fn tw_plant_prior(&self) -> crate::tw_tail::PlantPrior
	{
		crate::tw_tail::PlantPrior {
			nominal_mass: self.af_mass,
			mass_jitter: self.mass_jitter,
			wear_base: self.dist_motor_asym,
			wear_mag: self.dist_motor_asym_mag,
			k_thrust: self.af_k_thrust,
			gravity: self.af_gravity,
		}
	}

	/// ABI 89: the T/W-tail mix's refusals (translation: the mass; the weather: the wear).
	pub(crate) fn validate_tw_tail(&self) -> Result<(), String>
	{
		let Some(mix) = self.train_tw_tail
		else
		{
			return Ok(());
		};
		if !(self.translation && self.dist_enabled && self.af_mass > 0.0)
		{
			return Err("train_tw_tail needs translation (the mass draw) and the weather (the wear draw)".into());
		}
		mix.validate_reach(&self.tw_plant_prior())
	}

	/// ABI 89: a loop-rng training host's tail plant for its next episode. Off ⇒ None and NO
	/// draw (the loop rng is untouched); on ⇒ one u64 (the tail seed), then the mix's verdict.
	pub(crate) fn tw_tail_draw(&self, rng: &mut SmallRng) -> Option<crate::tw_tail::TailPlant>
	{
		let mix = self.train_tw_tail?;
		let seed: u64 = rng.gen();
		mix.draw(&self.tw_plant_prior(), seed)
	}

	/// ABI 89: the tail plant of a host keyed on an episode seed (the MEMORY recorder).
	pub(crate) fn tw_tail_for_seed(&self, seed: u64) -> Option<crate::tw_tail::TailPlant>
	{
		self.train_tw_tail.and_then(|mix| mix.draw(&self.tw_plant_prior(), seed))
	}

	/// ABI 32: the real-life plant options, validated (finite k_d >= 0).
	pub(crate) fn plant_opts(&self) -> crate::plant_opts::PlantOpts
	{
		crate::plant_opts::PlantOpts::new(self.imu_specific_force, self.rotor_drag)
			.and_then(|p| p.with_actuator(self.motor_lag_s, self.motor_lag_down_s, self.pwm_min))
			.expect("RewardGatedConfigPacked: plant options validated at construction")
	}

	/// CTRL-92 (ABI 72): the privileged teacher's config-level refusals (the CTBR-student
	/// and teacher-id checks run in validate_ctbr_regime, which sees the controller).
	pub(crate) fn validate_privileged(&self) -> Result<(), String>
	{
		if self.teacher_drop_infeasible && !self.teacher_privileged
		{
			return Err("teacher_drop_infeasible needs teacher_privileged (the feasibility test reads the true plant)".into());
		}
		if self.teacher_privileged && !(self.translation && self.dist_enabled)
		{
			return Err(
				"teacher_privileged needs translation (the true mass) and the weather (the true per-motor wear)".into(),
			);
		}
		let all_mpcof = std::iter::once(self.teacher)
			.chain(self.teacher_schedule.iter().copied())
			.chain(self.teacher_blend.iter().copied())
			.all(|id| id == 4);
		if self.teacher_privileged && !all_mpcof
		{
			return Err(
				"teacher_privileged: every teacher the config selects must be mpcof (id 4) — the privileged law is its cascade"
					.into(),
			);
		}
		Ok(())
	}

	/// CTRL-87 (ABI 68): the training lag spread, validated (None ⇒ the fixed lag).
	pub(crate) fn lag_range(&self) -> Option<crate::train_lag_range::TrainLagRange>
	{
		crate::train_lag_range::TrainLagRange::from_kwarg(self.train_motor_lag_range)
			.expect("RewardGatedConfigPacked: train_motor_lag_range validated at construction")
	}

	/// CTRL-87: a lag range needs a lag-on symmetric nominal actuator, translation and the weather.
	pub(crate) fn validate_lag_range(&self) -> Result<(), String>
	{
		match crate::train_lag_range::TrainLagRange::from_kwarg(self.train_motor_lag_range)?
		{
			None => Ok(()),
			Some(r) => r.require_host(
				self.plant_opts().actuator(self.motor_lag_s),
				self.translation,
				self.dist_enabled,
				"RewardGatedConfigPacked",
			),
		}
	}

	/// CTRL-101 (ABI 78): tracking needs the horizontal channel (translation, xy_offset > 0):
	/// the tracking teacher IS the position loop. z_ref stays constant, so the altitude
	/// channel (PD, L3 integrator) is untouched.
	pub(crate) fn validate_track(&self) -> Result<(), String>
	{
		if self.track.is_some() && !(self.translation && self.xy_offset > 0.0)
		{
			return Err("track needs translation and the horizontal channel (xy_offset > 0): the tracking teacher is the position loop".into());
		}
		// CTRL-117: Now evaluates the TRACKING law's tilt — it needs the G5 tilt reference and a reference.
		if self.track_att_ref != crate::track_att_ref::TrackAttRef::Led && !(self.track.is_some() && self.att_err_tilt_ref)
		{
			return Err(format!(
				"track_att_ref={} needs track and att_err_tilt_ref (it moves the G5 TRACKING attitude-error reference)",
				self.track_att_ref.as_str()
			));
		}
		Ok(())
	}

	/// CTRL-101: the teacher's tracking feed-forward drag constant k_d (Amendment 1: the
	/// TRUE plant's rotor drag for the privileged / training teacher — cfg.rotor_drag is the
	/// plant every training sim flies).
	pub(crate) fn track_drag_k(&self) -> f64
	{
		self.rotor_drag as f64
	}

	/// CTRL-100 (ABI 75): the student's position sensor needs translation and the weather
	/// (its draws' seed). ABI 80: the L3 altitude integrator composes with it — the
	/// truth-fed teacher and the sensor-fed student each run their own (AltitudeSensing).
	pub(crate) fn validate_pos_sensor(&self) -> Result<(), String>
	{
		if self.pos_sensor.is_none()
		{
			return Ok(());
		}
		if !(self.translation && self.dist_enabled)
		{
			return Err("pos_sensor needs translation and the weather (its per-episode draws are keyed on the weather seed)".into());
		}
		Ok(())
	}

	/// CTRL-89 (ABI 70): the training plant jitter, validated (OFF ⇒ the ABI-68 trainer).
	pub(crate) fn plant_jitter(&self) -> crate::plant_jitter::PlantJitter
	{
		crate::plant_jitter::PlantJitter::new(self.train_inertia_jitter, self.train_latency_ms, self.dt as f32)
			.expect("RewardGatedConfigPacked: train_inertia_jitter / train_latency_ms validated at construction")
	}

	/// CTRL-89: the jitter needs translation and the weather (its draws' seed).
	pub(crate) fn validate_plant_jitter(&self) -> Result<(), String>
	{
		crate::plant_jitter::PlantJitter::new(self.train_inertia_jitter, self.train_latency_ms, self.dt as f32)?
			.require_host(self.translation, self.dist_enabled, "RewardGatedConfigPacked")
	}

	/// L3 (ABI 51): the altitude integrator needs the altitude loop it sits in front of
	/// (translation), a known mode, and — for pole3 — zeta = 1. Off validates nothing.
	pub(crate) fn validate_alt_integral(&self) -> Result<(), String>
	{
		if self.alt_integral == 0
		{
			return Ok(());
		}
		if !self.translation
		{
			return Err(format!(
				"alt_integral = {} needs translation: without it there is no altitude loop to integrate",
				self.alt_integral
			));
		}
		crate::altitude_integrator::AltitudeIntegrator::from_plant(
			self.alt_integral,
			self.af_mass as f64,
			self.af_gravity as f64,
			self.af_k_thrust as f64,
			self.alt_pd_omega as f64,
			self.alt_pd_zeta as f64,
			self.alt_pd_max_delta as f64,
			self.dt as f32,
		)
		.map(|_| ())
	}

	/// ABI 48: init_vxy must be a finite bound >= 0, and > 0 only where the horizontal
	/// channel exists (translation && xy_offset > 0) — elsewhere it would be ignored.
	pub(crate) fn validate_init_vxy(&self) -> Result<(), String>
	{
		if !(self.init_vxy.is_finite() && self.init_vxy >= 0.0)
		{
			return Err(format!("init_vxy = {} must be a finite bound >= 0 (m/s)", self.init_vxy));
		}
		if self.init_vxy > 0.0 && !(self.translation && self.xy_offset > 0.0)
		{
			return Err(format!(
				"init_vxy = {} needs the horizontal channel (translation and xy_offset > 0): \
				 without it no horizontal state is drawn and the velocity would be ignored",
				self.init_vxy
			));
		}
		Ok(())
	}

	/// CTRL-46: the vote share the DAgger walk tallies with, None for the mode's own
	/// writer. `vote_share` without `write_vote`, or a θ off (0, 0.5] / the 1/100 grid,
	/// is an error (ram_core VoteShare::from_theta — the IDS-56 validation).
	pub(crate) fn write_vote_share(&self) -> Result<Option<ram_core::vote_share::VoteShare>, String>
	{
		match (self.write_vote, self.vote_share)
		{
			(false, None) => Ok(None),
			(false, Some(t)) => Err(format!("vote_share={t} is only valid with write_vote (write rule 'vote')")),
			(true, None) => Ok(Some(ram_core::vote_share::VoteShare::MAJORITY)),
			(true, Some(t)) => ram_core::vote_share::VoteShare::from_theta(t).map(Some),
		}
	}

	/// ABI 32 guards: the plant options and the G5 reference need the channels
	/// they act on — refused loudly rather than silently inert.
	pub(crate) fn validate_abi32(&self) -> Result<(), String>
	{
		crate::plant_opts::PlantOpts::new(self.imu_specific_force, self.rotor_drag)?
			.with_actuator(self.motor_lag_s, self.motor_lag_down_s, self.pwm_min)?
			.require_translation(self.translation, "RewardGatedConfigPacked")?;
		if self.att_err_tilt_ref && (!self.translation || self.xy_offset <= 0.0)
		{
			return Err("RewardGatedConfigPacked: att_err_tilt_ref needs translation with \
			            xy_offset > 0 (the stage-2 horizontal channel)"
				.into());
		}
		Ok(())
	}

	/// Hybrid-teacher selector — the roadmap's `teacher_for(round, episode)`.
	/// Precedence: blend (per-episode round-robin) > schedule (per-round, last
	/// entry extends) > scalar `teacher`. Deterministic: never touches the loop
	/// RNG, so `schedule=[X]*N` is bit-exact vs `teacher=X`.
	pub fn teacher_id_for(&self, round: usize, episode: usize) -> u8
	{
		if !self.teacher_blend.is_empty()
		{
			return self.teacher_blend[episode % self.teacher_blend.len()];
		}
		if !self.teacher_schedule.is_empty()
		{
			return self.teacher_schedule[round.min(self.teacher_schedule.len() - 1)];
		}
		self.teacher
	}

	/// Linear-ramp curriculum tilt for round `it` (radians). Matches
	/// reward_gated.py `RewardGatedConfig.round_tilt_rad`.
	pub fn round_tilt_rad(&self, it: usize) -> f64
	{
		if !self.curriculum || self.num_rounds <= 1
		{
			return self.full_tilt_deg.to_radians();
		}
		let frac = (it as f64) / ((self.num_rounds - 1) as f64);
		let deg = self.easy_tilt_deg + frac * (self.full_tilt_deg - self.easy_tilt_deg);
		deg.to_radians()
	}
}

// ----------------------------------------------------------------------------
// Trajectory recorded by `rollout_and_label_rs`. Mirrors the Python Trajectory
// dataclass but in column-major Vec<[f32; k]> for cache locality during the
// per-step training loop that follows. The training step replays trajectories
// in BPTT chunks via WnnController::bptt_train_window.
// ----------------------------------------------------------------------------

#[derive(Default)]
pub struct TrajectoryRs
{
	pub gyros: Vec<[f32; 3]>,
	pub accels: Vec<[f32; 3]>,
	pub targets: Vec<[f32; 3]>,
	// The teacher LABEL per step: the raw teacher pwm, or under D0
	// (teacher_hover_mode = 1, translation, delta student) the pwm re-based on
	// the teacher's own hover — see teacher_label_f32. Never the applied action.
	pub pid_pwms: Vec<[f32; 4]>,
	pub student_pwms: Vec<[f32; 4]>,
	// Option A: PID teacher's NORMALIZED integral (roll,pitch,yaw) in [-1,1] per
	// step — the direct target for training the recurrent STATE as an integrator.
	pub pid_integrals: Vec<[f32; 3]>,
	// L4 (magnitude-priority writes): |attitude error| (rad) at each DECISION
	// step — the sim's ground-truth error at the state the controller observed
	// (recorded BEFORE sim.step, unlike the post-step error the reward uses).
	// Empty when the rollout predates the field; consumers must length-check.
	pub att_errs: Vec<f32>,
	// True-delta label (08/09/2026): per-motor baseline the delta label is
	// measured from at each DECISION step — the bled accumulator step() added
	// its delta to (WnnController::label_baselines, right after step()).
	// Empty when the rollout predates the field; bptt_train_window asserts
	// alignment when dagger_label_delta is on.
	pub label_base: Vec<[f32; 4]>,
	// Stale-altitude-features fix (11/09/2026): the vertical (collective_cmd,
	// alt_err, vz) and horizontal (err_x, err_y, vx, vy) observation the student
	// addressed on at each step — read back from the controller right after the
	// rollout set them, so the replay re-applies EXACTLY what deploy saw. Before
	// this the replay reused the controller's last live value for every record.
	pub vert_obs: Vec<[f32; 3]>,
	pub horiz_obs: Vec<[f32; 4]>,
	// obs_pwm replay fix (13/09/2026): the pwm FEATURE value (accumulator −
	// bank anchor) compute_features produced at each step, snapshot BEFORE
	// controller_step_4. ReplayObs.pwm_dev.
	pub pwm_dev: Vec<[f32; 4]>,
	// ABI 32 (obs_att_estimator): the body "up" the student's attitude estimator
	// produced at each step (WnnController::att_up_obs, read right AFTER
	// controller_step_4). ReplayObs.att_up. Zeros when the estimator is off.
	pub att_up: Vec<[f32; 3]>,
	// CTRL-38 (ABI 41): the cascade feature blocks' values compute_features produced
	// at each step — [rate I/i_limit ×3, d̂ ×3] (WnnController::cascade_obs_last, read
	// right AFTER controller_step_4). ReplayObs.cascade. Empty when both blocks are off.
	pub cascade_obs: Vec<[f32; 6]>,
	// CTRL-40 (ABI 43): the motor-level d̂ feature value compute_features produced at
	// each step (WnnController::dhat_estimate, read right AFTER controller_step_4).
	// ReplayObs.dhat. Empty when obs_dhat is off.
	pub dhat_obs: Vec<[f32; 3]>,
	// CTRL-46 (ABI 46): the Mahony-bias prediction [abp_r, abp_p] compute_features
	// produced at each step (WnnController::att_bias_last, read right AFTER
	// controller_step_4). ReplayObs.att_bias. Empty when obs_att_bias_pred is off.
	pub att_bias: Vec<[f32; 2]>,
	// ABI 55 (obs_yaw_from_att_est): the anchored heading compute_features used at each
	// step (WnnController::yaw_heading_est, read right AFTER controller_step_4).
	// ReplayObs.yaw_heading. Empty when the option is off.
	pub yaw_heading: Vec<f32>,
	// ABI 62 (CTRL-69 a4): the rate-error block's three filtered values compute_features
	// produced at each step (WnnController::cascade_rate_err_last, read right AFTER
	// controller_step_4). ReplayObs.rate_err. Empty when the block is off.
	pub rate_err: Vec<[f32; 3]>,
	// ABI 101 (CTRL-155 A2): the previous-setpoint block's four values compute_features
	// produced at each step (WnnController::cascade_sp_prev_last, read right AFTER
	// controller_step_4). ReplayObs.sp_prev. Empty when the block is off.
	pub sp_prev: Vec<[f32; 4]>,
	// CTRL-101 (ABI 78): the tracking-reference observation [ev_x, ev_y, ar_x, ar_y] fed at
	// each step (WnnController::ref_obs). ReplayObs.ref_obs. Empty unless a tracking row is on.
	pub ref_obs: Vec<[f32; 4]>,
	/// CTRL-92 (`teacher_drop_infeasible`): this episode's yaw-sacrificing hover T/W is
	/// below 1 — rolled out (the gate pool keeps its score) but never trained on.
	/// false whenever the flag is off.
	pub teacher_infeasible: bool,
	pub cumulative_reward: f64,
	pub mean_attitude_error_rad: f64,
	pub diverged: bool,
	pub steps: usize,
	// Yaw-anchor: this episode's true initial yaw (rad), from yaw_from_quat(init_q).
	// Seeds yaw_heading when the trajectory is later replayed for training.
	pub init_yaw: f32,
	// CTRL-110 (ABI 84): the MLP head's non-feature observation (WnnController::mlp_extra_last)
	// per physical step, flattened (steps × extra_dim) — read right AFTER controller_step_4, the
	// values the step's forward assembled. The MLP recorder (mlp_dagger::record_trajectory)
	// builds each record's head input from it. Empty unless the head reads extras.
	pub mlp_extra: Vec<f32>,
}

// ----------------------------------------------------------------------------
// Per-round statistics returned to Python (mirrors reward_gated_train's
// stats dict — the fields ControllerEvaluator actually reads).
// ----------------------------------------------------------------------------

#[pyclass]
#[derive(Default, Clone)]
pub struct TrainStats
{
	#[pyo3(get)]
	pub iter_fitness: Vec<f64>,
	#[pyo3(get)]
	pub iter_mean_err_deg: Vec<f64>,
	#[pyo3(get)]
	pub iter_stable_rate: Vec<f64>,
	#[pyo3(get)]
	pub iter_tilt_deg: Vec<f64>,
	#[pyo3(get)]
	pub iter_n_trained: Vec<usize>,
	#[pyo3(get)]
	pub iter_cells_written: Vec<usize>,
	#[pyo3(get)]
	pub iter_mean_episode_reward: Vec<f64>,
	#[pyo3(get)]
	pub train_steps: usize,
	// State-splitting GA-handshake pressure (Phase 6 Rust port → consumed by 5c
	// mutation). Accumulated across rounds when WNN_STATE_SPLIT=1.
	#[pyo3(get)]
	pub split_saturation: usize,
	#[pyo3(get)]
	pub split_wish_bits: Vec<usize>,
	// Per-round secondary signals (29/05/2026). Populated by eval_closed_loop_rs
	// each round; consumed by Python evaluator.py to populate
	// Metrics.motor_jerk_mean and .mono_violations_total for the harmonic-rank
	// fitness calculator. Last entry is "final" — use it for end-of-train
	// reporting.
	#[pyo3(get)]
	pub iter_motor_jerk_mean: Vec<f64>, // Σ(Δpwm)² mean over per-step deltas
	#[pyo3(get)]
	pub iter_mono_violations: Vec<f64>, // monotonicity violations per step (mean)
}

// ============================================================================
// Implementation roadmap (B.2 follow-up — each subsection is one ~50-100 LOC
// function with a clear Python source to mirror line-for-line).
// ============================================================================

// fn _sample_initial_state_rs(...) -> ([f32; 4], [f32; 3])
//     Mirror reward_gated.py:_sample_initial_state (NOT shown in our session
//     dump — appears in src/wnn/control/training.py per the import). Uniform
//     sampling of init q from tilt_rad and init omega from body_rate. The
//     numpy default_rng(seed).integers / uniform calls need bit-for-bit
//     parity, so we accept pre-drawn raw floats from Python rather than
//     re-implementing numpy's PCG.
//
// fn rollout_and_label_rs(
//         controller: &mut WnnController,
//         pid: &mut AttitudePidRs,
//         sim: &mut AttitudeSim,
//         cfg: &RewardGatedConfigPacked,
//         tilt_rad: f64,
//         per_step_explore_floats: &[f64],   // pre-drawn from Python rng
//         init_q: [f32; 4],
//         init_omega: [f32; 3],
//         target: [f32; 3],
// ) -> TrajectoryRs
//     The hot per-step loop. Pure Rust, zero PyO3 calls inside. Matches
//     reward_gated.py:_rollout_and_label.
//
// fn episode_passes_gate_rs(
//         score: f64,
//         round_scores: &[f64],
//         history: &[f64],
//         cfg: &RewardGatedConfigPacked,
// ) -> bool
//     Pure logic, ~30 LOC. Matches reward_gated.py:episode_passes_gate.
//
// fn train_on_trajectory_rs(
//         controller: &mut WnnController,
//         traj: &TrajectoryRs,
//         cfg: &RewardGatedConfigPacked,
// ) -> (usize, usize)
//     Chunk trajectory into BPTT windows of W = cfg.bptt_window. First chunk
//     reset_state=true; subsequent chunks carry. Calls
//     WnnController::bptt_train_window per chunk. Returns
//     (state_cells_written, output_cells_written).
//
// fn eval_closed_loop_rs(
//         controller: &mut WnnController,
//         sim: &mut AttitudeSim,
//         cfg: &RewardGatedConfigPacked,
//         eval_seed_floats: &[f64],   // pre-drawn from Python rng
//         target: [f32; 3],
// ) -> (f64, [f64; 3])     // (mean_reward, [err_deg, stable_rate, ?])
//     Closed-loop scoring. Pure Rust. Match
//     reward_gated.py:eval_closed_loop_reset.
//
// #[pyfunction]
// pub fn dagger_train_inplace(
//         controller: &mut WnnController,
//         cfg: RewardGatedConfigPacked,
//         target_rpy: [f32; 3],
//         per_episode_init_q: Vec<[f32; 4]>,        // n_rounds * episodes_per_round
//         per_episode_init_omega: Vec<[f32; 3]>,
//         per_step_explore_floats: Vec<f64>,         // n_rounds * episodes_per_round * steps
//         eval_init_q: Vec<Vec<[f32; 4]>>,           // n_rounds * eval_episodes
//         eval_init_omega: Vec<Vec<[f32; 3]>>,
// ) -> PyResult<TrainStats>
//     The outer-loop entry point. Python pre-draws all RNG values (using
//     numpy default_rng to preserve parity), Rust runs the deterministic
//     loop. This is the ONE Python↔Rust crossing per genome.

// ============================================================================
// B.2 implementation. Per the parity contract above:
//   - Rust uses its OWN RNG (rand::SmallRng) for initial-state sampling.
//     Algorithmically equivalent to Python, but NOT bit-for-bit identical to
//     numpy. Acceptable for production (the GA cares about algorithmic
//     correctness, not RNG identity).
//   - Parity test: a SEPARATE entry point `dagger_train_inplace_seeded`
//     accepts pre-drawn float vectors so the parity-test harness can match
//     numpy exactly. (Future work, low priority — algorithmic correctness
//     verified via direct code review of this file.)
// ============================================================================

use crate::controller::{
	monotonicity_violations, yaw_from_quat_rs, AttitudeSim, ReplayObs, WnnController,
};
#[cfg(test)]
use crate::episode_regime::alt_pd_for;
use crate::episode_regime::{
	scored_att_err,
	anchor_controller, draw_training_episode, feed_live_obs, step_reward, AltitudeSensing,
	OuterLoops,
};
use crate::optimal::Teacher;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Periodic progress heartbeat for long opaque batch calls.
///
/// Why this exists: `dagger_train_batch_inplace` trains the WHOLE batch in one
/// call that can run for hours, and the Python caller only prints its
/// `[expand i/N]` / `[grid i/N]` lines AFTER it returns. Those lines look like
/// streaming progress but are retrospective, so a watcher sees nothing at all
/// during the work and can only infer health from CPU% — which distinguishes
/// "spinning" from "stopped" but NOT "making progress" from "wedged in a loop".
/// This emits positive evidence of forward progress instead.
///
/// Writes to stderr (the driver merges 2>&1 into the cell log). Interval comes
/// from WNN_PROGRESS_SECS; 0 disables. Cheap: one relaxed atomic per completed
/// genome plus one sleeping thread per batch.
struct BatchProgress
{
	done: Arc<AtomicUsize>,
	stop: Arc<AtomicBool>,
	/// Number of periodic lines actually emitted. Exists so a test can assert the
	/// heartbeat FIRED rather than merely that it shut down cleanly — a test that
	/// only checks the join passes whether or not anything was ever reported.
	emits: Arc<AtomicUsize>,
	handle: Option<std::thread::JoinHandle<()>>,
}

impl BatchProgress
{
	fn start(label: &str, total: usize) -> Self
	{
		// The env var is read HERE ONLY, then passed down as a parameter. Tests call
		// start_with_interval directly and never touch the environment: two tests that
		// each set WNN_PROGRESS_SECS to a different value used to race, because cargo
		// runs tests as parallel threads of ONE process and the env is process-global.
		// Whichever lost the race failed, ~2 of 3 runs. Threading it as a parameter
		// removes the shared mutable state instead of serialising access to it.
		let secs: u64 = std::env::var("WNN_PROGRESS_SECS")
			.ok()
			.and_then(|s| s.parse().ok())
			.unwrap_or(300);
		Self::start_with_interval(label, total, secs)
	}

	/// `secs == 0` disables entirely (no thread; `finish` is a safe no-op).
	fn start_with_interval(label: &str, total: usize, secs: u64) -> Self
	{
		let done = Arc::new(AtomicUsize::new(0));
		let stop = Arc::new(AtomicBool::new(false));
		let emits = Arc::new(AtomicUsize::new(0));
		if secs == 0 || total == 0
		{
			return Self {
				done,
				stop,
				emits,
				handle: None,
			};
		}
		let (d, s, e, lbl) = (done.clone(), stop.clone(), emits.clone(), label.to_string());
		let handle = std::thread::spawn(move || {
			let t0 = Instant::now();
			// Poll in short slices so a finished batch joins promptly instead of
			// blocking for the remainder of a long interval.
			let mut waited = 0u64;
			loop
			{
				std::thread::sleep(std::time::Duration::from_millis(500));
				if s.load(Ordering::Relaxed)
				{
					return;
				}
				waited += 500;
				if waited < secs * 1000
				{
					continue;
				}
				waited = 0;
				let k = d.load(Ordering::Relaxed);
				let el = t0.elapsed().as_secs_f64();
				let pct = 100.0 * k as f64 / total as f64;
				// ETA only once something has finished — extrapolating from zero
				// completions would print a fabricated number.
				let eta = if k > 0
				{
					format!("~{:.0}s left", el / k as f64 * (total - k) as f64)
				}
				else
				{
					"eta unknown (0 done)".to_string()
				};
				eprintln!("[progress] {lbl}: {k}/{total} ({pct:.0}%) {el:.0}s elapsed, {eta}");
				e.fetch_add(1, Ordering::Relaxed);
			}
		});
		Self {
			done,
			stop,
			emits,
			handle: Some(handle),
		}
	}

	#[inline]
	fn tick(&self)
	{
		self.done.fetch_add(1, Ordering::Relaxed);
	}

	#[cfg(test)]
	fn emit_count(&self) -> usize
	{
		self.emits.load(Ordering::Relaxed)
	}

	fn finish(mut self, label: &str, total: usize)
	{
		self.stop.store(true, Ordering::Relaxed);
		if let Some(h) = self.handle.take()
		{
			let _ = h.join();
			eprintln!("[progress] {label}: {total}/{total} (100%) done");
		}
	}
}

// ----- Rust-internal wrappers around #[pymethods] constructors ------------
//
// AttitudeSim::new and AttitudePidRs::new live in #[pymethods] blocks (with
// PyO3 default values). Calling them from Rust requires all positional args
// — these helpers centralize the defaults so they can't drift from the
// Python side (defaults MUST match AttitudePIDConfig and AttitudeSim::new).

/// The plant, in one place. Mirrors `wnn/control/airframe.py::Airframe` field
/// for field so the Python registry (which carries the citation) is the single
/// source of truth and this is only its carrier. `DEFAULT` reproduces the
/// pre-airframe synthetic plant exactly, keeping every existing caller and
/// parity anchor bit-identical until it opts in.
#[derive(Clone, Copy)]
pub struct AirframeRs
{
	pub dt: f32,
	pub arm_length: f32,
	pub k_thrust: f32,
	pub k_drag: f32,
	pub inertia: [f32; 3],
	pub gravity: f32,
	/// Firmware-sourced PID cascade gains, already SI. None = none supplied, so the PID
	/// teacher stays the legacy hand-tuned single loop (keeps the parity anchors).
	pub pid_fw: Option<crate::pid_firmware::AttitudePidFirmwareRs>,
	/// D0: the collective the attitude teachers ids 1-4 are BUILT at (both the
	/// b-probe in calibrate_control_gains_rs and the '+' mixing base). None =
	/// Teacher::from_id's legacy 0.5. Some(h) = Teacher::from_id_with_hover(h) —
	/// the scorer's rival path (trace_dagger_rivals) and, with
	/// teacher_hover_mode = 1 under translation, the trainer's bank too, so the
	/// two are the same law by construction. PID (id 0) never reads it: PidFw
	/// carries the firmware's own hover_n and the legacy single loop stays at 0.5.
	pub teacher_hover: Option<f64>,
	/// AXIS F (19/09/2026): Molchanov eq. (7) first-order motor lag, as the 2%
	/// SETTLING time T in seconds (τ = T/4; nominal T = 0.15 s ⇒ τ = 37.5 ms).
	/// 0.0 = OFF = the anchor plant, bit-identical to every rollout flown before.
	/// This is the ONE field every sim built through `sim()` reads — trainer,
	/// per-round eval, ensemble eval, classical baselines, position scorer — so
	/// the trainer cannot fly a lag-free plant while the scorer flies a lagged
	/// one (the stage-1 trainer-gap pattern). NOT mirrored from
	/// wnn/control/airframe.py::Airframe: it is a sweep AXIS carried by
	/// EpisodeConfig.motor_lag_s, not an airframe constant. ABI 34 (05/11/2026,
	/// Luiz): the model-based teachers (ids 1-4) are built LAG-AWARE on the TRUE
	/// T via `teacher()` (Teacher::from_id_lagged); PID stays the firmware law.
	/// Until ABI 33 they were lag-blind and the mpcof observer read the lag as a
	/// disturbance.
	pub motor_lag_s: f32,
	/// ABI 32: specific-force IMU + rotor drag — read by `sim()` like the lag,
	/// so every sim built through it (trainer, eval, calibration, recorder,
	/// baselines, position scorer) flies the same plant. OFF ⇒ ABI 31.
	pub plant: crate::plant_opts::PlantOpts,
}

impl AirframeRs
{
	pub const DEFAULT: AirframeRs = AirframeRs {
		dt: 0.001,
		arm_length: 0.075,
		k_thrust: 2.4,
		k_drag: 0.05,
		inertia: [0.0023, 0.0023, 0.0046],
		gravity: 9.81,
		pid_fw: None,
		teacher_hover: None,
		motor_lag_s: 0.0,
		plant: crate::plant_opts::PlantOpts::OFF,
	};
	pub(crate) fn from_cfg(cfg: &RewardGatedConfigPacked) -> Self
	{
		AirframeRs {
			dt: cfg.dt as f32,
			arm_length: cfg.af_arm_length,
			k_thrust: cfg.af_k_thrust,
			k_drag: cfg.af_k_drag,
			inertia: cfg.af_inertia,
			gravity: cfg.af_gravity,
			pid_fw: crate::pid_firmware::AttitudePidFirmwareRs::from_si_arrays(
				cfg.af_pid_att,
				cfg.af_pid_rate,
				cfg.af_pid_out_limit_n,
				cfg.af_pid_hover_n,
				cfg.af_k_thrust as f64,
				(1.0 / cfg.dt.max(1e-9)).round() as u32,
				cfg.af_pid_attitude_hz,
				cfg.af_pid_lpf_hz,
			),
			teacher_hover: teacher_hover_for(cfg),
			motor_lag_s: cfg.motor_lag_s,
			plant: cfg.plant_opts(),
		}
	}
	/// The plant, with the motor lag armed when the axis is on. `set_motor_lag`
	/// is only CALLED when T > 0 so the anchor (0.0) builds the sim exactly as
	/// before — pinned by `motor_lag_zero_sim_is_bit_identical`.
	pub(crate) fn sim(&self) -> AttitudeSim
	{
		let mut sim = AttitudeSim::new(
			self.dt,
			self.arm_length,
			self.k_thrust,
			self.k_drag,
			self.inertia,
			self.gravity,
		);
		if self.motor_lag_s > 0.0
		{
			sim.set_motor_lag(self.motor_lag_s);
		}
		self.plant.apply(&mut sim);
		sim
	}
	/// CTRL-83 D1 (ABI 66): the airframe the controllers' MODELS are built on — this plant
	/// with the motor lag held at the design value (design_model.rs). MATCHED ⇒ `*self`, so
	/// every teacher built through it is the ABI-65 teacher bit for bit.
	pub(crate) fn designed(&self, design: crate::design_model::DesignModel) -> AirframeRs
	{
		AirframeRs {
			motor_lag_s: design.lag_s(self.motor_lag_s),
			..*self
		}
	}

	/// CTRL-86: the plant's actuator (lag up/down + idle floor) — what sim() flies.
	pub(crate) fn actuator(&self) -> crate::actuator_spec::ActuatorSpec
	{
		self.plant.actuator(self.motor_lag_s)
	}

	/// The lag the linear teachers DESIGN at: T itself when symmetric (ABI 64), the
	/// mean of up and down under CTRL-86 S1 (amendment 1).
	fn design_lag_s(&self) -> f32
	{
		self.actuator().design_lag_s()
	}

	/// CTRL-86: arm the teacher's actuator twins with the plant's actuator — only when
	/// it is extended; a symmetric, floor-free plant leaves the ABI-64 teacher as built.
	pub(crate) fn arm_teacher_actuator(&self, t: &mut Teacher)
	{
		let spec = self.actuator();
		if spec.extended()
		{
			t.arm_actuator(spec, self.dt);
		}
	}

	pub(crate) fn teacher(&self, id: u8) -> Teacher
	{
		// CTRL-147 (ABI 91): a teacher-free run never builds a teacher (teacher_guard.rs).
		crate::teacher_guard::on_build(id, "AirframeRs::teacher");
		let mut t = self.teacher_build(id);
		self.arm_teacher_actuator(&mut t);
		t
	}

	/// The teacher at the design lag, before its twins see the plant's actuator.
	fn teacher_build(&self, id: u8) -> Teacher
	{
		let mut t = self.teacher_motor(id);
		// ABI 39 (CTRL-33): mpcof's CASCADE law plans setpoints for the firmware rate
		// loop, so it exists exactly when the airframe supplies that loop. Attached,
		// not built: the planner is condensed on the first ctbr_label (it needs the
		// outer period). The motor law it rides along with never reads it.
		if let (Teacher::MpcOf(m), Some(p)) = (&mut t, self.pid_fw.as_ref())
		{
			m.attach_ctbr(crate::ctbr_mpcof::CtbrMpcOf::new(
				p.rate_stage(),
				self.dt,
				self.arm_length,
				self.k_drag,
				self.inertia,
				self.k_thrust,
				self.design_lag_s(),
			));
		}
		t
	}

	/// The teacher's motor-level law (every id; the ABI-38 `teacher`).
	fn teacher_motor(&self, id: u8) -> Teacher
	{
		// PID (id 0) now derives from the airframe like every other teacher, WHEN the
		// airframe supplied cascade gains. Without them it stays the legacy hand-tuned
		// single loop — that fallback is what keeps the synthetic-plant parity anchors
		// bit-identical, and it is the only remaining path to the retired gains.
		if id == 0
		{
			if let Some(p) = self.pid_fw.clone()
			{
				return Teacher::PidFw(p);
			}
		}
		// ABI 34: under motor lag ids 1-4 are the LAG-AWARE designs, anchored at
		// the same hover the lag-free match below would use (teacher_hover, else
		// from_id's legacy 0.5). T = 0 never enters here: the lag-free path below
		// is the ABI-33 code, untouched.
		if self.motor_lag_s > 0.0 && (1..=4).contains(&id)
		{
			return Teacher::from_id_lagged(
				id,
				self.dt,
				self.arm_length,
				self.k_thrust,
				self.k_drag,
				self.inertia,
				self.gravity,
				self.teacher_hover.unwrap_or(0.5),
				self.design_lag_s(),
			);
		}
		// D0: ids 1-4 anchor at teacher_hover when one is set (scorer rival, or
		// the trainer with teacher_hover_mode = 1 under translation). id 0 without
		// cascade gains stays the legacy 0.5 loop on BOTH paths, as it always was.
		match (id, self.teacher_hover)
		{
			(1..=4, Some(hover)) => Teacher::from_id_with_hover(
				id,
				self.dt,
				self.arm_length,
				self.k_thrust,
				self.k_drag,
				self.inertia,
				self.gravity,
				hover,
			),
			_ => Teacher::from_id(
				id,
				self.dt,
				self.arm_length,
				self.k_thrust,
				self.k_drag,
				self.inertia,
				self.gravity,
			),
		}
	}
}

/// D0 switch values (RewardGatedConfigPacked.teacher_hover_mode).
pub(crate) const TEACHER_HOVER_LEGACY: u8 = 0;
pub(crate) const TEACHER_HOVER_DERIVED: u8 = 1;

/// The trainer's teacher anchor for this config: Some(nominal hover) only when
/// translation is on AND the D0 switch is set; None (legacy from_id 0.5) otherwise,
/// so every pre-D0 run and every off-translation run is bit-identical.
fn teacher_hover_for(cfg: &RewardGatedConfigPacked) -> Option<f64>
{
	if cfg.translation && cfg.teacher_hover_mode == TEACHER_HOVER_DERIVED
	{
		Some(nominal_hover_pwm(
			cfg.af_pid_hover_n,
			cfg.af_mass,
			cfg.af_gravity,
			cfg.af_k_thrust,
		))
	}
	else
	{
		None
	}
}

/// Mean of the scorer's per-episode mass draws — centred on the nominal mass, the
/// fallback the rival's cascade is derived for when no cascade gains were supplied.
fn mean_mass(cfg: &crate::stage1::Stage1Cfg) -> f32
{
	cfg.mass.iter().sum::<f32>() / cfg.mass.len().max(1) as f32
}

/// Nominal mass (kg) the classical cascade is derived for: the firmware's own
/// per-motor hover thrust over g when cascade gains were supplied (hover_n is
/// m·g/4), else the caller's fallback (cfg.af_mass for the trainer, the mean
/// episode draw for the scorer — both centred on the same nominal).
pub(crate) fn nominal_mass_kg(af_pid_hover_n: f64, fallback_mass: f32, af_gravity: f32) -> f32
{
	if af_pid_hover_n > 0.0
	{
		(4.0 * af_pid_hover_n / af_gravity as f64) as f32
	}
	else
	{
		fallback_mass
	}
}

/// Hover pwm on the pwm² plant for a mass: √(m·g / (4·k_thrust)). f32 ratio,
/// f64 root — the scorer's exact arithmetic (trace_dagger_rivals), kept so its
/// rival stays bit-identical now that the trainer calls the same function.
pub(crate) fn hover_pwm_f64(mass: f32, af_gravity: f32, af_k_thrust: f32) -> f64
{
	((mass * af_gravity / (4.0 * af_k_thrust)) as f64).sqrt()
}

/// THE derivation of the nominal hover the classical teachers are anchored at
/// under translation. ONE function for the scorer's rival and the trainer's bank
/// (D0): never copy the formula — the whole bug was the two sides deriving the
/// teacher differently.
pub(crate) fn nominal_hover_pwm(
	af_pid_hover_n: f64,
	fallback_mass: f32,
	af_gravity: f32,
	af_k_thrust: f32,
) -> f64
{
	hover_pwm_f64(
		nominal_mass_kg(af_pid_hover_n, fallback_mass, af_gravity),
		af_gravity,
		af_k_thrust,
	)
}

// ----- D0 label re-base (11/09/2026) ---------------------------------------
//
// WHAT THE LABEL MEANS. The student decodes its output as a DELTA around
// `neutral` (decoded_to_delta, n = 0.5 for BINARY) and adds it to
// leaked_baseline = its collective_anchor (the episode's TRUE hover) plus the
// bled accumulator; the antagonist grid encodes a label p as net = p − 0.5. So
// the label the trainer hands over reads "the student's deviation from ITS OWN
// anchor, offset by neutral" — NOT an absolute pwm. Before D0 that only held
// because the legacy teachers are anchored at 0.5 = neutral, so p − 0.5 was,
// by coincidence, the teacher's deviation from its own hover. A teacher built
// at any other hover (PidFw at √(hover_n/k) ≈ 0.694 on cf21, or ids 1-4 at the
// derived nominal hover) emits p ≈ hover at level, which the grid reads as
// +12 levels at L=64 — permanent climb, saturation (§0.9(c)).
//
// THE RULE. label = neutral + (p_teacher − hover_teacher): the teacher's
// deviation from the hover it was BUILT at, in the student's coordinates. At
// level / zero rates / alt_err 0 / vz 0 every teacher emits exactly its hover
// on all four motors ⇒ label = neutral on all motors, for every teacher, at
// every hover. A uniform shift leaves motor differences (torques) untouched,
// so under decouple the un-mixed torque banks are unchanged and only the
// collective bank moves — which is the bank that decodes around the anchor.
//
// THE DELTA PATH (dagger_label_delta). Its label is p − label_base with
// label_base = leaked_baseline = anchor + leak·(pwm_prev − anchor), so the
// baseline is re-based by the SAME rule, neutral + (base − anchor), and the
// delta becomes (p − hover_teacher) − leak·(pwm_prev − anchor): the teacher's
// deviation from its hover minus the student's bled deviation from its anchor.
// A student parked at its own anchor facing a teacher at level therefore gets
// delta = 0 EXACTLY, independent of collective_jitter (the student's anchor
// carries the jitter, the teacher's hover does not — both are measured from
// their own operating point). Emitting that delta lands the student at
// anchor + (p − hover_teacher): the teacher's action transported onto the
// student's operating point, which is what "imitate the teacher" means when the
// two do not share a hover. Torque banks (decouple, m >= 1) keep their raw
// baseline: their label is already a deviation around anchor 0.
//
// SWITCH OFF (teacher_hover_mode = 0), or translation off, or an absolute-output
// student: `rebase` is None and BOTH functions return their input untouched, so
// the recorded label and baseline are byte-identical to the pre-D0 rollout.
// (Even the arithmetic neutral + (p − 0.5) is avoided: for p < 0.25 it would
// round differently from p.) The student decode is NOT touched by any of this.

/// The coordinates a DAgger label is recorded in: the hover the episode's
/// teacher was BUILT at and the student's decode neutral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LabelRebase
{
	pub hover_teacher: f64,
	pub neutral: f32,
}

/// Some(rebase) only under translation with the D0 switch on and a delta-control
/// student (an absolute-output student is taught the absolute pwm, which the
/// teacher's raw output already is). None ⇒ legacy raw labels.
fn label_rebase_for(
	cfg: &RewardGatedConfigPacked,
	controller: &WnnController,
	teacher: &Teacher,
) -> Option<LabelRebase>
{
	// ABI 38: a CTBR label is already a deviation in bank coordinates (the
	// collective bank is the altitude PD's deviation from the teacher's hover).
	if cfg.translation
		&& cfg.teacher_hover_mode == TEACHER_HOVER_DERIVED
		&& controller.delta_control_flag()
		&& controller.ctbr_ref().is_none()
	{
		Some(LabelRebase {
			hover_teacher: teacher.hover(),
			neutral: controller.neutral_f32(),
		})
	}
	else
	{
		None
	}
}

/// The recorded label for a teacher command: neutral + (p − hover_teacher)
/// under D0, the raw pwm cast to f32 otherwise. See the module note above.
pub(crate) fn teacher_label_f32(p: [f64; 4], rebase: Option<LabelRebase>) -> [f32; 4]
{
	match rebase
	{
		None => [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32],
		Some(r) =>
		{
			let n = r.neutral as f64;
			[
				(n + (p[0] - r.hover_teacher)) as f32,
				(n + (p[1] - r.hover_teacher)) as f32,
				(n + (p[2] - r.hover_teacher)) as f32,
				(n + (p[3] - r.hover_teacher)) as f32,
			]
		}
	}
}

/// The recorded delta-label baseline: neutral + (base − bank anchor) for the
/// collective bank(s) under D0, so `label − baseline` is the teacher's deviation
/// from its hover minus the student's bled deviation from its anchor (0 at
/// level on the anchor). Torque banks and the legacy path pass through.
pub(crate) fn rebased_label_base(
	base: [f32; 4],
	controller: &WnnController,
	rebase: Option<LabelRebase>,
) -> [f32; 4]
{
	let Some(r) = rebase
	else
	{
		return base;
	};
	let mut out = base;
	for (m, slot) in out.iter_mut().enumerate()
	{
		if controller.decouple_outputs_flag() && m >= 1
		{
			continue;
		}
		*slot = r.neutral + (base[m] - controller.bank_anchor(m));
	}
	out
}

pub(crate) fn sim_default(cfg: &RewardGatedConfigPacked) -> AttitudeSim
{
	// The sim the training loop controls. Airframe comes from the config (see
	// the af_* fields) so it is defined ONCE, on the Python side, with its
	// citation attached. Clean sim; W2 disturbances are applied PER EPISODE via
	// apply_cfg_disturbance (each episode needs its own weather seed), not at
	// construction. Config defaults reproduce the old hardcoded plant exactly,
	// so untouched callers stay bit-identical.
	AirframeRs::from_cfg(cfg).sim()
}

/// W2: arm this episode's disturbance on the sim from the packed config.
/// Disabled ⇒ strict no-op — the SmallRng sequence is untouched, so
/// disturbance-off runs stay bit-identical to pre-W2 (the parity anchor).
/// Enabled ⇒ one extra u64 draw per episode = that episode's weather seed.
pub(crate) fn apply_cfg_disturbance(sim: &mut AttitudeSim, cfg: &RewardGatedConfigPacked, rng: &mut SmallRng)
{
	apply_cfg_disturbance_wear(sim, cfg, rng, None);
}

/// apply_cfg_disturbance with the episode's wear fixed by the T/W-tail mix (ABI 89): `wear`
/// replaces the per-episode train_motor_asym draw; None ⇒ apply_cfg_disturbance exactly.
pub(crate) fn apply_cfg_disturbance_wear(
	sim: &mut AttitudeSim,
	cfg: &RewardGatedConfigPacked,
	rng: &mut SmallRng,
	wear: Option<[f32; 4]>,
)
{
	if !cfg.dist_enabled
	{
		return;
	}
	let ep_seed: u64 = rng.gen();
	arm_cfg_disturbance_wear(sim, cfg, ep_seed, wear);
}

/// Arm a training episode's weather from the config and THIS episode's seed —
/// including the per-episode motor-asymmetry draw (ABI 38, train_motor_asym; the
/// fixed multipliers alone when dist_motor_asym_mag is 0).
pub(crate) fn arm_cfg_disturbance(sim: &mut AttitudeSim, cfg: &RewardGatedConfigPacked, ep_seed: u64)
{
	arm_cfg_disturbance_wear(sim, cfg, ep_seed, None);
}

/// arm_cfg_disturbance with an optional T/W-tail wear (ABI 89; None ⇒ the ep_seed draw).
pub(crate) fn arm_cfg_disturbance_wear(sim: &mut AttitudeSim, cfg: &RewardGatedConfigPacked, ep_seed: u64, wear: Option<[f32; 4]>)
{
	let asym = wear.unwrap_or_else(|| crate::controller::train_motor_asym(cfg.dist_motor_asym, cfg.dist_motor_asym_mag, ep_seed));
	sim.set_disturbance(
		cfg.dist_tau_bias,
		cfg.dist_gust_sigma,
		cfg.dist_gust_tau_c,
		asym,
		cfg.dist_gyro_sigma,
		cfg.dist_gyro_bias_walk,
		cfg.dist_accel_sigma,
		ep_seed,
		cfg.dist_dropout_prob,
		cfg.dist_dropout_len_steps,
		cfg.dist_obs_delay_steps,
		cfg.dist_torque_scale_jitter,
	);
	// CTRL-87 (ABI 68): this training episode's plant lag, from the SAME weather seed. The
	// student's actuator twin and the teachers were armed from the nominal plant before any
	// episode drew, so only the plant moves. set_motor_lag re-seeds the lag filter, which the
	// episode's reset already did — None leaves the sim exactly as built.
	if let Some(r) = cfg.lag_range()
	{
		sim.set_motor_lag(r.draw(ep_seed));
	}
	// CTRL-89 (ABI 70): this training episode's plant inertia scale + control latency from
	// the same weather seed. The teachers (AirframeRs, nominal inertia) and the student's
	// twins never read the sim's inertia or see the delayed command. OFF calls nothing.
	cfg.plant_jitter().arm(sim, ep_seed);
	if cfg.train_lag_delay_trade
	{
		crate::lag_delay_trade::arm(sim, cfg.lag_range(), &cfg.plant_jitter(), ep_seed);
	}
	// CTRL-100 (ABI 75): the student's position sensor, from the same weather seed (None ⇒
	// the truth). The teachers read the sim's truth directly (episode_regime::OuterLoops).
	sim.arm_pos_sensor(cfg.pos_sensor, ep_seed);
	if let Some(d) = cfg.ordinary_day
	{
		d.arm(sim, ep_seed);
	}
}

fn teacher_default(id: u8, cfg: &RewardGatedConfigPacked) -> Teacher
{
	// The DAGGER teacher (0=PID, 1=LQR, 2=MPC). Sim params MUST match
	// sim_default() so the LQR/MPC linear plant model matches the sim the loop
	// controls — they now read the SAME af_* fields, so the two cannot drift
	// apart the way two hardcoded copies could. LQR/LQI/MPC/MPCOF derive their
	// gains from these numbers and adapt automatically; PID does NOT (its gains
	// are fixed in AttitudePidRs::new) and must be re-sourced per airframe —
	// see wnn/control/airframe.py PidGains.
	AirframeRs::from_cfg(cfg).teacher(id)
}

/// Lazily-built bank of the (≤3) distinct teachers a hybrid schedule can
/// reference. One instance per id, built on first use and reused after — a
/// constant schedule therefore runs the SAME single instance (reset per
/// episode) as the legacy scalar path, and MPC's QP setup cost is only paid
/// when an MPC round/episode actually occurs.
/// One slot per teacher id Teacher::from_id can build: 0=PID 1=LQR 2=MPC
/// 3=LQI 4=MPCOF.
///
/// THIS ARRAY WAS [_; 3] UNTIL 05/08/2026 AND SILENTLY CLAMPED ids > 2 TO PID.
/// LQI and MPCOF were added to Teacher::from_id but the bank was never widened,
/// so every DAGGER run asking for them trained against PID instead — with no
/// error, and with the CLASSICAL BASELINES still correct (they call
/// Teacher::from_id directly, bypassing the bank), which is what made the two
/// disagree in a way nobody could see. Caught only because an mpcof cell and an
/// lqi cell produced bit-identical output.
///
/// The length is now tied to TEACHER_IDS so widening from_id without widening
/// the bank is a compile error rather than a silent demotion to PID.
const TEACHER_IDS: usize = 5;
pub(crate) struct TeacherBank([Option<Teacher>; TEACHER_IDS], AirframeRs);

impl TeacherBank
{
	pub(crate) fn new(af: AirframeRs) -> Self
	{
		TeacherBank([None, None, None, None, None], af)
	}
	pub(crate) fn get_mut(&mut self, id: u8) -> &mut Teacher
	{
		// CTRL-147 (ABI 91): the teacher-free id is NEVER clamped to PID — it panics loudly.
		if id == crate::teacher_guard::TEACHER_NONE
		{
			crate::teacher_guard::on_build(id, "TeacherBank::get_mut");
		}
		// Only ids Teacher::from_id cannot build collapse to PID — that is its
		// `_` arm, and the bound MUST track TEACHER_IDS. Getting this wrong does
		// not fail loudly: it trains the wrong teacher and reports success.
		let id = if (id as usize) >= TEACHER_IDS { 0 } else { id };
		let af = self.1;
		self.0[id as usize].get_or_insert_with(|| af.teacher(id))
	}
}

/// WnnController::step returns Vec<f32> of length num_motors. The dagger
/// loop uses [f32; 4] PWMs (num_motors=4 always for the quad). Safe
/// H3 inverse of WnnController::mix_controls_to_motors: 4 motor PWMs →
/// controls [T, τ_roll, τ_pitch, τ_yaw]. Exact inverse (mix signs:
/// p0=T-τp+τy, p1=T-τr-τy, p2=T+τp+τy, p3=T+τr-τy).
#[inline]
pub(crate) fn unmix_motors_to_controls(p: [f32; 4]) -> [f32; 4]
{
	[
		(p[0] + p[1] + p[2] + p[3]) * 0.25, // T  = mean
		(p[3] - p[1]) * 0.5,                // τ_roll  = (right − left)/2
		(p[2] - p[0]) * 0.5,                // τ_pitch = (back − front)/2
		(p[0] - p[1] + p[2] - p[3]) * 0.25, // τ_yaw
	]
}

/// conversion via direct indexing; panics if num_motors != 4 (which would
/// be a misconfigured controller).
fn controller_step_4(
	controller: &mut WnnController,
	gyro: [f32; 3],
	accel: [f32; 3],
	target: [f32; 3],
) -> [f32; 4]
{
	let v = controller.step(gyro, accel, target);
	[v[0], v[1], v[2], v[3]]
}

// ----- Helpers ------------------------------------------------------------

/// Quaternion from xyz Tait-Bryan euler angles. Mirrors
/// `src/wnn/control/training.py::_euler_to_quat_xyz`.
fn euler_to_quat_xyz(roll: f64, pitch: f64, yaw: f64) -> [f32; 4]
{
	let (cr, sr) = ((roll * 0.5).cos(), (roll * 0.5).sin());
	let (cp, sp) = ((pitch * 0.5).cos(), (pitch * 0.5).sin());
	let (cy, sy) = ((yaw * 0.5).cos(), (yaw * 0.5).sin());
	let w = cr * cp * cy + sr * sp * sy;
	let x = sr * cp * cy - cr * sp * sy;
	let y = cr * sp * cy + sr * cp * sy;
	let z = cr * cp * sy - sr * sp * cy;
	[w as f32, x as f32, y as f32, z as f32]
}

/// Sample (init_q, init_omega) uniformly within the per-config bounds.
/// Mirrors `src/wnn/control/training.py::_sample_initial_state`.
/// Symmetric uniform draw in (−mag, mag), 0.0 when mag is 0 (an empty range
/// panics in rand). f64 twin of jitter_sym; same stream as the unguarded draw.
fn sym_f64(rng: &mut SmallRng, mag: f64) -> f64
{
	if mag <= 0.0
	{
		return 0.0;
	}
	rng.gen_range(-mag..mag)
}

pub(crate) fn sample_initial_state(
	rng: &mut SmallRng,
	max_tilt: f64,
	max_yaw: f64,
	max_body_rate: f64,
	max_yaw_rate: f64,
	active_axes: [bool; 3], // H4 [roll,pitch,yaw]: zero the inactive axes (tilt + matching rate)
) -> ([f32; 4], [f32; 3])
{
	// Draw ALWAYS (then zero if inactive) so all-axes-active is RNG-identical to
	// the pre-H4 sequence (the curriculum parity anchor).
	// Zero-width ranges (tilt/yaw/rate 0 — smokes, level starts, the D0 fixtures)
	// used to PANIC in rand ("cannot sample empty range"). Guarded in f64 so the
	// draw stream for every non-zero magnitude is bit-identical to before.
	let r = sym_f64(rng, max_tilt);
	let p = sym_f64(rng, max_tilt);
	let y = sym_f64(rng, max_yaw);
	let roll = if active_axes[0] { r } else { 0.0 };
	let pitch = if active_axes[1] { p } else { 0.0 };
	let yaw = if active_axes[2] { y } else { 0.0 };
	let q = euler_to_quat_xyz(roll, pitch, yaw);
	let ox = sym_f64(rng, max_body_rate) as f32;
	let oy = sym_f64(rng, max_body_rate) as f32;
	let oz = sym_f64(rng, max_yaw_rate) as f32;
	let omega = [
		if active_axes[0] { ox } else { 0.0 },
		if active_axes[1] { oy } else { 0.0 },
		if active_axes[2] { oz } else { 0.0 },
	];
	(q, omega)
}

// ----- Gate ----------------------------------------------------------------

/// Pure-logic gate. Mirrors `episode_passes_gate` in reward_gated.py.
///   gate_mode = 0 → "improvement" (running history ratchet)
///   gate_mode = 1 → "quantile" (top-fraction-of-pool)
pub fn episode_passes_gate_rs(
	score: f64,
	round_scores: &[f64],
	history: &[f64],
	cfg: &RewardGatedConfigPacked,
) -> bool
{
	match cfg.gate_mode
	{
		0 =>
		{
			// Improvement: bar = max or mean of recent history.
			let pool_full: &[f64] = history;
			let pool: &[f64] = if cfg.gate_window > 0 && pool_full.len() > cfg.gate_window
			{
				&pool_full[pool_full.len() - cfg.gate_window..]
			}
			else
			{
				pool_full
			};
			if pool.len() < 2
			{
				return true; // bootstrap
			}
			let bar = if cfg.gate_use_best
			{
				pool.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
			}
			else
			{
				pool.iter().sum::<f64>() / pool.len() as f64
			};
			score >= bar
		}
		_ =>
		{
			// Quantile: bar = q-th percentile of pool (running or per-round).
			let pool: &[f64] = if cfg.gate_running
			{
				history
			}
			else
			{
				round_scores
			};
			if pool.len() < 2
			{
				return true;
			}
			let mut sorted: Vec<f64> = pool.to_vec();
			sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
			// numpy.quantile linear interpolation.
			let q = cfg.gate_quantile.clamp(0.0, 1.0);
			let n = sorted.len();
			let pos = q * ((n - 1) as f64);
			let lo = pos.floor() as usize;
			let hi = pos.ceil() as usize;
			let frac = pos - (lo as f64);
			let bar = sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
			score >= bar
		}
	}
}

// jitter_sym / pos_loop_for / alt_pd_for moved to episode_regime.rs (CTRL-17):
// every trainer-side rollout now shares ONE definition of a training episode.

// ----- Rollout + label -----------------------------------------------------

/// Roll the STUDENT closed-loop, recording trajectory + cumulative reward.
/// Mirrors `_rollout_and_label` in reward_gated.py.
#[allow(clippy::too_many_arguments)]
pub fn rollout_and_label_rs(
	controller: &mut WnnController,
	teacher: &mut Teacher,
	sim: &mut AttitudeSim,
	cfg: &RewardGatedConfigPacked,
	tilt_rad: f64,
	rng: &mut SmallRng,
	target: [f32; 3],
) -> TrajectoryRs
{
	rollout_and_label_inner(controller, teacher, sim, cfg, tilt_rad, rng, target, None)
}

/// rollout_and_label_rs with an optional DIAGNOSTIC capture (imitation_probe).
/// `cap = None` is the production rollout, byte-identical; the capture only
/// reads the controller (and, when it asks, re-syncs the student's accumulator
/// to what flew under expert_drives — never in production).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rollout_and_label_inner(
	controller: &mut WnnController,
	teacher: &mut Teacher,
	sim: &mut AttitudeSim,
	cfg: &RewardGatedConfigPacked,
	tilt_rad: f64,
	rng: &mut SmallRng,
	target: [f32; 3],
	mut cap: Option<&mut crate::imitation_probe::ImitCapture>,
) -> TrajectoryRs
{
	let (init_q, init_omega) = sample_initial_state(
		rng,
		tilt_rad,
		cfg.max_initial_yaw_rad,
		cfg.max_initial_body_rate,
		cfg.max_initial_yaw_rate,
		[cfg.active_roll, cfg.active_pitch, cfg.active_yaw],
	);
	sim.reset(Some(init_q), Some(init_omega));
	// SCOPE C STAGE 1+2: per-episode PLANT draw, vertical + horizontal starts and
	// the commanded collective in ABSOLUTE pwm, drawn from the SAME loop rng as the
	// attitude IC (episode_regime::draw_translation_episode — shared with the
	// checkpoint eval and the calibration sampler). translation=false draws NOTHING.
	// W2: + the per-episode weather (no-op when cfg.dist_enabled is false); ABI 89: + the
	// T/W-tail mix (off ⇒ no draw: exactly draw_translation_episode + apply_cfg_disturbance).
	let ep_collective_pwm: f32 = draw_training_episode(sim, cfg, rng);
	teacher.reset();
	// Yaw-anchor: seed the controller's heading to this episode's true initial yaw so
	// the GENERATING rollout's obs_yaw_err matches what training/scoring will see.
	let seen = sim.measured_attitude(init_q); // CTRL-219: init_q without an ordinary day
	let init_yaw = yaw_from_quat_rs(seen);
	controller.reset(init_yaw);
	// ABI 32: warm-start the student's attitude estimator from this episode's
	// initial attitude, like the rivals' (no-op when obs_att_estimator is off).
	controller.seed_att_estimator(seen);
	// STAGE 1: anchor the delta accumulator at the commanded collective AFTER
	// reset (reset seeds from whatever anchor is current), so the episode opens
	// at hover rather than free-falling from the legacy 0.5 neutral.
	anchor_controller(controller, cfg, ep_collective_pwm);
	// CTRL-92 (ABI 72): the privileged teacher reads this episode's TRUE plant (drawn
	// above) and rides the collective of the stack that flies its label: the student's
	// anchor (its transport) under DAgger, the inner hover when the teacher flies itself
	// (expert_drives: ExpertPilot carries no transport). Off ⇒ no call, no read.
	let anchor = (!cfg.expert_drives).then(|| controller.collective_anchor() as f64);
	let infeasible = crate::privileged::arm_training_episode(teacher, sim, cfg, anchor);
	// QSR/PLN decode coin: a fresh per-episode seed from the SAME RNG stream (this
	// is a CPU-only collection rollout — no GPU twin to match; it just needs
	// reproducible per-episode stochasticity). GATED on is_stochastic so
	// deterministic modes draw NOTHING from `rng` and stay bit-identical to the
	// pre-Part-5 sequence (the disturbance-off parity anchor, dagger:405).
	if CellMode::of(controller.memory_mode_u8()).is_stochastic()
	{
		controller.set_decode_seed(rng.gen());
	}

	// STAGE 1+2: the teacher's outer altitude + position loops (both None ⇒ the
	// attitude-only teacher, the bit-identical legacy path).
	let loops = OuterLoops::for_cfg(cfg);
	// L3: this episode's altitude integrators (OFF unless cfg.alt_integral). ABI 80: the
	// teacher's label integrates the truth, the student's alt_err its sensed z
	// (AltitudeSensing; one and the same value when no position sensor is armed).
	let mut alt_int = AltitudeSensing::for_cfg(cfg);
	// ABI 38: the teacher's command — and, under expert_drives, what flies: the
	// motor command (motor path, unchanged) or the CTBR label through the
	// student's own inner stage (episode_regime::ExpertPilot).
	let mut pilot = crate::episode_regime::ExpertPilot::for_controller(controller);
	// D0: the coordinates this episode's labels are recorded in (None ⇒ the
	// legacy raw pwm, byte-identical).
	let rebase = label_rebase_for(cfg, controller, teacher);
	let target_64 = target; // already f32; PID/controller take f32 too

	let mut traj = TrajectoryRs::default();
	traj.init_yaw = init_yaw; // yaw-anchor: remember for the training replay
	traj.teacher_infeasible = infeasible;
	traj.gyros = Vec::with_capacity(cfg.steps_per_episode);
	traj.accels = Vec::with_capacity(cfg.steps_per_episode);
	traj.targets = Vec::with_capacity(cfg.steps_per_episode);
	traj.pid_pwms = Vec::with_capacity(cfg.steps_per_episode);
	traj.student_pwms = Vec::with_capacity(cfg.steps_per_episode);
	traj.att_errs = Vec::with_capacity(cfg.steps_per_episode);
	traj.label_base = Vec::with_capacity(cfg.steps_per_episode);
	traj.pwm_dev = Vec::with_capacity(cfg.steps_per_episode);
	traj.att_up = Vec::with_capacity(cfg.steps_per_episode);

	// Offset-free MPC observer state: the action ACTUALLY applied to the sim last
	// step (the student's, under DAGGER). Hover default so step-0's observe() —
	// which the teacher ignores anyway (no prior gyro) — is harmless. No-op for
	// every teacher except MpcOf.
	let mut last_applied = [0.5f32; 4];
	// CTRL-39: under expert_drives the TEACHER flies, so an obs_pwm student's
	// accumulator is handed the command that flew (anchor at t = 0) — the state its
	// own accumulator holds in deploy (calibration sampler / recorder protocol).
	let expert_pwm_proxy = cfg.expert_drives && controller.obs_pwm_flag();
	let mut flown_prev = [controller.collective_anchor(); 4];
	// CTRL-155 A2 (ABI 101): the CTBR twin — under expert_drives a CTBR student with a5 or delta
	// labels is handed the teacher's last CTBR label (the setpoint that flew; 0 at t = 0).
	let expert_sp_proxy = cfg.expert_drives && controller.needs_ctbr_setpoint_proxy();
	let mut sp_flown_prev = [0.0f32; 4];
	if let Some(c) = cap.as_deref_mut()
	{
		c.begin_episode(cfg.motor_lag_s, cfg.dt as f32);
	}
	let mut cumulative = 0.0_f64;
	let mut sum_err = 0.0_f64;
	let mut steps = 0_usize;
	let mut diverged = false;

	for _t in 0..cfg.steps_per_episode
	{
		if sim.is_unstable()
		{
			diverged = true;
			break;
		}
		let (gyro, accel) = sim.read_imu();
		let q = sim.quaternion();
		// L4: ground-truth |attitude err| at the state the controller is about to
		// act on. A SEPARATE read from the post-step attitude_err below (which
		// feeds the reward and stays untouched for parity).
		let att_err_now = scored_att_err(sim, cfg);

		// Offset-free MPC observer: feed it (current gyro, action applied last
		// step) so it estimates the input disturbance from the model residual
		// BEFORE it plans this step. No-op for pid/lqr/mpc/lqi.
		teacher.observe(
			gyro,
			[
				last_applied[0] as f64,
				last_applied[1] as f64,
				last_applied[2] as f64,
				last_applied[3] as f64,
			],
		);
		if let Some(c) = cap.as_deref_mut()
		{
			c.observe_applied(last_applied);
		}

		// SCOPE C STAGE 1+2: the live vertical + horizontal observation for THIS
		// step, at the same start-of-step snapshot as the IMU — the exact twin of
		// the scorer's rollout (episode_regime::feed_live_obs). L3: the altitude reads
		// are sensed ONCE here — the student's (sensed) into its observation, the
		// teacher's (truth) into the label below.
		let alt = alt_int.sense(sim, cfg.target_altitude);
		let alt_law = alt.law;
		feed_live_obs(controller, sim, cfg, ep_collective_pwm, alt.obs);
		if let Some(c) = cap.as_deref_mut()
		{
			let m = sim.pos_obs();
			c.alt_reads.push([
				alt.law.0,
				alt.law.1,
				alt.obs,
				sim.altitude_rs(),
				sim.vertical_velocity_rs(),
				m[2],
				m[5],
			]);
		}
		if expert_pwm_proxy
		{
			controller.set_pwm_accumulator(flown_prev);
		}
		if expert_sp_proxy
		{
			controller.lend_ctbr_setpoint(sp_flown_prev);
		}
		// obs_pwm replay fix: the pwm FEATURE this step's compute_features will
		// produce (accumulator − anchor; step() decodes afterwards), recorded so
		// the replay applies the identical value.
		let pwm_dev_now = controller.pwm_feature_obs();
		// CASCADE DAgger (06/11/2026 fix): when the STUDENT flies, the inner rate
		// loop under the vehicle is the student's. Snapshot it before step() advances
		// it, so the teacher's decision below plans from the real loop state (its
		// shadow loop otherwise integrates the TEACHER's unflown setpoints against
		// the student's gyro). Under expert_drives the teacher's shadow already IS
		// the flown loop (ExpertPilot) — nothing to sync. Motor path: None.
		let inner_pre = if cfg.expert_drives { None } else { controller.ctbr_rate_stage() };
		// CTRL-38 a1: under expert_drives the loop under the vehicle is the TEACHER's
		// (ExpertPilot) — the student's rate-I feature reads that integrator, as it
		// would read its own in deploy. No-op unless obs_rate_i is on.
		if cfg.expert_drives
		{
			pilot.lend_flown_rate_stage(controller);
		}
		// Student forward + teacher label at student-visited state.
		let student_pwm = controller_step_4(controller, gyro, accel, target_64);
		if let Some(r) = inner_pre.as_ref()
		{
			teacher.ctbr_sync_inner(r);
		}
		// True-delta label baseline for THIS step (pwm_prev is the pre-step
		// accumulator right after step()). Recorded unconditionally: 16 B/step.
		// D0: expressed in the same coordinates as the label (rebased_label_base).
		let label_base_now = rebased_label_base(controller.label_baselines(), controller, rebase);
		// STAGE 1: the teacher gains a collective channel — an outer altitude PD
		// on top of the attitude law, the DISCLOSED CASCADE the classical rivals
		// already are. Without it the student is asked to learn altitude from a
		// teacher that never commands it.
		// CTRL-46 item 2: the attitude the LABEL is built from — the true quaternion
		// (default, bit-identical) or the student's own Mahony estimate this step's
		// compute_features just read (validated: estimator on, not expert_drives).
		let q_label = if cfg.dagger_label_estimate
		{
			controller
				.att_est_quat()
				.expect("dagger_label_estimate: the student's estimator produced no live estimate this step")
		}
		else
		{
			q
		};
		let (expert_pwm, expert_flown) = pilot.command(&loops, teacher, sim, q_label, gyro, target_64, alt_law);
		// D0: the LABEL — the teacher's pwm re-based on its own hover when the
		// switch is on, the raw pwm otherwise (teacher_label_f32).
		let expert_pwm_f32 = teacher_label_f32(expert_pwm, rebase);
		sp_flown_prev = teacher_label_f32(expert_pwm, None); // CTRL-155 A2 (read only under expert_sp_proxy)
		// Option A: capture the teacher's integral, normalized to [-1,1] by its
		// clamp, AFTER step_rs updated it (this is the desired recurrent-state value).
		// LQR/MPC are memoryless → integrals()=0 (Option-A only bites for PID).
		let integ = teacher.integrals();
		let clamp = teacher.i_clamps();
		let integ_norm = [
			(integ[0] / clamp[0]).clamp(-1.0, 1.0),
			(integ[1] / clamp[1]).clamp(-1.0, 1.0),
			(integ[2] / clamp[2]).clamp(-1.0, 1.0),
		];

		// Pure BC (expert_drives): the TEACHER's action is what the sim executes,
		// so trajectories follow the expert's state distribution exactly. The
		// student forward still runs above (its pwm is recorded for C2/metrics).
		// Exploration: perturb the applied PWM (C2 only).
		// CTRL-17 G13 (27/09/2026): the sim flies the teacher's RAW pwm. Under D0
		// (derived hover, translation, delta student) expert_pwm_f32 is the LABEL,
		// re-based on the teacher's hover (≈ neutral), and flying it dropped cf21
		// ~1.2 m in 2 s. With no re-base the two are the same f32 cast, so every
		// other path is bit-identical.
		let mut applied = if cfg.expert_drives
		{
			teacher_label_f32(expert_flown, None)
		}
		else
		{
			student_pwm
		};
		if cfg.explore_eps > 0.0
		{
			for m in 0..4
			{
				if rng.gen::<f64>() < cfg.explore_eps
				{
					let delta = rng.gen_range(-cfg.explore_scale..cfg.explore_scale) as f32;
					applied[m] = (applied[m] + delta).clamp(0.0, 1.0);
				}
			}
		}

		traj.gyros.push(gyro);
		traj.accels.push(accel);
		traj.targets.push(target_64);
		// Stale-altitude-features fix: what set_vertical_obs/set_horizontal_obs
		// held when controller_step_4 ran (zeros while the channels are off).
		traj.vert_obs.push(controller.vert_obs());
		traj.horiz_obs.push(controller.horiz_obs());
		traj.pwm_dev.push(pwm_dev_now);
		// ABI 32: what this step's compute_features read from the estimator.
		traj.att_up.push(controller.att_up_obs());
		// CTRL-38: what this step's compute_features produced for the cascade blocks.
		if controller.cascade_obs_ref().is_some()
		{
			traj.cascade_obs.push(controller.cascade_obs_last());
		}
		// ABI 62: and the rate-error block's values.
		if controller.cascade_rate_err_on()
		{
			traj.rate_err.push(controller.cascade_rate_err_last());
		}
		// ABI 101 (CTRL-155 A2): and the previous-setpoint block's values.
		if controller.cascade_sp_prev_on()
		{
			traj.sp_prev.push(controller.cascade_sp_prev_last());
		}
		// CTRL-40: and the motor d̂ it produced.
		if controller.dhat_params().is_some()
		{
			traj.dhat_obs.push(controller.dhat_estimate());
		}
		// CTRL-46: and the bias prediction it produced.
		if controller.att_bias_pred_on()
		{
			traj.att_bias.push(controller.att_bias_last());
		}
		// ABI 55: and the Mahony heading it used.
		if controller.yaw_from_att_est()
		{
			traj.yaw_heading.push(controller.yaw_heading_est());
		}
		// CTRL-101: and the reference observation it addressed on.
		if controller.track_obs().any()
		{
			traj.ref_obs.push(controller.ref_obs());
		}
		// CTRL-110: and the MLP head's extras (preview, velocity, attitude, ...).
		if let Some(x) = controller.mlp_extra_last()
		{
			traj.mlp_extra.extend_from_slice(x);
		}
		// H3: when outputs are decoupled, the output banks are CONTROLS, so the
		// training TARGETS (teacher + student MOTOR pwms) must be un-mixed into
		// control space [T,τr,τp,τy]. Single point ⇒ all downstream paths (split /
		// non-split, C1 teacher / C2 student) train toward the right controls.
		if controller.decouple_outputs_flag()
		{
			traj.pid_pwms.push(unmix_motors_to_controls(expert_pwm_f32));
			traj.student_pwms.push(unmix_motors_to_controls(applied));
		}
		else
		{
			// ABI 58 (--yaw-trim-ff): bank 3's LABEL is the remainder sp_T − FF_t, FF_t = the
			// cT·cresid_z this tick's compute_features fed the student's decode. Recorded once
			// HERE, so every downstream label path (CPU split, bptt windows, GPU record/train,
			// both walks) reads the same value. The flown command (`applied`) is untouched.
			let mut label = expert_pwm_f32;
			if controller.yaw_trim_ff_gain().is_some()
			{
				label[crate::controller::YAW_BANK] -= controller.yaw_ff_value();
			}
			traj.pid_pwms.push(label);
			traj.student_pwms.push(applied);
		}
		traj.pid_integrals.push(integ_norm);
		traj.att_errs.push(att_err_now);
		traj.label_base.push(label_base_now);

		// DOB Fix A: tell the STUDENT's observer what actually flew, exactly as
		// teacher.observe() is told above. step() stored the student's own
		// return as a default, but expert_drives / explore_eps may have replaced
		// or perturbed it — the observer must see the plant's real input.
		controller.observe_applied(applied);
		if let Some(c) = cap.as_deref_mut()
		{
			// CTBR: only DECISION steps are training records (the sn=0 replay skips
			// action-repeat holds), so the probe measures the same set.
			if c.keeps(controller)
			{
				c.record_teacher_inputs(q, gyro, teacher.integrals(), controller.vert_obs());
				c.record_ctbr_hidden(teacher.diag_ctbr_hidden(), controller.diag_ctbr_inner_state());
				c.record(controller, traj.pid_pwms[traj.pid_pwms.len() - 1], applied);
			}
		}
		sim.step(applied);
		last_applied = applied; // offset-free MPC observer: what the sim saw
		flown_prev = applied;
		// G5 (ABI 32): vs the position loop's tilt reference when armed; else the
		// legacy level call (episode_regime::scored_att_err).
		let attitude_err = scored_att_err(sim, cfg);
		// G4: the gate's score carries the run's altitude/position terms (both λ 0
		// ⇒ the attitude-only reward, bit-identical).
		cumulative += step_reward(sim, cfg, attitude_err);
		sum_err += attitude_err as f64;
		steps = _t + 1;
	}

	traj.cumulative_reward = cumulative;
	traj.mean_attitude_error_rad = sum_err / steps.max(1) as f64;
	traj.diverged = diverged;
	traj.steps = steps;
	write_label_trace(&traj);
	traj
}

/// CTRL-17 G6 probe: WNN_LABEL_TRACE=<path> appends one CSV row per step of every
/// training rollout — episode key (init_yaw bits), t, horizontal obs (e_x, e_y,
/// v_x, v_y), the recorded LABEL (4) and its delta baseline (4) — so the lateral
/// content of the labels can be measured with xy on vs off. Read-only: draws no
/// rng and touches no state, so every run is byte-identical with or without it.
/// One write_all per episode on an O_APPEND file keeps parallel rollouts' rows whole.
fn write_label_trace(traj: &TrajectoryRs)
{
	use std::fmt::Write as _;
	use std::io::Write as _;
	let Ok(path) = std::env::var("WNN_LABEL_TRACE") else { return };
	let mut s = String::with_capacity(traj.steps * 96);
	let ep = traj.init_yaw.to_bits();
	for t in 0..traj.steps
	{
		let h = traj.horiz_obs[t];
		let l = traj.pid_pwms[t];
		let b = traj.label_base.get(t).copied().unwrap_or([f32::NAN; 4]);
		let _ = writeln!(
			s,
			"{ep},{t},{},{},{},{},{},{},{},{},{},{},{},{}",
			h[0], h[1], h[2], h[3], l[0], l[1], l[2], l[3], b[0], b[1], b[2], b[3]
		);
	}
	if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path)
	{
		let _ = f.write_all(s.as_bytes());
	}
}

// ----- Train on trajectory -------------------------------------------------

/// Chunk traj into BPTT windows; first chunk resets, subsequent carry state.
/// Mirrors `_train_on_trajectory` in reward_gated.py. Returns
/// (state_writes, output_writes).
pub fn train_on_trajectory_rs(
	controller: &mut WnnController,
	traj: &TrajectoryRs,
	cfg: &RewardGatedConfigPacked,
) -> (usize, usize)
{
	let mut s_writes = 0_usize;
	let mut o_writes = 0_usize;
	for w in traj_windows(traj, cfg)
	{
		let (sw, ow) = controller.bptt_train_window(
			w.g,
			w.a,
			w.tg,
			w.pp,
			cfg.topk_per_neuron,
			w.first,
			cfg.protect_learned,
			w.ig,
			traj.init_yaw, // yaw-anchor: re-seed heading on the reset window
			w.ae,
			cfg.write_priority_err,
			cfg.write_err_floor_deg,
			w.sp,
			w.lb,
			w.ro,
		);
		s_writes += sw;
		o_writes += ow;
	}
	(s_writes, o_writes)
}

/// One bptt window's slices of a trajectory — THE chunking both trainers use
/// (bptt_window steps, reset on the first chunk only). Tightly coupled helper of
/// train_on_trajectory_rs / plan_trajectory_rs.
pub(crate) struct TrajWindow
{
	pub(crate) g: Vec<[f32; 3]>,
	pub(crate) a: Vec<[f32; 3]>,
	pub(crate) tg: Vec<[f32; 3]>,
	pub(crate) pp: Vec<[f32; 4]>,
	// Option A: per-chunk integral targets for the state layer (None if the
	// trajectory didn't record them — the walk then uses the indirect state solve).
	pub(crate) ig: Option<Vec<[f32; 3]>>,
	// L4: per-record |attitude err| for the magnitude-priority commit.
	pub(crate) ae: Option<Vec<f32>>,
	// DOB Fix A: the applied-pwm stream for the replay's observer.
	pub(crate) sp: Option<Vec<[f32; 4]>>,
	// True-delta label baseline.
	pub(crate) lb: Option<Vec<[f32; 4]>>,
	// Stale-altitude-features fix: the per-step observation streams.
	pub(crate) ro: Option<ReplayObs>,
	pub(crate) first: bool,
}

pub(crate) fn traj_windows(traj: &TrajectoryRs, cfg: &RewardGatedConfigPacked) -> Vec<TrajWindow>
{
	let w = cfg.bptt_window;
	let n = traj.steps;
	// C1 imitates expert (PID); C2 reinforces student's own action.
	let targets_pwm: &Vec<[f32; 4]> = if cfg.target_source == 1
	{
		&traj.student_pwms
	}
	else
	{
		&traj.pid_pwms
	};
	let opt = |len: usize, end: usize| len >= end;
	let mut out = Vec::new();
	let mut start = 0;
	while start < n
	{
		let end = (start + w).min(n);
		if traj.gyros[start..end].is_empty()
		{
			break;
		}
		out.push(TrajWindow {
			g: traj.gyros[start..end].to_vec(),
			a: traj.accels[start..end].to_vec(),
			tg: traj.targets[start..end].to_vec(),
			pp: targets_pwm[start..end].to_vec(),
			ig: opt(traj.pid_integrals.len(), end).then(|| traj.pid_integrals[start..end].to_vec()),
			ae: opt(traj.att_errs.len(), end).then(|| traj.att_errs[start..end].to_vec()),
			sp: opt(traj.student_pwms.len(), end).then(|| traj.student_pwms[start..end].to_vec()),
			lb: opt(traj.label_base.len(), end).then(|| traj.label_base[start..end].to_vec()),
			ro: ReplayObs::slice(&traj.vert_obs, &traj.horiz_obs, &traj.pwm_dev, &traj.att_up, start, end)
				.map(|r| {
					r.with_cascade(&traj.cascade_obs, start, end)
						.with_dhat(&traj.dhat_obs, start, end)
						.with_att_bias(&traj.att_bias, start, end)
						.with_yaw_heading(&traj.yaw_heading, start, end)
						.with_rate_err(&traj.rate_err, start, end)
						.with_sp_prev(&traj.sp_prev, start, end)
						.with_ref_obs(&traj.ref_obs, start, end)
				}),
			first: start == 0,
		});
		start = end;
	}
	out
}

/// ABI 35: prepare every window of a gated round (in order) for the GPU walk.
fn plan_round(
	controller: &mut WnnController,
	gated: &[&TrajectoryRs],
	cfg: &RewardGatedConfigPacked,
) -> Vec<crate::bptt_plan::BpttWindowPlan>
{
	let mut plans = Vec::new();
	for traj in gated
	{
		for w in traj_windows(traj, cfg)
		{
			if ram_core::cancel::check_cancel()
			{
				return plans;
			}
			if let Some(p) = controller.bptt_prepare_checked(
				&w.g,
				&w.a,
				&w.tg,
				&w.pp,
				w.first,
				w.ig.as_deref(),
				traj.init_yaw,
				w.sp.as_deref(),
				w.lb.as_deref(),
				w.ro.as_ref(),
			)
			{
				plans.push(p);
			}
		}
	}
	plans
}

/// Rounds walked on the GPU (the parity test asserts the GPU really ran).
pub(crate) static GPU_BPTT_ROUNDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static GPU_BPTT_FALLBACK_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// ABI 35: train a gated round's trajectories with the GPU-resident sn>0 walk
/// (bit-identical to the per-trajectory CPU walk). A GPU refusal/failure is printed
/// (once per process) and the SAME prepared windows are walked on the CPU — training
/// never silently no-ops and never changes meaning. Returns cells written.
fn train_round_gpu(
	controller: &mut WnnController,
	gated: &[&TrajectoryRs],
	cfg: &RewardGatedConfigPacked,
) -> usize
{
	let plans = plan_round(controller, gated, cfg);
	#[cfg(target_os = "macos")]
	let gpu = crate::bptt_walk_gpu::walk_plans_gpu(controller, &plans, cfg.topk_per_neuron, cfg.protect_learned);
	#[cfg(not(target_os = "macos"))]
	let gpu: Result<(usize, usize), String> = Err("no Metal on this platform".into());
	match gpu
	{
		Ok((s, o)) =>
		{
			GPU_BPTT_ROUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
			s + o
		}
		Err(e) =>
		{
			if !GPU_BPTT_FALLBACK_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
			{
				eprintln!("[controller] ⚠️ GPU bptt walk unavailable ({e}) — walking on the CPU (WNN_CONTROLLER_GPU_BPTT)");
			}
			let mut cells = 0;
			for p in &plans
			{
				let (s, o) = controller.bptt_walk_cpu(p, cfg.topk_per_neuron, cfg.protect_learned, &crate::bptt_plan::BpttL4::off());
				cells += s + o;
			}
			cells
		}
	}
}

// ----- Closed-loop eval ----------------------------------------------------

/// Score the controller closed-loop, resetting policy + sim per episode.
/// Mirrors `eval_closed_loop_reset` in dagger.py. Returns
/// (mean_reward, mean_attitude_error_rad, stable_rate, mean_jerk, mean_mono).
///
/// 29/05/2026 — also tracks per-step motor jerk Σ(Δpwm)² and per-step
/// monotonicity violations on the output cells. Both metrics flow into
/// TrainStats.iter_motor_jerk_mean / iter_mono_violations and from there into
/// Metrics.motor_jerk_mean / mono_violations_total for the harmonic-rank
/// fitness calculator. step_reward still uses lambda_smooth=0/lambda_mono=0
/// (these metrics are RANKED in fitness, not added to reward) so the underlying
/// reward signal is unchanged.
pub fn eval_closed_loop_rs(
	controller: &mut WnnController,
	sim: &mut AttitudeSim,
	cfg: &RewardGatedConfigPacked,
	rng: &mut SmallRng,
	target: [f32; 3],
	tilt_rad: f64, // full-tilt for eval (no curriculum)
	num_motors: usize,
	levels_per_motor: usize,
) -> (f64, f64, f64, f64, f64)
{
	let mut sum_reward = 0.0_f64;
	let mut sum_err = 0.0_f64;
	let mut sum_jerk = 0.0_f64; // Σ over steps of Σ_m (Δpwm_m)²
	let mut sum_mono = 0.0_f64; // Σ over steps of mono_violations count
	let mut total_steps = 0_usize;
	let mut n_stable = 0_usize;
	// DOB Fix A discriminator: WNN_DHAT_TRACE=<path> appends one CSV row per
	// eval step (episode,t,d̂_roll,d̂_pitch,d̂_yaw). A policy-correlated
	// oscillation in the trace = model-error re-injection (mechanism 2); a
	// clean, converged d̂ that still hurts = the hidden-state cost (mechanism 3).
	// Env read once per call; no-op unless the observer is on.
	let mut dhat_trace = std::env::var("WNN_DHAT_TRACE")
		.ok()
		.filter(|_| controller.dhat_params().is_some())
		.and_then(|p| {
			std::fs::OpenOptions::new()
				.create(true)
				.append(true)
				.open(p)
				.ok()
		})
		.map(std::io::BufWriter::new);
	let stable_thresh_rad = 5.0_f64.to_radians();

	for ep_idx in 0..cfg.eval_episodes
	{
		let _ = ep_idx; // read by the WNN_DHAT_TRACE writer below
									// Cooperative SIGTERM cancel on the closed-loop eval path (held-out / dagger),
									// same rationale as cpu_score::rollout_one: bail fast so a paused run dumps at
									// the next boundary instead of finishing all eval_episodes. Partial aggregate
									// is discarded on the unwinding resume.
		if ram_core::cancel::check_cancel()
		{
			break;
		}
		let (init_q, init_omega) = sample_initial_state(
			rng,
			tilt_rad,
			cfg.max_initial_yaw_rad,
			cfg.max_initial_body_rate,
			cfg.max_initial_yaw_rate,
			[cfg.active_roll, cfg.active_pitch, cfg.active_yaw],
		);
		sim.reset(Some(init_q), Some(init_omega));
		// CTRL-17 G3: the eval episode is a TRAINING episode — same mass draw,
		// vertical + horizontal starts and commanded collective, from the same loop
		// rng in the same order (episode_regime). Before this the eval started every
		// episode at the origin and addressed on the previous rollout's LAST-step
		// (e, v, alt_err, vz), held constant — a phantom offset a round that learned
		// lateral control would tilt toward and be discarded for. translation=false
		// draws nothing, so attitude-only evals are byte-identical.
		// W2: + the per-episode weather in the per-round eval too (train-under-weather
		// must be SCORED under weather or the gate/checkpoint ranks on the wrong
		// regime; no-op when disabled). ABI 89: + the T/W-tail mix — the per-round eval
		// is a TRAINING episode (off ⇒ no draw, byte-identical).
		let ep_collective_pwm = draw_training_episode(sim, cfg, rng);
		// Yaw-anchor: seed the eval rollout's heading from this episode's true initial yaw.
		let seen = sim.measured_attitude(init_q); // CTRL-219
		controller.reset(yaw_from_quat_rs(seen));
		controller.seed_att_estimator(seen); // ABI 32 (no-op when off)
		// STAGE 1: the episode opens at its commanded collective (after reset).
		anchor_controller(controller, cfg, ep_collective_pwm);
		// L3: the student's alt_err observation is its integrator's shaping of the
		// MEASURED error, as in the training rollout and the scorers (fresh per episode).
		let mut alt_int = AltitudeSensing::for_cfg(cfg);

		let mut ep_reward = 0.0_f64;
		let mut ep_sum_err = 0.0_f64;
		let mut prev_pwm: [f32; 4] = [0.5, 0.5, 0.5, 0.5]; // hover-init; no jerk at first step
		let mut first_step = true;
		let mut steps = 0_usize;
		let mut diverged = false;
		for _t in 0..cfg.steps_per_episode
		{
			if sim.is_unstable()
			{
				diverged = true;
				break;
			}
			let (gyro, accel) = sim.read_imu();
			// G3: LIVE vertical + horizontal features, never the frozen last value.
			let alt = alt_int.sense(sim, cfg.target_altitude);
			feed_live_obs(controller, sim, cfg, ep_collective_pwm, alt.obs);
			let pwm = controller_step_4(controller, gyro, accel, target);

			// Jerk: Σ_m (pwm[m] - prev_pwm[m])². First step uses hover as prev
			// so no penalty for the initial hover-to-first-action delta.
			if !first_step
			{
				let mut step_jerk = 0.0_f64;
				for m in 0..4
				{
					let d = (pwm[m] - prev_pwm[m]) as f64;
					step_jerk += d * d;
				}
				sum_jerk += step_jerk;
			}
			prev_pwm = pwm;
			first_step = false;

			// Monotonicity violations on the controller's output cells (the
			// thermometer pattern). Counts how many bits break the cumulative
			// 0...0,1...1 order across the per-motor level slices.
			let out_cells = controller.get_last_output_cells();
			if let Ok(v) = monotonicity_violations(
				out_cells,
				levels_per_motor,
				num_motors,
				controller.memory_mode_u8(),
				Some(controller.output_decode_u8()),
			)
			{
				sum_mono += v as f64;
			}

			sim.step(pwm);
			// DOB Fix A discriminator: one CSV row per step when armed.
			if let Some(w) = dhat_trace.as_mut()
			{
				use std::io::Write;
				let d = controller.dhat_estimate();
				let _ = writeln!(w, "{ep_idx},{_t},{},{},{}", d[0], d[1], d[2]);
			}
			let err = scored_att_err(sim, cfg); // G5: same reference as the gate
			// G3: the checkpoint ranks on the SAME weighted terms as the gate
			// (attitude + λ_alt·alt² + λ_pos·radial², step_reward).
			ep_reward += step_reward(sim, cfg, err);
			ep_sum_err += err as f64;
			steps += 1;
		}
		total_steps += steps;
		let mean_err = ep_sum_err / steps.max(1) as f64;
		sum_reward += ep_reward;
		sum_err += mean_err;
		if !diverged && mean_err <= stable_thresh_rad
		{
			n_stable += 1;
		}
	}
	let n = cfg.eval_episodes.max(1) as f64;
	let s = total_steps.max(1) as f64;
	(
		sum_reward / n,      // mean reward per episode
		sum_err / n,         // mean attitude error per episode (rad)
		n_stable as f64 / n, // stable rate
		sum_jerk / s,        // mean jerk per step (over all eval steps)
		sum_mono / s,        // mean monotonicity violations per step
	)
}

// ----- GPU state-split offload (Task 3) ------------------------------------

/// Flat, GPU-ready form of a gated trajectory batch (single genome). Mirrors the
/// `TrainBatch` layout: ep_base/ep_count group episodes per-genome; step_base/
/// step_count index the flat sensor arrays (gyros/accels/targets are *3 per step,
/// pid_pwms *4); init_q is the per-episode yaw-only quaternion (w,x,y,z).
pub(crate) struct GatedFlat
{
	pub(crate) ep_base: Vec<u32>,
	pub(crate) ep_count: Vec<u32>,
	pub(crate) step_base: Vec<u32>,
	pub(crate) step_count: Vec<u32>,
	pub(crate) gyros: Vec<f32>,
	pub(crate) accels: Vec<f32>,
	pub(crate) targets: Vec<f32>,
	pub(crate) pids: Vec<f32>,
	pub(crate) init_q: Vec<f32>,
	// Stale-altitude-features fix: per-step vertical (*3) / horizontal (*4)
	// observation, the kernels' twin of ReplayObs.
	pub(crate) vert_obs: Vec<f32>,
	pub(crate) horiz_obs: Vec<f32>,
	pub(crate) pwm_dev: Vec<f32>, // obs_pwm replay fix: pwm feature values [total_steps*4]
	pub(crate) att_up: Vec<f32>,  // ABI 32: attitude-estimate "up" per step [total_steps*3]
	pub(crate) dhat_rec: Vec<f32>, // CTRL-40: motor d̂ values per step [total_steps*3]
	pub(crate) cas_rec: Vec<f32>,  // CTRL-40: cascade blocks per step [total_steps*6]
	pub(crate) abp_rec: Vec<f32>,  // CTRL-46: Mahony-bias prediction per step [total_steps*2]
	pub(crate) yh_rec: Vec<f32>,   // ABI 55: Mahony heading per step [total_steps]
	pub(crate) rerr_rec: Vec<f32>, // ABI 62: rate-error block per step [total_steps*3]
}

/// Flatten the gated (episode-major) trajectories into `GatedFlat`. All episodes
/// belong to the ONE genome being trained ⇒ ep_base=[0], ep_count=[N]. The CPU
/// split path re-seeds only yaw, so init_q is the yaw-only quaternion
/// (cos θ/2, 0, 0, sin θ/2) that `yaw_from_quat` inverts back to `init_yaw`.
pub(crate) fn flatten_gated(gated: &[&TrajectoryRs]) -> GatedFlat
{
	let ne = gated.len();
	let total_steps: usize = gated.iter().map(|t| t.gyros.len()).sum();
	let mut f = GatedFlat {
		ep_base: vec![0u32],
		ep_count: vec![ne as u32],
		step_base: Vec::with_capacity(ne),
		step_count: Vec::with_capacity(ne),
		gyros: Vec::with_capacity(total_steps * 3),
		accels: Vec::with_capacity(total_steps * 3),
		targets: Vec::with_capacity(total_steps * 3),
		pids: Vec::with_capacity(total_steps * 4),
		init_q: Vec::with_capacity(ne * 4),
		vert_obs: Vec::with_capacity(total_steps * 3),
		horiz_obs: Vec::with_capacity(total_steps * 4),
		pwm_dev: Vec::with_capacity(total_steps * 4),
		att_up: Vec::with_capacity(total_steps * 3),
		dhat_rec: Vec::with_capacity(total_steps * 3),
		cas_rec: Vec::with_capacity(total_steps * 6),
		abp_rec: Vec::with_capacity(total_steps * 2),
		yh_rec: Vec::with_capacity(total_steps),
		rerr_rec: Vec::with_capacity(total_steps * 3),
	};
	let mut sbase = 0u32;
	for t in gated
	{
		let n = t.gyros.len();
		f.step_base.push(sbase);
		f.step_count.push(n as u32);
		sbase += n as u32;
		for s in 0..n
		{
			f.gyros.extend_from_slice(&t.gyros[s]);
			f.accels.extend_from_slice(&t.accels[s]);
			f.targets.extend_from_slice(&t.targets[s]);
			f.pids.extend_from_slice(&t.pid_pwms[s]);
			// A trajectory that predates the fields gets zeros; the host guard
			// (try_gpu_split) refuses such a batch when the features are on.
			f.vert_obs.extend_from_slice(&t.vert_obs.get(s).copied().unwrap_or([0.0; 3]));
			f.horiz_obs.extend_from_slice(&t.horiz_obs.get(s).copied().unwrap_or([0.0; 4]));
			f.pwm_dev.extend_from_slice(&t.pwm_dev.get(s).copied().unwrap_or([0.0; 4]));
			f.att_up.extend_from_slice(&t.att_up.get(s).copied().unwrap_or([0.0; 3]));
			f.dhat_rec.extend_from_slice(&t.dhat_obs.get(s).copied().unwrap_or([0.0; 3]));
			f.cas_rec.extend_from_slice(&t.cascade_obs.get(s).copied().unwrap_or([0.0; 6]));
			f.abp_rec.extend_from_slice(&t.att_bias.get(s).copied().unwrap_or([0.0; 2]));
			f.yh_rec.push(t.yaw_heading.get(s).copied().unwrap_or(0.0));
			f.rerr_rec.extend_from_slice(&t.rate_err.get(s).copied().unwrap_or([0.0; 3]));
		}
		let (sn, cs) = (0.5 * t.init_yaw).sin_cos();
		f.init_q.extend_from_slice(&[cs, 0.0, 0.0, sn]);
	}
	append_ref_stream(&mut f.horiz_obs, gated.iter().map(|t| (t.gyros.len(), t.ref_obs.as_slice())));
	f
}

/// CTRL-101 (ABI 78): the tracking-reference stream rides in the horiz_obs buffer AFTER
/// its total_steps × 4 horizontal values (the train / record kernels have no free buffer
/// slot — the ABI-62 cas_rerr_off precedent): total_steps × 4 more, [ev_x, ev_y, ar_x, ar_y]
/// per step, zero-filled for a trajectory without one. Nothing is appended when no
/// trajectory carries the stream, so a tracking-off batch is byte-identical.
pub(crate) fn append_ref_stream<'a>(horiz_obs: &mut Vec<f32>, eps: impl Iterator<Item = (usize, &'a [[f32; 4]])> + Clone)
{
	if eps.clone().all(|(_, r)| r.is_empty())
	{
		return;
	}
	for (n, r) in eps
	{
		for s in 0..n
		{
			horiz_obs.extend_from_slice(&r.get(s).copied().unwrap_or([0.0; 4]));
		}
	}
}

thread_local! {
	// One Metal trainer per worker thread, built lazily on first GPU-split use and
	// reused across genomes on that thread (shader compile is expensive; per-genome
	// rebuild would swamp the offload). None ⇒ no Metal device / compile failed on
	// this thread → the caller falls back to the CPU split. Not a mutable global:
	// per-thread, and ControllerTrainer methods take &self.
	static GPU_SPLIT_TRAINER: std::cell::OnceCell<Option<crate::metal_controller::ControllerTrainer>>
		= std::cell::OnceCell::new();
}

/// Warn once (per process) that the GPU split path skips the CPU wish-analysis,
/// so GA saturation-grow gets no `saturation`/`wish_bits` signal from GPU-trained
/// genomes. Results are still cell-correct (parity-proven); only the grow hint is absent.
fn warn_gpu_split_no_pressure()
{
	static ONCE: std::sync::Once = std::sync::Once::new();
	ONCE.call_once(|| {
		eprintln!(
			"[GPU-TRAIN] WNN_CONTROLLER_GPU_TRAIN=1: split trained on GPU — the \
		           CPU wish-analysis (saturation / wish_bits for GA saturation-grow) is \
		           NOT computed on this path (cells are parity-identical to CPU)."
		);
	});
}

/// CTRL-40: flatten_gated zero-fills a stream a trajectory lacks; for the
/// applied-actuator inputs that would replay zeros where deploy had values — the
/// replay_obs_guard twin for the Metal path. Fail LOUDLY.
fn applied_streams_guard(controller: &WnnController, gated: &[&TrajectoryRs])
{
	for t in gated
	{
		let n = t.gyros.len();
		assert!(
			controller.dhat_params().is_none() || t.dhat_obs.len() == n,
			"try_gpu_split: obs_dhat is on but a trajectory carries {} d̂ records for {n} steps (CTRL-40)",
			t.dhat_obs.len()
		);
		assert!(
			controller.cascade_obs_ref().is_none() || t.cascade_obs.len() == n,
			"try_gpu_split: a cascade block is on but a trajectory carries {} cascade records for {n} steps",
			t.cascade_obs.len()
		);
		assert!(
			!controller.att_bias_pred_on() || t.att_bias.len() == n,
			"try_gpu_split: obs_att_bias_pred is on but a trajectory carries {} bias records for {n} steps (CTRL-46)",
			t.att_bias.len()
		);
		assert!(
			!controller.yaw_from_att_est() || t.yaw_heading.len() == n,
			"try_gpu_split: obs_yaw_from_att_est is on but a trajectory carries {} heading records for {n} steps (ABI 55)",
			t.yaw_heading.len()
		);
		assert!(
			!controller.cascade_rate_err_on() || t.rate_err.len() == n,
			"try_gpu_split: obs_rate_err is on but a trajectory carries {} rate-error records for {n} steps (ABI 62)",
			t.rate_err.len()
		);
		assert!(
			!controller.track_obs().any() || t.ref_obs.len() == n,
			"try_gpu_split: a tracking row is on but a trajectory carries {} reference records for {n} steps (CTRL-101)",
			t.ref_obs.len()
		);
	}
}

/// Try to run the whole state-split loop on the GPU for `gated`. Returns
/// `Some(planted)` on success (controller mutated in place via interior
/// mutability), or `None` if there is no usable Metal trainer or the dispatch
/// errored — the caller then runs the CPU split so training never silently no-ops.
pub(crate) fn try_gpu_split(
	controller: &WnnController,
	gated: &[&TrajectoryRs],
	cfg: &RewardGatedConfigPacked,
	target: [f32; 3],
) -> Option<usize>
{
	applied_streams_guard(controller, gated);
	let fb = flatten_gated(gated);
	let batch = crate::metal_controller::TrainBatch {
		ep_base: &fb.ep_base,
		ep_count: &fb.ep_count,
		step_base: &fb.step_base,
		step_count: &fb.step_count,
		gyros: &fb.gyros,
		accels: &fb.accels,
		targets: &fb.targets,
		pid_pwms: &fb.pids,
		init_q: &fb.init_q,
		vert_obs: &fb.vert_obs,
		horiz_obs: &fb.horiz_obs,
		pwm_dev: &fb.pwm_dev,
		att_up: &fb.att_up,
		dhat_rec: &fb.dhat_rec,
		cas_rec: &fb.cas_rec,
		abp_rec: &fb.abp_rec,
		yh_rec: &fb.yh_rec,
		rerr_rec: &fb.rerr_rec,
		selective: cfg.split_selective_output,
		target_rpy: target,
	};
	GPU_SPLIT_TRAINER.with(|cell| {
		let trainer = cell.get_or_init(|| match crate::metal_controller::ControllerTrainer::new()
		{
			Ok(t) => Some(t),
			Err(e) =>
			{
				eprintln!(
					"[GPU-TRAIN] ControllerTrainer::new failed on this thread ({e}); CPU-split fallback"
				);
				None
			}
		});
		let trainer = trainer.as_ref()?;
		match trainer.split_train_loop_gpu(
			controller,
			&batch,
			cfg.split_tau,
			cfg.split_clean_gain,
			cfg.split_accum_corr,
			cfg.split_max_rounds,
			cfg.split_k_start,
			cfg.split_coarse_target,
		)
		{
			Ok((_rounds, _conflicts, planted, _per_round)) =>
			{
				warn_gpu_split_no_pressure();
				Some(planted)
			}
			Err(e) =>
			{
				eprintln!("[GPU-TRAIN] split_train_loop_gpu error ({e}); CPU-split fallback");
				None
			}
		}
	})
}

// ----- Outer loop ----------------------------------------------------------

/// The refusals every rollout of a training config shares (the trainer panics on
/// them; the calibration sampler returns them as a Python error). Features that
/// read a channel the config does not fly would be constant zeros in training and
/// real at scoring — the DOB train/deploy divergence.
pub(crate) fn validate_train_regime(
	controller: &WnnController,
	cfg: &RewardGatedConfigPacked,
) -> Result<(), String>
{
	let (cc, ae, vz) = controller.vert_params();
	let (pe, vxy) = controller.horizontal_obs_flags();
	if (pe || vxy) && !(cfg.translation && cfg.xy_offset > 0.0)
	{
		return Err(format!(
			"the controller has stage-2 horizontal features enabled (pos_err_xy={pe}, \
			 vel_xy={vxy}) but the config's horizontal channel is unarmed (translation={}, \
			 xy_offset={}) — they would be constant zeros in training and real at scoring. \
			 Set translation AND xy_offset > 0.",
			cfg.translation, cfg.xy_offset
		));
	}
	if (cc || ae || vz) && !cfg.translation
	{
		return Err(format!(
			"the controller has stage-1 vertical features enabled (collective_cmd={cc}, \
			 alt_err={ae}, vz={vz}) but cfg.translation is OFF — they would be constant \
			 zeros in training and real at scoring. Set translation (and af_mass) on the \
			 training config."
		));
	}
	if cfg.translation && !(cfg.af_mass > 0.0)
	{
		return Err(format!(
			"cfg.translation is ON but af_mass = {} — mass is a PLANT parameter and the \
			 vertical dynamics divide by it.",
			cfg.af_mass
		));
	}
	crate::episode_regime::validate_ctbr_regime(controller, cfg)?;
	// L1 of block 10: the tilt reference inside the student's roll/pitch error must be
	// the position law the LABEL's cascade flies (pos_loop_for) — a different shape
	// would centre the input on a reference the teacher is not tracking. (Its channel
	// requirement — translation with xy_offset > 0 — is the horizontal-features
	// check above: the option needs obs_pos_err_xy.)
	if let Some(shape) = controller.tilt_ref_err_shape()
	{
		let want = [cfg.af_gravity, cfg.teacher_omega(), cfg.pos_zeta, cfg.pos_max_tilt_rad];   // CTRL-152: the TEACHER's ω
		if shape != want
		{
			return Err(format!(
				"obs_tilt_ref_err: the student's tilt-reference law {shape:?} [b_xy, omega_n, zeta, max_tilt] is 				 not the training config's position loop {want:?} [af_gravity, teacher ω (teacher_pos_omega or pos_omega), pos_zeta, 				 pos_max_tilt_rad] — build it from the same values"
			));
		}
	}
	if cfg.teacher_hover_mode > TEACHER_HOVER_DERIVED
	{
		return Err(format!(
			"teacher_hover_mode = {} is not a mode (0 = legacy 0.5, 1 = derived nominal hover).",
			cfg.teacher_hover_mode
		));
	}
	// G4: the gate/checkpoint reward terms. A negative λ would REWARD error.
	for (name, v) in [("lambda_alt", cfg.lambda_alt), ("lambda_pos", cfg.lambda_pos)]
	{
		if !v.is_finite() || v < 0.0
		{
			return Err(format!("{name} = {v} must be finite and >= 0."));
		}
	}
	validate_write_rule(controller, cfg)?;
	if cfg.dagger_label_estimate
	{
		if !controller.obs_att_estimator()
		{
			return Err("dagger_label_estimate (--dagger-label-attitude estimate) builds the label from the \
			            student's Mahony estimate — the controller has no attitude estimator \
			            (obs_att_estimator off), so there is no estimate to build it from"
				.into());
		}
		if cfg.expert_drives
		{
			return Err("dagger_label_estimate refuses expert_drives: there the teacher FLIES its label, so \
			            the estimate would change the flown trajectory, not only the label"
				.into());
		}
	}
	Ok(())
}

/// CTRL-46 item 1: the vote writer's refusals — run before the first episode.
///   * the mode must resolve to `WriteRule::Vote` (ram_core resolve_controller: the
///     QUAD family is refused);
///   * the state-splitting trainer has its own planted-cell writer (not ported);
///   * protect_learned guards a cell by its CURRENT value, which a frozen-memory
///     round never changes — meaningless under a tally, refused;
///   * write_priority_err only reorders the walk, and the tally is order-free.
fn validate_write_rule(controller: &WnnController, cfg: &RewardGatedConfigPacked) -> Result<(), String>
{
	let Some(share) = cfg.write_vote_share()?
	else
	{
		return Ok(());
	};
	ram_core::cell_mode::WriteRule::resolve_controller(controller.memory_mode_u8(), Some(share))?;
	if std::env::var("WNN_STATE_SPLIT").map(|s| s == "1").unwrap_or(false) && controller.gpu_dims().2 > 0
	{
		return Err("write rule 'vote' is not ported to the state-splitting trainer (WNN_STATE_SPLIT=1)".into());
	}
	if cfg.protect_learned
	{
		return Err("write rule 'vote' refuses protect_learned (a tally has no 'learned' cell to protect)".into());
	}
	if cfg.write_priority_err
	{
		return Err("write rule 'vote' refuses write_priority_err (L4 orders the walk; the tally is order-free)".into());
	}
	Ok(())
}

/// WNN_IMIT_DIAG: one line per DAgger round — mean |decoded − label| (decode
/// units, per motor), mean |label − neutral|, the student's saturated-command
/// fraction and mean episode length. The student's decode is recovered from the
/// recorded command and its (rebased) baseline: delta = pwm − raw_base, decode =
/// neutral + delta·(1 − n)/dmax (gamma 1, n = 0.5 BINARY).
fn imitation_diag_line(controller: &WnnController, cfg: &RewardGatedConfigPacked, it: usize, tilt_rad: f64, trajs: &[TrajectoryRs])
{
	// Under expert_drives (and explore_eps) student_pwms holds the APPLIED action,
	// not the student's own command, so the decode below would be the teacher's
	// re-derived through the student's baseline — a wrong number, not a noisy one.
	// imitation_probe measures BC imitation properly (06/11/2026).
	if cfg.expert_drives || cfg.explore_eps > 0.0
	{
		eprintln!("[imit] round={it} skipped: expert_drives/explore_eps replace the student's command in student_pwms (use WNN_IMIT_PROBE)");
		return;
	}
	// ABI 38: a cascade student's recorded command is the INNER loop's motor pwm,
	// not its decode — the per-motor reconstruction below has no meaning there.
	if controller.ctbr_ref().is_some()
	{
		eprintln!("[imit] round={it} skipped: CTBR — student_pwms are inner-loop motor commands, not the bank decode");
		return;
	}
	let (_dc, dmax, _leak, _g) = controller.delta_params();
	let n = controller.neutral_f32();
	let (mut se, mut sl, mut sat, mut cnt, mut steps) = (0.0f64, 0.0f64, 0usize, 0usize, 0usize);
	let mut se_early = (0.0f64, 0usize);
	for t in trajs
	{
		steps += t.steps;
		let anchor = if cfg.translation { t.vert_obs.first().map(|v| v[0]).unwrap_or(0.5) } else { 0.5 };
		for k in 0..t.steps.min(t.label_base.len())
		{
			for m in 0..4
			{
				let raw_base = if cfg.translation && cfg.teacher_hover_mode == TEACHER_HOVER_DERIVED { anchor + (t.label_base[k][m] - n) } else { t.label_base[k][m] };
				let delta = t.student_pwms[k][m] - raw_base;
				let dec = n + delta * (1.0 - n) / dmax;
				let lab = t.pid_pwms[k][m].clamp(0.0, 1.0);
				let e = (dec - lab).abs() as f64;
				se += e;
				if k < 200
				{
					se_early.0 += e;
					se_early.1 += 1;
				}
				sl += (lab - n).abs() as f64;
				if t.student_pwms[k][m] <= 0.0 || t.student_pwms[k][m] >= 1.0
				{
					sat += 1;
				}
				cnt += 1;
			}
		}
	}
	if let Some(t) = trajs.first()
	{
		let k = 500.min(t.steps.saturating_sub(1));
		if k < t.label_base.len()
		{
			eprintln!("[imit-row] round={it} k={k} anchor={:?} label={:?} pwm={:?} base={:?}",
				t.vert_obs.first().map(|v| v[0]), t.pid_pwms[k], t.student_pwms[k], t.label_base[k]);
		}
	}
	let c = cnt.max(1) as f64;
	eprintln!(
		"[imit] round={it} tilt={:.1}° |dec-label| {:.4} (first 200 steps {:.4}) |label-n| {:.4} sat {:.3} mean_steps {:.0}",
		tilt_rad.to_degrees(), se / c, se_early.0 / se_early.1.max(1) as f64, sl / c, sat as f64 / c,
		steps as f64 / trajs.len().max(1) as f64
	);
}


/// Reward-gated DAGGER-style training in place. ONE Python↔Rust crossing per
/// genome. Mirrors `reward_gated_train` in reward_gated.py.
///
/// Algorithmically equivalent to the Python reference; RNG values differ
/// bit-for-bit from numpy's PCG64 but produce statistically equivalent
/// initial-condition distributions (validated by integration test, not parity).
pub fn dagger_train_inplace_rs(
	controller: &mut WnnController,
	cfg: &RewardGatedConfigPacked,
	target: [f32; 3],
	seed: u64,
) -> TrainStats
{
	dagger_train_inplace_with(controller, cfg, target, seed, crate::bptt_plan::gpu_bptt_requested())
}

/// `dagger_train_inplace_rs` with the sn>0 trainer chosen explicitly (`gpu_bptt`):
/// the whole-trainer parity test runs both without touching the process env.
pub(crate) fn dagger_train_inplace_with(
	controller: &mut WnnController,
	cfg: &RewardGatedConfigPacked,
	target: [f32; 3],
	seed: u64,
	gpu_bptt: bool,
) -> TrainStats
{
	// SCOPE C STAGE 1 (13/08/2026) — the trainer DOES roll out with vertical (and,
	// armed, horizontal) dynamics, so the features are live here. What must still
	// be refused is the MISMATCH (see validate_train_regime). Keep it a panic, not a
	// silent skip.
	if let Err(e) = validate_train_regime(controller, cfg)
	{
		panic!("dagger_train: {e}");
	}
	let mut rng = SmallRng::seed_from_u64(seed);
	let af = AirframeRs::from_cfg(cfg);
	let mut teachers = TeacherBank::new(af);
	let mut sim = sim_default(cfg);
	// ABI 35: the student's d̂ observer subtracts the plant's LAGGED actuator — same T as the plant.
	controller.set_observer_actuator_core(sim.actuator());

	let mut stats = TrainStats::default();
	let mut history_scores: Vec<f64> = Vec::new();
	let mut best_fit = f64::NEG_INFINITY;
	let mut best_snapshot: Option<(Vec<(usize, u64, u8)>, Vec<(usize, u64, u8)>)> = None;
	// State-splitting trainer (Phase 6 Rust port). When ON, the per-traj BPTT step
	// is replaced by split_train_loop on the gated batch; matches reward_gated.py.
	// Single-layer fast path (sn=0, 19/07/2026): nothing to split into AND
	// split_train_loop owns the output retrain — forcing the non-split path here
	// keeps gated episodes trained (direct output writes) instead of no-oping.
	let use_split = std::env::var("WNN_STATE_SPLIT")
		.map(|s| s == "1")
		.unwrap_or(false)
		&& controller.gpu_dims().2 > 0;
	// Task 3: offload the split loop to Metal (only meaningful WITH state-split).
	// Contention-negative while the IDS worker owns the GPU — opt-in, run when free.
	// CTRL-40 (ABI 43): the motor d̂ observer and the CTRL-38 cascade blocks run here
	// too — the Metal train/record kernels re-apply the RECORDED values
	// (TrainBatch.dhat_rec / cas_rec), the CPU split's replay_obs twin. (Until ABI 42
	// both forced the CPU split: DOB Fix A / CTRL-38.)
	// SCOPE C STAGE 1 (13/08/2026) used to refuse the vertical channel here
	// because the train/record kernels replayed it as zeros — and called the CPU
	// replay safe, which had the SAME bug (stale vert_obs). Both are fixed
	// (11/09/2026): the trajectory records the per-step observation and every
	// replay — CPU BPTT, CPU split, Metal train/record — re-applies it. No
	// refusal, no silent fallback: a mismatch fails LOUDLY in the guard.
	let use_gpu_split = use_split
		&& std::env::var("WNN_CONTROLLER_GPU_TRAIN")
			.map(|s| s == "1")
			.unwrap_or(false);

	// The GPU walk does not port the L4 magnitude-priority commit: an L4 run walks on
	// the CPU (loud, once) instead of silently dropping write_priority_err.
	if gpu_bptt && cfg.write_priority_err && !GPU_BPTT_FALLBACK_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
	{
		eprintln!("[controller] ⚠️ GPU bptt walk does not port write_priority_err (L4) — walking on the CPU");
	}
	let use_gpu_bptt = gpu_bptt && !cfg.write_priority_err && controller.gpu_dims().2 > 0;
	// CTRL-46: None ⇒ the mode's own writer (LastWrite / Nudge), bit-identical.
	let vote = cfg.write_vote_share().unwrap_or_else(|e| panic!("dagger_train: {e}"));
	for it in 0..cfg.num_rounds
	{
		let tilt_rad = cfg.round_tilt_rad(it);

		// 1. Roll out N episodes, record trajectories.
		let mut trajs: Vec<TrajectoryRs> = Vec::with_capacity(cfg.episodes_per_round);
		for ep in 0..cfg.episodes_per_round
		{
			let teacher = teachers.get_mut(cfg.teacher_id_for(it, ep));
			let t = rollout_and_label_rs(
				controller, teacher, &mut sim, cfg, tilt_rad, &mut rng, target,
			);
			trajs.push(t);
		}
		let round_scores: Vec<f64> = trajs.iter().map(|t| t.cumulative_reward).collect();
		let mean_ep_reward = round_scores.iter().sum::<f64>() / round_scores.len().max(1) as f64;
		// DIAGNOSTIC (WNN_IMIT_DIAG=1, 06/11/2026 lag hunt): how well the student's
		// emitted decode matches the label it is trained toward, along its OWN
		// trajectories. Read-only; never set in production.
		if std::env::var("WNN_IMIT_DIAG").is_ok()
		{
			imitation_diag_line(controller, cfg, it, tilt_rad, &trajs);
		}

		// 2. Gate + 3. train on survivors.
		let mut n_trained = 0_usize;
		let mut cells_written = 0_usize;
		if use_split
		{
			// State-splitting trainer: hand the WHOLE gated batch to split_train_loop
			// (conflicts must be found ACROSS episodes), which builds state +
			// retrains output in place and reports GA-handshake pressure.
			let gated: Vec<&TrajectoryRs> = trajs
				.iter()
				.filter(|t| {
					!t.teacher_infeasible
						&& episode_passes_gate_rs(t.cumulative_reward, &round_scores, &history_scores, cfg)
				})
				.collect();
			if !gated.is_empty()
			{
				// GPU offload (Task 3): run the whole split loop on Metal when
				// WNN_CONTROLLER_GPU_TRAIN=1. On any Metal error try_gpu_split returns
				// None and we fall through to the CPU split — training never silently
				// no-ops. The GPU path skips the CPU wish-analysis, so saturation /
				// wish_bits stay 0 / empty (cells are parity-identical; warned once).
				let mut trained_on_gpu = false;
				if use_gpu_split
				{
					if let Some(planted) = try_gpu_split(controller, &gated, cfg, target)
					{
						cells_written = planted;
						n_trained = gated.len();
						stats.train_steps += gated.iter().map(|t| t.steps).sum::<usize>();
						trained_on_gpu = true;
					}
				}
				if !trained_on_gpu
				{
					// NOTE: these four clones (~2.5 MB total) stay. split_train_loop is a
					// #[pyo3] method taking owned Vecs, so borrowing here would need either
					// a generic over AsRef or a parallel _rs entry point — new surface for
					// ~25 MB across the fan-out, against the ~3.3 GB the fold-chain and
					// batch-size fixes already removed. Revisit if the pymethod ever loses
					// its Python callers.
					let g: Vec<Vec<[f32; 3]>> = gated.iter().map(|t| t.gyros.clone()).collect();
					let a: Vec<Vec<[f32; 3]>> = gated.iter().map(|t| t.accels.clone()).collect();
					let tg: Vec<Vec<[f32; 3]>> = gated.iter().map(|t| t.targets.clone()).collect();
					let pp: Vec<Vec<[f32; 4]>> = gated.iter().map(|t| t.pid_pwms.clone()).collect();
					// Yaw-anchor: per-episode initial yaw parallel to the gated batch, so
					// split_record/split_retrain_output re-seed yaw to match score-time.
					let iy: Vec<f32> = gated.iter().map(|t| t.init_yaw).collect();
					// Stale-altitude-features fix: per-episode observation streams.
					let ro: Vec<ReplayObs> = gated
						.iter()
						.map(|t| ReplayObs {
							vert: t.vert_obs.clone(),
							horiz: t.horiz_obs.clone(),
							pwm_dev: t.pwm_dev.clone(),
							att_up: t.att_up.clone(),
							cascade: t.cascade_obs.clone(),
							dhat: t.dhat_obs.clone(),
							att_bias: t.att_bias.clone(),
							yaw_heading: t.yaw_heading.clone(),
							rate_err: t.rate_err.clone(),
							ref_obs: t.ref_obs.clone(),
							sp_prev: t.sp_prev.clone(),
						})
						.collect();
					let (_r, _cf, planted, _pr, saturation, wishes) = controller.split_train_loop(
						g,
						a,
						tg,
						pp,
						cfg.split_tau,
						cfg.split_clean_gain,
						cfg.split_accum_corr,
						cfg.split_max_rounds,
						cfg.split_k_start,
						cfg.split_coarse_target,
						cfg.split_selective_output,
						iy,
						ro,
					);
					cells_written = planted;
					n_trained = gated.len();
					stats.train_steps += gated.iter().map(|t| t.steps).sum::<usize>();
					stats.split_saturation += saturation;
					for w in wishes
					{
						if !stats.split_wish_bits.contains(&w)
						{
							stats.split_wish_bits.push(w);
						}
					}
				}
			}
		}
		else
		{
			// CTRL-46: under the vote rule the round's walks record into a tally that is
			// committed once below (validated in validate_train_regime).
			if let Some(share) = vote
			{
				controller.vote_begin_round(share).unwrap_or_else(|e| panic!("dagger_train: {e}"));
			}
			// ABI 35: sn>0 rounds can walk on the GPU (opt-in; bit-identical).
			if use_gpu_bptt
			{
				let gated: Vec<&TrajectoryRs> = trajs
					.iter()
					.filter(|t| {
						!t.teacher_infeasible
							&& episode_passes_gate_rs(t.cumulative_reward, &round_scores, &history_scores, cfg)
					})
					.collect();
				cells_written += train_round_gpu(controller, &gated, cfg);
				n_trained += gated.len();
				stats.train_steps += gated.iter().map(|t| t.steps).sum::<usize>();
			}
			else
			{
				for traj in &trajs
				{
					if !traj.teacher_infeasible
						&& episode_passes_gate_rs(traj.cumulative_reward, &round_scores, &history_scores, cfg)
					{
						let (sw, ow) = train_on_trajectory_rs(controller, traj, cfg);
						cells_written += sw + ow;
						n_trained += 1;
						stats.train_steps += traj.steps;
					}
				}
			}
			if vote.is_some()
			{
				let (sc, oc) = controller.vote_commit_round();
				cells_written += sc + oc;
			}
		}
		history_scores.extend_from_slice(&round_scores);

		// 4. Closed-loop eval (student drives, fresh recurrent state per episode).
		// Pull num_motors / levels_per_motor from the controller itself so the
		// eval helper can call monotonicity_violations on the output cells.
		let n_motors = controller.num_motors();
		let lvls = controller.levels_per_motor();
		let (fit, mean_err_rad, stable_rate, mean_jerk, mean_mono) = eval_closed_loop_rs(
			controller,
			&mut sim,
			cfg,
			&mut rng,
			target,
			cfg.full_tilt_deg.to_radians(),
			n_motors,
			lvls,
		);
		stats.iter_fitness.push(fit);
		stats.iter_mean_err_deg.push(mean_err_rad.to_degrees());
		stats.iter_stable_rate.push(stable_rate);
		stats.iter_tilt_deg.push(tilt_rad.to_degrees());
		stats.iter_n_trained.push(n_trained);
		stats.iter_cells_written.push(cells_written);
		stats.iter_mean_episode_reward.push(mean_ep_reward);
		stats.iter_motor_jerk_mean.push(mean_jerk);
		stats.iter_mono_violations.push(mean_mono);

		// Best-checkpoint snapshot.
		if cfg.keep_best_checkpoint && fit > best_fit
		{
			best_fit = fit;
			best_snapshot = Some(controller.export_cells());
		}
	}

	// Restore best checkpoint.
	if let Some((s_cells, o_cells)) = best_snapshot
	{
		controller.restore_cells(s_cells, o_cells);
	}

	stats
}

// ----- PyO3 entry points ---------------------------------------------------

/// Python-callable: train `controller` in place via reward-gated DAGGER.
/// Returns TrainStats. The ONE Python↔Rust crossing per genome.
#[pyfunction]
#[pyo3(signature = (controller, cfg, target_rpy = [0.0, 0.0, 0.0], seed = 0))]
pub fn dagger_train_inplace(
	controller: &mut WnnController,
	cfg: RewardGatedConfigPacked,
	target_rpy: [f32; 3],
	seed: u64,
) -> TrainStats
{
	dagger_train_inplace_rs(controller, &cfg, target_rpy, seed)
}

/// B.5 — Batched dagger training across N genomes using Rayon par_iter.
///
/// Bypasses Python's ThreadPool entirely: one Python↔Rust crossing for the
/// whole batch, Rayon parallelizes across (genome, seed) tasks inside Rust.
/// Each thread builds its OWN WnnController + sim + pid (no shared mutable
/// state) so this is safe regardless of WnnController's Send/Sync story.
///
/// **29/05/2026 (B.5-var):** The three architecture dims that vary across
/// GA dimensions — `state_neurons`, `state_bits_per_neuron`, and
/// `output_bits_per_neuron` — are now per-genome `Vec<usize>`. The fixed
/// dims (num_motors, levels_per_motor, bits_per_feature, input_window_k)
/// remain scalar because they're locked at the run level. This drops the
/// shape-grouping requirement entirely: Neurons GA, Bits GA, and mixed
/// populations all get the full Rayon-across-genomes win in a single call.
/// On variable-shape Stage-1 pop-build (210 candidates × varying
/// state_neurons), this jumps the pre-existing 2× e2e win toward the
/// uniform-shape 5.59× we measured for Memory GA — finally extracting the
/// real parallelism that the prior "shape-group per call" path threw away.
///
/// Returns Vec<(controller, stats)> in genome-order.
#[pyfunction]
#[pyo3(signature = (
	num_motors, bits_per_feature, input_window_k,
	levels_per_motor_per_genome,
	state_neurons_per_genome, state_bits_per_neuron_per_genome,
	output_bits_per_neuron_per_genome,
	thresholds, delta_control, delta_max, delta_leak, delta_gamma,
	obs_tilt_p, obs_tilt_i, obs_peraxis_p, obs_peraxis_i, obs_peraxis_yaw, obs_pwm,
	obs_yaw_err, obs_yaw_err_i, integral_leak, integral_scale, dt,
	decouple_outputs,
	state_connections_per_genome, output_connections_per_genome,
	init_cells_per_genome,
	cfg, target_rpy, fold_seeds,
	action_repeat = 1,
	memory_mode = 2,
	output_decode = None,
	dhat_b = None,
	dhat_l_gain = 0.05,
	dhat_ff = false,
	dhat_ff_clamp = 0.30,
	// SCOPE C STAGE 1 (13/08/2026): the vertical FEATURE toggles. They must
	// reach the trainer's own WnnController construction or it builds a
	// 15-feature controller for an 18-feature threshold ladder and the batched
	// path silently falls back to Python — which the 13/08 boundary smoke caught.
	obs_collective_cmd = false,
	obs_alt_err = false,
	obs_vz = false,
	// SCOPE C STAGE 2 (14/08/2026): the horizontal FEATURE toggles, for exactly
	// the same reason as the vertical three above. Chunk C added them to the
	// Python caller (dagger.py) and to WnnController::new, but not here — so
	// every process started after that commit hit an unexpected-keyword TypeError,
	// which evaluator.py catches and degrades to the per-genome Python trainer.
	// A run then trains on a different code path with no failure, only a warning.
	obs_pos_err_xy = false,
	obs_vel_xy = false,
	// ARM D (14/08/2026): run-level scalar like the obs toggles above, and the
	// SAME three-place invariant — pyo3 signature + fn param + ::new forward.
	output_full_window = false,
	frame_stride = 1,
	delta_label_scale = 1.0,
	dagger_label_delta = false,
	// TARGET-LEVELS (16/08/2026): same three-place invariant as the toggles
	// above — pyo3 default + fn param + the set_target_levels_core call after
	// construction. 0 = legacy.
	target_levels = 0,
	// ABI 32: the WNN's attitude features from the Mahony estimate — the SAME
	// three-place invariant (pyo3 default + fn param + ::new forward). The
	// estimator does not change the feature LAYOUT, only its values, which is
	// exactly why a missing forward here would be silent.
	obs_att_estimator = false,
	// ABI 38 (CTRL-27): the cascade contract — the SAME three-place invariant.
	// A missing forward would train a motor-level controller on CTBR labels.
	ctbr = None,
	// CTRL-46 (ABI 46): the Mahony-bias predictor block — the SAME three-place invariant
	// (it CHANGES the layout: +2 features at the tail, after the cascade blocks).
	obs_att_bias_pred = false,
	// ARM 3 (12/11/2026): the yaw-integral leak — same three-place invariant (the
	// controller the batch builds must integrate yaw like the one that flies).
	// None ⇒ integral_leak, bit-identical.
	yaw_integral_leak = None,
	// L1 of block 10 (ABI 51): the tilt-reference, bias-corrected roll/pitch error
	// — same three-place invariant (it changes the VALUE of two inputs, not the
	// layout, so a missing forward would be silent). Some((gravity, pos_omega_n,
	// pos_zeta, pos_max_tilt_rad)); None ⇒ off, bit-identical.
	obs_tilt_ref_err = None,
	obs_yaw_trim_err = false,
	obs_yaw_trim_err_p = false,
	// Lever 1 (ABI 55): the anchored yaw heading from the student's own Mahony quaternion
	// — same invariant: it changes the VALUE of the yaw inputs, not the layout. false ⇒ off.
	obs_yaw_from_att_est = false,
	// ABI 57 (--delta-max-yaw): the yaw bank's own delta_max; None ⇒ delta_max. Changes the
	// yaw bank's label encoding (delta_label_target) and decode, not the layout.
	delta_max_yaw = None,
	// ABI 58 (--yaw-trim-ff): the yaw-rate feed-forward; the recorder stores bank 3's label as
	// sp_T − cT·cresid_z (the remainder the bank must learn). false ⇒ off.
	yaw_trim_ff = false,
	// ABI 63 (--delta-leak-yaw): the yaw bank's own output leak; None ⇒ delta_leak. Changes
	// the yaw bank's decode AND its label baseline (leaked_baseline), not the layout.
	delta_leak_yaw = None,
	// CTRL-80 (ABI 64, --obs-yaw-lead): τ of the yaw LEAD input (yaw_lead.rs) — one feature
	// after the yaw-anchor pair; the trainer's controllers must carry the SAME layout as the
	// ladder they are handed. None ⇒ off.
	obs_yaw_lead = None,
	// CTRL-101 (ABI 78): the tracking-reference rows — same invariant (they CHANGE the layout:
	// +2 / +4 features at the very tail). false ⇒ off.
	obs_vel_err_xy = false,
	obs_acc_ref_xy = false,
	obs_pos_err_xy_i = None,
	obs_outer_twins = Vec::new(),
	obs_thrust_err = false,
))]
#[allow(clippy::too_many_arguments)]
pub fn dagger_train_batch_inplace(
	py: Python<'_>,
	// Run-level (scalar) — fixed at the ControllerSpec level for the whole GA.
	num_motors: usize,
	bits_per_feature: usize,
	input_window_k: usize,
	// Per-genome (variable) — Neurons GA varies output_neurons, which derives
	// levels_per_motor = output_neurons // num_motors in `spec_from_arch`.
	// So this is per-genome too, not scalar.
	levels_per_motor_per_genome: Vec<usize>,
	state_neurons_per_genome: Vec<usize>,
	state_bits_per_neuron_per_genome: Vec<usize>,
	output_bits_per_neuron_per_genome: Vec<usize>,
	// Shared (scalar) — same across genomes in a single batch.
	thresholds: Vec<f32>,
	delta_control: bool,
	delta_max: f32,
	delta_leak: f32,
	delta_gamma: f32,
	// H2 observation-feature config (run-level scalar — fixed for the GA).
	obs_tilt_p: bool,
	obs_tilt_i: bool,
	obs_peraxis_p: bool,
	obs_peraxis_i: bool,
	obs_peraxis_yaw: bool,
	obs_pwm: bool,
	obs_yaw_err: bool,
	obs_yaw_err_i: bool,
	integral_leak: f32,
	integral_scale: f32,
	dt: f32,
	decouple_outputs: bool,
	// Per-genome (variable).
	state_connections_per_genome: Vec<Vec<i64>>,
	output_connections_per_genome: Vec<Vec<i64>>,
	// Stage B (ABI 20): warm-start cells arrive as GenomeCells HANDLES, not
	// Vec<Vec<triple>>. The old form made Python build one 3-int tuple per cell
	// per genome per generation (5-13.6M cells/genome measured 21/07/2026);
	// a handle is borrowed and its columns memcpy'd while the GIL is held.
	// A genome without cells passes an EMPTY GenomeCells (== no init writes).
	init_cells_per_genome: Vec<Py<crate::genome_cells::GenomeCells>>,
	cfg: RewardGatedConfigPacked,
	target_rpy: [f32; 3],
	// K-fold seeds PER GENOME, in fold order. The controller-side folds are random
	// episode-pool seeds over an effectively infinite IID stream, so they ACCUMULATE:
	// fold k+1 continues the SAME memory fold k left behind (CLAUDE.md "K-fold: always
	// 5, accumulate for controllers"). Keeping the whole chain here means the cells
	// never leave Rust — the old caller exported them to Python triples between folds
	// (~95 B/cell × N genomes ≈ 2.4 GB at pop=50), rebuilt a controller, and re-wrote
	// them. `reset()` clears every runtime field per episode, so continuing in place is
	// bit-identical to that export→rebuild round-trip. A single-element inner vec
	// reproduces the pre-ABI-15 one-fold-per-call behaviour exactly.
	fold_seeds: Vec<Vec<u64>>,
	// Action-repeat N (arm R): decide every Nth physical step, hold in between.
	// Run-level scalar like the obs config; 1 = today's behavior.
	action_repeat: usize,
	// Memory mode (ABI 12; run-level scalar): TERNARY=0 / QUAD=1,2 / BINARY=3.
	memory_mode: u8,
	output_decode: Option<u8>,
	// L1: d̂ observer plant constant + gain, forwarded to every trained controller.
	dhat_b: Option<[f64; 3]>,
	dhat_l_gain: f32,
	dhat_ff: bool,
	dhat_ff_clamp: f32,
	obs_collective_cmd: bool,
	obs_alt_err: bool,
	obs_vz: bool,
	// Scope C stage 2 horizontal channel (both false ⇒ stage-1 layout).
	obs_pos_err_xy: bool,
	obs_vel_xy: bool,
	output_full_window: bool,
	frame_stride: usize,
	delta_label_scale: f32,
	dagger_label_delta: bool,
	target_levels: usize,
	obs_att_estimator: bool,
	ctbr: Option<crate::ctbr::CtbrSpec>,
	obs_att_bias_pred: bool,
	yaw_integral_leak: Option<f32>,
	obs_tilt_ref_err: Option<(f32, f32, f32, f32)>,
	obs_yaw_trim_err: bool,
	obs_yaw_trim_err_p: bool,
	obs_yaw_from_att_est: bool,
	delta_max_yaw: Option<f32>,
	yaw_trim_ff: bool,
	delta_leak_yaw: Option<f32>,
	obs_yaw_lead: Option<f32>,
	obs_vel_err_xy: bool,
	obs_acc_ref_xy: bool,
	// CTRL-131/132 (ABI 86): the extra tail rows (tail_extra.rs); None / empty ⇒ off.
	obs_pos_err_xy_i: Option<f32>,
	obs_outer_twins: Vec<u32>,
	// CTRL-144 arm B (ABI 88): the fz_err row, LAST in the extra block; false ⇒ off. The
	// recorder reads the features compute_features builds, so the records carry it as-is.
	obs_thrust_err: bool,
) -> PyResult<Vec<(Py<WnnController>, TrainStats)>>
{
	use rayon::prelude::*;
	let n = state_connections_per_genome.len();
	for (name, len) in [
		(
			"output_connections_per_genome",
			output_connections_per_genome.len(),
		),
		("init_cells_per_genome", init_cells_per_genome.len()),
		("fold_seeds", fold_seeds.len()),
		(
			"levels_per_motor_per_genome",
			levels_per_motor_per_genome.len(),
		),
		("state_neurons_per_genome", state_neurons_per_genome.len()),
		(
			"state_bits_per_neuron_per_genome",
			state_bits_per_neuron_per_genome.len(),
		),
		(
			"output_bits_per_neuron_per_genome",
			output_bits_per_neuron_per_genome.len(),
		),
	]
	{
		if len != n
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"All per-genome vectors must have length {n}, got {len} for {name}"
			)));
		}
	}
	if let Some(i) = fold_seeds.iter().position(|f| f.is_empty())
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"fold_seeds[{i}] is empty — every genome needs at least one fold seed"
		)));
	}

	// Snapshot the handle columns while the GIL is held (pure memcpy); the
	// rayon loop below reads them GIL-free.
	let inits: Vec<crate::genome_cells::GenomeCells> = init_cells_per_genome
		.iter()
		.map(|h| h.borrow(py).clone())
		.collect();

	// Drop the GIL during the heavy Rust work; Rayon does the real parallelism.
	// Each task returns Result<(controller, stats)>; we propagate the first
	// error after collecting. Construction failures (bad connection lengths)
	// would have been caught upstream — they're rare in the batch path.
	let progress = BatchProgress::start("dagger-batch", n);
	let results: Result<Vec<(WnnController, TrainStats)>, pyo3::PyErr> = py.allow_threads(|| {
		(0..n)
			.into_par_iter()
			.map(|i| {
				let sc = state_connections_per_genome[i].clone();
				let oc = output_connections_per_genome[i].clone();
				let mut controller = WnnController::new(
					num_motors,
					levels_per_motor_per_genome[i],
					bits_per_feature,
					input_window_k,
					state_neurons_per_genome[i],
					state_bits_per_neuron_per_genome[i],
					output_bits_per_neuron_per_genome[i],
					thresholds.clone(),
					sc,
					oc,
					delta_control,
					delta_max,
					delta_leak,
					delta_gamma,
					obs_tilt_p,
					obs_tilt_i,
					obs_peraxis_p,
					obs_peraxis_i,
					obs_peraxis_yaw,
					obs_pwm,
					obs_yaw_err,
					obs_yaw_err_i,
					integral_leak,
					integral_scale,
					dt,
					decouple_outputs,
					action_repeat,
					memory_mode,
					output_decode,
					dhat_b,
					dhat_l_gain,
					dhat_ff,
					dhat_ff_clamp,
					obs_collective_cmd,
					obs_alt_err,
					obs_vz,
					// STAGE 2 (14/08/2026): plumbed. The controller the batch trainer
					// builds must carry the SAME feature layout as the thresholds it is
					// handed, or it is not the controller that flies.
					obs_pos_err_xy,
					obs_vel_xy,
					output_full_window,
					frame_stride,
					delta_label_scale,
					dagger_label_delta,
					obs_att_estimator,
					2.0, // est_kp — the rivals' Mahony default (TeacherFeed / est_kp)
					0.1, // est_ki
					ctbr.clone(),
					obs_att_bias_pred, yaw_integral_leak, obs_tilt_ref_err, obs_yaw_trim_err, obs_yaw_trim_err_p, obs_yaw_from_att_est, delta_max_yaw, yaw_trim_ff, delta_leak_yaw, obs_yaw_lead, obs_vel_err_xy, obs_acc_ref_xy,
					obs_pos_err_xy_i, obs_outer_twins.clone(), obs_thrust_err,
				)?;
				controller
					.set_target_levels_core(target_levels)
					.map_err(pyo3::exceptions::PyValueError::new_err)?;
				let ic = &inits[i];
				for j in 0..ic.sn.len()
				{
					let _ =
						controller.write_state_cell_internal(ic.sn.get(j) as usize, ic.sa.get(j), ic.sv[j]);
				}
				for j in 0..ic.on_.len()
				{
					let _ =
						controller.write_output_cell_internal(ic.on_.get(j) as usize, ic.oa.get(j), ic.ov[j]);
				}
				// ACCUMULATE across folds into ONE controller: each fold trains the same
				// memory further, so writes compound (QUAD nudging settles same-address
				// disagreement by vote tally). The caller keeps the LAST fold's stats,
				// which is what the pre-ABI-15 Python fold loop reported.
				// DIAGNOSTIC (06/11/2026, CTRL-5 lag): WNN_IMIT_PROBE=1 runs the
				// imitation-vs-closed-loop probe on THIS batch's genome 0 — the exact
				// recipe controller + packed config — before training. Never set in
				// production; read-only on `controller` (the probe trains clones).
				if i == 0 && std::env::var("WNN_IMIT_PROBE").is_ok()
				{
					crate::imitation_probe::run(&controller, &cfg, target_rpy, &fold_seeds[i]);
				}
				let mut stats = TrainStats::default();
				for &seed_k in &fold_seeds[i]
				{
					stats = dagger_train_inplace_rs(&mut controller, &cfg, target_rpy, seed_k);
				}
				progress.tick();
				Ok((controller, stats))
			})
			.collect()
	});
	progress.finish("dagger-batch", n);

	let results = results?;
	// Wrap each WnnController in a Py-owned handle (re-acquires GIL).
	results
		.into_iter()
		.map(|(c, s)| Ok((Py::new(py, c)?, s)))
		.collect()
}

// ============================================================================
// E4 committee scoring (02/07/2026) — K controllers vote (mean or median PWM
// per motor) in a closed loop. The per-step hot path lives HERE per the
// rust-first rule (the Python harness loop in scripts/e4_best_of_k.py was
// ~24M interpreter-dispatched steps at 10k-step probes). ICs are pre-drawn in
// PYTHON with the numpy rng chain of dagger.eval_closed_loop_reset, so the
// fresh-seed protocol numbers reproduce exactly (numpy PCG64 is not
// reimplemented in Rust — parity by injection, the dagger_train convention).
// Loop shape mirrors eval_closed_loop_rs above (the certified single-
// controller match of run_episode): is_unstable at top, read_imu, step,
// sim.step, post-step attitude_error; stable = !diverged && mean_err <= 5 deg.
// reset(init_yaw) is passed the episode's true yaw — unanchored members
// ignore it (legacy 0.0 seed), anchored members get deploy semantics.
// ============================================================================

/// Returns (stable_rate, mean_err_deg, steady_err_deg). steady = mean error
/// over the last 20% of PLANNED steps (training.py steady_window_frac),
/// averaged over episodes that reached the tail window.
#[pyfunction]
#[pyo3(signature = (controllers, init_qs, init_omegas, steps, median = false, stable_deg = 5.0,
	dist_enabled = false, dist_tau_bias = [0.0, 0.0, 0.0],
	dist_gust_sigma = 0.0, dist_gust_tau_c = 0.1,
	dist_motor_asym = [1.0, 1.0, 1.0, 1.0],
	dist_gyro_sigma = 0.0, dist_gyro_bias_walk = 0.0, dist_accel_sigma = 0.0,
	dist_seed = 0,
	dist_dropout_prob = 0.0, dist_dropout_len_steps = 0,
	dist_obs_delay_steps = 0, dist_torque_scale_jitter = 0.0,
	af_arm_length = 0.075, af_k_thrust = 2.4, af_k_drag = 0.05,
	af_inertia = [0.0023, 0.0023, 0.0046], af_gravity = 9.81, af_dt = 0.001,
	motor_lag_s = 0.0))]
#[allow(clippy::too_many_arguments)]
pub fn eval_ensemble_closed_loop(
	py: Python<'_>,
	controllers: Vec<Py<WnnController>>,
	init_qs: Vec<f32>,     // 4 floats per episode (w, x, y, z)
	init_omegas: Vec<f32>, // 3 floats per episode
	steps: usize,
	median: bool,
	stable_deg: f64,
	// W2 disturbances — defaults = disabled = pre-W2 behavior. Per-episode
	// seeds derive from dist_seed via disturbance_episode_seed (the SAME
	// channel-15 hash the Metal rollout kernel uses), keyed on episode index.
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	// W2.4 D5/D6/D7 — 0-defaults = exactly-off (bit-identical legacy eval).
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	af_arm_length: f32,
	af_k_thrust: f32,
	af_k_drag: f32,
	af_inertia: [f32; 3],
	af_gravity: f32,
	af_dt: f32,
	// AXIS F: motor lag (2% settling time T, s); 0.0 = OFF, bit-identical.
	motor_lag_s: f32,
) -> PyResult<(f64, f64, f64)>
{
	if controllers.is_empty()
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"eval_ensemble_closed_loop: no controllers",
		));
	}
	if init_qs.len() % 4 != 0
		|| init_omegas.len() % 3 != 0
		|| init_qs.len() / 4 != init_omegas.len() / 3
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"eval_ensemble_closed_loop: init_qs (4/ep) and init_omegas (3/ep) episode counts differ",
		));
	}
	let num_episodes = init_qs.len() / 4;
	let k = controllers.len();
	let stable_thresh_rad = stable_deg.to_radians();
	let tail_start = ((steps as f64) * 0.80).ceil() as usize;
	// pid_fw / teacher_hover: None — this scorer evaluates WNN ensembles and never
	// builds a teacher.
	let af = AirframeRs {
		dt: af_dt,
		arm_length: af_arm_length,
		k_thrust: af_k_thrust,
		k_drag: af_k_drag,
		inertia: af_inertia,
		gravity: af_gravity,
		pid_fw: None,
		teacher_hover: None,
		motor_lag_s,
		// Attitude-only ensemble scorer: no translation ⇒ the ABI-32 plant is moot.
		plant: crate::plant_opts::PlantOpts::OFF,
	};
	let mut sim = af.sim();
	let target = [0.0_f32, 0.0, 0.0];

	let mut n_stable = 0_usize;
	let mut sum_mean_err = 0.0_f64;
	let mut sum_steady = 0.0_f64;
	let mut steady_eps = 0_usize;

	for ep in 0..num_episodes
	{
		let init_q = [
			init_qs[ep * 4],
			init_qs[ep * 4 + 1],
			init_qs[ep * 4 + 2],
			init_qs[ep * 4 + 3],
		];
		let init_omega = [
			init_omegas[ep * 3],
			init_omegas[ep * 3 + 1],
			init_omegas[ep * 3 + 2],
		];
		let iy = yaw_from_quat_rs(init_q);
		// QSR/PLN decode coin: same per-episode seed for every committee member
		// (common random numbers across members — fair, variance-reduced). Pure fn
		// of the seed; deterministic modes ignore it.
		let coin_seed = crate::controller::disturbance_episode_seed(dist_seed, ep as u64);
		for c in &controllers
		{
			let mut cb = c.borrow_mut(py);
			// ABI 35: the d̂ observer subtracts the plant's LAGGED actuator — same T.
			cb.set_observer_actuator_core(sim.actuator());
			cb.reset(iy);
			cb.seed_att_estimator(init_q); // ABI 32 (no-op when off)
			cb.set_decode_seed(coin_seed);
		}
		sim.reset(Some(init_q), Some(init_omega));
		// W2: per-episode weather (deterministic in (dist_seed, ep) — matches
		// the Metal kernel's derivation, so committee scores reproduce).
		if dist_enabled
		{
			let ep_seed = crate::controller::disturbance_episode_seed(dist_seed, ep as u64);
			sim.set_disturbance(
				dist_tau_bias,
				dist_gust_sigma,
				dist_gust_tau_c,
				dist_motor_asym,
				dist_gyro_sigma,
				dist_gyro_bias_walk,
				dist_accel_sigma,
				ep_seed,
				dist_dropout_prob,
				dist_dropout_len_steps,
				dist_obs_delay_steps,
				dist_torque_scale_jitter,
			);
		}

		let mut ep_sum_err = 0.0_f64;
		let mut tail_sum = 0.0_f64;
		let mut tail_cnt = 0_usize;
		let mut steps_done = 0_usize;
		let mut diverged = false;
		for t in 0..steps
		{
			if sim.is_unstable()
			{
				diverged = true;
				break;
			}
			let (gyro, accel) = sim.read_imu();
			// Collect each member's 4-motor command, aggregate per motor.
			let mut pwm = [0.0_f32; 4];
			if median
			{
				let mut per_motor: Vec<Vec<f32>> = vec![Vec::with_capacity(k); 4];
				for c in &controllers
				{
					let v = c.borrow_mut(py).step(gyro, accel, target);
					for m in 0..4
					{
						per_motor[m].push(v[m]);
					}
				}
				for m in 0..4
				{
					per_motor[m].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
					let mid = k / 2;
					pwm[m] = if k % 2 == 1
					{
						per_motor[m][mid]
					}
					else
					{
						0.5 * (per_motor[m][mid - 1] + per_motor[m][mid])
					};
				}
			}
			else
			{
				for c in &controllers
				{
					let v = c.borrow_mut(py).step(gyro, accel, target);
					for m in 0..4
					{
						pwm[m] += v[m];
					}
				}
				let kn = k as f32;
				for m in 0..4
				{
					pwm[m] /= kn;
				}
			}
			sim.step(pwm);
			let err = sim.attitude_error(None) as f64;
			ep_sum_err += err;
			if t >= tail_start
			{
				tail_sum += err;
				tail_cnt += 1;
			}
			steps_done += 1;
		}
		let mean_err = ep_sum_err / steps_done.max(1) as f64;
		sum_mean_err += mean_err;
		if !diverged && mean_err <= stable_thresh_rad
		{
			n_stable += 1;
		}
		if tail_cnt > 0
		{
			sum_steady += tail_sum / tail_cnt as f64;
			steady_eps += 1;
		}
	}
	let n = num_episodes.max(1) as f64;
	Ok((
		n_stable as f64 / n,
		(sum_mean_err / n).to_degrees(),
		if steady_eps > 0
		{
			(sum_steady / steady_eps as f64).to_degrees()
		}
		else
		{
			f64::NAN
		},
	))
}

/// Held-out score for ONE classical controller (PID/LQR/MPC/LQI/MPCOF) on an
/// episode set, under the SAME sim + W2/W2.4 disturbance the WNN scorer uses.
///
/// This is the classical-baseline twin of eval_ensemble_closed_loop: identical
/// per-episode reset, disturbance derivation (disturbance_episode_seed), the
/// 80%-tail steady window, and the (stable_rate, mean_err_deg, steady_deg)
/// accounting — the ONLY difference is that a `Teacher` (built by the same
/// teacher_default() the training path trusts, so its linear model matches the
/// sim) drives the loop instead of a WnnController. Both the WNN and its five
/// classical rivals therefore come from ONE physics engine — no Python/Rust
/// cross-engine confound in a published table.
///
/// teacher_id: 0=PID 1=LQR 2=MPC 3=LQI 4=MPCOF (Teacher::from_id).
#[pyfunction]
#[pyo3(signature = (teacher_id, init_qs, init_omegas, steps, stable_deg,
	dist_enabled = false, dist_tau_bias = [0.0, 0.0, 0.0], dist_gust_sigma = 0.0,
	dist_gust_tau_c = 0.1, dist_motor_asym = [1.0, 1.0, 1.0, 1.0],
	dist_gyro_sigma = 0.0, dist_gyro_bias_walk = 0.0, dist_accel_sigma = 0.0,
	dist_seed = 0, dist_dropout_prob = 0.0, dist_dropout_len_steps = 0,
	dist_obs_delay_steps = 0, dist_torque_scale_jitter = 0.0,
	af_arm_length = 0.075, af_k_thrust = 2.4, af_k_drag = 0.05,
	af_inertia = [0.0023, 0.0023, 0.0046], af_gravity = 9.81, af_dt = 0.001,
	af_pid_att = [0.0; 12], af_pid_rate = [0.0; 12], af_pid_out_limit_n = 0.0,
	af_pid_hover_n = 0.0, af_pid_attitude_hz = 0.0, af_pid_lpf_hz = 0.0,
	use_estimator = false, est_kp = 2.0, est_ki = 0.1,
	translation = false, s1_target_altitude = 0.0,
	s1_init_z = vec![], s1_init_vz = vec![], s1_mass = vec![], s1_collective_frac = vec![],
	alt_pd_omega = 2.0, alt_pd_zeta = 1.0, alt_pd_max_delta = 0.25,
	// SCOPE C STAGE 2 (14/08/2026): the rival's HORIZONTAL draws. Without them a
	// stage-2 comparison flies the WNN from +/-xy offsets while every classical
	// rival starts at the origin — the rival column would measure a strictly
	// easier task. Same gap 35b1328d closed for altitude, one channel up, and
	// the same shape as the L2 GPU plant omission. Empty ⇒ the byte-identical
	// stage-1 path, so the lambda_alt sweep's numbers are untouched.
	s2_init_x = vec![], s2_init_y = vec![],
	pos_omega_n = 1.0, pos_zeta = 1.0, pos_max_tilt_rad = 0.5236,
	// AXIS F (19/09/2026): the rival flies the SAME lagged plant the WNN is
	// trained and scored on. 0.0 = OFF, bit-identical.
	motor_lag_s = 0.0,
	// ABI 32: the real-life plant + the G5 attitude-error reference — the rival
	// flies and is scored exactly like the WNN (translation-only; OFF ⇒ ABI 31).
	imu_specific_force = false, rotor_drag = 0.0, att_err_tilt_ref = false,
	// ABI 38 (CTRL-27): the CASCADE rivals. 0 ⇒ the teacher flies its own motor
	// command (the ABI-37 rival, bit-identical). N > 0 ⇒ the teacher's CTBR outer
	// decision (Teacher::ctbr_label: the firmware attitude stage for id 0 — the C2
	// rival — or mpcof's planned body rate N ticks ahead — C4), refreshed every N
	// ticks and flown through the firmware RATE PID (ctbr::CtbrOverRate) built
	// from the af_pid_* cascade: the inner loop the cascade student flies. N = the
	// student's action_repeat for a matched outer rate; N = 1 for id 0 is the
	// firmware's own cascade (equal to the motor-level PID row by construction).
	ctbr_outer_hold = 0,
	// L3 (ABI 51): the altitude integrator in front of the rival's altitude PD —
	// 0 off (bit-identical), 1 pi, 2 pole3 (altitude_integrator.rs). Translation only.
	alt_integral = 0,
	// ABI 53 (CTRL-48 yaw floor): OPT-IN per-axis split. A Python list ⇒ the row is flown
	// with a measure-only RivalProbe (inert: rival_probe_tests pins the return bit-identical)
	// and the 14 values of rival_probe::AxisSplit::flat are appended to it. None (the
	// default) never builds a probe — the shipped call.
	axis_out = None,
	// CTRL-86 S1/S2 (ABI 65): the plant actuator's spin-down settling time (0 ⇒
	// symmetric) and armed-idle floor (0 ⇒ none). Real-life plant (translation) only.
	motor_lag_down_s = 0.0, pwm_min = 0.0,
	// CTRL-83 (ABI 66), translation-only, default-inert: model_motor_lag_s = the lag the
	// rival is DESIGNED on (its lag-aware model, its MPCOF / cascade observer twins; None ⇒
	// the plant's lag, ABI 65 — D1); payload_step_s / payload_mass_scale = the mid-episode
	// payload step the WNN scorers fly identically (None ⇒ off — D3).
	model_motor_lag_s = None, payload_step_s = None, payload_mass_scale = 1.0,
	// CTRL-83 cell `all` (ABI 69, Luiz 28/11): the per-episode plant-lag draw (lo, hi) s —
	// the SAME kwarg, draw and twin rule as the WNN scorers (train_lag_range.rs): episode e
	// flies T_e from disturbance_episode_seed(dist_seed, e) while the rival's MODEL stays at
	// motor_lag_s (or model_motor_lag_s). None (default) ⇒ the fixed lag, the ABI-68 row.
	train_motor_lag_range = None,
	// CTRL-89 (ABI 70), translation + weather only, default-inert: the per-episode joint
	// plant-inertia scale and control latency the WNN scorers fly from the SAME kwargs
	// (plant_jitter.rs; drawn from dist_seed per episode). The rival's design (af) keeps
	// the nominal inertia; the delay is in the plant, after the rival's last_applied.
	inertia_jitter = 0.0, control_latency_ms = None,
	// CTRL-92 (ABI 72): fly the PRIVILEGED mpcof cascade teacher (true plant + priority
	// allocation; the VAL probe of the teacher itself). false ⇒ the ABI-70 row exactly.
	// episode_out: a Python list ⇒ two floats per episode appended (mean err deg, stable).
	teacher_privileged = false, episode_out = None,
	// CTRL-100 (ABI 75), translation only: the POSITION SENSOR the rival's outer loops read
	// (position loop, altitude PD, the probe's bias compensation) — the SAME kwarg, spec and
	// per-episode draws as the WNN scorers (pos_sensor.rs). None ⇒ the truth, ABI 74.
	pos_sensor = None,
	// CTRL-101 (ABI 78), translation + horizontal only: the SAME `track` kwarg as the WNN
	// scorers (the reference table the episodes track); the rival flies the Amendment-1
	// tracking law with k_d = rotor_drag (the nominal airframe constant). track_out: the
	// 7-float per-episode tracking sink (score_controllers_cpu's layout). None ⇒ hold.
	track = None, track_out = None,
	// CTRL-117 (ABI 85): "led" (default, ABI 84) | "now" — the G5 TRACKING attitude-error reference's
	// feed-forward row a(t + lead) | a(t) (track_att_ref.rs). "now" needs att_err_tilt_ref and track.
	track_att_ref = "led",
	// CTRL-110 (ABI 84), OPT-IN: a Python list => [lost, episodes] appended — the SAME track-fail
	// verdict as score_controllers_cpu(fail_out=) (track_fail.rs). None (default) builds nothing.
	fail_out = None, fail_m = crate::track_fail::TRACK_FAIL_M,
	// CTRL-114 (ABI 84), OPT-IN: a Python list => the LIT_FLOATS literature sums appended — the SAME
	// record as score_controllers_cpu(lit_out=) (track_fail.rs lit_flat). None (default) builds nothing.
	lit_out = None,
	// CTRL-119 (ABI 85), OPT-IN, CPU, translation only: the per-physical-step trace of the episodes
	// in track_trace_eps (1..=32 indices), TRACK_TRACE_ROW floats per row appended flat to
	// track_trace_out — the score_controllers_cpu layout (track_trace.rs; col 0 = 0, cols 16..19 =
	// the cascade rival's held CTBR label / NaN motor-level, col 30 = its hover anchor). Measurement
	// only: rows bit-identical with it on or off. None / None (default) builds nothing.
	track_trace_out = None, track_trace_eps = None,
	// CTRL-152 (ABI 97), translation + horizontal only: the position-loop ω_n the rival FLIES
	// (its own loop / tracking law); pos_omega_n keeps the G5 attitude-error REFERENCE. 0.0
	// (default) ⇒ the rival flies pos_omega_n, the ABI-96 row bit-identical.
	teacher_pos_omega = 0.0,
	// CTRL-172 (ABI 110): the RivalProbe options of rows B / B88 (rival_probe.rs), until now reachable
	// only from the cargo probe — probe_bias_comp: the est-fed MPCOF cascade with the Mahony bias
	// compensated (row B, eq-info); probe_mpc_weights (q_att, q_rate, r) + probe_observer_gain l: the
	// CTRL-88 TUNED knobs (row B88, with model_motor_lag_s = T_d). Off (default) ⇒ the ABI-107 row.
	probe_bias_comp = false, probe_mpc_weights = None, probe_observer_gain = None,
	// CTRL-172 (ABI 110), translation only: a Python list => nothing is flown; one FlightStackBatch is
	// appended — this call's parsed configuration for an external simulator (flight_stack_batch.rs).
	// The row comes back NaN.
	flight_stack_out = None,
	// CTRL-175 (ABI 116): fly ONLY the traced episodes, in parallel (score_controllers_cpu's twin); the row is NaN.
	track_trace_only = false,
	// CTRL-204: a fair_rival.rs FairRival (PID cascade / geometric / stock firmware position PID) flies in the teacher's place
	// (teacher 0, motor level); probe_bias_comp = its tilt correction. None (default) ⇒ the shipped rivals, bit for bit.
	fair_rival = None,
	// CTRL-215 (hover_error.rs): the rival's assumed hover command is multiplied by (1 + s1_collective_frac[episode]), the error the learned
	// controllers start every flight with. The MPCOF cascade, and the fair PID / geometric (over the rate PID). false (default) ⇒ the draws are ignored.
	hover_thrust_error = false,
	// CTRL-219 (ordinary_day.rs), translation + weather only: the ordinary day's fields (ordinary_day_fields(), in order). None (default) ⇒ the row bit for bit.
	ordinary_day = None,
	// CTRL-219: tilt_episodes_out: a list => each episode's mean tilt err (degrees, lit_out's own), controllers in order. None (default) builds nothing.
	tilt_episodes_out = None,
	// CTRL-220 (sideways_integral.rs): the MPCOF cascade's outer position law also sums the measured sideways position error, k_i = this times
	// pos_omega³. 0 (default) builds nothing: the shipped law, bit for bit. A fair_rival has its own (xy_ki).
	probe_xy_ki = 0.0,
	))]
#[allow(clippy::too_many_arguments)]
pub fn score_classical_baseline(
	teacher_id: u8,
	init_qs: Vec<f32>,     // 4 floats per episode (w, x, y, z)
	init_omegas: Vec<f32>, // 3 floats per episode
	steps: usize,
	stable_deg: f64,
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	af_arm_length: f32,
	af_k_thrust: f32,
	af_k_drag: f32,
	af_inertia: [f32; 3],
	af_gravity: f32,
	af_dt: f32,
	af_pid_att: [f64; 12],
	af_pid_rate: [f64; 12],
	af_pid_out_limit_n: f64,
	af_pid_hover_n: f64,
	af_pid_attitude_hz: f64,
	af_pid_lpf_hz: f64,
	use_estimator: bool,
	est_kp: f64,
	est_ki: f64,
	translation: bool,
	s1_target_altitude: f32,
	s1_init_z: Vec<f32>,
	s1_init_vz: Vec<f32>,
	s1_mass: Vec<f32>,
	s1_collective_frac: Vec<f32>,
	alt_pd_omega: f64,
	alt_pd_zeta: f64,
	alt_pd_max_delta: f64,
	s2_init_x: Vec<f32>,
	s2_init_y: Vec<f32>,
	pos_omega_n: f64,
	pos_zeta: f64,
	pos_max_tilt_rad: f64,
	motor_lag_s: f32,
	imu_specific_force: bool,
	rotor_drag: f32,
	att_err_tilt_ref: bool,
	ctbr_outer_hold: usize,
	alt_integral: u8,
	axis_out: Option<&Bound<'_, pyo3::types::PyList>>,
	motor_lag_down_s: f32,
	pwm_min: f32,
	model_motor_lag_s: Option<f32>,
	payload_step_s: Option<f32>,
	payload_mass_scale: f32,
	train_motor_lag_range: Option<(f32, f32)>,
	inertia_jitter: f32,
	control_latency_ms: Option<(f32, f32)>,
	teacher_privileged: bool,
	episode_out: Option<&Bound<'_, pyo3::types::PyList>>,
	pos_sensor: Option<Vec<f32>>,
	track: crate::stage1::TrackKwarg,
	track_out: Option<&Bound<'_, pyo3::types::PyList>>,
	track_att_ref: &str,
	fail_out: Option<&Bound<'_, pyo3::types::PyList>>,
	fail_m: f64,
	lit_out: Option<&Bound<'_, pyo3::types::PyList>>,
	track_trace_out: Option<&Bound<'_, pyo3::types::PyList>>,
	track_trace_eps: Option<Vec<usize>>,
	teacher_pos_omega: f64,
	probe_bias_comp: bool,
	probe_mpc_weights: Option<(f64, f64, f64)>,
	probe_observer_gain: Option<f64>,
	flight_stack_out: Option<&Bound<'_, pyo3::types::PyList>>,
	track_trace_only: bool,
	fair_rival: Option<crate::fair_rival::FairRival>,
	hover_thrust_error: bool,
	ordinary_day: Option<Vec<f32>>,
	tilt_episodes_out: Option<&Bound<'_, pyo3::types::PyList>>,
	probe_xy_ki: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)>
{
	if probe_xy_ki != 0.0 && (!(probe_xy_ki.is_finite() && probe_xy_ki > 0.0) || ctbr_outer_hold == 0 || !translation || s2_init_x.is_empty() || fair_rival.is_some())
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"score_classical_baseline: probe_xy_ki must be finite and >= 0, and sums the position error of a cascade (ctbr_outer_hold > 0) on the full position task; a fair_rival has its own xy_ki",
		));
	}
	if hover_thrust_error && (!translation || teacher_privileged || !(af_pid_hover_n > 0.0) || !fair_rival.map_or(ctbr_outer_hold > 0, |f| f.assumes_hover_command()))
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"score_classical_baseline: hover_thrust_error needs translation, the airframe's hover thrust and a rival with a hover feed-forward: a cascade (ctbr_outer_hold > 0, not privileged) or a fair PID / geometric over the rate PID",
		));
	}
	let fair = match fair_rival
	{
		None => None,
		Some(_) if teacher_id != 0 || ctbr_outer_hold != 0 || !translation || s2_init_x.is_empty() || !(af_pid_hover_n > 0.0) || !use_estimator =>
		{
			return Err(pyo3::exceptions::PyValueError::new_err(
				"score_classical_baseline: fair_rival flies teacher 0 at motor level (ctbr_outer_hold 0), estimator-fed, on the full position task with the airframe's hover thrust",
			));
		}
		Some(cfg) => Some(crate::fair_pilot::FairPilot::new(cfg, crate::fair_pilot::NominalPlant {
			dt: af_dt as f64,
			gravity: af_gravity as f64,
			hover_n: af_pid_hover_n,
			hover_pwm: nominal_hover_pwm(af_pid_hover_n, 0.0, af_gravity, af_k_thrust),
			k_thrust: af_k_thrust as f64,
			k_drag: af_k_drag as f64,
			arm: af_arm_length as f64,
			inertia: af_inertia.map(|x| x as f64),
			rotor_drag: rotor_drag as f64,
			max_tilt: pos_max_tilt_rad,
			pid_att: af_pid_att,
			pid_rate: af_pid_rate,
			pid_out_limit_n: af_pid_out_limit_n,
			pid_hz: af_pid_attitude_hz,
			pid_lpf_hz: af_pid_lpf_hz,
		}).map_err(pyo3::exceptions::PyValueError::new_err)?),
	};
	crate::track_fail::TrackFailAcc::check_m(fail_m, "score_classical_baseline").map_err(pyo3::exceptions::PyValueError::new_err)?;
	crate::track_trace::TrackTrace::require_pair(translation, track_trace_out.is_some(), track_trace_eps.is_some(), "score_classical_baseline")
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	let mut ttrace = track_trace_eps.as_deref().map(|eps| crate::track_trace::TrackTrace::new(0, eps));
	let mut tfail = (fail_out.is_some() || lit_out.is_some() || tilt_episodes_out.is_some()).then(|| crate::track_fail::TrackFailAcc::new(fail_m));
	// CTRL-172: a probe is built when the axis split OR a row-B / B88 option asks for one.
	let probe_asked = probe_bias_comp || probe_mpc_weights.is_some() || probe_observer_gain.is_some() || fair.is_some() || hover_thrust_error || probe_xy_ki > 0.0;
	let mut probe = (axis_out.is_some() || probe_asked).then(|| {
		let mut p = crate::rival_probe::RivalProbe::measure_only();
		if let Some((qa, qr, r)) = probe_mpc_weights
		{
			p = p.with_mpc_weights(qa, qr, r);
		}
		if let Some(l) = probe_observer_gain
		{
			p = p.with_observer_gain(l);
		}
		if probe_bias_comp
		{
			p = p.with_bias_comp();
		}
		if probe_xy_ki > 0.0
		{
			let omega = if teacher_pos_omega > 0.0 { teacher_pos_omega } else { pos_omega_n };
			p = p.with_sideways_integral(crate::sideways_integral::SidewaysIntegral::new(probe_xy_ki, omega, ctbr_outer_hold, af_dt as f64));
		}
		if let Some(f) = fair
		{
			p = p.with_fair(f);
		}
		if hover_thrust_error
		{
			p = p.with_hover_error(nominal_hover_pwm(af_pid_hover_n, 0.0, af_gravity, af_k_thrust));
		}
		p
	});
	let mut stack_slot: Option<crate::flight_stack_shared::RivalStackParts> = None;
	let mut eps: Option<Vec<[f64; 2]>> = episode_out.map(|_| Vec::new());
	let mut tsink: Option<Vec<f64>> = track_out.map(|_| Vec::new());
	let stress_kw = crate::stress_opts::StressKwargs { model_motor_lag_s, payload_step_s, payload_mass_scale };
	let track_att_ref = crate::stage1::parse_track_att_ref(track_att_ref, "score_classical_baseline").map_err(pyo3::exceptions::PyValueError::new_err)?;
	// One spelling of the core call: the whole call, or (CTRL-175) one traced episode of it per rayon task.
	let fly = |probe: Option<&mut crate::rival_probe::RivalProbe>, eps: Option<&mut Vec<[f64; 2]>>, tsink: Option<&mut Vec<f64>>, tfail: Option<&mut crate::track_fail::TrackFailAcc>, ttrace: Option<&mut crate::track_trace::TrackTrace>, slot: Option<&mut Option<crate::flight_stack_shared::RivalStackParts>>| score_classical_baseline_core(
		teacher_id,
		init_qs.clone(),
		init_omegas.clone(),
		steps,
		stable_deg,
		dist_enabled,
		dist_tau_bias,
		dist_gust_sigma,
		dist_gust_tau_c,
		dist_motor_asym,
		dist_gyro_sigma,
		dist_gyro_bias_walk,
		dist_accel_sigma,
		dist_seed,
		dist_dropout_prob,
		dist_dropout_len_steps,
		dist_obs_delay_steps,
		dist_torque_scale_jitter,
		af_arm_length,
		af_k_thrust,
		af_k_drag,
		af_inertia,
		af_gravity,
		af_dt,
		af_pid_att,
		af_pid_rate,
		af_pid_out_limit_n,
		af_pid_hover_n,
		af_pid_attitude_hz,
		af_pid_lpf_hz,
		use_estimator,
		est_kp,
		est_ki,
		translation,
		s1_target_altitude,
		s1_init_z.clone(),
		s1_init_vz.clone(),
		s1_mass.clone(),
		s1_collective_frac.clone(),
		alt_pd_omega,
		alt_pd_zeta,
		alt_pd_max_delta,
		s2_init_x.clone(),
		s2_init_y.clone(),
		pos_omega_n,
		pos_zeta,
		pos_max_tilt_rad,
		teacher_pos_omega,
		motor_lag_s,
		imu_specific_force,
		rotor_drag,
		att_err_tilt_ref,
		ctbr_outer_hold,
		alt_integral,
		(motor_lag_down_s, pwm_min),
		stress_kw,
		train_motor_lag_range,
		crate::plant_jitter::JitterKw { inertia: inertia_jitter, latency_ms: control_latency_ms, day: ordinary_day.as_deref() },
		pos_sensor.as_deref(),
		probe,
		teacher_privileged,
		eps,
		&track,
		track_att_ref,
		tsink,
		tfail,
		ttrace,
		slot,
	);
	if track_trace_only
	{
		let (Some(list), Some(eps)) = (track_trace_out, track_trace_eps.as_deref())
		else
		{
			return Err(pyo3::exceptions::PyValueError::new_err("score_classical_baseline: track_trace_only needs track_trace_out and track_trace_eps"));
		};
		crate::track_trace::TrackTrace::validate_eps(eps, init_qs.len() / 4, "score_classical_baseline").map_err(pyo3::exceptions::PyValueError::new_err)?;
		let rows = list
			.py()
			.allow_threads(|| crate::track_trace::TrackTrace::fly_only(0, eps, |tr| fly(probe.clone().as_mut(), None, None, None, Some(tr), None).map(|_| ()).map_err(|e| e.to_string())))
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
		list.call_method1("extend", (numpy::PyArray1::from_vec(list.py(), rows).call_method0("tolist")?,))?;
		let nan = f64::NAN;
		return Ok((nan, nan, nan, nan, nan, nan, nan, nan, nan, nan));
	}
	let row = fly(probe.as_mut(), eps.as_mut(), tsink.as_mut(), tfail.as_mut(), ttrace.as_mut(), flight_stack_out.is_some().then_some(&mut stack_slot))?;
	if let Some(list) = flight_stack_out
	{
		let parts = stack_slot.expect("stack_out set ⇒ the core filled it");
		let shared = crate::flight_stack_shared::StackShared::from_rival(parts).map_err(pyo3::exceptions::PyValueError::new_err)?;
		list.append(Py::new(list.py(), crate::flight_stack_batch::FlightStackBatch::from_shared(shared))?)?;
		return Ok(row);
	}
	if let (Some(list), Some(tr)) = (track_trace_out, ttrace)
	{
		for x in tr.into_rows()
		{
			list.append(x)?;
		}
	}
	if let (Some(list), Some(v)) = (episode_out, eps.as_ref())
	{
		for e in v
		{
			list.append(e[0])?;
			list.append(e[1])?;
		}
	}
	if let (Some(list), Some(v)) = (track_out, tsink.as_ref())
	{
		for x in v
		{
			list.append(*x)?;
		}
	}
	if let (Some(list), Some(f)) = (fail_out, tfail.as_ref())
	{
		for x in f.flat()
		{
			list.append(x)?;
		}
	}
	if let (Some(list), Some(f)) = (lit_out, tfail.as_ref())
	{
		for x in f.lit_flat()
		{
			list.append(x)?;
		}
	}
	if let (Some(list), Some(f)) = (tilt_episodes_out, tfail.as_ref())
	{
		list.call_method1("extend", (f.tilts_deg().to_vec(),))?;
	}
	if let (Some(list), Some(p)) = (axis_out, probe.as_ref())
	{
		for v in p.report().axes.flat()
		{
			list.append(v)?;
		}
	}
	Ok(row)
}

/// The eight pre-ABI-51 values of a `score_classical_baseline` row (the two hold-window
/// values dropped) — for the pin / parity tests whose digests cover exactly those.
#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn rival_first8(r: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)) -> (f64, f64, f64, f64, f64, f64, f64, f64)
{
	(r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7)
}

/// The body of `score_classical_baseline`, with an OPT-IN measurement / what-if probe
/// (rival_probe.rs — docs/ctrl_indi_teacher_spec.md §10). `probe = None` is the shipped
/// scorer: no branch below changes an operand or the order of an operation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_classical_baseline_probed(
	teacher_id: u8,
	init_qs: Vec<f32>,     // 4 floats per episode (w, x, y, z)
	init_omegas: Vec<f32>, // 3 floats per episode
	steps: usize,
	stable_deg: f64,
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	af_arm_length: f32,
	af_k_thrust: f32,
	af_k_drag: f32,
	af_inertia: [f32; 3],
	af_gravity: f32,
	af_dt: f32,
	af_pid_att: [f64; 12],
	af_pid_rate: [f64; 12],
	af_pid_out_limit_n: f64,
	af_pid_hover_n: f64,
	af_pid_attitude_hz: f64,
	af_pid_lpf_hz: f64,
	use_estimator: bool,
	est_kp: f64,
	est_ki: f64,
	translation: bool,
	s1_target_altitude: f32,
	s1_init_z: Vec<f32>,
	s1_init_vz: Vec<f32>,
	s1_mass: Vec<f32>,
	s1_collective_frac: Vec<f32>,
	alt_pd_omega: f64,
	alt_pd_zeta: f64,
	alt_pd_max_delta: f64,
	s2_init_x: Vec<f32>,
	s2_init_y: Vec<f32>,
	pos_omega_n: f64,
	pos_zeta: f64,
	pos_max_tilt_rad: f64,
	motor_lag_s: f32,
	imu_specific_force: bool,
	rotor_drag: f32,
	att_err_tilt_ref: bool,
	ctbr_outer_hold: usize,
	alt_integral: u8,
	// CTRL-86 S1/S2: (spin-down settling time, idle floor); (0, 0) ⇒ the ABI-64 actuator.
	actuator_extras: (f32, f32),
	// CTRL-83 (ABI 66): design-model lag + payload step; StressKwargs::OFF ⇒ the ABI-65 row.
	stress_kw: crate::stress_opts::StressKwargs,
	// CTRL-83 cell `all` (ABI 69): the per-episode plant-lag range; None ⇒ the ABI-68 row.
	ep_lag_range: Option<(f32, f32)>,
	// CTRL-89 (ABI 70): (inertia_jitter, control_latency_ms); (0.0, None) ⇒ the ABI-68 row.
	jitter_kw: (f32, Option<(f32, f32)>),
	// CTRL-100 (ABI 75): the position-sensor kwarg; None ⇒ the ABI-74 row.
	pos_sensor: Option<&[f32]>,
	probe: Option<&mut crate::rival_probe::RivalProbe>,
	// CTRL-101 (ABI 78): the reference + the opt-in tracking sink (row B on the figure-8).
	track: &crate::stage1::TrackKwarg,
	track_sink: Option<&mut Vec<f64>>,
	// CTRL-110 (ABI 84): the opt-in TEST track-fail verdict (row B's column; track_fail.rs).
	track_fail: Option<&mut crate::track_fail::TrackFailAcc>,
) -> PyResult<(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)>
{
	score_classical_baseline_core(
		teacher_id,
		init_qs,
		init_omegas,
		steps,
		stable_deg,
		dist_enabled,
		dist_tau_bias,
		dist_gust_sigma,
		dist_gust_tau_c,
		dist_motor_asym,
		dist_gyro_sigma,
		dist_gyro_bias_walk,
		dist_accel_sigma,
		dist_seed,
		dist_dropout_prob,
		dist_dropout_len_steps,
		dist_obs_delay_steps,
		dist_torque_scale_jitter,
		af_arm_length,
		af_k_thrust,
		af_k_drag,
		af_inertia,
		af_gravity,
		af_dt,
		af_pid_att,
		af_pid_rate,
		af_pid_out_limit_n,
		af_pid_hover_n,
		af_pid_attitude_hz,
		af_pid_lpf_hz,
		use_estimator,
		est_kp,
		est_ki,
		translation,
		s1_target_altitude,
		s1_init_z,
		s1_init_vz,
		s1_mass,
		s1_collective_frac,
		alt_pd_omega,
		alt_pd_zeta,
		alt_pd_max_delta,
		s2_init_x,
		s2_init_y,
		pos_omega_n,
		pos_zeta,
		pos_max_tilt_rad,
		0.0,   // CTRL-152: the rival flies pos_omega_n (the probed scorer's ABI-96 row)
		motor_lag_s,
		imu_specific_force,
		rotor_drag,
		att_err_tilt_ref,
		ctbr_outer_hold,
		alt_integral,
		actuator_extras,
		stress_kw,
		ep_lag_range,
		jitter_kw,
		pos_sensor,
		probe,
		false,
		None,
		track,
		crate::track_att_ref::TrackAttRef::Led,
		track_sink,
		track_fail,
		None, None,
	)
}

/// CTRL-152 (ABI 97): the ω_n a classical rival's position loop flies — `teacher_pos_omega`
/// when > 0 (refused unless the horizontal channel is armed: never an inert flag), else
/// `pos_omega_n` (the ABI-96 row). The G5 reference always keeps `pos_omega_n`.
pub(crate) fn rival_flown_omega(pos_omega_n: f64, teacher_pos_omega: f64, horizontal: bool) -> Result<f64, String>
{
	if teacher_pos_omega == 0.0
	{
		return Ok(pos_omega_n);
	}
	if !(teacher_pos_omega.is_finite() && teacher_pos_omega > 0.0)
	{
		return Err(format!("score_classical_baseline: teacher_pos_omega = {teacher_pos_omega} must be 0 (off) or a finite omega_n > 0"));
	}
	if !horizontal
	{
		return Err("score_classical_baseline: teacher_pos_omega needs the horizontal draws (s2_init_x / s2_init_y): \
		            without them the rival flies no position loop"
			.into());
	}
	Ok(teacher_pos_omega)
}

/// CTRL-92 (ABI 72): `score_classical_baseline_probed` + the privileged teacher and the
/// per-episode output. `privileged = false, ep_out = None` IS the probed scorer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_classical_baseline_core<'a>(
	teacher_id: u8,
	init_qs: Vec<f32>,     // 4 floats per episode (w, x, y, z)
	init_omegas: Vec<f32>, // 3 floats per episode
	steps: usize,
	stable_deg: f64,
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	af_arm_length: f32,
	af_k_thrust: f32,
	af_k_drag: f32,
	af_inertia: [f32; 3],
	af_gravity: f32,
	af_dt: f32,
	af_pid_att: [f64; 12],
	af_pid_rate: [f64; 12],
	af_pid_out_limit_n: f64,
	af_pid_hover_n: f64,
	af_pid_attitude_hz: f64,
	af_pid_lpf_hz: f64,
	use_estimator: bool,
	est_kp: f64,
	est_ki: f64,
	translation: bool,
	s1_target_altitude: f32,
	s1_init_z: Vec<f32>,
	s1_init_vz: Vec<f32>,
	s1_mass: Vec<f32>,
	s1_collective_frac: Vec<f32>,
	alt_pd_omega: f64,
	alt_pd_zeta: f64,
	alt_pd_max_delta: f64,
	s2_init_x: Vec<f32>,
	s2_init_y: Vec<f32>,
	pos_omega_n: f64,
	pos_zeta: f64,
	pos_max_tilt_rad: f64,
	// CTRL-152 (ABI 97): the ω_n the rival's position loop FLIES; 0.0 ⇒ pos_omega_n (ABI 96).
	// pos_omega_n stays the G5 attitude-error reference either way.
	teacher_pos_omega: f64,
	motor_lag_s: f32,
	imu_specific_force: bool,
	rotor_drag: f32,
	att_err_tilt_ref: bool,
	ctbr_outer_hold: usize,
	alt_integral: u8,
	// CTRL-86 S1/S2: (spin-down settling time, idle floor); (0, 0) ⇒ the ABI-64 actuator.
	actuator_extras: (f32, f32),
	// CTRL-83 (ABI 66): design-model lag + payload step; StressKwargs::OFF ⇒ the ABI-65 row.
	stress_kw: crate::stress_opts::StressKwargs,
	// CTRL-83 cell `all` (ABI 69): the per-episode plant-lag range; None ⇒ the ABI-68 row.
	ep_lag_range: Option<(f32, f32)>,
	// CTRL-89 (ABI 70): (inertia_jitter, control_latency_ms); (0.0, None) ⇒ the ABI-68 row.
	// CTRL-219: + the ordinary day (JitterKw.day; the tuple has none).
	jitter_kw: impl Into<crate::plant_jitter::JitterKw<'a>>,
	// CTRL-100 (ABI 75): the position-sensor kwarg; None ⇒ the ABI-74 row.
	pos_sensor: Option<&[f32]>,
	mut probe: Option<&mut crate::rival_probe::RivalProbe>,
	// CTRL-92 (ABI 72): fly the PRIVILEGED teacher (true plant + priority allocation).
	privileged: bool,
	// CTRL-92: per-episode (mean err deg, stable 0/1) appended when Some (the VAL probe).
	mut ep_out: Option<&mut Vec<[f64; 2]>>,
	// CTRL-101 (ABI 78): the reference the episodes track (None ⇒ hold) and the opt-in
	// per-episode tracking sink (ref_table::TRACK_SINK floats per episode).
	track: &crate::stage1::TrackKwarg,
	// CTRL-117 (ABI 85): the G5 tracking reference's feed-forward row (Led ⇒ ABI 84).
	track_att_ref: crate::track_att_ref::TrackAttRef,
	mut track_sink: Option<&mut Vec<f64>>,
	// CTRL-110 (ABI 84): OPT-IN track-fail verdict (track_fail.rs). Measurement only.
	mut track_fail: Option<&mut crate::track_fail::TrackFailAcc>,
	// CTRL-119 (ABI 85): OPT-IN per-physical-step trace of the selected episodes, the WNN
	// scorer's row layout (track_trace.rs). Measurement only; None builds nothing.
	mut track_trace: Option<&mut crate::track_trace::TrackTrace>,
	// CTRL-172 (ABI 110): Some(slot) ⇒ the parsed configuration goes into the slot for the flight
	// stack (FlightStackBatch) and nothing is flown (a NaN row). None ⇒ the scorer.
	stack_out: Option<&mut Option<crate::flight_stack_shared::RivalStackParts>>,
) -> PyResult<(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)>
{
	crate::track_trace::TrackTrace::require_rival(translation, track_trace.as_deref(), init_qs.len() / 4, "score_classical_baseline")
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	let (plant, att_ref) = crate::stage1::stage1_extras(
		imu_specific_force,
		rotor_drag,
		att_err_tilt_ref,
		af_gravity,
		pos_omega_n as f32,
		pos_zeta as f32,
		pos_max_tilt_rad as f32,
		track_att_ref,
	)
	.map_err(pyo3::exceptions::PyValueError::new_err)?;
	let plant = plant
		.with_actuator(motor_lag_s, actuator_extras.0, actuator_extras.1)
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	plant
		.require_translation(translation, "score_classical_baseline")
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	let stress = crate::stress_opts::StressOpts::from_kwargs(stress_kw, plant.actuator(motor_lag_s), af_dt, steps)
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	stress
		.require_translation(translation, "score_classical_baseline")
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	if att_ref.is_tilt() && !translation
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"score_classical_baseline: att_err_tilt_ref needs translation=True",
		));
	}
	if init_qs.len() % 4 != 0
		|| init_omegas.len() % 3 != 0
		|| init_qs.len() / 4 != init_omegas.len() / 3
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"score_classical_baseline: init_qs (4/ep) and init_omegas (3/ep) episode counts differ",
		));
	}
	let num_episodes = init_qs.len() / 4;
	// CTRL-83 cell `all` (ABI 69): the per-episode plant lags — the WNN scorers' function, so
	// the draw is identical by construction (empty when off).
	let ep_motor_lag = crate::train_lag_range::scorer_episode_lags(
		ep_lag_range,
		plant.actuator(motor_lag_s),
		translation,
		dist_enabled,
		dist_seed,
		num_episodes,
		"score_classical_baseline",
	)
	.map_err(pyo3::exceptions::PyValueError::new_err)?;
	// CTRL-89: the SAME per-episode draws the WNN scorers make from the same kwargs.
	let jitter_kw: crate::plant_jitter::JitterKw<'a> = jitter_kw.into();
	let mut ep_plant = crate::plant_jitter::scorer_episode_plant(
		jitter_kw.inertia,
		jitter_kw.latency_ms,
		af_dt,
		translation,
		dist_enabled,
		dist_seed,
		num_episodes,
		"score_classical_baseline",
	)
	.map_err(pyo3::exceptions::PyValueError::new_err)?;
	ep_plant.days = crate::ordinary_day::scorer_days(jitter_kw.day, af_dt, af_k_thrust, translation, dist_enabled, dist_seed, num_episodes, "score_classical_baseline")
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	if !ep_plant.days.is_empty() && stack_out.is_some()
	{
		return Err(pyo3::exceptions::PyValueError::new_err("score_classical_baseline: ordinary_day flies this simulator (no flight_stack_out)"));
	}
	let pos_sensor = crate::pos_sensor::scorer_spec(pos_sensor, af_dt, translation, dist_enabled, "score_classical_baseline")
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	// SCOPE C STAGE 1 (14/08/2026): fly the rival on the SAME randomized plant
	// the WNN flies — per-episode mass draws, altitude offsets, the vehicle
	// allowed to fall — with the SAME cascade DAgger trains with (attitude
	// teacher + AltitudePd from the NOMINAL mass; a real outer loop does not
	// know the payload, so per-episode-true-mass gains would be oracle plant
	// knowledge). The attitude TRIPLE is identical either way (translation
	// never feeds back into rotation and the teachers read only q/gyro); what
	// this adds is the honest ALTITUDE number under the sweep's distribution.
	let s1 = if translation
	{
		let cfg = crate::stage1::Stage1Cfg {
			target_altitude: s1_target_altitude,
			lambda_alt: 0.0,
			init_z: s1_init_z,
			init_vz: s1_init_vz,
			mass: s1_mass,
			collective_frac: s1_collective_frac,
			// lambda_pos is a REWARD weight and this is a scorer, so it stays 0;
			// the draws are what make the rival fly the WNN's episode set.
			lambda_pos: 0.0,
			init_x: s2_init_x,
			init_y: s2_init_y,
			plant,
			att_ref,
			alt_int: crate::altitude_integrator::AltitudeIntegrator::OFF,
			stress,
			ep_motor_lag,
			ep_plant,
			pos_sensor,
			track: crate::stage1::scorer_track(track, num_episodes, steps, "score_classical_baseline")
				.map_err(pyo3::exceptions::PyValueError::new_err)?,
		};
		cfg
			.validate(num_episodes)
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
		Some(cfg)
	}
	else
	{
		None
	};
	crate::stage1::require_track_for_out(s1.as_ref().is_some_and(|c| c.track.is_some()), track_sink.is_some(), "score_classical_baseline")
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	// Nominal mass for the PD gains: the firmware cascade's own hover thrust
	// over g when supplied, else the mean episode draw (centred on nominal).
	let alt_pd = if let Some(cfg) = s1.as_ref()
	{
		let m_nom = nominal_mass_kg(af_pid_hover_n, mean_mass(cfg), af_gravity);
		Some(
			crate::altitude_pd::AltitudePd::from_plant(
				m_nom as f64,
				af_gravity as f64,
				af_k_thrust as f64,
				alt_pd_omega,
				alt_pd_zeta,
				alt_pd_max_delta,
			)
			.map_err(pyo3::exceptions::PyValueError::new_err)?,
		)
	}
	else
	{
		None
	};
	// L3 (ABI 51): the altitude integrator in front of that PD (OFF at mode 0 —
	// `shape` is then the identity and every operand below is the pre-ABI-51 one).
	let alt_int0 = match (alt_pd.as_ref(), alt_integral)
	{
		(_, 0) => crate::altitude_integrator::AltitudeIntegrator::OFF,
		(Some(pd), m) => crate::altitude_integrator::AltIntegralMode::from_u8(m)
			.and_then(|mode| crate::altitude_integrator::AltitudeIntegrator::new(mode, pd, af_gravity as f64, af_dt))
			.map_err(pyo3::exceptions::PyValueError::new_err)?,
		(None, m) =>
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"score_classical_baseline: alt_integral = {m} needs translation=True (there is no altitude loop otherwise)"
			)));
		}
	};
	// STAGE 2: the outer position loop, armed ONLY when horizontal draws arrived.
	// Mirrors pos_loop_for() — the gains DERIVE from the plant's own gravity
	// rather than being guessed, so the rival rides the same cascade the WNN's
	// teacher does. Stage-1 callers pass no draws and never build this.
	let flown_omega = rival_flown_omega(pos_omega_n, teacher_pos_omega, s1.as_ref().is_some_and(|c| !c.init_x.is_empty()))
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	let pos_loop = if s1.as_ref().is_some_and(|c| !c.init_x.is_empty())
	{
		Some(
			crate::position_loop::PositionLoop::from_plant(
				af_gravity as f64,
				flown_omega,
				pos_zeta,
				pos_max_tilt_rad,
			)
			.map_err(pyo3::exceptions::PyValueError::new_err)?,
		)
	}
	else
	{
		None
	};
	// CTRL-101 (Amendment 1): the rivals' tracking law — the derived position loop, the
	// NOMINAL airframe drag constant (the scorer's rotor_drag kwarg: eq-info, never the
	// per-episode plant), the nominal hover as the collective anchor. None on the hold task.
	let track_law = match (pos_loop.as_ref(), s1.as_ref().filter(|c| c.track.is_some()))
	{
		(Some(pl), Some(cfg)) =>
		{
			let anchor = nominal_hover_pwm(af_pid_hover_n, mean_mass(cfg), af_gravity, af_k_thrust);
			Some(crate::track_law::TrackLaw::new(*pl, rotor_drag as f64, anchor).map_err(pyo3::exceptions::PyValueError::new_err)?)
		}
		_ => None,
	};
	let stable_thresh_rad = stable_deg.to_radians();
	let tail_start = ((steps as f64) * 0.80).ceil() as usize;
	let af = AirframeRs {
		dt: af_dt,
		arm_length: af_arm_length,
		k_thrust: af_k_thrust,
		k_drag: af_k_drag,
		inertia: af_inertia,
		gravity: af_gravity,
		pid_fw: crate::pid_firmware::AttitudePidFirmwareRs::from_si_arrays(
			af_pid_att,
			af_pid_rate,
			af_pid_out_limit_n,
			af_pid_hover_n,
			af_k_thrust as f64,
			(1.0 / af_dt.max(1e-9)).round() as u32,
			af_pid_attitude_hz,
			af_pid_lpf_hz,
		),
		// TRANSLATION: anchor the teacher at the NOMINAL hover, not the legacy 0.5
		// neutral — the same droop bug chunk B measured (0.5-anchored teachers are
		// ~0.19 pwm short on cf21 and the integral-free PD parks them ~1.1 m low;
		// the first run of THIS function reproduced it: LQR/MPC/LQI/MPCOF at
		// 1.109 m vs PID's 0.254 m, PID escaping via the firmware cascade's own
		// hover_n). PID keeps the af.teacher path (PidFw already carries hover_n).
		// D0: the derivation is nominal_hover_pwm — the SAME function the trainer's
		// bank calls with teacher_hover_mode = 1, so rival and trainer cannot drift.
		teacher_hover: s1.as_ref().map(|cfg| {
			nominal_hover_pwm(af_pid_hover_n, mean_mass(cfg), af_gravity, af_k_thrust)
		}),
		motor_lag_s,
		plant,
	};
	let mut sim = af.sim();
	// CTRL-83 D1: the rival's MODEL (lag-aware design + observer twins) is built on the
	// design airframe; the plant above flies the stressed one. MATCHED ⇒ af itself.
	// CTRL-172: through the RivalRecipe, which the flight stack builds every world's teacher from.
	let recipe_af = af.designed(stress.design);
	let mut teacher = recipe_af.teacher(teacher_id);
	if let Some(p) = probe.as_deref_mut()
	{
		p.arm(&mut teacher, use_estimator.then_some((est_kp, est_ki)), af_dt)
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
	}
	let target = [0.0_f32, 0.0, 0.0];
	// ABI 38: the cascade rival's outer-over-rate composition (None ⇒ motor-level).
	if privileged && !(ctbr_outer_hold > 0 && translation && dist_enabled)
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"score_classical_baseline: teacher_privileged needs the cascade rival (ctbr_outer_hold > 0, mpcof), \
			 translation (the true mass) and the weather (the true wear)",
		));
	}
	let over_rate = if ctbr_outer_hold > 0
	{
		let pid = af.pid_fw.as_ref().ok_or_else(|| {
			pyo3::exceptions::PyValueError::new_err(
				"score_classical_baseline: ctbr_outer_hold needs the af_pid_* firmware cascade (the inner rate loop)",
			)
		})?;
		if !teacher.supports_ctbr_rival(ctbr_outer_hold)
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"score_classical_baseline: teacher {teacher_id} has no CTBR outer decision at hold {ctbr_outer_hold} (pid / mpcof; lqi at hold 1)"
			)));
		}
		Some(crate::ctbr::CtbrOverRate::new(pid.rate_stage(), ctbr_outer_hold))
	}
	else
	{
		None
	};
	// Estimator-fed teachers (13/08 rule): comparison rows fly on a Mahony
	// estimate of the same noisy IMU the WNN reads — the true quaternion never
	// enters the rival's chain. false ⇒ the byte-identical oracle path.
	// Symmetric ABI 61: it is the WNN's own on-board f32 filter (mahony_f32.rs).
	let est = crate::mahony_f32::rival_estimator(use_estimator, af_dt, est_kp, est_ki);
	// CTRL-172: the decision lives in rival_pilot (one code path with the flight stack).
	let law = crate::rival_pilot::RivalLaw { alt_pd, pos_loop, track_law, ctbr_outer_hold, target };
	let dist = dist_enabled.then_some(crate::episode_arm::DistSpec {
		tau_bias: dist_tau_bias,
		gust_sigma: dist_gust_sigma,
		gust_tau_c: dist_gust_tau_c,
		motor_asym: dist_motor_asym,
		gyro_sigma: dist_gyro_sigma,
		gyro_bias_walk: dist_gyro_bias_walk,
		accel_sigma: dist_accel_sigma,
		dropout_prob: dist_dropout_prob,
		dropout_len_steps: dist_dropout_len_steps,
		obs_delay_steps: dist_obs_delay_steps,
		torque_scale_jitter: dist_torque_scale_jitter,
	});
	if let Some(out) = stack_out
	{
		// CTRL-172 (FlightStackBatch): hand the call's parsed configuration to the flight stack
		// instead of flying it here. Every world's teacher is rebuilt from the recipe.
		*out = Some(crate::flight_stack_shared::RivalStackParts {
			recipe: crate::rival_pilot::RivalRecipe {
				designed_af: recipe_af,
				teacher_id,
				est_kpki: use_estimator.then_some((est_kp, est_ki)),
				over_rate,
				est,
				alt_int0,
				probe: probe.as_deref().cloned(),
				privileged,
			},
			law,
			sim: sim.clone(),
			s1,
			init_qs,
			init_omegas,
			steps,
			dt: af_dt,
			dist,
			dist_seed,
			stable_deg,
			hover_anchor: af.teacher_hover,
		});
		return Ok((f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
	}
	let mut pilot = crate::rival_pilot::RivalPilot::new(teacher, over_rate, est, alt_int0);

	let mut n_stable = 0_usize;
	let mut sum_mean_err = 0.0_f64;
	let mut sum_steady = 0.0_f64;
	let mut steady_eps = 0_usize;
	let mut sum_jerk = 0.0_f64;   // mean ||dpwm|| per episode, summed over episodes
	let mut jerk_eps = 0_usize;
	let mut sum_poserr = 0.0_f64; // stage 1: mean |altitude error| (m), per-episode means summed
															 // STAGE 2: mean EUCLIDEAN 3-D position error (m) — Molchanov et al. 2019's
															 // headline metric, and NOT derivable from the altitude mean. Under stage 1
															 // the vehicle still drifts horizontally as it tilts to correct attitude, so
															 // this is a genuinely different number even with no horizontal draws.
	let mut sum_pos3d = 0.0_f64;
	let (mut sum_dx, mut sum_dy) = (0.0_f64, 0.0_f64); // ABI 32: mean |dx|, |dy| (m)
	// ABI 51 hold-window column: per-episode means over t >= tail_start (the `steady`
	// window) of the 3-D position error and of |dz|, summed over the episodes that
	// reached the window (steady_eps).
	let (mut sum_hold_pos, mut sum_hold_dz) = (0.0_f64, 0.0_f64);

	for ep in 0..num_episodes
	{
		// CTRL-172: the episode start — the rival (rival_pilot) and the plant (episode_arm), one
		// code path with the flight stack.
		if track_trace.as_ref().is_some_and(|tr| tr.skips(ep))
		{
			continue;
		}
		let (init_q, init_omega) = crate::episode_arm::episode_ic(&init_qs, &init_omegas, ep);
		pilot.begin_episode(s1.as_ref().map_or(init_q, |s| s.ep_plant.measured_attitude(ep, init_q)));
		crate::episode_arm::arm_sim_episode(&mut sim, s1.as_ref(), ep, init_q, init_omega, dist.as_ref(), dist_seed);
		// CTRL-92: the privileged rival reads this episode's TRUE plant (every draw above
		// is in) and flies through CtbrOverRate — no transport, so it rides the inner hover.
		if privileged
		{
			pilot
				.teacher
				.arm_privileged(&sim.true_plant(), None)
				.map_err(pyo3::exceptions::PyValueError::new_err)?;
		}

		if let Some(p) = probe.as_deref_mut()
		{
			p.begin_episode();
			if let Some(cfg) = s1.as_ref()
			{
				p.begin_hover_error(cfg.collective_frac[ep]);
			}
		}
		// MPCOF observer needs the action applied LAST step; 0.5 hover on step 0
		// (matches the training loop's last_applied init) — pilot.last_applied (begin_episode).
		// JERK (21/08/2026). The classical rival never reported motor-command
		// jerk, so the controller fitness has weighted it for the whole
		// programme with no reference value to calibrate the bound against.
		// Definition is the SCORER'S, verbatim: mean over steps of the
		// Euclidean norm of the PWM delta, counted only once a previous step
		// exists (controller_rollout.metal:1406-1418). Any other formula here
		// would produce a number that cannot be compared to a WNN's jerk,
		// which is the only reason to measure it.
		let mut ep_sum_jerk = 0.0_f64;
		let mut ep_jerk_cnt = 0_usize;
		let mut has_prev_pwm = false;
		let mut ep_sum_err = 0.0_f64;
		let mut ep_sum_poserr = 0.0_f64;
		let mut ep_sum_pos3d = 0.0_f64;
		let (mut ep_sum_dx, mut ep_sum_dy) = (0.0_f64, 0.0_f64); // ABI 32
		let mut tail_sum = 0.0_f64;
		let mut tail_cnt = 0_usize;
		let (mut tail_pos, mut tail_dz) = (0.0_f64, 0.0_f64); // ABI 51 hold window
		let mut steps_done = 0_usize;
		let mut diverged = false;
		// CTRL-101: this episode's tracking record (None on the hold task).
		let mut trk = s1.as_ref().and_then(|c| c.track.as_ref()).map(|t| (t.record(ep), t.w0, t.crash_m));
		if let Some(f) = track_fail.as_deref_mut()
		{
			f.begin_episode();
		}
		// CTRL-119: trace THIS episode? (false whenever no trace was asked for.)
		let trace_ep = s1.is_some() && track_trace.as_ref().is_some_and(|tr| tr.wants(ep));
		let trace_first_row = track_trace.as_ref().map_or(0, |tr| tr.len_rows());
		for t in 0..steps
		{
			if sim.is_unstable()
			{
				diverged = true;
				if let Some((te, ..)) = trk.as_mut()
				{
					te.crash(t);
				}
				if let Some(f) = track_fail.as_deref_mut()
				{
					f.diverged();
				}
				break;
			}
			// CTRL-83 D3: the SAME payload step the WNN scorers fly (cpu_score / kernel twin).
			if let Some(m) = s1.as_ref().and_then(|c| c.stress.payload.mass_at(t, c.mass[ep]))
			{
				sim.set_mass_core(m);
			}
			// CTRL-172: the rival's decision (rival_pilot::RivalPilot::decide, the flight stack's).
			let dec = pilot
				.decide(&law, s1.as_ref(), &sim, probe.as_deref_mut(), t)
				.map_err(pyo3::exceptions::PyValueError::new_err)?;
			let pwm = dec.pwm;
			let (alt_law, mz) = ((dec.alt_err_eff, 0.0f32), dec.z_meas);
			// Diff against the PREVIOUS applied command, before it is replaced.
			if has_prev_pwm
			{
				let mut dj = 0.0_f64;
				for m in 0..4
				{
					let d = (pwm[m] - pilot.last_applied[m]) as f64;
					dj += d * d;
				}
				ep_sum_jerk += dj.sqrt();
				ep_jerk_cnt += 1;
			}
			has_prev_pwm = true;
			sim.step(pwm);
			pilot.last_applied = pwm;
			// G5: the same reference the WNN scorer uses (LEVEL = legacy call).
			let err = att_ref.error(&sim) as f64;
			ep_sum_err += err;
			// CTRL-114: the tilt-only error on exactly err's steps (same reference). Measurement only.
			if let Some(f) = track_fail.as_deref_mut()
			{
				f.tilt(att_ref.ref_quat(&sim), sim.quaternion());
			}
			if let Some(cfg) = s1.as_ref()
			{
				let dz = (cfg.target_altitude - sim.altitude_rs()) as f64;
				ep_sum_poserr += dz.abs();
				// CTRL-101: relative to the reference row (hold: [x, y], bit for bit).
				let [x, y] = sim.horiz_offset();
				let pos3d = ((x as f64).powi(2) + (y as f64).powi(2) + dz * dz).sqrt();
				if let Some((te, w0, crash_m)) = trk.as_mut()
				{
					te.sample(t + 1, [-(x as f64), -(y as f64), dz], t + 1 > *w0, *crash_m);
				}
				// CTRL-110: the track-fail sample — the same d as the tracking record.
				if let Some(f) = track_fail.as_deref_mut()
				{
					f.sample([-x, -y, dz as f32]);
				}
				// CTRL-119: the trace row (the WNN scorer's post-step instant and operands).
				if trace_ep
				{
					if let Some(tr) = track_trace.as_deref_mut()
					{
						let (in_window, crashed) = match trk.as_ref()
						{
							Some((te, w0, _)) => (t + 1 > *w0, te.crashed),
							None => (t >= tail_start, false),
						};
						let ctl = crate::track_trace::TraceCtrl::of_rival(pilot.held(), af.teacher_hover);
						let pre = crate::track_trace::TracePre { alt_err_obs: alt_law.0, z_meas: mz };
						tr.push(ep, t + 1, af_dt, &sim, ctl, cfg.target_altitude, [-(x as f64), -(y as f64), dz], &pwm, pre, in_window, crashed, err as f32);
					}
				}
				ep_sum_pos3d += pos3d;
				// CTRL-114: pos (succ) reads the SAME per-step value.
				if let Some(f) = track_fail.as_deref_mut()
				{
					f.pos(pos3d as f32);
				}
				ep_sum_dx += (x as f64).abs();
				ep_sum_dy += (y as f64).abs();
				if t >= tail_start
				{
					tail_pos += pos3d;
					tail_dz += dz.abs();
				}
			}
			if t >= tail_start
			{
				tail_sum += err;
				tail_cnt += 1;
			}
			if let Some(p) = probe.as_deref_mut()
			{
				p.record(t >= tail_start, &sim, &att_ref);
				if let Some(cfg) = s1.as_ref()
				{
					p.record_position(t, steps, &sim, cfg.target_altitude);
				}
			}
			steps_done += 1;
		}
		if let Some(p) = probe.as_deref_mut()
		{
			p.end_episode();
		}
		sum_poserr += ep_sum_poserr / steps_done.max(1) as f64;
		sum_pos3d += ep_sum_pos3d / steps_done.max(1) as f64;
		sum_dx += ep_sum_dx / steps_done.max(1) as f64;
		sum_dy += ep_sum_dy / steps_done.max(1) as f64;
		if ep_jerk_cnt > 0
		{
			sum_jerk += ep_sum_jerk / ep_jerk_cnt as f64;
			jerk_eps += 1;
		}
		let mean_err = ep_sum_err / steps_done.max(1) as f64;
		sum_mean_err += mean_err;
		let ep_stable = !diverged && mean_err <= stable_thresh_rad;
		if ep_stable
		{
			n_stable += 1;
		}
		if let Some(v) = ep_out.as_deref_mut()
		{
			v.push([mean_err.to_degrees(), if ep_stable { 1.0 } else { 0.0 }]);
		}
		// CTRL-119: col 36 (and col 34 on HOLD) = the episode's NOT-STABLE verdict (cpu_score twin).
		if trace_ep
		{
			if let Some(tr) = track_trace.as_deref_mut()
			{
				tr.flag_from(trace_first_row, !ep_stable, trk.is_none());
			}
		}
		if let (Some(sink), Some((te, ..))) = (track_sink.as_deref_mut(), trk.as_ref())
		{
			sink.extend_from_slice(&te.flat());
		}
		if let Some(f) = track_fail.as_deref_mut()
		{
			f.end_episode();
		}
		if tail_cnt > 0
		{
			sum_steady += tail_sum / tail_cnt as f64;
			sum_hold_pos += tail_pos / tail_cnt as f64;
			sum_hold_dz += tail_dz / tail_cnt as f64;
			steady_eps += 1;
		}
	}
	let n = num_episodes.max(1) as f64;
	let hold_on = s1.is_some() && steady_eps > 0;
	Ok((
		n_stable as f64 / n,
		(sum_mean_err / n).to_degrees(),
		if steady_eps > 0
		{
			(sum_steady / steady_eps as f64).to_degrees()
		}
		else
		{
			f64::NAN
		},
		// 4th (14/08/2026): mean |ALTITUDE error| in METRES; 0.0 with
		// translation off, so attitude-only callers read a benign constant.
		sum_poserr / n,
		// 5th (14/08/2026): mean EUCLIDEAN 3-D position error in METRES — the
		// Molchanov-comparable number. NaN with translation off, because 0.0
		// there would read as a PERFECT position hold rather than "not flown"
		// (the same trap classical_baseline.py's alt column already guards).
		if s1.is_some()
		{
			sum_pos3d / n
		}
		else
		{
			f64::NAN
		},
		// 6th (21/08/2026): mean MOTOR-COMMAND JERK, same definition the WNN
		// scorer uses (mean over steps of ||dpwm||, controller_rollout.metal
		// :1406-1418) so the two are directly comparable. Purpose: give the
		// fitness a CALIBRATION reference — the bound on jerk should come from
		// what the reference controller actually does on this airframe, not
		// from the range a GA population happens to occupy. NaN when no
		// episode produced a second step (nothing to diff), never 0.0, which
		// would read as a perfectly smooth controller.
		if jerk_eps > 0
		{
			sum_jerk / jerk_eps as f64
		}
		else
		{
			f64::NAN
		},
		// 7th/8th (ABI 32, Luiz 31/10): mean |dx|, mean |dy| in METRES — the
		// horizontal components of the 3-D error (alt = |dz| is the 4th). NaN
		// with translation off, like the 3-D column.
		if s1.is_some() { sum_dx / n } else { f64::NAN },
		if s1.is_some() { sum_dy / n } else { f64::NAN },
		// 9th/10th (ABI 51): the HOLD-WINDOW position column — mean 3-D position
		// error and mean |dz| (m) over t >= ceil(0.8·steps), the `steady` window:
		// per-episode mean, then the mean over the episodes that reached the window.
		// NaN with translation off or when no episode reached it.
		if hold_on { sum_hold_pos / steady_eps as f64 } else { f64::NAN },
		if hold_on { sum_hold_dz / steady_eps as f64 } else { f64::NAN },
	))
}

/// D1 diagnostic (06/08/2026): TRACE TWIN of score_classical_baseline — identical
/// episode loop, plus a per-step attitude-error trace (radians, one Vec per episode,
/// diverged episodes shorter). Returns (stable_frac, err_deg, steady_deg, traces) so
/// callers can assert the aggregates match score_classical_baseline on the same
/// inputs (transcription-drift self-check). Deliberately a sibling, NOT a refactor:
/// the scoring path must stay byte-identical while a live chain imports this wheel.
/// Additive-only export — no ABI bump.
#[pyfunction]
#[pyo3(signature = (teacher_id, init_qs, init_omegas, steps, stable_deg,
	dist_enabled = false, dist_tau_bias = [0.0, 0.0, 0.0], dist_gust_sigma = 0.0,
	dist_gust_tau_c = 0.1, dist_motor_asym = [1.0, 1.0, 1.0, 1.0],
	dist_gyro_sigma = 0.0, dist_gyro_bias_walk = 0.0, dist_accel_sigma = 0.0,
	dist_seed = 0, dist_dropout_prob = 0.0, dist_dropout_len_steps = 0,
	dist_obs_delay_steps = 0, dist_torque_scale_jitter = 0.0,
	af_arm_length = 0.075, af_k_thrust = 2.4, af_k_drag = 0.05,
	af_inertia = [0.0023, 0.0023, 0.0046], af_gravity = 9.81, af_dt = 0.001,
	af_pid_att = [0.0; 12], af_pid_rate = [0.0; 12], af_pid_out_limit_n = 0.0,
	af_pid_hover_n = 0.0, af_pid_attitude_hz = 0.0, af_pid_lpf_hz = 0.0,
	use_estimator = false, est_kp = 2.0, est_ki = 0.1,
	motor_lag_s = 0.0))]
#[allow(clippy::too_many_arguments)]
pub fn trace_classical_baseline(
	teacher_id: u8,
	init_qs: Vec<f32>,     // 4 floats per episode (w, x, y, z)
	init_omegas: Vec<f32>, // 3 floats per episode
	steps: usize,
	stable_deg: f64,
	dist_enabled: bool,
	dist_tau_bias: [f32; 3],
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym: [f32; 4],
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u64,
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	af_arm_length: f32,
	af_k_thrust: f32,
	af_k_drag: f32,
	af_inertia: [f32; 3],
	af_gravity: f32,
	af_dt: f32,
	af_pid_att: [f64; 12],
	af_pid_rate: [f64; 12],
	af_pid_out_limit_n: f64,
	af_pid_hover_n: f64,
	af_pid_attitude_hz: f64,
	af_pid_lpf_hz: f64,
	use_estimator: bool,
	est_kp: f64,
	est_ki: f64,
	motor_lag_s: f32,
) -> PyResult<(f64, f64, f64, Vec<Vec<f64>>)>
{
	if init_qs.len() % 4 != 0
		|| init_omegas.len() % 3 != 0
		|| init_qs.len() / 4 != init_omegas.len() / 3
	{
		return Err(pyo3::exceptions::PyValueError::new_err(
			"trace_classical_baseline: init_qs (4/ep) and init_omegas (3/ep) episode counts differ",
		));
	}
	let num_episodes = init_qs.len() / 4;
	let stable_thresh_rad = stable_deg.to_radians();
	let tail_start = ((steps as f64) * 0.80).ceil() as usize;
	let af = AirframeRs {
		dt: af_dt,
		arm_length: af_arm_length,
		k_thrust: af_k_thrust,
		k_drag: af_k_drag,
		inertia: af_inertia,
		gravity: af_gravity,
		pid_fw: crate::pid_firmware::AttitudePidFirmwareRs::from_si_arrays(
			af_pid_att,
			af_pid_rate,
			af_pid_out_limit_n,
			af_pid_hover_n,
			af_k_thrust as f64,
			(1.0 / af_dt.max(1e-9)).round() as u32,
			af_pid_attitude_hz,
			af_pid_lpf_hz,
		),
		teacher_hover: None, // attitude-only baseline: legacy 0.5 teachers
		motor_lag_s,
		// Attitude-only trace diagnostic: no translation ⇒ the ABI-32 plant is moot.
		plant: crate::plant_opts::PlantOpts::OFF,
	};
	let mut sim = af.sim();
	let mut teacher = af.teacher(teacher_id);
	let target = [0.0_f32, 0.0, 0.0];
	// Estimator-fed teachers (13/08 rule): comparison rows fly on a Mahony
	// estimate of the same noisy IMU the WNN reads — the true quaternion never
	// enters the rival's chain. false ⇒ the byte-identical oracle path.
	// Symmetric ABI 61: it is the WNN's own on-board f32 filter (mahony_f32.rs).
	let mut est = crate::mahony_f32::rival_estimator(use_estimator, af_dt, est_kp, est_ki);

	let mut n_stable = 0_usize;
	let mut sum_mean_err = 0.0_f64;
	let mut sum_steady = 0.0_f64;
	let mut steady_eps = 0_usize;
	let mut traces: Vec<Vec<f64>> = Vec::with_capacity(num_episodes);

	for ep in 0..num_episodes
	{
		let init_q = [
			init_qs[ep * 4],
			init_qs[ep * 4 + 1],
			init_qs[ep * 4 + 2],
			init_qs[ep * 4 + 3],
		];
		let init_omega = [
			init_omegas[ep * 3],
			init_omegas[ep * 3 + 1],
			init_omegas[ep * 3 + 2],
		];
		teacher.reset();
		sim.reset(Some(init_q), Some(init_omega));
		// Warm-start from the episode's initial attitude (converged-filter
		// assumption; the same yaw anchor the WNN gets at reset).
		if let Some(e) = est.as_mut()
		{
			e.reset(init_q);
		}
		if dist_enabled
		{
			let ep_seed = crate::controller::disturbance_episode_seed(dist_seed, ep as u64);
			sim.set_disturbance(
				dist_tau_bias,
				dist_gust_sigma,
				dist_gust_tau_c,
				dist_motor_asym,
				dist_gyro_sigma,
				dist_gyro_bias_walk,
				dist_accel_sigma,
				ep_seed,
				dist_dropout_prob,
				dist_dropout_len_steps,
				dist_obs_delay_steps,
				dist_torque_scale_jitter,
			);
		}

		let mut last_applied = [0.5f32; 4];
		let mut ep_sum_err = 0.0_f64;
		let mut tail_sum = 0.0_f64;
		let mut tail_cnt = 0_usize;
		let mut steps_done = 0_usize;
		let mut diverged = false;
		let mut ep_trace: Vec<f64> = Vec::with_capacity(steps);
		for t in 0..steps
		{
			if sim.is_unstable()
			{
				diverged = true;
				break;
			}
			let (gyro, accel) = sim.read_imu();
			let q = match est.as_mut()
			{
				Some(e) => e.update(gyro, accel),
				None => sim.quaternion(),
			};
			teacher.observe(
				gyro,
				[
					last_applied[0] as f64,
					last_applied[1] as f64,
					last_applied[2] as f64,
					last_applied[3] as f64,
				],
			);
			let cmd = teacher.step_rs(q, gyro, target);
			let pwm = [cmd[0] as f32, cmd[1] as f32, cmd[2] as f32, cmd[3] as f32];
			sim.step(pwm);
			last_applied = pwm;
			let err = sim.attitude_error(None) as f64;
			ep_trace.push(err);
			ep_sum_err += err;
			if t >= tail_start
			{
				tail_sum += err;
				tail_cnt += 1;
			}
			steps_done += 1;
		}
		let mean_err = ep_sum_err / steps_done.max(1) as f64;
		sum_mean_err += mean_err;
		if !diverged && mean_err <= stable_thresh_rad
		{
			n_stable += 1;
		}
		if tail_cnt > 0
		{
			sum_steady += tail_sum / tail_cnt as f64;
			steady_eps += 1;
		}
		traces.push(ep_trace);
	}
	let n = num_episodes.max(1) as f64;
	Ok((
		n_stable as f64 / n,
		(sum_mean_err / n).to_degrees(),
		if steady_eps > 0
		{
			(sum_steady / steady_eps as f64).to_degrees()
		}
		else
		{
			f64::NAN
		},
		traces,
	))
}

#[cfg(test)]
mod rival_plant_tests
{
	use super::*;

	/// SCOPE C STAGE 2 regression (14/08/2026). The rival column is only a
	/// comparison if the rival flies the WNN's task. Before this, the scorer had
	/// no horizontal draws at all: under stage 2 the WNN would fly back from
	/// +/-xy offsets while every classical teacher started on target, and the
	/// resulting table would read as a fair fight. Same failure as the L2 GPU
	/// plant omission (a rival flying a different aircraft) and the same gap
	/// 35b1328d closed for altitude, one channel up.
	///
	/// The assertions are properties, not golden numbers:
	///   - translation OFF  => 3-D position error is NaN, never 0.0, because a
	///     zero would read as a PERFECT hold rather than "never flown";
	///   - translation ON   => Euclidean error >= its own vertical component;
	///   - horizontal armed => strictly worse than undisplaced, which is only
	///     true if the draws actually reached the sim.
	fn score(s2: Option<(Vec<f32>, Vec<f32>)>, translation: bool) -> (f64, f64, f64, f64, f64, f64, f64, f64)
	{
		let eps = 2usize;
		let init_qs: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
		let init_om: Vec<f32> = vec![0.0; 3 * eps];
		let (sx, sy) = s2.unwrap_or((vec![], vec![]));
		let (mass, z0) = (0.0393f32, 0.0f32);
		score_classical_baseline(
			1,
			init_qs,
			init_om,
			300,
			5.0,
			false,
			[0.0; 3],
			0.0,
			0.1,
			[1.0; 4],
			0.0,
			0.0,
			0.0,
			0,
			0.0,
			0,
			0,
			0.0,
			AirframeRs::DEFAULT.arm_length,
			AirframeRs::DEFAULT.k_thrust,
			AirframeRs::DEFAULT.k_drag,
			AirframeRs::DEFAULT.inertia,
			AirframeRs::DEFAULT.gravity,
			AirframeRs::DEFAULT.dt,
			[0.0; 12],
			[0.0; 12],
			0.0,
			0.0,
			0.0,
			0.0,
			false,
			2.0,
			0.1,
			translation,
			0.0,
			if translation { vec![z0; eps] } else { vec![] },
			if translation { vec![0.0; eps] } else { vec![] },
			if translation { vec![mass; eps] } else { vec![] },
			if translation { vec![1.0; eps] } else { vec![] },
			2.0,
			1.0,
			0.25,
			sx,
			sy,
			1.0,
			1.0,
			0.5236,
			0.0,
			false,
			0.0,
			false,
			0,
			0, None, // alt_integral off
			0.0, 0.0, // CTRL-86: actuator extras off
			None, None, 1.0, None, // CTRL-83: stress off; no per-episode lag
			0.0, None, // CTRL-89: jitter off
			false, None, None, // CTRL-92: not privileged, no episode output; CTRL-100: no position sensor
			None, None, "led", None, 1.0, None, None, None, 0.0, // CTRL-119: no trace; CTRL-152: rival flies pos_omega_n
			false, None, None, None, false, // CTRL-172 (ABI 110): no probe options, no flight stack; CTRL-175: no trace-only
			None, // CTRL-204: no fair rival
			false, // CTRL-215: the exact hover thrust
			None, // CTRL-219: no ordinary day
			None,
			0.0, // CTRL-220: no sideways integral
		)
		.map(rival_first8)
		.expect("scorer must accept a well-formed plant")
	}

	#[test]
	fn horizontal_draws_reach_the_rivals_plant()
	{
		let (_, _, _, alt_off, pos_off, _, ..) = score(None, false);
		assert!(
			pos_off.is_nan(),
			"translation off must report NaN position error, not {pos_off} — a 0.0 \
			 would read as a perfect hold in a published table"
		);
		assert_eq!(
			alt_off, 0.0,
			"altitude stays the benign 0.0 for attitude-only callers"
		);

		let (_, _, _, alt_flat, pos_flat, _, ..) = score(None, true);
		assert!(
			pos_flat >= alt_flat - 1e-9,
			"Euclidean error {pos_flat} cannot be below its own vertical component {alt_flat}"
		);

		let (_, _, _, _, pos_disp, _, ..) = score(Some((vec![1.0, -1.0], vec![-1.0, 1.0])), true);
		assert!(
			pos_disp > pos_flat + 0.1,
			"a 1 m displaced start must cost the rival real position error: \
			 displaced {pos_disp} vs undisplaced {pos_flat}. If these are equal the \
			 draws never reached the sim and the rival is flying the easier task."
		);
	}
}

#[cfg(test)]
mod teacher_bank_tests
{
	use super::*;

	/// Every id Teacher::from_id can build must reach a DISTINCT teacher through
	/// the bank. The pre-05/08/2026 bank clamped >2 to PID, so lqi and mpcof both
	/// silently trained against PID and produced bit-identical runs. Asserting on
	/// the discriminant means widening from_id without widening the bank fails
	/// here instead of in six hours of wasted GPU time.
	#[test]
	fn bank_maps_every_id_to_its_own_teacher()
	{
		let af = AirframeRs::DEFAULT;
		let mut bank = TeacherBank::new(af);
		let mut kinds: Vec<String> = Vec::new();
		for id in 0u8..(TEACHER_IDS as u8)
		{
			let t = bank.get_mut(id);
			kinds.push(
				match t
				{
					Teacher::Pid(_) => "pid",
					// DEFAULT carries no cascade gains, so id 0 must still resolve to the
					// legacy single loop here. If this ever reports "pidfw" the fallback
					// that protects the synthetic-plant parity anchors has broken.
					Teacher::PidFw(_) => "pidfw",
					Teacher::Lqr(_) => "lqr",
					Teacher::Mpc(_) => "mpc",
					Teacher::Lqi(_) => "lqi",
					Teacher::MpcOf(_) => "mpcof",
				}
				.to_string(),
			);
		}
		assert_eq!(
			kinds,
			vec!["pid", "lqr", "mpc", "lqi", "mpcof"],
			"TeacherBank remapped an id — ids > 2 used to collapse to PID"
		);
		// And an id from_id genuinely cannot build still falls back to PID.
		assert!(matches!(bank.get_mut(TEACHER_IDS as u8), Teacher::Pid(_)));
	}
}

#[cfg(test)]
mod batch_progress_tests
{
	use super::BatchProgress;

	/// The heartbeat must not deadlock, must join promptly when the batch ends
	/// (it polls in 500ms slices rather than sleeping the whole interval), and
	/// must count every completion. A hung join here would stall EVERY batch.
	#[test]
	fn heartbeat_counts_and_joins_promptly()
	{
		let p = BatchProgress::start_with_interval("test-batch", 4, 1);
		for _ in 0..4
		{
			p.tick();
		}
		// Generous margin: the poll slices are 500ms and the interval is 1s, so
		// 2.6s guarantees at least two emissions even with spawn jitter.
		std::thread::sleep(std::time::Duration::from_millis(2600));
		let emitted = p.emit_count();
		let t0 = std::time::Instant::now();
		p.finish("test-batch", 4);
		assert!(
			emitted >= 2,
			"heartbeat emitted {emitted} lines in 2.6s at a 1s interval — it is not firing"
		);
		assert!(
			t0.elapsed().as_millis() < 900,
			"finish() took {}ms — join is not prompt",
			t0.elapsed().as_millis()
		);
	}

	/// WNN_PROGRESS_SECS=0 disables it entirely: no thread, and finish() is a
	/// no-op that must still be safe to call.
	#[test]
	fn disabled_by_zero_interval()
	{
		let p = BatchProgress::start_with_interval("off", 10, 0);
		p.tick();
		std::thread::sleep(std::time::Duration::from_millis(1200));
		assert_eq!(p.emit_count(), 0, "disabled heartbeat still emitted");
		p.finish("off", 10);
	}
}

#[cfg(test)]
mod d0_hover_anchor_tests
{
	//! D0 PINS (11/09/2026, docs/multi_axis_programme_spec.md §0.6 / §0.9(d)).
	//!
	//! The DAgger label reads "neutral + the student's deviation from its own
	//! anchor". A teacher built at hover h emits h on every motor at level, so the
	//! label must be neutral + (p − h) — for EVERY teacher, at EVERY h. Before D0
	//! that held only for the 0.5-anchored legacy teachers (h = neutral), and
	//! PidFw (h ≈ 0.694 on cf21) labelled +12 levels at L=64 on every level step.
	//! These pins fix the contract on both sides of the switch.
	use super::*;
	use crate::controller::{mix_to_motors_f64, AttitudeSim, WnnController};

	// cf21_brushless (wnn/control/airframe.py): firmware cascade in SI.
	const CF21_ATT: [f64; 12] = [
		6.0, 3.0, 0.0, 0.3490658503988659,
		6.0, 3.0, 0.0, 0.3490658503988659,
		6.0, 1.0, 0.35, 6.283185307179586,
	];
	const CF21_RATE: [f64; 12] = [
		0.03497110216713654, 0.06994220433427308, 0.00043713877708920673, 0.5811946409141117,
		0.03497110216713654, 0.06994220433427308, 0.00043713877708920673, 0.5811946409141117,
		0.02098266130028192, 0.002920087030955901, 0.0, 2.909463863074547,
	];
	const CF21_MASS: f32 = 0.0393;
	const CF21_K_THRUST: f32 = 0.2;
	const CF21_K_DRAG: f32 = 0.00569278844371417;
	const CF21_ARM: f32 = 0.070710678;
	const CF21_INERTIA: [f32; 3] = [3.004e-5, 3.019e-5, 5.304e-5];
	const CF21_G: f32 = 9.81;
	const CF21_HOVER_N: f64 = 0.09638325; // m·g/4
	const LEVEL_Q: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
	const ZERO3: [f32; 3] = [0.0, 0.0, 0.0];
	const ACCEL_LEVEL: [f32; 3] = [0.0, 0.0, 9.81];

	/// A translation training config on the cf21 plant, the D0 switch as given.
	fn cf21_translation_cfg(teacher_hover_mode: u8) -> RewardGatedConfigPacked
	{
		RewardGatedConfigPacked {
			num_rounds: 1, episodes_per_round: 1, steps_per_episode: 10,
			bptt_window: 32, topk_per_neuron: 4, protect_learned: false,
			gate_mode: 0, gate_use_best: false, gate_window: 0,
			gate_quantile: 0.5, gate_running: true, target_source: 0,
			teacher: 4, teacher_schedule: vec![], teacher_blend: vec![],
			keep_best_checkpoint: true, explore_eps: 0.0, explore_scale: 0.1,
			curriculum: false, easy_tilt_deg: 5.0, full_tilt_deg: 5.0,
			dt: 0.001, max_initial_yaw_rad: 0.0,
			max_initial_body_rate: 0.0, max_initial_yaw_rate: 0.0,
			eval_episodes: 1,
			split_tau: 0.1, split_clean_gain: 0.999, split_accum_corr: 0.9,
			split_max_rounds: 5, split_k_start: 1, split_coarse_target: 32,
			split_selective_output: true,
			active_roll: true, active_pitch: true, active_yaw: true,
			dist_enabled: false, dist_tau_bias: [0.0; 3],
			dist_gust_sigma: 0.0, dist_gust_tau_c: 0.1,
			dist_motor_asym: [1.0; 4],
			dist_gyro_sigma: 0.0, dist_gyro_bias_walk: 0.0, dist_accel_sigma: 0.0,
			dist_dropout_prob: 0.0, dist_dropout_len_steps: 0,
			dist_obs_delay_steps: 0, dist_torque_scale_jitter: 0.0,
			expert_drives: false,
			af_arm_length: CF21_ARM, af_k_thrust: CF21_K_THRUST, af_k_drag: CF21_K_DRAG,
			af_inertia: CF21_INERTIA, af_gravity: CF21_G,
			af_pid_att: CF21_ATT, af_pid_rate: CF21_RATE,
			af_pid_out_limit_n: 0.09999847409781033, af_pid_hover_n: CF21_HOVER_N,
			af_pid_attitude_hz: 500.0, af_pid_lpf_hz: 30.0,
			write_priority_err: false, write_err_floor_deg: 0.0,
			translation: true, af_mass: CF21_MASS, mass_jitter: 0.0,
			alt_offset: 0.0, init_vz: 0.0, collective_jitter: 0.0,
			target_altitude: 0.0,
			alt_pd_omega: 2.0, alt_pd_zeta: 1.0, alt_pd_max_delta: 0.25,
			xy_offset: 0.0, lambda_pos: 0.0, lambda_alt: 0.0,
			pos_omega: 1.0, pos_zeta: 1.0, pos_max_tilt_rad: 0.5236,
			teacher_hover_mode,
			motor_lag_s: 0.0,
			imu_specific_force: false, rotor_drag: 0.0, att_err_tilt_ref: false,
			dist_motor_asym_mag: 0.0,
			write_vote: false, vote_share: None, dagger_label_estimate: false,
			init_vxy: 0.0,
			alt_integral: 0,
			motor_lag_down_s: 0.0,
			pwm_min: 0.0,
			anchor_nominal_mass: false,
			train_motor_lag_range: None,
			train_inertia_jitter: 0.0,
			train_latency_ms: None,
			teacher_privileged: false,
			teacher_drop_infeasible: false,
			pos_sensor: None,
			track: None,
			track_att_ref: crate::track_att_ref::TrackAttRef::Led,
			train_tw_tail: None,
			teacher_pos_omega: 0.0,
			train_mass_range: None,
			train_lag_delay_trade: false,
			ordinary_day: None,
		}
	}

	/// sn=0 BINARY delta student (the label_semantics fixture), leak 0.9, dmax 0.1.
	fn delta_student() -> WnnController
	{
		let (levels, bpf, obpn) = (16usize, 3usize, 8usize);
		let mut rng = SmallRng::seed_from_u64(0xD0);
		let frame_bits = 9 * bpf;
		let thresholds: Vec<f32> = (0..frame_bits).map(|_| rng.gen_range(-5.0f32..5.0)).collect();
		let out_conn: Vec<i64> = (0..4 * levels * obpn)
			.map(|_| rng.gen_range(0..frame_bits) as i64)
			.collect();
		WnnController::new_core(
			4, levels, bpf, 1, 0, 0, obpn, thresholds, Vec::new(), out_conn,
			true, 0.1, 0.9, 1.0,
			false, false, false, false, false, false, false, false,
			0.99, 1.0, 0.001, false, 1,
			ram_core::neuron_memory::BINARY, None, None, 0.05, false, 0.30,
			false, false, false, false, false, false, 1,
		)
		.expect("D0 delta student must construct")
	}

	/// The teacher's command at level / zero rates / alt_err 0 / vz 0 through the
	/// stage-1 cascade (the exact call the rollout makes).
	fn level_command(teacher: &mut Teacher, cfg: &RewardGatedConfigPacked) -> [f64; 4]
	{
		let pd = alt_pd_for(cfg).expect("translation cfg builds the altitude PD");
		teacher.reset();
		teacher.step_with_collective(LEVEL_Q, ZERO3, ZERO3, &pd, 0.0, 0.0)
	}

	fn kind(t: &Teacher) -> &'static str
	{
		match t
		{
			Teacher::Pid(_) => "pid",
			Teacher::PidFw(_) => "pidfw",
			Teacher::Lqr(_) => "lqr",
			Teacher::Mpc(_) => "mpc",
			Teacher::Lqi(_) => "lqi",
			Teacher::MpcOf(_) => "mpcof",
		}
	}

	/// (i) Switch ON: the bank's lqr/mpc/lqi/mpcof are built at the derived
	/// nominal hover — the scorer's own derivation — and their level command
	/// re-bases to the label neutral on all four motors.
	#[test]
	fn d0_derived_teachers_label_neutral_at_level()
	{
		let cfg = cf21_translation_cfg(TEACHER_HOVER_DERIVED);
		let af = AirframeRs::from_cfg(&cfg);
		let h = af.teacher_hover.expect("switch ON under translation derives a hover");
		// One derivation, shared with trace_dagger_rivals: √(m_nom·g/4k), m_nom
		// from the firmware's hover_n. cf21: 0.6942.
		assert_eq!(h, nominal_hover_pwm(CF21_HOVER_N, CF21_MASS, CF21_G, CF21_K_THRUST));
		assert!((h - 0.6942).abs() < 1e-3, "cf21 nominal hover must be 0.6942, got {h}");
		assert!((nominal_mass_kg(CF21_HOVER_N, 0.0, CF21_G) - CF21_MASS).abs() < 1e-6);
		let mut bank = TeacherBank::new(af);
		for id in 1u8..=4
		{
			let t = bank.get_mut(id);
			assert_eq!(t.hover(), h, "{} must be BUILT at the derived hover", kind(t));
			let p = level_command(t, &cfg);
			let raw = teacher_label_f32(p, None);
			let label = teacher_label_f32(
				p,
				Some(LabelRebase { hover_teacher: h, neutral: 0.5 }),
			);
			for m in 0..4
			{
				assert!(
					(label[m] - 0.5).abs() < 1e-6,
					"{} motor {m}: level label must be neutral, got {} (raw pwm {})",
					kind(t), label[m], raw[m]
				);
				// The un-rebased pwm is the +12-level label the naive fix would ship.
				assert!(
					raw[m] - 0.5 > 12.0 / 64.0 - 1e-3,
					"{} raw level pwm {} is not ≈ hover", kind(t), raw[m]
				);
			}
		}
	}

	/// (ii) PidFw (id 0) sits at the firmware's true hover on BOTH paths and is
	/// therefore the case that is broken TODAY: its raw level pwm is +12 levels
	/// at L=64. Re-based on its own hover it labels neutral.
	#[test]
	fn d0_pidfw_labels_neutral_at_level()
	{
		let cfg = cf21_translation_cfg(TEACHER_HOVER_DERIVED);
		let mut bank = TeacherBank::new(AirframeRs::from_cfg(&cfg));
		let t = bank.get_mut(0);
		assert_eq!(kind(t), "pidfw", "cascade gains supplied ⇒ id 0 is PidFw");
		let h = t.hover();
		// CTRL-173 (ABI 114): the firmware cascade's hover is f32 (its mixer's own clamp-and-sqrt).
		assert!((h - (CF21_HOVER_N / CF21_K_THRUST as f64).sqrt()).abs() < 1e-7);
		let p = level_command(t, &cfg);
		let raw = teacher_label_f32(p, None);
		let label = teacher_label_f32(p, Some(LabelRebase { hover_teacher: h, neutral: 0.5 }));
		for m in 0..4
		{
			assert!((label[m] - 0.5).abs() < 1e-6, "PidFw motor {m}: level label {} != neutral", label[m]);
			let levels_off = ((raw[m] - 0.5) * 64.0).floor();
			assert!(
				levels_off >= 12.0,
				"PidFw raw level label is {levels_off} levels off at L=64 (expected ≥ 12)"
			);
		}
	}

	/// (iii) --dagger-label-delta: with the switch ON the delta label is 0 at
	/// level for a student parked at its OWN anchor (collective jitter included),
	/// and the legacy coordinates label the same state "descend".
	#[test]
	fn d0_delta_label_is_zero_at_level_on_own_anchor()
	{
		let cfg = cf21_translation_cfg(TEACHER_HOVER_DERIVED);
		let af = AirframeRs::from_cfg(&cfg);
		let mut bank = TeacherBank::new(af);
		let t = bank.get_mut(4);
		let h = t.hover();
		let p = level_command(t, &cfg);
		let mut c = delta_student();
		c.set_dagger_label_delta(true);
		// The episode's TRUE hover carries +5% collective jitter: the student's
		// anchor and the teacher's hover deliberately differ.
		let anchor = (h * 1.05) as f32;
		c.reset(0.0);
		c.set_collective_anchor(anchor);
		let emitted = c.step(ZERO3, ACCEL_LEVEL, ZERO3)[0];
		assert!((emitted - anchor).abs() < 1e-6, "untrained student must sit on its anchor");
		let rebase = label_rebase_for(&cfg, &c, t);
		assert!(rebase.is_some(), "translation + switch ON + delta student ⇒ re-base");
		let label = teacher_label_f32(p, rebase);
		let base = rebased_label_base(c.label_baselines(), &c, rebase);
		for m in 0..4
		{
			assert!((label[m] - 0.5).abs() < 1e-6, "label motor {m} = {}", label[m]);
			assert!((base[m] - 0.5).abs() < 1e-6, "baseline motor {m} = {}", base[m]);
			assert!(
				(label[m] - base[m]).abs() < 1e-6,
				"delta label must be 0 at level: {}", label[m] - base[m]
			);
		}
		// Legacy coordinates on the same state: p − leaked_baseline ≈ h − 1.05h < 0,
		// more than a grid step below zero — the "max descend" of §0.9(c).
		let raw = teacher_label_f32(p, None);
		let raw_base = rebased_label_base(c.label_baselines(), &c, None);
		assert!(
			raw[0] - raw_base[0] < -1.0 / 64.0,
			"legacy delta label {} is not 'descend'", raw[0] - raw_base[0]
		);
		// End to end: a window of level labels teaches nothing that moves the
		// student off its anchor.
		let n = 8;
		let _ = c.bptt_train_window(
			vec![ZERO3; n], vec![ACCEL_LEVEL; n], vec![ZERO3; n], vec![label; n],
			4, true, false, None, 0.0, None, false, 0.0, None, Some(vec![base; n]), None,
		);
		c.reset(0.0);
		c.set_collective_anchor(anchor);
		let after = c.step(ZERO3, ACCEL_LEVEL, ZERO3)[0];
		assert!(
			(after - anchor).abs() < 1e-6,
			"level labels must leave the student on its anchor, got {after}"
		);
	}

	/// (iv) Switch OFF reproduces today EXACTLY: legacy 0.5 teachers, no re-base,
	/// label and baseline pass through untouched (bit-for-bit). Switch ON without
	/// translation is equally inert.
	#[test]
	fn d0_switch_off_is_legacy_identity()
	{
		let cfg = cf21_translation_cfg(TEACHER_HOVER_LEGACY);
		let af = AirframeRs::from_cfg(&cfg);
		assert_eq!(af.teacher_hover, None);
		let mut bank = TeacherBank::new(af);
		for id in 1u8..=4
		{
			assert_eq!(bank.get_mut(id).hover(), 0.5, "legacy id {id} must be from_id's 0.5");
		}
		let c = delta_student();
		assert_eq!(label_rebase_for(&cfg, &c, bank.get_mut(4)), None);
		let mut off_translation = cf21_translation_cfg(TEACHER_HOVER_DERIVED);
		off_translation.translation = false;
		assert_eq!(AirframeRs::from_cfg(&off_translation).teacher_hover, None);
		assert_eq!(label_rebase_for(&off_translation, &c, bank.get_mut(4)), None);
		// Raw pass-through: exactly the f32 cast the pre-D0 rollout did, including
		// p < 0.25 where neutral + (p − 0.5) would NOT round back to p.
		let p = [0.1f64, 0.2, 0.6942, 0.93];
		assert_eq!(
			teacher_label_f32(p, None),
			[0.1f64 as f32, 0.2f64 as f32, 0.6942f64 as f32, 0.93f64 as f32]
		);
		let base = [0.71f32, 0.72, 0.73, 0.74];
		assert_eq!(rebased_label_base(base, &c, None), base);
		// And the switch ON with a delta student under translation IS armed —
		// the pins above are not passing vacuously.
		assert!(label_rebase_for(&cf21_translation_cfg(TEACHER_HOVER_DERIVED), &c, bank.get_mut(4)).is_some());
	}


	/// Stale-altitude-features fix (11/09/2026): the rollout records, per step,
	/// the vertical/horizontal observation the student was addressed on, aligned
	/// with gyros, so every replay can re-apply it. Before the fix TrajectoryRs
	/// carried no such stream and the replay reused the last live value.
	#[test]
	fn rollout_records_the_vertical_obs_per_step()
	{
		let mut cfg = cf21_translation_cfg(TEACHER_HOVER_DERIVED);
		cfg.alt_offset = 0.3; // start off-altitude so alt_err/vz actually move
		cfg.steps_per_episode = 200; // the D0 fixture flies 10 steps; the stream needs room to move
		let hover = AirframeRs::from_cfg(&cfg).teacher_hover.unwrap();
		let mut teacher = Teacher::from_id_with_hover(
			4, cfg.dt as f32, cfg.af_arm_length, cfg.af_k_thrust, cfg.af_k_drag,
			cfg.af_inertia, cfg.af_gravity, hover,
		);
		let mut sim = AttitudeSim::new(
			cfg.dt as f32, cfg.af_arm_length, cfg.af_k_thrust, cfg.af_k_drag,
			cfg.af_inertia, cfg.af_gravity,
		);
		// A student with the three vertical features ON (12 features).
		let (levels, bpf, obpn) = (16usize, 3usize, 8usize);
		let mut rng = SmallRng::seed_from_u64(0xA17);
		let frame_bits = 12 * bpf;
		let thresholds: Vec<f32> = (0..frame_bits).map(|_| rng.gen_range(-5.0f32..5.0)).collect();
		let out_conn: Vec<i64> = (0..4 * levels * obpn)
			.map(|_| rng.gen_range(0..frame_bits) as i64)
			.collect();
		let mut c = WnnController::new_core(
			4, levels, bpf, 1, 0, 0, obpn, thresholds, Vec::new(), out_conn,
			true, 0.1, 0.9, 1.0,
			false, false, false, false, false, false, false, false,
			0.99, 1.0, 0.001, false, 1,
			ram_core::neuron_memory::BINARY, None, None, 0.05, false, 0.30,
			true, true, true, false, false, false, 1,
		)
		.expect("vertical student must construct");
		let traj = rollout_and_label_rs(&mut c, &mut teacher, &mut sim, &cfg, 0.0873, &mut rng, ZERO3);
		assert!(traj.steps > 10, "rollout too short to test ({} steps)", traj.steps);
		assert_eq!(traj.vert_obs.len(), traj.gyros.len(), "vert_obs must be aligned with gyros");
		assert_eq!(traj.horiz_obs.len(), traj.gyros.len(), "horiz_obs must be aligned with gyros");
		// The collective is the episode's commanded fraction (constant, non-zero) —
		// proof the stream is the LIVE observation, not the zero default.
		let coll = traj.vert_obs[0][0];
		assert!(coll > 0.1, "collective_cmd must be recorded, got {coll}");
		assert!(traj.vert_obs.iter().all(|v| (v[0] - coll).abs() < 1e-6));
		// alt_err starts at the offset and moves — the stream VARIES across steps
		// (the stale bug replayed one value for every record).
		let alts: Vec<f32> = traj.vert_obs.iter().map(|v| v[1]).collect();
		let (mn, mx) = alts.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
		// 200 steps at dt 1 ms is 0.2 s: the altitude PD moves the vehicle by a
		// fraction of a millimetre — enough for per-step values to DIFFER, which is
		// the property the stale bug lacked (one value for every record).
		assert!(mx > mn, "alt_err must vary across steps (min {mn}, max {mx})");
		// And the replay consumes it: the BPTT window trains with the stream and
		// refuses without it (guard) — the controller has the features on.
		let (_sw, ow) = train_on_trajectory_rs(&mut c, &traj, &cfg);
		assert!(ow > 0, "the replay wrote nothing from a recorded stream");
	}
	/// DIAGNOSTIC (13/09/2026, ignored — ~60 s, prints): does an obs_pwm
	/// student's DEPLOY visit addresses its DAgger training wrote? Mini-DAgger on
	/// the cf21 translation plant, then replay the student's own final trajectory
	/// through step() with the recorded stream restored and count EMPTY output
	/// reads (address misses). Run with `-- --ignored --nocapture`.
	#[test]
	#[ignore = "diagnostic: obs_pwm deploy address-miss rate after a mini-DAgger; prints, ~60 s; --nocapture"]
	fn diag_obs_pwm_deploy_miss_rate()
	{
		for obs_pwm in [false, true]
		{
			let mut cfg = cf21_translation_cfg(TEACHER_HOVER_DERIVED);
			cfg.steps_per_episode = 400;
			let hover = AirframeRs::from_cfg(&cfg).teacher_hover.unwrap();
			let mut teacher = Teacher::from_id_with_hover(
				4, cfg.dt as f32, cfg.af_arm_length, cfg.af_k_thrust, cfg.af_k_drag,
				cfg.af_inertia, cfg.af_gravity, hover,
			);
			let mut sim = AttitudeSim::new(
				cfg.dt as f32, cfg.af_arm_length, cfg.af_k_thrust, cfg.af_k_drag,
				cfg.af_inertia, cfg.af_gravity,
			);
			let (levels, bpf, obpn) = (16usize, 4usize, 24usize);
			let nf = 9 + if obs_pwm { 4 } else { 0 };
			let mut rng = SmallRng::seed_from_u64(0xB0B);
			let frame_bits = nf * bpf;
			let mut thresholds = Vec::with_capacity(frame_bits);
			for f in 0..nf
			{
				let (lo, hi) = match f
				{
					0..=2 => (-3.0f32, 3.0f32),
					3..=5 => (-12.0, 12.0),
					6..=8 => (-0.1, 0.1),
					_ => (hover as f32 - 0.02, hover as f32 + 0.02),
				};
				for b in 0..bpf
				{
					thresholds.push(lo + (hi - lo) * (b as f32 + 0.5) / bpf as f32);
				}
			}
			let out_conn: Vec<i64> = (0..4 * levels * obpn)
				.map(|_| rng.gen_range(0..frame_bits) as i64)
				.collect();
			let mut c = WnnController::new_core(
				4, levels, bpf, 1, 0, 0, obpn, thresholds, Vec::new(), out_conn,
				true, 0.05, 0.95, 1.0,
				false, false, false, false, false, obs_pwm, false, false,
				0.99, 1.0, 0.001, false, 1,
				ram_core::neuron_memory::BINARY, None, None, 0.05, false, 0.30,
				false, false, false, false, false, false, 1,
			)
			.expect("student must construct");
			let mut last = None;
			for _round in 0..6
			{
				let traj = rollout_and_label_rs(&mut c, &mut teacher, &mut sim, &cfg, 0.0873, &mut rng, ZERO3);
				let (_sw, ow) = train_on_trajectory_rs(&mut c, &traj, &cfg);
				assert!(ow > 0);
				last = Some(traj);
			}
			let traj = last.unwrap();
			let mean_err: f32 = traj.att_errs.iter().sum::<f32>() / traj.att_errs.len().max(1) as f32;
			// Replay the student's own last trajectory through step() with the
			// recorded observation restored — the addresses deploy visited.
			c.reset(traj.init_yaw);
			let coll = traj.vert_obs.first().map(|v| v[0]).unwrap_or(hover as f32);
			c.set_collective_anchor(coll);
			let n_out = 4 * levels;
			let mut miss_total = 0usize;
			let mut miss_first50 = 0usize;
			for t in 0..traj.steps
			{
				if obs_pwm
				{
					let d = traj.pwm_dev[t];
					c.set_pwm_accumulator([d[0] + coll, d[1] + coll, d[2] + coll, d[3] + coll]);
				}
				let _ = c.step(traj.gyros[t], traj.accels[t], traj.targets[t]);
				let m = c.last_output_empty_count();
				miss_total += m;
				if t < 50
				{
					miss_first50 += m;
				}
			}
			let frac = miss_total as f32 / (traj.steps * n_out) as f32;
			let frac50 = miss_first50 as f32 / (50.min(traj.steps) * n_out) as f32;
			eprintln!(
				"[diag obs_pwm={obs_pwm}] steps={} mean_att_err={:.1}° pwm_dev[0]={:?} pwm_dev[last]={:?} miss_frac={frac:.3} miss_first50={frac50:.3}",
				traj.steps,
				mean_err.to_degrees(),
				traj.pwm_dev.first(),
				traj.pwm_dev.last(),
			);
		}
	}
	/// (v) mpcof observer: built at the nominal hover, a student applying a torque
	/// AT that hover produces a model residual of ≈ 0 — no self-attribution. The
	/// legacy 0.5-built observer books ~39% of the student's own action as
	/// disturbance (b(0.694)/b(0.5) = 1.39 on a pwm² plant).
	#[test]
	fn d0_mpcof_observer_no_self_attribution_at_nominal_hover()
	{
		let cfg = cf21_translation_cfg(TEACHER_HOVER_DERIVED);
		let h = AirframeRs::from_cfg(&cfg).teacher_hover.unwrap();
		let build = |hover: f64| {
			Teacher::from_id_with_hover(
				4, cfg.dt as f32, cfg.af_arm_length, cfg.af_k_thrust, cfg.af_k_drag,
				cfg.af_inertia, cfg.af_gravity, hover,
			)
		};
		let ratio = |teacher: &mut Teacher| -> f64 {
			let u = 0.05;
			let mut sim = AttitudeSim::new(
				cfg.dt as f32, cfg.af_arm_length, cfg.af_k_thrust, cfg.af_k_drag,
				cfg.af_inertia, cfg.af_gravity,
			);
			sim.reset(Some(LEVEL_Q), Some(ZERO3));
			teacher.reset();
			// The STUDENT flies at the nominal hover (its anchor) with a roll command.
			let applied = mix_to_motors_f64(h, u, 0.0, 0.0);
			let mut last = [h; 4];
			for _ in 0..200
			{
				let (gyro, _) = sim.read_imu();
				teacher.observe(gyro, last);
				sim.step([applied[0] as f32, applied[1] as f32, applied[2] as f32, applied[3] as f32]);
				last = applied;
			}
			let dhat = teacher.integrals()[0] as f64;
			let b = teacher.i_clamps()[0] as f64 / 0.2; // i_clamps = b·ff_clamp(0.2)
			dhat / (b * u)
		};
		let on = ratio(&mut build(h));
		let off = ratio(&mut build(0.5));
		assert!(
			on.abs() < 0.03,
			"derived-hover observer attributes {on:.3}·b·u of the student's own action"
		);
		assert!(off > 0.25, "legacy observer should book ≈0.39·b·u as disturbance, got {off:.3}");
	}
}

#[cfg(test)]
mod motor_lag_axis_f_tests
{
	//! AXIS F PINS (19/09/2026, docs/multi_axis_programme_spec.md §3-F, §5.1 #11).
	//!
	//! The lag model itself is pinned in controller.rs (motor_lag_off_is_bit_identical,
	//! motor_lag_matches_molchanov_settling_time) and its Metal twin in
	//! metal_controller.rs (parity_motor_lag_quad). What was missing — and what
	//! these pin — is the PLUMBING: that ONE field reaches the training rollout,
	//! the per-round eval and the classical baselines, that 0.0 leaves the anchor
	//! plant untouched, and that a non-zero value actually changes the trajectory
	//! (a plumbed-but-dead parameter passes every parity test trivially).
	use super::*;
	use crate::controller::{AttitudeSim, WnnController};

	const STEPS: usize = 300;
	const T_NOMINAL: f32 = 0.15; // Molchanov nominal 2% settling time (τ = 37.5 ms)

	/// A deterministic, non-hover PWM sequence: varying enough that a filtered
	/// command differs from the raw one on every step after the first.
	fn pwm_at(t: usize) -> [f32; 4]
	{
		let s = (t as f32 * 0.07).sin() * 0.2;
		let c = (t as f32 * 0.05).cos() * 0.15;
		[0.5 + s, 0.5 - s, 0.5 + c, 0.5 - c]
	}

	fn drive(sim: &mut AttitudeSim) -> Vec<u32>
	{
		sim.reset(Some([0.98, 0.1, 0.1, 0.05]), Some([0.3, -0.2, 0.1]));
		let mut bits = Vec::with_capacity(STEPS * 7);
		for t in 0..STEPS
		{
			sim.step(pwm_at(t));
			let q = sim.quaternion();
			let (g, _) = sim.read_imu();
			bits.extend(q.iter().chain(g.iter()).map(|x| x.to_bits()));
		}
		bits
	}

	/// (1) The anchor: AirframeRs::sim() at motor_lag_s = 0.0 is BIT-IDENTICAL to a
	/// raw AttitudeSim::new on the same plant — set_motor_lag is never called. This
	/// is the R9 pin's Rust half (the Python half is the pre/post-wheel smoke).
	#[test]
	fn motor_lag_zero_sim_is_bit_identical()
	{
		let af = AirframeRs::DEFAULT;
		assert_eq!(af.motor_lag_s, 0.0, "DEFAULT airframe must be lag-free");
		let mut via_af = af.sim();
		let mut raw = AttitudeSim::new(
			af.dt,
			af.arm_length,
			af.k_thrust,
			af.k_drag,
			af.inertia,
			af.gravity,
		);
		assert_eq!(via_af.motor_lag(), 0.0);
		assert_eq!(drive(&mut via_af), drive(&mut raw), "lag 0.0 must not touch the plant");
	}

	/// (2) Dead-plumbing check at the sim level: a non-zero field reaches the sim
	/// and changes the trajectory.
	#[test]
	fn motor_lag_on_changes_sim_trajectory()
	{
		let af = AirframeRs {
			motor_lag_s: T_NOMINAL,
			..AirframeRs::DEFAULT
		};
		let mut lagged = af.sim();
		assert_eq!(lagged.motor_lag(), T_NOMINAL, "sim() must arm the lag");
		let mut raw = AirframeRs::DEFAULT.sim();
		assert_ne!(drive(&mut lagged), drive(&mut raw), "lag {T_NOMINAL} left the trajectory unchanged");
	}

	/// The attitude-only anchor training config on the synthetic plant (the
	/// pre-airframe defaults), legacy PID teacher, one DAgger round.
	fn anchor_cfg(motor_lag_s: f32) -> RewardGatedConfigPacked
	{
		let af = AirframeRs::DEFAULT;
		RewardGatedConfigPacked {
			num_rounds: 1, episodes_per_round: 2, steps_per_episode: STEPS,
			bptt_window: 32, topk_per_neuron: 4, protect_learned: false,
			gate_mode: 0, gate_use_best: false, gate_window: 0,
			gate_quantile: 0.5, gate_running: true, target_source: 0,
			teacher: 0, teacher_schedule: vec![], teacher_blend: vec![],
			keep_best_checkpoint: true, explore_eps: 0.0, explore_scale: 0.1,
			curriculum: false, easy_tilt_deg: 8.0, full_tilt_deg: 8.0,
			dt: af.dt as f64, max_initial_yaw_rad: 0.3,
			max_initial_body_rate: 0.5, max_initial_yaw_rate: 0.3,
			eval_episodes: 2,
			split_tau: 0.1, split_clean_gain: 0.999, split_accum_corr: 0.9,
			split_max_rounds: 5, split_k_start: 1, split_coarse_target: 32,
			split_selective_output: true,
			active_roll: true, active_pitch: true, active_yaw: true,
			dist_enabled: false, dist_tau_bias: [0.0; 3],
			dist_gust_sigma: 0.0, dist_gust_tau_c: 0.1,
			dist_motor_asym: [1.0; 4],
			dist_gyro_sigma: 0.0, dist_gyro_bias_walk: 0.0, dist_accel_sigma: 0.0,
			dist_dropout_prob: 0.0, dist_dropout_len_steps: 0,
			dist_obs_delay_steps: 0, dist_torque_scale_jitter: 0.0,
			expert_drives: false,
			af_arm_length: af.arm_length, af_k_thrust: af.k_thrust, af_k_drag: af.k_drag,
			af_inertia: af.inertia, af_gravity: af.gravity,
			af_pid_att: [0.0; 12], af_pid_rate: [0.0; 12],
			af_pid_out_limit_n: 0.0, af_pid_hover_n: 0.0,
			af_pid_attitude_hz: 0.0, af_pid_lpf_hz: 0.0,
			write_priority_err: false, write_err_floor_deg: 0.0,
			translation: false, af_mass: 0.0, mass_jitter: 0.0,
			alt_offset: 0.0, init_vz: 0.0, collective_jitter: 0.0,
			target_altitude: 0.0,
			alt_pd_omega: 2.0, alt_pd_zeta: 1.0, alt_pd_max_delta: 0.25,
			xy_offset: 0.0, lambda_pos: 0.0, lambda_alt: 0.0,
			pos_omega: 1.0, pos_zeta: 1.0, pos_max_tilt_rad: 0.5236,
			teacher_hover_mode: 0,
			motor_lag_s,
			imu_specific_force: false, rotor_drag: 0.0, att_err_tilt_ref: false,
			dist_motor_asym_mag: 0.0,
			write_vote: false, vote_share: None, dagger_label_estimate: false,
			init_vxy: 0.0,
			alt_integral: 0,
			motor_lag_down_s: 0.0,
			pwm_min: 0.0,
			anchor_nominal_mass: false,
			train_motor_lag_range: None,
			train_inertia_jitter: 0.0,
			train_latency_ms: None,
			teacher_privileged: false,
			teacher_drop_infeasible: false,
			pos_sensor: None,
			track: None,
			track_att_ref: crate::track_att_ref::TrackAttRef::Led,
			train_tw_tail: None,
			teacher_pos_omega: 0.0,
			train_mass_range: None,
			train_lag_delay_trade: false,
			ordinary_day: None,
		}
	}

	/// sn=0 QUAD student, 9 base features (the smallest controller the trainer
	/// accepts), deterministic connectivity.
	fn student(seed: u64) -> WnnController
	{
		let (levels, bpf, obpn) = (8usize, 3usize, 6usize);
		let mut rng = SmallRng::seed_from_u64(seed);
		let frame_bits = 9 * bpf;
		let thresholds: Vec<f32> = (0..frame_bits).map(|_| rng.gen_range(-5.0f32..5.0)).collect();
		let out_conn: Vec<i64> = (0..4 * levels * obpn)
			.map(|_| rng.gen_range(0..frame_bits) as i64)
			.collect();
		WnnController::new_core(
			4, levels, bpf, 1, 0, 0, obpn, thresholds, Vec::new(), out_conn,
			false, 0.1, 0.9, 1.0,
			false, false, false, false, false, false, false, false,
			0.99, 1.0, 0.001, false, 1,
			ram_core::neuron_memory::QUAD_WEIGHTED, None, None, 0.05, false, 0.30,
			false, false, false, false, false, false, 1,
		)
		.expect("axis-F student must construct")
	}

	fn train(motor_lag_s: f32) -> (Vec<f64>, Vec<f64>, Vec<f64>)
	{
		let cfg = anchor_cfg(motor_lag_s);
		assert_eq!(
			AirframeRs::from_cfg(&cfg).motor_lag_s, motor_lag_s,
			"from_cfg must carry the packed field into the plant"
		);
		let mut c = student(0xAF);
		let st = dagger_train_inplace_rs(&mut c, &cfg, [0.0; 3], 0x1A6);
		(st.iter_mean_err_deg, st.iter_mean_episode_reward, st.iter_fitness)
	}

	/// (3) TRAINING ROLLOUT: lag 0.0 is deterministic and carries no hidden state
	/// (two runs bit-identical); lag ON changes what the student trains and
	/// evals on. The second half is the trainer-gap check: before this field
	/// existed, `dagger_train_inplace_rs` could not be made to fly a lagged plant
	/// at all, so a lagged cohort would have trained lag-free.
	#[test]
	fn motor_lag_reaches_the_training_rollout()
	{
		let a = train(0.0);
		let b = train(0.0);
		assert_eq!(a, b, "lag 0.0 training must be bit-reproducible");
		let lagged = train(T_NOMINAL);
		assert!(
			a.0[0].is_finite() && lagged.0[0].is_finite(),
			"round-0 mean err must be finite (a={:?}, lagged={:?})", a.0, lagged.0
		);
		assert_ne!(
			a, lagged,
			"lag {T_NOMINAL} produced identical training stats to lag 0.0 — the field is \
			 not reaching the training rollout (err {:?} vs {:?})",
			a.0, lagged.0
		);
	}

	/// Bit patterns of the 6-tuple — the position error is NaN off-translation
	/// (by design: never a fake 0.0 hold), so `==` on the floats would fail.
	fn bits6(t: (f64, f64, f64, f64, f64, f64, f64, f64)) -> [u64; 6]
	{
		[t.0.to_bits(), t.1.to_bits(), t.2.to_bits(), t.3.to_bits(), t.4.to_bits(), t.5.to_bits()]
	}

	fn baseline(teacher_id: u8, motor_lag_s: f32) -> (f64, f64, f64, f64, f64, f64, f64, f64)
	{
		// Tilted starts, so the rival has a transient the lag can shape.
		let init_qs: Vec<f32> = vec![0.98, 0.15, 0.1, 0.0, 0.97, -0.12, 0.18, 0.05];
		let init_om: Vec<f32> = vec![0.3, -0.2, 0.1, -0.25, 0.3, -0.05];
		let af = AirframeRs::DEFAULT;
		score_classical_baseline(
			teacher_id, init_qs, init_om, STEPS, 5.0,
			false, [0.0; 3], 0.0, 0.1, [1.0; 4], 0.0, 0.0, 0.0, 0, 0.0, 0, 0, 0.0,
			af.arm_length, af.k_thrust, af.k_drag, af.inertia, af.gravity, af.dt,
			[0.0; 12], [0.0; 12], 0.0, 0.0, 0.0, 0.0,
			false, 2.0, 0.1,
			false, 0.0, vec![], vec![], vec![], vec![],
			2.0, 1.0, 0.25, vec![], vec![], 1.0, 1.0, 0.5236,
			motor_lag_s, false, 0.0, false, 0, 0, None, 0.0, 0.0, None, None, 1.0, None, // CTRL-83: stress off; no per-episode lag
			0.0, None, // CTRL-89: jitter off
			false, None, None, // CTRL-92: not privileged, no episode output; CTRL-100: no position sensor
			None, None, "led", None, 1.0, None, None, None, 0.0, // CTRL-119: no trace; CTRL-152: rival flies pos_omega_n
			false, None, None, None, false, // CTRL-172 (ABI 110): no probe options, no flight stack; CTRL-175: no trace-only
			None, // CTRL-204: no fair rival
			false, // CTRL-215: the exact hover thrust
			None, // CTRL-219: no ordinary day
			None,
			0.0, // CTRL-220: no sideways integral
		)
		.map(rival_first8)
		.expect("baseline scores")
	}

	/// (4) CLASSICAL BASELINES fly the lag too — for every teacher id, since the
	/// axis's read is whether the WNN degrades MORE than the classicals. lag 0.0
	/// is reproducible; lag ON moves the rival's error.
	#[test]
	fn motor_lag_reaches_the_classical_baselines()
	{
		for id in 0u8..=4
		{
			let a = baseline(id, 0.0);
			assert_eq!(bits6(a), bits6(baseline(id, 0.0)), "teacher {id}: lag 0.0 must be reproducible");
			let l = baseline(id, T_NOMINAL);
			assert!(
				(a.1 - l.1).abs() > 1e-9,
				"teacher {id}: lag {T_NOMINAL} did not change the rival's err ({} vs {}) — \
				 score_classical_baseline is not applying it",
				a.1, l.1
			);
		}
	}
}
