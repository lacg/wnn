#include <metal_stdlib>
using namespace metal;

// CTRL-173 (ABI 114): STRICT FP for the whole file — no FMA contraction (Rust never contracts an
// f32 `a * b + c`). The library compiles with fast-math OFF (metal_controller.rs
// rollout_compile_options), so divide / sqrt are correctly rounded IEEE ops.
#pragma METAL fp contract(off)

// =============================================================================
// controller_rollout.metal — GPU-batched closed-loop drone-attitude eval.
//
// One thread = one (genome g, episode e) rollout, run for P.steps timesteps.
// Faithful f32 port of controller.rs: AttitudeSim (RK4 rigid-body dynamics) +
// WnnController::step (thermometer encode + K-window + sparse 2-layer lookup +
// Strategy-5 QSR decode) + run_episode reward. Cell lookups reuse the existing
// SparseGpuExport sorted-array + binary-search pattern (sparse_forward.metal).
//
// Only ABSOLUTE-PWM mode is implemented (delta_control=false) — the locked C1/C2
// substrate. Memory cells default to QSR EMPTY=2 (→ weight 0.75) when an address
// was never trained, matching read_cell.
//
// Parity note: since CTRL-173 (ABI 114) the closed-loop rollout is BIT-IDENTICAL to the
// CPU scorer per step (ctrl173_strict_fp_tests.rs): strict compile (no fast-math, no FP
// contraction), the shared wnn_det_* transcendentals, and the CPU's op order. Keep it so:
// never call a metal:: transcendental or vector builtin on the flown path without its CPU twin.
// (Before ABI 114 parity was only statistical, and rare episodes forked.)
// =============================================================================

constant uint NUM_FEATURES = 9u;	// base raw sensors (gyro+accel+target)
// Thread-private feature capacity. Was 21 (9 base + 8 H2 + 4 pwm) — but the
// stage-1/2 channels (vert 3 + horiz 4), the yaw pair and d̂ grew the production
// vector to 26, and the kernels wrote sensors[21..25] PAST the array (Metal
// thread-private out-of-bounds: silent, undefined) since stage 2. Found
// 06/11/2026 (abi32_tests::diag_prod_feature_ablation_cpu_vs_gpu). 40 covers
// the widest legal set (9 + 2 tilt + 6 per-axis + 8 pwm + 2 yaw + 3 d̂ + 7 xyz).
// The host refuses anything wider (kernel_feature_dims_ok).
// ABI 101 (CTRL-157): 40 -> 48 — the tracking base carries 37 rows and the 4 mid twins take it to 41.
constant uint MAX_FEATURES = 48u;
// The K-window ring: the host refuses window × num_features above it.
// ABI 102 (CTRL-160): 168 (8 × 21) -> 192 = MAX_FEATURES × the production window 4, so every
// layout MAX_FEATURES admits also fits the ring (43 rows × 4 = 172 did not).
constant uint MAX_RING_FLOATS = 192u;

// Compile-time maxima for thread-private arrays (host asserts runtime <= these).
// MAX_STATE_NEURONS bumped 32→64 (09/07/2026): the NEURONS GA grows state_neurons to
// 4×grid_max (=64 for grid_max 16). At 32 the thread-private prev_state/new_state arrays
// OVERFLOWED for sn>32 → UB → zero/garbage metrics + adjacent-thread corruption (the
// whole-batch-zeros / 0-viable stall). The host now also guards sn>MAX → CPU fallback.
#define MAX_STATE_NEURONS 64
#define MAX_WINDOW 8
#define MAX_INTEGRALS 7 // tilt_i + 3×peraxis_i + yaw_err_i + 2 × xt pos-I (CTRL-131, slots 5/6)
#define MAX_ROTORS 8		// overactuated Phase 1 (octo-X is the widest preset)
// Thread-local PID state slots. The legacy single loop uses [0..3); the firmware
// cascade uses all 23 (layout documented at pidfw_pid).
#define PIDFW_STATE 23

// ---- Overactuated Phase 1 (docs/OVERACTUATED_RESIDUAL_DESIGN.md) ----------
// N-rotor geometry via FUNCTION CONSTANTS: one kernel source, the compiler
// specializes per airframe at pipeline creation. When the constants are not
// set (all existing Rust pipelines), USE_GEOMETRY=false dead-strips the
// generic path and the quad torque block below stays bit-identical.
constant bool FC_HAS_GEOMETRY [[function_constant(0)]];
constant uint FC_NUM_ROTORS [[function_constant(1)]];
constant bool USE_GEOMETRY = is_function_constant_defined(FC_HAS_GEOMETRY) ? FC_HAS_GEOMETRY : false;
constant uint NUM_ROTORS = is_function_constant_defined(FC_NUM_ROTORS) ? FC_NUM_ROTORS : 4u;
// CTRL-38 (ABI 41): the cascade input blocks live in their OWN specialization
// (FC_CASCADE_OBS=true, ControllerRolloutEvaluator::cascade_obs_pipeline); the
// default and geometry pipelines leave it undefined ⇒ false ⇒ dead-stripped. Found
// the hard way: a runtime-gated (never taken) append inside derive_features moved
// the default pipeline's fast-math codegen (abi38_gpu_pidfw_residual_rows pin), so
// the blocks are written by cas_step OUTSIDE derive_features and behind this
// constant — derive_features is byte-for-byte the ABI-40 text.
constant bool FC_CASCADE_OBS [[function_constant(2)]];
constant bool CAS_OBS = is_function_constant_defined(FC_CASCADE_OBS) ? FC_CASCADE_OBS : false;
// CTRL-46 (ABI 46): the Mahony-bias predictor block (att_bias_pred.rs) lives in its own
// specialization for the same reason (FC_ATT_BIAS_PRED=true; every other pipeline
// leaves it undefined ⇒ dead-stripped ⇒ the ABI-45 codegen).
constant bool FC_ATT_BIAS_PRED [[function_constant(3)]];
constant bool ABP = is_function_constant_defined(FC_ATT_BIAS_PRED) ? FC_ATT_BIAS_PRED : false;
// L2y' of block 10 (ABI 52, --obs-yaw-trim-err-p): the proportional yaw inputs carry
// yaw_err − κ·cresid_z while the yaw integrals keep the raw heading error. The shift
// sits INSIDE derive_features, so it lives in its own specialization (FC_YAW_TRIM_P=true,
// set on the cascade rollout pipeline and on the controller_train / controller_record
// pipelines only when the option is on); every other pipeline leaves it undefined ⇒
// false ⇒ dead-stripped ⇒ the ABI-51 codegen.
constant bool FC_YAW_TRIM_P [[function_constant(4)]];
constant bool YTP = is_function_constant_defined(FC_YAW_TRIM_P) ? FC_YAW_TRIM_P : false;
// ABI 62 (CTRL-69): the cascade's rate-loop inputs — rate-I on an axis subset and the
// low-passed rate tracking error (controller/rate_err_lpf.rs) — live in their own
// specialization (FC_RATE_LOOP_OBS=true, set on the cascade rollout pipeline and on the
// controller_train / controller_record pipelines only when either is on); every other
// pipeline leaves it undefined ⇒ false ⇒ every expression below folds to its ABI-61 text.
constant bool FC_RATE_LOOP_OBS [[function_constant(5)]];
constant bool RLO = is_function_constant_defined(FC_RATE_LOOP_OBS) ? FC_RATE_LOOP_OBS : false;
// ABI 64 (CTRL-80, --obs-yaw-lead): the yaw LEAD input yaw_err − τ·gyro_z (controller/
// yaw_lead.rs), one feature directly after the yaw-anchor pair. The append sits INSIDE
// derive_features, so it lives in its own specialization (FC_YAW_LEAD=true, set on the
// rollout pipeline and on the controller_train / controller_record pipelines only when
// the option is on); every other pipeline leaves it undefined ⇒ false ⇒ dead-stripped ⇒
// the ABI-63 codegen.
constant bool FC_YAW_LEAD [[function_constant(6)]];
constant bool YLEAD = is_function_constant_defined(FC_YAW_LEAD) ? FC_YAW_LEAD : false;
// ABI 65 (CTRL-86 S1/S2): the EXTENDED plant actuator — asymmetric motor lag (spin-down
// settling time) and/or the armed-idle floor. Its per-motor direction switch and floor
// clamps change the codegen of the plant filter even when they select the legacy values,
// so they live in their own specialization (FC_ACTUATOR_EXT=true, set ONLY when the
// scored plant's actuator is extended); every other pipeline leaves it undefined ⇒
// false ⇒ dead-stripped ⇒ the ABI-64 codegen.
constant bool FC_ACTUATOR_EXT [[function_constant(7)]];
constant bool ACT_EXT = is_function_constant_defined(FC_ACTUATOR_EXT) ? FC_ACTUATOR_EXT : false;

// ABI 68 (CTRL-87): a training-spread SEARCH pool — every episode's buffer-30 record is 7
// floats and the 7th is its PLANT lag T_e (train_lag_range.rs; the twins keep
// twin_settling_time_s). A specialization, not a Params flag: reading the plant lag from a
// runtime-selected value changes the codegen of the lag filter even when it selects the
// fixed lag (measured: the ctrl86 Metal pin moved), so FC_EP_LAG=true is set ONLY under a
// spread and every other pipeline dead-strips it ⇒ the ABI-66 codegen.
constant bool FC_EP_LAG [[function_constant(8)]];
constant bool EP_LAG = is_function_constant_defined(FC_EP_LAG) ? FC_EP_LAG : false;

// ABI 70 (CTRL-89): the per-episode plant INERTIA scale s_e and CONTROL LATENCY n_e
// (plant_jitter.rs, host-drawn) — the record gains a 2-float tail [s_e, n_e] after the
// optional T_e. The plant's RK4 runs on inertia × s_e and the command reaches the plant
// n_e steps late through a per-thread ring; every controller-side copy of the command
// (pwm_applied, the actuator twin) is written BEFORE the ring. A specialization (same
// reason as FC_EP_LAG): every other pipeline dead-strips it ⇒ the ABI-68 codegen.
constant bool FC_EP_JIT [[function_constant(9)]];
constant bool EP_JIT = is_function_constant_defined(FC_EP_JIT) ? FC_EP_JIT : false;
// The ring's capacity — plant_jitter::MAX_LATENCY_STEPS (quad: 4 commands per slot).
#define MAX_LAT_STEPS 32u

// CTRL-84 (ABI 71): the MLP baseline head (mlp_head.rs) in place of the output-layer lookup.
// Set ONLY for a population of MLP controllers; every other pipeline leaves it undefined ⇒
// false ⇒ the head and its blob reads are dead-stripped ⇒ the ABI-70 codegen.
constant bool FC_MLP [[function_constant(10)]];
constant bool MLP = is_function_constant_defined(FC_MLP) ? FC_MLP : false;
#define MLP_MAX_WIDTH 1024

// CTRL-100 (ABI 75): the POSITION SENSOR (pos_sensor.rs) between the translational truth and
// the student's alt_err / vz / e_x / e_y / v_x / v_y inputs. Set ONLY for a dispatch whose
// episodes carry a sensor; every other pipeline leaves it undefined ⇒ false ⇒ the sensor
// block (and its per-thread ring) is dead-stripped ⇒ the ABI-74 codegen.
constant bool FC_POS_SENSOR [[function_constant(11)]];
constant bool PSENS = is_function_constant_defined(FC_POS_SENSOR) ? FC_POS_SENSOR : false;
// The delay ring's capacity — pos_sensor::POS_SENSOR_RING (delay < it).
#define PS_RING 128u

// CTRL-101 (ABI 78): figure-8 TRACKING. The host-built f32 reference table (ref_table.rs,
// [p_x, p_y, v_x, v_y, a_x, a_y] per physical step) rides in buffer 30 AFTER the per-episode
// records (trk_off); the student's e_x/e_y read p_ref − p, its tracking rows [ev_x, ev_y] /
// [ar_x, ar_y = a_ref(t + lead)] are the layout's VERY tail (trk_n slots), the G5 reference and
// the position metrics read the reference, and a TRK_SINK-float per-episode tracking sink rides
// after the 8-slot effort block. Set ONLY for a dispatch that tracks; every other pipeline
// leaves it undefined ⇒ false ⇒ every TRK expression folds to its ABI-76 text.
constant bool FC_TRACK [[function_constant(12)]];
constant bool TRK = is_function_constant_defined(FC_TRACK) ? FC_TRACK : false;
// Floats per episode of the tracking sink — ref_table.rs TRACK_SINK is its twin (the host sizes and
// reads buffer 30 with it): [Σe3², Σexy², Σexy, max e3, crashed, crash step (−1), n_W, Σe3]; ABI 94
// (MEDxyz) appended Σe3, the first 7 are the ABI-93 floats bit for bit (med3_pins).
constant uint TRK_SINK = 8u;

// CTRL-131/132 (ABI 86): the extra tail rows AFTER the tracking rows (tail_extra.rs) — the
// leaky position-error integral [e_x_i, e_y_i] and the outer twins. Their count is inside
// trk_n, so every tail-relative slot is unchanged; xt_apply writes them at the END of
// derive_features. Set ONLY for a dispatch that carries them (it needs FC_TRACK); every other
// pipeline leaves it undefined ⇒ false ⇒ every XT expression folds away (the ABI-85 text).
constant bool FC_XTAIL [[function_constant(13)]];
constant bool XT = is_function_constant_defined(FC_XTAIL) ? FC_XTAIL : false;

// CTRL-146 (ABI 90): the waypoint-mission TRACE. Under a mission the kernel writes, per flown
// post-step sample the tracking sink accepted, the f32 operands the sink itself read —
// [hx, hy, ae] = [x − p_ref_x, y − p_ref_y, z_target − z] — into a per-(genome, episode) region
// of out_effort AFTER the tracking sinks (the buffer table is full), and a NaN at the sample
// that ended the episode (D7 crash or the sim's own instability). The host replays them
// through the CPU's own mission record (mission_record.rs MissionRecord::replay_trace), so the
// record is ONE implementation on both scorers. Set ONLY for a mission dispatch that wants the
// per-episode rows (it needs FC_TRACK); every other pipeline leaves it undefined ⇒ false ⇒
// every MIS expression folds away (the pre-mission text).
constant bool FC_MISSION [[function_constant(14)]];
constant bool MIS = TRK && (is_function_constant_defined(FC_MISSION) ? FC_MISSION : false);
// The end-of-record marker: a quiet NaN stored by BIT PATTERN (fast-math may assume no NaN
// arithmetic, never a reinterpreted store); mission_record.rs MIS_END_BITS is its twin.
constant uint MIS_END_BITS = 0x7FC00000u;

// CTRL-147 (ABI 91): the SimpleFlight RETURN of every (genome, episode) — sf_reward.rs, THE RETURN
// RULE: one reward per decision at the post-step state that ends its interval (the next step is a
// decision, the episode's last step, or a loss: d > SF_RESET_THRES_M / non-finite / the sim's own
// instability predicate, after which nothing more is paid). [return, decisions paid] land in a
// region of out_effort AFTER the effort block (8), the tracking sinks (TRK_SINK, FC_TRACK) and the mission
// trace (FC_MISSION) — the buffer table is full. MEASUREMENT ONLY: nothing reads it back in the
// rollout. Set ONLY for a dispatch that asked for sf_out (translation + CTBR); undefined ⇒ false ⇒
// every SF expression folds away (the pre-CTRL-147 text).
constant bool FC_SF_REWARD [[function_constant(15)]];
constant bool SF = is_function_constant_defined(FC_SF_REWARD) ? FC_SF_REWARD : false;
// CTRL-151 (ABI 98): the HOLD tilt WOBBLE trace (tilt_wobble.rs). Per steady-window step
// (t >= tail_start) the kernel writes [roll − roll_ref, pitch − pitch_ref] (TRUE xyz Tait-Bryan
// angles minus the G5 hold reference tilt_ref_quat on the TRUE post-step state; level when
// att_ref_on == 0) into a per-(genome, episode) region of out_effort AFTER the effort block, the
// tracking sinks, the mission traces and the SimpleFlight slots. The host replays each region
// through tilt_wobble::band_rms (ONE band implementation on both scorers). HOLD only: no reference,
// or the ZERO table of a tracking-trained run's hold read (host-enforced, tilt_wobble::require_hold),
// so the hold law on the TRUE state IS the reference the episode holds to. Set
// ONLY for a dispatch that asked for tilt_wobble_out; undefined ⇒ false ⇒ every WOB expression folds
// away (the pre-CTRL-151 text). MEASUREMENT ONLY: nothing reads it back in the rollout.
constant bool FC_TILT_WOBBLE [[function_constant(16)]];
constant bool WOB = is_function_constant_defined(FC_TILT_WOBBLE) ? FC_TILT_WOBBLE : false;
// CTRL-173 (ABI 114): the TRAJECTORY trace — TEST ONLY (the cfg(test) hook
// ControllerRolloutEvaluator::test_traj_traces sets it). Per physical step t the kernel writes
// TRAJ_FLOATS (20) floats into a per-(genome, episode) region of out_effort AFTER the effort
// block and the tracking sinks: the post-step state [q (w,x,y,z), omega, x, y, z, vx, vy, vz]
// then the OBSERVED gyro of that step (noise, latency and dropout applied) and the controller's
// final command of that step (before latency, floor and lag; motors 0..3). The CPU twin is
// traj_trace.rs (cpu_score rollout_one_sf's traj sink) — the bit-identity parity reads both.
// Undefined ⇒ false ⇒ every TRJ expression folds away. MEASUREMENT ONLY.
constant bool FC_TRAJ [[function_constant(18)]];
constant bool TRJ = is_function_constant_defined(FC_TRAJ) ? FC_TRAJ : false;
constant uint TRAJ_NAMED = 27u;
constant uint TRAJ_FLOATS = 75u;
// CTRL-173 (ABI 114): the ALL-IN measurement sinks — axis_out / fail_out / lit_out (axis_split.rs,
// track_fail.rs). Per (genome, episode) the kernel writes AIN_FLOATS (23) floats into a region of
// out_effort AFTER every other region: the axis sums [|v| x3, |v|, signed x3, |fed yaw|] over the
// episode (0..8) and the hold window (8..16), their two step counts, then [lost, Σtilt, n_tilt, Σpos,
// n_pos]. The host folds them through the CPU scorer's own AxisAcc / TrackFailAcc aggregation
// (allin_sinks.rs), so the all-in record is byte-identical on both devices. STRICT f32, op for op
// with the CPU twins (rotvec_rel, tilt_angle, AxisEp::record, TrackFailAcc). Undefined ⇒ false ⇒
// every AIN expression folds away. MEASUREMENT ONLY: nothing reads it back in the rollout.
constant bool FC_ALLIN [[function_constant(19)]];
constant bool AIN = is_function_constant_defined(FC_ALLIN) ? FC_ALLIN : false;
// CTRL-175 (ABI 116): the cross-simulator plant (xp_batch.rs XP_*): 0 = off (undefined in every other pipeline
// => the ABI-115 kernel), 1 = OUR plant with every constant read per episode (home cells of many TEST units in
// one dispatch, and the H2 rescale), 2 = Crazyflow cf21B_500 under our motor commands (arm A), 3 = the same
// behind its Mellinger body-rate loop with the attitude terms off (arm B, XB1), 4 = that loop as shipped (XB1s).
// The host appends [CfNominal | one XP_STRIDE record per GLOBAL episode] to buffer 30 at P.xp_off, and the
// kernel writes XP_OUT floats per (genome, episode) after every other out_effort region: the 16-float truth the
// episode ended on (AttitudeSim::export_truth layout), then the sum and count of z - target over the hold window.
// The record carries the episode's noise seed, so episodes of different calls (seeds) share one dispatch.
constant uint FC_XPLANT [[function_constant(20)]];
constant uint XPK = is_function_constant_defined(FC_XPLANT) ? FC_XPLANT : 0u;
constant bool XP = XPK != 0u;
constant bool XP_HOME = XPK == 1u;
constant bool XP_CF = XPK >= 2u;
constant bool XP_RATE = XPK >= 3u;
constant uint XP_NOMINAL = 39u; // cf_nominal.rs CF_NOMINAL_LEN
constant uint XP_STRIDE = 44u;	 // xp_batch.rs: [seed, tau bias x3, wear x4 | plant record (36)]
constant uint XP_OUT = 18u;
constant uint AIN_FLOATS = 23u;

// axis_split.rs rotvec_rel twin: Log(q_ref⁻¹ ⊗ q), shortest rotation; both (w, x, y, z) in .xyzw.
// axis_split.rs rel_quat twin: r^-1 * q, shortest rotation (w >= 0).
inline float4 ain_rel_quat(float4 r, float4 q)
{
	float w1 = r.x, x1 = -r.y, y1 = -r.z, z1 = -r.w;
	float w2 = q.x, x2 = q.y, y2 = q.z, z2 = q.w;
	float d0 = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
	float d1 = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
	float d2 = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
	float d3 = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
	if (d0 < 0.0f)
	{
		d0 = -d0;
		d1 = -d1;
		d2 = -d2;
		d3 = -d3;
	}
	return float4(d0, d1, d2, d3);
}

// axis_split.rs angle_rel twin: the geodesic angle, accurate down to zero (CTRL-176).
inline float ain_angle(float4 r, float4 q)
{
	float4 d = ain_rel_quat(r, q);
	float n = sqrt(d.y * d.y + d.z * d.z + d.w * d.w);
	if (!isfinite(n + d.x))
		return 0.0f;
	return 2.0f * wnn_det_atan2(n, d.x);
}

// axis_split.rs rotvec_rel twin.
inline float3 ain_rotvec(float4 r, float4 q)
{
	float4 d = ain_rel_quat(r, q);
	float n = sqrt(d.y * d.y + d.z * d.z + d.w * d.w);
	if (n < 1e-12f)
		return float3(0.0f, 0.0f, 0.0f);
	float a = 2.0f * wnn_det_atan2(n, d.x) / n;
	return float3(a * d.y, a * d.z, a * d.w);
}

// track_fail.rs thrust_axis twin: body z in world of an unnormalised (w, x, y, z) quaternion.
inline float3 ain_thrust_axis(float4 q)
{
	float w = q.x, x = q.y, y = q.z, z = q.w;
	float n2 = w * w + x * x + y * y + z * z;
	float s = n2 > 0.0f ? 2.0f / n2 : 0.0f;
	return float3(s * (x * z + w * y), s * (y * z - w * x), 1.0f - s * (x * x + y * y));
}

// track_fail.rs tilt_angle twin: atan2(|a × b|, a · b) of the two thrust axes.
inline float ain_tilt(float4 r, float4 q)
{
	float3 a = ain_thrust_axis(r);
	float3 b = ain_thrust_axis(q);
	float cx = a.y * b.z - a.z * b.y;
	float cy = a.z * b.x - a.x * b.z;
	float cz = a.x * b.y - a.y * b.x;
	float dot = a.x * b.x + a.y * b.y + a.z * b.z;
	return wnn_det_atan2(sqrt(cx * cx + cy * cy + cz * cz), dot);
}

// axis_split.rs AxisEp::record twin: one step's sample into the 16 sums + 2 counts.
inline void ain_axis_record(thread float *ax, thread uint *cnt, bool in_hold, float4 r, float4 q, float fed_yaw)
{
	float3 v = ain_rotvec(r, q);
	float norm = sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
	float vals[8] = {fabs(v.x), fabs(v.y), fabs(v.z), norm, v.x, v.y, v.z, fabs(fed_yaw)};
	for (uint i = 0u; i < 8u; i++)
		ax[i] += vals[i];
	cnt[0] += 1u;
	if (in_hold)
	{
		for (uint i = 0u; i < 8u; i++)
			ax[8u + i] += vals[i];
		cnt[1] += 1u;
	}
}

// CTRL-168 (ABI 109): the DWC head (dwc_head.rs, Kresse & Lampert ICML 2026) inside the MLP slot.
// Set ONLY (together with FC_MLP) for a population of DWC heads; every other pipeline leaves it
// undefined ⇒ false ⇒ dwc_forward is dead-stripped ⇒ the ABI-108 codegen.
constant bool FC_DWC [[function_constant(17)]];
constant bool DWC = is_function_constant_defined(FC_DWC) ? FC_DWC : false;
#define DWC_GPU_MAX_IN_WORDS 384u // dwc_head.rs DWC_GPU_MAX_IN_BITS / 32
#define DWC_GPU_MAX_WORDS 128u		// dwc_head.rs DWC_GPU_MAX_LUTS / 32

// sf_reward.rs twins (SimpleFlight track.py / Track.yaml; ppo_env.rs module doc cites each).
constant float SF_DISTANCE_SCALE = 5.0f;
constant float SF_UP_WEIGHT = 1.0f;
constant float SF_SPIN_WEIGHT = 1.0f;
constant float SF_SMOOTH_WEIGHT = 2.0f;
constant float SF_RESET_THRES_M = 1.0f;

// sf_reward.rs sf_reward twin: d (m), up_z, body yaw rate (rad/s), du = ‖a_t − a_{t−1}‖₂.
inline float sf_reward(float d, float up_z, float yaw_rate, float du, bool first)
{
	float r_pos = SF_DISTANCE_SCALE * wnn_det_exp(-d); // CTRL-173: sf_reward.rs exp_det twin
	float tiltage = fabs(1.0f - up_z);
	float r_up = SF_UP_WEIGHT * 0.5f / (1.0f + tiltage * tiltage);
	float spin = yaw_rate * yaw_rate;
	float r_spin = SF_SPIN_WEIGHT * 0.5f / (1.0f + spin * spin);
	float r_smooth = first ? 0.0f : SF_SMOOTH_WEIGHT * wnn_det_exp(-du);
	return r_pos + r_pos * (r_up + r_spin) + r_smooth;
}

// One rotor of the geometry buffer — 48 B, all-float, mirrors the Rust-side
// RotorGpu upload. k_thrust is the EFFECTIVE coefficient (nominal x per-rotor
// asym baked at upload; tilt/position error arrive as a perturbed table), so
// the kernel needs no per-rotor disturbance fields.
struct RotorGpu
{
	float px, py, pz; // position, body frame (m)
	float ax, ay, az; // unit thrust axis, body frame
	float spin;				// +1 CCW / -1 CW (drag torque sign)
	float k_thrust;		// N per pwm^2 (effective)
	float k_drag;			// drag-torque/thrust ratio
	float _pad0, _pad1, _pad2;
};

struct Params
{
	uint num_genomes;
	uint num_episodes;
	uint steps;
	uint num_motors;
	uint levels;
	uint n_state;
	uint sbpn;					// state_bits_per_neuron
	uint obpn;					// output_bits_per_neuron
	uint bpf;						// bits_per_feature
	uint window;				// input_window_k
	uint frame_bits;		// NUM_FEATURES * bpf
	uint sensor_total;	// window * frame_bits
	uint state_bits_in; // 2 * n_state
	// sim params
	float dt;
	float arm_length;
	float k_thrust;
	float k_drag;
	float inertia0;
	float inertia1;
	float inertia2;
	float gravity;
	float target0;
	float target1;
	float target2;
	// Delta-control mode (layout must match Rust RolloutParams exactly).
	uint delta_control; // 0 = absolute PWM, 1 = per-step delta + leaky accumulator
	float delta_max;
	float delta_leak;
	// H2 observation-feature config (layout must match Rust RolloutParams exactly).
	uint num_features; // 9 base + enabled extras (drives frame stride/loops)
	uint obs_tilt_p;
	uint obs_tilt_i;
	uint obs_peraxis_p;
	uint obs_peraxis_i;
	uint obs_peraxis_yaw; // per-axis carries yaw (1) or only roll+pitch (0)
	uint obs_yaw_err;			// yaw-anchor: clean scalar (target_yaw − anchored heading)
	uint obs_yaw_err_i;		// yaw-anchor: leaky integral of the yaw error
	uint obs_pwm;					// expose the raw throttle accumulator (num_motors feats)
	float integral_leak;
	float integral_scale;
	uint decouple_outputs; // H3: 4 banks are controls [T,τr,τp,τy] → mix to motors
	// Action-repeat N (arm R): decide every Nth step, HOLD the PWM in between.
	// APPENDED at the END — layout must match the Rust RolloutParams exactly.
	uint action_repeat;
	// --- W2 disturbances (layout must match Rust RolloutParams exactly). ---
	// dist_enabled=0 ⇒ the pre-W2 clean rollout (no extra float ops in the
	// loop). Field semantics mirror controller.rs `Disturbance`.
	uint dist_enabled;
	float dist_tau_bias0; // D1 constant torque bias (N·m, body frame)
	float dist_tau_bias1;
	float dist_tau_bias2;
	float dist_gust_sigma; // D2 OU gust
	float dist_gust_tau_c;
	float dist_motor_asym0; // D3 per-motor k_thrust multipliers
	float dist_motor_asym1;
	float dist_motor_asym2;
	float dist_motor_asym3;
	float dist_gyro_sigma; // D4 sensor noise
	float dist_gyro_bias_walk;
	float dist_accel_sigma;
	uint dist_seed;			 // base seed, PRE-FOLDED to u32 (dist_seed32)
	uint dist_ep_offset; // global index of episode 0 in this dispatch
											 // (score() chunks episodes; per-episode seeds
											 // AND the whole-call ep_vert buffer index by it)
	// --- E5 residual hybrid (APPENDED at END; layout must match Rust RolloutParams).
	//     residual_enabled=0 ⇒ pure-WNN (pre-E5). When 1, the WNN output is a signed
	//     residual composed on an analytic PID baseline (compose_residual). ---
	uint residual_enabled;
	float pid_kp_rp;
	float pid_ki_rp;
	float pid_kd_rp;
	float pid_iclamp_rp;
	float pid_kp_yaw;
	float pid_ki_yaw;
	float pid_kd_yaw;
	float pid_iclamp_yaw;
	float pid_hover;
	float pid_authority;
	float residual_scale;
	float residual_clamp;
	// --- Overactuated Phase 2 (APPENDED at END; layout must match Rust
	//     RolloutParams). alloc_baseline=1 ⇒ the residual composes on the
	//     allocator-LQR baseline from buffer(28) instead of the quad PID. ---
	uint alloc_baseline;
	// Residual neutral anchor = the untrained-cell decode value (host sets it
	// from the controller's mode-derived neutral — QUAD 0.75 / TERNARY 0.5 /
	// BINARY 0.5). ABI 11; also the delta-control neutral since ABI 12.
	float residual_neutral;
	// Memory mode (ABI 12): 0 TERNARY / 1-2 QUAD / 3 BINARY (antagonist-pair
	// output decode). APPENDED at the END — layout must match Rust RolloutParams.
	uint memory_mode;
	uint output_decode; // ABI: WNN_DECODE_* topology, appended at END
	// --- W2.4 D5/D6/D7 (APPENDED at END; layout must match Rust RolloutParams
	//     exactly). 0 = exactly-off = the bit-identical pre-W2.4 rollout. ---
	float dist_dropout_prob;				// D5 per-step freeze-start probability
	uint dist_dropout_len_steps;		// D5 freeze duration (steps)
	uint dist_obs_delay_steps;			// D6 observation latency (steps, ≤ ring)
	float dist_torque_scale_jitter; // D7 per-episode torque scale ±j
	// --- FIRMWARE PID CASCADE (APPENDED at END; layout must match Rust RolloutParams
	//     exactly). pidfw_on=0 ⇒ the legacy single-loop pid_step, bit-identical to the
	//     pre-cascade rollout. Gains are ALREADY SI (rad, rad/s, newtons) — the
	//     degrees/counts conversion lives once, in Python's _SiGains.from_firmware.
	//     Layout per loop: [roll, pitch, yaw] x [kp, ki, kd, i_limit]. ---
	uint pidfw_on;
	float pidfw_att[12];
	float pidfw_rate[12];
	float pidfw_out_limit_n;
	float pidfw_hover_n;
	float pidfw_k_thrust;
	uint pidfw_decimation;
	float pidfw_lpf[5]; // b0,b1,b2,a1,a2 — precomputed on the HOST so the GPU and
											// CPU cannot disagree about the filter that decides stability
	uint pidfw_filter_on;
	// L1 d̂ observer (06/08/2026), appended at the END of BOTH structs in lockstep.
	// dhat_on=0 ⇒ the pre-L1 feature set, bit-identical.
	uint dhat_on;
	float dhat_b[3]; // plant control effectiveness [roll,pitch,yaw]
	float dhat_l_gain;
	// Non-uniform delta alphabet (09/08/2026), appended at the END of BOTH structs
	// in lockstep. delta_gamma=1.0 ⇒ the original piecewise-linear map, bit-identical.
	float delta_gamma;
	// Output-side disturbance observer (10/08/2026), appended at the END of BOTH
	// structs in lockstep. dhat_ff=0 ⇒ pre-DOB behaviour, bit-identical.
	uint dhat_ff;
	float dhat_ff_clamp;
	// MOTOR LAG (12/08/2026): Molchanov eq. (7) 2% SETTLING TIME T, seconds.
	// 0 => OFF and bit-identical (the filter is skipped, not run at unity).
	// tau = T/4; the 4 in the coefficient IS that conversion. Twin of
	// AttitudeSim::apply_motor_lag — see docs/disturbance_param_sources.md S8.
	// APPENDED AT THE END, lockstep with RolloutParams.
	float motor_settling_time_s;
	// SCOPE C STAGE 1 (13/08/2026): vertical translation. translation_on=0 ⇒ the
	// z/vz integration is skipped entirely (bit-identical attitude-only path) and
	// the vertical features are never appended. Twin of AttitudeSim's
	// translation_enabled/mass and step_translation. mass is a PLANT parameter,
	// per-episode randomized host-side, and is NEVER a feature.
	// APPENDED AT THE END, lockstep with RolloutParams.
	// Feature toggles, copied into the kernel's stack-local FwdParams.
	uint obs_collective_cmd, obs_alt_err, obs_vz;
	uint translation_on;
	float mass;								 // kg, this episode's draw
	float target_altitude;		 // m — the altitude the reward and alt_err use
	float collective_cmd_frac; // this episode's commanded-collective fraction
	float lambda_alt;					 // reward weight on altitude error (0 ⇒ off)
	// SCOPE C STAGE 2 (14/08/2026), appended in lockstep with the Rust twin.
	uint obs_pos_err_xy, obs_vel_xy;
	float lambda_pos; // reward weight on RADIAL position error (0 ⇒ off)
	// ARM D (14/08/2026), appended in lockstep with the Rust twin.
	uint out_full_window; // output layer samples the full K-frame window (sn=0 only)
	uint frame_stride;		// ring shifts once every N pushes (1 = legacy)
	// ABI 32 (31/10/2026), appended in lockstep with RolloutParams.
	// Real-life plant: the accelerometer reads SPECIFIC FORCE (thrust + drag over
	// mass, body frame) while translating; linear rotor drag k_d (1/s) on the
	// horizontal body velocity. Twins of AttitudeSim::imu_base / step_translation.
	uint imu_specific_force;
	float rotor_drag;
	// CTRL-17 G5: per-step attitude error vs the position loop's tilt reference
	// (twin of att_err_ref.rs AttErrRef::error). 0 ⇒ identity target.
	uint att_ref_on;
	float att_ref_bxy, att_ref_omega, att_ref_zeta, att_ref_max_tilt;
	// WNN attitude features from a per-thread Mahony estimator (twin of
	// estimator.rs MahonyFilter, f32 here). 0 ⇒ accel-only attitude features.
	uint att_est_on;
	float est_kp, est_ki;
	// ABI 38 (CTRL-27), appended in lockstep with RolloutParams: the CASCADE
	// controller (controller/ctbr.rs). ctbr_on=1 ⇒ the 4 banks decode ABSOLUTELY
	// (or as the delta-law ablation) to [collective deviation, p, q, r] on the
	// per-bank range/γ, held across action-repeat, and EVERY physical step flies
	// the firmware RATE half (pidfw_rate_half) on the measured gyro. The rate
	// gains/saturation/hover/k_thrust/decimation/lpf are the pidfw_* block above
	// (residual is refused with CTBR, so that block is free and pidfw_on stays 0).
	// ctbr_hover_pwm = the rate stage's own hover (host f64 → f32): the collective
	// transport is coll_anchor − ctbr_hover_pwm under translation, 0 otherwise.
	// ctbr_outer_pid=1 (identity test / GPU C2 rival, attitude-only): the outer
	// setpoint is the in-kernel firmware ATTITUDE half (pidfw_att) instead of the
	// WNN decode. 0 ⇒ none of this runs ⇒ the ABI-37 rollout.
	uint ctbr_on;
	float ctbr_range[4];
	float ctbr_gamma[4];
	float ctbr_hover_pwm;
	uint ctbr_outer_pid;
	// CTRL-38 (ABI 41), appended in lockstep with RolloutParams: the cascade student's
	// input blocks (controller/cascade_obs.rs). cas_rate_i=1 ⇒ append the inner rate
	// loop's I/i_limit (the CTBR stage's integrator slots 3..6 over pidfw_rate's
	// i_limit); cas_dhat=1 ⇒ run the teacher's offset-free observer (cascade_dhat.rs)
	// on pwm_applied + the measured gyro and append d̂. Both 0 ⇒ the ABI-40 rollout.
	uint cas_rate_i;
	uint cas_dhat;
	float cas_c[3];
	float cas_clamp[3];
	float cas_kt;
	float cas_l_gain;
	// CTRL-48 (ABI 45), appended in lockstep with RolloutParams: the unabsorbed-
	// disturbance block (cascade_obs.rs a3) = d̂·inv_a + w·(I/L), after rate-I and d̂.
	// It needs both values, so rate-I and the observer run when it is on even if they
	// are not emitted. 0 ⇒ the ABI-44 rollout.
	uint cas_resid;
	float cas_resid_inv_a[3];
	float cas_resid_w[3];
	// CTRL-46 (ABI 46), appended in lockstep with RolloutParams: the Mahony-bias
	// predictor block (2 features at the very tail, after the cascade blocks), driven
	// by the horizontal velocity obs and this thread's Mahony quaternion with the
	// estimator's own gains (est_kp / est_ki). 0 ⇒ the ABI-45 rollout.
	uint abp_on;
	// ARM 3 (12/11/2026), appended in lockstep with RolloutParams: the leak of the
	// yaw integrals (yaw_err_i, yaw_i_pa). == integral_leak unless --yaw-integral-leak.
	float yaw_integral_leak;
	// L3 of block 10 (ABI 51), appended in lockstep with RolloutParams: the altitude
	// integrator that shapes the student's alt_err observation (altitude_integrator.rs
	// twin). alt_int_g = [k_e, k_i, k_v, i_max, w2, c, az_limit]. 0 ⇒ alt_err = target − z.
	uint alt_int_on;
	float alt_int_g[7];
	// L1 of block 10 (ABI 51), appended in lockstep: roll_err / pitch_err measured
	// against the tilt reference, bias-corrected (tilt_ref_err.rs twin) — the position
	// loop's shape. 0 ⇒ target − estimate.
	uint tre_on;
	float tre_bxy;
	float tre_omega;
	float tre_zeta;
	float tre_max_tilt;
	// L2y of block 10 (ABI 51), appended in lockstep: the yaw error measured against the
	// trim-shifted target, target2 − yte_kappa·cresid_z (yaw_trim_err.rs twin). cresid_z is
	// the residual block's last slot. 0 ⇒ target − heading.
	uint yte_on;
	float yte_kappa;
	// L2y' of block 10 (ABI 52), appended in lockstep: κ of the proportional-only yaw
	// shift (read only by the FC_YAW_TRIM_P specialization).
	float ytp_kappa;
	// Lever 1 (ABI 55), appended in lockstep: the anchored yaw heading follows the
	// student's own Mahony quaternion (score: live filter; train/record: yh_rec). 0 ⇒ off.
	uint yfe_on;
	// ABI 57 (--delta-max-yaw), appended in lockstep: the yaw bank's (m = 3) delta_max;
	// equal to delta_max when the flag is unset.
	float delta_max_yaw;
	// ABI 58 (--yaw-trim-ff), appended in lockstep: the yaw-rate feed-forward cT·cresid_z on the
	// HELD setpoint of bank 3 (pwm_acc keeps the bank's value). 0 ⇒ off.
	uint yff_on;
	float yff_ct;
	// ABI 62 (CTRL-69), appended in lockstep: read only by the FC_RATE_LOOP_OBS
	// specialization — rate-I's emitted axes (bit 0 roll, 1 pitch, 2 yaw), the rate-error
	// block's (0 = off), its one-pole α and the per-axis 1/range (rate_err_lpf.rs).
	uint cas_rate_i_mask;
	uint cas_rerr_mask;
	float cas_rerr_alpha;
	float cas_rerr_inv[3];
	// ABI 63 (CTRL-74, --delta-leak-yaw), appended in lockstep: the yaw bank's (m = 3) output
	// leak; equal to delta_leak when the flag is unset.
	float delta_leak_yaw;
	// ABI 64 (CTRL-80, --obs-yaw-lead), appended in lockstep: τ of the yaw LEAD input
	// (read only by the FC_YAW_LEAD specialization).
	float ylead_tau;
	// ABI 65 (CTRL-86 S1/S2), appended in lockstep: the motor lag's spin-down settling time
	// (0 ⇒ symmetric — lag_alpha_down() then returns the ABI-64 coefficient) and the plant's
	// armed-idle floor (0 ⇒ none: clamp(x, 0, 1), the ABI-64 operation).
	float motor_settling_time_down_s;
	float pwm_min;
	// ABI 66 (CTRL-83), appended in lockstep: the settling time every actuator TWIN (d̂
	// observer, obs_pwm actuator estimate, cascade d̂) is DESIGNED at — == motor_settling_
	// time_s unless a design-model override holds the WNN at the nominal lag (D1; refused
	// on an extended actuator, so lag_alpha_down() stays the plant's) — and the mid-episode
	// payload step (D3): at the START of physical step payload_step_idx (0xFFFFFFFF = off)
	// the plant mass becomes the episode's draw × payload_mass_scale.
	float twin_settling_time_s;
	uint payload_step_idx;
	float payload_mass_scale;
	// ABI 71 (CTRL-84), appended in lockstep: the MLP head's widths (mlp_h1 = 0 ⇒ one hidden
	// layer), activation (0 = relu, the only one), and where each genome's blob [shift | scale |
	// params] sits in the thresholds buffer (float index mlp_off + g * mlp_stride). Read
	// only under FC_MLP.
	uint mlp_in;
	uint mlp_h0;
	uint mlp_h1;
	uint mlp_out;
	uint mlp_act;
	uint mlp_off;
	uint mlp_stride;
	// ABI 75 (CTRL-100), appended in lockstep with RolloutParams: the position sensor, read
	// only under FC_POS_SENSOR (pos_sensor.rs PosSensorSpec::gpu_fields):
	// ps_f = [σ_pos, σ_vel, σ_alt, σ_vz, vel_scale_err, alt_offset, drop_prob, hold_xy·dt],
	// ps_u = [delay_steps, hold_xy, hold_z, pos_mode (1 = integrated)].
	float ps_f[8];
	uint ps_u[4];
	// ABI 78 (CTRL-101), appended in lockstep with RolloutParams, read only under FC_TRACK(12):
	// the tracking rows (count, ev on, ar on), the table (rows per episode, lead steps, one
	// table per episode?, float offset in buffer 30), the metric window start and the D7
	// lost-track threshold (m).
	uint trk_n;
	uint trk_ev;
	uint trk_ar;
	uint trk_rows;
	uint trk_lead;
	uint trk_per_ep;
	uint trk_off;
	uint trk_w0;
	float trk_crash_m;
	// Amendment 2 (ABI 78): cos / sin of the G5 tilt clamp, computed once host-side
	// (track_g5.rs g5_consts) — the exact-map quaternion's clamp constants.
	float trk_g5_cos;
	float trk_g5_sin;
	// CTRL-117 (ABI 85), appended in lockstep with RolloutParams, FC_TRACK only: the rows past
	// row k the G5 reference's feed-forward reads — trk_lead (`led`, ABI 84) or 0 (`now`).
	uint trk_att_lead;
	// CTRL-131/132 (ABI 86), appended in lockstep with the Rust twin, read only under
	// FC_XTAIL(13): the extra tail rows (tail_extra.rs) — their count (inside trk_n: the block
	// sits after the tracking rows), the position-error integral (on, leak, 1 − leak) and the
	// outer twins (count, source slots).
	uint xt_n;
	uint xt_posi;
	float xt_leak;
	float xt_gain;
	uint xt_twin_n;
	uint xt_src[16]; // ABI 101: == tail_extra::MAX_TWINS (was 12)
	// CTRL-144 arm B (ABI 88), appended in lockstep with the Rust twin, read only under FC_XTAIL(13):
	// 1 => the fz_err row (the law's shape is tre_*: the student's own tilt law).
	uint xt_fz;
	// CTRL-155 A1 (ABI 101), appended in lockstep with RolloutParams: the CTBR banks (bit 0 T, 1 p,
	// 2 q, 3 r) that decode ABSOLUTELY under the delta law (CtbrSpec.absolute_banks); 0 = none.
	uint ctbr_abs_mask;
	// CTRL-155 A2 (ABI 101), appended in lockstep with RolloutParams, read under FC_CASCADE_OBS: 1 =>
	// the cascade block a5 — the previous setpoint per bank / the bank range, FIRST in the block.
	uint cas_sp_prev;
	// CTRL-173 (ABI 114), appended in lockstep with RolloutParams, read only under FC_ALLIN(19): the
	// track-fail distance (m, TrackFailAcc's f32 fail_m).
	float ain_fail_m;
	// CTRL-173 (ABI 115), appended in lockstep with RolloutParams: the firmware cascade's own timestep (s) —
	// the CPU stage's f32 (1 / attitude_hz), not dt · decimation (an ulp apart off 500 Hz).
	float pidfw_dt;
	// CTRL-175 (ABI 116), appended in lockstep with RolloutParams, read only under FC_XPLANT(20): the float
	// offset of [CfNominal | per-episode records] in buffer 30.
	uint xp_off;
	// CTRL-175 (ABI 116), read only under FC_MLPX(21): the CTRL-110 head's description (mlp_gpu_spec.rs words).
	uint mlpx[16];
};

// CTRL-84: the MLP head's forward — the bit-for-bit twin of mlp_head.rs MlpHead::forward
// (standardise, then per neuron acc = b; acc = fma(w_i, z_i, acc) in ascending i; ReLU on
// the hidden layers; the linear output clamped to [0, 1]).
inline void mlp_forward(thread const float *x, device const float *blob, uint n_in, uint h0, uint h1,
                        uint n_out, uint act, thread float *out)
{
	float bufa[MLP_MAX_WIDTH];
	float bufb[MLP_MAX_WIDTH];
	device const float *shift = blob;
	device const float *scale = blob + n_in;
	device const float *w = blob + 2u * n_in;
	for (uint i = 0u; i < n_in; i++)
		bufa[i] = (x[i] - shift[i]) * scale[i];
	uint widths[4] = {n_in, h0, h1, n_out};
	uint n_layers = (h1 == 0u) ? 2u : 3u;
	if (h1 == 0u)
		widths[2] = n_out;
	thread float *cur = bufa;
	thread float *nxt = bufb;
	for (uint l = 0u; l < n_layers; l++)
	{
		uint ni = widths[l], no = widths[l + 1u];
		bool last = (l + 1u == n_layers);
		w += mlp_dense(w, cur, ni, no, nxt); // CTRL-175: mlp_head_ext.metal, the CPU's block layout
		for (uint o = 0u; o < no; o++)
		{
			if (last)
				out[o] = clamp(nxt[o], 0.0f, 1.0f);
			else
				nxt[o] = max(nxt[o], 0.0f); // act 0 = relu
		}
		thread float *t = cur;
		cur = nxt;
		nxt = t;
	}
}

// CTRL-168: the DWC circuit, the bit-for-bit twin of dwc_head.rs DwcHead::forward. The blob is
// DwcHead::gpu_blob, 32-bit words: [L, bits, n, g, clip | sizes[L] | mean[in] | sd[in] |
// thresholds[bits] | action[out (g + 1)] | per layer: wiring[s n], tables[s] as (lo, hi)].
// sd = sqrt(var + eps) is computed on the host (one source); the thermometer runs in a STRICT-FP
// scope (the CTRL-171 lesson: the library is fast-math, whose divide is not correctly rounded), and
// its clamp is Rust's f32::clamp spelled out (a NaN passes through and sets no bit).
inline void dwc_thermometer(thread const float *x, device const uint *hd, uint n_in, thread uint *bits_w)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	uint n_layers = hd[0], nb = hd[1];
	float clip = as_type<float>(hd[4]);
	device const float *mean = (device const float *)(hd + 5u + n_layers);
	device const float *sd = mean + n_in;
	device const float *thr = sd + n_in;
	uint acc = 0u, i = 0u;
	for (uint d = 0u; d < n_in; d++)
	{
		float z = (x[d] - mean[d]) / sd[d];
		if (z < -clip)
			z = -clip;
		if (z > clip)
			z = clip;
		for (uint b = 0u; b < nb; b++, i++)
		{
			acc |= (z > thr[b] ? 1u : 0u) << (i & 31u);
			if ((i & 31u) == 31u)
			{
				bits_w[i >> 5] = acc;
				acc = 0u;
			}
		}
	}
	if ((i & 31u) != 0u)
		bits_w[i >> 5] = acc;
}

inline uint dwc_bit(thread const uint *v, uint i)
{
	return (v[i >> 5] >> (i & 31u)) & 1u;
}

// One LUT layer: out bit j = bit `addr` of table j, addr = sum_k in(wire[j n + k]) << k.
inline void dwc_layer(thread const uint *in, device const uint *wire, device const uint *tab, uint s, uint n,
                      thread uint *out)
{
	uint acc = 0u;
	for (uint j = 0u; j < s; j++)
	{
		uint addr = 0u;
		for (uint k = 0u; k < n; k++)
			addr |= dwc_bit(in, wire[j * n + k]) << k;
		uint word = (addr < 32u) ? tab[2u * j] : tab[2u * j + 1u];
		acc |= ((word >> (addr & 31u)) & 1u) << (j & 31u);
		if ((j & 31u) == 31u || j + 1u == s)
		{
			out[j >> 5] = acc;
			acc = 0u;
		}
	}
}

// The set bits of v in [lo, hi), a masked popcount per word.
inline uint dwc_pop(thread const uint *v, uint lo, uint hi)
{
	uint c = 0u;
	for (uint w = lo >> 5; w <= (hi - 1u) >> 5; w++)
	{
		uint a = max(lo, w * 32u) - w * 32u, e = min(hi, w * 32u + 32u) - w * 32u;
		uint mask = ((e - a == 32u) ? 0xFFFFFFFFu : ((1u << (e - a)) - 1u)) << a;
		c += popcount(v[w] & mask);
	}
	return c;
}

inline void dwc_forward(thread const float *x, device const float *blob, uint n_in, uint n_out, thread float *out)
{
	device const uint *hd = (device const uint *)blob;
	uint n_layers = hd[0], nb = hd[1], n = hd[2], g = hd[3];
	uint therm[DWC_GPU_MAX_IN_WORDS];
	uint bufa[DWC_GPU_MAX_WORDS];
	uint bufb[DWC_GPU_MAX_WORDS];
	dwc_thermometer(x, hd, n_in, therm);
	uint act_off = 5u + n_layers + 2u * n_in + nb;
	device const uint *lay = hd + act_off + n_out * (g + 1u);
	thread const uint *cur = therm;
	thread uint *nxt = bufa;
	for (uint l = 0u; l < n_layers; l++)
	{
		uint s = hd[5u + l];
		dwc_layer(cur, lay, lay + s * n, s, n, nxt);
		lay += s * n + 2u * s;
		cur = nxt;
		nxt = (nxt == bufa) ? bufb : bufa;
	}
	for (uint a = 0u; a < n_out; a++)
		out[a] = blob[act_off + a * (g + 1u) + dwc_pop(cur, a * g, (a + 1u) * g)];
}

// CTRL-168 test kernel: one DWC forward per thread (feats [n * n_in] -> out [n * n_out]); the
// CPU/GPU forward parity in ctrl168_dwc_metal_tests.rs. Not used by any scorer.
kernel void controller_dwc_forward(
		device const float *feats [[buffer(0)]],
		device const float *blob [[buffer(1)]],
		device float *outs [[buffer(2)]],
		constant uint *dims [[buffer(3)]], // [n, n_in, n_out]
		uint tid [[thread_position_in_grid]])
{
	if (tid >= dims[0])
		return;
	float x[MAX_FEATURES];
	for (uint i = 0u; i < dims[1]; i++)
		x[i] = feats[tid * dims[1] + i];
	float o[MAX_ROTORS];
	dwc_forward(x, blob, dims[1], dims[2], o);
	for (uint k = 0u; k < dims[2]; k++)
		outs[tid * dims[2] + k] = o[k];
}

// CTRL-84 test kernel: one forward per thread (feats [n * n_in] -> out [n * n_out]); the
// CPU/GPU forward parity in ctrl84_mlp_tests.rs. Not used by any scorer.
kernel void controller_mlp_forward(
		device const float *feats [[buffer(0)]],
		device const float *blob [[buffer(1)]],
		device float *outs [[buffer(2)]],
		constant uint *dims [[buffer(3)]], // [n, n_in, h0, h1, n_out, act]
		uint tid [[thread_position_in_grid]])
{
	if (tid >= dims[0])
		return;
	float x[MLP_MAX_WIDTH];
	for (uint i = 0u; i < dims[1]; i++)
		x[i] = feats[tid * dims[1] + i];
	float o[8];
	mlp_forward(x, blob, dims[1], dims[2], dims[3], dims[4], dims[5], o);
	for (uint k = 0u; k < dims[4]; k++)
		outs[tid * dims[4] + k] = o[k];
}

// CTRL-86 S1: the plant lag's spin-down coefficient — twin of actuator_spec.rs alphas()
// (the spin-up settling time when the lag is symmetric). Read only under FC_ACTUATOR_EXT.
inline float lag_alpha_down(constant Params &P)
{
	float t = (P.motor_settling_time_down_s > 0.0f) ? P.motor_settling_time_down_s : P.motor_settling_time_s;
	return 4.0f * P.dt / max(t, 4.0f * P.dt);
}

// ---- W2 disturbance counter-RNG — bit-for-bit twin of controller.rs --------
// dist_hash_u32 / dist_uniform / dist_gauss / channel ids. The canonical
// channel-id registry lives in controller.rs (DIST_CH_*); do NOT renumber here.
constant uint DIST_CH_GUST = 0u;
constant uint DIST_CH_GYRO = 1u;
constant uint DIST_CH_GYRO_BIAS = 2u;
constant uint DIST_CH_ACCEL = 3u;
// QSR/PLN stochastic-decode coin channel (twin of controller.rs DIST_CH_MEM_COIN):
// axis=motor, k=level, step=physical step t → a fresh per-timestep firing coin.
constant uint DIST_CH_MEM_COIN = 4u;
// W2.4: D5 freeze-start draw (axis 0, k 0, per step) + D7 per-episode torque
// scale (axis 0..2, k 0, step 0) — twins of controller.rs DIST_CH_DROPOUT /
// DIST_CH_TORQUE_SCALE.
constant uint DIST_CH_DROPOUT = 5u;
constant uint DIST_CH_TORQUE_SCALE = 6u;
constant uint DIST_CH_EP_SEED = 15u;
// D6 observation-latency ring length (twin of controller.rs IMU_RING_LEN).
constant uint DIST_IMU_RING = 8u;
constant float DIST_TWO_PI = 6.2831855f; // same f32 literal as Rust

inline uint dist_hash(uint seed, uint step, uint axis, uint channel, uint k)
{
	uint rng = seed + step * 2654435761u + axis * 1000003u + channel * 97780813u + k * 668265263u;
	if (rng == 0u)
		rng = 1u;
	rng ^= rng << 13;
	rng ^= rng >> 17;
	rng ^= rng << 5;
	return rng;
}

inline float dist_uniform(uint seed, uint step, uint axis, uint channel, uint k)
{
	return float(dist_hash(seed, step, axis, channel, k) >> 8) / 16777216.0f;
}

// Box-Muller over sub-draws k=0 (radius, ln-clamped like Rust) and k=1 (angle).
inline float dist_gauss(uint seed, uint step, uint axis, uint channel)
{
	float u1 = fmax(dist_uniform(seed, step, axis, channel, 0u), 1e-7f);
	float u2 = dist_uniform(seed, step, axis, channel, 1u);
	return wnn_det_box_muller(u1, u2); // CTRL-173: controller.rs dist_gauss bit for bit
}

// ---- CTRL-100 (ABI 75): the position sensor — bit-for-bit twin of pos_sensor.rs ---------
// (PosSensor::new / observe / advance; one read per physical step, then the commit and the
// ring push, exactly what AttitudeSim::step does after the host's pos_obs()).
constant uint DIST_CH_POS_SENSOR = 11u;

struct PsState
{
	float held[6];
	float drift[2];
	float scale[2];
	float off;
	uint ns[6];
	uint ds[2];
	bool have[2];
};

inline float ps_unit(uint h)
{
	return float(h >> 8) / 16777216.0f;
}

// pos_sensor::fmix32 (MurmurHash3 finalizer) / ps_uniform / ps_gauss.
inline uint ps_fmix(uint h)
{
	h ^= h >> 16;
	h *= 0x85ebca6bu;
	h ^= h >> 13;
	h *= 0xc2b2ae35u;
	h ^= h >> 16;
	return h;
}

inline float ps_uniform(uint seed, uint t, uint k)
{
	return ps_unit(ps_fmix(dist_hash(seed, t, 0u, DIST_CH_POS_SENSOR, k)));
}

inline float ps_gauss(uint seed, uint t)
{
	float u1 = fmax(ps_uniform(seed, t, 0u), 1e-7f);
	float u2 = ps_uniform(seed, t, 1u);
	return wnn_det_box_muller(u1, u2); // CTRL-173: pos_sensor.rs ps_gauss bit for bit
}

// pos_sensor::pos_seed — the episode seed is the channel-15 coin seed (< 2^32, so
// dist_seed32 is the identity on the CPU side).
inline uint ps_seed(uint ep, uint k)
{
	return dist_hash(ep, 0u, k, DIST_CH_POS_SENSOR, 2u);
}

inline void ps_init(constant Params &P, thread PsState &S, uint ep)
{
	for (uint k = 0u; k < 6u; k++)
	{
		S.ns[k] = ps_seed(ep, k);
		S.held[k] = 0.0f;
	}
	S.ds[0] = ps_seed(ep, 6u);
	S.ds[1] = ps_seed(ep, 7u);
	float k = P.ps_f[4], a = P.ps_f[5];
	for (uint i = 0u; i < 2u; i++)
	{
		S.scale[i] = (k > 0.0f) ? fma(2.0f * k, ps_unit(ps_seed(ep, 8u + i)), 1.0f - k) : 1.0f;
		S.drift[i] = 0.0f;
		S.have[i] = false;
	}
	S.off = (a > 0.0f) ? fma(2.0f * a, ps_unit(ps_seed(ep, 10u)), -a) : 0.0f;
}

inline bool ps_dropped(constant Params &P, thread const PsState &S, uint g, uint t)
{
	return P.ps_f[6] > 0.0f && ps_uniform(S.ds[g], t, 0u) < P.ps_f[6];
}

// PosSensor::fresh_xy, committed (drift advances on every refresh, dropped or not).
inline void ps_refresh_xy(constant Params &P, thread PsState &S, thread const float *src, uint t)
{
	float f[6];
	for (uint a = 0u; a < 2u; a++)
	{
		float v = src[3u + a];
		float vm = (P.ps_f[4] > 0.0f) ? S.scale[a] * v : v;
		if (P.ps_f[1] > 0.0f)
			vm = fma(P.ps_f[1], ps_gauss(S.ns[3u + a], t), vm);
		float xm = src[a];
		if (P.ps_u[3] == 1u)
		{
			S.drift[a] = fma(vm - v, P.ps_f[7], S.drift[a]);
			xm = xm + S.drift[a];
		}
		if (P.ps_f[0] > 0.0f)
			xm = fma(P.ps_f[0], ps_gauss(S.ns[a], t), xm);
		f[a] = xm;
		f[3u + a] = vm;
	}
	if (!(ps_dropped(P, S, 0u, t) && S.have[0]))
	{
		S.held[0] = f[0];
		S.held[1] = f[1];
		S.held[3] = f[3];
		S.held[4] = f[4];
		S.have[0] = true;
	}
}

// PosSensor::fresh_z, committed.
inline void ps_refresh_z(constant Params &P, thread PsState &S, thread const float *src, uint t)
{
	float z = src[2], w = src[5];
	if (P.ps_f[5] > 0.0f)
		z = z + S.off;
	if (P.ps_f[2] > 0.0f)
		z = fma(P.ps_f[2], ps_gauss(S.ns[2], t), z);
	if (P.ps_f[3] > 0.0f)
		w = fma(P.ps_f[3], ps_gauss(S.ns[5], t), w);
	if (!(ps_dropped(P, S, 1u, t) && S.have[1]))
	{
		S.held[2] = z;
		S.held[5] = w;
		S.have[1] = true;
	}
}

// One physical step: `io` holds the truth [x, y, z, vx, vy, vz] in and the measurement out.
inline void ps_step(constant Params &P, thread PsState &S, thread float *ring, uint t, thread float *io)
{
	uint d = P.ps_u[0];
	uint ts = (t >= d) ? (t - d) : 0u;
	float src[6];
	for (uint i = 0u; i < 6u; i++)
		src[i] = (ts == t) ? io[i] : ring[(ts % PS_RING) * 6u + i];
	if (t % P.ps_u[1] == 0u)
		ps_refresh_xy(P, S, src, t);
	if (t % P.ps_u[2] == 0u)
		ps_refresh_z(P, S, src, t);
	for (uint i = 0u; i < 6u; i++)
	{
		ring[(t % PS_RING) * 6u + i] = io[i];
		io[i] = S.held[i];
	}
}

// Mirror of controller.rs decoded_to_delta: map a Strategy-5 decode in [0,1] to a
// per-step PWM delta in [-delta_max, +delta_max], piecewise-linear about the
// mode-derived neutral `n` (P.residual_neutral; QUAD 0.75 — ABI 12).
inline float shape_gamma(float t, float gamma)
{
	if (gamma == 1.0f)
		return t; // exact no-op, matches Rust
	return copysign(wnn_det_pow(fabs(t), gamma), t); // CTRL-173: controller.rs shape_gamma twin
}

inline float decoded_to_delta(float decoded, float delta_max, float n, float gamma)
{
	float t = (decoded >= n) ? (decoded - n) / (1.0f - n)
													 : (decoded - n) / n;
	return shape_gamma(t, gamma) * delta_max;
}

// ---- quaternion / vector helpers (mirror controller.rs) ---------------------

// CTRL-173 (ABI 114): the CPU's cross3 spelled out — metal::cross is a library routine whose
// rounding (measured: the z component of ω × Iω) is not the CPU's two products and a subtract.
inline float3 cross3(float3 a, float3 b)
{
	return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

inline float4 q_mul(float4 a, float4 b)
{
	return float4(
			a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
			a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
			a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
			a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x);
}
inline float4 q_norm(float4 q)
{
	float n = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
	return n > 0.0f ? q / n : float4(1.0f, 0.0f, 0.0f, 0.0f);
}
// rotate WORLD vector to BODY: q* . v . q  (q stored as (w,x,y,z) in .xyzw)
inline float3 rotate_world_to_body(float4 q, float3 v)
{
	float4 conj = float4(q.x, -q.y, -q.z, -q.w);
	float4 vq = float4(0.0f, v.x, v.y, v.z);
	float4 t = q_mul(conj, vq);
	float4 r = q_mul(t, q);
	return float3(r.y, r.z, r.w);
}
// v_world = q·v_body·q* — twin of controller.rs rotate_body_to_world (ABI 32
// rotor drag). Same (w,x,y,z)-in-.xyzw storage as rotate_world_to_body.
inline float3 rotate_body_to_world(float4 q, float3 v)
{
	float4 conj = float4(q.x, -q.y, -q.z, -q.w);
	float4 vq = float4(0.0f, v.x, v.y, v.z);
	float4 t = q_mul(q, vq);
	float4 r = q_mul(t, conj);
	return float3(r.y, r.z, r.w);
}

// =============================================================================
// THE ideal tilt (CTRL-177, ABI 118) — BIT-IDENTICAL twin of ideal_tilt.rs, the only copy of the law on the GPU
// (controller_ideal_tilt_probe pins it).
// One axis of the wanted acceleration: (ff + ωn²·e) + 2ζωn·ev, or ωn²·e + 2ζωn·ev without a feed-forward.
inline float tilt_accel(float w2, float c2, float e, float ev, float ff, bool use_ff)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	return use_ff ? ((ff + w2 * e) + c2 * ev) : (w2 * e + c2 * ev);
}

// (roll, pitch) in .xy, each clamped to ±max_tilt. exact: pitch = atan2(a_x, g), roll = atan2(−a_y, √(a_x² + g²));
// simple: pitch = a_x / g, roll = −a_y / g.
inline float2 ideal_tilt(bool exact, float ax, float ay, float g, float max_tilt)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float2 rp = exact ? float2(wnn_det_atan2(-ay, precise::sqrt(ax * ax + g * g)), wnn_det_atan2(ax, g))
	                  : float2(precise::divide(-ay, g), precise::divide(ax, g));
	return float2(clamp(rp.x, -max_tilt, max_tilt), clamp(rp.y, -max_tilt, max_tilt));
}

// The exact tilt as the yaw-0 quaternion whose thrust axis points along (a_x, a_y, g) — ideal_tilt.rs exact_quat.
inline float4 ideal_tilt_quat(float ax, float ay, float g, float cm, float sm)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float hp = precise::sqrt(ax * ax + g * g);
	float cp = precise::divide(g, hp), sp = precise::divide(ax, hp);
	if (cp < cm)
	{
		cp = cm;
		sp = copysign(sm, ax);
	}
	float n = precise::sqrt(ax * ax + ay * ay + g * g);
	float cr = precise::divide(hp, n), sr = precise::divide(-ay, n);
	if (cr < cm)
	{
		cr = cm;
		sr = copysign(sm, -ay);
	}
	float chr = precise::sqrt(precise::divide(1.0f + cr, 2.0f)), shr = precise::divide(sr, 2.0f * chr); // CTRL-176: ideal_tilt.rs half
	float chp = precise::sqrt(precise::divide(1.0f + cp, 2.0f)), shp = precise::divide(sp, 2.0f * chp);
	return float4(chr * chp, shr * chp, chr * shp, -shr * shp);
}

// =============================================================================

// The position loop's HOLD tilt (roll, pitch) in .xy from the horizontal error (target − position) and velocity, the
// SIMPLE law — twin of PositionLoop::tilt_ref / TiltRefErr::tilt_ref, the L1 student feature (tilt_ref_err_target).
inline float2 tilt_ref_rp(float ex, float vx, float ey, float vy, float bxy, float omega, float zeta, float max_tilt)
{
	float w2 = omega * omega;
	float c2 = 2.0f * zeta * omega;
	return ideal_tilt(false, tilt_accel(w2, c2, ex, -vx, 0.0f, false), tilt_accel(w2, c2, ey, -vy, 0.0f, false), bxy, max_tilt);
}

// CTRL-101 Amendment 2 (ABI 78): the G5 reference under tracking by the EXACT thrust-vector map
// — BIT-IDENTICAL twin of track_g5.rs track_g5_quat (strict FP; only + − × ÷ √ copysign):
// a = (a(l) + k_d·v(l) + ωn²·(p(r) − p)) + 2ζωn·(v(r) − v); pitch (cos, sin) = (g, a_x)/√(a_x² + g²),
// roll (cos, sin) = (√(a_x² + g²), −a_y)/‖(a, g)‖, each clamped at (cm, sm), then half angles and
// the yaw-0 ZYX product. `r` / `l` = float indices of rows k and k + lead in `tab` (CTRL-117:
// tilt_ref_quat_track reads l at k + trk_att_lead — the lead under `led`, k itself under `now`).
inline float4 track_g5_quat(device const float *tab, uint r, uint l, float4 s, float w2, float c2, float kd, float g,
														float cm, float sm)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float ax = tilt_accel(w2, c2, tab[r + 0u] - s.x, tab[r + 2u] - s.z, tab[l + 4u] + kd * tab[l + 2u], true);
	float ay = tilt_accel(w2, c2, tab[r + 1u] - s.y, tab[r + 3u] - s.w, tab[l + 5u] + kd * tab[l + 3u], true);
	return ideal_tilt_quat(ax, ay, g, cm, sm);
}

// CTRL-176 (ABI 117): the HOLD reference, the same exact map on a target at rest at the origin —
// twin of track_g5.rs hold_g5_quat.
inline float4 tilt_ref_quat(float xp, float yp, float vxp, float vyp, constant Params &P)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float w2 = P.att_ref_omega * P.att_ref_omega;
	float c2 = 2.0f * P.att_ref_zeta * P.att_ref_omega;
	float ax = tilt_accel(w2, c2, 0.0f - xp, 0.0f - vxp, 0.0f, false);
	float ay = tilt_accel(w2, c2, 0.0f - yp, 0.0f - vyp, 0.0f, false);
	return ideal_tilt_quat(ax, ay, P.att_ref_bxy, P.trk_g5_cos, P.trk_g5_sin);
}

inline float4 tilt_ref_quat_track(float xp, float yp, float vxp, float vyp, device const float *tab, uint base, uint k,
																	constant Params &P)
{
	uint r = base + min(k, P.trk_rows - 1u) * 6u;
	uint l = base + min(k + P.trk_att_lead, P.trk_rows - 1u) * 6u;
	float w2 = P.att_ref_omega * P.att_ref_omega;
	float c2 = 2.0f * P.att_ref_zeta * P.att_ref_omega;
	return track_g5_quat(tab, r, l, float4(xp, yp, vxp, vyp), w2, c2, P.rotor_drag, P.att_ref_bxy, P.trk_g5_cos, P.trk_g5_sin);
}

// Mahony complementary filter — BIT-IDENTICAL twin of mahony_f32.rs MahonyF32::update
// (ABI 61; same operation order). State: q (w,x,y,z) in .xyzw + the integral term.
// Returns nothing; the caller reads the predicted body "up" via mahony_up.
// STRICT FP in this scope only: the rollout library is compiled fast-math, which would
// approximate the divides / sqrt and fuse mul-adds. safe math + contract(off) + explicit
// precise::sqrt / precise::divide make every op the IEEE f32 op the CPU and the MCU
// perform (measured: the pragma alone still left sqrt approximate — 1 ulp at step 4;
// pin: ctrl61_f32_estimator_tests.rs).
inline void mahony_update(thread float4 &mq, thread float *mint, float3 gyro, float3 acc,
                          float kp, float ki, float dt)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float w = mq.x, x = mq.y, y = mq.z, z = mq.w;
	float gx = gyro.x, gy = gyro.y, gz = gyro.z;
	float ax = acc.x, ay = acc.y, az = acc.z;
	float nrm = precise::sqrt(ax * ax + ay * ay + az * az);
	if (nrm > 1e-9f)
	{
		ax = precise::divide(ax, nrm);
		ay = precise::divide(ay, nrm);
		az = precise::divide(az, nrm);
		float vx = 2.0f * (x * z - w * y);
		float vy = 2.0f * (w * x + y * z);
		float vz = w * w - x * x - y * y + z * z;
		float ex = ay * vz - az * vy;
		float ey = az * vx - ax * vz;
		float ez = ax * vy - ay * vx;
		if (ki > 0.0f)
		{
			mint[0] += ki * ex * dt;
			mint[1] += ki * ey * dt;
			mint[2] += ki * ez * dt;
		}
		gx += kp * ex + mint[0];
		gy += kp * ey + mint[1];
		gz += kp * ez + mint[2];
	}
	float hdt = 0.5f * dt;
	float dw = (-x * gx - y * gy - z * gz) * hdt;
	float dx = (w * gx + y * gz - z * gy) * hdt;
	float dy = (w * gy - x * gz + z * gx) * hdt;
	float dz = (w * gz + x * gy - y * gx) * hdt;
	w += dw;
	x += dx;
	y += dy;
	z += dz;
	float n = precise::sqrt(w * w + x * x + y * y + z * z);
	n = (n > 0.0f) ? n : 1.0f;
	mq = float4(precise::divide(w, n), precise::divide(x, n), precise::divide(y, n), precise::divide(z, n));
}

// The estimate's predicted body-frame "up" (world +z in the body frame) — the
// vector the WNN's attitude features read in place of the accelerometer when
// the estimator is on (twin of att_estimator.rs up_from_quat; ABI 61: strict FP, bit-identical).
inline float3 mahony_up(float4 mq)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float w = mq.x, x = mq.y, y = mq.z, z = mq.w;
	return float3(2.0f * (x * z - w * y), 2.0f * (w * x + y * z), w * w - x * x - y * y + z * z);
}

// Yaw-anchor: ZYX (Tait-Bryan) yaw angle (rad) from a (w,x,y,z) quaternion —
// the bit-for-bit twin of controller.rs `yaw_from_quat`. q stored (w,x,y,z) in
// .xyzw ⇒ w=q.x, x=q.y, y=q.z, z=q.w. Seeds the GPU yaw heading from q0.
inline float yaw_from_quat(float4 q)
{
	return wnn_det_atan2(2.0f * (q.x * q.w + q.y * q.z),
	                     1.0f - 2.0f * (q.z * q.z + q.w * q.w)); // CTRL-173: mahony_f32::yaw_det
}

// ---- E5 residual baseline: analytic PID (mirror AttitudePidRs::step_rs, f32) ---
// wrap to (-π, π]; twin of controller.rs wrap_angle_f64.
inline float pid_wrap(float a)
{
	while (a > M_PI_F)
		a -= 2.0f * M_PI_F;
	while (a <= -M_PI_F)
		a += 2.0f * M_PI_F;
	return a;
}
// CTRL-173 (ABI 114): THE det xyz Tait-Bryan euler of a (w, x, y, z) quaternion in .xyzw —
// pid_firmware.rs quat_to_euler_f32 twin; the legacy PID, the firmware cascade and the wobble read it.
inline float3 det_euler(float4 q)
{
	float w = q.x, x = q.y, y = q.z, z = q.w;
	float roll = wnn_det_atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
	float sinp = 2.0f * (w * y - z * x);
	float pitch = (sinp >= 1.0f)		? (M_PI_F * 0.5f)
								: (sinp <= -1.0f) ? (-M_PI_F * 0.5f)
																	: wnn_det_asin(sinp);
	float yaw = wnn_det_atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
	return float3(roll, pitch, yaw);
}
// One PID cycle from (q, gyro, target) → out_pwm[4]; mutates the per-thread
// integral state pid_i[3] (roll,pitch,yaw). q stored (w,x,y,z) in .xyzw.
// ---- Firmware PID cascade (twin of controller/pid_firmware.rs) ---------------
// State lives in the SAME thread array the legacy loop uses (pid_i), which is sized
// PIDFW_STATE. The legacy path touches only [0..3), so growing the array cannot change
// it. Layout:
//    0.. 3  attitude-loop integral (roll,pitch,yaw)
//    3.. 6  rate-loop integral
//    6.. 9  attitude-loop prev_measured (the ANGLE — its derivative matters for yaw)
//    9..12  rate-loop prev_measured (the body rate)
//   12..15  lpf2p delay element 1, per axis
//   15..18  lpf2p delay element 2, per axis
//   18..21  HELD per-axis force offset (N), reused on the decimated ticks
//   21      tick counter
//   22      first-sample flag (0 = no derivative yet, matching pid.c's first update)
inline float pidfw_pid(thread float *st, uint i_integ, uint i_prev, float sp,
											 float measured, bool wrap, float kp, float ki, float kd,
											 float i_limit, float out_limit, bool first,
											 thread float *lpf_d1, thread float *lpf_d2,
											 constant Params &P, float dt)
// (The rate-D filter is P.pidfw_lpf / P.pidfw_filter_on — the residual baseline's
// cascade and, ABI 38, the CTBR inner stage: the two never coexist.)
{
	float error = sp - measured;
	if (wrap)
		error = pid_wrap(error);
	st[i_integ] += error * dt;
	if (i_limit != 0.0f)
		st[i_integ] = clamp(st[i_integ], -i_limit, i_limit);
	float deriv = first ? 0.0f : -(measured - st[i_prev]) / dt;
	if (P.pidfw_filter_on != 0u && lpf_d1 != nullptr)
	{
		// filter.c lpf2pApply, verbatim.
		float d0 = deriv - (*lpf_d1) * P.pidfw_lpf[3] - (*lpf_d2) * P.pidfw_lpf[4];
		if (!isfinite(d0))
			d0 = deriv;
		float o = d0 * P.pidfw_lpf[0] + (*lpf_d1) * P.pidfw_lpf[1] + (*lpf_d2) * P.pidfw_lpf[2];
		*lpf_d2 = *lpf_d1;
		*lpf_d1 = d0;
		deriv = o;
	}
	st[i_prev] = measured;
	float out = kp * error + ki * st[i_integ] + kd * deriv;
	if (out_limit != 0.0f)
		out = clamp(out, -out_limit, out_limit);
	return out;
}

// ABI 38 (CTRL-27): the cascade in two halves — pid_firmware.rs AttStageFw /
// RateStageFw — for the CTBR inner stage (and its GPU identity hook). The residual
// baseline's pidfw_step below keeps its ABI-37 fused text.
inline float pidfw_cascade_dt(constant Params &P)
{
	// dt of the CASCADE, not the physical step: it runs at attitude_hz. CTRL-173 (ABI 115): the host's
	// f32 (1 / attitude_hz), the CPU PidCh's dt (was decimation * P.dt, an ulp off at 100 Hz).
	return P.pidfw_dt;
}

// Attitude half: euler error -> body-rate setpoint (rad/s) per axis. Measured is
// the ANGLE (its D-term differentiates the angle — matters for yaw alone, kd 0.35).
// Only yaw wraps. Reads/writes the attitude slots of `st` (0..3, 6..9).
inline void pidfw_att_half(float4 q, thread const float *target, constant Params &P,
													 thread float *st, bool first, thread float *rate_sp)
{
	float3 e3_ = det_euler(q);
	float rpy[3] = {e3_.x, e3_.y, e3_.z};
	float dt = pidfw_cascade_dt(P);
	for (uint i = 0u; i < 3u; i++)
		rate_sp[i] = pidfw_pid(st, i, 6u + i, target[i], rpy[i], i == 2u,
													 P.pidfw_att[i * 4 + 0], P.pidfw_att[i * 4 + 1], P.pidfw_att[i * 4 + 2],
													 P.pidfw_att[i * 4 + 3], 0.0f, first, nullptr, nullptr, P, dt);
}

// Rate half: body-rate setpoint -> per-axis force offset (N), HELD in st[18..21].
// Measured is the body rate; its derivative is the filtered one. Rate slots of
// `st` (3..6, 9..12, 12..18 filter, 18..21 held force).
inline void pidfw_rate_half(thread const float *rate_sp, thread const float *gyro, constant Params &P,
														thread float *st, bool first)
{
	float dt = pidfw_cascade_dt(P);
	for (uint i = 0u; i < 3u; i++)
		st[18u + i] = pidfw_pid(st, 3u + i, 9u + i, rate_sp[i], gyro[i], false,
														P.pidfw_rate[i * 4 + 0], P.pidfw_rate[i * 4 + 1], P.pidfw_rate[i * 4 + 2],
														P.pidfw_rate[i * 4 + 3], P.pidfw_out_limit_n, first,
														&st[12u + i], &st[15u + i], P, dt);
}

// Per-axis force offset (N) -> per-motor thrust -> pwm. Firmware halves roll/pitch
// and does NOT halve yaw. thrust = k_thrust*pwm^2 so pwm = sqrt(t/kt).
inline void pidfw_mix(thread const float *st, constant Params &P, thread float *out_pwm)
{
	float r = st[18] * 0.5f, pi_ = st[19] * 0.5f, yv = st[20];
	float h = P.pidfw_hover_n, kt = P.pidfw_k_thrust;
	float t0 = h - pi_ + yv, t1 = h - r - yv, t2 = h + pi_ + yv, t3 = h + r - yv;
	out_pwm[0] = sqrt(clamp(t0, 0.0f, kt) / kt); // M0 front
	out_pwm[1] = sqrt(clamp(t1, 0.0f, kt) / kt); // M1 right
	out_pwm[2] = sqrt(clamp(t2, 0.0f, kt) / kt); // M2 rear
	out_pwm[3] = sqrt(clamp(t3, 0.0f, kt) / kt); // M3 left
}

inline void pidfw_step(float4 q, thread const float *gyro, constant Params &P,
											 thread float *st, thread float *out_pwm)
{
	// ABI 38: kept VERBATIM from ABI 37 (fused attitude+rate loop). Re-expressing it
	// through pidfw_att_half/pidfw_rate_half is the same arithmetic in principle but
	// moved the Metal codegen's bits (abi38_gpu_pidfw_residual_rows pin), so the
	// residual baseline keeps this exact text and the CTBR path uses the halves.
	uint tick = (uint)st[21];
	if (tick % max(P.pidfw_decimation, 1u) == 0u)
	{
		float w = q.x, x = q.y, y = q.z, z = q.w;
		float rpy[3];
		rpy[0] = wnn_det_atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
		float sinp = 2.0f * (w * y - z * x);
		rpy[1] = (sinp >= 1.0f)		 ? (M_PI_F * 0.5f)
						 : (sinp <= -1.0f) ? (-M_PI_F * 0.5f)
															 : wnn_det_asin(sinp);
		rpy[2] = wnn_det_atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
		float target[3] = {P.target0, P.target1, P.target2};
		bool first = st[22] == 0.0f;
		// dt of the CASCADE, not the physical step: it runs at attitude_hz, so its
		// timestep is decimation * P.dt.
		float dt = pidfw_cascade_dt(P);
		for (uint i = 0u; i < 3u; i++)
		{
			// Attitude loop: measured is the ANGLE (so its D-term differentiates the
			// angle — matters for yaw alone, kd 0.35). Only yaw wraps.
			float rate_sp = pidfw_pid(st, i, 6u + i, target[i], rpy[i], i == 2u,
																P.pidfw_att[i * 4 + 0], P.pidfw_att[i * 4 + 1], P.pidfw_att[i * 4 + 2],
																P.pidfw_att[i * 4 + 3], 0.0f, first, nullptr, nullptr, P, dt);
			// Rate loop: measured is the body rate; its derivative is the filtered one.
			st[18u + i] = pidfw_pid(st, 3u + i, 9u + i, rate_sp, gyro[i], false,
															P.pidfw_rate[i * 4 + 0], P.pidfw_rate[i * 4 + 1], P.pidfw_rate[i * 4 + 2],
															P.pidfw_rate[i * 4 + 3], P.pidfw_out_limit_n, first,
															&st[12u + i], &st[15u + i], P, dt);
		}
		st[22] = 1.0f;
	}
	st[21] = (float)(tick + 1u);
	// Per-axis force offset (N) -> per-motor thrust -> pwm. Firmware halves roll/pitch
	// and does NOT halve yaw. thrust = k_thrust*pwm^2 so pwm = sqrt(t/kt).
	float r = st[18] * 0.5f, pi_ = st[19] * 0.5f, yv = st[20];
	float h = P.pidfw_hover_n, kt = P.pidfw_k_thrust;
	float t0 = h - pi_ + yv, t1 = h - r - yv, t2 = h + pi_ + yv, t3 = h + r - yv;
	out_pwm[0] = sqrt(clamp(t0, 0.0f, kt) / kt); // M0 front
	out_pwm[1] = sqrt(clamp(t1, 0.0f, kt) / kt); // M1 right
	out_pwm[2] = sqrt(clamp(t2, 0.0f, kt) / kt); // M2 rear
	out_pwm[3] = sqrt(clamp(t3, 0.0f, kt) / kt); // M3 left
}

// ABI 38: one physical tick of the CTBR inner stage (ctbr.rs CtbrInner::fly /
// RateStageFw::step): run the rate half on the update ticks with the HELD
// setpoint sp[1..4], hold the force otherwise, mix, then add the collective
// sp[0] + transport uniformly and clamp — the PID teacher's composition. A zero
// offset leaves the mixer's output untouched (RateStageFw::step's early return).
inline void ctbr_inner_tick(thread const float *sp, float transport, thread const float *gyro,
														constant Params &P, thread float *st, thread float *out_pwm)
{
	uint tick = (uint)st[21];
	if (tick % max(P.pidfw_decimation, 1u) == 0u)
	{
		bool first = st[22] == 0.0f;
		float rate_sp[3] = {sp[1], sp[2], sp[3]};
		pidfw_rate_half(rate_sp, gyro, P, st, first);
		st[22] = 1.0f;
	}
	st[21] = (float)(tick + 1u);
	pidfw_mix(st, P, out_pwm);
	float off = transport + sp[0];
	if (off != 0.0f)
		for (uint m = 0u; m < 4u; m++)
			out_pwm[m] = clamp(out_pwm[m] + off, 0.0f, 1.0f);
}

inline void pid_step(float4 q, thread const float *gyro, constant Params &P,
										 thread float *pid_i, thread float *out_pwm)
{
	// Firmware cascade when the host supplied its gains; otherwise the legacy
	// single-loop PID below, untouched and bit-identical.
	if (P.pidfw_on != 0u)
	{
		pidfw_step(q, gyro, P, pid_i, out_pwm);
		return;
	}
	// quat → euler: CTRL-173 (ABI 114) the det twin (controller.rs AttitudePidRs::step_rs, f32).
	float3 rpy_ = det_euler(q);
	float roll = rpy_.x, pitch = rpy_.y, yaw = rpy_.z;

	float e_roll = pid_wrap(P.target0 - roll);
	float e_pitch = pid_wrap(P.target1 - pitch);
	float e_yaw = pid_wrap(P.target2 - yaw);

	pid_i[0] = clamp(pid_i[0] + e_roll * P.dt, -P.pid_iclamp_rp, P.pid_iclamp_rp);
	pid_i[1] = clamp(pid_i[1] + e_pitch * P.dt, -P.pid_iclamp_rp, P.pid_iclamp_rp);
	pid_i[2] = clamp(pid_i[2] + e_yaw * P.dt, -P.pid_iclamp_yaw, P.pid_iclamp_yaw);

	float a = P.pid_authority;
	float u_roll = clamp(P.pid_kp_rp * e_roll + P.pid_ki_rp * pid_i[0] - P.pid_kd_rp * gyro[0], -a, a);
	float u_pitch = clamp(P.pid_kp_rp * e_pitch + P.pid_ki_rp * pid_i[1] - P.pid_kd_rp * gyro[1], -a, a);
	float u_yaw = clamp(P.pid_kp_yaw * e_yaw + P.pid_ki_yaw * pid_i[2] - P.pid_kd_yaw * gyro[2], -a, a);

	float base = P.pid_hover;
	out_pwm[0] = clamp(base - u_pitch + u_yaw, 0.0f, 1.0f); // M0 front
	out_pwm[1] = clamp(base - u_roll - u_yaw, 0.0f, 1.0f);	// M1 right
	out_pwm[2] = clamp(base + u_pitch + u_yaw, 0.0f, 1.0f); // M2 rear
	out_pwm[3] = clamp(base + u_roll - u_yaw, 0.0f, 1.0f);	// M3 left
}

// ---- Overactuated Phase 2: allocator-LQR baseline (mirror AllocBaseline::pwm) ---
// tab layout (optimal.rs to_gpu_blob): [k1, k2x, k2y, k2z, tau_max, f_hover]
// then per-rotor [m0..m5, k_thrust] (7-float stride). τ = clamp(k1·e − k2·rate,
// ±τ_max) per axis → T = M·(τ; 0,0,F_hover) → pwm = √(max(T,0)/k) in [0,1].
// Memoryless (no integral state). Writes NUM_ROTORS PWMs.
inline void alloc_step(float4 q, thread const float *gyro, constant Params &P,
											 device const float *tab, thread float *out_pwm)
{
	// CTRL-173 (ABI 114): the det euler (optimal.rs AllocBaseline::pwm twin, f32).
	float3 rpy_ = det_euler(q);
	float roll = rpy_.x, pitch = rpy_.y, yaw = rpy_.z;

	float k1 = tab[0], tmax = tab[4];
	float e0 = pid_wrap(P.target0 - roll);
	float e1 = pid_wrap(P.target1 - pitch);
	float e2 = pid_wrap(P.target2 - yaw);
	float wrench[6] = {
			clamp(k1 * e0 - tab[1] * gyro[0], -tmax, tmax),
			clamp(k1 * e1 - tab[2] * gyro[1], -tmax, tmax),
			clamp(k1 * e2 - tab[3] * gyro[2], -tmax, tmax),
			0.0f,
			0.0f,
			tab[5],
	};
	for (uint i = 0u; i < NUM_ROTORS; i++)
	{
		device const float *row = tab + 6u + i * 7u;
		float thrust = 0.0f;
		for (uint j = 0u; j < 6u; j++)
			thrust += row[j] * wrench[j];
		out_pwm[i] = clamp(sqrt(max(thrust, 0.0f) / row[6]), 0.0f, 1.0f);
	}
}

// ---- sparse cell lookup (sorted keys + binary search; mirrors sparse_forward) -
inline uint bsearch_cell(device const ulong *keys, device const uchar *vals,
												 uint start, uint count, ulong addr)
{
	if (count == 0u)
		return WNN_CELL_EMPTY;
	uint lo = 0u, hi = count;
	while (lo < hi)
	{
		uint mid = lo + (hi - lo) / 2u;
		ulong k = keys[start + mid];
		if (k == addr)
			return (uint)vals[start + mid];
		else if (k < addr)
			lo = mid + 1u;
		else
			hi = mid;
	}
	return WNN_CELL_EMPTY;
}

// derivatives: (dω, dq) from Euler's eqn + quaternion kinematics
inline void derivatives(float3 omega, float4 q, float3 torque, float3 I,
												thread float3 &d_omega, thread float4 &d_q)
{
	float3 Iw = omega * I;
	float3 cor = cross3(omega, Iw);
	float3 net = torque - cor;
	d_omega = net / I;
	float4 omega_q = float4(0.0f, omega.x, omega.y, omega.z);
	d_q = q_mul(q, omega_q) * 0.5f;
}

// Forward-only parameter view (field names match both Params and TrainParams), so
// forward_state / out_neuron_addr don't depend on which kernel calls them. Each
// kernel builds one on the stack from its own params struct (once per thread).
struct FwdParams
{
	uint num_features, window, n_state, sbpn, obpn, bpf, frame_bits, sensor_total, num_motors;
	uint obs_tilt_p, obs_tilt_i, obs_peraxis_p, obs_peraxis_i, obs_peraxis_yaw, obs_pwm;
	uint obs_yaw_err, obs_yaw_err_i; // yaw-anchor clean scalar channel
	uint dhat_on;										 // L1: d̂ disturbance-observer features
	float dhat_b0, dhat_b1, dhat_b2, dhat_l_gain;
	// SCOPE C STAGE 1 (13/08/2026): the vertical channel — canonical order LAST
	// (after d̂), twin of controller.rs compute_features' tail. All zero ⇒ the
	// pre-stage-1 feature layout, bit-identical.
	uint obs_collective_cmd, obs_alt_err, obs_vz;
	// The step's vertical observation, twin of WnnController::vert_obs. Written
	// by the score kernel from its own z/vz state each step (the train/record
	// kernels leave them 0 and keep the flags off).
	float vert_collective_cmd, vert_alt_err, vert_vz;
	// SCOPE C STAGE 2: the horizontal channel, same discipline — flags copied
	// from Params, per-step (e_x, e_y, v_x, v_y) refreshed by the score kernel
	// from its own x/y state (target = origin, so err = −pos).
	uint obs_pos_err_xy, obs_vel_xy;
	float horiz_err_x, horiz_err_y, horiz_vx, horiz_vy;
	uint out_full_window; // ARM D: output layer reads the full K-frame ring
	uint frame_stride;		// ring shifts once every `frame_stride` pushes (1 = legacy)
	float integral_leak, integral_scale, target0, target1, target2, dt;
	uint memory_mode;		// ABI 12: cell decode/fire-bit semantics
	uint output_decode; // WNN_DECODE_* topology (03/08/2026)
	// ABI 32: the attitude estimator's predicted body "up" for THIS step — what
	// derive_features reads in place of the accelerometer when att_est_on (twin
	// of WnnController's att-estimator path). Score kernel: from its per-thread
	// Mahony filter. Train/record kernels: from the recorded stream (the replay
	// re-applies exactly what deploy saw). APPENDED LAST so the positional
	// initializers that predate it zero-fill (att_est_on = 0 ⇒ legacy).
	uint att_est_on;
	float att_up_x, att_up_y, att_up_z;
	// ARM 3 (12/11/2026): the yaw-integral leak — APPENDED LAST and assigned after the
	// positional initializer (F.yaw_integral_leak = P.yaw_integral_leak) at every site.
	float yaw_integral_leak;
	// L2y' (ABI 52): κ and the slot of cresid_z (the residual block's last), assigned
	// after the initializer at every site under `if (YTP)`; read only when YTP.
	float ytp_kappa;
	uint ytp_cres;
	// Lever 1 (ABI 55): with yfe_on the heading for THIS step is yfe_yaw verbatim (score:
	// mahony_heading of the live filter; train/record: the recorded stream). Assigned after
	// the positional initializer; 0 ⇒ the dead-reckon below, bit-identical.
	uint yfe_on;
	float yfe_yaw;
	// ABI 64 (CTRL-80): τ of the yaw LEAD input, assigned after the initializer at every
	// site under `if (YLEAD)`; read only when YLEAD.
	float ylead_tau;
	// ABI 78 (CTRL-101): the tracking rows (count, ev on, ar on) and THIS step's reference
	// observation [ev_x, ev_y, ar_x, ar_y], assigned by trk_apply under `if (TRK)`; read only
	// when TRK (the tilt law's tracking branch, the tail-relative slot arithmetic).
	uint trk_n;
	uint trk_ev;
	uint trk_ar;
	float trk_evx, trk_evy, trk_arx, trk_ary;
	// CTRL-131/132 (ABI 86), assigned after the positional
	// initializer at every site under `if (XT)`, read only under
	// FC_XTAIL(13): the extra tail rows (tail_extra.rs) — their count (inside trk_n: the block
	// sits after the tracking rows), the position-error integral (on, leak, 1 − leak) and the
	// outer twins (count, source slots).
	uint xt_n;
	uint xt_posi;
	float xt_leak;
	float xt_gain;
	uint xt_twin_n;
	uint xt_src[16]; // ABI 101: == tail_extra::MAX_TWINS (was 12)
	// CTRL-144 arm B (ABI 88): the fz_err row on (xt_fz) and the tilt law's shape it reads
	// (b_xy = g, omega_n, zeta — the kernel's tre_*), assigned with the other xt_* fields.
	uint xt_fz;
	float xt_fz_bxy;
	float xt_fz_omega;
	float xt_fz_zeta;
	// CTRL-221: 1 => the plain sum waits on this step (the tilt law stands at its limit), set by tilt_ref_err_target.
	uint xt_wait;
};

// ABI 61's atan01_det / atan2_det live in common.metal since CTRL-173 (wnn_det_atan01 / wnn_det_atan2).

// Lever 1 (ABI 55): the Mahony quaternion's Euler yaw unwrapped onto the running heading
// h. ABI 61: BIT-IDENTICAL twin of mahony_f32.rs mahony_heading_f32 (yaw through
// atan2_det, wrap in f32 with the f32 π / 2π the CPU uses).
inline float mahony_heading(float h, float4 mq)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float w = mq.x, x = mq.y, y = mq.z, z = mq.w;
	float siny_cosp = 2.0f * (w * z + x * y);
	float cosy_cosp = 1.0f - 2.0f * (y * y + z * z);
	float d = wnn_det_atan2(siny_cosp, cosy_cosp) - h;
	while (d > 3.1415927f)
		d -= 6.2831855f;
	while (d <= -3.1415927f)
		d += 6.2831855f;
	return h + d;
}

// Cell semantics (fire bit, nudge step, nudge distance, the TERNARY empty value
// WNN_PLN_U_EXPECTED) come from common.metal wnn_* — twins of ram_core
// cell_write.rs. CTRL_TERNARY_EMPTY / ctrl_fire_bit / ctrl_nudge_distance /
// slot_set_direct were removed 12/11/2026 (write-rule consolidation).
// Output decode TOPOLOGY (03/08/2026) — orthogonal to memory_mode: WNN_DECODE_* and the
// bank decode / target twins (wnn_map_target_level, wnn_bank_target_bit,
// wnn_bank_decode_from_sums) come from common.metal — twins of ram_core bank_decode.rs
// (CTRL-171: the per-shader copies that lived here were removed).

// ABI 64 (CTRL-80): the yaw LEAD input — twin of yaw_lead.rs YawLead::value: the product,
// then the difference, as two IEEE f32 ops. STRICT FP in this scope (the mahony_update
// rule): the fast-math library would fuse them into one mul-add.
inline float yaw_lead_value(float yaw_err, float gyro_z, float tau)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float d = tau * gyro_z;
	return yaw_err - d;
}

// =============================================================================
// derive_features — section (1) of the per-step forward: append the enabled H2
// derived features to the base sensors and tick the PHYSICAL-TIME accumulators
// (integ[], yaw_heading). Extracted from forward_state (02/07/2026, arm R) so
// action-repeat HOLD steps can tick the accumulators WITHOUT pushing the ring
// or forwarding the state layer — the exact twin of controller.rs
// compute_features() being "called exactly once per timestep". MUST mirror it.
// =============================================================================
// CTRL-144 arm B (ABI 88): the tracking law's specific-thrust command — BIT-IDENTICAL twin of
// tilt_ref_err.rs TiltRefErr::thrust_ref_track: a = (ar + ωn²·e) + 2ζωn·ev (without ar:
// ωn²·e + 2ζωn·ev, the tilt_ref_rp_track command), then √((a_x² + a_y²) + g²), correctly rounded.
inline float xt_fz_ref(thread const FwdParams &P)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float w2 = P.xt_fz_omega * P.xt_fz_omega;
	float c2 = 2.0f * P.xt_fz_zeta * P.xt_fz_omega;
	bool use_ar = P.trk_ar != 0u;
	float ax = tilt_accel(w2, c2, P.horiz_err_x, P.trk_evx, P.trk_arx, use_ar);
	float ay = tilt_accel(w2, c2, P.horiz_err_y, P.trk_evy, P.trk_ary, use_ar);
	float s = ax * ax + ay * ay;
	return precise::sqrt(s + P.xt_fz_bxy * P.xt_fz_bxy);
}

// CTRL-131/132 (ABI 86): the extra tail rows — BIT-IDENTICAL twin of tail_extra.rs
// TailExtra::append (same expressions, same order, strict FP): the leaky position-error
// integral I ← leak·I + (1 − leak)·e (integ[5], integ[6]; reset per episode with integ[]),
// then each outer twin copies its source slot, then (CTRL-144 B) fz_err = acc_z (slot 5) −
// xt_fz_ref. Called at the end of derive_features (every physical step, holds included — the
// CPU compute_features cadence; this step's tracking rows are already in F via trk_apply).
// CTRL-221, xt_posi 2: the plain sum S ← S + e·dt within ±bound (xt_gain = dt, xt_leak = bound), held under xt_wait — the twin of
// sideways_integral.rs bounded_add in f32.
inline float xt_bounded_add(float sum, float e, float h, float lim)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float d = e * h;
	float s = sum + d;
	return s < -lim ? -lim : (s > lim ? lim : s);
}

inline void xt_apply(thread float *sensors, thread const FwdParams &P, thread float *integ)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	uint fi = P.num_features - P.xt_n;
	if (P.xt_posi == 2u)
	{
		if (P.xt_wait == 0u)
		{
			integ[5] = xt_bounded_add(integ[5], P.horiz_err_x, P.xt_gain, P.xt_leak);
			integ[6] = xt_bounded_add(integ[6], P.horiz_err_y, P.xt_gain, P.xt_leak);
		}
		sensors[fi++] = integ[5];
		sensors[fi++] = integ[6];
	}
	else if (P.xt_posi != 0u)
	{
		float ax = P.xt_leak * integ[5];
		float bx = P.xt_gain * P.horiz_err_x;
		integ[5] = ax + bx;
		float ay = P.xt_leak * integ[6];
		float by = P.xt_gain * P.horiz_err_y;
		integ[6] = ay + by;
		sensors[fi++] = integ[5];
		sensors[fi++] = integ[6];
	}
	for (uint j = 0u; j < P.xt_twin_n && j < 16u; j++) // ABI 101
		sensors[fi++] = sensors[P.xt_src[j]];
	if (P.xt_fz != 0u)
	{
		float fz = xt_fz_ref(P);
		sensors[fi++] = sensors[5] - fz;
	}
}

inline void derive_features(
		thread float *sensors, // [num_features]; [0..NUM_FEATURES) prefilled by caller
		thread const FwdParams &P,
		thread float *integ, thread float &yaw_heading,
		thread const float *pwm_feat, // obs_pwm feature source: accumulator − bank anchor (score computes it; train/record load the recorded stream)
		// DOB Fix A (12/08/2026): the pwm the PLANT received last step — dhat trim
		// included. The d̂ observer's model term reads THIS (twin of controller.rs
		// pwm_applied), never the pre-trim accumulator. The score kernel maintains
		// it per episode; the train/record kernels pass pwm_acc (they are guarded
		// off for dhat — see dagger_train use_gpu_split — so it is never read wrong).
		thread const float *pwm_applied,
		// L1 d̂ observer state — per-episode, exactly like integ[]/yaw_heading.
		thread float *dhat, thread float *dhat_last_gyro, thread bool &dhat_have_last)
{
	// H2 derived features — MUST mirror controller.rs compute_features() exactly.
	if (P.num_features > NUM_FEATURES)
	{
		// ABI 32: with the estimator on, attitude comes from its predicted "up"
		// (same formulas — atan2 is scale-free), never the raw accelerometer.
		bool est = (P.att_est_on != 0u);
		float ax = est ? P.att_up_x : sensors[3];
		float ay = est ? P.att_up_y : sensors[4];
		float az = est ? P.att_up_z : sensors[5];
		float tilt = wnn_det_atan2(sqrt(ax * ax + ay * ay), az); // CTRL-173: det_math atan2_det
		float roll_est = wnn_det_atan2(ay, az);
		float pitch_est = wnn_det_atan2(-ax, sqrt(ay * ay + az * az));
		// Yaw-anchored: integrate gyro-z (sensors[2]) with the real dt (heading was
		// seeded to init_yaw at episode reset) → absolute yaw. Else legacy gyro-z sum
		// (constant dt absorbed). Mirrors controller.rs compute_features bit-for-bit.
		bool yaw_anchored = (P.obs_yaw_err != 0u) || (P.obs_yaw_err_i != 0u);
		if (P.yfe_on != 0u)
			yaw_heading = P.yfe_yaw; // Lever 1 (ABI 55): the Mahony heading
		else
			yaw_heading += yaw_anchored ? (sensors[2] * P.dt) : sensors[2];
		float roll_err = P.target0 - roll_est;
		float pitch_err = P.target1 - pitch_est;
		float yaw_err = P.target2 - yaw_heading;
		uint fi = NUM_FEATURES, ii = 0u;
		if (P.obs_tilt_p != 0u)
		{
			sensors[fi++] = tilt;
		}
		if (P.obs_tilt_i != 0u)
		{
			integ[ii] = P.integral_leak * integ[ii] + tilt;
			sensors[fi++] = integ[ii] * P.integral_scale;
			ii++;
		}
		if (P.obs_peraxis_p != 0u)
		{
			sensors[fi++] = roll_err;
			sensors[fi++] = pitch_err;
			if (P.obs_peraxis_yaw != 0u)
			{
				sensors[fi++] = YTP ? (yaw_err - P.ytp_kappa * sensors[P.ytp_cres]) : yaw_err; // L2y'
			} // drop yaw when ref unobservable
		}
		if (P.obs_peraxis_i != 0u)
		{
			// roll/pitch always; yaw only when its dead-reckoned reference is enabled.
			uint npa = (P.obs_peraxis_yaw != 0u) ? 3u : 2u;
			float errs[3] = {roll_err, pitch_err, yaw_err};
			for (uint k = 0u; k < npa; k++)
			{
				float leak = (k == 2u) ? P.yaw_integral_leak : P.integral_leak; // ARM 3: yaw_i_pa
				integ[ii] = leak * integ[ii] + errs[k];
				sensors[fi++] = integ[ii] * P.integral_scale;
				ii++;
			}
		}
		if (P.obs_pwm != 0u)
		{
			for (uint m = 0u; m < P.num_motors; m++)
				sensors[fi++] = pwm_feat[m];
		}
		// Yaw-anchor clean scalar channel (canonical order LAST): proportional yaw
		// error + its leaky integral. yaw_heading is the absolute anchored estimate.
		if (P.obs_yaw_err != 0u)
		{
			sensors[fi++] = YTP ? (yaw_err - P.ytp_kappa * sensors[P.ytp_cres]) : yaw_err; // L2y' (integral below stays raw)
		}
		if (P.obs_yaw_err_i != 0u)
		{
			integ[ii] = P.yaw_integral_leak * integ[ii] + yaw_err; // ARM 3
			sensors[fi++] = integ[ii] * P.integral_scale;
			ii++;
		}
		// ABI 64 (CTRL-80): the yaw LEAD input, directly after the yaw-anchor pair — the
		// value the proportional yaw input carries (its slot, written just above: the lead
		// needs obs_yaw_err), led by τ·gyro_z (sensors[2]). Twin of controller.rs.
		if (YLEAD)
		{
			uint ye = fi - 1u - ((P.obs_yaw_err_i != 0u) ? 1u : 0u);
			sensors[fi] = yaw_lead_value(sensors[ye], sensors[2], P.ylead_tau);
			fi++;
		}
		// L1 d̂ observer (canonical order LAST). Twin of controller.rs
		// compute_features()'s dhat block, which is itself optimal.rs::update_dhat.
		// Fix A (12/08/2026): the model term reads pwm_applied — the action the
		// plant ACTUALLY received last step (trim included) — matching the CPU
		// and the teacher's observe(). sensors[0..3) is the gyro.
		if (P.dhat_on != 0u)
		{
			if (dhat_have_last)
			{
				// '+' mixer inverse — the teacher's observe().
				float u0 = (pwm_applied[3] - pwm_applied[1]) * 0.5f;
				float u1 = (pwm_applied[2] - pwm_applied[0]) * 0.5f;
				float u2 = ((pwm_applied[0] + pwm_applied[2]) - (pwm_applied[1] + pwm_applied[3])) * 0.25f;
				float u[3] = {u0, u1, u2};
				float bb[3] = {P.dhat_b0, P.dhat_b1, P.dhat_b2};
				for (uint a = 0u; a < 3u; a++)
				{
					float rate_dot = (sensors[a] - dhat_last_gyro[a]) / P.dt;
					float residual = rate_dot - bb[a] * u[a] - dhat[a];
					dhat[a] += P.dhat_l_gain * residual;
				}
			}
			for (uint a = 0u; a < 3u; a++)
				dhat_last_gyro[a] = sensors[a];
			dhat_have_last = true;
			sensors[fi++] = dhat[0];
			sensors[fi++] = dhat[1];
			sensors[fi++] = dhat[2];
		}
		// SCOPE C STAGE 1 vertical channel — canonical order LAST, twin of
		// controller.rs compute_features' tail. Raw pass-through, same as the CPU.
		if (P.obs_collective_cmd != 0u)
			sensors[fi++] = P.vert_collective_cmd;
		if (P.obs_alt_err != 0u)
			sensors[fi++] = P.vert_alt_err;
		if (P.obs_vz != 0u)
			sensors[fi++] = P.vert_vz;
		// STAGE 2 horizontal: both axes together, error before velocity — the
		// canonical tail order of controller.rs compute_features.
		if (P.obs_pos_err_xy != 0u)
		{
			sensors[fi++] = P.horiz_err_x;
			sensors[fi++] = P.horiz_err_y;
		}
		if (P.obs_vel_xy != 0u)
		{
			sensors[fi++] = P.horiz_vx;
			sensors[fi++] = P.horiz_vy;
		}
	}
	// CTRL-131/132 (ABI 86): the extra tail rows, LAST — every source slot is final here.
	if (XT && P.xt_n != 0u)
		xt_apply(sensors, P, integ);
}

// L1 of block 10 (ABI 51, --obs-tilt-ref-err): the targets derive_features measures
// roll_err / pitch_err against — (target + tilt reference) + predicted bias — twin
// of tilt_ref_err.rs TiltRefErr::effective_target. The tilt reference is the
// position law (tilt_ref_rp) on
// the student's horizontal observation; the bias prediction is this step's value in
// the sensors' last two slots (abp_step live, abp_rec in a replay). Call AFTER the
// horizontal observation and the bias prediction of the step are in place and
// BEFORE derive_features.
// CTRL-101 (ABI 78, Amendment 2): the TRACKING branch of the student's tilt law — BIT-IDENTICAL
// twin of tilt_ref_err.rs TiltRefErr::tilt_ref_track (same expressions, same order, strict FP,
// atan2_det): a = (ar + ωn²·e) + 2ζωn·ev (without ar: ωn²·e + 2ζωn·ev), then the EXACT map.
inline float2 tilt_ref_rp_track(float ex, float ey, float evx, float evy, float arx, float ary, bool use_ar,
																 float bxy, float omega, float zeta, float max_tilt)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float w2 = omega * omega;
	float c2 = 2.0f * zeta * omega;
	return ideal_tilt(true, tilt_accel(w2, c2, ex, evx, arx, use_ar), tilt_accel(w2, c2, ey, evy, ary, use_ar), bxy, max_tilt);
}

// CTRL-101: the slot every tail-relative block (cascade, bias predictor) counts back from —
// the layout end minus the tracking rows. Folds to num_features when TRK is off.
inline uint trk_tail(uint num_features, uint trk_n)
{
	return num_features - (TRK ? trk_n : 0u);
}

inline void tilt_ref_err_target(thread FwdParams &F, float target0, float target1, thread const float *sensors,
																float bxy, float omega, float zeta, float max_tilt)
{
	float2 rp = (TRK && F.trk_ev != 0u)
									? tilt_ref_rp_track(F.horiz_err_x, F.horiz_err_y, F.trk_evx, F.trk_evy, F.trk_arx, F.trk_ary, F.trk_ar != 0u,
																			bxy, omega, zeta, max_tilt)
									: tilt_ref_rp(F.horiz_err_x, F.horiz_vx, F.horiz_err_y, F.horiz_vy, bxy, omega, zeta, max_tilt);
	if (XT)
		F.xt_wait = (fabs(rp.x) >= max_tilt || fabs(rp.y) >= max_tilt) ? 1u : 0u; // tilt_ref_err.rs at_limit
	uint te = trk_tail(F.num_features, F.trk_n);
	F.target0 = (target0 + rp.x) + sensors[te - 2u];
	F.target1 = (target1 + rp.y) + sensors[te - 1u];
}

// CTRL-101: THIS step's reference observation into F (for the tilt law) and into the layout's
// tail rows — twin of track_obs.rs TrackObs::append (ev then ar, each when on).
inline void trk_apply(thread float *sensors, thread FwdParams &F, float4 r)
{
	F.trk_evx = r.x;
	F.trk_evy = r.y;
	F.trk_arx = r.z;
	F.trk_ary = r.w;
	uint fi = F.num_features - F.trk_n;
	if (F.trk_ev != 0u)
	{
		sensors[fi++] = r.x;
		sensors[fi++] = r.y;
	}
	if (F.trk_ar != 0u)
	{
		sensors[fi++] = r.z;
		sensors[fi++] = r.w;
	}
}

// CTRL-101: the float index of row k of a reference table at `base` in buffer 30 (clamped to
// the last row — ref_table.rs RefTable::row).
inline uint trk_row(uint base, uint rows, uint k)
{
	return base + min(k, rows - 1u) * 6u;
}

// CTRL-101: the student's observation at step k from its MEASURED state m = [x, y, z, vx, vy,
// vz] — BIT-IDENTICAL twin of ref_table.rs RefTable::student_obs (one f32 subtraction each; ar
// read `lead` rows ahead). Returns [ev_x, ev_y, ar_x, ar_y]; e_x / e_y through ex / ey.
inline float4 trk_student_obs(device const float *tab, uint base, uint rows, uint lead, uint k, thread const float *m,
															thread float &ex, thread float &ey)
{
	uint rr = trk_row(base, rows, k);
	uint rl = trk_row(base, rows, k + lead);
	ex = tab[rr + 0u] - m[0];
	ey = tab[rr + 1u] - m[1];
	return float4(tab[rr + 2u] - m[3], tab[rr + 3u] - m[4], tab[rl + 4u], tab[rl + 5u]);
}

// CTRL-38: the cascade MPCOF teacher's offset-free observer, f32 twin of
// controller/cascade_dhat.rs CascadeDhat::observe (prime on the first call, seed the
// actuator filter AT the first command, then the plant's lag; d̂ ← clamp(d̂ +
// l·(ω' − c·ua − d̂), ±c·out_limit)). One call per physical step with (the gyro just
// read, the command the plant received last step).
struct CasObs
{
	float lag[4];
	float dhat[3];
	float last_g[3];
	bool primed, seeded, have_g;
};

inline void cas_observe(constant Params &P, thread CasObs &o, thread const float *gyro,
												thread const float *applied)
{
	bool upd = false;
	if (o.primed)
	{
		float a_lag = 4.0f * P.dt / max(P.twin_settling_time_s, 4.0f * P.dt); // ABI 66: the DESIGN lag
		float a_dn = ACT_EXT ? lag_alpha_down(P) : a_lag; // CTRL-86 S1
		float lo = ACT_EXT ? P.pwm_min : 0.0f;            // CTRL-86 S2
		for (uint m = 0u; m < 4u; m++)
		{
			float cmd = clamp(applied[m], lo, 1.0f);
			if (ACT_EXT)
			{
				float a_m = (cmd > o.lag[m]) ? a_lag : a_dn;
				o.lag[m] = o.seeded ? (o.lag[m] + a_m * (cmd - o.lag[m])) : cmd;
			}
			else
				o.lag[m] = o.seeded ? (o.lag[m] + a_lag * (cmd - o.lag[m])) : cmd;
		}
		o.seeded = true;
		upd = o.have_g;
	}
	o.primed = true;
	if (upd)
	{
		float t[4];
		for (uint m = 0u; m < 4u; m++)
			t[m] = P.cas_kt * o.lag[m] * o.lag[m];
		float ua[3] = {t[3] - t[1], t[2] - t[0], (t[0] - t[1] + t[2] - t[3]) * 0.25f};
		for (uint a = 0u; a < 3u; a++)
		{
			float rate_dot = (gyro[a] - o.last_g[a]) / P.dt;
			float residual = rate_dot - P.cas_c[a] * ua[a] - o.dhat[a];
			o.dhat[a] = clamp(o.dhat[a] + P.cas_l_gain * residual, -P.cas_clamp[a], P.cas_clamp[a]);
		}
	}
	for (uint a = 0u; a < 3u; a++)
		o.last_g[a] = gyro[a];
	o.have_g = true;
}

// CTRL-38: this step's cascade-block values, written straight into the TAIL of
// sensors[] (canonical order LAST, rate-I before d̂ — twin of controller.rs
// append_cascade_features) BEFORE derive_features runs; derive_features fills
// [NUM_FEATURES, num_features − n_cas) and never touches the tail. (Appending inside
// derive_features moved the default pipeline's codegen — see FC_CASCADE_OBS.)
// rate-I = the CTBR stage as the LAST tick left it (ctbr_inner_tick runs after the
// decision); the observer ticks once per physical step, holds included.
// ABI 62: one step of the rate-error low-pass — twin of rate_err_lpf.rs lpf_step on the
// scaled error, y + α·(e·inv − y). STRICT FP in this scope (the mahony_update rule): no
// fused mul-add, so it is the IEEE f32 op sequence the CPU and the MCU C perform.
inline float rl_lpf_step(float y, float e, float inv, float alpha)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float x = e * inv;
	return y + alpha * (x - y);
}

// CTRL-155 A2 (ABI 101): sp * (1 / range) as IEEE f32 (correctly rounded reciprocal, then the
// product) — the CPU's CascadeObs::tick. STRICT FP in this scope (fast-math would approximate 1/x).
inline float cas_sp_scaled(float sp, float range)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float inv = 1.0f / range;
	return sp * inv;
}

// ABI 62 (FC_RATE_LOOP_OBS): rate-I emits only its mask's axes, and the rate-error
// block (after rate-I, before d̂ — the residual stays the last slot) steps its one-pole
// low-pass on the error the rate loop's last update used (rl_err, captured before
// ctbr_inner_tick) — rate_err_lpf.rs lpf_step: y + α·(e·(1/range) − y).
inline void cas_step(constant Params &P, thread float *sensors, thread CasObs &o,
										 thread const float *ctbr_st, thread const float *applied,
										 thread const float *rl_err, thread float *rl_lpf, thread const float *sp_acc)
{
	uint fi = trk_tail(P.num_features, P.trk_n) - 2u * P.abp_on - 4u * P.cas_sp_prev
						- (RLO ? (P.cas_rate_i * popcount(P.cas_rate_i_mask) + popcount(P.cas_rerr_mask) + 3u * (P.cas_dhat + P.cas_resid))
									 : 3u * (P.cas_rate_i + P.cas_dhat + P.cas_resid));
	// CTRL-155 A2 (ABI 101): a5 — the CTBR accumulator (the previous decision's setpoint) per bank
	// over the bank range, the twin of CascadeObs::tick's sp[m] * (1 / range[m]) (f32 reciprocal
	// then product, as the CPU computes it).
	if (P.cas_sp_prev != 0u)
		for (uint m = 0u; m < 4u; m++)
			sensors[fi++] = cas_sp_scaled(sp_acc[m], P.ctbr_range[m]);
	float ri[3] = {0.0f, 0.0f, 0.0f};
	if (P.cas_rate_i != 0u || P.cas_resid != 0u)
	{
		for (uint a = 0u; a < 3u; a++)
		{
			float lim = P.pidfw_rate[a * 4u + 3u];
			ri[a] = (lim > 0.0f) ? (ctbr_st[3u + a] / lim) : ctbr_st[3u + a];
		}
	}
	if (P.cas_rate_i != 0u)
		for (uint a = 0u; a < 3u; a++)
			if (!RLO || ((P.cas_rate_i_mask >> a) & 1u) != 0u)
				sensors[fi++] = ri[a];
	if (RLO && P.cas_rerr_mask != 0u)
		for (uint a = 0u; a < 3u; a++)
		{
			rl_lpf[a] = rl_lpf_step(rl_lpf[a], rl_err[a], P.cas_rerr_inv[a], P.cas_rerr_alpha);
			if (((P.cas_rerr_mask >> a) & 1u) != 0u)
				sensors[fi++] = rl_lpf[a];
		}
	if (P.cas_dhat != 0u || P.cas_resid != 0u)
		cas_observe(P, o, sensors, applied);
	if (P.cas_dhat != 0u)
		for (uint a = 0u; a < 3u; a++)
			sensors[fi++] = o.dhat[a];
	// CTRL-48 a3, the CPU's CasResidual::of on the same (f32) values.
	if (P.cas_resid != 0u)
		for (uint a = 0u; a < 3u; a++)
			sensors[fi++] = o.dhat[a] * P.cas_resid_inv_a[a] + P.cas_resid_w[a] * ri[a];
}

// CTRL-46: the bias predictor's per-episode state (att_bias_pred.rs AttBiasPredictor).
struct AbpState
{
	float eps[2];
	float j[2];
	float v_prev[2];
	bool have_prev;
};

// CTRL-46: one physical step of the bias predictor — twin of AttBiasPredictor::step
// (same f32 expressions, same order) — written into the sensors' LAST two slots.
inline void abp_step(constant Params &P, thread float *sensors, thread AbpState &s, float vx, float vy, float4 mq)
{
	float ux = 0.0f, uy = 0.0f;
	if (s.have_prev)
	{
		ux = (vx - s.v_prev[0]) / 9.81f;
		uy = (vy - s.v_prev[1]) / 9.81f;
	}
	s.v_prev[0] = vx;
	s.v_prev[1] = vy;
	s.have_prev = true;
	float w = mq.x, x = mq.y, y = mq.z, z = mq.w;
	float r00 = 1.0f - 2.0f * (y * y + z * z);
	float r01 = 2.0f * (x * y - w * z);
	float r10 = 2.0f * (x * y + w * z);
	float r11 = 1.0f - 2.0f * (x * x + z * z);
	float d[2] = {r00 * ux + r10 * uy, r01 * ux + r11 * uy};
	for (uint a = 0u; a < 2u; a++)
	{
		float innov = d[a] - P.dt * s.eps[a];
		s.eps[a] += P.est_kp * innov + P.dt * s.j[a];
		s.j[a] += P.est_ki * innov;
	}
	uint te = trk_tail(P.num_features, P.trk_n);
	sensors[te - 2u] = s.eps[1];
	sensors[te - 1u] = -s.eps[0];
}

// =============================================================================
// forward_state — shared per-step forward THROUGH the state layer. Given base
// sensors[0..NUM_FEATURES) prefilled by the caller (sim-derived in scoring,
// RECORDED gyro/accel/target in training), it: (1) appends the enabled H2 derived
// features via derive_features (single source), (2) pushes the frame into the
// K-window ring, (3) forwards the state layer over frozen cells → new_state[].
// Updates the recurrent per-step state (ring/filled, integ[], yaw_heading) in
// place. The OUTPUT-layer address is computed per-neuron by out_neuron_addr()
// below (so neither kernel has to materialize all num_out addresses). One source
// for both kernels = the train forward cannot drift from the score forward (the
// drift class behind the torque bug). Action-repeat kernels call this ONLY at
// decision steps (hold steps call derive_features alone).
// =============================================================================
inline void forward_state(
		thread float *sensors, // [num_features]; [0..NUM_FEATURES) prefilled by caller
		thread const FwdParams &P,
		thread float *ring, thread uint &filled, thread uint &pushes,
		thread float *integ, thread float &yaw_heading,
		thread const float *pwm_feat,		 // obs_pwm feature source (accumulator − bank anchor)
		thread const float *pwm_applied, // DOB Fix A: plant-received pwm for the d̂ model term
		thread float *dhat, thread float *dhat_last_gyro, thread bool &dhat_have_last,
		thread const uchar *prev_state,
		device const int *state_conns, ulong conn_state_g,
		device const ulong *state_keys, device const uchar *state_vals,
		device const uint *state_off, device const uint *state_cnt, uint g_state_base,
		device const float *thresholds,
		thread uchar *new_state) // OUT [n_state]
{
	// (1) H2 derived features + physical-time accumulator tick (single source).
	derive_features(sensors, P, integ, yaw_heading, pwm_feat, pwm_applied, dhat, dhat_last_gyro, dhat_have_last);

	// (2) push current frame into the ring, honouring the FRAME STRIDE — the
	// bit-for-bit twin of controller.rs step() (15/08/2026). The newest slot
	// ALWAYS carries the current frame (sample-and-hold, so reactivity is never
	// traded away); the ring only SHIFTS on a stride tick. `pushes` counts
	// forward_state CALLS, not physical steps, so action_repeat cannot desync
	// CPU and GPU. stride<=1 ⇒ shift every push = the legacy window.
	uint nf = P.num_features;
	bool shift = (filled == 0u) || (P.frame_stride <= 1u) || (pushes % P.frame_stride == 0u);
	pushes += 1u;
	if (shift)
	{
		if (filled == P.window)
		{
			for (uint s = 1u; s < P.window; s++)
				for (uint f = 0u; f < nf; f++)
					ring[(s - 1u) * nf + f] = ring[s * nf + f];
			filled = P.window - 1u;
		}
		for (uint f = 0u; f < nf; f++)
			ring[filled * nf + f] = sensors[f];
		filled += 1u;
	}
	else
	{
		// Overwrite the NEWEST slot in place: t-0 stays exact between ticks.
		for (uint f = 0u; f < nf; f++)
			ring[(filled - 1u) * nf + f] = sensors[f];
	}
	uint pad = P.window - filled; // leading zero-padded window slots

	// (3) state layer forward (address per neuron via on-the-fly bits; frozen cells)
	for (uint n = 0u; n < P.n_state; n++)
	{
		WnnAddr acc = wnn_addr_begin(P.sbpn);
		uint cbase = (uint)(conn_state_g) + n * P.sbpn;
		for (uint i = 0u; i < P.sbpn; i++)
		{
			int c = state_conns[cbase + i];
			if (c < 0)
			{
				// WNN-11 pad: a 0 bit (leading zero), the CPU address_over convention. As
				// (uint) it failed the sensor test and read prev_state out of bounds.
				wnn_addr_push(acc, i, false);
				continue;
			}
			bool bit = false;
			uint cu = (uint)c;
			if (cu < P.sensor_total)
			{
				uint slot = cu / P.frame_bits;
				uint within = cu % P.frame_bits;
				uint feat = within / P.bpf;
				uint b = within % P.bpf;
				if (slot >= pad)
				{
					uint hist = slot - pad;
					bit = ring[hist * P.num_features + feat] >= thresholds[feat * P.bpf + b];
				}
			}
			else
			{
				// 1-bit MSB-only recurrence: prefix_factor=1 since the 08/06/2026
				// migration (genome.py + EVERY CPU path use one bit per state neuron,
				// the QSR MSB). cu-sensor_total is the DIRECT state-neuron index. The
				// old idx>>1/idx&1 (2-bit) was a legacy-convention bug that silently
				// misread recurrent connections on GPU scoring (masked in parity by
				// untrained EMPTY cells); surfaced by the train parity test 2026-06-20.
				uint nn = cu - P.sensor_total;
				uchar v = prev_state[nn];
				bit = wnn_fire_bit((uint)v, P.memory_mode);
			}
			wnn_addr_push(acc, i, bit);
		}
		ulong addr = wnn_addr_finish(acc);
		uint gn = g_state_base + n;
		new_state[n] = (uchar)bsearch_cell(state_keys, state_vals,
																			 state_off[gn], state_cnt[gn], addr);
	}
}

// Output-layer (Mealy) address for ONE output neuron n — current frame (sensors)
// + new_state bits. Shared by score (read+decode) and train (nudge); MSB-first.
inline ulong out_neuron_addr(
		uint n, thread const float *sensors, thread const uchar *new_state,
		thread const float *ring, uint filled, // ARM D: the K-frame ring + fill level
		device const int *output_conns, ulong conn_out_g, device const float *thresholds,
		thread const FwdParams &P)
{
	WnnAddr acc = wnn_addr_begin(P.obpn);
	uint cbase = (uint)(conn_out_g) + n * P.obpn;
	for (uint i = 0u; i < P.obpn; i++)
	{
		int c = output_conns[cbase + i];
		if (c < 0)
		{
			// WNN-11 pad: a 0 bit (leading zero), the CPU address_over convention, in BOTH
			// branches. As (uint) it fell into the fire-bit branch and read new_state out of bounds.
			wnn_addr_push(acc, i, false);
			continue;
		}
		bool bit = false;
		uint cu = (uint)c;
		if (P.out_full_window != 0u)
		{
			// ARM D: indices span the FULL window [oldest..newest], the exact
			// slot layout forward_state reads for the state layer. sn=0 is
			// enforced at construction, so indices >= sensor_total cannot occur.
			if (cu < P.sensor_total)
			{
				uint slot = cu / P.frame_bits;
				uint within = cu % P.frame_bits;
				uint feat = within / P.bpf, b = within % P.bpf;
				uint pad = P.window - filled;
				if (slot >= pad)
				{
					bit = ring[(slot - pad) * P.num_features + feat] >= thresholds[feat * P.bpf + b];
				}
			}
			wnn_addr_push(acc, i, bit);
			continue;
		}
		if (cu < P.frame_bits)
		{
			uint feat = cu / P.bpf, b = cu % P.bpf;
			bit = sensors[feat] >= thresholds[feat * P.bpf + b];
		}
		else
		{
			// 1-bit fire-bit (see forward_state): direct new_state-neuron index.
			uint nn = cu - P.frame_bits;
			uchar v = new_state[nn];
			bit = wnn_fire_bit((uint)v, P.memory_mode);
		}
		wnn_addr_push(acc, i, bit);
	}
	return wnn_addr_finish(acc);
}

kernel void controller_rollout(
		device const int *state_conns [[buffer(0)]],
		device const int *output_conns [[buffer(1)]],
		device const ulong *state_keys [[buffer(2)]],
		device const uchar *state_vals [[buffer(3)]],
		device const uint *state_off [[buffer(4)]],
		device const uint *state_cnt [[buffer(5)]],
		device const ulong *out_keys [[buffer(6)]],
		device const uchar *out_vals [[buffer(7)]],
		device const uint *out_off [[buffer(8)]],
		device const uint *out_cnt [[buffer(9)]],
		device const float *thresholds [[buffer(10)]],
		device const float *q0 [[buffer(11)]],
		device const float *omega0 [[buffer(12)]],
		constant Params &P [[buffer(13)]],
		device float *out_reward [[buffer(14)]],
		device float *out_sumerr [[buffer(15)]],
		device uint *out_steps [[buffer(16)]],
		device uint *out_diverged [[buffer(17)]],
		device float *out_jerk [[buffer(18)]],
		device float *out_mono [[buffer(19)]],
		device float *out_steady [[buffer(20)]],
		// Transient-speed metrics (how FAST it corrects) — see run_episode parity.
		device float *out_rise [[buffer(21)]],		 // rise time (s): |err| → 10% of initial
		device float *out_settleab [[buffer(22)]], // settle time (s), absolute ±2° band
		device float *out_settlere [[buffer(23)]], // settle time (s), relative ±5%-of-initial band
		device float *out_itae [[buffer(24)]],		 // Σ t·|err|·dt (time-weighted; primary)
		device float *out_iae [[buffer(25)]],			 // Σ |err|·dt
		device float *out_ise [[buffer(26)]],			 // Σ err²·dt
		// Overactuated Phase 1: rotor table, read ONLY when USE_GEOMETRY (the
		// specialized pipeline dead-strips it otherwise → binding stays optional).
		device const RotorGpu *rotors [[buffer(27)]],
		// Overactuated Phase 2: allocator-LQR baseline blob (optimal.rs
		// to_gpu_blob), read ONLY when P.alloc_baseline (host binds a 1-float pad
		// otherwise — runtime flag, not a function constant).
		device const float *alloc_tab [[buffer(28)]],
		// Allocation-effort metric (Phase 3, Luiz 12/07): per-episode mean over
		// steps of Σ_m pwm_m² — the thrust-effort proxy the Σu² fitness term
		// ranks (misallocation costs EFFORT, not attitude error, on the
		// attitude-only sim; min-norm pinv is the optimum reference).
		device float *out_effort [[buffer(29)]],
		// SCOPE C STAGE 1 (13/08/2026): per-episode vertical ICs and plant draw,
		// INTERLEAVED 4 floats per episode — [z0, vz0, mass, collective_frac] — the
		// GPU twin of training.sample_vertical_ics_flat. One buffer, not four:
		// Metal caps this target at buffer index 30, which is exactly the last free
		// slot. Read ONLY when P.translation_on; the host binds a 4-float pad
		// otherwise (runtime flag, same idiom as alloc_tab).
		device const float *ep_vert [[buffer(30)]],
		uint2 tid [[thread_position_in_grid]])
{
	uint g = tid.x, e = tid.y;
	if (g >= P.num_genomes || e >= P.num_episodes)
		return;

	float4 q = q_norm(float4(q0[e * 4 + 0], q0[e * 4 + 1], q0[e * 4 + 2], q0[e * 4 + 3]));
	float3 omega = float3(omega0[e * 3 + 0], omega0[e * 3 + 1], omega0[e * 3 + 2]);
	float4 tgt = q_norm(float4(1.0f, 0.0f, 0.0f, 0.0f)); // target RPY=0 → identity

	uchar prev_state[MAX_STATE_NEURONS];
	for (uint n = 0u; n < P.n_state; n++)
		prev_state[n] = 0u; // reset()

	// K-window ring of observation frames (oldest-first in [0,filled)); stride =
	// P.num_features (≤ MAX_FEATURES). Holds base sensors + enabled H2 extras.
	float ring[MAX_RING_FLOATS];
	uint filled = 0u;
	uint pushes = 0u; // frame-stride tick source (twin of controller.rs frame_pushes)
	// H2 per-thread (per-episode) state: leaky-integral accumulators + gyro-z
	// dead-reckoned yaw heading. Zeroed at thread start = reset() at episode start.
	float integ[MAX_INTEGRALS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	// Yaw-anchored ⇒ seed heading to the episode's true initial yaw from q0 (in-shader,
	// GPU-derived, mirrors controller.rs yaw_from_quat). Else legacy 0.0 (dead-reckon).
	// CTRL-175: from the VERBATIM q0, as the CPU hosts seed WnnController::reset(yaw(init_q)) (the renormalised q until
	// ABI 115, an ulp off on some episodes).
	float4 q_raw = float4(q0[e * 4 + 0], q0[e * 4 + 1], q0[e * 4 + 2], q0[e * 4 + 3]);
	// CTRL-219: the episode's ordinary day, after its other records; every controller starts from the MEASURED attitude.
	uint day_v = (P.dist_ep_offset + e) * ((EP_LAG ? 7u : 6u) + (EP_JIT ? 2u : 0u) + (DAY ? DAY_FLOATS : 0u)) + (EP_LAG ? 7u : 6u) + (EP_JIT ? 2u : 0u);
	device const float *day_r = ep_vert + (DAY ? day_v : 0u);
	DayState day_s; // dead-stripped unless DAY
	if (DAY)
	{
		q_raw = float4(day_r[32], day_r[33], day_r[34], day_r[35]);
		day_start(day_r, day_s);
	}
	float yaw_heading = (P.obs_yaw_err != 0u || P.obs_yaw_err_i != 0u) ? yaw_from_quat(q_raw) : 0.0f;

	// L1 d̂ observer — per-episode state, zeroed exactly like integ[] (controller.rs reset()).
	float dhat[3] = {0.0f, 0.0f, 0.0f};
	float dhat_last_gyro[3] = {0.0f, 0.0f, 0.0f};
	bool dhat_have_last = false;

	uint g_state_base = g * P.n_state;
	uint g_out_base = g * (P.num_motors * P.levels);
	ulong conn_state_g = (ulong)g * (ulong)P.n_state * (ulong)P.sbpn;
	ulong conn_out_g = (ulong)g * (ulong)(P.num_motors * P.levels) * (ulong)P.obpn;

	float cum_reward = 0.0f, sum_err = 0.0f;
	uint steps = 0u, diverged = 0u;
	// Steady-state window (I-pressure metric): mean attitude error over the LAST
	// 20% of FULL steps. Isolates the residual offset from the transient so the
	// GA can rank an integrator's benefit (mirrors run_episode tail accumulation).
	uint tail_start = (uint)ceil((float)P.steps * 0.80f);
	float tail_sum_err = 0.0f;
	uint tail_cnt = 0u;
	// ABI 60: the MID window mid_start <= t < tail_start (cpu_score::mid_window_start twin:
	// ceil(0.15·steps) in exact integer arithmetic) — the `mid` scorer row.
	uint mid_start = (3u * P.steps + 19u) / 20u;
	float mid_sum_err = 0.0f;
	uint mid_cnt = 0u;
	// Jerk: mean over steps of |Δpwm| (matches run_episode mean_pwm_jerk = mean
	// of sqrt(Σ_m (Δpwm_m)²)). Mono: thermometer-monotonicity violations on the
	// LAST emitted output thermometer (matches get_last_output_cells semantics).
	float prev_pwm[MAX_ROTORS];
	bool has_prev = false;
	float sum_jerk = 0.0f;
	uint jerk_count = 0u;
	float sum_effort = 0.0f;
	float sum_alterr = 0.0f; // stage 1+2: Σ |altitude error| (m)
	float sum_dx = 0.0f, sum_dy = 0.0f; // ABI 32: Σ |x|, Σ |y| (m)
	// ABI 51: the hold-window position column — Σ over t >= tail_start of the 3-D
	// position error and of |dz| (cpu_score.rs twin).
	float tail_pos = 0.0f, tail_dz = 0.0f;
	float sum_poserr = 0.0f; // stage 1+2: Σ 3D position error (m)   // Σ_t Σ_m pwm² (allocation-effort proxy)
	float mono_last = 0.0f;
	// Transient-speed tracking (mirrors run_episode). initial_err/band_rel set on
	// t==0's post-step err; sentinels default to FULL intended duration so a
	// "never rose / never settled" episode scores worst-case.
	float full_dur = (float)P.steps * P.dt;
	float init_err = -1.0f; // <0 ⇒ not yet captured
	float band_rel = 0.0f;
	const float band_abs = 0.0349065850f; // radians(2.0)
	float rise_s = full_dur;
	bool rise_done = false;
	float last_exc_abs = 0.0f, last_exc_rel = 0.0f;
	float itae = 0.0f, iae = 0.0f, ise = 0.0f;
	// Delta-control accumulator (persists across steps). Neutral = hover 0.5 per motor,
	// OR (decouple) T(bank0)→0.5, torque banks→0. Mirrors WnnController.pwm init/reset.
	// Init ALL MAX_ROTORS slots (compile-time count, unrolled): slots 4..7 ARE
	// read when an N>4 geometry is active (delta accumulate + hold re-emit) —
	// the old `< 4u` bound left them uninitialized there. Quad values unchanged.
	float pwm_acc[MAX_ROTORS];
	for (uint m = 0u; m < MAX_ROTORS; m++)
		pwm_acc[m] = (P.decouple_outputs != 0u && m >= 1u) ? 0.0f : 0.5f;
	// Action-repeat: the motor PWM emitted at the last DECISION step, returned
	// verbatim on hold steps. Hover-init like pwm_acc (never read before t=0's
	// decision). Mirrors WnnController.last_pwm.
	float last_pwm[MAX_ROTORS];
	for (uint m = 0u; m < MAX_ROTORS; m++)
		last_pwm[m] = (P.decouple_outputs != 0u && m >= 1u) ? 0.0f : 0.5f;
	// DOB Fix A (12/08/2026): the pwm the PLANT received last step — dhat trim
	// included. The d̂ observer's model term reads this, never the pre-trim
	// accumulator. Hover-init (never read before the first update —
	// dhat_have_last=false skips t=0). Mirrors WnnController.pwm_applied;
	// updated with the final COMMAND just before the motor-lag filter (ABI 34).
	float pwm_applied[MAX_ROTORS];
	for (uint m = 0u; m < MAX_ROTORS; m++)
		pwm_applied[m] = (P.decouple_outputs != 0u && m >= 1u) ? 0.0f : 0.5f;
	// Motor-lag filter state u' (Molchanov eq. 7), episode-scoped like gust/bias.
	// Seeded on the first step from the command itself (the vehicle is already
	// flying at that throttle), mirroring AttitudeSim::apply_motor_lag.
	float motor_filt[MAX_ROTORS];
	bool motor_filt_init = false;
	// ABI 35: the d̂ observer's twin of that filter (WnnController.dhat_ua). Under
	// motor lag the observer's model term reads the LAGGED actuator, not the
	// command: fed the same commands, seeded at the first one, advanced once per
	// physical step with the plant's own coefficient — controller.rs
	// dhat_actuator(). Lag off ⇒ never written, the observer reads pwm_applied
	// (bit-identical to ABI 34).
	float dhat_ua[MAX_ROTORS];
	for (uint m = 0u; m < MAX_ROTORS; m++)
		dhat_ua[m] = 0.0f;
	bool dhat_ua_seeded = false;
	bool dhat_lag_obs = (P.dhat_on != 0u) && (P.twin_settling_time_s > 0.0f); // ABI 66: design lag
	// ABI 36: the twin is the student's ACTUATOR estimate, not only d̂'s — it
	// advances whenever the lag is on, and under lag the obs_pwm feature reports
	// it (delivered u_a − anchor; controller.rs act_twin_next/delivered_feature).
	bool act_twin_on = (P.twin_settling_time_s > 0.0f);
	thread const float *dhat_u_src = dhat_lag_obs ? (thread const float *)dhat_ua : (thread const float *)pwm_applied;
	for (uint m = 0u; m < MAX_ROTORS; m++)
		motor_filt[m] = 0.0f;
	// SCOPE C STAGE 1: vertical state, episode-scoped like the lag filter.
	// Initial (z, vz) ride in with the episode's ICs (init_z/init_vz buffers);
	// zero when translation is off, so the fields cost one load and nothing else.
	// ep_vert is bound WHOLE (every episode of the call) while q0/omega0 arrive
	// sliced per chunk, so it is indexed by the GLOBAL episode (chunk offset + e).
	// Indexing it by the chunk-local e (until 09/11/2026) replayed episodes
	// 0..chunk-1's z/vz/mass/collective/x/y in every later chunk — the GPU scored
	// only `chunk` (25) distinct translational draws, the CPU scorer all of them.
	uint ep_v = (P.dist_ep_offset + e) * ((EP_LAG ? 7u : 6u) + (EP_JIT ? 2u : 0u) + (DAY ? DAY_FLOATS : 0u)); // CTRL-87 +1, CTRL-89 +2, CTRL-219
	// CTRL-87 (ABI 68): this episode's PLANT lag — the host-drawn T_e of a training-spread
	// search pool (EP_LAG is only ever set with translation), else the fixed settling time.
	float plant_settling_s = EP_LAG ? ep_vert[ep_v + 6u] : P.motor_settling_time_s;
	// CTRL-89 (ABI 70): this episode's plant inertia scale s_e (applied in the RK4 below) and
	// command delay n_e, plus the delay ring
	// (episode-scoped, seeded with the first command — AttitudeSim::delay_command).
	uint jit_v = ep_v + (EP_LAG ? 7u : 6u);
	float ep_iscale = EP_JIT ? ep_vert[jit_v + 0u] : 1.0f;
	uint lat_n = EP_JIT ? min((uint)ep_vert[jit_v + 1u], MAX_LAT_STEPS) : 0u;
	float lat_ring[MAX_LAT_STEPS * 4u];
	uint lat_pos = 0u;
	bool lat_init = false;
	float zpos = (P.translation_on != 0u) ? ep_vert[ep_v + 0u] : 0.0f;
	float vz = (P.translation_on != 0u) ? ep_vert[ep_v + 1u] : 0.0f;
	// STAGE 2 horizontal state (slots 4/5; zeros on a stage-1 dispatch).
	float xpos = (P.translation_on != 0u) ? ep_vert[ep_v + 4u] : 0.0f;
	float ypos = (P.translation_on != 0u) ? ep_vert[ep_v + 5u] : 0.0f;
	float vxh = 0.0f, vyh = 0.0f;
	// ABI 32: the specific force the LAST step produced (body frame) — what the
	// accelerometer reads under imu_specific_force. Hover (0,0,g) at reset, twin
	// of AttitudeSim::spec_force_body.
	float3 sf_body = float3(0.0f, 0.0f, P.gravity);
	// ABI 32: the WNN's Mahony attitude estimator, warm-started from the
	// episode's initial attitude (the rivals' converged-filter assumption).
	// VERBATIM q0, as MahonyF32::reset takes it (CTRL-175: this read the plant's RENORMALISED q until ABI 115, an ulp
	// off on some episodes; a thermometer hides that, an MLP head flies it).
	float4 mq = q_raw;
	float mint[3] = {0.0f, 0.0f, 0.0f};
	// Per-episode PLANT draw (never a feature) and commanded collective.
	float ep_mass_kg = (P.translation_on != 0u) ? ep_vert[ep_v + 2u] : P.mass;
	float ep_coll_frac = (P.translation_on != 0u) ? ep_vert[ep_v + 3u] : 0.0f;
	// STAGE 1: the operating point the delta accumulator rides on, in absolute
	// pwm — hover for THIS episode's mass, scaled by the commanded fraction.
	// 0.5 when translation is off ⇒ the legacy neutral, bit-identical.
	float coll_anchor = 0.5f;
	if (P.translation_on != 0u)
	{
		float hov = sqrt(ep_mass_kg * P.gravity / (4.0f * P.k_thrust));
		coll_anchor = clamp(hov * (1.0f + ep_coll_frac), 0.0f, 1.0f);
		// Re-seed the accumulators at the anchor (they were initialized to the
		// legacy 0.5 above, before the anchor was known) — twin of
		// WnnController::set_collective_anchor, which reset() then preserves.
		for (uint m = 0u; m < MAX_ROTORS; m++)
		{
			if (P.decouple_outputs != 0u && m >= 1u)
				continue;
			pwm_acc[m] = coll_anchor;
			last_pwm[m] = coll_anchor;
			pwm_applied[m] = coll_anchor;
		}
	}
	// ABI 38 CTBR: the bank accumulators are DEVIATIONS (0 = zero rate, the
	// anchor's collective) — WnnController::enable_ctbr / reset. The inner rate
	// stage has its own per-episode state (pidfw_* slot layout) and the HELD
	// setpoint of the last decision; the collective transport is the D0 rule
	// (CtbrInner::set_anchor): anchor − inner hover under translation, else 0.
	float ctbr_st[PIDFW_STATE];
	for (uint _i = 0u; _i < (uint)PIDFW_STATE; _i++)
		ctbr_st[_i] = 0.0f;
	float ctbr_held[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	float ctbr_transport = 0.0f;
	if (P.ctbr_on != 0u)
	{
		for (uint m = 0u; m < MAX_ROTORS; m++)
			pwm_acc[m] = 0.0f;
		if (P.translation_on != 0u)
			ctbr_transport = coll_anchor - P.ctbr_hover_pwm;
	}

	// W2 disturbances: per-thread (this thread owns ONE episode rollout, so the
	// OU gust + gyro-bias state is episode-scoped, zeroed here = sim.reset()).
	// Per-episode seed via the channel-15 derivation on the GLOBAL episode
	// index (dist_ep_offset + e), so chunked dispatches draw identical noise.
	bool dist_on = (P.dist_enabled != 0u);
	uint ep_seed = dist_on
										 ? dist_hash(P.dist_seed, P.dist_ep_offset + e, 0u, DIST_CH_EP_SEED, 0u)
										 : 0u;
	// QSR/PLN decode coin seed — ALWAYS derived (independent of dist_on): the exact
	// twin of CPU disturbance_episode_seed(dist_seed, ep). P.dist_seed is the pre-
	// folded (dist_seed32) base seed; hashing it on the GLOBAL episode index via
	// channel 15 gives the per-episode coin seed used DIRECTLY as the counter-hash
	// seed for the per-timestep decode coin (channel DIST_CH_MEM_COIN) below.
	uint coin_seed = dist_hash(P.dist_seed, P.dist_ep_offset + e, 0u, DIST_CH_EP_SEED, 0u);
	// CTRL-175: the episode's own record — its seed (the call it came from), D1 bias and wear.
	device const float *xp_n = ep_vert + (XP ? P.xp_off : 0u);
	device const float *xp_e = xp_n + (XP ? (XP_NOMINAL + (P.dist_ep_offset + e) * XP_STRIDE) : 0u);
	device const float *xp_p = xp_e + (XP ? 8u : 0u);
	float3 d_tau = float3(P.dist_tau_bias0, P.dist_tau_bias1, P.dist_tau_bias2);
	float d_asym[4] = {P.dist_motor_asym0, P.dist_motor_asym1, P.dist_motor_asym2, P.dist_motor_asym3};
	CfState cf_s;
	CfRate cf_c;
	float cf_ring[MAX_LAT_STEPS * 4u]; // arm B: the held setpoint behind the control latency
	float xp_alt_s = 0.0f;
	uint xp_alt_n = 0u;
	if (XP)
	{
		coin_seed = as_type<uint>(xp_e[0]);
		ep_seed = dist_on ? coin_seed : 0u;
		d_tau = float3(xp_e[1], xp_e[2], xp_e[3]);
		for (uint m = 0u; m < 4u; m++)
			d_asym[m] = xp_e[4u + m];
	}
	if (XP_HOME) // the plant's own mass (H2: rescaled); the anchor above rode the call's draw
		ep_mass_kg = xp_p[0];
	if (XP_CF)
	{
		cf_s.q[0] = q.y;
		cf_s.q[1] = q.z;
		cf_s.q[2] = q.w;
		cf_s.q[3] = q.x;
		float p0_[3] = {xpos, ypos, zpos + xp_n[CFN_Z_OFF]};
		float v0_[3] = {vxh, vyh, vz};
		for (uint a = 0u; a < 3u; a++)
		{
			cf_s.w[a] = omega[a];
			cf_s.p[a] = p0_[a];
			cf_s.v[a] = v0_[a];
			cf_s.sf[a] = sf_body[a];
			cf_c.prev_sp[a] = 0.0f;
			cf_c.prev_w[a] = 0.0f;
			cf_c.integ[a] = 0.0f;
		}
		for (uint m = 0u; m < 4u; m++)
		{
			cf_s.r[m] = 0.0f;
			cf_c.held[m] = 0.0f;
		}
		cf_c.age = 0u;
		cf_s.seeded = false;
		zpos = cf_s.p[2] - xp_n[CFN_Z_OFF]; // CfPlant::truth: step 0 reads the lifted z back too
	}
	// CTRL-100: this episode's position sensor, keyed on the same per-episode seed the CPU
	// scorers and the rivals arm it with (disturbance_episode_seed(dist_seed, e)).
	PsState ps_s;
	float ps_ring[PS_RING * 6u]; // dead-stripped unless PSENS
	if (PSENS)
		ps_init(P, ps_s, coin_seed);
	float gust[3] = {0.0f, 0.0f, 0.0f};
	float gyro_bias[3] = {0.0f, 0.0f, 0.0f};
	// W2.4 D5/D6 observation-channel state — bit-twin of AttitudeSim's
	// frozen_until_step / imu_cache / imu_ring (controller.rs read_imu +
	// advance_imu_state). The kernel keeps the SAME per-thread stateful ring
	// (8×6 floats in thread memory is cheap) instead of recomputing delayed
	// readings — bit-equal to the CPU by construction (one read per step).
	uint dist_delay = min(P.dist_obs_delay_steps, DIST_IMU_RING);
	float imu_ring[DIST_IMU_RING * 6u];
	uint frozen_until = 0u;
	bool imu_cache_valid = false;
	float imu_cache[6];
	// W2.4 D7: per-episode torque scale, drawn ONCE at episode start from the
	// per-episode seed at step 0 (twin of set_disturbance → torque_scales_for:
	// uniform in [1-j, 1+j], channel 6, axes 0..2). jitter==0 ⇒ no multiply.
	float tscale[3] = {1.0f, 1.0f, 1.0f};
	if (dist_on && P.dist_torque_scale_jitter != 0.0f)
	{
		float j = P.dist_torque_scale_jitter;
		for (uint a3 = 0u; a3 < 3u; a3++)
		{
			float u = dist_uniform(ep_seed, 0u, a3, DIST_CH_TORQUE_SCALE, 0u);
			tscale[a3] = 1.0f - j + 2.0f * j * u;
		}
	}
	// E5 residual hybrid: per-episode PID integral state (roll,pitch,yaw), zeroed
	// here = AttitudePidRs::reset() at episode start. Unused when residual disabled.
	float pid_i[PIDFW_STATE];
	for (uint _i = 0u; _i < (uint)PIDFW_STATE; _i++)
		pid_i[_i] = 0.0f;

	// Forward-only param view for the shared forward_state / out_neuron_addr.
	FwdParams F = {P.num_features, P.window, P.n_state, P.sbpn, P.obpn, P.bpf,
								 P.frame_bits, P.sensor_total, P.num_motors,
								 P.obs_tilt_p, P.obs_tilt_i, P.obs_peraxis_p, P.obs_peraxis_i, P.obs_peraxis_yaw, P.obs_pwm,
								 P.obs_yaw_err, P.obs_yaw_err_i,
								 P.dhat_on, P.dhat_b[0], P.dhat_b[1], P.dhat_b[2], P.dhat_l_gain,
								 // stage 1: flags, then the per-step vertical obs (updated in-loop)
								 P.obs_collective_cmd, P.obs_alt_err, P.obs_vz,
								 0.0f, 0.0f, 0.0f,
								 // stage 2: flags, then the per-step horizontal obs (in-loop)
								 P.obs_pos_err_xy, P.obs_vel_xy,
								 0.0f, 0.0f, 0.0f, 0.0f,
								 P.out_full_window, P.frame_stride,
								 P.integral_leak, P.integral_scale, P.target0, P.target1, P.target2, P.dt,
								 P.memory_mode, P.output_decode};
	F.yaw_integral_leak = P.yaw_integral_leak; // ARM 3
	// CTRL-131/132 (ABI 86): the extra tail rows' parameters (FC_XTAIL only).
	if (XT)
	{
		F.xt_n = P.xt_n;
		F.xt_posi = P.xt_posi;
		F.xt_leak = P.xt_leak;
		F.xt_gain = P.xt_gain;
		F.xt_twin_n = P.xt_twin_n;
		for (uint j = 0u; j < 16u; j++) // ABI 101: xt_src[16]
			F.xt_src[j] = P.xt_src[j];
		F.xt_fz = P.xt_fz; // CTRL-144 B (ABI 88)
		F.xt_fz_bxy = P.tre_bxy;
		F.xt_fz_omega = P.tre_omega;
		F.xt_fz_zeta = P.tre_zeta;
	}
	if (YTP) // L2y' (ABI 52): the cascade residual's last slot is cresid_z
	{
		F.ytp_kappa = P.ytp_kappa;
		F.ytp_cres = trk_tail(P.num_features, P.trk_n) - 2u * P.abp_on - 1u;
	}
	if (YLEAD) // ABI 64 (CTRL-80): τ of the yaw LEAD input
		F.ylead_tau = P.ylead_tau;
	// CTRL-101 (ABI 78): the tracking rows, and this episode's reference table in buffer 30
	// (one shared table, or one per GLOBAL episode) + its per-episode sink accumulators.
	uint trk_base = 0u;
	float trk_s[TRK_SINK] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f};
	bool trk_alive = true;
	// CTRL-146: this (genome, episode)'s mission trace — 3 floats per step after the effort
	// block (8) and the tracking sinks (TRK_SINK) of every thread; read only under MIS.
	uint mis_base = MIS ? (P.num_genomes * P.num_episodes * (8u + TRK_SINK) + (g * P.num_episodes + e) * P.steps * 3u) : 0u;
	// CTRL-147: this (genome, episode)'s SimpleFlight return slots, after the effort block, the
	// tracking sinks and the mission traces of every thread; read only under SF.
	uint sf_n_all = P.num_genomes * P.num_episodes;
	uint sf_base = SF ? (sf_n_all * 8u + (TRK ? sf_n_all * TRK_SINK : 0u) + (MIS ? sf_n_all * P.steps * 3u : 0u)
	                     + (g * P.num_episodes + e) * 2u)
	                  : 0u;
	// CTRL-151: this (genome, episode)'s wobble region — WOB_FLOATS (2) per steady-window step, after
	// every thread's effort block, tracking sinks, mission traces and SimpleFlight slots.
	uint wob_len = P.steps - tail_start;
	uint wob_base = WOB ? (sf_n_all * 8u + (TRK ? sf_n_all * TRK_SINK : 0u) + (MIS ? sf_n_all * P.steps * 3u : 0u)
	                       + (SF ? sf_n_all * 2u : 0u) + (g * P.num_episodes + e) * wob_len * 2u)
	                    : 0u;
	// CTRL-173: this (genome, episode)'s trajectory trace (host refuses TRJ with MIS / SF / WOB).
	uint trj_base = TRJ ? (sf_n_all * 8u + (TRK ? sf_n_all * TRK_SINK : 0u) + (g * P.num_episodes + e) * P.steps * TRAJ_FLOATS) : 0u;
	// CTRL-173 (ABI 114): this (genome, episode)'s all-in record, after every other region.
	uint ain_base = AIN ? (sf_n_all * 8u + (TRK ? sf_n_all * TRK_SINK : 0u) + (MIS ? sf_n_all * P.steps * 3u : 0u)
	                       + (SF ? sf_n_all * 2u : 0u) + (WOB ? sf_n_all * wob_len * 2u : 0u)
	                       + (TRJ ? sf_n_all * P.steps * TRAJ_FLOATS : 0u) + (g * P.num_episodes + e) * AIN_FLOATS)
	                    : 0u;
	// CTRL-175 (ABI 116): this (genome, episode)'s cross-plant record, after every other region.
	uint xp_base = XP ? (sf_n_all * 8u + (TRK ? sf_n_all * TRK_SINK : 0u) + (MIS ? sf_n_all * P.steps * 3u : 0u)
	                     + (SF ? sf_n_all * 2u : 0u) + (WOB ? sf_n_all * wob_len * 2u : 0u)
	                     + (TRJ ? sf_n_all * P.steps * TRAJ_FLOATS : 0u) + (AIN ? sf_n_all * AIN_FLOATS : 0u)
	                     + (g * P.num_episodes + e) * XP_OUT)
	                  : 0u;
	float ain_ax[16];
	for (uint j = 0u; j < 16u; j++)
		ain_ax[j] = 0.0f;
	uint ain_cnt[2] = {0u, 0u};
	float ain_fed = 0.0f;
	bool ain_lost = false;
	float ain_tilt_s = 0.0f, ain_pos_s = 0.0f;
	uint ain_tilt_n = 0u, ain_pos_n = 0u;
	float trj_gyro[3] = {0.0f, 0.0f, 0.0f}, trj_acc[3] = {0.0f, 0.0f, 0.0f};
	float trj_cmd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	float sf_ret = 0.0f;
	uint sf_paid = 0u;
	bool sf_alive = true, sf_pending = false, sf_first = false;
	float sf_du = 0.0f;
	float sf_uprev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	if (TRK)
	{
		F.trk_n = P.trk_n;
		F.trk_ev = P.trk_ev;
		F.trk_ar = P.trk_ar;
		trk_base = P.trk_off + ((P.trk_per_ep != 0u) ? (P.dist_ep_offset + e) : 0u) * P.trk_rows * 6u;
	}
	// CTRL-38: the cascade d̂ observer's per-episode state (cascade_dhat.rs reset).
	CasObs cas_o;
	for (uint m = 0u; m < 4u; m++)
		cas_o.lag[m] = 0.0f;
	for (uint a = 0u; a < 3u; a++)
	{
		cas_o.dhat[a] = 0.0f;
		cas_o.last_g[a] = 0.0f;
	}
	cas_o.primed = false;
	cas_o.seeded = false;
	cas_o.have_g = false;
	// ABI 62: the rate loop's last-update error and its low-pass (rate_err_lpf.rs reset;
	// PidCh::last_err is 0 until the first update).
	float rl_err[3] = {0.0f, 0.0f, 0.0f};
	float rl_lpf[3] = {0.0f, 0.0f, 0.0f};
	// CTRL-46: the bias predictor starts each episode at 0 (AttBiasPredictor::reset).
	AbpState abp_s;
	for (uint a = 0u; a < 2u; a++)
	{
		abp_s.eps[a] = 0.0f;
		abp_s.j[a] = 0.0f;
		abp_s.v_prev[a] = 0.0f;
	}
	abp_s.have_prev = false;
	// L3 of block 10: the altitude integral I (m·s), zero at episode start
	// (AltitudeIntegrator::reset).
	float alt_I = 0.0f;

	for (uint t = 0u; t < P.steps; t++)
	{
		// is_unstable() check (top of run_episode loop)
		bool bad = false;
		if (!isfinite(omega.x) || !isfinite(omega.y) || !isfinite(omega.z))
			bad = true;
		if (fabs(omega.x) > 50.0f || fabs(omega.y) > 50.0f || fabs(omega.z) > 50.0f)
			bad = true;
		if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z) || !isfinite(q.w))
			bad = true;
		if (bad)
		{
			diverged = 1u;
			if (TRK && trk_alive)
			{
				trk_alive = false;
				trk_s[4] = 1.0f;
				trk_s[5] = (float)t;
				if (MIS) // CTRL-146: the sample of step t + 1 was never flown
					out_effort[mis_base + t * 3u] = as_type<float>(MIS_END_BITS);
			}
			break;
		}
		if (XP && t >= tail_start) // CTRL-175: the signed altitude error the decision of step t starts from
		{
			xp_alt_s += zpos - P.target_altitude;
			xp_alt_n += 1u;
		}
		// ABI 66 (CTRL-83 D3): the payload step, at the START of its step — twin of
		// cpu_score.rs PayloadStep::mass_at (the same f32 product). Off ⇒ never equal.
		if (t == P.payload_step_idx)
			ep_mass_kg = ep_mass_kg * P.payload_mass_scale;

		// read_imu: gyro = omega; accel = -(gravity rotated to body)
		float3 grav_world = float3(0.0f, 0.0f, -P.gravity);
		float3 grav_body = rotate_world_to_body(q, grav_world);
		float sensors[MAX_FEATURES];
		sensors[0] = omega.x;
		sensors[1] = omega.y;
		sensors[2] = omega.z;
		sensors[3] = -grav_body.x;
		sensors[4] = -grav_body.y;
		sensors[5] = -grav_body.z;
		// ABI 32: a free-flying IMU reads specific force (imu_base twin).
		if (P.imu_specific_force != 0u && P.translation_on != 0u)
		{
			sensors[3] = sf_body.x;
			sensors[4] = sf_body.y;
			sensors[5] = sf_body.z;
		}
		if (DAY)
		{
			float3 a_seen = day_measured_force(day_r, float3(sensors[3], sensors[4], sensors[5]));
			sensors[3] = a_seen.x;
			sensors[4] = a_seen.y;
			sensors[5] = a_seen.z;
		}
		sensors[6] = P.target0;
		sensors[7] = P.target1;
		sensors[8] = P.target2;
		// W2 D4 sensor noise — mirror controller.rs read_imu: gyro += bias
		// (+ white σ_g·ξ), accel += white σ_a·ξ; draws at step counter t.
		if (dist_on)
		{
			for (uint a3 = 0u; a3 < 3u; a3++)
			{
				sensors[a3] += gyro_bias[a3];
				if (P.dist_gyro_sigma > 0.0f)
					sensors[a3] += P.dist_gyro_sigma * dist_gauss(ep_seed, t, a3, DIST_CH_GYRO);
				if (P.dist_accel_sigma > 0.0f)
					sensors[3u + a3] += P.dist_accel_sigma * dist_gauss(ep_seed, t, a3, DIST_CH_ACCEL);
			}
			// W2.4 D6 latency + D5 dropout/freeze on sensors[0..5] (the IMU
			// observation), applied to the RESULT of the noise above — mirror
			// of controller.rs imu_observed (read) + advance_imu_state (the
			// step()-side transitions, folded into the same iteration here).
			// Both features exactly-off at 0 (this whole block is skipped).
			if (dist_delay > 0u || P.dist_dropout_prob > 0.0f)
			{
				float noisy[6];
				for (uint i = 0u; i < 6u; i++)
					noisy[i] = sensors[i];
				// D6: the noisy reading from `dist_delay` steps ago. Entries
				// exist for every step < t (pushed at the tail of this block);
				// t==0 (ts==t) clamps to the current reading — CPU twin.
				float post_lat[6];
				for (uint i = 0u; i < 6u; i++)
					post_lat[i] = noisy[i];
				if (dist_delay > 0u)
				{
					uint ts = (t >= dist_delay) ? (t - dist_delay) : 0u;
					if (ts < t)
						for (uint i = 0u; i < 6u; i++)
							post_lat[i] = imu_ring[(ts % DIST_IMU_RING) * 6u + i];
				}
				// D5: freeze status of THIS step (twin of imu_frozen_now) —
				// frozen, or the start-draw fires (drawn only while unfrozen).
				bool frozen = false, starting = false;
				if (P.dist_dropout_prob > 0.0f)
				{
					frozen = (t < frozen_until);
					if (!frozen)
						starting = dist_uniform(ep_seed, t, 0u, DIST_CH_DROPOUT, 0u) < P.dist_dropout_prob;
				}
				// Observed = cache while frozen (the LAST pre-freeze reading);
				// no cache yet (freeze at episode start) ⇒ fall through fresh.
				if ((frozen || starting) && imu_cache_valid)
					for (uint i = 0u; i < 6u; i++)
						sensors[i] = imu_cache[i];
				else
					for (uint i = 0u; i < 6u; i++)
						sensors[i] = post_lat[i];
				// State transitions (CPU: advance_imu_state at the TOP of
				// step(), same step index t). Cache = post-latency pre-freeze;
				// ring push LAST so a delay-8 lookup saw the entry it clobbers.
				if (P.dist_dropout_prob > 0.0f)
				{
					if (starting)
					{
						frozen_until = t + P.dist_dropout_len_steps;
					}
					else if (!frozen)
					{
						for (uint i = 0u; i < 6u; i++)
							imu_cache[i] = post_lat[i];
						imu_cache_valid = true;
					}
				}
				if (dist_delay > 0u)
					for (uint i = 0u; i < 6u; i++)
						imu_ring[(t % DIST_IMU_RING) * 6u + i] = noisy[i];
			}
		}

		if (TRJ)
			for (uint a3 = 0u; a3 < 3u; a3++)
			{
				trj_gyro[a3] = sensors[a3];
				trj_acc[a3] = sensors[3u + a3];
			}
		// CTRL-175: what a CTRL-110 head's observation reads of the measured state (zeros off translation).
		float mlpx_m[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
		// SCOPE C STAGE 1: refresh the vertical observation for THIS step, twin of
		// the host calling set_vertical_obs() before step(). Read from the state
		// as it stands at step start — the same snapshot the sensors come from.
		// Collective is the episode's commanded collective in ABSOLUTE pwm — the
		// anchor, Stage1Cfg::collective_pwm — exactly what the CPU scorer and the
		// DAgger trainer (episode_regime::feed_live_obs) hand set_vertical_obs.
		// BUG until 06/11/2026: this read the hover-relative FRACTION (≈ 0) while
		// training and the CPU scorer fed ≈ 0.69 since ed921bac (13/08/2026), so
		// the GPU scorer read --obs-collective-cmd addresses training never wrote
		// (pop-6 grid, same genomes: GPU 6.58°/49% vs CPU 3.10°/94%).
		// alt_err is target − z; vz is +up.
		if (P.translation_on != 0u)
		{
			// CTRL-100: the MEASURED state [x, y, z, vx, vy, vz] (the truth when PSENS is off).
			float ps_io[6] = {xpos, ypos, zpos, vxh, vyh, vz};
			if (PSENS)
				ps_step(P, ps_s, ps_ring, t, ps_io);
			if (DAY)
				for (uint a3 = 0u; a3 < 3u; a3++)
					ps_io[3u + a3] += day_r[29u + a3];
			if (MLPX)
				for (uint i = 0u; i < 6u; i++)
					mlpx_m[i] = ps_io[i];
			F.vert_collective_cmd = coll_anchor;
			F.vert_alt_err = P.target_altitude - ps_io[2];
			// L3 of block 10: the student reads the altitude law's INPUT — the error
			// reshaped by the integral of the previous steps' errors — and then the
			// integral advances, held while the PD's unclamped command is at its limit.
			// Twin of AltitudeIntegrator::shape (same expressions, same order).
			if (P.alt_int_on != 0u)
			{
				float ae0 = F.vert_alt_err;
				float e_eff = P.alt_int_g[0] * ae0 + P.alt_int_g[1] * alt_I;
				float vz_eff = P.alt_int_g[2] * ps_io[5];
				float az_des = P.alt_int_g[4] * e_eff - P.alt_int_g[5] * vz_eff;
				if (fabs(az_des) < P.alt_int_g[6])
					alt_I = clamp(alt_I + ae0 * P.dt, -P.alt_int_g[3], P.alt_int_g[3]);
				F.vert_alt_err = e_eff;
			}
			F.vert_vz = ps_io[5];
			if (TRK)
			{
				// CTRL-101: the reference row of THIS step — twin of ref_table.rs
				// RefTable::student_obs (one f32 subtraction each; ar read `lead` rows ahead).
				float4 tro = trk_student_obs(ep_vert, trk_base, P.trk_rows, P.trk_lead, t, ps_io, F.horiz_err_x, F.horiz_err_y);
				F.horiz_vx = ps_io[3];
				F.horiz_vy = ps_io[4];
				trk_apply(sensors, F, tro);
			}
			else
			{
				// STAGE 2: target is the ORIGIN, so the error is just −position.
				F.horiz_err_x = -ps_io[0];
				F.horiz_err_y = -ps_io[1];
				F.horiz_vx = ps_io[3];
				F.horiz_vy = ps_io[4];
			}
		}

		// ABI 32: tick the WNN's attitude estimator ONCE per physical step on the
		// observed (noisy/latent) IMU — twin of compute_features' update, which
		// also runs on hold steps.
		if (P.att_est_on != 0u)
		{
			mahony_update(mq, mint, float3(sensors[0], sensors[1], sensors[2]),
			              float3(sensors[3], sensors[4], sensors[5]), P.est_kp, P.est_ki, P.dt);
			float3 up = mahony_up(mq);
			F.att_est_on = 1u;
			F.att_up_x = up.x;
			F.att_up_y = up.y;
			F.att_up_z = up.z;
			// Lever 1 (ABI 55): this step's heading from the just-updated filter, unwrapped
			// onto the running heading (twin of compute_features' mahony_heading).
			if (P.yfe_on != 0u)
			{
				F.yfe_on = 1u;
				F.yfe_yaw = mahony_heading(yaw_heading, mq);
			}
		}
		// CTRL-46: the bias predictor ticks once per physical step (holds included),
		// on this step's horizontal velocity obs and the quaternion just updated —
		// twin of compute_features' append_att_bias_features.
		if (ABP && P.abp_on != 0u)
			abp_step(P, sensors, abp_s, F.horiz_vx, F.horiz_vy, mq);
		// L1 of block 10: the bias prediction above already precedes derive_features
		// here, so the effective roll / pitch targets are built from it directly.
		if (ABP && P.abp_on != 0u && P.tre_on != 0u)
			tilt_ref_err_target(F, P.target0, P.target1, sensors, P.tre_bxy, P.tre_omega, P.tre_zeta, P.tre_max_tilt);

		// Action-repeat: hold steps tick ONLY the physical-time accumulators
		// (derive_features) and re-emit the last DECISION step's PWM — no ring
		// push, no forward, no decode; prev_state and mono_last stay the decision
		// step's (mirrors controller.rs step()'s hold branch). t=0 is a decision.
		// CTRL-38: the cascade blocks for THIS step, on the observed gyro and the
		// command the plant received last step (pwm_applied) — before derive_features.
		if (CAS_OBS && (P.cas_rate_i != 0u || P.cas_dhat != 0u || P.cas_resid != 0u || (RLO && P.cas_rerr_mask != 0u) || P.cas_sp_prev != 0u))
			cas_step(P, sensors, cas_o, ctbr_st, pwm_applied, rl_err, rl_lpf, pwm_acc);
		// L2y of block 10: the yaw target the step's yaw error is measured against, from
		// the residual cas_step just wrote (its last slot) — twin of
		// YawTrimErr::effective_target. Before derive_features, inside the cascade
		// specialization (the default pipeline's codegen is untouched).
		if (CAS_OBS && P.yte_on != 0u)
			F.target2 = P.target2 - P.yte_kappa * sensors[trk_tail(P.num_features, P.trk_n) - 2u * P.abp_on - 1u];

		float pwm[MAX_ROTORS];
		bool hold = (P.action_repeat > 1u) && (t % P.action_repeat != 0u);
		// obs_pwm feature = accumulator − bank anchor (torque banks anchor 0 under
		// decouple, the collective anchor otherwise) — twin of
		// WnnController::compute_features / pwm_feature_obs.
		float pwm_feat[MAX_ROTORS];
		if (act_twin_on && dhat_ua_seeded && P.obs_pwm != 0u)
		{
			// ABI 36: the DELIVERED actuator in bank space (un-mixed to controls
			// under decouple — dagger_train::unmix_motors_to_controls, same order).
			float bank[MAX_ROTORS];
			for (uint m = 0u; m < MAX_ROTORS; m++)
				bank[m] = dhat_ua[m];
			if (P.decouple_outputs != 0u)
			{
				float p0 = dhat_ua[0], p1 = dhat_ua[1], p2 = dhat_ua[2], p3 = dhat_ua[3];
				bank[0] = (p0 + p1 + p2 + p3) * 0.25f;
				bank[1] = (p3 - p1) * 0.5f;
				bank[2] = (p2 - p0) * 0.5f;
				bank[3] = (p0 - p1 + p2 - p3) * 0.25f;
			}
			for (uint m = 0u; m < P.num_motors; m++)
				pwm_feat[m] = bank[m] - ((P.decouple_outputs != 0u && m >= 1u) ? 0.0f : coll_anchor);
		}
		else
		{
			for (uint m = 0u; m < P.num_motors; m++)
				pwm_feat[m] = pwm_acc[m] - ((P.decouple_outputs != 0u && m >= 1u) ? 0.0f : coll_anchor);
		}
		if (hold)
		{
			derive_features(sensors, F, integ, yaw_heading, pwm_feat, dhat_u_src, dhat, dhat_last_gyro, dhat_have_last);
			for (uint m = 0u; m < P.num_motors; m++)
				pwm[m] = last_pwm[m];
		}
		else
		{
			// H2 features + K-window ring + state-layer forward, via the shared
			// forward_state (single source with the training kernel).
			uchar new_state[MAX_STATE_NEURONS];
			forward_state(sensors, F, ring, filled, pushes, integ, yaw_heading, pwm_feat,
										dhat_u_src,
										dhat, dhat_last_gyro, dhat_have_last, prev_state,
										state_conns, conn_state_g, state_keys, state_vals, state_off, state_cnt,
										g_state_base, thresholds, new_state);

			// ---- output layer Strategy-5 decode, per motor (reads the cell at each
			//      neuron's shared Mealy address) --------------------------------
			float mono_step = 0.0f;
			// CTRL-84: the MLP head's per-bank raw decodes on this decision's features.
			float mlp_o[MAX_ROTORS];
			// CTRL-168 (ABI 109): under FC_DWC the head in the slot is a DWC circuit (same blob placement).
			if (MLP && DWC)
				dwc_forward(sensors, thresholds + P.mlp_off + g * P.mlp_stride, P.mlp_in, P.mlp_out, mlp_o);
			else if (MLP && MLPX)
			{
				// CTRL-175: the CTRL-110 heads (controller.rs mlp_obs_step, then MlpHead::forward).
				MlpxObs ob;
				for (uint i = 0u; i < 6u; i++)
					ob.m[i] = mlpx_m[i];
				ob.z_ref = P.target_altitude;
				ob.q = mq;
				for (uint m = 0u; m < 4u; m++)
					ob.uprev[m] = pwm_acc[m] - ((P.ctbr_on != 0u || (P.decouple_outputs != 0u && m >= 1u)) ? 0.0f : coll_anchor);
				ob.anchor = F.vert_collective_cmd;
				ob.row = t;
				ob.base = TRK ? trk_base : 0u;
				ob.rows = TRK ? P.trk_rows : 0u;
				float mlpx_x[MLPX_MAX_IN];
				mlpx_input(P.mlpx, ob, sensors, P.num_features, P.num_motors, ep_vert, mlpx_x);
				mlpx_forward(mlpx_x, thresholds + P.mlp_off + g * P.mlp_stride, P.mlp_in, P.mlp_out, P.mlpx, mlp_o);
			}
			else if (MLP)
				mlp_forward(sensors, thresholds + P.mlp_off + g * P.mlp_stride, P.mlp_in, P.mlp_h0, P.mlp_h1,
				            P.mlp_out, P.mlp_act, mlp_o);
			// Antagonist halves (E | I): each half is its own thermometer run for mono;
			// decode = 0.5 + (ΣE−ΣI)/levels (bank_decode::decode_from_sums twin). Keyed
			// on TOPOLOGY now, so an antagonist QUAD splits too — the weight sum is
			// weight-generic, nothing here assumes 1-bit cells.
			uint bin_half = (P.output_decode == WNN_DECODE_ANTAGONIST) ? (P.levels / 2u) : 0u;
			for (uint m = 0u; m < P.num_motors; m++)
			{
				float sum = 0.0f;		// QUAD/TERNARY weight sum, or BINARY ΣE
				float sum_i = 0.0f; // BINARY ΣI (inhibitory half)
				bool seen_one = false, prev_zero = false;
				for (uint l = 0u; l < (MLP ? 0u : P.levels); l++)
				{
					uint n = m * P.levels + l;
					uint gn = g_out_base + n;
					ulong addr = out_neuron_addr(n, sensors, new_state, ring, filled, output_conns, conn_out_g, thresholds, F);
					uint cell = bsearch_cell(out_keys, out_vals, out_off[gn], out_cnt[gn], addr);
					uint qv = cell & 3u;
					if (bin_half != 0u && l == bin_half)
					{
						seen_one = false;
						prev_zero = false;
					}
					// Thermometer "on" = mode fire-bit; a 1→0→1 gap is a monotonicity
					// violation (mirrors controller::monotonicity_violations_core).
					if (wnn_fire_bit(qv, P.memory_mode))
					{
						if (prev_zero && seen_one)
							mono_step += 1.0f;
						seen_one = true;
						prev_zero = false;
					}
					else
					{
						prev_zero = true;
					}
					float w = wnn_cell_weight(qv, P.memory_mode, WNN_PLN_U_EXPECTED);
					// QSR/PLN per-timestep stochastic decode (Part 5): the deterministic
					// weight IS the fire probability, so draw a fresh coin per physical
					// step t — u = dist_uniform(coin_seed, t, motor m, DIST_CH_MEM_COIN,
					// level l) — the exact CPU twin (decode_motor_cells_coin). QSR/PLN
					// never take the antagonist branch (they default to CUMULATIVE, so
					// bin_half==0), so this only ever feeds `sum`.
					if (P.memory_mode == WNN_MODE_QSR || P.memory_mode == WNN_MODE_PLN)
					{
						float u = dist_uniform(coin_seed, t, m, DIST_CH_MEM_COIN, l);
						w = (u < w) ? 1.0f : 0.0f;
					}
					if (bin_half != 0u && l >= bin_half)
						sum_i += w;
					else
						sum += w;
				}
				float decoded = MLP ? mlp_o[m]
				                : wnn_bank_decode_from_sums(sum, sum_i, P.levels, (bin_half != 0u) ? WNN_DECODE_ANTAGONIST : WNN_DECODE_CUMULATIVE);
				if (P.ctbr_on != 0u)
				{
					// ABI 38 CTBR decode (WnnController::decode_ctbr): absolute on the
					// bank alphabet, or the delta-law ablation (delta_max of the bank
					// range, the bank γ, leak toward 0, clamped to ±range). The motor
					// pwm comes from the inner stage after the decision.
					float r = P.ctbr_range[m];
					if (P.delta_control != 0u && ((P.ctbr_abs_mask >> m) & 1u) == 0u) // ABI 101: per-bank absolute
					{
						float delta = decoded_to_delta(decoded, (m == 3u ? P.delta_max_yaw : P.delta_max) * r, P.residual_neutral, P.ctbr_gamma[m]); // ABI 57
						pwm_acc[m] = clamp((m == 3u ? P.delta_leak_yaw : P.delta_leak) * pwm_acc[m] + delta, -r, r); // ABI 63
					}
					else
					{
						pwm_acc[m] = decoded_to_delta(decoded, r, P.residual_neutral, P.ctbr_gamma[m]);
					}
					// ABI 58: the yaw-rate FF on the setpoint only (twin of decode_ctbr); cresid_z is
					// the residual block's last slot (the L2y' index).
					if (P.yff_on != 0u && m == 3u)
						ctbr_held[m] = clamp(pwm_acc[m] + P.yff_ct * sensors[trk_tail(P.num_features, P.trk_n) - 2u * P.abp_on - 1u], -r, r);
					else
						ctbr_held[m] = pwm_acc[m];
					pwm[m] = 0.0f;
				}
				else if (P.decouple_outputs != 0u)
				{
					// H3: bank 0 = thrust T (neutral 0.5, [0,1]); banks 1..3 = torques
					// (neutral 0, [-1,1]). Accumulate per CONTROL; mix to motors after loop.
					bool is_torque = (m >= 1u);
					float neutral = is_torque ? 0.0f : 0.5f;
					float lo = is_torque ? -1.0f : 0.0f;
					if (P.delta_control != 0u)
					{
						float delta = decoded_to_delta(decoded, (m == 3u ? P.delta_max_yaw : P.delta_max), P.residual_neutral, P.delta_gamma); // ABI 57
						float nb = (m >= 1u) ? neutral : coll_anchor;
						pwm_acc[m] = clamp(nb + (m == 3u ? P.delta_leak_yaw : P.delta_leak) * (pwm_acc[m] - nb) + delta, lo, 1.0f); // ABI 63
					}
					else
					{
						pwm_acc[m] = is_torque ? (decoded - 0.5f) * 2.0f : decoded;
					}
					pwm[m] = pwm_acc[m]; // control value; mixed to motors after the loop
				}
				else if (P.delta_control != 0u)
				{
					// Delta mode: decode→delta, leaky-accumulate the throttle (mirror
					// controller.rs step(): pwm = 0.5 + leak*(pwm-0.5) + delta).
					float delta = decoded_to_delta(decoded, P.delta_max, P.residual_neutral, P.delta_gamma);
					// STAGE 1: leak toward the COMMANDED COLLECTIVE (twin of
					// controller.rs collective_anchor). Identical to the legacy
					// law while the anchor is 0.5.
					float leaked = coll_anchor + P.delta_leak * (pwm_acc[m] - coll_anchor);
					pwm_acc[m] = clamp(leaked + delta, 0.0f, 1.0f);
					pwm[m] = pwm_acc[m];
				}
				else
				{
					pwm[m] = decoded; // absolute PWM
				}
			}
			if (P.decouple_outputs != 0u)
			{
				// Fixed control-allocation mix [T,τr,τp,τy]→motors (mirror controller.rs
				// mix_controls_to_motors). Signs: roll=−th1+th3, pitch=−th0+th2, yaw=Σ±.
				float T = pwm[0], tr = pwm[1], tp = pwm[2], ty = pwm[3];
				pwm[0] = clamp(T - tp + ty, 0.0f, 1.0f); // front
				pwm[1] = clamp(T - tr - ty, 0.0f, 1.0f); // left
				pwm[2] = clamp(T + tp + ty, 0.0f, 1.0f); // back
				pwm[3] = clamp(T + tr - ty, 0.0f, 1.0f); // right
			}
			// OUTPUT-SIDE DOB (mirror controller.rs apply_dhat_feedforward): subtract
			// clamp(d̂/b) from the POLICY's motors through the '+' mixer whose inverse
			// the observer uses. Quad only; pwm_acc (the learned accumulator) is NOT
			// touched — the trim is downstream of the policy, which is the whole point.
			if (P.dhat_ff != 0u && P.dhat_on != 0u && P.num_motors == 4u)
			{
				float bb[3] = {P.dhat_b[0], P.dhat_b[1], P.dhat_b[2]};
				float ff[3];
				for (uint a = 0u; a < 3u; a++)
				{
					ff[a] = (fabs(bb[a]) > FLT_EPSILON)
											? clamp(dhat[a] / bb[a], -P.dhat_ff_clamp, P.dhat_ff_clamp)
											: 0.0f;
				}
				float off[4] = {-ff[1] + ff[2], -ff[0] - ff[2], ff[1] + ff[2], ff[0] - ff[2]};
				for (uint m = 0u; m < 4u; m++)
					pwm[m] = clamp(pwm[m] - off[m], 0.0f, 1.0f);
			}
			// CTRL-147: a DECISION registers its normalised CTBR setpoint (sf_reward.rs SfEpisode::decision;
			// the CPU's ctbr_setpoint_norm = pwm / range per bank).
			if (SF && sf_alive)
			{
				float dd = 0.0f;
				for (uint m = 0u; m < 4u; m++)
				{
					float u = pwm_acc[m] / P.ctbr_range[m];
					float dm = u - sf_uprev[m];
					dd += dm * dm;
					sf_uprev[m] = u;
				}
				sf_du = sqrt(dd);
				sf_first = (sf_paid == 0u);
				sf_pending = true;
			}
			mono_last = mono_step; // keep the LAST DECISION step's violation count
			for (uint n = 0u; n < P.n_state; n++)
				prev_state[n] = new_state[n];
			for (uint m = 0u; m < P.num_motors; m++)
				last_pwm[m] = pwm[m];
		}
		// ---- ABI 38 CTBR: the inner rate loop flies EVERY physical step ------------
		// on the setpoint held since the last decision (the outer decision is held,
		// the rate loop is not) and on THIS step's measured gyro — CtbrInner::fly.
		// ctbr_outer_pid (identity / GPU C2 rival): the outer setpoint is the
		// firmware attitude half on the cascade's own schedule instead.
		if (P.ctbr_on != 0u)
		{
			if (P.ctbr_outer_pid != 0u && ((uint)ctbr_st[21]) % max(P.pidfw_decimation, 1u) == 0u)
			{
				float tgt[3] = {P.target0, P.target1, P.target2};
				float sp3[3];
				pidfw_att_half(q, tgt, P, ctbr_st, ctbr_st[22] == 0.0f, sp3);
				ctbr_held[0] = 0.0f;
				ctbr_held[1] = sp3[0];
				ctbr_held[2] = sp3[1];
				ctbr_held[3] = sp3[2];
			}
			// ABI 62: an update tick's error, exactly pidfw_pid's `sp − measured` on the
			// held setpoint and this step's gyro (PidCh::last_err twin).
			if (RLO && ((uint)ctbr_st[21]) % max(P.pidfw_decimation, 1u) == 0u)
				for (uint a = 0u; a < 3u; a++)
					rl_err[a] = ctbr_held[1u + a] - sensors[a];
			ctbr_inner_tick(ctbr_held, ctbr_transport, sensors, P, ctbr_st, pwm);
			for (uint m = 0u; m < 4u; m++)
				last_pwm[m] = pwm[m];
		}
		// ---- Residual hybrid: pwm = clamp(base + clamp((wnn-0.5)·scale)) ----------
		// When enabled, the WNN output above is a SIGNED residual on an analytic
		// baseline (mirrors compose_residual / make_residual_action_fn):
		//   E5 (quad):       PID from pid_step — integral state advances every
		//                    physical step from the SAME gyro + q the WNN saw.
		//   Phase 2 (N-rotor): allocator-LQR from alloc_step (memoryless) —
		//                    the AllocBaseline twin, buffer(28).
		// (action_repeat=1 in the E5 config → every step is a decision; the hold
		// path holds the whole composed command via last_pwm.)
		if (P.residual_enabled != 0u && !hold)
		{
			float base[MAX_ROTORS];
			if (P.alloc_baseline != 0u)
			{
				alloc_step(q, sensors, P, alloc_tab, base);
			}
			else
			{
				pid_step(q, sensors, P, pid_i, base); // quad-only: writes base[0..3]
			}
			for (uint m = 0u; m < P.num_motors; m++)
			{
				float r = clamp((pwm[m] - P.residual_neutral) * P.residual_scale,
												-P.residual_clamp, P.residual_clamp);
				pwm[m] = clamp(base[m] + r, 0.0f, 1.0f);
			}
			for (uint m = 0u; m < P.num_motors; m++)
				last_pwm[m] = pwm[m];
		}
		// ---- COMMON tail (hold + decision): jerk, prev_pwm, sim, reward ------
		// Jerk: accumulate |Δpwm| once we have a previous step to diff against.
		// Hold steps re-emit last_pwm ⇒ Δ=0 (real smoothing, kept in the mean).
		if (has_prev)
		{
			float dj = 0.0f;
			for (uint m = 0u; m < P.num_motors; m++)
			{
				float d = pwm[m] - prev_pwm[m];
				dj += d * d;
			}
			sum_jerk += sqrt(dj);
			jerk_count += 1u;
		}
		for (uint m = 0u; m < P.num_motors; m++)
			prev_pwm[m] = pwm[m];
		has_prev = true;
		// Allocation-effort (holds included). Two definitions, selected by run
		// config (constant within a cohort):
		//   alloc_baseline=0: raw Σ_m pwm² of the applied command.
		//   alloc_baseline=1 (+ geometry): EXCESS thrust-effort vs the
		//     pseudo-inverse optimum FOR THE SAME REALIZED WRENCH —
		//     T_i = k_i·p² (TRUE table), w = Σ B_i·T_i with
		//     B_i = [r_i×a_i + spin·kd·a_i ; a_i], T* = M_nominal·w,
		//     excess = ΣT² − ΣT*² ≥ 0. Invariant to collective shedding
		//     (the raw metric let the GA dump Fz the attitude-only sim never
		//     charges for — measured: pwm 0.5→0.365, fake '47% saving').
		{
			float se = 0.0f;
			if (P.alloc_baseline != 0u && USE_GEOMETRY)
			{
				float w6[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
				float sum_t2 = 0.0f;
				for (uint i = 0u; i < NUM_ROTORS; i++)
				{
					RotorGpu r = rotors[i];
					float pcl = clamp(pwm[i], 0.0f, 1.0f);
					float t = r.k_thrust * pcl * pcl;
					sum_t2 += t * t;
					float3 ax = float3(r.ax, r.ay, r.az);
					float3 tau_col = cross3(float3(r.px, r.py, r.pz), ax) + r.spin * r.k_drag * ax;
					w6[0] += tau_col.x * t;
					w6[1] += tau_col.y * t;
					w6[2] += tau_col.z * t;
					w6[3] += ax.x * t;
					w6[4] += ax.y * t;
					w6[5] += ax.z * t;
				}
				float sum_topt2 = 0.0f;
				for (uint i = 0u; i < NUM_ROTORS; i++)
				{
					device const float *mrow = alloc_tab + 6u + i * 7u;
					float topt = 0.0f;
					for (uint j = 0u; j < 6u; j++)
						topt += mrow[j] * w6[j];
					topt = max(topt, 0.0f); // fixed-pitch: the allocator clamps T ≥ 0
					sum_topt2 += topt * topt;
				}
				se = max(sum_t2 - sum_topt2, 0.0f);
			}
			else
			{
				for (uint m = 0u; m < P.num_motors; m++)
					se += pwm[m] * pwm[m];
			}
			sum_effort += se;
		}

		// DOB Fix A + ABI 34 PWM CONVENTION: pwm at this point is the FINAL
		// COMMAND (trim + residual + hold resolved) and is what the observer
		// reads next step as its u — stored BEFORE the actuator lag below. A
		// flight controller with only an IMU knows its own command, not the
		// rotor's lagged response (that needs RPM telemetry), and the CPU side
		// (WnnController.pwm_applied via step()/observe_applied, the teachers'
		// last_applied) has always held the command, because AttitudeSim::step
		// lags internally. Until ABI 33 this store sat AFTER the lag, so under
		// --motor-lag-s the GPU scorer's d̂ read post-lag u while the CPU trainer
		// read the command (parity_lag_x_obs_pwm_dhat_cpu_vs_gpu). T=0 skips the
		// filter, so the order swap is bit-identical there.
		for (uint m = 0u; m < P.num_motors; m++)
			pwm_applied[m] = pwm[m];
		if (TRJ)
			for (uint m = 0u; m < 4u; m++)
				trj_cmd[m] = pwm[m];
		// ABI 35: advance the observer's actuator twin with this command (the CPU
		// advances it lazily at the next compute_features — the same update).
		if (act_twin_on && !ACT_EXT)
		{
			float t_obs = max(P.twin_settling_time_s, 4.0f * P.dt);
			float a_obs = 4.0f * P.dt / t_obs;
			for (uint m = 0u; m < min(P.num_motors, (uint)MAX_ROTORS); m++)
				dhat_ua[m] = dhat_ua_seeded ? (dhat_ua[m] + a_obs * (pwm_applied[m] - dhat_ua[m])) : pwm_applied[m];
			dhat_ua_seeded = true;
		}
		// CTRL-89 (ABI 70): CONTROL LATENCY — the plant receives the command issued lat_n
		// steps ago (the episode's first command before then); every controller-side copy of
		// the command (pwm_applied, the twins above) is already written. Twin of
		// AttitudeSim::delay_command. The extended-actuator path does the same inside its
		// block, after its twin and before its floor.
		if (EP_JIT && !ACT_EXT && lat_n > 0u)
		{
			if (!lat_init)
			{
				for (uint k = 0u; k < lat_n; k++)
					for (uint m = 0u; m < 4u; m++)
						lat_ring[k * 4u + m] = pwm[m];
				lat_init = true;
			}
			for (uint m = 0u; m < 4u; m++)
			{
				float c = pwm[m];
				pwm[m] = lat_ring[lat_pos * 4u + m];
				lat_ring[lat_pos * 4u + m] = c;
			}
			lat_pos = (lat_pos + 1u == lat_n) ? 0u : lat_pos + 1u;
		}
		if (ACT_EXT)
		{
			// CTRL-86 S1/S2: the same twin with the plant's per-motor direction switch and
			// its idle floor (twin of controller.rs act_twin_next).
			if (act_twin_on)
			{
				float a_obs = 4.0f * P.dt / max(P.twin_settling_time_s, 4.0f * P.dt);
				float a_obs_dn = lag_alpha_down(P);
				for (uint m = 0u; m < min(P.num_motors, (uint)MAX_ROTORS); m++)
				{
					float u = (P.pwm_min > 0.0f) ? clamp(pwm_applied[m], P.pwm_min, 1.0f) : pwm_applied[m];
					float a_m = (u > dhat_ua[m]) ? a_obs : a_obs_dn;
					dhat_ua[m] = dhat_ua_seeded ? (dhat_ua[m] + a_m * (u - dhat_ua[m])) : u;
				}
				dhat_ua_seeded = true;
			}
			// CTRL-89: the command delay sits before the floor (AttitudeSim::actuate's order).
			if (EP_JIT && lat_n > 0u)
			{
				if (!lat_init)
				{
					for (uint k = 0u; k < lat_n; k++)
						for (uint m = 0u; m < 4u; m++)
							lat_ring[k * 4u + m] = pwm[m];
					lat_init = true;
				}
				for (uint m = 0u; m < 4u; m++)
				{
					float c = pwm[m];
					pwm[m] = lat_ring[lat_pos * 4u + m];
					lat_ring[lat_pos * 4u + m] = c;
				}
				lat_pos = (lat_pos + 1u == lat_n) ? 0u : lat_pos + 1u;
			}
			// The armed-idle floor, where the plant consumes the command and BEFORE the lag
			// (twin of AttitudeSim::step's clamp(pwm_min, 1)).
			if (!XP_CF) // CTRL-175: Crazyflow's floor applies to the X motors (cf_step_rotor)
				for (uint m = 0u; m < P.num_motors; m++)
					pwm[m] = clamp(pwm[m], P.pwm_min, 1.0f);
		}
		// MOTOR LAG (Molchanov eq. 7), applied to the FINAL command before the
		// plant sees it — twin of AttitudeSim::apply_motor_lag. T<=0 => skipped
		// entirely (bit-identical legacy path). T is the 2% SETTLING time, so
		// the coefficient carries the 4 (4dt/T == dt/tau).
		if (XP_HOME)
			plant_settling_s = xp_p[6];
		if (DAY)
		{
			for (uint m = 0u; m < 4u; m++)
				pwm[m] = clamp(pwm[m], P.pwm_min, 1.0f);
			day_actuate(day_r, day_s, pwm, plant_settling_s, (P.motor_settling_time_down_s > 0.0f) ? P.motor_settling_time_down_s : plant_settling_s, P.dt);
		}
		else if (plant_settling_s > 0.0f && !XP_CF)
		{
			float t_eff = max(plant_settling_s, 4.0f * P.dt);
			float a_lag = 4.0f * P.dt / t_eff;
			if (!motor_filt_init)
			{
				for (uint m = 0u; m < P.num_motors; m++)
					motor_filt[m] = pwm[m];
				motor_filt_init = true;
			}
			if (ACT_EXT || XP_HOME)
			{
				// CTRL-86 S1: per motor, the spin-up coefficient above the filter, spin-down
				// below (twin of actuator_spec::lag_step).
				float a_dn = XP_HOME ? (4.0f * P.dt / max(xp_p[7] > 0.0f ? xp_p[7] : xp_p[6], 4.0f * P.dt)) : lag_alpha_down(P);
				for (uint m = 0u; m < P.num_motors; m++)
				{
					float a_m = (pwm[m] > motor_filt[m]) ? a_lag : a_dn;
					motor_filt[m] += a_m * (pwm[m] - motor_filt[m]);
					pwm[m] = motor_filt[m];
				}
			}
			else
			{
				for (uint m = 0u; m < P.num_motors; m++)
				{
					motor_filt[m] += a_lag * (pwm[m] - motor_filt[m]);
					pwm[m] = motor_filt[m];
				}
			}
		}
		// CTRL-173 (ABI 114): the axis sink's fed yaw — the student's anchored heading (after this
		// step's forward) minus the TRUE pre-step heading (cpu_score's yaw_true_feed); NaN unanchored.
		if (AIN)
			ain_fed = (P.obs_yaw_err != 0u || P.obs_yaw_err_i != 0u) ? pid_wrap(yaw_heading - yaw_from_quat(q)) : NAN;
		// ---- sim.step (RK4) --------------------------------------------------
		float dt = P.dt;
		if (XP_CF)
		{
			// CTRL-175: the foreign plant under the delayed command (arm A) or the delayed held setpoint (arm B),
			// with OUR body disturbance (D7's torque scale is in its inertia record).
			float dist_b[3] = {0.0f, 0.0f, 0.0f};
			if (dist_on)
				for (uint a3 = 0u; a3 < 3u; a3++)
					dist_b[a3] = d_tau[a3] + gust[a3];
			if (XP_RATE)
			{
				float sp_[4] = {ctbr_held[1], ctbr_held[2], ctbr_held[3], coll_anchor + ctbr_held[0]};
				if (lat_n > 0u)
				{
					uint slot = t % lat_n;
					for (uint m = 0u; m < 4u; m++)
					{
						if (t == 0u)
							for (uint k = 0u; k < lat_n; k++)
								cf_ring[k * 4u + m] = sp_[m];
						float c_ = sp_[m];
						sp_[m] = cf_ring[slot * 4u + m];
						cf_ring[slot * 4u + m] = c_;
					}
				}
				cf_step_rate(xp_n, xp_p, XPK == 4u, cf_s, cf_c, sp_, dist_b);
			}
			else
			{
				float u_[4] = {pwm[0], pwm[1], pwm[2], pwm[3]};
				cf_step_rotor(xp_n, xp_p, cf_s, u_, dist_b);
			}
			q = float4(cf_s.q[3], cf_s.q[0], cf_s.q[1], cf_s.q[2]);
			omega = float3(cf_s.w[0], cf_s.w[1], cf_s.w[2]);
			xpos = cf_s.p[0];
			ypos = cf_s.p[1];
			zpos = cf_s.p[2] - xp_n[CFN_Z_OFF];
			vxh = cf_s.v[0];
			vyh = cf_s.v[1];
			vz = cf_s.v[2];
			sf_body = float3(cf_s.sf[0], cf_s.sf[1], cf_s.sf[2]);
		}
		else
		{
		// CTRL-175: OUR plant's constants — the call's, or this episode's record (XP_HOME).
		float pl_kt = XP_HOME ? xp_p[4] : P.k_thrust;
		float pl_kd = XP_HOME ? xp_p[5] : P.k_drag;
		float pl_drag = XP_HOME ? xp_p[8] : P.rotor_drag;
		float3 torque;
		float day_f[4], day_q[4];
		if (DAY)
		{
			float day_a[4] = {1.0f, 1.0f, 1.0f, 1.0f};
			if (dist_on)
				for (uint m = 0u; m < 4u; m++)
					day_a[m] = d_asym[m];
			day_forces(day_r, pwm, day_a, pl_kt, day_f, day_q);
			torque = day_torque(day_r, day_f, day_q, P.arm_length, pl_kd);
		}
		else if (USE_GEOMETRY)
		{
			// Overactuated generic path: r x F + spin drag, accumulation order
			// mirrors overactuated.rs body_torque_asym exactly (parity gate).
			// Per-rotor asym is baked into rotors[i].k_thrust at upload.
			float3 tq = float3(0.0f);
			for (uint i = 0u; i < NUM_ROTORS; i++)
			{
				RotorGpu r = rotors[i];
				float p = clamp(pwm[i], 0.0f, 1.0f);
				float t = r.k_thrust * p * p;
				float3 ax = float3(r.ax, r.ay, r.az);
				float3 arm_tau = cross3(float3(r.px, r.py, r.pz), ax * t);
				float drag = r.spin * r.k_drag * t;
				tq += arm_tau + drag * ax;
			}
			torque = tq;
		}
		else
		{
			float p0 = clamp(pwm[0], 0.0f, 1.0f), p1 = clamp(pwm[1], 0.0f, 1.0f);
			float p2 = clamp(pwm[2], 0.0f, 1.0f), p3 = clamp(pwm[3], 0.0f, 1.0f);
			// W2 D3: per-motor k_thrust multipliers (mirror body_torque_asym's
			// (k·asym)·p·p op order); clean path keeps the exact legacy expression.
			float th0, th1, th2, th3;
			if (dist_on)
			{
				th0 = pl_kt * d_asym[0] * p0 * p0;
				th1 = pl_kt * d_asym[1] * p1 * p1;
				th2 = pl_kt * d_asym[2] * p2 * p2;
				th3 = pl_kt * d_asym[3] * p3 * p3;
			}
			else
			{
				th0 = pl_kt * p0 * p0;
				th1 = pl_kt * p1 * p1;
				th2 = pl_kt * p2 * p2;
				th3 = pl_kt * p3 * p3;
			}
			torque = float3(P.arm_length * (-th1 + th3),
											P.arm_length * (-th0 + th2),
											pl_kd * (th0 - th1 + th2 - th3));
		}
		// W2 D1+D2: constant bias + OU gust, held constant over the RK4 step
		// (same add order as controller.rs: (base + bias) + gust).
		if (dist_on)
		{
			torque.x = torque.x + d_tau.x + gust[0];
			torque.y = torque.y + d_tau.y + gust[1];
			torque.z = torque.z + d_tau.z + gust[2];
		}
		// W2.4 D7: per-episode torque scale multiplies the TOTAL torque
		// (base+bias+gust) — inertia/mass mismatch (controller.rs step() twin).
		// Guarded: jitter == 0 ⇒ no multiply at all (bit-identical).
		if (dist_on && P.dist_torque_scale_jitter != 0.0f)
		{
			torque.x = torque.x * tscale[0];
			torque.y = torque.y * tscale[1];
			torque.z = torque.z * tscale[2];
		}
		// SCOPE C STAGE 1 vertical dynamics — twin of AttitudeSim::step_translation.
		// Reads (pwm, q) at the SAME start-of-step snapshot the torque uses, writes
		// only (z, vz): the coupling is ONE-WAY, so the attitude RK4 below is
		// untouched (the CPU asserts this bit-exactly). ΣT mirrors the torque
		// path's thrust model including D3 asym; cos θ = 1 − 2(qx² + qy²),
		// UNCLAMPED (an inverted vehicle's thrust genuinely pushes it down).
		if (P.translation_on != 0u)
		{
			float p0 = clamp(pwm[0], 0.0f, 1.0f), p1 = clamp(pwm[1], 0.0f, 1.0f);
			float p2 = clamp(pwm[2], 0.0f, 1.0f), p3 = clamp(pwm[3], 0.0f, 1.0f);
			float a0 = 1.0f, a1 = 1.0f, a2 = 1.0f, a3 = 1.0f;
			if (dist_on)
			{
				a0 = d_asym[0];
				a1 = d_asym[1];
				a2 = d_asym[2];
				a3 = d_asym[3];
			}
			float total_thrust = pl_kt * (a0 * p0 * p0 + a1 * p1 * p1 + a2 * p2 * p2 + a3 * p3 * p3);
			// cos θ = R33 = 1 − 2(qx² + qy²). NOTE THE COMPONENT ORDER: this
			// shader stores the quaternion (w,x,y,z) in float4 (x,y,z,w), so
			// the quaternion's x,y are q.y,q.z — see yaw_from_quat. Using
			// q.x,q.y here reads (w,x) instead and silently mis-scales lift;
			// the two-sided parity test caught exactly that on 13/08/2026.
			if (DAY)
				total_thrust = day_f[0] + day_f[1] + day_f[2] + day_f[3];
			float cos_tilt = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
			float a_over_m = total_thrust / ep_mass_kg;
			// STAGE 2: the horizontal components of the rotated thrust vector,
			// r13 = 2(qx·qz + qw·qy), r23 = 2(qy·qz − qw·qx) — CPU twin
			// step_translation. SAME COMPONENT-ORDER TRAP as cos_tilt above:
			// this float4 stores (w,x,y,z) in (x,y,z,w), so quaternion
			// (w,x,y,z) = (q.x, q.y, q.z, q.w).
			float r13 = 2.0f * (q.y * q.w + q.x * q.z);
			float r23 = 2.0f * (q.z * q.w - q.x * q.y);
			if (pl_drag != 0.0f)
			{
				// ABI 32 rotor drag — twin of step_translation's guarded branch:
				// f_body = −k_d·(v_bx, v_by, 0) per unit mass on the PRE-step
				// velocity, rotated back to world. k_d = 0 never enters here, so
				// the legacy float ops below stay bit-identical.
				float3 vb = rotate_world_to_body(q, float3(vxh, vyh, vz));
				float3 db = float3(-(DAY ? pl_drag * day_r[18] : pl_drag) * vb.x, -(DAY ? pl_drag * day_r[19] : pl_drag) * vb.y, 0.0f);
				float3 dw = rotate_body_to_world(q, db);
				sf_body = float3(db.x, db.y, a_over_m);
				float azd = a_over_m * cos_tilt + dw.z - P.gravity;
				vz += azd * P.dt;
				zpos += vz * P.dt;
				vxh += (a_over_m * r13 + dw.x) * P.dt;
				xpos += vxh * P.dt;
				vyh += (a_over_m * r23 + dw.y) * P.dt;
				ypos += vyh * P.dt;
			}
			else
			{
				sf_body = float3(0.0f, 0.0f, a_over_m);
				float az_ = a_over_m * cos_tilt - P.gravity;
				vz += az_ * P.dt;
				zpos += vz * P.dt;
				vxh += a_over_m * r13 * P.dt;
				xpos += vxh * P.dt;
				vyh += a_over_m * r23 * P.dt;
				ypos += vyh * P.dt;
			}
		}
		float3 k1o, k2o, k3o, k4o;
		float4 k1q, k2q, k3q, k4q;
		// CTRL-89 (ABI 70): the plant's JOINT inertia scale s_e, in the algebraically identical
		// torque form: with I' = s·I, I'⁻¹(τ − ω×I'ω) = I⁻¹(τ/s − ω×Iω) — the gyroscopic term is
		// invariant to a joint scale. (A second derivatives() on I' moved the flag-off codegen;
		// the CPU plant flies I' literally, AttitudeSim::set_inertia_scale_core.) Off: untouched.
		// CTRL-173 (ABI 114): the CPU's I' = s·I literally (the torque form above was the
		// algebraic, not the bitwise, twin), and the CPU's RK4 sum order ((k1 + 2k2) + (2k3 + k4)).
		float3 I_ep = float3(P.inertia0, P.inertia1, P.inertia2);
		if (EP_JIT)
			I_ep = I_ep * ep_iscale;
		if (XP_HOME) // drawn (and, on H2, rescaled) by the host
			I_ep = float3(xp_p[1], xp_p[2], xp_p[3]);
		derivatives(omega, q, torque, I_ep, k1o, k1q);
		derivatives(omega + k1o * (dt * 0.5f), q + k1q * (dt * 0.5f), torque, I_ep, k2o, k2q);
		derivatives(omega + k2o * (dt * 0.5f), q + k2q * (dt * 0.5f), torque, I_ep, k3o, k3q);
		derivatives(omega + k3o * dt, q + k3q * dt, torque, I_ep, k4o, k4q);
		omega = omega + ((k1o + k2o * 2.0f) + (k3o * 2.0f + k4o)) * (dt / 6.0f);
		q = q_norm(q + ((k1q + k2q * 2.0f) + (k3q * 2.0f + k4q)) * (dt / 6.0f));
		}

		// W2 post-step state updates (mirror controller.rs step(): once per
		// physical step, AFTER the gust was used): OU innovation + bias walk.
		if (dist_on)
		{
			float sqrt_dt = sqrt(dt);
			for (uint a3 = 0u; a3 < 3u; a3++)
			{
				if (P.dist_gust_sigma > 0.0f)
				{
					float xi = dist_gauss(ep_seed, t, a3, DIST_CH_GUST);
					gust[a3] += -gust[a3] / P.dist_gust_tau_c * dt + P.dist_gust_sigma * sqrt_dt * xi;
				}
				if (P.dist_gyro_bias_walk > 0.0f)
				{
					float xi = dist_gauss(ep_seed, t, a3, DIST_CH_GYRO_BIAS);
					gyro_bias[a3] += P.dist_gyro_bias_walk * sqrt_dt * xi;
				}
			}
		}

		if (TRJ)
		{
			uint tb = trj_base + t * TRAJ_FLOATS;
			float4 trj_e = (P.att_est_on != 0u) ? mq : float4(0.0f);
			float trj_v[TRAJ_NAMED] = {q.x, q.y, q.z, q.w, omega.x, omega.y, omega.z, xpos, ypos, zpos, vxh, vyh, vz,
			                            trj_gyro[0], trj_gyro[1], trj_gyro[2], trj_cmd[0], trj_cmd[1], trj_cmd[2], trj_cmd[3], trj_acc[0], trj_acc[1], trj_acc[2],
			                            trj_e.x, trj_e.y, trj_e.z, trj_e.w};
			for (uint j = 0u; j < TRAJ_NAMED; j++)
				out_effort[tb + j] = trj_v[j];
			for (uint j = 0u; j < TRAJ_FLOATS - TRAJ_NAMED; j++)
				out_effort[tb + TRAJ_NAMED + j] = (j < P.num_features) ? sensors[j] : 0.0f;
		}
		// attitude_error (post-step) + reward (lambdas 0 in the eval path).
		// G5 (ABI 32): vs the position loop's tilt reference at the post-step
		// state when att_ref_on (q_norm = attitude_error's normalize); identity
		// otherwise (the legacy target, untouched).
		// CTRL-101: the post-step reference row (t + 1) the tracking metrics read; the G5
		// reference is then the linearised tracking law (track_law.rs track_tilt_lin twin).
		float pref_x = 0.0f, pref_y = 0.0f;
		if (TRK)
		{
			uint rp1 = trk_row(trk_base, P.trk_rows, t + 1u);
			pref_x = ep_vert[rp1 + 0u];
			pref_y = ep_vert[rp1 + 1u];
		}
		// CTRL-173: the raw (unnormalised) reference the measurement sinks read (att_err_ref.rs ref_quat;
		// identity on the LEVEL reference).
		float4 ref_raw = float4(1.0f, 0.0f, 0.0f, 0.0f);
		if (P.att_ref_on != 0u)
		{
			ref_raw = TRK ? tilt_ref_quat_track(xpos, ypos, vxh, vyh, ep_vert, trk_base, t + 1u, P)
			              : tilt_ref_quat(xpos, ypos, vxh, vyh, P);
			tgt = q_norm(ref_raw);
		}
		if (AIN)
		{
			ain_tilt_s += ain_tilt(ref_raw, q);
			ain_tilt_n += 1u;
			ain_axis_record(ain_ax, ain_cnt, t >= tail_start, ref_raw, q, ain_fed);
		}
		float err = ain_angle(tgt, q); // CTRL-176: attitude_error's angle_rel
		// CTRL-151: the hold wobble's window sample — controller::quat_to_euler_f64 (q = (w, x, y, z)
		// in .xyzw) minus the G5 hold reference.
		if (WOB && t >= tail_start)
		{
			float2 rp_ref = (P.att_ref_on != 0u) ? det_euler(ref_raw).xy : float2(0.0f, 0.0f); // CTRL-176: the err reference's own angles
			// CTRL-173 (ABI 114): the det euler (cpu_score's wobble sample twin, f32).
			float3 eu_ = det_euler(q);
			float roll_t = eu_.x, pitch_t = eu_.y;
			uint wi = wob_base + (t - tail_start) * 2u;
			out_effort[wi] = roll_t - rp_ref.x;
			out_effort[wi + 1u] = pitch_t - rp_ref.y;
		}
		cum_reward += -(err * err);
		// SCOPE C STAGE 1 reward term — twin of compute_reward_stage1. Guarded so
		// lambda_alt == 0 adds nothing at all (bit-identical attitude-only reward).
		if (P.translation_on != 0u && P.lambda_alt != 0.0f)
		{
			float alt_err_now = P.target_altitude - zpos;
			cum_reward += -(P.lambda_alt * alt_err_now * alt_err_now);
		}
		// SCOPE C STAGE 2 reward term — twin of compute_reward_stage2's radial
		// penalty. Guarded so lambda_pos == 0 adds nothing at all.
		// CTRL-101: the horizontal position relative to the reference row (hold: the
		// position itself — sim.horiz_offset twin).
		float hx_ = TRK ? (xpos - pref_x) : xpos;
		float hy_ = TRK ? (ypos - pref_y) : ypos;
		// CTRL-147: the SimpleFlight return's post-step sample (sf_reward.rs SfEpisode::post_step).
		if (SF && P.translation_on != 0u && sf_alive)
		{
			float az_ = P.target_altitude - zpos;
			float sf_dxy2 = hx_ * hx_ + hy_ * hy_;
			float d_ = sqrt(sf_dxy2 + az_ * az_); // the tracking sink's own e3 expression
			bool bad_ = !isfinite(omega.x) || !isfinite(omega.y) || !isfinite(omega.z)
			            || fabs(omega.x) > 50.0f || fabs(omega.y) > 50.0f || fabs(omega.z) > 50.0f
			            || !isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z) || !isfinite(q.w);
			bool lost_ = !isfinite(d_) || d_ > SF_RESET_THRES_M || bad_;
			bool boundary_ = (P.action_repeat <= 1u) || ((t + 1u) % P.action_repeat == 0u) || (t + 1u == P.steps);
			if (lost_)
				sf_alive = false;
			if (sf_pending && (lost_ || boundary_))
			{
				float up_z_ = 1.0f - 2.0f * (q.y * q.y + q.z * q.z); // q = (w, x, y, z) in .xyzw
				float r_ = sf_reward(d_, up_z_, omega.z, sf_du, sf_first);
				sf_ret += isfinite(r_) ? r_ : 0.0f;
				sf_paid += 1u;
				sf_pending = false;
			}
		}
		if (P.translation_on != 0u && P.lambda_pos != 0.0f)
		{
			cum_reward += -(P.lambda_pos * (hx_ * hx_ + hy_ * hy_));
		}
		// STAGE 1+2 metric: 3D Euclidean position error, accumulated every step.
		// With x=y frozen (stage 1) this is |alt err|; translation off ⇒ 0.
		if (P.translation_on != 0u)
		{
			float ae_ = P.target_altitude - zpos;
			float pos3d_ = sqrt(hx_ * hx_ + hy_ * hy_ + ae_ * ae_);
			// CTRL-173: the track-fail sample (TrackFailAcc::sample on d = (−hx, −hy, ae)) and pos (succ).
			if (AIN)
			{
				float fx = -hx_, fy = -hy_;
				float e3 = sqrt(fx * fx + fy * fy + ae_ * ae_);
				if (!isfinite(e3) || e3 > P.ain_fail_m)
					ain_lost = true;
				ain_pos_s += pos3d_;
				ain_pos_n += 1u;
			}
			// CTRL-101: the per-episode tracking sink (ref_table.rs TrackEpisode::sample, f32).
			if (TRK && trk_alive)
			{
				float dxy2 = hx_ * hx_ + hy_ * hy_;
				float e3 = sqrt(dxy2 + ae_ * ae_);
				if (!isfinite(e3) || e3 > P.trk_crash_m)
				{
					trk_alive = false;
					trk_s[4] = 1.0f;
					trk_s[5] = (float)(t + 1u);
					if (MIS) // CTRL-146: the D7 sample ends the mission record (no sample)
						out_effort[mis_base + t * 3u] = as_type<float>(MIS_END_BITS);
				}
				else
				{
					if (MIS) // CTRL-146: an accepted sample — the sink's own operands
					{
						out_effort[mis_base + t * 3u] = hx_;
						out_effort[mis_base + t * 3u + 1u] = hy_;
						out_effort[mis_base + t * 3u + 2u] = ae_;
					}
					if (t + 1u > P.trk_w0)
					{
						trk_s[0] += e3 * e3;
						trk_s[1] += dxy2;
						trk_s[2] += sqrt(dxy2);
						trk_s[3] = max(trk_s[3], e3);
						trk_s[6] += 1.0f;
						trk_s[7] += e3; // ABI 94 (MEDxyz): Σe3
					}
				}
			}
			sum_poserr += pos3d_;
			if (t >= tail_start)
			{
				tail_pos += pos3d_;
				tail_dz += fabs(ae_);
			}
			// 15/08/2026: the VERTICAL component on its own. pos_err alone cannot
			// be decomposed, so a drifting run could not be told apart from a
			// falling one. The rivals have had this column since chunk D.
			sum_alterr += fabs(ae_);
			// ABI 32 (Luiz 31/10): the HORIZONTAL components on their own too —
			// mean |dx|, |dy| (target = origin), alongside |dz| = alt.
			sum_dx += fabs(hx_);
			sum_dy += fabs(hy_);
		}
		sum_err += err;
		if (t >= tail_start)
		{
			tail_sum_err += err;
			tail_cnt += 1u;
		}
		else if (t >= mid_start)
		{
			mid_sum_err += err;
			mid_cnt += 1u;
		}

		// --- Transient-speed metrics (single pass) ---
		float t_s = (float)t * P.dt;
		if (init_err < 0.0f)
		{
			init_err = err;
			band_rel = 0.05f * init_err;
		}
		iae += err * P.dt;
		ise += err * err * P.dt;
		itae += t_s * err * P.dt;
		if (!rise_done && err <= 0.10f * init_err)
		{
			rise_s = t_s;
			rise_done = true;
		}
		if (err >= band_abs)
			last_exc_abs = t_s + P.dt;
		if (err >= band_rel)
			last_exc_rel = t_s + P.dt;

		steps = t + 1u;
	}

	uint idx = g * P.num_episodes + e;
	out_reward[idx] = cum_reward;
	out_sumerr[idx] = sum_err;
	out_steps[idx] = steps;
	out_diverged[idx] = diverged;
	out_jerk[idx] = jerk_count > 0u ? (sum_jerk / (float)jerk_count) : 0.0f;
	// Widened 14/08/2026, again 15/08/2026 (buffer table is full at 31 slots):
	// slot 0 = effort, slot 1 = mean 3D position error (m), slot 2 = mean
	// |altitude error| (m). Slots 1-2 are 0 when translation is off.
	// Widened again 31/10/2026 (ABI 32): slots 3-4 = mean |x|, mean |y| (m).
	// Widened again 14/11/2026 (ABI 51): slots 5-6 = the hold-window (t >= tail_start)
	// mean 3-D position error and mean |dz| (m). An episode that never reached the
	// window writes HOLD_NOT_REACHED (−1, impossible for a mean of magnitudes) and the
	// host leaves it out — the rival scorers' convention ("episodes that reached the
	// window"); the fails are counted in their own column.
	out_effort[idx * 8u] = steps > 0u ? (sum_effort / (float)steps) : 0.0f;
	out_effort[idx * 8u + 1u] = steps > 0u ? (sum_poserr / (float)steps) : 0.0f;
	out_effort[idx * 8u + 2u] = steps > 0u ? (sum_alterr / (float)steps) : 0.0f;
	out_effort[idx * 8u + 3u] = steps > 0u ? (sum_dx / (float)steps) : 0.0f;
	out_effort[idx * 8u + 4u] = steps > 0u ? (sum_dy / (float)steps) : 0.0f;
	out_effort[idx * 8u + 5u] = tail_cnt > 0u ? (tail_pos / (float)tail_cnt) : -1.0f;
	out_effort[idx * 8u + 6u] = tail_cnt > 0u ? (tail_dz / (float)tail_cnt) : -1.0f;
	// Widened again 19/11/2026 (ABI 60): slot 7 = the mid-window mean err (rad); an episode
	// that ended before the hold window falls back to its whole-episode mean
	// (cpu_score::mid_episode_mean twin).
	out_effort[idx * 8u + 7u] = (tail_cnt > 0u && mid_cnt > 0u) ? (mid_sum_err / (float)mid_cnt)
																															: (steps > 0u ? sum_err / (float)steps : 0.0f);
	// CTRL-101: the TRK_SINK-float tracking sink after the whole 8-slot effort block (the buffer
	// table is full) — [Σe3², Σexy², Σexy, max e3, crashed, crash step (−1), n_W, Σe3 (ABI 94)].
	if (TRK)
		for (uint j = 0u; j < TRK_SINK; j++)
			out_effort[P.num_genomes * P.num_episodes * 8u + idx * TRK_SINK + j] = trk_s[j];
	if (AIN)
	{
		for (uint j = 0u; j < 16u; j++)
			out_effort[ain_base + j] = ain_ax[j];
		out_effort[ain_base + 16u] = (float)ain_cnt[0];
		out_effort[ain_base + 17u] = (float)ain_cnt[1];
		out_effort[ain_base + 18u] = (ain_lost || diverged != 0u) ? 1.0f : 0.0f;
		out_effort[ain_base + 19u] = ain_tilt_s;
		out_effort[ain_base + 20u] = (float)ain_tilt_n;
		out_effort[ain_base + 21u] = ain_pos_s;
		out_effort[ain_base + 22u] = (float)ain_pos_n;
	}
	if (XP)
	{
		float xo[XP_OUT] = {q.x, q.y, q.z, q.w, omega.x, omega.y, omega.z, xpos, ypos, zpos, vxh, vyh, vz,
		                    sf_body.x, sf_body.y, sf_body.z, xp_alt_s, (float)xp_alt_n};
		for (uint j = 0u; j < XP_OUT; j++)
			out_effort[xp_base + j] = xo[j];
	}
	out_mono[idx] = mono_last;
	// Diverged before reaching the tail window → no settled samples; fall back to
	// the whole-episode mean (already a failing episode, just keep it finite).
	out_steady[idx] = tail_cnt > 0u ? (tail_sum_err / (float)tail_cnt)
																	: (steps > 0u ? sum_err / (float)steps : 0.0f);
	// Transient times: a diverged episode never settles → worst-case sentinels so
	// its late error blow-up can't fool last-excursion into a "fast" settle.
	if (diverged != 0u)
	{
		out_rise[idx] = full_dur;
		out_settleab[idx] = full_dur;
		out_settlere[idx] = full_dur;
	}
	else
	{
		out_rise[idx] = rise_s;
		out_settleab[idx] = min(last_exc_abs, full_dur);
		out_settlere[idx] = min(last_exc_rel, full_dur);
	}
	out_itae[idx] = itae;
	out_iae[idx] = iae;
	out_ise[idx] = ise;
	if (SF) // CTRL-147: [return, decisions paid]
	{
		out_effort[sf_base] = sf_ret;
		out_effort[sf_base + 1u] = (float)sf_paid;
	}
}

// =============================================================================
// controller_train — GPU port of WnnController::split_retrain_output (the LIVE
// production output trainer under WNN_STATE_SPLIT=1). ONE THREAD = ONE GENOME:
// the thread replays that genome's recorded gated trajectories (gyro/accel/target
// + PID target PWM) IN ORDER through the shared forward (forward_state +
// out_neuron_addr, frozen state cells), and NUDGES the output cells toward the PID
// target via the marker-FSM table (find_or_claim_slot + slot_nudge from
// marker_slots.metal). Thread-per-genome ⇒ a genome's output table has a single
// writer ⇒ the clamped nudge order matches the CPU exactly ⇒ BIT-EXACT parity
// with split_retrain_output (slot_nudge == nudge_toward = clamp(cur±1,0,3)).
// Occupancy is num_genomes; P2 escalates to (genome,episode)+OI for the rest.
//
// ⚠ HOST CONTRACT: out_values must be pre-initialized to EMPTY=2 (QSR WEAK_TRUE).
// This is NOT the IDS QUAD baseline (WEAK_FALSE=1); the controller's untrained cell
// is the NEUTRAL_DECODE=0.75 HOVER sentinel (controller.rs:40) — an untrained motor
// bank must hover, not bleed throttle. The CPU nudges a fresh cell from read_cell=2,
// so slot_nudge(2,…)=clamp(2±1,0,3) matches exactly. Init to 1 breaks parity AND hover.
//
// Layout: per genome g there are ep_count[g] episodes starting at ep_base[g] in
// the flat episode arrays; episode j has step_count[j] steps starting at
// step_base[j] in the flat per-step arrays (gyros/accels/targets ×3, pid_pwms ×4).
// The output marker table is per (genome, out-neuron): region
// [slot_off[g*num_out+n] .. +slot_cap[g*num_out+n]) in the flat markers/keys/values.
// =============================================================================
struct TrainParams
{
	uint num_genomes;
	uint n_state;
	uint sbpn;
	uint obpn;
	uint num_motors;
	uint levels;
	uint bpf;
	uint window;
	uint frame_bits;
	uint sensor_total;
	uint num_features;
	uint obs_tilt_p;
	uint obs_tilt_i;
	uint obs_peraxis_p;
	uint obs_peraxis_i;
	uint obs_peraxis_yaw;
	uint obs_pwm;
	uint obs_yaw_err;		// yaw-anchor: clean scalar channel
	uint obs_yaw_err_i; // yaw-anchor: leaky integral
	float integral_leak;
	float integral_scale;
	float dt; // yaw-anchor: gyro-z integration step
	uint decouple_outputs;
	uint delta_control; // mirror: split_retrain_output uses output_decode_target regardless
	uint selective;			// selective_output: skip output nudge where state is all-zero
	float target0;
	float target1;
	float target2;
	// Action-repeat N (arm R): the trainer re-forward must apply the SAME
	// decision mask as deploy, or trained addresses diverge from deploy's (the
	// +55pp mode-mismatch class). APPENDED at the END — layout must match the
	// Rust TrainParams exactly.
	uint action_repeat;
	// Memory mode (ABI 12): decode/fire-bit/nudge semantics. APPENDED at END.
	uint memory_mode;
	uint output_decode; // ABI: WNN_DECODE_* topology, appended at END
	// L1 d̂ observer (06/08/2026) — APPENDED at END of BOTH TrainParams structs.
	uint dhat_on;
	float dhat_b[3];
	float dhat_l_gain;
	// ARM D (14/08/2026) — appended at END of BOTH TrainParams structs.
	uint out_full_window;
	uint frame_stride;
	// TARGET-LEVELS redundancy (16/08/2026) — appended at END of BOTH structs.
	// 0 or >= levels = legacy. See bank_decode::map_target_level (CPU twin).
	uint target_levels;
	// Stale-altitude-features fix (11/09/2026) — appended at END of BOTH structs
	// in lockstep (metal_controller.rs TrainParams). The replay kernels now carry
	// the vertical/horizontal flags and read the per-step observation buffers.
	uint obs_collective_cmd, obs_alt_err, obs_vz;
	uint obs_pos_err_xy, obs_vel_xy;
	// ABI 32 (obs_att_estimator), appended in lockstep with the Rust twin: the
	// replay kernels read the recorded attitude-estimate stream (att_up_rec).
	uint att_est_on;
	// CTRL-40 (ABI 43), appended in lockstep with the Rust TrainParams: the replay
	// re-applies the RECORDED values of the student's applied-actuator inputs (the
	// CPU replay_obs twin): cas_* = the CTRL-38 cascade blocks (written into the
	// sensors tail before the forward), and the motor-level d̂ (dhat_on above) from
	// dhat_rec — injected by seeding the observer state with have_last = false, so
	// derive_features' own d̂ block emits the recorded value without an update.
	uint cas_rate_i;
	uint cas_dhat;
	// CTRL-48 (ABI 45), appended in lockstep: the residual block, recomputed from the
	// SAME recorded six values (cas_rec) as the CPU replay.
	uint cas_resid;
	float cas_resid_inv_a[3];
	float cas_resid_w[3];
	// CTRL-46 (ABI 46), appended in lockstep: the replay writes the RECORDED Mahony-bias
	// prediction (abp_rec) into the sensors' last two slots (the CPU replay_obs twin).
	uint abp_on;
	// ARM 3 (12/11/2026), appended in lockstep: the yaw-integral leak (Params twin).
	float yaw_integral_leak;
	// L1 of block 10 (ABI 51), appended in lockstep: the tilt-reference, bias-corrected
	// roll / pitch error, recomputed from the streams the replay already re-applies
	// (horiz_obs, att_up_rec, abp_rec) — nothing new is recorded. 0 ⇒ off.
	uint tre_on;
	float tre_bxy;
	float tre_omega;
	float tre_zeta;
	float tre_max_tilt;
	// L2y of block 10 (ABI 51), appended in lockstep: the yaw error measured against the
	// trim-shifted target, target2 − yte_kappa·cresid_z (yaw_trim_err.rs twin). cresid_z is
	// the residual block's last slot. 0 ⇒ target − heading.
	uint yte_on;
	float yte_kappa;
	// L2y' of block 10 (ABI 52), appended in lockstep: κ of the proportional-only yaw
	// shift (read only by the FC_YAW_TRIM_P specialization).
	float ytp_kappa;
	// Lever 1 (ABI 55), appended in lockstep: the anchored yaw heading follows the
	// student's own Mahony quaternion (score: live filter; train/record: yh_rec). 0 ⇒ off.
	uint yfe_on;
	// ABI 62 (CTRL-69), appended in lockstep: rate-I's emitted axes and the rate-error
	// block's (0 = off); the replay writes the recorded rate-error values, which the host
	// appends to the cas_rec buffer at float offset cas_rerr_off (total_steps*6) — the
	// train kernel has no free buffer slot (Metal caps them at 31). FC_RATE_LOOP_OBS only.
	uint cas_rate_i_mask;
	uint cas_rerr_mask;
	uint cas_rerr_off;
	// ABI 64 (CTRL-80, --obs-yaw-lead), appended in lockstep: τ of the yaw LEAD input
	// (read only by the FC_YAW_LEAD specialization).
	float ylead_tau;
	// ABI 78 (CTRL-101), appended in lockstep, read only under FC_TRACK(12): the tracking rows
	// (count, ev on, ar on) and where the recorded reference stream sits in the horiz_obs
	// buffer (float offset = total_steps × 4; [ev_x, ev_y, ar_x, ar_y] per step).
	uint trk_n;
	uint trk_ev;
	uint trk_ar;
	uint trk_ref_off;
	// CTRL-131/132 (ABI 86), appended in lockstep with the Rust twin, read only under
	// FC_XTAIL(13): the extra tail rows (tail_extra.rs) — their count (inside trk_n: the block
	// sits after the tracking rows), the position-error integral (on, leak, 1 − leak) and the
	// outer twins (count, source slots).
	uint xt_n;
	uint xt_posi;
	float xt_leak;
	float xt_gain;
	uint xt_twin_n;
	uint xt_src[16]; // ABI 101: == tail_extra::MAX_TWINS (was 12)
	// CTRL-144 arm B (ABI 88), appended in lockstep with the Rust twin, read only under FC_XTAIL(13):
	// 1 => the fz_err row (the law's shape is tre_*: the student's own tilt law).
	uint xt_fz;
};

// Mirror of WnnController::output_decode_target (controller.rs): map a per-motor
// ABSOLUTE commit target into the [0,1] raw-decode target. Absolute + decouple +
// torque bank (m>=1) inverts the (raw-0.5)*2 decode → raw = τ/2+0.5; else clamp.
inline float odt_train(uint motor, float target, constant TrainParams &P)
{
	if (P.delta_control == 0u && P.decouple_outputs != 0u && motor >= 1u)
		return clamp(target * 0.5f + 0.5f, 0.0f, 1.0f);
	return clamp(target, 0.0f, 1.0f);
}

// CTRL-40: before a replay step's derive_features — the recorded applied-actuator
// inputs (twin of controller.rs apply_replay_obs → compute_features): the motor d̂
// value via the observer state (have_last = false ⇒ derive_features emits dhat[]
// as-is, no update) and the cascade blocks into the sensors TAIL (derive_features
// fills only [NUM_FEATURES, num_features − n_cas)). Kept OUT of derive_features:
// the default score pipeline's codegen is sensitive to that function (CTRL-38).
inline void replay_applied_inputs(constant TrainParams &P, uint s, device const float *dhat_rec,
																	device const float *cas_rec, thread float *sensors,
																	thread float *dhat, thread bool &dhat_have_last)
{
	if (P.dhat_on != 0u)
	{
		for (uint a = 0u; a < 3u; a++)
			dhat[a] = dhat_rec[s * 3u + a];
		dhat_have_last = false;
	}
	uint fi = trk_tail(P.num_features, P.trk_n) - 2u * P.abp_on
						- (RLO ? (P.cas_rate_i * popcount(P.cas_rate_i_mask) + popcount(P.cas_rerr_mask) + 3u * (P.cas_dhat + P.cas_resid))
									 : 3u * (P.cas_rate_i + P.cas_dhat + P.cas_resid));
	if (P.cas_rate_i != 0u)
		for (uint a = 0u; a < 3u; a++)
			if (!RLO || ((P.cas_rate_i_mask >> a) & 1u) != 0u)
				sensors[fi++] = cas_rec[s * 6u + a];
	// ABI 62: the recorded rate-error three (ReplayObs.rate_err; cas_rec tail), the mask's axes.
	if (RLO && P.cas_rerr_mask != 0u)
		for (uint a = 0u; a < 3u; a++)
			if (((P.cas_rerr_mask >> a) & 1u) != 0u)
				sensors[fi++] = cas_rec[P.cas_rerr_off + s * 3u + a];
	if (P.cas_dhat != 0u)
		for (uint a = 0u; a < 3u; a++)
			sensors[fi++] = cas_rec[s * 6u + 3u + a];
	// CTRL-48 a3 from the same recorded six (CasResidual::of).
	if (P.cas_resid != 0u)
		for (uint a = 0u; a < 3u; a++)
			sensors[fi++] = cas_rec[s * 6u + 3u + a] * P.cas_resid_inv_a[a] + P.cas_resid_w[a] * cas_rec[s * 6u + a];
}

kernel void controller_train(
		device const int *state_conns [[buffer(0)]],
		device const int *output_conns [[buffer(1)]],
		device const ulong *state_keys [[buffer(2)]],
		device const uchar *state_vals [[buffer(3)]],
		device const uint *state_off [[buffer(4)]],
		device const uint *state_cnt [[buffer(5)]],
		device const float *thresholds [[buffer(6)]],
		device const uint *ep_base [[buffer(7)]],			// [num_genomes] first episode idx
		device const uint *ep_count [[buffer(8)]],		// [num_genomes]
		device const uint *step_base [[buffer(9)]],		// [num_episodes] first step idx
		device const uint *step_count [[buffer(10)]], // [num_episodes]
		device const float *gyros [[buffer(11)]],			// [total_steps*3]
		device const float *accels [[buffer(12)]],		// [total_steps*3]
		device const float *targets [[buffer(13)]],		// [total_steps*3]
		device const float *pid_pwms [[buffer(14)]],	// [total_steps*4]
		device atomic_uint *out_markers [[buffer(15)]],
		device ulong *out_keys [[buffer(16)]],
		device atomic_uint *out_values [[buffer(17)]],
		device const uint *slot_off [[buffer(18)]], // [num_genomes*num_out]
		device const uint *slot_cap [[buffer(19)]], // [num_genomes*num_out]
		constant TrainParams &P [[buffer(20)]],
		device uint *out_writes [[buffer(21)]],		 // [num_genomes] cells touched (diagnostic)
		device const float *init_q [[buffer(22)]], // yaw-anchor: per-episode q0 [num_episodes*4]
		device const float *vert_obs [[buffer(23)]], // stale-altitude-features fix: [total_steps*3]
		device const float *horiz_obs [[buffer(24)]], // [total_steps*4]
		device const float *pwm_dev_rec [[buffer(25)]], // obs_pwm replay fix: pwm FEATURE values [total_steps*4]
		device const float *att_up_rec [[buffer(26)]],  // ABI 32: attitude-estimate "up" [total_steps*3]
		device const float *dhat_rec [[buffer(27)]],    // CTRL-40: motor d̂ values [total_steps*3]
		device const float *cas_rec [[buffer(28)]],     // CTRL-40: cascade blocks [total_steps*6] (+ ABI 62 rate error [total_steps*3])
		device const float *abp_rec [[buffer(29)]],     // CTRL-46: bias prediction [total_steps*2]
		device const float *yh_rec [[buffer(30)]],      // ABI 55: Mahony heading [total_steps]
		uint gid [[thread_position_in_grid]])
{
	uint g = gid;
	if (g >= P.num_genomes)
		return;

	uint num_out = P.num_motors * P.levels;
	uint g_state_base = g * P.n_state;
	ulong conn_state_g = (ulong)g * (ulong)P.n_state * (ulong)P.sbpn;
	ulong conn_out_g = (ulong)g * (ulong)num_out * (ulong)P.obpn;
	uint g_out_slot_base = g * num_out;

	uchar prev_state[MAX_STATE_NEURONS];
	uchar new_state[MAX_STATE_NEURONS];
	float ring[MAX_RING_FLOATS];
	float integ[MAX_INTEGRALS];
	float pwm_acc[MAX_ROTORS]; // obs_pwm reads [0..num_motors) — N>4 safe
	uint writes = 0u;

	// Forward-only param view for the shared forward_state / out_neuron_addr.
	FwdParams F = {P.num_features, P.window, P.n_state, P.sbpn, P.obpn, P.bpf,
								 P.frame_bits, P.sensor_total, P.num_motors,
								 P.obs_tilt_p, P.obs_tilt_i, P.obs_peraxis_p, P.obs_peraxis_i, P.obs_peraxis_yaw, P.obs_pwm,
								 P.obs_yaw_err, P.obs_yaw_err_i,
								 P.dhat_on, P.dhat_b[0], P.dhat_b[1], P.dhat_b[2], P.dhat_l_gain,
								 // stage 1: flags from P; the per-step vertical obs is refreshed
								 // in-loop from the recorded vert_obs buffer (stale-altitude fix).
								 P.obs_collective_cmd, P.obs_alt_err, P.obs_vz,
								 0.0f, 0.0f, 0.0f,
								 // stage 2: same, from horiz_obs.
								 P.obs_pos_err_xy, P.obs_vel_xy,
								 0.0f, 0.0f, 0.0f, 0.0f,
								 P.out_full_window, P.frame_stride,
								 P.integral_leak, P.integral_scale, P.target0, P.target1, P.target2, P.dt,
								 P.memory_mode, P.output_decode};
	F.yaw_integral_leak = P.yaw_integral_leak; // ARM 3
	// CTRL-131/132 (ABI 86): the extra tail rows' parameters (FC_XTAIL only).
	if (XT)
	{
		F.xt_n = P.xt_n;
		F.xt_posi = P.xt_posi;
		F.xt_leak = P.xt_leak;
		F.xt_gain = P.xt_gain;
		F.xt_twin_n = P.xt_twin_n;
		for (uint j = 0u; j < 16u; j++) // ABI 101: xt_src[16]
			F.xt_src[j] = P.xt_src[j];
		F.xt_fz = P.xt_fz; // CTRL-144 B (ABI 88)
		F.xt_fz_bxy = P.tre_bxy;
		F.xt_fz_omega = P.tre_omega;
		F.xt_fz_zeta = P.tre_zeta;
	}
	if (YTP) // L2y' (ABI 52): the cascade residual's last slot is cresid_z
	{
		F.ytp_kappa = P.ytp_kappa;
		F.ytp_cres = trk_tail(P.num_features, P.trk_n) - 2u * P.abp_on - 1u;
	}
	if (YLEAD) // ABI 64 (CTRL-80): τ of the yaw LEAD input
		F.ylead_tau = P.ylead_tau;
	if (TRK) // ABI 78 (CTRL-101): the tracking rows (the replay re-applies the recorded stream)
	{
		F.trk_n = P.trk_n;
		F.trk_ev = P.trk_ev;
		F.trk_ar = P.trk_ar;
	}

	uint E = ep_count[g];
	for (uint ej = 0u; ej < E; ej++)
	{
		uint ep = ep_base[g] + ej;
		// reset(): hover state, empty window, zero integrals/yaw, hover accumulator.
		for (uint n = 0u; n < P.n_state; n++)
			prev_state[n] = 0u;
		uint filled = 0u;
		uint pushes = 0u; // frame-stride tick source (twin of controller.rs frame_pushes)
		for (uint k = 0u; k < MAX_INTEGRALS; k++)
			integ[k] = 0.0f;
		// Yaw-anchored ⇒ seed heading to this episode's true initial yaw from init_q
		// (train/record have no live q0; they replay traces). Same yaw_from_quat as score.
		float yaw_heading = (P.obs_yaw_err != 0u || P.obs_yaw_err_i != 0u)
														? yaw_from_quat(float4(init_q[ep * 4 + 0], init_q[ep * 4 + 1], init_q[ep * 4 + 2], init_q[ep * 4 + 3]))
														: 0.0f;

		// L1 d̂ observer — per-episode state, zeroed exactly like integ[] (controller.rs reset()).
		float dhat[3] = {0.0f, 0.0f, 0.0f};
		float dhat_last_gyro[3] = {0.0f, 0.0f, 0.0f};
		bool dhat_have_last = false;
		for (uint m = 0u; m < MAX_ROTORS; m++)
			pwm_acc[m] = (P.decouple_outputs != 0u && m >= 1u) ? 0.0f : 0.5f;

		uint T = step_count[ep];
		uint sbase = step_base[ep];
		for (uint t = 0u; t < T; t++)
		{
			uint s3 = (sbase + t) * 3u;
			uint s4 = (sbase + t) * 4u;
			float sensors[MAX_FEATURES];
			sensors[0] = gyros[s3 + 0];
			sensors[1] = gyros[s3 + 1];
			sensors[2] = gyros[s3 + 2];
			sensors[3] = accels[s3 + 0];
			sensors[4] = accels[s3 + 1];
			sensors[5] = accels[s3 + 2];
			sensors[6] = targets[s3 + 0];
			sensors[7] = targets[s3 + 1];
			sensors[8] = targets[s3 + 2];
			// Stale-altitude-features fix: re-apply THIS step's recorded observation
			// before derive_features, exactly as the rollout set it before step().
			{
				const uint s4o = (s3 / 3u) * 4u;
				F.vert_collective_cmd = vert_obs[s3 + 0];
				F.vert_alt_err = vert_obs[s3 + 1];
				F.vert_vz = vert_obs[s3 + 2];
				F.horiz_err_x = horiz_obs[s4o + 0];
				F.horiz_err_y = horiz_obs[s4o + 1];
				F.horiz_vx = horiz_obs[s4o + 2];
				F.horiz_vy = horiz_obs[s4o + 3];
				// CTRL-101: the recorded reference observation (ReplayObs.ref_obs) into F and the tail.
				if (TRK)
				{
					const uint r4 = P.trk_ref_off + s4o;
					trk_apply(sensors, F, float4(horiz_obs[r4 + 0u], horiz_obs[r4 + 1u], horiz_obs[r4 + 2u], horiz_obs[r4 + 3u]));
				}
				// obs_pwm replay fix: load the recorded pwm FEATURE values (accumulator −
				// anchor, as deploy computed them) into the feature source — the replay
				// never runs decode and has no per-episode anchor. Only when the feature
				// is on — obs_pwm-off stays bit-identical.
				if (P.obs_pwm != 0u)
				{
					for (uint m = 0u; m < P.num_motors && m < 4u; ++m)
						pwm_acc[m] = pwm_dev_rec[s4o + m];
				}
				// ABI 32: the recorded attitude estimate (no live filter in a replay).
				if (P.att_est_on != 0u)
				{
					F.att_est_on = 1u;
					F.att_up_x = att_up_rec[s3 + 0];
					F.att_up_y = att_up_rec[s3 + 1];
					F.att_up_z = att_up_rec[s3 + 2];
				}
				// Lever 1 (ABI 55): the recorded Mahony heading (no live filter in a replay).
				if (P.yfe_on != 0u)
				{
					F.yfe_on = 1u;
					F.yfe_yaw = yh_rec[s3 / 3u];
				}
			}
			if (P.dhat_on != 0u || P.cas_rate_i != 0u || P.cas_dhat != 0u || P.cas_resid != 0u || (RLO && P.cas_rerr_mask != 0u))
				replay_applied_inputs(P, s3 / 3u, dhat_rec, cas_rec, sensors, dhat, dhat_have_last);
			// L2y of block 10: the trim-shifted yaw target from the replayed residual.
			if (P.yte_on != 0u)
				F.target2 = P.target2 - P.yte_kappa * sensors[trk_tail(P.num_features, P.trk_n) - 2u * P.abp_on - 1u];
			// CTRL-46: the recorded bias prediction into the sensors' tail.
			if (P.abp_on != 0u)
			{
				sensors[trk_tail(P.num_features, P.trk_n) - 2u] = abp_rec[(s3 / 3u) * 2u];
				sensors[trk_tail(P.num_features, P.trk_n) - 1u] = abp_rec[(s3 / 3u) * 2u + 1u];
				// L1 of block 10: the effective targets from the recorded streams.
				if (P.tre_on != 0u)
					tilt_ref_err_target(F, P.target0, P.target1, sensors, P.tre_bxy, P.tre_omega, P.tre_zeta, P.tre_max_tilt);
			}

			// Action-repeat hold: accumulators tick; no ring push / forward /
			// nudge (deploy reads NO addresses on hold steps). prev_state unchanged.
			// Mirrors CPU split_retrain_output's hold branch.
			if (P.action_repeat > 1u && (t % P.action_repeat != 0u))
			{
				derive_features(sensors, F, integ, yaw_heading, pwm_acc, /*dhat-guarded*/ pwm_acc, dhat, dhat_last_gyro, dhat_have_last);
				continue;
			}

			forward_state(sensors, F, ring, filled, pushes, integ, yaw_heading,
										pwm_acc, /*pwm_applied: train is dhat-guarded*/ pwm_acc,
										dhat, dhat_last_gyro, dhat_have_last, prev_state, state_conns, conn_state_g, state_keys, state_vals,
										state_off, state_cnt, g_state_base, thresholds, new_state);

			// selective_output: skip nudges where the recurrent state is all-zero
			// (preserve the hover-hold default), but still advance prev_state.
			bool state_active = false;
			for (uint n = 0u; n < P.n_state; n++)
				if (wnn_fire_bit((uint)new_state[n], P.memory_mode))
				{
					state_active = true;
					break;
				}
			if (P.selective != 0u && !state_active)
			{
				for (uint n = 0u; n < P.n_state; n++)
					prev_state[n] = new_state[n];
				continue;
			}

			for (uint n = 0u; n < num_out; n++)
			{
				uint motor = n / P.levels;
				uint level_idx = n % P.levels;
				ulong addr = out_neuron_addr(n, sensors, new_state, ring, filled, output_conns, conn_out_g, thresholds, F);
				float p = odt_train(motor, pid_pwms[s4 + motor], P);
				uint2 vl = wnn_map_target_level(level_idx, P.levels, P.target_levels, P.output_decode);
				bool target_true = wnn_bank_target_bit(p, vl.x, vl.y, P.output_decode);
				uint gn = g_out_slot_base + n;
				uint slot = find_or_claim_slot(out_markers, out_keys, slot_off[gn], slot_cap[gn], addr);
				if (slot != 0xFFFFFFFFu)
				{
					// The mode's sequential writer (marker_slots slot_nudge_cell):
					// 4-state nudge, else LastWrite. Was a literal TERNARY||BINARY
					// check that sent PLN through the QUAD nudge (CPU sets PLN).
					slot_nudge_cell(out_values, slot, target_true, P.memory_mode);
					writes += 1u;
				}
			}
			for (uint n = 0u; n < P.n_state; n++)
				prev_state[n] = new_state[n];
		}
	}
	out_writes[g] = writes;
}

// =============================================================================
// controller_record — GPU port of WnnController::split_record (P2). ONE THREAD =
// ONE (genome, episode): replays the recorded trajectory through the shared
// forward (forward_state, frozen state cells, now 1-bit-correct) and emits, per
// step, the records that scan_conflicts + the separator search consume:
//   rec_out_ins   : the output-layer INPUT bit vector  (frame_bits + state MSBs),
//                   packed — scan_conflicts buckets by this.
//   rec_state_ins : the state-layer INPUT bit vector    (sensor_total + state MSBs),
//                   packed — discriminative_walk / detect_accumulator read this.
//   rec_pwm       : the PID target PWM [4].
// Episodes are independent (each resets), so (genome,episode) parallel is safe;
// records are indexed by GLOBAL step = step_base[ep]+t (unique per step), so each
// record region has a single writer (plain |= into a zero-inited buffer). The
// in_state/in_out materialization mirrors split_record's own explicit loops (the
// CPU builds these separately from the address path too); parity guards equality.
// =============================================================================
inline void set_packed_bit(device uint *buf, uint base_word, uint pos)
{
	buf[base_word + (pos >> 5)] |= (1u << (pos & 31u));
}

kernel void controller_record(
		device const int *state_conns [[buffer(0)]],
		device const ulong *state_keys [[buffer(1)]],
		device const uchar *state_vals [[buffer(2)]],
		device const uint *state_off [[buffer(3)]],
		device const uint *state_cnt [[buffer(4)]],
		device const float *thresholds [[buffer(5)]],
		device const uint *ep_base [[buffer(6)]],
		device const uint *ep_count [[buffer(7)]],
		device const uint *step_base [[buffer(8)]],
		device const uint *step_count [[buffer(9)]],
		device const float *gyros [[buffer(10)]],
		device const float *accels [[buffer(11)]],
		device const float *targets [[buffer(12)]],
		device const float *pid_pwms [[buffer(13)]],
		device uint *rec_out_ins [[buffer(14)]],	 // [total_records * out_words]
		device uint *rec_state_ins [[buffer(15)]], // [total_records * state_words]
		device float *rec_pwm [[buffer(16)]],			 // [total_records * 4]
		constant TrainParams &P [[buffer(17)]],
		device const float *init_q [[buffer(18)]], // yaw-anchor: per-episode q0 [num_episodes*4]
		// Action-repeat: first RECORD index per episode (decision-space prefix sums,
		// host-computed). Records exist only at decision steps; at N=1 this equals
		// step_base and the layout is bit-identical to the pre-repeat kernel.
		device const uint *rec_base [[buffer(19)]], // [num_episodes]
		device const float *vert_obs [[buffer(20)]], // stale-altitude-features fix: [total_steps*3]
		device const float *horiz_obs [[buffer(21)]], // [total_steps*4]
		device const float *pwm_dev_rec [[buffer(22)]], // obs_pwm replay fix: pwm FEATURE values [total_steps*4]
		device const float *att_up_rec [[buffer(23)]],  // ABI 32: attitude-estimate "up" [total_steps*3]
		device const float *dhat_rec [[buffer(24)]],    // CTRL-40: motor d̂ values [total_steps*3]
		device const float *cas_rec [[buffer(25)]],     // CTRL-40: cascade blocks [total_steps*6] (+ ABI 62 rate error [total_steps*3])
		device const float *abp_rec [[buffer(26)]],     // CTRL-46: bias prediction [total_steps*2]
		device const float *yh_rec [[buffer(27)]],      // ABI 55: Mahony heading [total_steps]
		uint2 tid [[thread_position_in_grid]])
{
	uint g = tid.x, ej = tid.y;
	if (g >= P.num_genomes || ej >= ep_count[g])
		return;
	uint ep = ep_base[g] + ej;

	uint g_state_base = g * P.n_state;
	ulong conn_state_g = (ulong)g * (ulong)P.n_state * (ulong)P.sbpn;
	uint out_input_len = P.frame_bits + P.n_state;
	uint state_input_len = P.sensor_total + P.n_state;
	uint out_words = (out_input_len + 31u) / 32u;
	uint state_words = (state_input_len + 31u) / 32u;

	FwdParams F = {P.num_features, P.window, P.n_state, P.sbpn, P.obpn, P.bpf,
								 P.frame_bits, P.sensor_total, P.num_motors,
								 P.obs_tilt_p, P.obs_tilt_i, P.obs_peraxis_p, P.obs_peraxis_i, P.obs_peraxis_yaw, P.obs_pwm,
								 P.obs_yaw_err, P.obs_yaw_err_i,
								 P.dhat_on, P.dhat_b[0], P.dhat_b[1], P.dhat_b[2], P.dhat_l_gain,
								 // stage 1: flags from P; the per-step vertical obs is refreshed
								 // in-loop from the recorded vert_obs buffer (stale-altitude fix).
								 P.obs_collective_cmd, P.obs_alt_err, P.obs_vz,
								 0.0f, 0.0f, 0.0f,
								 // stage 2: same, from horiz_obs.
								 P.obs_pos_err_xy, P.obs_vel_xy,
								 0.0f, 0.0f, 0.0f, 0.0f,
								 P.out_full_window, P.frame_stride,
								 P.integral_leak, P.integral_scale, P.target0, P.target1, P.target2, P.dt,
								 P.memory_mode, P.output_decode};
	F.yaw_integral_leak = P.yaw_integral_leak; // ARM 3
	// CTRL-131/132 (ABI 86): the extra tail rows' parameters (FC_XTAIL only).
	if (XT)
	{
		F.xt_n = P.xt_n;
		F.xt_posi = P.xt_posi;
		F.xt_leak = P.xt_leak;
		F.xt_gain = P.xt_gain;
		F.xt_twin_n = P.xt_twin_n;
		for (uint j = 0u; j < 16u; j++) // ABI 101: xt_src[16]
			F.xt_src[j] = P.xt_src[j];
		F.xt_fz = P.xt_fz; // CTRL-144 B (ABI 88)
		F.xt_fz_bxy = P.tre_bxy;
		F.xt_fz_omega = P.tre_omega;
		F.xt_fz_zeta = P.tre_zeta;
	}
	if (YTP) // L2y' (ABI 52): the cascade residual's last slot is cresid_z
	{
		F.ytp_kappa = P.ytp_kappa;
		F.ytp_cres = trk_tail(P.num_features, P.trk_n) - 2u * P.abp_on - 1u;
	}
	if (YLEAD) // ABI 64 (CTRL-80): τ of the yaw LEAD input
		F.ylead_tau = P.ylead_tau;
	if (TRK) // ABI 78 (CTRL-101): the tracking rows (the replay re-applies the recorded stream)
	{
		F.trk_n = P.trk_n;
		F.trk_ev = P.trk_ev;
		F.trk_ar = P.trk_ar;
	}

	uchar prev_state[MAX_STATE_NEURONS];
	uchar new_state[MAX_STATE_NEURONS];
	float ring[MAX_RING_FLOATS];
	float integ[MAX_INTEGRALS];
	float pwm_acc[MAX_ROTORS]; // obs_pwm reads [0..num_motors) — N>4 safe
	for (uint n = 0u; n < P.n_state; n++)
		prev_state[n] = 0u;
	uint filled = 0u;
	uint pushes = 0u; // frame-stride tick source (twin of controller.rs frame_pushes)
	for (uint k = 0u; k < MAX_INTEGRALS; k++)
		integ[k] = 0.0f;
	// Yaw-anchored ⇒ seed heading to this episode's true initial yaw from init_q (VERBATIM, as the CPU
	// replay's reset takes it; CTRL-175).
	float yaw_heading = (P.obs_yaw_err != 0u || P.obs_yaw_err_i != 0u)
													? yaw_from_quat(float4(init_q[ep * 4 + 0], init_q[ep * 4 + 1], init_q[ep * 4 + 2], init_q[ep * 4 + 3]))
													: 0.0f;

	// L1 d̂ observer — per-episode state, zeroed exactly like integ[] (controller.rs reset()).
	float dhat[3] = {0.0f, 0.0f, 0.0f};
	float dhat_last_gyro[3] = {0.0f, 0.0f, 0.0f};
	bool dhat_have_last = false;
	for (uint m = 0u; m < MAX_ROTORS; m++)
		pwm_acc[m] = (P.decouple_outputs != 0u && m >= 1u) ? 0.0f : 0.5f;

	uint T = step_count[ep];
	uint sbase = step_base[ep];
	uint rbase = rec_base[ep];
	uint dec = 0u; // decision (record) index within this episode
	for (uint t = 0u; t < T; t++)
	{
		uint s3 = (sbase + t) * 3u;
		uint s4 = (sbase + t) * 4u;
		float sensors[MAX_FEATURES];
		sensors[0] = gyros[s3 + 0];
		sensors[1] = gyros[s3 + 1];
		sensors[2] = gyros[s3 + 2];
		sensors[3] = accels[s3 + 0];
		sensors[4] = accels[s3 + 1];
		sensors[5] = accels[s3 + 2];
		sensors[6] = targets[s3 + 0];
		sensors[7] = targets[s3 + 1];
		sensors[8] = targets[s3 + 2];
		// Stale-altitude-features fix: re-apply THIS step's recorded observation
		// before derive_features, exactly as the rollout set it before step().
		{
			const uint s4o = (s3 / 3u) * 4u;
			F.vert_collective_cmd = vert_obs[s3 + 0];
			F.vert_alt_err = vert_obs[s3 + 1];
			F.vert_vz = vert_obs[s3 + 2];
			F.horiz_err_x = horiz_obs[s4o + 0];
			F.horiz_err_y = horiz_obs[s4o + 1];
			F.horiz_vx = horiz_obs[s4o + 2];
			F.horiz_vy = horiz_obs[s4o + 3];
			// CTRL-101: the recorded reference observation (ReplayObs.ref_obs) into F and the tail.
			if (TRK)
			{
				const uint r4 = P.trk_ref_off + s4o;
				trk_apply(sensors, F, float4(horiz_obs[r4 + 0u], horiz_obs[r4 + 1u], horiz_obs[r4 + 2u], horiz_obs[r4 + 3u]));
			}
			// obs_pwm replay fix: load the recorded pwm FEATURE values (accumulator −
			// anchor, as deploy computed them) into the feature source — the replay
			// never runs decode and has no per-episode anchor. Only when the feature
			// is on — obs_pwm-off stays bit-identical.
			if (P.obs_pwm != 0u)
			{
				for (uint m = 0u; m < P.num_motors && m < 4u; ++m)
					pwm_acc[m] = pwm_dev_rec[s4o + m];
			}
			// ABI 32: the recorded attitude estimate (no live filter in a replay).
			if (P.att_est_on != 0u)
			{
				F.att_est_on = 1u;
				F.att_up_x = att_up_rec[s3 + 0];
				F.att_up_y = att_up_rec[s3 + 1];
				F.att_up_z = att_up_rec[s3 + 2];
			}
			// Lever 1 (ABI 55): the recorded Mahony heading (no live filter in a replay).
			if (P.yfe_on != 0u)
			{
				F.yfe_on = 1u;
				F.yfe_yaw = yh_rec[s3 / 3u];
			}
		}
		if (P.dhat_on != 0u || P.cas_rate_i != 0u || P.cas_dhat != 0u || P.cas_resid != 0u || (RLO && P.cas_rerr_mask != 0u))
			replay_applied_inputs(P, s3 / 3u, dhat_rec, cas_rec, sensors, dhat, dhat_have_last);
		// L2y of block 10: the trim-shifted yaw target from the replayed residual.
		if (P.yte_on != 0u)
			F.target2 = P.target2 - P.yte_kappa * sensors[trk_tail(P.num_features, P.trk_n) - 2u * P.abp_on - 1u];
		// CTRL-46: the recorded bias prediction into the sensors' tail.
		if (P.abp_on != 0u)
		{
			sensors[trk_tail(P.num_features, P.trk_n) - 2u] = abp_rec[(s3 / 3u) * 2u];
			sensors[trk_tail(P.num_features, P.trk_n) - 1u] = abp_rec[(s3 / 3u) * 2u + 1u];
			// L1 of block 10: the effective targets from the recorded streams.
			if (P.tre_on != 0u)
				tilt_ref_err_target(F, P.target0, P.target1, sensors, P.tre_bxy, P.tre_omega, P.tre_zeta, P.tre_max_tilt);
		}

		// Action-repeat hold: accumulators tick; no ring push / forward / record.
		// Mirrors CPU split_record's hold branch (records = decision steps only).
		if (P.action_repeat > 1u && (t % P.action_repeat != 0u))
		{
			derive_features(sensors, F, integ, yaw_heading, pwm_acc, /*dhat-guarded*/ pwm_acc, dhat, dhat_last_gyro, dhat_have_last);
			continue;
		}

		// prev_state (pre-update) is what in_state records; capture before forward.
		forward_state(sensors, F, ring, filled, pushes, integ, yaw_heading, pwm_acc,
									/*pwm_applied: record is dhat-guarded*/ pwm_acc,
									dhat, dhat_last_gyro, dhat_have_last, prev_state,
									state_conns, conn_state_g, state_keys, state_vals,
									state_off, state_cnt, g_state_base, thresholds, new_state);

		uint rec = rbase + dec; // global RECORD index (decision-space)
		dec += 1u;
		uint ob = rec * out_words;	 // base word for this record's out_ins
		uint sb = rec * state_words; // base word for this record's state_ins

		// in_out = [ current frame (sensors thresholded) | new_state MSBs ]
		for (uint within = 0u; within < P.frame_bits; within++)
		{
			uint feat = within / P.bpf, b = within % P.bpf;
			if (sensors[feat] >= thresholds[feat * P.bpf + b])
				set_packed_bit(rec_out_ins, ob, within);
		}
		for (uint n = 0u; n < P.n_state; n++)
			if (wnn_fire_bit((uint)new_state[n], P.memory_mode))
				set_packed_bit(rec_out_ins, ob, P.frame_bits + n);

		// in_state = [ K-window ring (thresholded, zero-padded front) | prev_state MSBs ]
		uint pad = P.window - filled; // forward_state pushed this step's frame
		for (uint slot = 0u; slot < P.window; slot++)
		{
			if (slot < pad)
				continue; // leading zero padding
			uint hist = slot - pad;
			for (uint within = 0u; within < P.frame_bits; within++)
			{
				uint feat = within / P.bpf, b = within % P.bpf;
				if (ring[hist * P.num_features + feat] >= thresholds[feat * P.bpf + b])
					set_packed_bit(rec_state_ins, sb, slot * P.frame_bits + within);
			}
		}
		for (uint n = 0u; n < P.n_state; n++)
			if (wnn_fire_bit((uint)prev_state[n], P.memory_mode))
				set_packed_bit(rec_state_ins, sb, P.sensor_total + n);

		rec_pwm[rec * 4 + 0] = pid_pwms[s4 + 0];
		rec_pwm[rec * 4 + 1] = pid_pwms[s4 + 1];
		rec_pwm[rec * 4 + 2] = pid_pwms[s4 + 2];
		rec_pwm[rec * 4 + 3] = pid_pwms[s4 + 3];

		for (uint n = 0u; n < P.n_state; n++)
			prev_state[n] = new_state[n];
	}
}

// =============================================================================
// controller_scan (P2b) — GPU half of scan_conflicts_coarse. ONE thread = one
// record. Computes the record's COARSE bucket key (bit-exact port of
// controller_split::coarse_key: k evenly-spaced thermometer bits per feature +
// the FULL state tail) and hash-claims a bucket SLOT for it (MarkerHashTable-style
// CAS, multi-word key). Writes slot_of[record] = slot. Records that share a coarse
// key land in the SAME slot → that slot IS the bucket. The host then groups
// records by slot (ascending record index = bit-exact instance order), computes
// PWM spread, filters >tau, and runs the adaptive-k loop — the cheap O(N) tail,
// matching scan_conflicts on the CPU. Slot PLACEMENT is internal (any
// deterministic hash works); only key-EQUALITY governs grouping, so this matches
// the CPU HashMap<coarse_key> grouping exactly. Multi-word keys handle the general
// case (num_features*k + n_state can exceed 64 bits).
// =============================================================================
constant uint MAX_KEY_WORDS = 16u; // up to 1024 key bits (num_features*k + n_state)

inline uint get_packed_bit(device const uint *buf, uint base_word, uint pos)
{
	return (buf[base_word + (pos >> 5u)] >> (pos & 31u)) & 1u;
}

inline bool keys_equal(device const ulong *a, thread const ulong *b, uint words)
{
	for (uint w = 0u; w < words; w++)
		if (a[w] != b[w])
			return false;
	return true;
}

// Multi-word find-or-claim. Slot keys stored as `key_words` consecutive ulongs
// per slot. Hash seed folds all words (FNV-1a) → slot placement; full-key compare
// on FINAL slots disambiguates collisions. Returns slot, or 0xFFFFFFFF on full.
inline uint find_or_claim_slot_multi(
		device atomic_uint *markers, device ulong *keys,
		uint key_words, uint cap, thread const ulong *key)
{
	ulong seed = 14695981039346656037ul;
	for (uint w = 0u; w < key_words; w++)
	{
		seed ^= key[w];
		seed *= 1099511628211ul;
	}
	uint mask = cap - 1u;
	uint idx = slot_hash(seed, mask);
	for (uint probe = 0u; probe < cap; probe++)
	{
		uint slot = idx;
		uint m = atomic_load_explicit(&markers[slot], memory_order_relaxed);
		if (m == MARKER_FINAL)
		{
			if (keys_equal(keys + (ulong)slot * key_words, key, key_words))
				return slot;
		}
		else if (m == MARKER_EMPTY)
		{
			uint expected = MARKER_EMPTY;
			bool won = false;
			// Retry spurious weak-CAS failures until it wins or sees another
			// claimer (twin of marker_slots.metal; a bounded 4 fell through with
			// the slot still EMPTY and probed on -> duplicate-key slot).
			while (true)
			{
				if (atomic_compare_exchange_weak_explicit(
								&markers[slot], &expected, MARKER_CLAIMED,
								memory_order_relaxed, memory_order_relaxed))
				{
					won = true;
					break;
				}
				if (expected != MARKER_EMPTY)
					break;
			}
			if (won)
			{
				for (uint w = 0u; w < key_words; w++)
					keys[(ulong)slot * key_words + w] = key[w];
				atomic_store_explicit(&markers[slot], MARKER_FINAL, memory_order_relaxed);
				return slot;
			}
			if (expected == MARKER_FINAL && keys_equal(keys + (ulong)slot * key_words, key, key_words))
				return slot;
			m = expected;
		}
		if (m != MARKER_EMPTY && m != MARKER_FINAL)
		{
			uint resolved = m;
			for (uint w = 0u; w < 64u; w++)
			{
				resolved = atomic_load_explicit(&markers[slot], memory_order_relaxed);
				if (resolved == MARKER_FINAL || resolved == MARKER_EMPTY)
					break;
			}
			if (resolved == MARKER_FINAL && keys_equal(keys + (ulong)slot * key_words, key, key_words))
				return slot;
		}
		idx = (idx + 1u) & mask;
	}
	return 0xFFFFFFFFu;
}

struct ScanParams
{
	uint num_records;
	uint out_input_len; // frame_bits + n_state (bit length of one out_ins record)
	uint out_words;			// (out_input_len + 31) / 32
	uint frame_bits;		// num_features * bpf
	uint bpf;
	uint num_features;
	uint k;							// coarseness: bits sampled per feature
	uint key_words;			// ceil((num_features*k + n_state) / 64)
	uint slot_capacity; // pow2
};

kernel void controller_scan(
		device const uint *rec_out_ins [[buffer(0)]],		// [num_records * out_words] packed
		device atomic_uint *slot_markers [[buffer(1)]], // [slot_capacity]
		device ulong *slot_keys [[buffer(2)]],					// [slot_capacity * key_words]
		device uint *slot_of [[buffer(3)]],							// [num_records] OUT
		constant ScanParams &P [[buffer(4)]],
		uint i [[thread_position_in_grid]])
{
	if (i >= P.num_records)
		return;
	uint ob = i * P.out_words;
	thread ulong key[MAX_KEY_WORDS];
	for (uint w = 0u; w < MAX_KEY_WORDS; w++)
		key[w] = 0ul;
	uint kb = 0u; // key-bit cursor (matches coarse_key push order)

	// k evenly-spaced thermometer bits per feature (bit-exact port of coarse_key).
	for (uint f = 0u; f < P.num_features; f++)
	{
		uint base = f * P.bpf;
		for (uint j = 0u; j < P.k; j++)
		{
			uint idx = (P.k >= P.bpf) ? j : (((j + 1u) * P.bpf) / (P.k + 1u));
			idx = min(idx, P.bpf - 1u);
			if (get_packed_bit(rec_out_ins, ob, base + idx) != 0u)
				key[kb >> 6u] |= (1ul << (kb & 63u));
			kb++;
		}
	}
	// full state tail: out_in[frame_bits .. out_input_len]
	for (uint s = P.frame_bits; s < P.out_input_len; s++)
	{
		if (get_packed_bit(rec_out_ins, ob, s) != 0u)
			key[kb >> 6u] |= (1ul << (kb & 63u));
		kb++;
	}

	slot_of[i] = find_or_claim_slot_multi(slot_markers, slot_keys, P.key_words, P.slot_capacity, key);
}

// =============================================================================
// controller_sep_walk (P3, Type-1) — GPU half of discriminative_walk. ONE thread
// = one (conflict, candidate-bit). For that bit it scans lags 1..=max_lag and
// counts how well "bit at (step-lag)" partitions the conflict's HIGH/LOW-PWM
// instances (separation_score purity numerator = correct classifications). Emits
// this bit's best (correct, lag, high_on); the HOST computes gain = correct/n in
// f32 (the exact CPU formula) and reduces over bits in candidate order with the
// CPU's `gain>best || (gain==best && lag<best.lag)` rule → the exact global
// Separator. **No float on the GPU**: since n is fixed within a conflict,
// argmax(correct/n) == argmax(correct), so we argmax on the INTEGER `correct`
// (exact) and leave the one float division to the host — this dodges Metal's
// fast-math reciprocal-approx division, which would flip the argmax on ULP ties.
// Lag ascends → strict `correct >` keeps the SMALLEST lag on ties (matches CPU).
// out_correct init 0xFFFFFFFF = "no valid lag"; host treats that (and gain≤0) as none.
// =============================================================================
struct SepParams
{
	uint num_conflicts;
	uint num_bits;		// candidate_bits length B
	uint state_words; // (state_in_len + 31)/32 — stride into PACKED state_ins
};

kernel void controller_sep_walk(
		device const uint *conf_inst_base [[buffer(0)]],	// [C]
		device const uint *conf_inst_count [[buffer(1)]], // [C]
		device const uint *conf_inst [[buffer(2)]],				// [total_inst] record indices
		device const uchar *labels [[buffer(3)]],					// [total_inst] HIGH/LOW per instance
		device const uint *ep_of [[buffer(4)]],						// [num_records]
		device const uint *step_of [[buffer(5)]],					// [num_records]
		device const uint *ep_start [[buffer(6)]],				// [num_episodes]
		device const uint *state_ins [[buffer(7)]],				// [num_records * state_words] PACKED (resident)
		device const uint *candidate_bits [[buffer(8)]],	// [B]
		device const uint *conf_max_lag [[buffer(9)]],		// [C] per-conflict max lag
		device uint *out_correct [[buffer(10)]],					// [C*B] OUT (0xFFFFFFFF = none)
		device uint *out_lag [[buffer(11)]],							// [C*B] OUT
		device uint *out_high [[buffer(12)]],							// [C*B] OUT
		constant SepParams &P [[buffer(13)]],
		uint2 tid [[thread_position_in_grid]])
{
	uint c = tid.x, bi = tid.y;
	if (c >= P.num_conflicts || bi >= P.num_bits)
		return;
	uint oidx = c * P.num_bits + bi;
	out_correct[oidx] = 0xFFFFFFFFu;
	out_lag[oidx] = 0u;
	out_high[oidx] = 0u;

	uint base = conf_inst_base[c];
	uint n = conf_inst_count[c];
	if (n == 0u)
		return;
	uint b = candidate_bits[bi];
	uint max_lag = conf_max_lag[c];

	bool found = false;
	uint best_correct = 0u;
	uint best_lag = 0u;
	uint best_high = 0u;
	for (uint lag = 1u; lag <= max_lag; lag++)
	{
		// require every instance to have history at this lag
		bool ok = true;
		for (uint j = 0u; j < n && ok; j++)
		{
			if (step_of[conf_inst[base + j]] < lag)
				ok = false;
		}
		if (!ok)
			continue;

		uint cnt[2][2] = {{0u, 0u}, {0u, 0u}};
		uint agree = 0u;
		for (uint j = 0u; j < n; j++)
		{
			uint i = conf_inst[base + j];
			uint rec = ep_start[ep_of[i]] + (step_of[i] - lag);
			uint feat = get_packed_bit(state_ins, rec * P.state_words, b);
			uint lab = labels[base + j] != 0u ? 1u : 0u;
			cnt[feat][lab] += 1u;
			if (feat == lab)
				agree += 1u;
		}
		uint correct = max(cnt[0][0], cnt[0][1]) + max(cnt[1][0], cnt[1][1]);
		uint high_on = (agree * 2u >= n) ? 1u : 0u;
		// lag ascends → strict > keeps min lag on ties (mirrors CPU `lag<best.lag`).
		if (!found || correct > best_correct)
		{
			found = true;
			best_correct = correct;
			best_lag = lag;
			best_high = high_on;
		}
	}
	if (found)
	{
		out_correct[oidx] = best_correct;
		out_lag[oidx] = best_lag;
		out_high[oidx] = best_high;
	}
}

// =============================================================================
// controller_sep_counts (P3, Type-2 shared primitive) — GPU half of the
// accumulator searches. ONE thread = one (conflict, candidate-bit). Computes the
// per-instance WINDOW COUNT: how many times the bit is set over the lookback
// lag 0..=max_lag (each instance counts only the lags it has history for, matching
// detect_accumulator). Counts are INTEGER → stored exactly as f32. The host then
// runs the exact CPU pearson + argmax for BOTH the increment (detect_accumulator)
// and bidirectional (detect_accumulator_bidir) searches — keeping Metal fast-math
// division/sqrt off the bit-exact correlation path. Layout: counts[block_base[c]
// + bi*n_c + j], block_base = prefix sum of B*n_c over conflicts.
// =============================================================================
struct CountParams
{
	uint num_conflicts;
	uint num_bits;		// candidate_bits length B
	uint state_words; // (state_in_len + 31)/32 — stride into PACKED state_ins
};

kernel void controller_sep_counts(
		device const uint *conf_inst_base [[buffer(0)]],	// [C]
		device const uint *conf_inst_count [[buffer(1)]], // [C]
		device const uint *conf_inst [[buffer(2)]],				// [total_inst]
		device const uint *ep_of [[buffer(3)]],						// [num_records]
		device const uint *step_of [[buffer(4)]],					// [num_records]
		device const uint *ep_start [[buffer(5)]],				// [num_episodes]
		device const uint *state_ins [[buffer(6)]],				// [num_records * state_words] PACKED (resident)
		device const uint *candidate_bits [[buffer(7)]],	// [B]
		device const uint *conf_max_lag [[buffer(8)]],		// [C]
		device const uint *block_base [[buffer(9)]],			// [C] prefix sum of B*n_c
		device float *counts [[buffer(10)]],							// OUT [sum(B*n_c)]
		constant CountParams &P [[buffer(11)]],
		uint2 tid [[thread_position_in_grid]])
{
	uint c = tid.x, bi = tid.y;
	if (c >= P.num_conflicts || bi >= P.num_bits)
		return;
	uint base = conf_inst_base[c];
	uint n = conf_inst_count[c];
	uint b = candidate_bits[bi];
	uint max_lag = conf_max_lag[c];
	uint out_base = block_base[c] + bi * n;
	for (uint j = 0u; j < n; j++)
	{
		uint i = conf_inst[base + j];
		uint cnt = 0u;
		for (uint lag = 0u; lag <= max_lag; lag++)
		{
			if (step_of[i] >= lag)
			{
				uint rec = ep_start[ep_of[i]] + (step_of[i] - lag);
				if (get_packed_bit(state_ins, rec * P.state_words, b) != 0u)
					cnt += 1u;
			}
		}
		counts[out_base + j] = float(cnt);
	}
}

// =============================================================================
// controller_plant_table (P4 planting) — GPU half of the SPARSE truth-table write
// shared by split_plant_latch AND split_install_counter. ONE thread = one record.
// Computes the selected state neuron's address for that record
// (compute_address_sparse over the record's packed state-layer input), masks OUT
// the `num_rel` relevant bit positions → the visited BASE, then for each of the
// 2^num_rel combos writes combo_vals[combo] into the neuron's MarkerHashTable.
// combo bit j scatters to relevant position rel_pos[j]; the host precomputes
// combo_vals to encode the exact CPU `on` logic (latch / counter level-0 / level-k).
// No dedup needed: cell value is a pure function of the FULL address (relevant bits
// live AT rel_pos[j]), so records sharing a base write IDENTICAL values to IDENTICAL
// addresses — concurrent direct-sets converge.
// =============================================================================
struct PlantParams
{
	uint num_records;
	uint sbpn;
	uint state_words; // (state_input_len + 31) / 32
	uint slot_cap;		// pow2 marker-table capacity (one neuron)
	uint num_rel;			// number of relevant bits (latch=2, counter Lk=3)
};

kernel void controller_plant_table(
		device const uint *state_ins [[buffer(0)]],		// [num_records * state_words] packed
		device const int *conns [[buffer(1)]],				// [sbpn] selected neuron's connections
		device const uint *rel_pos [[buffer(2)]],			// [num_rel] relevant connection positions
		device const uchar *combo_vals [[buffer(3)]], // [1<<num_rel] mode-native cell per combo (plant_cell)
		device atomic_uint *markers [[buffer(4)]],		// [slot_cap]
		device ulong *keys [[buffer(5)]],							// [slot_cap]
		device atomic_uint *values [[buffer(6)]],			// [slot_cap]
		constant PlantParams &P [[buffer(7)]],
		uint r [[thread_position_in_grid]])
{
	if (r >= P.num_records)
		return;
	uint sb = r * P.state_words;
	WnnAddr acc = wnn_addr_begin(P.sbpn);
	for (uint i = 0u; i < P.sbpn; i++)
	{
		int ci = conns[i];
		wnn_addr_push(acc, i, ci >= 0 && get_packed_bit(state_ins, sb, (uint)ci) != 0u);
	}
	ulong addr = wnn_addr_finish(acc);
	// Relevant masks; clear them from addr → base.
	ulong rmask[8];
	ulong clear = 0ul;
	for (uint j = 0u; j < P.num_rel; j++)
	{
		rmask[j] = 1ul << (P.sbpn - 1u - rel_pos[j]);
		clear |= rmask[j];
	}
	ulong base = addr & ~clear;
	uint ncombo = 1u << P.num_rel;
	for (uint combo = 0u; combo < ncombo; combo++)
	{
		ulong a = base;
		for (uint j = 0u; j < P.num_rel; j++)
			if (((combo >> j) & 1u) != 0u)
				a |= rmask[j];
		uint slot = find_or_claim_slot(markers, keys, 0u, P.slot_cap, a);
		if (slot != 0xFFFFFFFFu)
			atomic_store_explicit(&values[slot], (uint)combo_vals[combo], memory_order_relaxed);
	}
}

// =============================================================================
// controller_plant_bidir (P4, Type-2 bidirectional planting) — GPU half of
// split_install_counter_bidir's DENSE truth-table write. ONE thread = one address
// a in 0..2^sbpn. The bidir on-logic depends only on five fixed address bits
// (up/dn/lower/self/upper at MSB positions sbpn-1..sbpn-5), so the table is
// identical for every chain neuron and each thread writes a DISTINCT cell — no hash
// table, no contention. The host structural-verify guarantees the wiring; this just
// materializes on(a). out_vals[a] = on ? on_val : off_val — the host passes the
// mode-native planted cells (cell_mode::plant_cell: QUAD 3/1, TERNARY/BINARY 1/0)
// so the kernel stays cell-semantics-agnostic like controller_plant_table.
// =============================================================================
struct BidirPlantParams
{
	uint sbpn;
	uint on_val;
	uint off_val;
};

kernel void controller_plant_bidir(
		device uchar *out_vals [[buffer(0)]], // [1<<sbpn]
		constant BidirPlantParams &P [[buffer(1)]],
		uint a [[thread_position_in_grid]])
{
	uint n = 1u << P.sbpn;
	if (a >= n)
		return;
	uint up_b = (a >> (P.sbpn - 1u)) & 1u;
	uint dn_b = (a >> (P.sbpn - 2u)) & 1u;
	uint lower_b = (a >> (P.sbpn - 3u)) & 1u;
	uint self_b = (a >> (P.sbpn - 4u)) & 1u;
	uint upper_b = (a >> (P.sbpn - 5u)) & 1u;
	bool on;
	if (dn_b == 1u && self_b == 1u && upper_b == 0u)
		on = false; // decrement (top unwinds)
	else if (self_b == 1u)
		on = true; // hold
	else
		on = (up_b == 1u && lower_b == 1u); // increment
	out_vals[a] = uchar(on ? P.on_val : P.off_val);
}

// =============================================================================
// mht_lookup (P5b foundation) — read-only MarkerHashTable probe. The resident-cell
// forward variant reads state/output cells from a persistent MHT instead of the
// sorted-array bsearch (bsearch_cell). Open addressing: hash the address, probe
// forward; an EMPTY slot means "absent" (find_or_claim would have claimed it) →
// return WNN_CELL_EMPTY (=2, the controller hover default, matching bsearch_cell's
// miss). Assumes the read phase has no concurrent writes (markers ∈ {EMPTY,FINAL}).
// Parity-gated vs bsearch_cell on the same cell set (controller_mht_probe).
// =============================================================================
inline uint mht_lookup(
		device const uint *markers, device const ulong *keys, device const uint *values,
		uint slot_off, uint slot_cap, ulong addr)
{
	uint mask = slot_cap - 1u;
	uint idx = slot_hash(addr, mask);
	for (uint probe = 0u; probe < slot_cap; probe++)
	{
		uint slot = slot_off + idx;
		uint m = markers[slot];
		if (m == MARKER_EMPTY)
			return WNN_CELL_EMPTY; // open-addressing miss
		if (m == MARKER_FINAL && keys[slot] == addr)
			return values[slot] & 0xFFu;
		idx = (idx + 1u) & mask;
	}
	return WNN_CELL_EMPTY;
}

struct MhtParams
{
	uint slot_cap;
	uint num_cells;
	uint sorted_count;
	uint num_q;
};

// Populate the MHT from a cell set (thread = one cell): claim slot + store value.
kernel void controller_mht_populate(
		device const ulong *cell_addrs [[buffer(0)]],
		device const uchar *cell_vals [[buffer(1)]],
		device atomic_uint *markers [[buffer(2)]],
		device ulong *keys [[buffer(3)]],
		device atomic_uint *values [[buffer(4)]],
		constant MhtParams &P [[buffer(5)]],
		uint i [[thread_position_in_grid]])
{
	if (i >= P.num_cells)
		return;
	uint slot = find_or_claim_slot(markers, keys, 0u, P.slot_cap, cell_addrs[i]);
	if (slot != 0xFFFFFFFFu)
		atomic_store_explicit(&values[slot], (uint)cell_vals[i], memory_order_relaxed);
}

// Probe both paths (thread = one query addr) → host compares for parity.
kernel void controller_mht_probe(
		device const ulong *sorted_keys [[buffer(0)]],
		device const uchar *sorted_vals [[buffer(1)]],
		device const uint *markers [[buffer(2)]],
		device const ulong *keys [[buffer(3)]],
		device const uint *values [[buffer(4)]],
		device const ulong *queries [[buffer(5)]],
		device uint *out_bsearch [[buffer(6)]],
		device uint *out_mht [[buffer(7)]],
		constant MhtParams &P [[buffer(8)]],
		uint q [[thread_position_in_grid]])
{
	if (q >= P.num_q)
		return;
	ulong addr = queries[q];
	out_bsearch[q] = bsearch_cell(sorted_keys, sorted_vals, 0u, P.sorted_count, addr);
	out_mht[q] = mht_lookup(markers, keys, values, 0u, P.slot_cap, addr);
}

// ---------------------------------------------------------------------------
// STATE-LAYER COMMIT — section (c) of bptt_train_window, in-kernel.
//
// The walk commits to BOTH layers: (c) nudges the STATE layer toward the desired
// state bits, (d) nudges OUTPUT toward the teacher's PWM. controller_train already
// does (d) into a resident writable table; the state layer had no such table, which
// is what kept the walk on the CPU (docs/gpu_solve_port_design.md).
//
// This is deliberately a COMMIT LIST primitive, not the walk: the walk's ordering is
// its own problem (records are sequential by read-after-write), and separating the
// write mechanism from the schedule lets each be parity-proven on its own.
//
// ONE THREAD PER (genome, state neuron). That is not an optimisation, it is the
// determinism contract: the CPU applies nudges in sequence, and nudge is a
// read-modify-write, so concurrent writers to one neuron would race and diverge from
// the CPU. One writer per region ⇒ the commit order below IS the CPU's order.
struct StateCommitParams
{
	uint num_genomes;
	uint n_state;
	uint num_commits; // total across all genomes
	uint memory_mode; // cell_mode: 0 TERNARY, 1 QUAD_BINARY, 2 QUAD_WEIGHTED, 3 BINARY, 4 QSR, 5 PLN
};

kernel void controller_state_commit(
		device const uint *cm_genome [[buffer(0)]],	 // [num_commits]
		device const uint *cm_neuron [[buffer(1)]],	 // [num_commits]
		device const ulong *cm_addr [[buffer(2)]],	 // [num_commits]
		device const uchar *cm_target [[buffer(3)]], // [num_commits] 0/1 desired bit
		device atomic_uint *st_markers [[buffer(4)]],
		device ulong *st_keys [[buffer(5)]],
		device atomic_uint *st_values [[buffer(6)]],
		device const uint *st_off [[buffer(7)]], // [num_genomes * n_state]
		device const uint *st_cap [[buffer(8)]], // [num_genomes * n_state]
		constant StateCommitParams &P [[buffer(9)]],
		device uint *out_writes [[buffer(10)]], // [num_genomes] cells touched
		uint gid [[thread_position_in_grid]])
{
	uint total = P.num_genomes * P.n_state;
	if (gid >= total)
		return;
	uint g = gid / P.n_state;
	uint n = gid % P.n_state;
	uint gn = gid; // (genome, neuron) region index
	uint off = st_off[gn];
	uint cap = st_cap[gn];
	// The mode's sequential writer (marker_slots slot_nudge_cell): 4-state nudge,
	// else LastWrite — QSR shares QUAD's lattice, PLN shares TERNARY's writer.
	uint writes = 0u;

	// Scan the whole commit list and apply only this region's commits, IN LIST ORDER.
	// O(num_commits) per thread is deliberate: the list is one window's worth, and a
	// per-region index would need a sort that changes nothing except cost.
	for (uint i = 0u; i < P.num_commits; ++i)
	{
		if (cm_genome[i] != g || cm_neuron[i] != n)
			continue;
		uint slot = find_or_claim_slot(st_markers, st_keys, off, cap, cm_addr[i]);
		if (slot == 0xFFFFFFFFu)
			continue; // region full — cap is sized to prevent this
		bool target_true = cm_target[i] != 0u;
		slot_nudge_cell(st_values, slot, target_true, P.memory_mode);
		writes += 1u;
	}
	// Per-genome diagnostic; each thread owns a distinct neuron so this accumulates.
	if (writes > 0u)
		atomic_fetch_add_explicit((device atomic_uint *)&out_writes[g], writes, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// SOLVER COST PRIMITIVE — common.metal wnn_nudge_distance (CellMode::nudge_distance).
//
// "How far is this cell from satisfying a boolean target", the innermost term of
// the beam solver's candidate cost (controller_training.rs: base = QSR_DISTANCE_COST
// * nudge_distance). Every candidate address in section (a) of the bptt walk is
// ranked by it, so a divergence here silently reorders the beam and the GPU walk
// picks different addresses than the CPU — with no crash and no obviously wrong
// output, only worse training.
//
// Moved to core/shaders/common.metal on 12/11/2026 (its CPU home is now ram_core
// cell_write.rs). QUAD family (QUAD_BINARY=1, QUAD_WEIGHTED=2, QSR=4) measures
// lattice steps on the 0..3 scale; TERNARY/BINARY/PLN score 0 already-target,
// 1 untrained (EMPTY), 2 explicit opposite — a flip is dearer than filling a blank
// because it erases learned evidence.
//
// Exhaustive parity probe: thread = one (cell, target, mode) combination. The space
// is 4x2x6 = 48, so this is proven EXHAUSTIVELY rather than sampled.
kernel void controller_nudge_distance_probe(
		device const uchar *cells [[buffer(0)]],
		device const uchar *targets [[buffer(1)]],
		device const uchar *modes [[buffer(2)]],
		device uint *out [[buffer(3)]],
		constant uint &n [[buffer(4)]],
		uint i [[thread_position_in_grid]])
{
	if (i >= n)
		return;
	out[i] = wnn_nudge_distance((uint)cells[i], targets[i] != 0u, (uint)modes[i]);
}

// Projected address — controller_training::projected_address twin.
// address_bit(proj, k) == input_bits[conn[k]], MSB-FIRST: connection k lands at bit
// position (n_bits-1-k), not k. Every beam candidate's Hamming term is measured against
// this, so an LSB-first twin would yield plausible-looking addresses that are simply the
// wrong ones — the failure mode of the 27dabcf8 MSB-first bug, and invisible without
// parity.
inline ulong ctrl_projected_address(device const int *conn, device const uchar *input_bits, uint n_bits)
{
	ulong proj = 0ul;
	for (uint k = 0u; k < n_bits; ++k)
	{
		// WNN-11: a `-1` pad is a forced 0 (ram_core address_over), never an index.
		if (conn[k] >= 0 && input_bits[(uint)conn[k]] != 0u)
			proj |= (1ul << (ulong)(n_bits - 1u - k));
	}
	return proj;
}

// Thread = one neuron. Each reads its own n_bits-wide connection slice.
kernel void controller_projected_address_probe(
		device const int *conns [[buffer(0)]],				// [num_neurons * n_bits]
		device const uchar *input_bits [[buffer(1)]], // [total_input_bits]
		device ulong *out [[buffer(2)]],							// [num_neurons]
		constant uint2 &P [[buffer(3)]],							// (num_neurons, n_bits)
		uint n [[thread_position_in_grid]])
{
	if (n >= P.x)
		return;
	out[n] = ctrl_projected_address(conns + (uint)(n * P.y), input_bits, P.y);
}

// Phase-1 candidate ranking key — controller_training::candidate_rank twin.
// 7*nudge_distance + popcount(addr^proj). INTEGER on purpose: the CPU ranks by
// 7.0*d + 1.0*h + saturation in f64 and Metal has no f64, but saturation is a
// PER-NEURON constant added to every candidate alike, so it cannot affect any
// within-neuron comparison. Dropping it leaves small exact integers, which is what
// makes this orderable identically on both sides. (Phase 2's beam sums across neurons,
// where the differing saturations DO participate — that is not covered by this.)
inline uint ctrl_candidate_rank(uint cell, bool target_true, uint mode, ulong addr, ulong proj)
{
	uint d = wnn_nudge_distance(cell, target_true, mode);
	uint h = (uint)popcount(addr ^ proj);
	return 7u * d + h;
}

// Thread = one candidate.
kernel void controller_candidate_rank_probe(
		device const uchar *cells [[buffer(0)]],
		device const uchar *targets [[buffer(1)]],
		device const uchar *modes [[buffer(2)]],
		device const ulong *addrs [[buffer(3)]],
		device const ulong *projs [[buffer(4)]],
		device uint *out [[buffer(5)]],
		constant uint &n [[buffer(6)]],
		uint i [[thread_position_in_grid]])
{
	if (i >= n)
		return;
	out[i] = ctrl_candidate_rank((uint)cells[i], targets[i] != 0u, (uint)modes[i], addrs[i], projs[i]);
}

// The per-record phase-1 / beam kernels (controller_phase1_topk, controller_beam_search)
// were RETIRED in ABI 35: the whole sn>0 walk now runs in controller_bptt.metal, which
// reuses ctrl_candidate_rank from this file and wnn_nudge_distance / wnn_fire_bit
// from common.metal.

// ABI 61 parity probe: the WNN's f32 Mahony estimator + heading on recorded IMU streams,
// through the SAME inline functions the score kernel calls (mahony_update / mahony_up /
// mahony_heading). Thread = one stream. Per stream: seed = [q0 w,x,y,z, h0];
// imu = [steps][gyro xyz, accel xyz]; out = [steps][q wxyz, up xyz, heading].
// P = (num_streams, steps); G = (kp, ki, dt, 0). Pin: ctrl61_f32_estimator_tests.rs.
kernel void controller_att_est_probe(
		device const float *imu [[buffer(0)]],
		device const float *seed [[buffer(1)]],
		device float *out [[buffer(2)]],
		constant uint2 &P [[buffer(3)]],
		constant float4 &G [[buffer(4)]],
		uint s [[thread_position_in_grid]])
{
	if (s >= P.x)
		return;
	device const float *sd = seed + s * 5u;
	float4 mq = float4(sd[0], sd[1], sd[2], sd[3]);
	float mint[3] = {0.0f, 0.0f, 0.0f};
	float h = sd[4];
	for (uint t = 0u; t < P.y; ++t)
	{
		device const float *r = imu + (s * P.y + t) * 6u;
		mahony_update(mq, mint, float3(r[0], r[1], r[2]), float3(r[3], r[4], r[5]), G.x, G.y, G.z);
		float3 up = mahony_up(mq);
		h = mahony_heading(h, mq);
		device float *o = out + (s * P.y + t) * 8u;
		o[0] = mq.x;
		o[1] = mq.y;
		o[2] = mq.z;
		o[3] = mq.w;
		o[4] = up.x;
		o[5] = up.y;
		o[6] = up.z;
		o[7] = h;
	}
}

// ABI 61 parity probe: atan2_det on (y, x) pairs. Thread = one pair.
// CTRL-101 (ABI 78) TEST-ONLY probe: the tracking reads + the student's tracking tilt law, on
// the SAME inline functions the rollout uses (trk_student_obs, tilt_ref_rp_track), so the
// CPU twin (RefTable::student_obs + TiltRefErr::tilt_ref_track) is pinned bit for bit.
// q[i] = [k, x, y, z, vx, vy, vz]; u = [rows, lead, n, use_ar]; law = [b_xy, ωn, ζ, max_tilt];
// g5 = [k_d, cos max, sin max, 0] (Amendment 2: the G5 exact-map quaternion, track_g5_quat).
// out[i] = [e_x, e_y, ev_x, ev_y, ar_x, ar_y, roll, pitch, g5 w, x, y, z].
kernel void controller_track_probe(
		device const float *tab [[buffer(0)]],
		device const float *q [[buffer(1)]],
		constant uint4 &u [[buffer(2)]],
		constant float4 &law [[buffer(3)]],
		device float *out [[buffer(4)]],
		constant float4 &g5 [[buffer(5)]],
		uint i [[thread_position_in_grid]])
{
	if (i >= u.z)
		return;
	float m[6] = {q[i * 7u + 1u], q[i * 7u + 2u], q[i * 7u + 3u], q[i * 7u + 4u], q[i * 7u + 5u], q[i * 7u + 6u]};
	float ex = 0.0f, ey = 0.0f;
	float4 r = trk_student_obs(tab, 0u, u.x, u.y, (uint)q[i * 7u], m, ex, ey);
	float2 rp = tilt_ref_rp_track(ex, ey, r.x, r.y, r.z, r.w, u.w != 0u, law.x, law.y, law.z, law.w);
	uint k = (uint)q[i * 7u];
	float w2 = law.y * law.y, c2 = 2.0f * law.z * law.y;
	float4 qg = track_g5_quat(tab, trk_row(0u, u.x, k), trk_row(0u, u.x, k + u.y), float4(m[0], m[1], m[3], m[4]), w2, c2,
														g5.x, law.x, g5.y, g5.z);
	float o[12] = {ex, ey, r.x, r.y, r.z, r.w, rp.x, rp.y, qg.x, qg.y, qg.z, qg.w};
	for (uint j = 0u; j < 12u; j++)
		out[i * 12u + j] = o[j];
}

// CTRL-177 TEST-ONLY probe: the shared tilt on [a_x, a_y] rows; law = [g, max_tilt, cos max, sin max];
// out[i] = [simple roll, pitch, exact roll, pitch, quat w, x, y, z].
kernel void controller_ideal_tilt_probe(
		device const float2 *a [[buffer(0)]],
		constant float4 &law [[buffer(1)]],
		device float4 *out [[buffer(2)]],
		uint i [[thread_position_in_grid]])
{
	out[2u * i] = float4(ideal_tilt(false, a[i].x, a[i].y, law.x, law.y), ideal_tilt(true, a[i].x, a[i].y, law.x, law.y));
	out[2u * i + 1u] = ideal_tilt_quat(a[i].x, a[i].y, law.x, law.z, law.w);
}

kernel void controller_atan2_det_probe(
		device const float2 *yx [[buffer(0)]],
		device float *out [[buffer(1)]],
		constant uint &n [[buffer(2)]],
		uint i [[thread_position_in_grid]])
{
	if (i >= n)
		return;
	out[i] = wnn_det_atan2(yx[i].x, yx[i].y);
}
