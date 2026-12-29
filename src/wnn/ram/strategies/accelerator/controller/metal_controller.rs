//! Metal GPU-batched closed-loop controller eval (drone attitude).
//!
//! Drives shaders/controller_rollout.metal: one thread = one (genome, episode)
//! rollout. Trains stay on CPU (branchy QSR solver + DashMap writes); this is
//! the forward-rollout EVAL only — the GPU half of the hybrid. All controller
//! genomes are shape-identical, so a single uniform kernel handles the whole
//! population. See controller.rs for the CPU reference being mirrored.

use ram_core::cell_mode::{CellMode, UnwrittenLean};
use ram_core::mtl::*;
use std::mem;

use pyo3::prelude::*;

use crate::controller::{ReplayObs, WnnController};
use ram_core::cancel::check_cancel;

/// Chunking heuristic for cooperative cancellation. We split a full
/// (num_genomes × num_episodes) dispatch into chunks of `EPISODES_PER_CHUNK`
/// episodes each, polling the cancel flag between chunks.
///
/// 31/05/2026 history:
///   - Initial ship at 5 (sub-100ms cancel) caused stalls under heavy GPU
///     contention from a co-resident IDS worker (commit 63b60a49 bumped
///     default to 100 = single dispatch).
///   - For solo runs (e.g. curriculum-GA, dedicated controller search) the
///     contention concern doesn't apply and tight chunking gives sub-100ms
///     cancel response. Default is now 25 (4 chunks per typical 100-episode
///     call) — middle ground between the original "stall under IDS load"
///     and "no cancel granularity at all". Override via WNN_CONTROLLER_CHUNK
///     for tighter cancel (set to 5) or larger chunks (set to 100+).
pub(crate) fn episodes_per_chunk() -> usize
{
	std::env::var("WNN_CONTROLLER_CHUNK")
		.ok()
		.and_then(|v| v.parse::<usize>().ok())
		.filter(|&v| v > 0)
		.unwrap_or(25)
}

/// E5 residual-hybrid config for the GPU rollout: analytic PID baseline gains +
/// the residual scale/clamp. `pid` = [kp_rp, ki_rp, kd_rp, iclamp_rp, kp_yaw,
/// ki_yaw, kd_yaw, iclamp_yaw, hover, authority] (mirror AttitudePidRs fields).
#[derive(Clone, Copy)]
pub struct ResidualCfg
{
	pub scale: f32,
	pub clamp: f32,
	pub pid: [f32; 10],
	/// Firmware cascade for the residual baseline. `None` = the legacy single-loop PID
	/// (`pid` above). When set, the kernel runs the same cascade
	/// `crate::pid_firmware::AttitudePidFirmwareRs` runs on the CPU.
	pub cascade: Option<PidFwCfg>,
}

/// The firmware PID cascade as the kernel needs it: SI gains + host-precomputed filter
/// coefficients. Mirrors the `pidfw_*` tail of `RolloutParams`.
#[derive(Clone, Copy)]
pub struct PidFwCfg
{
	/// [roll, pitch, yaw] x [kp, ki, kd, i_limit], rad -> rad/s.
	pub att: [f32; 12],
	/// [roll, pitch, yaw] x [kp, ki, kd, i_limit], rad/s -> newtons.
	pub rate: [f32; 12],
	pub out_limit_n: f32,
	pub hover_n: f32,
	pub k_thrust: f32,
	/// main_loop_hz / attitude_hz — the cascade updates every Nth physical step.
	pub decimation: u32,
	/// CTRL-173 (ABI 115): the cascade's timestep (s) as the CPU stage holds it (RateStageFw::dt_rate).
	pub dt: f32,
	/// b0, b1, b2, a1, a2 from filter.c's lpf2pSetCutoffFreq.
	pub lpf: [f32; 5],
	pub filter_on: u32,
}

/// Kernel-side rotor-table width — lockstep with MAX_ROTORS in
/// controller_rollout.metal (octo-X is the widest preset).
const MAX_ROTORS_GPU: usize = 8;
/// Floats per (genome, episode) in the rollout kernel's out_effort buffer:
/// [effort, pos_err, alt_err, |dx|, |dy|, hold pos_err, hold |dz|, mid err]
/// (ABI 51: 5 → 7; ABI 60: 7 → 8, slot 7 = the mid-window mean err, rad).
const EFFORT_SLOTS: usize = 8;

/// One rotor of the geometry buffer(27) — 48 B, all-f32, field-for-field
/// lockstep with the Metal `RotorGpu` struct. `k_thrust` is the EFFECTIVE
/// coefficient (nominal × per-rotor asym baked at build time; tilt/position
/// error arrive as a perturbed table), so the kernel needs no per-rotor
/// disturbance fields.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RotorGpu
{
	px: f32,
	py: f32,
	pz: f32, // position, body frame (m)
	ax: f32,
	ay: f32,
	az: f32,       // unit thrust axis, body frame
	spin: f32,     // +1 CCW / -1 CW (drag-torque sign)
	k_thrust: f32, // N per pwm² (effective)
	k_drag: f32,   // drag-torque/thrust ratio
	_pad0: f32,
	_pad1: f32,
	_pad2: f32,
}

/// Build the GPU rotor table from 9-float geometry rows
/// [px,py,pz, ax,ay,az, spin, k_thrust, k_drag] — the SAME row contract as
/// AttitudeSim::set_geometry (axis normalized here, mirroring set_geometry_core
/// so CPU and GPU see identical unit axes). `rotor_asym` (the N-rotor D3 twin)
/// is baked into the effective k_thrust: the CPU model computes
/// (k_thrust * asym) * p * p, so k_eff = k_thrust * asym is value-identical.
pub fn build_rotor_table(
	rows: &[[f32; 9]],
	rotor_asym: Option<&[f32]>,
) -> Result<Vec<RotorGpu>, String>
{
	if rows.is_empty() || rows.len() > MAX_ROTORS_GPU
	{
		return Err(format!(
			"geometry needs 1..={MAX_ROTORS_GPU} rotors, got {}",
			rows.len()
		));
	}
	if let Some(a) = rotor_asym
	{
		if a.len() != rows.len()
		{
			return Err(format!(
				"rotor_asym len {} != num_rotors {}",
				a.len(),
				rows.len()
			));
		}
	}
	Ok(
		rows
			.iter()
			.enumerate()
			.map(|(i, r)| {
				let n = (r[3] * r[3] + r[4] * r[4] + r[5] * r[5]).sqrt().max(1e-9);
				let asym = rotor_asym.map_or(1.0, |a| a[i]);
				RotorGpu {
					px: r[0],
					py: r[1],
					pz: r[2],
					ax: r[3] / n,
					ay: r[4] / n,
					az: r[5] / n,
					spin: r[6],
					k_thrust: r[7] * asym,
					k_drag: r[8],
					_pad0: 0.0,
					_pad1: 0.0,
					_pad2: 0.0,
				}
			})
			.collect(),
	)
}

// repr(C) guarantees field order/layout matches the Metal `Params` struct. All
// fields are 4-byte (u32/f32) so the two are tightly packed and identical.
#[repr(C)]
#[derive(Clone, Copy)]
struct RolloutParams
{
	num_genomes: u32,
	num_episodes: u32,
	steps: u32,
	num_motors: u32,
	levels: u32,
	n_state: u32,
	sbpn: u32,
	obpn: u32,
	bpf: u32,
	window: u32,
	frame_bits: u32,
	sensor_total: u32,
	state_bits_in: u32,
	dt: f32,
	arm_length: f32,
	k_thrust: f32,
	k_drag: f32,
	inertia0: f32,
	inertia1: f32,
	inertia2: f32,
	gravity: f32,
	target0: f32,
	target1: f32,
	target2: f32,
	// Delta-control mode (must match the shader Params layout exactly). When
	// delta_control!=0 the kernel decodes to a per-step PWM delta + leaky
	// accumulator, matching controller.rs step() (was absolute-only before).
	delta_control: u32,
	delta_max: f32,
	delta_leak: f32,
	// H2 observation-feature config (layout must match the shader Params exactly).
	num_features: u32,
	obs_tilt_p: u32,
	obs_tilt_i: u32,
	obs_peraxis_p: u32,
	obs_peraxis_i: u32,
	obs_peraxis_yaw: u32, // per-axis carries yaw (1) or only roll+pitch (0)
	obs_yaw_err: u32,     // yaw-anchor: clean scalar (target_yaw − anchored heading)
	obs_yaw_err_i: u32,   // yaw-anchor: leaky integral of the yaw error
	obs_pwm: u32,
	integral_leak: f32,
	integral_scale: f32,
	decouple_outputs: u32, // H3: 4 banks are controls [T,τr,τp,τy] → mix to motors
	// Action-repeat N (arm R): decide every Nth step, HOLD the PWM in between.
	// APPENDED at the END — layout must match the Metal Params struct exactly.
	action_repeat: u32,
	// --- W2 disturbances (layout must match the Metal Params exactly). ---
	// dist_enabled=0 ⇒ the pre-W2 clean rollout. Semantics mirror
	// controller.rs `Disturbance`; seed is PRE-FOLDED via dist_seed32.
	dist_enabled: u32,
	dist_tau_bias0: f32,
	dist_tau_bias1: f32,
	dist_tau_bias2: f32,
	dist_gust_sigma: f32,
	dist_gust_tau_c: f32,
	dist_motor_asym0: f32,
	dist_motor_asym1: f32,
	dist_motor_asym2: f32,
	dist_motor_asym3: f32,
	dist_gyro_sigma: f32,
	dist_gyro_bias_walk: f32,
	dist_accel_sigma: f32,
	dist_seed: u32,
	// Global index of episode 0 in this dispatch — score() chunks episodes;
	// per-episode seeds (channel-15 hash) must not depend on the chunk size, and
	// the per-episode stage-1/2 blob (buffer 30, bound whole) is indexed by it.
	dist_ep_offset: u32,
	// --- E5 residual hybrid (APPENDED at END; layout must match Metal Params). ---
	// residual_enabled=0 ⇒ pure-WNN (pre-E5). When 1, the WNN output is a signed
	// residual composed on an analytic PID baseline (compose_residual), all in-kernel.
	residual_enabled: u32,
	pid_kp_rp: f32,
	pid_ki_rp: f32,
	pid_kd_rp: f32,
	pid_iclamp_rp: f32,
	pid_kp_yaw: f32,
	pid_ki_yaw: f32,
	pid_kd_yaw: f32,
	pid_iclamp_yaw: f32,
	pid_hover: f32,
	pid_authority: f32,
	residual_scale: f32,
	residual_clamp: f32,
	// --- Overactuated Phase 2 (APPENDED at END; layout must match Metal Params).
	// 1 ⇒ the residual composes on the allocator-LQR baseline (buffer 28)
	// instead of the quad PID.
	alloc_baseline: u32,
	// Residual neutral anchor (ABI 11) — mode-derived neutral since ABI 12
	// (cell_mode::neutral_decode; also the delta-control neutral in-kernel).
	residual_neutral: f32,
	// Memory mode of the population's cells (ABI 12): 0 TERNARY / 1-2 QUAD /
	// 3 BINARY (antagonist-pair output decode). APPENDED at END — layout must
	// match the Metal Params exactly.
	memory_mode: u32,
	// Output decode TOPOLOGY (03/08/2026): WNN_DECODE_CUMULATIVE/ANTAGONIST.
	// Orthogonal to memory_mode — see cell_mode.rs. APPENDED at END.
	output_decode: u32,
	// --- W2.4 D5/D6/D7 (APPENDED at END; layout must match the Metal Params
	//     exactly). 0 = exactly-off = the bit-identical pre-W2.4 rollout. ---
	dist_dropout_prob: f32,
	dist_dropout_len_steps: u32,
	dist_obs_delay_steps: u32,
	dist_torque_scale_jitter: f32,
	// --- FIRMWARE PID CASCADE (APPENDED at END; layout must match the Metal Params
	//     exactly — every field here is 4 bytes, so the two structs stay sequential
	//     with no padding to reason about). pidfw_on = 0 keeps the legacy single-loop
	//     pid_step, which is the bit-identical pre-cascade rollout. ---
	// Gains are ALREADY SI (rad, rad/s, newtons): Python's _SiGains.from_firmware is
	// the one place degrees and actuator counts exist. Layout per loop is
	// [roll, pitch, yaw] x [kp, ki, kd, i_limit].
	pidfw_on: u32,
	pidfw_att: [f32; 12],
	pidfw_rate: [f32; 12],
	pidfw_out_limit_n: f32,
	pidfw_hover_n: f32,
	pidfw_k_thrust: f32,
	pidfw_decimation: u32,
	// lpf2p coefficients b0,b1,b2,a1,a2 PRECOMPUTED ON THE HOST. Deliberate: deriving
	// them in-shader from tan/cos would let the GPU and CPU disagree about the filter
	// in the last bits, and the filter is the term that decides stability.
	pidfw_lpf: [f32; 5],
	pidfw_filter_on: u32,
	// L1 d̂ observer (06/08/2026), appended at the END of BOTH structs in lockstep.
	// dhat_on=0 ⇒ the pre-L1 feature set, bit-identical.
	dhat_on: u32,
	dhat_b: [f32; 3],
	dhat_l_gain: f32,
	// Non-uniform delta alphabet (09/08/2026), appended at the END of BOTH structs
	// in lockstep. delta_gamma=1.0 ⇒ the original piecewise-linear map, bit-identical.
	delta_gamma: f32,
	// Output-side disturbance observer (10/08/2026), appended at the END of BOTH
	// structs in lockstep. dhat_ff=0 ⇒ pre-DOB behaviour, bit-identical.
	dhat_ff: u32,
	dhat_ff_clamp: f32,
	// + 1 (motor lag, 12/08/2026). Molchanov eq. (7) 2% SETTLING time T (s);
	// 0 => OFF and bit-identical. APPENDED AT THE END of both structs, per the
	// lockstep convention documented in rollout_params_size_lockstep.
	motor_settling_time_s: f32,
	// + 9 (scope C stage 1 vertical channel, 13/08/2026). Same lockstep rule:
	// APPENDED AT THE END of BOTH structs, in this exact order.
	// obs_* are the feature toggles the kernel copies into its stack-local
	// FwdParams (the per-step vert_* observation lives THERE, refreshed in-loop
	// from the kernel's own z/vz — it is not a uniform). translation_on gates the
	// z/vz integration; mass/target_altitude/collective_cmd_frac/lambda_alt are
	// the plant + reward knobs. All zero ⇒ the attitude-only path.
	obs_collective_cmd: u32,
	obs_alt_err: u32,
	obs_vz: u32,
	translation_on: u32,
	mass: f32,
	target_altitude: f32,
	collective_cmd_frac: f32,
	lambda_alt: f32,
	// + 3 (scope C stage 2 horizontal channel, 14/08/2026). Same lockstep rule:
	// APPENDED AT THE END of BOTH structs, in this exact order. The per-step
	// horizontal observation lives in FwdParams, refreshed in-loop from the
	// kernel's own x/y state; lambda_pos=0 and both flags 0 ⇒ stage-1 exact.
	obs_pos_err_xy: u32,
	obs_vel_xy: u32,
	lambda_pos: f32,
	// ARM D (14/08/2026), appended in lockstep with the shader twin: output
	// layer samples the full K-frame window (sn=0 only).
	out_full_window: u32,
	frame_stride: u32,
	// + 10 (ABI 32, 31/10/2026), appended in lockstep with the shader twin.
	// Real-life plant: imu_specific_force=1 ⇒ sensors[3..5] read the per-thread
	// specific force (thrust + drag over mass, body frame) while translating;
	// rotor_drag = linear k_d (1/s) on the horizontal body velocity (0 ⇒ the
	// legacy translation ops, bit-identical).
	imu_specific_force: u32,
	rotor_drag: f32,
	// CTRL-17 G5: attitude error vs the position loop's tilt reference
	// (att_ref_on=0 ⇒ the legacy identity target). Shape = PositionLoop::shape.
	att_ref_on: u32,
	att_ref_bxy: f32,
	att_ref_omega: f32,
	att_ref_zeta: f32,
	att_ref_max_tilt: f32,
	// WNN attitude features from a per-thread Mahony estimator (bit-identical twin
	// of mahony_f32.rs MahonyF32 — the rivals' filter too; warm-started from q0 like the rivals).
	att_est_on: u32,
	est_kp: f32,
	est_ki: f32,
	// + 11 (ABI 38, CTRL-27 the cascade controller), appended in lockstep with the
	// shader twin. ctbr_on=0 ⇒ the ABI-37 rollout. The inner rate stage reads the
	// pidfw_* block (filled from the controller's CtbrSpec; residual is refused
	// under CTBR so the block is free). See CtbrGpu.
	ctbr_on: u32,
	ctbr_range: [f32; 4],
	ctbr_gamma: [f32; 4],
	ctbr_hover_pwm: f32,
	ctbr_outer_pid: u32,
	// + 10 (CTRL-38, ABI 41), appended in lockstep with the shader twin: the cascade
	// student's input blocks (cascade_obs.rs). cas_rate_i=1 ⇒ append the inner rate
	// loop's I/i_limit (read from the CTBR stage slots); cas_dhat=1 ⇒ run the
	// teacher's offset-free observer (cascade_dhat.rs) on the applied command with
	// torque gains cas_c, clamp cas_clamp, k_thrust cas_kt, gain cas_l_gain. Both 0
	// ⇒ the ABI-40 rollout. See CascadeGpu.
	cas_rate_i: u32,
	cas_dhat: u32,
	cas_c: [f32; 3],
	cas_clamp: [f32; 3],
	cas_kt: f32,
	cas_l_gain: f32,
	// + 7 (CTRL-48, ABI 45), appended in lockstep with the shader twin: the unabsorbed-
	// disturbance block (cascade_obs.rs a3). cas_resid=1 ⇒ the rate-I value and the
	// observer run even when a1/a2 are not emitted, and d̂·inv_a + w·(I/L) is appended
	// after them. 0 ⇒ the ABI-44 rollout.
	cas_resid: u32,
	cas_resid_inv_a: [f32; 3],
	cas_resid_w: [f32; 3],
	// + 1 (CTRL-46, ABI 46), appended in lockstep with the shader twin: the Mahony-bias
	// predictor block (att_bias_pred.rs), 2 features at the very tail. 0 ⇒ ABI 45.
	abp_on: u32,
	// + 1 (ARM 3, 12/11/2026), appended in lockstep with the shader twin: the yaw-
	// integral leak (== integral_leak unless --yaw-integral-leak).
	yaw_integral_leak: f32,
	// + 8 (L3 of block 10, ABI 51), appended in lockstep with the shader twin: the
	// altitude integrator shaping the student's alt_err observation
	// (AltitudeIntegrator::gpu_gains: [k_e, k_i, k_v, i_max, w2, c, az_limit]).
	alt_int_on: u32,
	alt_int_g: [f32; 7],
	// + 5 (L1 of block 10, ABI 51), appended in lockstep: the tilt-reference,
	// bias-corrected roll/pitch error — the position loop's shape (TiltRefErr::shape).
	tre_on: u32,
	tre_shape: [f32; 4],
	// + 2 (L2y of block 10, ABI 51), appended in lockstep with the shader twin: the yaw
	// error against the trim-shifted target, target2 − κ·cresid_z (YawTrimErr::kappa).
	yte_on: u32,
	yte_kappa: f32,
	// + 1 (L2y' of block 10, ABI 52), appended in lockstep with the shader twin: κ of the
	// proportional-only yaw shift; read only by the FC_YAW_TRIM_P(4) specialization.
	ytp_kappa: f32,
	// + 1 (lever 1, ABI 55), appended in lockstep with the shader twin: the anchored yaw
	// heading follows the student's own Mahony quaternion (score: live; train/record: yh_rec).
	yfe_on: u32,
	// + 1 (ABI 57, --delta-max-yaw), appended in lockstep with the shader twin: the yaw bank's
	// delta_max (== delta_max when unset ⇒ the kernel's `m == 3 ? delta_max_yaw : delta_max`
	// selects the SAME value — flag-off arithmetic unchanged).
	delta_max_yaw: f32,
	// + 2 (ABI 58, --yaw-trim-ff), appended in lockstep: the yaw-rate feed-forward on the held
	// setpoint of bank 3 (cT; read only when yff_on).
	yff_on: u32,
	yff_ct: f32,
	// + 6 (ABI 62, CTRL-69), appended in lockstep: the rate-loop inputs, read only by the
	// FC_RATE_LOOP_OBS(5) specialization — rate-I's emitted axes, the rate-error block's
	// emitted axes (0 = off), its low-pass α and the per-axis 1/range (rate_err_lpf.rs).
	cas_rate_i_mask: u32,
	cas_rerr_mask: u32,
	cas_rerr_alpha: f32,
	cas_rerr_inv: [f32; 3],
	// + 1 (ABI 63, CTRL-74, --delta-leak-yaw), appended in lockstep with the shader twin: the
	// yaw bank's output leak (== delta_leak when unset ⇒ the kernel's `m == 3 ? delta_leak_yaw
	// : delta_leak` selects the SAME value — flag-off arithmetic unchanged).
	delta_leak_yaw: f32,
	// + 1 (ABI 64, CTRL-80, --obs-yaw-lead), appended in lockstep with the shader twin: τ of
	// the yaw LEAD input; read only by the FC_YAW_LEAD(6) specialization.
	ylead_tau: f32,
	// + 2 (ABI 65, CTRL-86 S1/S2), appended in lockstep with the shader twin: the motor lag's
	// spin-down settling time (0 ⇒ symmetric: the kernel then uses motor_settling_time_s, the
	// ABI-64 coefficient) and the plant's armed-idle floor (0 ⇒ none, the ABI-64 path).
	motor_settling_time_down_s: f32,
	pwm_min: f32,
	// + 3 (ABI 66, CTRL-83), appended in lockstep with the shader twin: the actuator TWINS'
	// design settling time (== motor_settling_time_s unless D1 holds the model nominal) and
	// the D3 payload step (u32::MAX = off; scale 1.0).
	twin_settling_time_s: f32,
	payload_step_idx: u32,
	payload_mass_scale: f32,
	// + 7 (ABI 71, CTRL-84), appended in lockstep with the shader twin: the MLP head's widths,
	// activation and blob placement in the thresholds buffer (read only under FC_MLP(9)).
	mlp_in: u32,
	mlp_h0: u32,
	mlp_h1: u32,
	mlp_out: u32,
	mlp_act: u32,
	mlp_off: u32,
	mlp_stride: u32,
	// + 12 (ABI 75, CTRL-100), appended in lockstep with the shader twin: the position sensor
	// (PosSensorSpec::gpu_fields), read only under FC_POS_SENSOR(11).
	ps_f: [f32; 8],
	ps_u: [u32; 4],
	// + 9 (ABI 78, CTRL-101), appended in lockstep with the shader twin, read only under
	// FC_TRACK(12): the tracking rows (count, ev on, ar on), the reference table (rows per
	// episode, lead steps, per-episode?, float offset in buffer 30), the metric window start
	// and the D7 lost-track threshold.
	trk_n: u32,
	trk_ev: u32,
	trk_ar: u32,
	trk_rows: u32,
	trk_lead: u32,
	trk_per_ep: u32,
	trk_off: u32,
	trk_w0: u32,
	trk_crash_m: f32,
	// + 2 (Amendment 2): cos / sin of the G5 tilt clamp (track_g5::g5_consts), FC_TRACK only.
	trk_g5_cos: f32,
	trk_g5_sin: f32,
	// + 1 (CTRL-117, ABI 85), appended in lockstep with the shader twin, FC_TRACK only: the rows
	// past row k the G5 reference's feed-forward reads (AttErrRef::track_ff_rows) — trk_lead
	// under `led` (the ABI-84 kernel bit for bit), 0 under `now`.
	trk_att_lead: u32,
	// + 17 (CTRL-131/132, ABI 86), appended in lockstep with the shader twin, read only by the
	// FC_XTAIL(13) specialization: the extra tail rows (tail_extra.rs XtGpu) — count (inside
	// trk_n), the position-error integral (on, leak, 1 − leak), the outer twins (count, sources).
	xt_n: u32,
	xt_posi: u32,
	xt_leak: f32,
	xt_gain: f32,
	xt_twin_n: u32,
	xt_src: [u32; crate::tail_extra::MAX_TWINS],
	// + 1 (CTRL-144 arm B, ABI 88), appended in lockstep with the shader twin, FC_XTAIL(13) only:
	// 1 ⇒ the fz_err row (the law's shape is tre_shape: the student's own tilt law).
	xt_fz: u32,
	// + 1 (CTRL-155 A1, ABI 101), appended in lockstep with the shader twin: the CTBR banks that
	// decode absolutely under the delta law (CtbrSpec.absolute_banks; 0 = none, bit-identical).
	ctbr_abs_mask: u32,
	// + 1 (CTRL-155 A2, ABI 101), appended in lockstep with the shader twin, FC_CASCADE_OBS only:
	// 1 ⇒ the cascade block a5 (previous setpoint / range per bank, first in the block).
	cas_sp_prev: u32,
	// + 1 (CTRL-173, ABI 114), appended in lockstep with the shader twin, FC_ALLIN only: the track-fail
	// distance (m).
	ain_fail_m: f32,
	// + 1 (CTRL-173, ABI 115), appended in lockstep with the shader twin: the firmware cascade's OWN timestep
	// (s, f32) — the CPU PidCh's dt = (1 / attitude_hz) as f32. The kernel used dt · decimation in f32, which
	// differs by an ulp off 500 Hz (0.010000001 vs 0.01 at 100 Hz) and forked the residual / CTBR cascade.
	pidfw_dt: f32,
	// + 1 (CTRL-175, ABI 116), appended in lockstep with the shader twin, FC_XPLANT only: the float offset of
	// [CfNominal | per-episode records] in buffer 30 (xp_batch.rs).
	xp_off: u32,
	/// CTRL-175: the CTRL-110 head's description (mlp_gpu_spec.rs), zeros without one.
	mlpx: [u32; crate::mlp_gpu_spec::WORDS],
}

/// CTRL-38: the cascade feature blocks as the score kernel needs them, read off the
/// controller's own CascadeObs (never re-derived). Default = both off.
#[derive(Clone, Copy, PartialEq, Default)]
struct CascadeGpu
{
	/// a1 / a2 EMITTED (the observer may run for a3 alone — its constants below are
	/// filled whenever it exists).
	rate_i: bool,
	dhat: bool,
	c: [f32; 3],
	clamp: [f32; 3],
	kt: f32,
	/// CTRL-48 a3: the residual's scale; None ⇒ off.
	resid: Option<crate::cascade_obs::CasResidual>,
	/// ABI 62: a1's emitted axes (AXES_ALL when a1 is off or whole) and a4 (None ⇒ off).
	rate_i_mask: u8,
	rerr: Option<crate::rate_err_lpf::RateErrConsts>,
	/// ABI 101 (CTRL-155 A2): a5, the previous setpoint per bank (the kernel reads its own
	/// CTBR accumulator; the scale is the bank range it already holds).
	sp_prev: bool,
}

impl CascadeGpu
{
	fn from_controller(c: &WnnController) -> Self
	{
		let Some(o) = c.cascade_obs_ref()
		else
		{
			return CascadeGpu::default();
		};
		let d = o.observer();
		CascadeGpu {
			rate_i: o.rate_i_on(),
			dhat: o.dhat_on(),
			resid: o.residual(),
			rate_i_mask: if o.rate_i_on() { o.rate_i_mask() } else { crate::rate_err_lpf::AXES_ALL },
			rerr: o.rate_err().map(|f| f.consts()),
			c: d.map_or([0.0; 3], |d| d.torque_gain().map(|v| v as f32)),
			clamp: d.map_or([0.0; 3], |d| d.clamp().map(|v| v as f32)),
			kt: d.map_or(0.0, |d| d.k_thrust() as f32),
			sp_prev: o.sp_prev_on(),
		}
	}

	/// ABI 101 (CTRL-155 A2): the REPLAY kernels (train / record / split) re-apply the recorded
	/// cascade values (cas_rec) and do not carry the a5 stream. Refused loudly there: the CPU
	/// trainer (the flown device) and the CPU split replay it (ReplayObs.sp_prev). Rule 6b: raised
	/// on CTRL-155 — extend cas_rec with the four values if a GPU trainer is ever flown with a5.
	fn refuse_replay(&self, site: &str) -> Result<(), String>
	{
		if self.sp_prev
		{
			return Err(format!("{site}: the CTBR previous-setpoint block (obs_sp_prev) is not carried by the replay \
			                    kernels yet (no a5 stream in cas_rec) — CPU fallback required (CTRL-155 A2)"));
		}
		Ok(())
	}

	/// Any block on (the FC_CASCADE_OBS pipeline is needed).
	fn any(&self) -> bool
	{
		self.rate_i || self.dhat || self.resid.is_some() || self.rerr.is_some() || self.sp_prev
	}

	/// ABI 62: the FC_RATE_LOOP_OBS(5) specialization is needed — an axis subset of
	/// rate-I, or the rate-error block. Off ⇒ the ABI-61 pipelines exactly.
	fn rate_loop_obs(&self) -> bool
	{
		self.rate_i_mask != crate::rate_err_lpf::AXES_ALL || self.rerr.is_some()
	}

	/// The kernel's (rate-I mask, rate-error mask) uniforms (0 = rate error off).
	fn masks(&self) -> (u32, u32)
	{
		(self.rate_i_mask as u32, self.rerr.map_or(0, |f| f.mask as u32))
	}
}

/// ABI 38: the cascade controller as the score kernel needs it — the bank alphabet
/// and the inner rate stage, derived from the controller's CtbrSpec through the
/// SAME RateStageFw the CPU flies (gains, saturation, hover, decimation and the
/// lpf2p coefficients are read off the Rust object, never re-derived).
#[derive(Clone, Copy, PartialEq)]
struct CtbrGpu
{
	range: [f32; 4],
	gamma: [f32; 4],
	/// ABI 101 (CTRL-155 A1): CtbrSpec.absolute_banks (part of the population-uniform contract).
	abs_mask: u8,
	hover_pwm: f32,
	stage: PidFwCfg,
	/// CTRL-38: the cascade input blocks (part of the population-uniform contract).
	cas: CascadeGpu,
}

impl CtbrGpu
{
	fn from_controller(c: &WnnController) -> Option<Self>
	{
		let ct = c.ctbr_ref()?;
		let rs = ct.spec.rate_stage();
		let lpf = rs.lpf_coeffs();
		let rate = rs.gains_flat();
		Some(CtbrGpu {
			range: ct.spec.range,
			gamma: ct.spec.gamma,
			abs_mask: ct.spec.absolute_banks,
			hover_pwm: rs.hover_pwm() as f32,
			stage: PidFwCfg {
				att: [0.0; 12],
				rate: std::array::from_fn(|i| rate[i] as f32),
				out_limit_n: rs.out_limit_n() as f32,
				hover_n: rs.hover_thrust_n() as f32,
				k_thrust: rs.k_thrust() as f32,
				decimation: rs.decimation(),
				dt: rs.dt_rate() as f32,
				lpf: lpf.map_or([0.0; 5], |l| std::array::from_fn(|i| l[i] as f32)),
				filter_on: lpf.is_some() as u32,
			},
			cas: CascadeGpu::from_controller(c),
		})
	}
}

impl PartialEq for PidFwCfg
{
	fn eq(&self, o: &Self) -> bool
	{
		self.att == o.att
			&& self.rate == o.rate
			&& self.out_limit_n == o.out_limit_n
			&& self.hover_n == o.hover_n
			&& self.k_thrust == o.k_thrust
			&& self.decimation == o.decimation
			&& self.lpf == o.lpf
			&& self.filter_on == o.filter_on
	}
}

/// 06/11/2026: the thread-private capacities of controller_rollout.metal
/// (MAX_FEATURES, MAX_RING_FLOATS). Before this guard a 26-feature production
/// controller overflowed the kernel's 21-slot sensor array silently.
/// ABI 101 (CTRL-157): 40 -> 48 in lockstep with the shader (37 tracking-base rows + 4 mid twins = 41).
pub(crate) const GPU_MAX_FEATURES: usize = 48;
/// ABI 102 (CTRL-160): 168 -> 192 = MAX_FEATURES x the production window 4 (43 rows x 4 = 172 was refused).
pub(crate) const GPU_MAX_RING_FLOATS: usize = 192;

pub(crate) fn kernel_feature_dims_ok(site: &str, num_features: usize, window: usize) -> Result<(), String>
{
	if num_features > GPU_MAX_FEATURES || window * num_features > GPU_MAX_RING_FLOATS
	{
		return Err(format!(
			"{site}: num_features={num_features} × window={window} exceeds the Metal kernel's \
			 thread-private capacity (MAX_FEATURES={GPU_MAX_FEATURES}, ring {GPU_MAX_RING_FLOATS} floats) — \
			 CPU fallback required."
		));
	}
	Ok(())
}


#[cfg(test)]
impl ControllerRolloutEvaluator
{
	/// TEST-ONLY (ABI 61 estimator probe): the rollout library exactly as compiled for
	/// scoring (rollout_compile_options: strict since ABI 114), with its device and queue.
	pub(crate) fn test_parts(&self) -> (&Device, &CommandQueue, &Library)
	{
		(&self.device, &self.queue, &self.library)
	}
}

/// CTRL-173 (ABI 114): THE compile options of every library built from controller_rollout.metal (the
/// scorer, the trainer, the BPTT walker). STRICT IEEE f32: fast-math OFF, so divide, sqrt and the
/// transcendentals' namespace are the precise ones; the file's `#pragma METAL fp contract(off)` keeps
/// every multiply and add separately rounded (no FMA fusion). Together with the shared basic-op
/// transcendentals (core/shaders/common.metal wnn_det_*, ram_core::det_math) the kernel performs the
/// CPU scorer's f32 operations in the CPU's order, so a closed-loop episode is the same trajectory bit
/// for bit (ctrl173_strict_fp_tests.rs). Before ABI 114 the libraries compiled with the default
/// (fast-math) options.
pub(crate) fn rollout_compile_options() -> CompileOptions
{
	let opts = CompileOptions::new();
	opts.set_fast_math_enabled(false);
	opts
}

pub struct ControllerRolloutEvaluator
{
	device: Device,
	queue: CommandQueue,
	library: Library,
	pipeline: ComputePipelineState,
	// Overactuated Phase 1: specialized pipelines keyed by rotor count N
	// (HAS_GEOMETRY=true is implied — the legacy quad is `pipeline` above).
	// RefCell: score() is &self and the evaluator is single-threaded per call.
	// CTRL-46: keyed (N, abp) — the bias-predictor constant composes with geometry.
	geom_pipelines: std::cell::RefCell<std::collections::HashMap<(u32, bool, bool), ComputePipelineState>>,
	// CTRL-38: the FC_CASCADE_OBS=true specialization (cascade input blocks on),
	// built on first use. The default pipeline above dead-strips the blocks.
	// CTRL-46: keyed (cascade, abp) — FC_ATT_BIAS_PRED(3) composes with it.
	// ABI 52: keyed (cascade, abp, ytp) — FC_YAW_TRIM_P(4) composes with both.
	// ABI 62: keyed (cascade, abp, ytp, rate_loop_obs) — FC_RATE_LOOP_OBS(5) composes.
	// ABI 64: keyed (.., yaw_lead) — FC_YAW_LEAD(6) composes (and alone selects this map:
	// the lead input needs neither the cascade blocks nor the bias predictor).
	// ABI 65: keyed (.., act_ext) — FC_ACTUATOR_EXT(7) composes (and alone selects this map).
	// ABI 68: keyed (.., ep_lag) — FC_EP_LAG(8) composes (and alone selects this map).
	// ABI 70: keyed (.., ep_jit) — FC_EP_JIT(9) composes (and alone selects this map).
	// ABI 71: keyed (.., mlp) — FC_MLP(10) composes (and alone selects this map).
	// ABI 75: keyed (.., pos_sensor) — FC_POS_SENSOR(11) composes (and alone selects this map).
	// ABI 78: keyed (.., track) — FC_TRACK(12) composes (and alone selects this map).
	// ABI 86: keyed (.., xt) — FC_XTAIL(13) composes (it needs FC_TRACK).
	// ABI 90: keyed (.., mis) — FC_MISSION(14) composes (it needs FC_TRACK).
	// ABI 91: keyed (.., sf) — FC_SF_REWARD(15) composes (CTRL-147, the SimpleFlight return).
	// ABI 98: keyed (.., wob) — FC_TILT_WOBBLE(16) composes (CTRL-151, the hold tilt wobble trace).
	// ABI 114: keyed (.., trj) — FC_TRAJ(18) composes (CTRL-173, the test-only trajectory trace).
	cascade_obs_pipeline: std::cell::RefCell<std::collections::HashMap<([bool; 20], u32), ComputePipelineState>>,
	/// TEST-ONLY (ABI 38 label-replay identity on the GPU): Some(firmware attitude
	/// gains) ⇒ a CTBR population's outer setpoint is the in-kernel firmware attitude
	/// half (ctbr_outer_pid) instead of the WNN decode.
	#[cfg(test)]
	pub(crate) test_ctbr_outer_pid: std::cell::Cell<Option<[f32; 12]>>,
	/// TEST-ONLY (CTRL-146): Some ⇒ every mission dispatch also hands back each episode's raw
	/// kernel trace, in the per-episode rows' order, so the parity
	/// tests can pin the trace against the kernel's own 7-float sink.
	#[cfg(test)]
	pub(crate) test_mission_traces: std::cell::RefCell<Option<Vec<Vec<f32>>>>,
	/// TEST-ONLY (CTRL-173): Some ⇒ every dispatch runs FC_TRAJ(18) and appends each (genome,
	/// episode)'s per-step trajectory trace (crate::traj_trace layout) as (genome, global episode,
	/// trace). The CPU/GPU bit-identity parity (ctrl173_strict_fp_tests.rs) reads it.
	#[cfg(test)]
	pub(crate) test_traj_traces: std::cell::RefCell<Option<Vec<(usize, usize, Vec<f32>)>>>,
}

/// CTRL-84 (ABI 71): the population's MLP heads as the score kernel needs them.
pub(crate) struct MlpPopulation
{
	/// [in, h0, h1 (0 = one hidden layer), out]
	pub(crate) dims: [u32; 4],
	pub(crate) act: u32,
	/// floats per genome blob (MlpHead::gpu_blob)
	pub(crate) stride: u32,
	/// every genome's blob, genome-major
	pub(crate) blobs: Vec<f32>,
	/// CTRL-168 (ABI 109): the heads are DWCs (FC_DWC(17); the blob is DwcHead::gpu_blob).
	pub(crate) dwc: bool,
	/// CTRL-175 (ABI 116): the CTRL-110 head's description (FC_MLPX(21)); None = the ABI-83 head's own pipeline.
	pub(crate) ext: Option<[u32; crate::mlp_gpu_spec::WORDS]>,
}

/// None when no controller carries a head; refuses a population that mixes heads and WNNs or
/// head shapes (the kernel is specialized once per dispatch).
pub(crate) fn mlp_population(controllers: &[&WnnController]) -> Result<Option<MlpPopulation>, String>
{
	let Some(h0) = controllers[0].mlp_head_ref()
	else
	{
		if controllers.iter().any(|c| c.mlp_head_ref().is_some())
		{
			return Err("score_controllers_metal: the population mixes MLP heads and WNN lookups — score each kind separately".into());
		}
		return Ok(None);
	};
	h0.gpu_fits().map_err(|e| format!("score_controllers_metal: {e}"))?;
	let dwc = h0.dwc().is_some();
	let mut blobs = Vec::new();
	for c in controllers
	{
		match c.mlp_head_ref()
		{
			Some(h) if if dwc { h.same_dwc_shape(h0) } else { h.same_shape(h0) } => blobs.extend(h.gpu_blob()),
			_ => return Err("score_controllers_metal: the MLP population is not uniform in shape (widths/activation, or DWC circuit)".into()),
		}
	}
	let stride = (blobs.len() / controllers.len()) as u32;
	let ext = if h0.is_abi83() { None } else { Some(crate::mlp_gpu_spec::words(h0, controllers[0].physical_dt())?) };
	Ok(Some(MlpPopulation { dims: mlp_dims(h0), act: h0.act().code(), stride, blobs, dwc, ext }))
}

/// [in, h0, h1 (0 = one hidden layer), out]; a DWC head (CTRL-168) has no dense hidden layers.
fn mlp_dims(h: &crate::mlp_head::MlpHead) -> [u32; 4]
{
	let hid = h.hidden();
	let h0 = hid.first().copied().unwrap_or(0) as u32;
	[h.in_dim() as u32, h0, hid.get(1).copied().unwrap_or(0) as u32, h.out_dim() as u32]
}

impl ControllerRolloutEvaluator
{
	/// CTRL-84 test hook: run `controller_mlp_forward` (the kernel's mlp_forward) on `n` inputs.
	#[cfg(test)]
	pub(crate) fn mlp_forward_gpu(&self, h: &crate::mlp_head::MlpHead, feats: &[f32], n: usize) -> Result<Vec<f32>, String>
	{
		h.gpu_fits()?;
		let d = mlp_dims(h);
		let dims: [u32; 6] = [n as u32, d[0], d[1], d[2], d[3], h.act().code()];
		self.head_kernel_gpu("controller_mlp_forward", &h.gpu_blob(), feats, n * h.out_dim(), &dims)
	}

	/// CTRL-175 test hook: run `controller_mlpx_forward` on `n` inputs -> per input the outputs, then expm1(-|x0|).
	#[cfg(test)]
	pub(crate) fn mlpx_forward_gpu(&self, h: &crate::mlp_head::MlpHead, feats: &[f32], n: usize) -> Result<Vec<f32>, String>
	{
		let mut dims = vec![n as u32, h.in_dim() as u32, h.out_dim() as u32];
		dims.extend(crate::mlp_gpu_spec::words(h, 0.001)?);
		self.head_kernel_gpu("controller_mlpx_forward", &h.gpu_blob(), feats, n * (h.out_dim() + 1), &dims)
	}

	/// CTRL-168 test hook: run `controller_dwc_forward` (the kernel's dwc_forward) on `n` inputs.
	#[cfg(test)]
	pub(crate) fn dwc_forward_gpu(&self, h: &crate::mlp_head::MlpHead, feats: &[f32], n: usize) -> Result<Vec<f32>, String>
	{
		h.dwc().ok_or("dwc_forward_gpu: not a DWC head")?;
		h.gpu_fits()?;
		let dims: [u32; 3] = [n as u32, h.in_dim() as u32, h.out_dim() as u32];
		self.head_kernel_gpu("controller_dwc_forward", &h.gpu_blob(), feats, n * h.out_dim(), &dims)
	}

	/// One thread per input row: buffers (feats, blob, outs, dims) -> the `n_out` output floats.
	#[cfg(test)]
	fn head_kernel_gpu(&self, name: &str, blob: &[f32], feats: &[f32], n_out: usize, dims: &[u32]) -> Result<Vec<f32>, String>
	{
		let func = self
			.library
			.get_function(name, Some(ram_core::mtl::FunctionConstantValues::new()))
			.map_err(|e| format!("{name}: {e}"))?;
		let p = self.device.new_compute_pipeline_state_with_function(&func).map_err(|e| e.to_string())?;
		let (b_x, b_blob, b_out, b_dims) = (self.buf(feats), self.buf(blob), self.buf(&vec![0.0f32; n_out]), self.buf(dims));
		let cmd = self.queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		enc.set_compute_pipeline_state(&p);
		for (i, b) in [&b_x, &b_blob, &b_out, &b_dims].into_iter().enumerate()
		{
			enc.set_buffer(i as u64, Some(b), 0);
		}
		let tg = p.max_total_threads_per_threadgroup().min(64);
		enc.dispatch_threads(ram_core::mtl::MTLSize::new(dims[0] as u64, 1, 1), ram_core::mtl::MTLSize::new(tg, 1, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();
		let ptr = b_out.contents() as *const f32;
		Ok(unsafe { std::slice::from_raw_parts(ptr, n_out) }.to_vec())
	}

	/// The rollout library's full source: common.metal + marker_slots + controller_rollout.
	pub(crate) const ROLLOUT_SRC: &'static str = concat!(
		include_str!("../core/shaders/common.metal"),
		"\n",
		include_str!("../core/shaders/marker_slots.metal"),
		"\n", // GPU cell-write primitives (controller_train)
		include_str!("shaders/crazyflow.metal"),
		"\n",
		include_str!("shaders/mlp_head_ext.metal"),
		"\n", // CTRL-175: the foreign plant (FC_XPLANT)
		include_str!("shaders/ordinary_day.metal"),
		"\n",
		include_str!("shaders/controller_rollout.metal"),
	);

	pub fn new() -> Result<Self, String>
	{
		Self::new_with(Self::ROLLOUT_SRC, &rollout_compile_options())
	}

	/// The evaluator on an explicit source + options: `new` is the production pair; the CTRL-173
	/// speed bench builds the pre-ABI-111 fast-math library beside it.
	pub(crate) fn new_with(src: &str, opts: &CompileOptions) -> Result<Self, String>
	{
		let device = Device::system_default().ok_or("No Metal device found")?;
		let queue = device.new_command_queue();
		let library = device
			.new_library_with_source(src, opts)
			.map_err(|e| format!("controller_rollout.metal compile failed: {e}"))?;
		// controller_rollout declares function constants (overactuated Phase 1:
		// FC_HAS_GEOMETRY/FC_NUM_ROTORS) — Metal then REQUIRES specialized
		// function creation even for the default (quad) pipeline. An empty
		// constant set leaves both undefined → is_function_constant_defined
		// fallbacks give USE_GEOMETRY=false / NUM_ROTORS=4, i.e. the exact
		// legacy pipeline (generic path dead-stripped).
		let fcv = ram_core::mtl::FunctionConstantValues::new();
		let func = library
			.get_function("controller_rollout", Some(fcv))
			.map_err(|e| format!("kernel controller_rollout not found: {e}"))?;
		let pipeline = device
			.new_compute_pipeline_state_with_function(&func)
			.map_err(|e| format!("pipeline creation failed: {e}"))?;
		Ok(Self {
			device,
			queue,
			library,
			pipeline,
			geom_pipelines: std::cell::RefCell::new(std::collections::HashMap::new()),
			cascade_obs_pipeline: std::cell::RefCell::new(std::collections::HashMap::new()),
			#[cfg(test)]
			test_ctbr_outer_pid: std::cell::Cell::new(None),
			#[cfg(test)]
			test_mission_traces: std::cell::RefCell::new(None),
			#[cfg(test)]
			test_traj_traces: std::cell::RefCell::new(None),
		})
	}

	/// Get-or-create the specialized rollout pipeline for an N-rotor geometry:
	/// FC_HAS_GEOMETRY(0)=true + FC_NUM_ROTORS(1)=n → the compiler dead-strips
	/// the quad torque block and unrolls the generic loop at N. Cached per
	/// evaluator (ComputePipelineState clones are ObjC retains — cheap).
	/// CTRL-46: `abp` additionally defines FC_ATT_BIAS_PRED(3)=true.
	fn geometry_pipeline(&self, n: u32, abp: bool, ain: bool) -> Result<ComputePipelineState, String>
	{
		if let Some(p) = self.geom_pipelines.borrow().get(&(n, abp, ain))
		{
			return Ok(p.clone());
		}
		let fcv = ram_core::mtl::FunctionConstantValues::new();
		let has_geometry = true;
		fcv.set_constant_value_at_index(
			&has_geometry as *const bool as *const _,
			MTLDataType::Bool,
			0,
		);
		fcv.set_constant_value_at_index(&n as *const u32 as *const _, MTLDataType::UInt, 1);
		if abp
		{
			fcv.set_constant_value_at_index(&abp as *const bool as *const _, MTLDataType::Bool, 3);
		}
		// CTRL-173 (ABI 114): the all-in sinks (set ONLY when on, so every ABI-111 key is its pipeline).
		if ain
		{
			fcv.set_constant_value_at_index(&ain as *const bool as *const _, MTLDataType::Bool, 19);
		}
		let func = self
			.library
			.get_function("controller_rollout", Some(fcv))
			.map_err(|e| format!("controller_rollout specialization (N={n}, abp={abp}) failed: {e}"))?;
		let p = self
			.device
			.new_compute_pipeline_state_with_function(&func)
			.map_err(|e| format!("geometry pipeline creation (N={n}, abp={abp}) failed: {e}"))?;
		self.geom_pipelines.borrow_mut().insert((n, abp, ain), p.clone());
		Ok(p)
	}

	/// CTRL-38: get-or-create the FC_CASCADE_OBS(2)=true specialization (quad, no
	/// geometry — CTBR refuses geometry). Only it appends the cascade blocks.
	/// CTRL-46: `abp` = FC_ATT_BIAS_PRED(3)=true; a constant is set ONLY when on, so the
	/// (true, false) pipeline is the ABI-45 cascade pipeline exactly.
	#[allow(clippy::too_many_arguments)]
	fn cascade_obs_pipeline(
		&self,
		cas: bool,
		abp: bool,
		ytp: bool,
		rlo: bool,
		ylead: bool,
		act_ext: bool,
		ep_lag: bool,
		ep_jit: bool,
		mlp: bool,
		psens: bool,
		trk: bool,
		xt: bool,
		mis: bool,
		sf: bool,
		wob: bool,
		dwc: bool,
		trj: bool,
		ain: bool,
		mlpx: bool,
		day: bool,
		xp: u32,
	) -> Result<ComputePipelineState, String>
	{
		let key = ([cas, abp, ytp, rlo, ylead, act_ext, ep_lag, ep_jit, mlp, psens, trk, xt, mis, sf, wob, dwc, trj, ain, mlpx, day], xp);
		if let Some(p) = self.cascade_obs_pipeline.borrow().get(&key)
		{
			return Ok(p.clone());
		}
		let fcv = ram_core::mtl::FunctionConstantValues::new();
		let on = true;
		if cas
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 2);
		}
		if abp
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 3);
		}
		// ABI 52: L2y' (set ONLY when on, so every ABI-51 key is the ABI-51 pipeline).
		if ytp
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 4);
		}
		// ABI 62: the rate-loop inputs (set ONLY when on, so every ABI-61 key is the ABI-61 pipeline).
		if rlo
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 5);
		}
		// ABI 64: the yaw LEAD input (set ONLY when on, so every ABI-63 key is the ABI-63 pipeline).
		if ylead
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 6);
		}
		// ABI 65: the extended actuator (set ONLY when on, so every ABI-64 key is the ABI-64 pipeline).
		if act_ext
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 7);
		}
		// ABI 68: the training lag spread (set ONLY when on, so every ABI-66 key is the ABI-66 pipeline).
		if ep_lag
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 8);
		}
		// ABI 70: the CTRL-89 plant jitter (set ONLY when on, so every ABI-68 key is the ABI-68 pipeline).
		if ep_jit
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 9);
		}
		// ABI 71: the MLP head (set ONLY when on, so every ABI-70 key is the ABI-70 pipeline).
		if mlp
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 10);
		}
		// ABI 75: the position sensor (set ONLY when on, so every ABI-74 key is the ABI-74 pipeline).
		if psens
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 11);
		}
		// ABI 78: tracking (set ONLY when on, so every ABI-76 key is the ABI-76 pipeline).
		if trk
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 12);
		}
		// ABI 86: the extra tail rows (set ONLY when on, so every ABI-85 key is the ABI-85 pipeline).
		if xt
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 13);
		}
		// CTRL-146 (ABI 90): the mission trace (set ONLY when on, so every ABI-89 key is the ABI-89 pipeline).
		if mis
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 14);
		}
		// CTRL-147 (ABI 91): the SimpleFlight return (set ONLY when on, so every ABI-90 key is the ABI-90 pipeline).
		if sf
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 15);
		}
		// CTRL-151 (ABI 98): the hold tilt wobble trace (set ONLY when on, so every ABI-97 key is the ABI-97 pipeline).
		if wob
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 16);
		}
		// CTRL-168 (ABI 109): the DWC head inside the MLP slot (set ONLY when on, so every ABI-108 key is the ABI-108 pipeline).
		if dwc
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 17);
		}
		// CTRL-173 (ABI 114): the test-only trajectory trace (set ONLY when on).
		if trj
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 18);
		}
		// CTRL-173 (ABI 114): the all-in sinks (set ONLY when on).
		if ain
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 19);
		}
		// CTRL-175 (ABI 116): the CTRL-110 MLP heads (set ONLY when on, so a ReLU head's key is the ABI-115 pipeline).
		if mlpx
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 21);
		}
		// CTRL-219: the ordinary day (set ONLY when on, so every earlier key is the earlier pipeline).
		if day
		{
			fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 22);
		}
		// CTRL-175 (ABI 116): the cross-simulator plant (set ONLY when on).
		if xp != 0
		{
			fcv.set_constant_value_at_index(&xp as *const u32 as *const _, MTLDataType::UInt, 20);
		}
		let func = self
			.library
			.get_function("controller_rollout", Some(fcv))
			.map_err(|e| format!("controller_rollout specialization (cascade obs {cas}, abp {abp}, ytp {ytp}, ylead {ylead}, act_ext {act_ext}) failed: {e}"))?;
		let p = self
			.device
			.new_compute_pipeline_state_with_function(&func)
			.map_err(|e| format!("obs pipeline creation (cascade {cas}, abp {abp}, ep_lag {ep_lag}, ep_jit {ep_jit}, mlp {mlp}) failed: {e}"))?;
		self.cascade_obs_pipeline.borrow_mut().insert(key, p.clone());
		Ok(p)
	}

	fn buf<T>(&self, data: &[T]) -> Buffer
	{
		// Metal rejects zero-length buffers; pad to 1 element (never read — count=0).
		let n = data.len().max(1);
		let bytes = (n * mem::size_of::<T>()) as u64;
		if data.is_empty()
		{
			self
				.device
				.new_buffer(bytes, MTLResourceOptions::StorageModeShared)
		}
		else
		{
			self.device.new_buffer_with_data(
				data.as_ptr() as *const _,
				bytes,
				MTLResourceOptions::StorageModeShared,
			)
		}
	}

	/// Score a whole population closed-loop. Returns per-genome
	/// (mean_reward, mean_attitude_error_rad, stable_rate). q0/omega0 are the
	/// per-episode initial conditions (shared across genomes), flat
	/// (num_episodes*4) and (num_episodes*3) — sampled host-side to match the
	/// CPU eval set for parity.
	///
	/// Cooperative cancellation (added 31/05/2026): the full
	/// (num_genomes × num_episodes) dispatch is split into chunks of
	/// `EPISODES_PER_CHUNK` episodes each. Between chunks we poll
	/// `check_cancel()`; if set, we stop early and return the aggregate over
	/// whatever episodes completed. Genomes that received zero completed
	/// episodes get (0.0, 0.0, 0.0) — sentinel for "cancelled before any
	/// data" — so callers can filter them out of population statistics if
	/// they choose. The connectivity + sparse exports buffers are uploaded
	/// ONCE up front (per-controller state is constant across chunks); only
	/// the per-chunk q0/omega0/output buffers are re-allocated. Per-chunk
	/// overhead is on the order of milliseconds — negligible vs the ~25ms
	/// kernel work per chunk.
	#[allow(clippy::too_many_arguments)]
	pub fn score(
		&self,
		controllers: &[&WnnController],
		q0: &[f32],
		omega0: &[f32],
		num_episodes: usize,
		steps: usize,
		sim: (f32, f32, f32, [f32; 3], f32),
		k_drag: f32,
		motor_lag_s: f32,
		target: [f32; 3],
		dist: Option<crate::controller::Disturbance>,
		residual: Option<ResidualCfg>,
		geometry: Option<&[RotorGpu]>,
		alloc_baseline: Option<&crate::optimal::AllocBaseline>,
		stage1: Option<&crate::stage1::Stage1Cfg>,
	) -> Result<Vec<Vec<f64>>, String>
	{
		self.score_impl(
			controllers, q0, omega0, num_episodes, steps, sim, k_drag, motor_lag_s, target, dist,
			residual, geometry, alloc_baseline, stage1, None, None, None, None, None,
		)
	}

	/// CTRL-173 (ABI 114): `score_with_episodes` + the all-in sinks (axis_out / fail_out / lit_out,
	/// allin_sinks.rs) folded into `ain`. Measurement only: the aggregate and episode rows are those of
	/// the same call without it (pinned: ctrl173_strict_fp_tests).
	#[allow(clippy::too_many_arguments)]
	pub fn score_with_allin(
		&self,
		controllers: &[&WnnController],
		q0: &[f32],
		omega0: &[f32],
		num_episodes: usize,
		steps: usize,
		sim: (f32, f32, f32, [f32; 3], f32),
		k_drag: f32,
		motor_lag_s: f32,
		target: [f32; 3],
		dist: Option<crate::controller::Disturbance>,
		residual: Option<ResidualCfg>,
		geometry: Option<&[RotorGpu]>,
		alloc_baseline: Option<&crate::optimal::AllocBaseline>,
		stage1: Option<&crate::stage1::Stage1Cfg>,
		ain: &mut crate::allin_sinks::AllinSinks,
	) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>), String>
	{
		let mut episodes: Vec<Vec<f64>> = Vec::with_capacity(controllers.len() * num_episodes);
		let agg = self.score_impl(
			controllers, q0, omega0, num_episodes, steps, sim, k_drag, motor_lag_s, target, dist,
			residual, geometry, alloc_baseline, stage1, Some(&mut episodes), None, None, Some(ain), None,
		)?;
		Ok((agg, episodes))
	}

	/// CTRL-175 (ABI 116): one controller on a cross-simulator plant (xp_batch.rs, FC_XPLANT), with the
	/// per-episode rows, the all-in sinks and the cross-plant records.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn score_cross(
		&self,
		controller: &WnnController,
		q0: &[f32],
		omega0: &[f32],
		steps: usize,
		k: &crate::call_constants::CallConstants,
		target: [f32; 3],
		dist: Option<crate::controller::Disturbance>,
		s1: &crate::stage1::Stage1Cfg,
		episodes: &mut Vec<Vec<f64>>,
		ain: &mut crate::allin_sinks::AllinSinks,
		xp: &mut crate::xp_batch::XpBatch,
	) -> Result<(), String>
	{
		self.score_impl(
			&[controller], q0, omega0, q0.len() / 4, steps, (k.dt, k.arm, k.k_thrust, k.inertia, k.gravity), k.k_drag, k.motor_lag_s, target, dist,
			None, None, None, Some(s1), Some(episodes), None, None, Some(ain), Some(xp),
		)
		.map(|_| ())
	}

	/// Same dispatch as `score`, but ALSO hands back every episode the kernel
	/// scored (14/09/2026 — the per-episode buffers were read back and summed
	/// into per-genome means, then discarded; a 0/500 → 36/500 stable swing
	/// between the val and test seed sets could not be diagnosed). Each
	/// per-episode row is
	///   [genome_idx, episode_idx, stable, diverged, mean_err_rad, steady_rad,
	///    alt_err_m, pos_err_m, effort, jerk, steps]
	/// with `stable` computed by the SAME rule the aggregate uses
	/// (diverged == 0 && mean_err <= 5°). The aggregate rows are bit-identical
	/// to `score` — the reduction is untouched, only the discard is removed.
	#[allow(clippy::too_many_arguments)]
	pub fn score_with_episodes(
		&self,
		controllers: &[&WnnController],
		q0: &[f32],
		omega0: &[f32],
		num_episodes: usize,
		steps: usize,
		sim: (f32, f32, f32, [f32; 3], f32),
		k_drag: f32,
		motor_lag_s: f32,
		target: [f32; 3],
		dist: Option<crate::controller::Disturbance>,
		residual: Option<ResidualCfg>,
		geometry: Option<&[RotorGpu]>,
		alloc_baseline: Option<&crate::optimal::AllocBaseline>,
		stage1: Option<&crate::stage1::Stage1Cfg>,
	) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>), String>
	{
		let mut episodes: Vec<Vec<f64>> = Vec::with_capacity(controllers.len() * num_episodes);
		let agg = self.score_impl(
			controllers, q0, omega0, num_episodes, steps, sim, k_drag, motor_lag_s, target, dist,
			residual, geometry, alloc_baseline, stage1, Some(&mut episodes), None, None, None, None,
		)?;
		Ok((agg, episodes))
	}

	/// CTRL-151 (ABI 98): `score_with_episodes` + the HOLD tilt wobble (tilt_wobble.rs) of every
	/// (genome, episode), as [genome, episode, wobble rad (NaN = diverged)] in the episode rows' order.
	/// Measurement only: the aggregate and episode rows are those of the same call without it (pinned:
	/// ctrl151_wobble_tests). Refuses a tracking dispatch (the wobble is the hold metric).
	#[allow(clippy::too_many_arguments)]
	pub fn score_with_wobble(
		&self,
		controllers: &[&WnnController],
		q0: &[f32],
		omega0: &[f32],
		num_episodes: usize,
		steps: usize,
		sim: (f32, f32, f32, [f32; 3], f32),
		k_drag: f32,
		motor_lag_s: f32,
		target: [f32; 3],
		dist: Option<crate::controller::Disturbance>,
		residual: Option<ResidualCfg>,
		geometry: Option<&[RotorGpu]>,
		alloc_baseline: Option<&crate::optimal::AllocBaseline>,
		stage1: Option<&crate::stage1::Stage1Cfg>,
	) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<[f64; 3]>), String>
	{
		let mut episodes: Vec<Vec<f64>> = Vec::with_capacity(controllers.len() * num_episodes);
		let mut wob: Vec<[f64; 3]> = Vec::with_capacity(controllers.len() * num_episodes);
		let agg = self.score_impl(
			controllers, q0, omega0, num_episodes, steps, sim, k_drag, motor_lag_s, target, dist,
			residual, geometry, alloc_baseline, stage1, Some(&mut episodes), None, Some(&mut wob), None, None,
		)?;
		Ok((agg, episodes, wob))
	}

	/// CTRL-147 (ABI 91): `score_with_episodes` + the SimpleFlight return under FC_SF_REWARD
	/// (sf_reward.rs THE RETURN RULE): per genome [Σ return, Σ decisions paid, episodes], and per
	/// episode [genome, episode, return, decisions paid] in the episode rows' order. Measurement
	/// only: the aggregate rows and the episode rows are those of the same call without it (pinned:
	/// ctrl147_metal_sf_tests). Needs translation (stage1) and CTBR controllers.
	#[allow(clippy::too_many_arguments)]
	pub fn score_with_sf(
		&self,
		controllers: &[&WnnController],
		q0: &[f32],
		omega0: &[f32],
		num_episodes: usize,
		steps: usize,
		sim: (f32, f32, f32, [f32; 3], f32),
		k_drag: f32,
		motor_lag_s: f32,
		target: [f32; 3],
		dist: Option<crate::controller::Disturbance>,
		stage1: Option<&crate::stage1::Stage1Cfg>,
	) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<[f64; crate::sf_reward::SF_FLOATS]>, Vec<[f64; 4]>), String>
	{
		crate::sf_reward::require_sf(stage1.is_some(), controllers.iter().all(|c| c.ctbr_ref().is_some()), "score_controllers_metal")?;
		let mut episodes: Vec<Vec<f64>> = Vec::with_capacity(controllers.len() * num_episodes);
		let mut sf_rows: Vec<[f64; 4]> = Vec::with_capacity(controllers.len() * num_episodes);
		let agg = self.score_impl(
			controllers, q0, omega0, num_episodes, steps, sim, k_drag, motor_lag_s, target, dist,
			None, None, None, stage1, Some(&mut episodes), Some(&mut sf_rows), None, None, None,
		)?;
		let mut sums = vec![crate::sf_reward::SfSum::new(crate::sf_reward::SF_RESET_THRES_M); controllers.len()];
		for r in &sf_rows
		{
			sums[r[0] as usize].add(r[2], r[3] as u32);
		}
		Ok((agg, episodes, sums.iter().map(|s| s.flat()).collect(), sf_rows))
	}

	#[allow(clippy::too_many_arguments)]
	fn score_impl(
		&self,
		controllers: &[&WnnController],
		q0: &[f32],
		omega0: &[f32],
		num_episodes: usize,
		steps: usize,
		sim: (f32, f32, f32, [f32; 3], f32), // (dt, arm, k_thrust, inertia, gravity) ... k_drag below
		k_drag: f32,
		// MOTOR LAG: Molchanov eq. (7) 2% SETTLING time T (s); 0.0 = OFF and
		// bit-identical to every pre-12/08 rollout. Explicit rather than
		// defaulted so a caller cannot forget it exists and silently score a
		// lagged cohort on an unlagged plant (the class of silent no-op this
		// project keeps paying for).
		motor_lag_s: f32,
		target: [f32; 3],
		// W2 disturbances: None = clean rollout (pre-W2 behavior). The
		// Disturbance seed is the BASE seed; the kernel derives per-episode
		// seeds via the channel-15 hash on the GLOBAL episode index.
		dist: Option<crate::controller::Disturbance>,
		// E5 residual hybrid: None = pure-WNN. Some ⇒ the WNN output is composed as
		// a signed residual on an in-kernel baseline (quad PID, or the
		// allocator-LQR when alloc_baseline is set).
		residual: Option<ResidualCfg>,
		// Overactuated Phase 1: None = the legacy quad sim (bit-identical
		// pre-geometry pipeline). Some(table) ⇒ the CPU step_n twin: generic
		// r×F + spin-drag torque over the table's rotors on a specialized
		// pipeline. NOTE: dist.motor_asym is IGNORED on this path (mirrors
		// step_n_core — per-rotor asym is baked into the table's k_thrust).
		geometry: Option<&[RotorGpu]>,
		// Overactuated Phase 2: allocator-LQR residual baseline (requires
		// `residual` for scale/clamp; its pid gains are then unused). Built
		// from the NOMINAL geometry — pass the PERTURBED table via `geometry`.
		alloc_baseline: Option<&crate::optimal::AllocBaseline>,
		// SCOPE C STAGE 1 (13/08/2026): the vertical channel. None ⇒ every
		// pre-13/08 dispatch is bit-identical (the kernel's guards make it free).
		stage1: Option<&crate::stage1::Stage1Cfg>,
		// Per-episode sink (see score_with_episodes). None = the discard every
		// caller before 14/09/2026 got; the aggregate is identical either way.
		mut per_episode: Option<&mut Vec<Vec<f64>>>,
		// CTRL-147 (ABI 91): per-episode SimpleFlight returns [genome, episode, return, decisions paid]
		// (score_with_sf). None = FC_SF_REWARD undefined (the ABI-90 pipeline); Some never moves a row.
		mut sf_sink: Option<&mut Vec<[f64; 4]>>,
		// CTRL-151 (ABI 98): per-episode hold tilt wobble [genome, episode, rad] (score_with_wobble).
		// None = FC_TILT_WOBBLE undefined (the ABI-97 pipeline); Some never moves a row.
		mut wob_sink: Option<&mut Vec<[f64; 3]>>,
		// CTRL-173 (ABI 114): the all-in sinks (allin_sinks.rs). None = FC_ALLIN undefined (the ABI-111
		// pipeline); Some never moves a row.
		mut ain: Option<&mut crate::allin_sinks::AllinSinks>,
		// CTRL-175 (ABI 116): the cross-simulator plant (xp_batch.rs). None = FC_XPLANT undefined (the ABI-115
		// pipeline).
		mut xp: Option<&mut crate::xp_batch::XpBatch>,
	) -> Result<Vec<Vec<f64>>, String>
	{
		let g = controllers.len();
		if g == 0
		{
			return Ok(vec![]);
		}
		let (num_motors, levels, n_state, sbpn, obpn, bpf, window) = controllers[0].gpu_dims();
		// STAGE 1 feature toggles — uniform across the population like every
		// other obs_* (the batched evaluator already requires shape agreement).
		let (s1_cc, s1_ae, s1_vz) = controllers[0].vert_params();
		let (s2_pe, s2_vx) = controllers[0].horizontal_obs_flags();
		let out_fw = controllers[0].output_full_window_pub();
		if stage1.is_none() && (s1_cc || s1_ae || s1_vz || s2_pe || s2_vx)
		{
			return Err(
				"score_controllers_metal: the controller has stage-1 vertical \
			            FEATURES enabled but no stage-1 config was passed — it would read \
			            zeros where the CPU reads real values (the DOB frozen-accumulator \
			            failure mode). Pass the vertical draws or disable the features."
					.to_string(),
			);
		}
		if let Some(s1) = stage1
		{
			s1.validate(num_episodes)?;
		}
		if let Some(ab) = alloc_baseline
		{
			if residual.is_none()
			{
				return Err(
					"score_controllers_metal: alloc_baseline requires residual \
				            (scale/clamp) — pass residual cfg."
						.to_string(),
				);
			}
			if ab.num_rotors() != num_motors
			{
				return Err(format!(
					"score_controllers_metal: alloc baseline has {} rotors but controllers \
					 emit num_motors={} PWMs — they must match.",
					ab.num_rotors(),
					num_motors
				));
			}
		}
		if let Some(rotors) = geometry
		{
			// The controller must emit exactly one PWM per rotor, and the
			// kernel's fixed-width pwm arrays cap at MAX_ROTORS.
			if rotors.len() != num_motors
			{
				return Err(format!(
					"score_controllers_metal: geometry has {} rotors but controllers emit \
					 num_motors={} PWMs — they must match.",
					rotors.len(),
					num_motors
				));
			}
			// The in-kernel quad-only blocks (decouple mix reads pwm[0..3]; the E5
			// residual PID writes base[4]) are undefined for N≠4. decouple is already
			// impossible at the controller level (new_core enforces num_motors==4);
			// the quad-PID residual must be refused loudly here (the allocator-LQR
			// baseline is the N-rotor path).
			if num_motors != 4 && residual.is_some() && alloc_baseline.is_none()
			{
				return Err(format!(
					"score_controllers_metal: residual hybrid (quad PID baseline) is not \
					 supported with an N={num_motors} geometry — pass an alloc baseline \
					 or CPU fallback."
				));
			}
		}
		// GUARD (09/07/2026): the kernel's thread-private prev_state/new_state arrays are
		// MAX_STATE_NEURONS-sized (64). A controller with more state neurons would overflow
		// them (UB → silent zero/garbage metrics + adjacent-thread corruption). Refuse
		// loudly so the caller (Python _score_population_gpu) CPU-falls-back instead. Keep
		// this in lockstep with MAX_STATE_NEURONS in controller_rollout.metal.
		const MAX_STATE_NEURONS_GPU: usize = 64;
		if n_state > MAX_STATE_NEURONS_GPU
		{
			return Err(format!(
				"score_controllers_metal: state_neurons={} exceeds GPU MAX_STATE_NEURONS={} \
				 (would overflow thread-private arrays) — CPU fallback required.",
				n_state, MAX_STATE_NEURONS_GPU
			));
		}
		// ABI 38: the cascade contract, uniform across the population (a mixed batch
		// would fly half of it through the wrong output law) and refused with the
		// in-kernel blocks it cannot share the pidfw_* slots / '+' mixer with.
		let ctbr = CtbrGpu::from_controller(controllers[0]);
		if controllers.iter().any(|c| CtbrGpu::from_controller(c) != ctbr)
		{
			return Err("score_controllers_metal: the population mixes output modes / CTBR specs — score each \
			            lineage separately"
				.to_string());
		}
		if ctbr.is_some() && (residual.is_some() || geometry.is_some() || alloc_baseline.is_some())
		{
			return Err("score_controllers_metal: a CTBR (cascade) controller cannot be composed with the \
			            residual baseline, an N-rotor geometry or the allocator (the inner stage is the quad \
			            firmware rate loop)"
				.to_string());
		}
		#[cfg(test)]
		let outer_pid_att = self.test_ctbr_outer_pid.get();
		#[cfg(not(test))]
		let outer_pid_att: Option<[f32; 12]> = None;
		// The pidfw_* block: the residual baseline's cascade, or the CTBR inner stage.
		let fw: Option<PidFwCfg> = match ctbr
		{
			Some(ct) => Some(PidFwCfg { att: outer_pid_att.unwrap_or([0.0; 12]), ..ct.stage }),
			None => residual.and_then(|r| r.cascade),
		};
		// Delta-control mode (uniform across the population) so the kernel decodes
		// the SAME way step() does (was absolute-only → wrong for delta controllers).
		let (delta_control, delta_max, delta_leak, delta_gamma) = controllers[0].delta_params();
		// H2 observation-feature config (uniform); num_features drives frame sizing
		// (was hardcoded 9 → ignored the H2 extras).
		let (
			num_features,
			obs_tilt_p,
			obs_tilt_i,
			obs_peraxis_p,
			obs_peraxis_i,
			obs_pwm,
			integral_leak,
			integral_scale,
			decouple_outputs,
			obs_peraxis_yaw,
			obs_yaw_err,
			obs_yaw_err_i,
			_ctrl_dt,
		) = controllers[0].obs_params();
		// Action-repeat N (uniform across the population, like delta/obs config).
		let action_repeat = controllers[0].action_repeat_n();
		kernel_feature_dims_ok("score_controllers_metal", num_features, window)?;
		let num_out = num_motors * levels;
		let frame_bits = num_features * bpf;
		let sensor_total = window * frame_bits;
		let state_bits_in = 2 * n_state;

		// Concatenate connectivity + sparse exports across the population,
		// re-basing per-neuron offsets into the global key arrays. This is
		// done ONCE; the buffers are reused across all chunks below.
		let mut state_conns: Vec<i32> = Vec::with_capacity(g * n_state * sbpn);
		let mut out_conns: Vec<i32> = Vec::with_capacity(g * num_out * obpn);
		let mut s_keys: Vec<u64> = Vec::new();
		let mut s_vals: Vec<u8> = Vec::new();
		let mut s_off: Vec<u32> = Vec::with_capacity(g * n_state);
		let mut s_cnt: Vec<u32> = Vec::with_capacity(g * n_state);
		let mut o_keys: Vec<u64> = Vec::new();
		let mut o_vals: Vec<u8> = Vec::new();
		let mut o_off: Vec<u32> = Vec::with_capacity(g * num_out);
		let mut o_cnt: Vec<u32> = Vec::with_capacity(g * num_out);

		for c in controllers
		{
			let (sc, oc, sexp, oexp) = c.gpu_export();
			state_conns.extend(sc.iter().map(|&x| x as i32));
			out_conns.extend(oc.iter().map(|&x| x as i32));
			// state memory: rebase offsets by current global key length
			let s_base = s_keys.len() as u32;
			s_keys.extend_from_slice(&sexp.keys);
			s_vals.extend_from_slice(&sexp.values);
			for n in 0..n_state
			{
				s_off.push(s_base + sexp.offsets[n]);
				s_cnt.push(sexp.counts[n]);
			}
			let o_base = o_keys.len() as u32;
			o_keys.extend_from_slice(&oexp.keys);
			o_vals.extend_from_slice(&oexp.values);
			for n in 0..num_out
			{
				o_off.push(o_base + oexp.offsets[n]);
				o_cnt.push(oexp.counts[n]);
			}
		}

		let (dt, arm, k_thrust, inertia, gravity) = sim;
		// ABI 32: G5 reference shape (None ⇒ LEVEL) and the WNN's attitude
		// estimator gains (None ⇒ accel-only attitude features, the legacy path).
		let att_ref_shape = stage1.and_then(|s| s.att_ref.gpu_shape());
		let att_est: Option<(f32, f32)> = controllers[0].att_estimator_gains();

		// Pipeline: legacy quad (function constants undefined → generic path
		// dead-stripped, bit-identical pre-geometry kernel) or the N-rotor
		// specialization. Selected ONCE — uniform across all chunks.
		let cas_on = ctbr.is_some_and(|c| c.cas.any());
		let rlo = ctbr.is_some_and(|c| c.cas.rate_loop_obs());
		// CTRL-46: the bias-predictor block (uniform across the population, like att_est).
		let abp_on = controllers[0].att_bias_pred_on();
		// ABI 64: the yaw LEAD input (uniform across the population; refused on a mixed batch
		// by score_controllers_metal). The N-rotor specialization does not carry it.
		let ylead_on = controllers[0].yaw_lead_tau().is_some();
		if ylead_on && geometry.is_some()
		{
			return Err("score_controllers_metal: obs_yaw_lead is not carried by the N-rotor geometry pipeline".into());
		}
		// ABI 65 (CTRL-86): the extended plant actuator (asymmetric lag / idle floor) rides the
		// stage-1 plant; the N-rotor specialization does not carry it.
		let act_ext = stage1.is_some_and(|s| s.plant.actuator(motor_lag_s).extended());
		if act_ext && geometry.is_some()
		{
			return Err("score_controllers_metal: the CTRL-86 actuator (motor_lag_down_s / pwm_min) is not carried by the N-rotor geometry pipeline".into());
		}
		// ABI 68 (CTRL-87): a training-spread search pool (per-episode plant lag in buffer 30);
		// translation-only like the rest of the stage-1 blob, not on the N-rotor pipeline.
		let ep_lag = stage1.is_some_and(|s| s.ep_lag_on());
		if ep_lag && geometry.is_some()
		{
			return Err("score_controllers_metal: train_motor_lag_range is not carried by the N-rotor geometry pipeline".into());
		}
		// ABI 70 (CTRL-89): per-episode plant inertia scale + control latency ([s_e, n_e] at the
		// tail of buffer 30's record); translation-only, not on the N-rotor pipeline.
		let ep_jit = stage1.is_some_and(|s| s.ep_jit_on());
		if ep_jit && geometry.is_some()
		{
			return Err("score_controllers_metal: inertia_jitter / control_latency_ms are not carried by the N-rotor geometry pipeline".into());
		}
		// CTRL-219: an ordinary day per episode, at day_offset of buffer 30's record; quad only, this simulator only.
		let day_on = stage1.is_some_and(|s| s.day_on());
		if day_on && (geometry.is_some() || xp.is_some())
		{
			return Err("score_controllers_metal: ordinary_day is not carried by the N-rotor geometry or the cross-simulator pipelines".into());
		}
		// ABI 71 (CTRL-84): a population of MLP heads (uniform shape) or none; quad only.
		let mlp = mlp_population(controllers)?;
		if mlp.is_some() && geometry.is_some()
		{
			return Err("score_controllers_metal: the MLP head is not carried by the N-rotor geometry pipeline".into());
		}
		let mlp_on = mlp.is_some();
		// ABI 75 (CTRL-100): the position sensor rides the stage-1 config (translation-only,
		// so never on the N-rotor pipeline, which refuses translation).
		let ps_spec = stage1.and_then(|s| s.pos_sensor);
		let psens = ps_spec.is_some();
		if psens && geometry.is_some()
		{
			return Err("score_controllers_metal: pos_sensor is not carried by the N-rotor geometry pipeline".into());
		}
		let (ps_f, ps_u) = crate::pos_sensor::PosSensorSpec::gpu_fields(ps_spec.as_ref());
		// ABI 78 (CTRL-101): the reference rides the stage-1 config (translation + horizontal),
		// never the N-rotor pipeline; a population with tracking rows must be scored on one.
		let trk = stage1.and_then(|s| s.track.as_ref());
		let trk_obs = controllers[0].track_obs();
		if trk.is_some() && geometry.is_some()
		{
			return Err("score_controllers_metal: track is not carried by the N-rotor geometry pipeline".into());
		}
		if trk_obs.any() && trk.is_none()
		{
			return Err("score_controllers_metal: the controllers read tracking rows (obs_vel_err_xy / obs_acc_ref_xy) but no `track` reference was given".into());
		}
		let trk_on = trk.is_some();
		// CTRL-146 (ABI 90): a waypoint mission's record rides the per-episode rows — the kernel traces
		// the flight (FC_MISSION) only when those rows are wanted; `score` (aggregate only) never pays.
		let mis = trk.filter(|t| t.has_mission() && per_episode.is_some());
		let mis_on = mis.is_some();
		if mis_on && (steps * crate::mission_record::MIS_TRACE).checked_add(EFFORT_SLOTS + crate::ref_table::TRACK_SINK).is_none_or(|w| {
			w.checked_mul(controllers.len() * episodes_per_chunk().min(num_episodes)).is_none_or(|n| n > u32::MAX as usize)
		})
		{
			return Err(format!("score_controllers_metal: the mission trace ({steps} steps) exceeds the kernel's u32 indexing — lower WNN_CONTROLLER_CHUNK"));
		}
		// CTRL-131/132 (ABI 86): the extra tail rows ride the tracking tail (FC_TRACK).
		let xt = controllers[0].tail_extra().gpu();
		if controllers.iter().any(|c| !c.tail_extra().same_rows(controllers[0].tail_extra()))
		{
			return Err("score_controllers_metal: the population mixes extra tail rows (obs_pos_err_xy_i / obs_outer_twins / obs_thrust_err) — score each kind separately".into());
		}
		let xt_on = xt.n != 0;
		if xt_on && !trk_on
		{
			return Err("score_controllers_metal: extra tail rows (obs_pos_err_xy_i / obs_outer_twins / obs_thrust_err) need the tracking dispatch".into());
		}
		// Amendment 2: the G5 exact-map clamp constants, the CPU's own (AttErrRef → track_g5).
		let trk_g5 = att_ref_shape.map_or([0.0; 6], |s| crate::track_g5::g5_consts(s, 0.0));
		// §4: the in-kernel firmware PID / allocator rollouts (the residual baselines, the
		// ctbr_outer_pid test cell) still fly the ORIGIN target — refused until ported, so no
		// rival silently tracks nothing.
		if trk_on && (residual.is_some() || outer_pid_att.is_some())
		{
			return Err("score_controllers_metal: track refuses the residual / in-kernel PID baselines (they fly the origin target; not ported, CTRL-101 §4)".into());
		}
		// CTRL-147 (ABI 91): the SimpleFlight return rides the quad translation pipeline only.
		let sf_on = sf_sink.is_some();
		if sf_on && (geometry.is_some() || stage1.is_none())
		{
			return Err("score_controllers_metal: sf_out needs the quad translation pipeline (no geometry, translation on)".into());
		}
		// CTRL-151 (ABI 98): the hold tilt wobble trace rides the quad pipeline on the hold task only (no
		// reference, or the zero table a tracking-trained run's hold read flies).
		let wob_on = wob_sink.is_some();
		if wob_on
		{
			crate::tilt_wobble::require_hold(trk, "score_controllers_metal")?;
			if geometry.is_some()
			{
				return Err("score_controllers_metal: tilt_wobble_out is not carried by the N-rotor geometry pipeline".into());
			}
			let w = crate::tilt_wobble::kernel_window_len(steps) * crate::tilt_wobble::WOB_FLOATS;
			if (EFFORT_SLOTS + crate::sf_reward::SF_KERNEL_SLOTS + w)
				.checked_mul(controllers.len() * episodes_per_chunk().min(num_episodes))
				.is_none_or(|n| n > u32::MAX as usize)
			{
				return Err(format!("score_controllers_metal: the tilt wobble trace ({steps} steps) exceeds the kernel's u32 indexing — lower WNN_CONTROLLER_CHUNK"));
			}
		}
		// CTRL-173 (ABI 114): the test-only trajectory trace (quad pipeline; not with the other traces).
		#[cfg(test)]
		let trj_on = self.test_traj_traces.borrow().is_some();
		#[cfg(not(test))]
		let trj_on = false;
		if trj_on && (geometry.is_some() || mis_on || sf_on || wob_on)
		{
			return Err("score_controllers_metal: the trajectory trace rides the quad pipeline alone (no geometry / mission / SF / wobble)".into());
		}
		// CTRL-173 (ABI 114): the all-in sinks ride every pipeline.
		let ain_on = ain.is_some();
		if let Some(a) = ain.as_deref_mut()
		{
			a.reset(g);
		}
		// CTRL-175 (ABI 116): the cross-simulator plant rides the quad translation pipeline.
		let xp_kind = xp.as_deref().map_or(0, |x| x.kind);
		if let Some(x) = xp.as_deref()
		{
			x.check(num_episodes, stage1, geometry.is_some() || residual.is_some(), ctbr.is_some())?;
		}
		let geom_pipeline = match geometry
		{
			Some(rotors) => Some(self.geometry_pipeline(rotors.len() as u32, abp_on, ain_on)?),
			None if cas_on || abp_on || ylead_on || act_ext || ep_lag || ep_jit || day_on || mlp_on || psens || trk_on || xt_on || sf_on || wob_on || trj_on || ain_on || xp_kind != 0 =>
			{
				Some(self.cascade_obs_pipeline(
					cas_on,
					abp_on,
					controllers[0].yaw_trim_p_kappa().is_some(),
					rlo,
					ylead_on,
					act_ext,
					ep_lag,
					ep_jit,
					mlp_on,
					psens,
					trk_on,
					xt_on,
					mis_on,
					sf_on,
					wob_on,
					mlp.as_ref().is_some_and(|m| m.dwc),
					trj_on,
					ain_on,
					mlp.as_ref().is_some_and(|m| m.ext.is_some()),
					day_on,
					xp_kind,
				)?)
			}
			None => None,
		};
		let pipeline: &ComputePipelineState = geom_pipeline.as_ref().unwrap_or(&self.pipeline);

		// Static input buffers — allocated once, reused across chunks.
		// The rotor table binds at buffer(27) even on the legacy pipeline
		// (1-element pad; the slot is dead-stripped there and never read).
		let b_rot = self.buf(geometry.unwrap_or(&[]));
		// Alloc-LQR baseline blob at buffer(28) — 1-float pad when disabled
		// (runtime flag; the kernel never reads it then).
		let alloc_blob = alloc_baseline
			.map(|ab| ab.to_gpu_blob())
			.unwrap_or_default();
		let b_alloc = self.buf(&alloc_blob);
		// SCOPE C STAGE 1 per-episode vertical data at buffer 30, INTERLEAVED
		// 4 floats/episode [z0, vz0, mass, collective_frac]. One buffer because
		// 30 is this target's last legal index. This attitude-only scorer keeps
		// translation OFF, so the kernel never reads it — a 4-float pad, exactly
		// the alloc_tab idiom.
		let mut vert_blob: Vec<f32> = stage1.map_or_else(|| vec![0.0f32; 6], |s| s.to_gpu_blob());
		if let Some(s) = stage1.filter(|s| s.day_on())
		{
			crate::day_plant::fill_start_attitudes(&mut vert_blob, s.gpu_stride(), s.day_offset(), &s.ep_plant.days, q0);
		}
		// ABI 78: the reference table(s) ride AFTER the per-episode records (trk_off).
		let trk_off = vert_blob.len() as u32;
		if let Some(t) = trk
		{
			vert_blob.extend(t.flat());
		}
		let xp_off = vert_blob.len() as u32;
		if let Some(x) = xp.as_deref()
		{
			vert_blob.extend_from_slice(&x.blob);
		}
		let b_vert = self.buf(&vert_blob);
		let b_sc = self.buf(&state_conns);
		let b_oc = self.buf(&out_conns);
		let b_sk = self.buf(&s_keys);
		let b_sv = self.buf(&s_vals);
		let b_so = self.buf(&s_off);
		let b_scn = self.buf(&s_cnt);
		let b_ok = self.buf(&o_keys);
		let b_ov = self.buf(&o_vals);
		let b_oo = self.buf(&o_off);
		let b_ocn = self.buf(&o_cnt);
		// ABI 71: under FC_MLP the heads' blobs ride AFTER the thresholds in buffer 10 (the
		// kernel's 31 buffer slots are all taken); without a head the buffer is unchanged.
		let th_blob: std::borrow::Cow<[f32]> = match &mlp
		{
			None => std::borrow::Cow::Borrowed(controllers[0].thresholds_ref()),
			Some(m) =>
			{
				let mut v = controllers[0].thresholds_ref().to_vec();
				v.extend_from_slice(&m.blobs);
				std::borrow::Cow::Owned(v)
			}
		};
		let mlp_off = controllers[0].thresholds_ref().len() as u32;
		let b_th = self.buf(&th_blob);

		// Per-genome aggregators (initialised to "no data yet"). When a chunk
		// completes we accumulate; when cancellation hits we return the
		// aggregate over `completed_episodes` only.
		// CTRL-173 (ABI 112): the per-genome aggregation is row_agg.rs RowAgg — the SAME f64 host code the
		// CPU scorer runs on its f32 episode accumulator, so both devices produce byte-identical rows.
		let mut agg_per_g = vec![crate::row_agg::RowAgg::default(); g];

		let chunk_size = xp.as_deref().map_or_else(episodes_per_chunk, |x| x.chunk);
		let mut completed_episodes: usize = 0;
		let mut chunk_start: usize = 0;
		while chunk_start < num_episodes
		{
			// Poll cancellation flag at the chunk boundary. Cheap (relaxed
			// atomic load); how often this fires depends on chunk_size.
			if check_cancel()
			{
				break;
			}
			let chunk_end = (chunk_start + chunk_size).min(num_episodes);
			let chunk_ep_count = chunk_end - chunk_start;

			// Slice q0 / omega0 for this chunk. The kernel indexes them by
			// the chunk-local episode index, so we only pass the chunk slice.
			let q0_chunk = &q0[chunk_start * 4..chunk_end * 4];
			let w0_chunk = &omega0[chunk_start * 3..chunk_end * 3];

			let chunk_params = RolloutParams {
				num_genomes: g as u32,
				num_episodes: chunk_ep_count as u32,
				steps: steps as u32,
				num_motors: num_motors as u32,
				levels: levels as u32,
				n_state: n_state as u32,
				sbpn: sbpn as u32,
				obpn: obpn as u32,
				bpf: bpf as u32,
				window: window as u32,
				frame_bits: frame_bits as u32,
				sensor_total: sensor_total as u32,
				state_bits_in: state_bits_in as u32,
				dt,
				arm_length: arm,
				k_thrust,
				k_drag,
				inertia0: inertia[0],
				inertia1: inertia[1],
				inertia2: inertia[2],
				gravity,
				target0: target[0],
				target1: target[1],
				target2: target[2],
				delta_control: if delta_control { 1 } else { 0 },
				delta_max,
				delta_leak,
				delta_gamma,
				num_features: num_features as u32,
				obs_tilt_p: obs_tilt_p as u32,
				obs_tilt_i: obs_tilt_i as u32,
				obs_peraxis_p: obs_peraxis_p as u32,
				obs_peraxis_i: obs_peraxis_i as u32,
				obs_peraxis_yaw: obs_peraxis_yaw as u32,
				obs_yaw_err: obs_yaw_err as u32,
				obs_yaw_err_i: obs_yaw_err_i as u32,
				obs_pwm: obs_pwm as u32,
				integral_leak,
				integral_scale,
				decouple_outputs: decouple_outputs as u32,
				action_repeat: action_repeat as u32,
				dist_enabled: if dist.is_some() { 1 } else { 0 },
				dist_tau_bias0: dist.map_or(0.0, |d| d.tau_bias[0]),
				dist_tau_bias1: dist.map_or(0.0, |d| d.tau_bias[1]),
				dist_tau_bias2: dist.map_or(0.0, |d| d.tau_bias[2]),
				dist_gust_sigma: dist.map_or(0.0, |d| d.gust_sigma),
				dist_gust_tau_c: dist.map_or(0.1, |d| d.gust_tau_c),
				motor_settling_time_s: motor_lag_s,
				// SCOPE C STAGE 1 — this scorer is the ATTITUDE-ONLY entry point and
				// keeps the channel off. The stage-1 scorer sets these from its own
				// EpisodeConfig; leaving them zero here is what makes every existing
				// caller bit-identical.
				// STAGE 1: the feature toggles come from the controller (uniform
				// across the population, like every other obs_*); the plant and
				// reward knobs from the config. Per-episode draws ride in the
				// interleaved buffer, NOT here.
				obs_collective_cmd: if s1_cc { 1 } else { 0 },
				obs_alt_err: if s1_ae { 1 } else { 0 },
				obs_vz: if s1_vz { 1 } else { 0 },
				translation_on: if stage1.is_some() { 1 } else { 0 },
				mass: 0.0, // per-episode; the kernel reads ep_vert[e*6+2]
				target_altitude: stage1.map_or(0.0, |s| s.target_altitude),
				collective_cmd_frac: 0.0, // per-episode; ep_vert[e*6+3]
				lambda_alt: stage1.map_or(0.0, |s| s.lambda_alt),
				obs_pos_err_xy: if s2_pe { 1 } else { 0 },
				obs_vel_xy: if s2_vx { 1 } else { 0 },
				out_full_window: if out_fw { 1 } else { 0 },
				frame_stride: controllers[0].frame_stride_pub() as u32,
				lambda_pos: stage1.map_or(0.0, |s| s.lambda_pos),
				dist_motor_asym0: dist.map_or(1.0, |d| d.motor_asym[0]),
				dist_motor_asym1: dist.map_or(1.0, |d| d.motor_asym[1]),
				dist_motor_asym2: dist.map_or(1.0, |d| d.motor_asym[2]),
				dist_motor_asym3: dist.map_or(1.0, |d| d.motor_asym[3]),
				dist_gyro_sigma: dist.map_or(0.0, |d| d.gyro_sigma),
				dist_gyro_bias_walk: dist.map_or(0.0, |d| d.gyro_bias_walk),
				dist_accel_sigma: dist.map_or(0.0, |d| d.accel_sigma),
				dist_seed: dist.map_or(0, |d| crate::controller::dist_seed32(d.seed)),
				dist_ep_offset: chunk_start as u32,
				// E5 residual hybrid: PID baseline gains + residual scale/clamp.
				residual_enabled: if residual.is_some() { 1 } else { 0 },
				pid_kp_rp: residual.map_or(0.0, |r| r.pid[0]),
				pid_ki_rp: residual.map_or(0.0, |r| r.pid[1]),
				pid_kd_rp: residual.map_or(0.0, |r| r.pid[2]),
				pid_iclamp_rp: residual.map_or(0.0, |r| r.pid[3]),
				pid_kp_yaw: residual.map_or(0.0, |r| r.pid[4]),
				pid_ki_yaw: residual.map_or(0.0, |r| r.pid[5]),
				pid_kd_yaw: residual.map_or(0.0, |r| r.pid[6]),
				pid_iclamp_yaw: residual.map_or(0.0, |r| r.pid[7]),
				pid_hover: residual.map_or(0.5, |r| r.pid[8]),
				pid_authority: residual.map_or(0.4, |r| r.pid[9]),
				residual_scale: residual.map_or(1.0, |r| r.scale),
				residual_clamp: residual.map_or(0.4, |r| r.clamp),
				alloc_baseline: if alloc_baseline.is_some() { 1 } else { 0 },
				residual_neutral: controllers[0].neutral_f32(),
				memory_mode: controllers[0].memory_mode_u8() as u32,
				output_decode: controllers[0].output_decode_u8() as u32,
				// W2.4 D5/D6/D7 — 0 when dist is None (exactly-off).
				dist_dropout_prob: dist.map_or(0.0, |d| d.dropout_prob),
				dist_dropout_len_steps: dist.map_or(0, |d| d.dropout_len_steps),
				dist_obs_delay_steps: dist.map_or(0, |d| d.obs_delay_steps),
				dist_torque_scale_jitter: dist.map_or(0.0, |d| d.torque_scale_jitter),
				// Firmware cascade — the residual baseline's (pidfw_on selects it in
				// pid_step), or the CTBR inner stage's (pidfw_on stays 0: residual is
				// refused under CTBR, and the inner stage is gated by ctbr_on).
				pidfw_on: if residual.and_then(|r| r.cascade).is_some()
				{
					1
				}
				else
				{
					0
				},
				pidfw_att: fw.map_or([0.0; 12], |c| c.att),
				pidfw_rate: fw.map_or([0.0; 12], |c| c.rate),
				pidfw_out_limit_n: fw.map_or(0.0, |c| c.out_limit_n),
				pidfw_hover_n: fw.map_or(0.0, |c| c.hover_n),
				pidfw_k_thrust: fw.map_or(0.0, |c| c.k_thrust),
				pidfw_decimation: fw.map_or(1, |c| c.decimation.max(1)),
				pidfw_lpf: fw.map_or([0.0; 5], |c| c.lpf),
				pidfw_filter_on: fw.map_or(0, |c| c.filter_on),
				// L1 d̂ observer — read from the controller itself (uniform across the
				// population, like every other obs_* flag), so the kernel cannot use a
				// b that disagrees with the one the CPU path computes features from.
				dhat_on: if controllers[0].dhat_params().is_some()
				{
					1
				}
				else
				{
					0
				},
				dhat_b: controllers[0].dhat_params().map_or([0.0; 3], |(b, _)| b),
				dhat_l_gain: controllers[0].dhat_params().map_or(0.05, |(_, g)| g),
				dhat_ff: if controllers[0].dhat_ff_params().0
				{
					1
				}
				else
				{
					0
				},
				dhat_ff_clamp: controllers[0].dhat_ff_params().1,
				imu_specific_force: stage1.map_or(0, |s| s.plant.imu_specific_force as u32),
				rotor_drag: stage1.map_or(0.0, |s| s.plant.rotor_drag),
				att_ref_on: att_ref_shape.is_some() as u32,
				att_ref_bxy: att_ref_shape.map_or(0.0, |v| v[0]),
				att_ref_omega: att_ref_shape.map_or(0.0, |v| v[1]),
				att_ref_zeta: att_ref_shape.map_or(0.0, |v| v[2]),
				att_ref_max_tilt: att_ref_shape.map_or(0.0, |v| v[3]),
				att_est_on: att_est.is_some() as u32,
				est_kp: att_est.map_or(0.0, |(kp, _)| kp),
				est_ki: att_est.map_or(0.0, |(_, ki)| ki),
				ctbr_on: ctbr.is_some() as u32,
				ctbr_range: ctbr.map_or([0.0; 4], |c| c.range),
				ctbr_gamma: ctbr.map_or([1.0; 4], |c| c.gamma),
				ctbr_hover_pwm: ctbr.map_or(0.0, |c| c.hover_pwm),
				ctbr_outer_pid: (ctbr.is_some() && outer_pid_att.is_some()) as u32,
				cas_rate_i: ctbr.is_some_and(|c| c.cas.rate_i) as u32,
				cas_dhat: ctbr.is_some_and(|c| c.cas.dhat) as u32,
				cas_c: ctbr.map_or([0.0; 3], |c| c.cas.c),
				cas_clamp: ctbr.map_or([0.0; 3], |c| c.cas.clamp),
				cas_kt: ctbr.map_or(0.0, |c| c.cas.kt),
				cas_l_gain: crate::ctbr_mpcof::CTBR_MPC_L_GAIN as f32,
				cas_resid: ctbr.is_some_and(|c| c.cas.resid.is_some()) as u32,
				cas_resid_inv_a: ctbr.and_then(|c| c.cas.resid).map_or([0.0; 3], |r| r.inv_a),
				cas_resid_w: ctbr.and_then(|c| c.cas.resid).map_or([0.0; 3], |r| r.w),
				abp_on: abp_on as u32,
				yaw_integral_leak: controllers[0].yaw_integral_leak_value(),
				alt_int_on: stage1.is_some_and(|s| s.alt_int.is_on()) as u32,
				alt_int_g: stage1.map_or([0.0; 7], |s| s.alt_int.gpu_gains()),
				tre_on: controllers[0].tilt_ref_err_shape().is_some() as u32,
				tre_shape: controllers[0].tilt_ref_err_shape().unwrap_or([0.0; 4]),
				yte_on: controllers[0].yaw_trim_kappa().is_some() as u32,
				yte_kappa: controllers[0].yaw_trim_kappa().unwrap_or(0.0),
				ytp_kappa: controllers[0].yaw_trim_p_kappa().unwrap_or(0.0),
				yfe_on: controllers[0].yaw_from_att_est() as u32,
				delta_max_yaw: controllers[0].delta_max_bank(crate::controller::YAW_BANK),
				yff_on: controllers[0].yaw_trim_ff_gain().is_some() as u32,
				yff_ct: controllers[0].yaw_trim_ff_gain().unwrap_or(0.0),
				cas_rate_i_mask: ctbr.map_or(crate::rate_err_lpf::AXES_ALL as u32, |c| c.cas.masks().0),
				cas_rerr_mask: ctbr.map_or(0, |c| c.cas.masks().1),
				cas_rerr_alpha: ctbr.and_then(|c| c.cas.rerr).map_or(0.0, |f| f.alpha),
				cas_rerr_inv: ctbr.and_then(|c| c.cas.rerr).map_or([0.0; 3], |f| f.inv_scale),
				delta_leak_yaw: controllers[0].delta_leak_bank(crate::controller::YAW_BANK),
				ylead_tau: controllers[0].yaw_lead_tau().unwrap_or(0.0),
				motor_settling_time_down_s: stage1.map_or(0.0, |s| s.plant.motor_lag_down_s),
				pwm_min: stage1.map_or(0.0, |s| s.plant.pwm_min),
				twin_settling_time_s: stage1.map_or(motor_lag_s, |s| s.stress.design.lag_s(motor_lag_s)),
				payload_step_idx: stage1.map_or(u32::MAX, |s| s.stress.payload.step),
				payload_mass_scale: stage1.map_or(1.0, |s| s.stress.payload.mass_scale),
				mlp_in: mlp.as_ref().map_or(0, |m| m.dims[0]),
				mlp_h0: mlp.as_ref().map_or(0, |m| m.dims[1]),
				mlp_h1: mlp.as_ref().map_or(0, |m| m.dims[2]),
				mlp_out: mlp.as_ref().map_or(0, |m| m.dims[3]),
				mlp_act: mlp.as_ref().map_or(0, |m| m.act),
				mlp_off,
				mlp_stride: mlp.as_ref().map_or(0, |m| m.stride),
				ps_f,
				ps_u,
				trk_n: trk_obs.count() as u32 + xt.n,
				trk_ev: trk_obs.vel_err() as u32,
				trk_ar: trk_obs.acc_ref() as u32,
				trk_rows: trk.map_or(0, |t| t.rows() as u32),
				trk_lead: trk.map_or(0, |t| t.lead() as u32),
				trk_per_ep: trk.map_or(0, |t| t.per_episode() as u32),
				trk_off,
				trk_w0: trk.map_or(0, |t| t.w0 as u32),
				trk_crash_m: trk.map_or(0.0, |t| t.crash_m as f32),
				trk_g5_cos: trk_g5[4],
				trk_g5_sin: trk_g5[5],
				trk_att_lead: match (trk, stage1)
				{
					(Some(t), Some(s)) => s.att_ref.track_ff_rows(t.lead()) as u32,
					_ => 0,
				},
				xt_n: xt.n,
				xt_posi: xt.posi,
				xt_leak: xt.leak,
				xt_gain: xt.gain,
				xt_twin_n: xt.twin_n,
				xt_src: xt.src,
				xt_fz: xt.fz,
				ctbr_abs_mask: ctbr.map_or(0, |c| c.abs_mask as u32), // ABI 101
				cas_sp_prev: ctbr.is_some_and(|c| c.cas.sp_prev) as u32, // ABI 101 (CTRL-155 A2)
				ain_fail_m: ain.as_deref().map_or(crate::track_fail::TRACK_FAIL_M as f32, |a| a.fail_m_f32()), // ABI 113
				pidfw_dt: fw.map_or(0.0, |c| c.dt), // ABI 115
				xp_off,																// ABI 116
				mlpx: mlp.as_ref().and_then(|m| m.ext).unwrap_or_default(),
			};

			let b_q0 = self.buf(q0_chunk);
			let b_w0 = self.buf(w0_chunk);
			let b_par = self.device.new_buffer_with_data(
				&chunk_params as *const _ as *const _,
				mem::size_of::<RolloutParams>() as u64,
				MTLResourceOptions::StorageModeShared,
			);

			let n_out_chunk = g * chunk_ep_count;
			let mk_out = |bytes: usize| {
				let b = self
					.device
					.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
				unsafe {
					std::ptr::write_bytes(b.contents() as *mut u8, 0, bytes);
				}
				b
			};
			let b_reward = mk_out(n_out_chunk * mem::size_of::<f32>());
			let b_sumerr = mk_out(n_out_chunk * mem::size_of::<f32>());
			let b_steps = mk_out(n_out_chunk * mem::size_of::<u32>());
			let b_div = mk_out(n_out_chunk * mem::size_of::<u32>());
			let b_jerk = mk_out(n_out_chunk * mem::size_of::<f32>());
			let b_mono = mk_out(n_out_chunk * mem::size_of::<f32>());
			let b_steady = mk_out(n_out_chunk * mem::size_of::<f32>());
			// Transient-speed metric buffers (rise/settle_abs/settle_rel/itae/iae/ise).
			let b_rise = mk_out(n_out_chunk * mem::size_of::<f32>());
			let b_settleab = mk_out(n_out_chunk * mem::size_of::<f32>());
			let b_settlere = mk_out(n_out_chunk * mem::size_of::<f32>());
			let b_itae = mk_out(n_out_chunk * mem::size_of::<f32>());
			let b_iae = mk_out(n_out_chunk * mem::size_of::<f32>());
			let b_ise = mk_out(n_out_chunk * mem::size_of::<f32>());
			// Widened to 2 floats/idx (14/08/2026): [effort, mean position error m]
			// — the Metal buffer table is full at 31 slots, so the new metric
			// rides in this buffer instead of a new binding.
			// ABI 32: 5 floats/idx — [effort, pos_err, alt_err, |dx|, |dy|].
			// ABI 51: 7 — + [hold-window pos_err, hold-window |dz|] (EFFORT_SLOTS).
			// ABI 60: 8 — + [mid-window mean err].
			// ABI 78: + the 7-float tracking sink per idx AFTER the whole effort block (FC_TRACK).
			let trk_slots = if trk_on { crate::ref_table::TRACK_SINK } else { 0 };
			// CTRL-146: + the mission trace (steps × [hx, hy, ae]) per idx after the tracking sinks.
			let mis_slots = if mis_on { steps * crate::mission_record::MIS_TRACE } else { 0 };
			// CTRL-147: + the SimpleFlight return [return, decisions paid] per idx after the mission traces.
			let sf_slots = if sf_on { crate::sf_reward::SF_KERNEL_SLOTS } else { 0 };
			// CTRL-151: + the hold tilt wobble trace (window steps × [d_roll, d_pitch]) per idx after the SF slots.
			let wob_slots = if wob_on { crate::tilt_wobble::kernel_window_len(steps) * crate::tilt_wobble::WOB_FLOATS } else { 0 };
			// CTRL-173: + the test-only trajectory trace (steps × TRAJ_FLOATS) per idx after the tracking sinks.
			let trj_slots = if trj_on { steps * crate::traj_trace::TRAJ_FLOATS } else { 0 };
			// CTRL-173 (ABI 114): + the all-in record (AIN_FLOATS) per idx after every other region.
			let ain_slots = if ain_on { crate::allin_sinks::AIN_FLOATS } else { 0 };
			// CTRL-175 (ABI 116): + the cross-plant record (XP_OUT) per idx after every other region.
			let xp_slots = if xp_kind != 0 { crate::xp_batch::XP_OUT } else { 0 };
			let b_effort = mk_out(n_out_chunk * (EFFORT_SLOTS + trk_slots + mis_slots + sf_slots + wob_slots + trj_slots + ain_slots + xp_slots) * mem::size_of::<f32>());

			let cmd = self.queue.new_command_buffer();
			let enc = cmd.new_compute_command_encoder();
			enc.set_compute_pipeline_state(pipeline);
			let bufs: [&Buffer; 31] = [
				&b_sc,
				&b_oc,
				&b_sk,
				&b_sv,
				&b_so,
				&b_scn,
				&b_ok,
				&b_ov,
				&b_oo,
				&b_ocn,
				&b_th,
				&b_q0,
				&b_w0,
				&b_par,
				&b_reward,
				&b_sumerr,
				&b_steps,
				&b_div,
				&b_jerk,
				&b_mono,
				&b_steady,
				&b_rise,
				&b_settleab,
				&b_settlere,
				&b_itae,
				&b_iae,
				&b_ise,
				&b_rot,
				&b_alloc,
				&b_effort,
				&b_vert,
			];
			for (i, b) in bufs.iter().enumerate()
			{
				enc.set_buffer(i as u64, Some(b), 0);
			}
			let grid = MTLSize::new(g as u64, chunk_ep_count as u64, 1);
			// CTRL-175: 64 threads per group whatever the population (g >= 8: the 8 × 8 of before); one
			// genome used to run 1 × 8 = a quarter of a SIMD group. The shape moves no result.
			let tg_g = 8.min(g as u64);
			let tg = MTLSize::new(tg_g, (64 / tg_g).min(chunk_ep_count as u64), 1);
			enc.dispatch_threads(grid, tg);
			enc.end_encoding();
			cmd.commit();
			cmd.wait_until_completed();

			// ROBUSTNESS (09/07/2026): a failed/timed-out command buffer leaves the
			// output buffers at their zero-init state (mk_out zeroes them). Reading
			// those back silently yielded all-zero metrics (err=0/stable=0) for the
			// WHOLE chunk — which then poisoned the GA (0-viable stall / degenerate
			// stable=0% winner). This is INTERMITTENT under heavy GPU load (large
			// batches, or a second process contending with the IDS worker's Metal
			// kernels). NEVER return a silently-zeroed result: fail loud so the caller
			// (Python _score_population_gpu) falls back to the CPU per-step eval.
			if cmd.status() != MTLCommandBufferStatus::Completed
			{
				return Err(format!(
					"score_controllers_metal: Metal command buffer did not complete \
					 (status={:?}) on chunk g={} chunk_eps={} — refusing to read back a \
					 silently-zeroed buffer; caller must CPU-fallback.",
					cmd.status(),
					g,
					chunk_ep_count
				));
			}

			// Accumulate this chunk's results into per-genome totals.
			let reward =
				unsafe { std::slice::from_raw_parts(b_reward.contents() as *const f32, n_out_chunk) };
			let sumerr =
				unsafe { std::slice::from_raw_parts(b_sumerr.contents() as *const f32, n_out_chunk) };
			let stepsv =
				unsafe { std::slice::from_raw_parts(b_steps.contents() as *const u32, n_out_chunk) };
			let divv = unsafe { std::slice::from_raw_parts(b_div.contents() as *const u32, n_out_chunk) };
			let jerkv =
				unsafe { std::slice::from_raw_parts(b_jerk.contents() as *const f32, n_out_chunk) };
			let monov =
				unsafe { std::slice::from_raw_parts(b_mono.contents() as *const f32, n_out_chunk) };
			let steadyv =
				unsafe { std::slice::from_raw_parts(b_steady.contents() as *const f32, n_out_chunk) };
			let risev =
				unsafe { std::slice::from_raw_parts(b_rise.contents() as *const f32, n_out_chunk) };
			let settleabv =
				unsafe { std::slice::from_raw_parts(b_settleab.contents() as *const f32, n_out_chunk) };
			let settlerev =
				unsafe { std::slice::from_raw_parts(b_settlere.contents() as *const f32, n_out_chunk) };
			let itaev =
				unsafe { std::slice::from_raw_parts(b_itae.contents() as *const f32, n_out_chunk) };
			let iaev = unsafe { std::slice::from_raw_parts(b_iae.contents() as *const f32, n_out_chunk) };
			let isev = unsafe { std::slice::from_raw_parts(b_ise.contents() as *const f32, n_out_chunk) };
			let effortv = unsafe {
				std::slice::from_raw_parts(b_effort.contents() as *const f32, n_out_chunk * (EFFORT_SLOTS + trk_slots + mis_slots + sf_slots + wob_slots + trj_slots + ain_slots + xp_slots))
			};
			#[cfg(test)]
			if let (true, Some(v)) = (trj_on, self.test_traj_traces.borrow_mut().as_mut())
			{
				let base = n_out_chunk * (EFFORT_SLOTS + trk_slots);
				for idx in 0..n_out_chunk
				{
					let n = stepsv[idx] as usize * crate::traj_trace::TRAJ_FLOATS;
					let row = &effortv[base + idx * trj_slots..base + idx * trj_slots + n];
					v.push((idx / chunk_ep_count, chunk_start + idx % chunk_ep_count, row.to_vec()));
				}
			}
			// CTRL-151: each episode's wobble, replayed from its window trace through the CPU's band
			// (tilt_wobble::replay), in the episode rows' (genome, episode) order.
			if let Some(sink) = wob_sink.as_deref_mut()
			{
				let base = n_out_chunk * (EFFORT_SLOTS + trk_slots + mis_slots + sf_slots);
				for idx in 0..n_out_chunk
				{
					let v = &effortv[base + idx * wob_slots..base + (idx + 1) * wob_slots];
					let w = crate::tilt_wobble::replay(v, divv[idx] != 0, dt as f64);
					sink.push([(idx / chunk_ep_count) as f64, (chunk_start + idx % chunk_ep_count) as f64, w]);
				}
			}
			// CTRL-147: each episode's [return, decisions paid], in the episode rows' (genome, episode) order.
			if let Some(sink) = sf_sink.as_deref_mut()
			{
				let base = n_out_chunk * (EFFORT_SLOTS + trk_slots + mis_slots);
				for idx in 0..n_out_chunk
				{
					let v = &effortv[base + idx * sf_slots..base + (idx + 1) * sf_slots];
					sink.push([(idx / chunk_ep_count) as f64, (chunk_start + idx % chunk_ep_count) as f64, v[0] as f64, v[1] as f64]);
				}
			}
			let trk_sink = |idx: usize| -> &[f32] {
				let b = n_out_chunk * EFFORT_SLOTS + idx * trk_slots;
				&effortv[b..b + trk_slots]
			};
			// CTRL-146: each episode's mission record, replayed from its trace through the CPU's record
			// (mission_record.rs replay_trace) — rayon over the chunk's (genome, episode) pairs.
			let mis_rows: Vec<Vec<f64>> = match mis
			{
				Some(t) =>
				{
					use rayon::prelude::*;
					let base = n_out_chunk * (EFFORT_SLOTS + trk_slots);
					(0..n_out_chunk)
						.into_par_iter()
						.map(|idx| {
							let rec = t.mission_record(chunk_start + idx % chunk_ep_count).expect("mission armed");
							rec.replay_trace(&effortv[base + idx * mis_slots..base + (idx + 1) * mis_slots])
						})
						.collect()
				}
				None => Vec::new(),
			};
			#[cfg(test)]
			if let (true, Some(v)) = (mis_on, self.test_mission_traces.borrow_mut().as_mut())
			{
				let base = n_out_chunk * (EFFORT_SLOTS + trk_slots);
				v.extend((0..n_out_chunk).map(|idx| effortv[base + idx * mis_slots..base + (idx + 1) * mis_slots].to_vec()));
			}
			for gi in 0..g
			{
				for ce in 0..chunk_ep_count
				{
					let idx = gi * chunk_ep_count + ce;
					let ef = &effortv[idx * EFFORT_SLOTS..idx * EFFORT_SLOTS + 8];
					let o = crate::episode_acc::EpisodeOut {
						reward: reward[idx],
						sum_err: sumerr[idx],
						steps: stepsv[idx],
						diverged: divv[idx] != 0,
						jerk: jerkv[idx],
						mono: monov[idx],
						steady: steadyv[idx],
						rise: risev[idx],
						settle_abs: settleabv[idx],
						settle_rel: settlerev[idx],
						itae: itaev[idx],
						iae: iaev[idx],
						ise: isev[idx],
						effort: [ef[0], ef[1], ef[2], ef[3], ef[4], ef[5], ef[6], ef[7]],
					};
					agg_per_g[gi].push(&o);
					if let Some(a) = ain.as_deref_mut()
					{
						let b = n_out_chunk * (EFFORT_SLOTS + trk_slots + mis_slots + sf_slots + wob_slots + trj_slots) + idx * ain_slots;
						a.push(gi, &effortv[b..b + ain_slots]);
						if let Some(x) = xp.as_deref_mut()
						{
							let c = n_out_chunk * (EFFORT_SLOTS + trk_slots + mis_slots + sf_slots + wob_slots + trj_slots + ain_slots) + idx * xp_slots;
							x.push(&effortv[c..c + xp_slots], &effortv[b..b + ain_slots]);
						}
					}
					let mean_err = crate::row_agg::mean_err(&o);
					let hold_reached = ef[5] != crate::cpu_score::HOLD_NOT_REACHED;
					let hold_slot = |k: usize| if hold_reached { ef[k] as f64 } else { f64::NAN };
					let is_stable = crate::row_agg::is_stable(&o);
					if let Some(sink) = per_episode.as_deref_mut()
					{
						sink.push(vec![
							gi as f64,
							(chunk_start + ce) as f64,
							if is_stable { 1.0 } else { 0.0 },
							if divv[idx] != 0 { 1.0 } else { 0.0 },
							mean_err,
							steadyv[idx] as f64,
							effortv[idx * EFFORT_SLOTS + 2] as f64,
							effortv[idx * EFFORT_SLOTS + 1] as f64,
							effortv[idx * EFFORT_SLOTS] as f64,
							jerkv[idx] as f64,
							stepsv[idx] as f64,
							// ABI 32: appended — mean |dx|, |dy| (m).
							effortv[idx * EFFORT_SLOTS + 3] as f64,
							effortv[idx * EFFORT_SLOTS + 4] as f64,
							// ABI 51: appended — hold-window pos_err, |dz| (m); NaN for an
							// episode that never reached the window.
							hold_slot(5),
							hold_slot(6),
						]);
						// ABI 78: appended under tracking — the 7-float tracking sink.
						if let Some(row) = sink.last_mut()
						{
							row.extend(trk_sink(idx).iter().map(|&v| v as f64));
							// CTRL-146: + the mission record after the 7 floats (the CPU sink's layout).
							if let Some(m) = mis_rows.get(idx)
							{
								row.extend_from_slice(m);
							}
						}
					}
				}
			}
			completed_episodes = chunk_end;
			chunk_start = chunk_end;
		}

		// Aggregate per-genome over completed episodes only. Each row is 14 metrics:
		// [reward, err_rad, stable, jerk, mono, steady_rad, rise_s, settle_abs_s,
		//  settle_rel_s, itae, iae, ise, effort, pos_err_m, alt_err_m, dx_m, dy_m].
		// (dx_m/dy_m appended by ABI 32 = mean |x|, |y| error.) Vec<Vec>
		// (not a tuple)
		// so more metrics can be appended without hitting PyO3's 12-arity ceiling.
		// pos_err_m (14/08/2026) = mean 3D Euclidean position error in METRES —
		// |alt err| on a vertical-only stage-1 run, 0.0 with translation off.
		// If none completed (cancellation before the first chunk) → all-zero sentinel.
		// If none completed (cancellation before the first chunk) RowAgg gives the all-zero sentinel.
		let out: Vec<Vec<f64>> = agg_per_g.iter().map(|a| a.row().to_vec()).collect();
		let _ = completed_episodes;
		Ok(out)
	}
}

/// PyO3 entry: score a population of controllers on the GPU. Returns per-genome
/// (mean_reward, mean_attitude_error_rad, stable_rate, mean_jerk, mean_mono,
/// mean_steady_error_rad). Sim params default to AttitudeSim's defaults so the
/// rollout physics matches the CPU sim.
///
/// CTRL-54 (22/11/2026): same semantics as score_controllers_cpu, NOT bit-identical. The
/// kernel is f32 throughout (since ABI 61 its Mahony estimator + heading are bit-identical to
/// the CPU's mahony_f32.rs MahonyF32 — no longer a difference), uses Metal transcendentals (Box-Muller gyro noise,
/// atan2/asin/acos) where the CPU uses libm, is compiled fast-math, and sums episode metrics
/// in f32. An episode agrees to ~1e-6 relative until an ulp lands on a threshold and it
/// forks (~1e-3); a production batch differs by ~1e-3 relative. Fast-math off does not
/// remove the forks. Tolerance pinned in ctrl54_e2e_parity_tests.rs.
/// The E5 residual hybrid's kernel config from score_controllers_metal's arguments. CTRL-173 (ABI 115): one
/// builder, so the CPU twin (residual_baseline.rs ResidualBaseline::e5, the same arguments) and the parity
/// tests (ctrl173_residual_tests.rs) hand both devices the same baseline.
#[allow(clippy::too_many_arguments)]
pub(crate) fn e5_residual_cfg(residual_scale: f32, residual_clamp: f32, pid_gains: [f32; 10], dt: f32, k_thrust: f32, af_pid_att: [f64; 12], af_pid_rate: [f64; 12], af_pid_out_limit_n: f64, af_pid_hover_n: f64, af_pid_attitude_hz: f64, af_pid_lpf_hz: f64) -> ResidualCfg
{
	let cascade = if af_pid_attitude_hz > 0.0
	{
		crate::pid_firmware::AttitudePidFirmwareRs::from_si_arrays(
			af_pid_att,
			af_pid_rate,
			af_pid_out_limit_n,
			af_pid_hover_n,
			k_thrust as f64,
			(1.0 / dt.max(1e-9)).round() as u32,
			af_pid_attitude_hz,
			af_pid_lpf_hz,
		)
		.map(|fw| {
			let lpf = fw.rate_lpf_coeffs().unwrap_or([0.0; 5]);
			let f32x12 = |a: [f64; 12]| {
				let mut o = [0.0f32; 12];
				for i in 0..12
				{
					o[i] = a[i] as f32;
				}
				o
			};
			PidFwCfg {
				att: f32x12(af_pid_att),
				rate: f32x12(af_pid_rate),
				out_limit_n: af_pid_out_limit_n as f32,
				hover_n: af_pid_hover_n as f32,
				k_thrust,
				decimation: fw.decimation(),
				dt: fw.rate_stage().dt_rate() as f32,
				lpf: [
					lpf[0] as f32,
					lpf[1] as f32,
					lpf[2] as f32,
					lpf[3] as f32,
					lpf[4] as f32,
				],
				filter_on: if af_pid_lpf_hz > 0.0 { 1 } else { 0 },
			}
		})
	}
	else
	{
		None
	};
	ResidualCfg {
		scale: residual_scale,
		clamp: residual_clamp,
		pid: pid_gains,
		cascade,
	}
}

#[pyfunction]
#[pyo3(signature = (
	controllers, q0, omega0, num_episodes, steps,
	dt = 0.001, arm_length = 0.075, k_thrust = 2.4, k_drag = 0.05,
	inertia = [0.0023, 0.0023, 0.0046], gravity = 9.81,
	motor_lag_s = 0.0,
	target = [0.0, 0.0, 0.0],
	dist_enabled = false,
	dist_tau_bias = [0.0, 0.0, 0.0],
	dist_gust_sigma = 0.0,
	dist_gust_tau_c = 0.1,
	dist_motor_asym = [1.0, 1.0, 1.0, 1.0],
	dist_gyro_sigma = 0.0,
	dist_gyro_bias_walk = 0.0,
	dist_accel_sigma = 0.0,
	dist_seed = 0,
	// W2.4 D5 dropout/freeze + D6 latency + D7 torque-scale jitter —
	// 0-defaults = exactly-off (bit-identical legacy rollout).
	dist_dropout_prob = 0.0,
	dist_dropout_len_steps = 0,
	dist_obs_delay_steps = 0,
	dist_torque_scale_jitter = 0.0,
	// E5 residual hybrid — default disabled = pure-WNN. pid_gains =
	// [kp_rp, ki_rp, kd_rp, iclamp_rp, kp_yaw, ki_yaw, kd_yaw, iclamp_yaw, hover, authority].
	residual_enabled = false,
	residual_scale = 1.0,
	residual_clamp = 0.4,
	pid_gains = [1.2, 0.0, 0.30, 0.5, 0.6, 0.0, 0.20, 0.5, 0.5, 0.4],
	// L2 (06/08/2026): firmware PID cascade for the RESIDUAL baseline. Same af_pid_*
	// names score_classical_baseline/the trainer take, so one EpisodeConfig.airframe
	// feeds every path. attitude_hz = 0 (default) ⇒ no cascade ⇒ the legacy single-loop
	// pid_step, bit-identical to every pre-L2 residual run.
	af_pid_att = [0.0; 12],
	af_pid_rate = [0.0; 12],
	af_pid_out_limit_n = 0.0,
	af_pid_hover_n = 0.0,
	af_pid_attitude_hz = 0.0,
	af_pid_lpf_hz = 0.0,
	// Overactuated Phase 1 — None = legacy quad sim. Rows are
	// [px,py,pz, ax,ay,az, spin, k_thrust, k_drag] (the set_geometry row
	// contract; pass the PERTURBED table for tilt/position error).
	// rotor_asym = per-rotor thrust multipliers (N-rotor D3 twin), baked
	// into the effective k_thrust at upload.
	geometry = None,
	rotor_asym = None,
	// Overactuated Phase 2 — allocator-LQR residual baseline. alloc_rows =
	// the NOMINAL geometry (the allocator's model; perturb only `geometry`).
	// Requires residual_enabled=true (scale/clamp; pid_gains then unused).
	alloc_rows = None,
	alloc_q_att = 12.0,
	alloc_q_rate = 1.0,
	alloc_r_ctrl = 1.0,
	alloc_tau_max = 0.144,
	alloc_f_hover = None,
	alloc_lambda = 1e-6,
	// SCOPE C STAGE 1 (13/08/2026) — same kwargs as score_controllers_cpu, so
	// the two scorers stay interchangeable. translation=false ⇒ bit-identical.
	translation = false,
	target_altitude = 0.0,
	lambda_alt = 0.0,
	init_z = vec![],
	init_vz = vec![],
	ep_mass = vec![],
	ep_collective_frac = vec![],
	lambda_pos = 0.0,
	init_x = vec![],
	init_y = vec![],
	// ABI 32: same kwargs as score_controllers_cpu (real-life plant + the G5
	// attitude-error reference; translation-only, defaults = ABI 31).
	imu_specific_force = false,
	rotor_drag = 0.0,
	att_err_tilt_ref = false,
	pos_omega = 1.0,
	pos_zeta = 1.0,
	pos_max_tilt_rad = 0.5236,
	// 14/09/2026: true ⇒ the returned list is the g aggregate rows FOLLOWED BY
	// g*num_episodes per-episode rows (see score_with_episodes). false ⇒
	// exactly the pre-14/09 return. The aggregate rows are identical either way.
	per_episode = false,
	// L3 (ABI 51): the altitude integrator that shapes the student's `alt_err`
	// observation (altitude_integrator.rs) — 0 off (bit-identical; the alt_pd_*
	// kwargs are then not read), 1 pi, 2 pole3. Its gains come from the altitude PD
	// the TRAINER's label used: pass the training config's alt_pd_omega / alt_pd_zeta
	// / alt_pd_max_delta and its nominal mass (af_mass) as alt_pd_mass.
	alt_integral = 0,
	alt_pd_omega = 2.0,
	alt_pd_zeta = 1.0,
	alt_pd_max_delta = 0.25,
	alt_pd_mass = 0.0,
	// ABI 59 (CTRL-58): OPT-IN per-episode tail export — each genome's row is followed by
	// [n, e_1 .. e_n] (per-episode mean err, degrees, episode order; diverged = tail_diverged_
	// err_deg). Built HOST-side from the per-episode export (no kernel change); twin of
	// score_controllers_cpu(episode_errs=). False (default) ⇒ rows unchanged.
	episode_errs = false,
	tail_diverged_err_deg = 8.0,
	// CTRL-86 S1/S2 (ABI 65): the plant actuator's spin-down settling time (0 ⇒
	// symmetric) and armed-idle floor (0 ⇒ none). Real-life plant (translation) only.
	motor_lag_down_s = 0.0, pwm_min = 0.0,
	// CTRL-83 (ABI 66): twin of score_controllers_cpu's — design-model lag (D1), payload
	// step (D3), anchor mass (D2). All default-inert, translation-only.
	model_motor_lag_s = None, payload_step_s = None, payload_mass_scale = 1.0, anchor_mass = None,
	// CTRL-87 (ABI 68): twin of score_controllers_cpu's — the GA search pool's per-episode
	// plant-lag spread (lo, hi) s, drawn host-side so CPU and Metal fly the same T_e.
	train_motor_lag_range = None,
	// CTRL-89 (ABI 70), translation + weather only, default-inert: inertia_jitter = the
	// per-episode JOINT plant-inertia half-width j (s_e ~ U(1 − j, 1 + j)); control_latency_ms
	// = the per-episode command transport delay range (lo, hi) ms, quantized to dt — both
	// drawn host-side from the episode's weather seed (plant_jitter.rs), identically for the
	// rivals (score_classical_baseline). Every model stays nominal. 0.0 / None ⇒ ABI 68.
	inertia_jitter = 0.0, control_latency_ms = None,
	// CTRL-100 (ABI 75): twin of score_controllers_cpu's — the position sensor (pos_sensor.rs
	// layout), keyed on disturbance_episode_seed(dist_seed, e). None ⇒ the ABI-74 pipeline.
	pos_sensor = None,
	// CTRL-101 (ABI 78): twin of score_controllers_cpu's — the reference (FC_TRACK(12)) and the
	// opt-in 7-float per-episode tracking sink, per controller then per episode (f32 sums on
	// the GPU). With track on, per_episode rows carry the 7 floats appended. None ⇒ ABI 76.
	track = None, track_out = None,
	// CTRL-117 (ABI 85): "led" (default, ABI 84) | "now" — the G5 TRACKING attitude-error reference's
	// feed-forward row a(t + lead) | a(t) (track_att_ref.rs). "now" needs att_err_tilt_ref and track.
	track_att_ref = "led",
	// CTRL-147 (ABI 91): twin of score_controllers_cpu's — per controller [Σ episode SimpleFlight return,
	// Σ decisions paid, episodes] (FC_SF_REWARD(15), f32 per episode). Needs translation + CTBR, no
	// residual / geometry. Measurement only. None ⇒ the ABI-90 pipeline.
	sf_out = None,
	// CTRL-151 (ABI 98), OPT-IN, HOLD only (track=None), quad pipeline: a Python list => per genome,
	// per episode (genome-major, episode order — score_controllers_cpu's layout), the 1-10 Hz steady
	// tilt wobble in rad (tilt_wobble.rs, replayed host-side from the kernel's FC_TILT_WOBBLE trace;
	// NaN = diverged). Measurement only. None ⇒ the ABI-97 pipeline.
	tilt_wobble_out = None,
	// CTRL-173 (ABI 114): twins of score_controllers_cpu's all-in sinks — axis_out (the 14-float per-axis
	// split per controller, HoldPolicy::FallbackWhole), fail_out ([lost, episodes] per controller at
	// fail_m), lit_out (the LIT_FLOATS literature record per controller). FC_ALLIN(19): the kernel writes
	// the f32 per-episode sums, the host folds them with the CPU's own aggregation — byte-identical to
	// score_controllers_cpu on the same episodes. Measurement only. None ⇒ the ABI-111 pipeline.
	axis_out = None, fail_out = None, fail_m = crate::track_fail::TRACK_FAIL_M, lit_out = None,
	// CTRL-219 (ordinary_day.rs), translation + weather only: the ordinary day's fields (ordinary_day_fields(), in order). None (default) ⇒ the row bit for bit.
	ordinary_day = None,
	// CTRL-219: tilt_episodes_out: a list => each episode's mean tilt err (degrees, lit_out's own), controllers in order. None (default) builds nothing.
	tilt_episodes_out = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn score_controllers_metal(
	controllers: Vec<PyRef<WnnController>>,
	q0: Vec<f32>,
	omega0: Vec<f32>,
	num_episodes: usize,
	steps: usize,
	dt: f32,
	arm_length: f32,
	k_thrust: f32,
	k_drag: f32,
	inertia: [f32; 3],
	gravity: f32,
	// MOTOR LAG: Molchanov eq. (7) 2% SETTLING time T (s). 0.0 = OFF and
	// bit-identical (S8: T is NOT the time constant; tau = T/4).
	motor_lag_s: f32,
	target: [f32; 3],
	// W2 disturbances — defaults = disabled = pre-W2 behavior. dist_seed is
	// the BASE seed; per-episode seeds derive in-kernel (disturbance_episode_seed).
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
	residual_enabled: bool,
	residual_scale: f32,
	residual_clamp: f32,
	pid_gains: [f32; 10],
	af_pid_att: [f64; 12],
	af_pid_rate: [f64; 12],
	af_pid_out_limit_n: f64,
	af_pid_hover_n: f64,
	af_pid_attitude_hz: f64,
	af_pid_lpf_hz: f64,
	geometry: Option<Vec<[f32; 9]>>,
	rotor_asym: Option<Vec<f32>>,
	alloc_rows: Option<Vec<[f32; 9]>>,
	alloc_q_att: f64,
	alloc_q_rate: f64,
	alloc_r_ctrl: f64,
	alloc_tau_max: f64,
	alloc_f_hover: Option<f64>,
	alloc_lambda: f32,
	translation: bool,
	target_altitude: f32,
	lambda_alt: f32,
	init_z: Vec<f32>,
	init_vz: Vec<f32>,
	ep_mass: Vec<f32>,
	ep_collective_frac: Vec<f32>,
	lambda_pos: f32,
	init_x: Vec<f32>,
	init_y: Vec<f32>,
	imu_specific_force: bool,
	rotor_drag: f32,
	att_err_tilt_ref: bool,
	pos_omega: f32,
	pos_zeta: f32,
	pos_max_tilt_rad: f32,
	per_episode: bool,
	alt_integral: u8,
	alt_pd_omega: f64,
	alt_pd_zeta: f64,
	alt_pd_max_delta: f64,
	alt_pd_mass: f64,
	episode_errs: bool,
	tail_diverged_err_deg: f64,
	motor_lag_down_s: f32,
	pwm_min: f32,
	model_motor_lag_s: Option<f32>,
	payload_step_s: Option<f32>,
	payload_mass_scale: f32,
	anchor_mass: Option<f32>,
	train_motor_lag_range: Option<(f32, f32)>,
	inertia_jitter: f32,
	control_latency_ms: Option<(f32, f32)>,
	pos_sensor: Option<Vec<f32>>,
	track: crate::stage1::TrackKwarg,
	track_out: Option<&Bound<'_, pyo3::types::PyList>>,
	track_att_ref: &str,
	sf_out: Option<&Bound<'_, pyo3::types::PyList>>,
	tilt_wobble_out: Option<&Bound<'_, pyo3::types::PyList>>,
	axis_out: Option<&Bound<'_, pyo3::types::PyList>>,
	fail_out: Option<&Bound<'_, pyo3::types::PyList>>,
	fail_m: f64,
	lit_out: Option<&Bound<'_, pyo3::types::PyList>>,
	ordinary_day: Option<Vec<f32>>,
	tilt_episodes_out: Option<&Bound<'_, pyo3::types::PyList>>,
) -> PyResult<Vec<Vec<f64>>>
{
	let verr = pyo3::exceptions::PyValueError::new_err;
	if sf_out.is_some() && (residual_enabled || geometry.is_some() || alloc_rows.is_some())
	{
		return Err(verr("score_controllers_metal: sf_out refuses the residual / geometry / allocator pipelines".to_string()));
	}
	let pos_sensor = crate::pos_sensor::scorer_spec(pos_sensor.as_deref(), dt, translation, dist_enabled, "score_controllers_metal").map_err(verr)?;
	let track_att = crate::stage1::parse_track_att_ref(track_att_ref, "score_controllers_metal").map_err(verr)?;
	let (plant, att_ref) = crate::stage1::stage1_extras(
		imu_specific_force,
		rotor_drag,
		att_err_tilt_ref,
		gravity,
		pos_omega,
		pos_zeta,
		pos_max_tilt_rad,
		track_att,
	)
	.map_err(verr)?;
	let plant = plant.with_actuator(motor_lag_s, motor_lag_down_s, pwm_min).map_err(verr)?;
	plant.require_translation(translation, "score_controllers_metal").map_err(verr)?;
	let stress_kw = crate::stress_opts::StressKwargs { model_motor_lag_s, payload_step_s, payload_mass_scale };
	let stress = crate::stress_opts::StressOpts::from_kwargs(stress_kw, plant.actuator(motor_lag_s), dt, steps).map_err(verr)?;
	stress.require_translation(translation, "score_controllers_metal").map_err(verr)?;
	crate::stage1::require_anchor_translation(anchor_mass, translation, "score_controllers_metal").map_err(verr)?;
	let ep_motor_lag = crate::train_lag_range::scorer_episode_lags(
		train_motor_lag_range,
		plant.actuator(motor_lag_s),
		translation,
		dist_enabled,
		dist_seed,
		num_episodes,
		"score_controllers_metal",
	)
	.map_err(verr)?;
	let mut ep_plant = crate::plant_jitter::scorer_episode_plant(
		inertia_jitter,
		control_latency_ms,
		dt,
		translation,
		dist_enabled,
		dist_seed,
		num_episodes,
		"score_controllers_metal",
	)
	.map_err(verr)?;
	ep_plant.days = crate::ordinary_day::scorer_days(ordinary_day.as_deref(), dt, k_thrust, translation, dist_enabled, dist_seed, num_episodes, "score_controllers_metal").map_err(verr)?;
	if !ep_plant.days.is_empty() && (geometry.is_some())
	{
		return Err(verr("score_controllers_metal: ordinary_day flies this simulator's quad (no N-rotor geometry, no external simulator)".to_string()));
	}
	if att_ref.is_tilt() && !translation
	{
		return Err(verr("score_controllers_metal: att_err_tilt_ref needs translation=True".to_string()));
	}
	// L3: the student's altitude integrator (OFF at mode 0, nothing else read).
	if alt_integral != 0 && !translation
	{
		return Err(verr("score_controllers_metal: alt_integral needs translation=True".to_string()));
	}
	// ABI 58: one RolloutParams per launch ⇒ the population must agree on the yaw FF.
	if controllers.iter().any(|c| c.yaw_trim_ff_gain() != controllers[0].yaw_trim_ff_gain())
	{
		return Err(verr("score_controllers_metal: a batch mixes yaw_trim_ff on/off".to_string()));
	}
	// ABI 57: one RolloutParams per launch ⇒ the population must agree on the yaw delta_max.
	if controllers.iter().any(|c| c.delta_max_yaw() != controllers[0].delta_max_yaw())
	{
		return Err(verr("score_controllers_metal: a batch mixes delta_max_yaw values".to_string()));
	}
	// ABI 64: one RolloutParams per launch ⇒ the population must agree on the lead input.
	if controllers.iter().any(|c| c.yaw_lead_tau() != controllers[0].yaw_lead_tau())
	{
		return Err(verr("score_controllers_metal: a batch mixes obs_yaw_lead values".to_string()));
	}
	// ABI 63: one RolloutParams per launch ⇒ the population must agree on the yaw leak.
	if controllers.iter().any(|c| c.delta_leak_yaw() != controllers[0].delta_leak_yaw())
	{
		return Err(verr("score_controllers_metal: a batch mixes delta_leak_yaw values".to_string()));
	}
	// ABI 55: one RolloutParams per launch ⇒ the population must agree on the heading source.
	if controllers.iter().any(|c| c.yaw_from_att_est() != controllers[0].yaw_from_att_est())
	{
		return Err(verr("score_controllers_metal: a batch mixes yaw_from_att_est on/off".to_string()));
	}
	let alt_int = crate::altitude_integrator::AltitudeIntegrator::from_plant(
		alt_integral,
		alt_pd_mass,
		gravity as f64,
		k_thrust as f64,
		alt_pd_omega,
		alt_pd_zeta,
		alt_pd_max_delta,
		dt,
	)
	.map_err(verr)?;
	// STAGE 1: built here, validated inside score() against num_episodes.
	let stage1_cfg = if translation
	{
		let mut cfg = crate::stage1::Stage1Cfg {
			target_altitude,
			lambda_alt,
			init_z,
			init_vz,
			mass: ep_mass,
			collective_frac: ep_collective_frac,
			lambda_pos,
			init_x,
			init_y,
			plant,
			att_ref,
			alt_int,
			stress,
			ep_motor_lag,
			ep_plant,
			pos_sensor,
			track: crate::stage1::scorer_track(&track, num_episodes, steps, "score_controllers_metal").map_err(verr)?,
		};
		// CTRL-83 D2: rebase the draws ONCE, host-side, so the kernel's in-shader hover
		// reads the same anchor the CPU scorer does (validated first: the rebase divides
		// by each mass draw).
		if let Some(m) = anchor_mass
		{
			cfg.validate(num_episodes).map_err(verr)?;
			cfg.anchor_at_mass(m).map_err(verr)?;
		}
		Some(cfg)
	}
	else
	{
		None
	};
	let evaluator =
		ControllerRolloutEvaluator::new().map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
	let alloc = match &alloc_rows
	{
		Some(rows) => Some(
			crate::optimal::AllocBaseline::build(
				rows,
				inertia,
				alloc_q_att,
				alloc_q_rate,
				alloc_r_ctrl,
				alloc_tau_max,
				alloc_f_hover,
				alloc_lambda,
			)
			.map_err(pyo3::exceptions::PyValueError::new_err)?,
		),
		None => None,
	};
	let rotor_table = match &geometry
	{
		Some(rows) => Some(
			build_rotor_table(rows, rotor_asym.as_deref())
				.map_err(pyo3::exceptions::PyValueError::new_err)?,
		),
		None =>
		{
			if rotor_asym.is_some()
			{
				return Err(pyo3::exceptions::PyValueError::new_err(
					"rotor_asym requires geometry (the quad path models motor asymmetry \
					 via dist_motor_asym instead)"
						.to_string(),
				));
			}
			None
		}
	};
	let residual = residual_enabled.then(|| e5_residual_cfg(residual_scale, residual_clamp, pid_gains, dt, k_thrust, af_pid_att, af_pid_rate, af_pid_out_limit_n, af_pid_hover_n, af_pid_attitude_hz, af_pid_lpf_hz));
	let dist = if dist_enabled
	{
		Some(crate::controller::Disturbance {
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
			seed: dist_seed,
		})
	}
	else
	{
		None
	};
	let refs: Vec<&WnnController> = controllers.iter().map(|c| &**c).collect();
	if episode_errs && !(tail_diverged_err_deg.is_finite() && tail_diverged_err_deg > 0.0)
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"score_controllers_metal: tail_diverged_err_deg must be finite and > 0 (got {tail_diverged_err_deg})")));
	}
	crate::stage1::require_track_for_out(stage1_cfg.as_ref().is_some_and(|s| s.track.is_some()), track_out.is_some(), "score_controllers_metal")
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
	if tilt_wobble_out.is_some() && sf_out.is_some()
	{
		// Not combined (no use case: the SimpleFlight return scores the tracking-free PPO rival, the
		// wobble the stage-select hold read). Raised in docs/ctrl151_hold_select_prereg.md §Raised.
		return Err(pyo3::exceptions::PyValueError::new_err(
			"score_controllers_metal: tilt_wobble_out and sf_out are not combined in one call (CTRL-151 §Raised) — score them separately"));
	}
	crate::track_fail::TrackFailAcc::check_m(fail_m, "score_controllers_metal").map_err(verr)?;
	let want_ain = axis_out.is_some() || fail_out.is_some() || lit_out.is_some() || tilt_episodes_out.is_some();
	if per_episode || episode_errs || track_out.is_some() || sf_out.is_some() || tilt_wobble_out.is_some() || want_ain
	{
		if sf_out.is_some()
		{
			crate::sf_reward::require_sf(stage1_cfg.is_some(), refs.iter().all(|c| c.ctbr_ref().is_some()), "score_controllers_metal").map_err(verr)?;
		}
		// ONE dispatch carrying every requested sink (CTRL-173: was one branch per sink).
		let mut episodes: Vec<Vec<f64>> = Vec::with_capacity(refs.len() * num_episodes);
		let mut sf_rows: Vec<[f64; 4]> = Vec::new();
		let mut wob_rows: Vec<[f64; 3]> = Vec::new();
		let mut ain = crate::allin_sinks::AllinSinks::new(fail_m);
		let mut agg = evaluator
			.score_impl(
				&refs,
				&q0,
				&omega0,
				num_episodes,
				steps,
				(dt, arm_length, k_thrust, inertia, gravity),
				k_drag,
				motor_lag_s,
				target,
				dist,
				residual,
				rotor_table.as_deref(),
				alloc.as_ref(),
				stage1_cfg.as_ref(),
				Some(&mut episodes),
				sf_out.is_some().then_some(&mut sf_rows),
				tilt_wobble_out.is_some().then_some(&mut wob_rows),
				want_ain.then_some(&mut ain),
				None,
			)
			.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
		if let Some(list) = sf_out
		{
			let mut sums = vec![crate::sf_reward::SfSum::new(crate::sf_reward::SF_RESET_THRES_M); refs.len()];
			for r in &sf_rows
			{
				sums[r[0] as usize].add(r[2], r[3] as u32);
			}
			for v in sums.iter().flat_map(|s| s.flat())
			{
				list.append(v)?;
			}
		}
		for gi in 0..if want_ain { ain.genomes() } else { 0 }
		{
			if let Some(list) = axis_out
			{
				for v in ain.axis_flat(gi)
				{
					list.append(v)?;
				}
			}
			if let Some(list) = fail_out
			{
				for v in ain.fail_flat(gi)
				{
					list.append(v)?;
				}
			}
			if let Some(list) = lit_out
			{
				for v in ain.lit_flat(gi)
				{
					list.append(v)?;
				}
			}
			if let Some(list) = tilt_episodes_out
			{
				list.call_method1("extend", (ain.tilts_deg(gi).to_vec(),))?;
			}
		}
		if let Some(list) = tilt_wobble_out
		{
			// genome-major, episode order (the chunks interleave genomes): the CPU scorer's layout.
			wob_rows.sort_by(|a, b| (a[0] as usize, a[1] as usize).cmp(&(b[0] as usize, b[1] as usize)));
			for r in &wob_rows
			{
				list.append(r[2])?;
			}
		}
		if episode_errs
		{
			let per_g = crate::episode_tail::per_genome_from_episode_rows(&episodes, agg.len(), tail_diverged_err_deg);
			for (row, eps) in agg.iter_mut().zip(per_g)
			{
				row.push(eps.len() as f64);
				row.extend(eps);
			}
		}
		if let Some(list) = track_out
		{
			let mut rows: Vec<&Vec<f64>> = episodes.iter().collect();
			rows.sort_by_key(|r| (r[0] as usize, r[1] as usize));
			// CTRL-146: an episode's sink is the 7 tracking floats [+ the mission record].
			let width = stage1_cfg.as_ref().and_then(|s| s.track.as_ref()).map_or(crate::ref_table::TRACK_SINK, |t| t.sink_width());
			for r in rows
			{
				for v in &r[r.len() - width..]
				{
					list.append(*v)?;
				}
			}
		}
		if per_episode
		{
			agg.extend(episodes);
		}
		return Ok(agg);
	}
	evaluator
		.score(
			&refs,
			&q0,
			&omega0,
			num_episodes,
			steps,
			(dt, arm_length, k_thrust, inertia, gravity),
			k_drag,
			motor_lag_s,
			target,
			dist,
			residual,
			rotor_table.as_deref(),
			alloc.as_ref(),
			stage1_cfg.as_ref(),
		)
		.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))
}

// =============================================================================
// ControllerTrainer — GPU host for the controller_train kernel (split_retrain_output
// on GPU). Thread = genome. Uploads frozen state memory + connections + recorded
// trajectories + an EMPTY output marker table (values pre-set to the hover sentinel
// 2), dispatches, and reads back the trained output cells per (genome, neuron).
// =============================================================================
const MARKER_FINAL_U32: u32 = 0xFFFF_FFFFu32;

/// Host mirror of marker_slots.metal `slot_hash` / atomic_hashtable.rs `Inner::hash`
/// — the Murmur3 finalizer masked to the table size. Used to seed the output marker
/// table (train_seeded) at the exact home index find_or_claim_slot would probe from.
#[inline]
pub(crate) fn host_slot_hash(key: u64, mask: u64) -> usize
{
	let mut x = key;
	x ^= x >> 33;
	x = x.wrapping_mul(0xff51afd7ed558ccd);
	x ^= x >> 33;
	x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
	x ^= x >> 33;
	(x & mask) as usize
}

/// Place `addr` into the [off, off+cap) marker region at the first EMPTY slot in its
/// linear-probe chain (the slot find_or_claim_slot would claim). Single-threaded host
/// seeding — keys are assumed distinct (one cell per address). cap is a power of two.
#[inline]
fn host_seed_slot(markers: &[u32], off: usize, cap: usize, addr: u64) -> usize
{
	let mask = (cap - 1) as u64;
	let mut idx = host_slot_hash(addr, mask);
	for _ in 0..cap
	{
		let slot = off + idx;
		if markers[slot] == 0u32
		{
			return slot;
		} // MARKER_EMPTY
		idx = ((idx as u64 + 1) & mask) as usize;
	}
	off // unreachable: cap sized for seeded+new with <0.5 load
}

/// Same layout as the Metal StateCommitParams.
#[repr(C)]
#[derive(Clone, Copy)]
struct StateCommitParams
{
	num_genomes: u32,
	n_state: u32,
	num_commits: u32,
	memory_mode: u32,
}

/// One section-(c) state commit: nudge (genome, neuron)'s cell at `addr` toward
/// `target_true`. The walk emits these in record order; the ORDER IS SEMANTIC, because
/// nudge is a read-modify-write.
#[derive(Clone, Copy, Debug)]
pub struct StateCommit
{
	pub genome: u32,
	pub neuron: u32,
	pub addr: u64,
	pub target_true: bool,
}

/// Find `addr` in the [off, off+cap) region, following the same linear probe
/// `find_or_claim_slot` uses. Returns the slot, or None if absent. The read twin of
/// `host_seed_slot` — needed to verify a resident table host-side without a readback
/// pass that re-sorts everything.
// Kept: verification half of the GPU state-commit port (docs/gpu_solve_port_design.md).
// Unused until the port's host-side check lands — deliberately not deleted.
#[allow(dead_code)]
#[inline]
fn host_lookup_slot(
	markers: &[u32],
	keys: &[u64],
	off: usize,
	cap: usize,
	addr: u64,
) -> Option<usize>
{
	let mask = (cap - 1) as u64;
	let mut idx = host_slot_hash(addr, mask);
	for _ in 0..cap
	{
		let slot = off + idx;
		if markers[slot] == 0u32
		{
			return None;
		} // EMPTY ⇒ not present
		if markers[slot] == MARKER_FINAL_U32 && keys[slot] == addr
		{
			return Some(slot);
		}
		idx = ((idx as u64 + 1) & mask) as usize;
	}
	None
}

/// A resident, in-kernel-WRITABLE cell layer: one open-addressing slot region per
/// (genome, neuron), addressed by `find_or_claim_slot(markers, keys, off[gn], cap[gn], …)`
/// and mutated by `slot_nudge` / `slot_set_direct`.
///
/// 04/08/2026: extracted from the output-layer construction in `train_impl` so the STATE
/// layer can reuse the identical, parity-proven layout instead of a second hand-rolled
/// copy. The bptt window walk commits to BOTH layers — section (c) to state, (d) to
/// output — so state cannot stay a read-only sorted export the way it is today
/// (docs/gpu_solve_port_design.md).
// pub(crate) to match `state_commit`, which takes a `&SlotTable` and is itself
// pub(crate) — a private type in a more-public signature is unusable by the caller.
pub(crate) struct SlotTable
{
	off: Vec<u32>,
	cap: Vec<u32>,
	markers: Vec<u32>,
	keys: Vec<u64>,
	values: Vec<u32>,
}

impl SlotTable
{
	/// `steps_per_genome[gi]` bounds the NEW addresses a genome can touch (≤ one
	/// distinct address per step per neuron). `seed[gi]`, when given, is that genome's
	/// existing cells for this layer: the region must also hold them, so it is sized
	/// for (seeded + new) using the worst-case neuron, and they are replayed at exactly
	/// the slot `find_or_claim_slot` would claim so the kernel nudges FROM the
	/// accumulated value rather than from EMPTY (mirrors read_cell).
	fn build(
		steps_per_genome: &[u64],
		num_neurons: usize,
		seed: Option<&[ram_core::sparse_memory::SparseGpuExport]>,
	) -> Self
	{
		let g = steps_per_genome.len();
		let (mut off, mut cap) = (
			Vec::with_capacity(g * num_neurons),
			Vec::with_capacity(g * num_neurons),
		);
		let mut total: u64 = 0;
		for (gi, &steps_g) in steps_per_genome.iter().enumerate()
		{
			let max_existing: u64 = seed
				.map(|s| {
					(0..num_neurons)
						.map(|n| s[gi].counts[n] as u64)
						.max()
						.unwrap_or(0)
				})
				.unwrap_or(0);
			// 50% load factor, power-of-two so the probe mask is (cap-1).
			let c = ((steps_g + max_existing).saturating_mul(2).max(16)).next_power_of_two() as u32;
			for _ in 0..num_neurons
			{
				off.push(total as u32);
				cap.push(c);
				total += c as u64;
			}
		}
		let total = total as usize;
		// markers EMPTY=0; keys read only when FINAL; values 2 = EMPTY hover sentinel
		// (the kernel's HOST CONTRACT).
		let mut t = SlotTable {
			off,
			cap,
			markers: vec![0u32; total],
			keys: vec![0u64; total],
			values: vec![2u32; total],
		};
		if let Some(exports) = seed
		{
			for gi in 0..g
			{
				for n in 0..num_neurons
				{
					let gn = gi * num_neurons + n;
					let (o, c) = (t.off[gn] as usize, t.cap[gn] as usize);
					let e = &exports[gi];
					let (e0, ec) = (e.offsets[n] as usize, e.counts[n] as usize);
					for i in 0..ec
					{
						let (addr, val) = (e.keys[e0 + i], e.values[e0 + i] as u32);
						let slot = host_seed_slot(&t.markers, o, c, addr);
						t.markers[slot] = MARKER_FINAL_U32;
						t.keys[slot] = addr;
						t.values[slot] = val;
					}
				}
			}
		}
		t
	}

	/// Cells a (genome, neuron) region holds — the readback shape the CPU compares
	/// against. Only FINAL slots carry a real cell.
	// Kept for the same reason as host_lookup_slot: the CPU-side comparison the GPU
	// state-commit port will be verified against. Not dead by mistake.
	#[allow(dead_code)]
	fn entries(&self, gn: usize) -> Vec<(u64, u8)>
	{
		let (o, c) = (self.off[gn] as usize, self.cap[gn] as usize);
		(o..o + c)
			.filter(|&s| self.markers[s] == MARKER_FINAL_U32)
			.map(|s| (self.keys[s], (self.values[s] & 0xFF) as u8))
			.collect()
	}
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TrainParams
{
	num_genomes: u32,
	n_state: u32,
	sbpn: u32,
	obpn: u32,
	num_motors: u32,
	levels: u32,
	bpf: u32,
	window: u32,
	frame_bits: u32,
	sensor_total: u32,
	num_features: u32,
	obs_tilt_p: u32,
	obs_tilt_i: u32,
	obs_peraxis_p: u32,
	obs_peraxis_i: u32,
	obs_peraxis_yaw: u32,
	obs_pwm: u32,
	obs_yaw_err: u32,
	obs_yaw_err_i: u32,
	integral_leak: f32,
	integral_scale: f32,
	dt: f32, // yaw-anchor: gyro-z integration step (train/record recompute yaw_heading)
	decouple_outputs: u32,
	delta_control: u32,
	selective: u32,
	target0: f32,
	target1: f32,
	target2: f32,
	// Action-repeat N (arm R): trainer re-forward decision mask. APPENDED at the
	// END — layout must match the Metal TrainParams struct exactly.
	action_repeat: u32,
	// Memory mode (ABI 12): decode/fire-bit/nudge semantics. APPENDED at END.
	memory_mode: u32,
	// Output decode topology (03/08/2026). APPENDED at END.
	output_decode: u32,
	// L1 d̂ observer (06/08/2026) — APPENDED at END of BOTH TrainParams structs.
	dhat_on: u32,
	dhat_b: [f32; 3],
	dhat_l_gain: f32,
	// ARM D (14/08/2026) — appended at END of BOTH TrainParams structs.
	out_full_window: u32,
	frame_stride: u32,
	// TARGET-LEVELS redundancy (16/08/2026) — appended at END of BOTH structs.
	target_levels: u32,
	// Stale-altitude-features fix (11/09/2026) — appended at END of BOTH structs
	// in lockstep. The replay kernels now carry the vertical/horizontal feature
	// flags and read the per-step observation from the vert_obs/horiz_obs buffers.
	obs_collective_cmd: u32,
	obs_alt_err: u32,
	obs_vz: u32,
	obs_pos_err_xy: u32,
	obs_vel_xy: u32,
	// ABI 32 (obs_att_estimator), appended at END of BOTH structs in lockstep:
	// the replay kernels read the recorded attitude-estimate stream (att_up).
	att_est_on: u32,
	// CTRL-40 (ABI 43), appended at END of BOTH structs in lockstep: the replay
	// re-applies the recorded cascade blocks (cas_rec) and the motor d̂ (dhat_rec,
	// gated by dhat_on above) — see TrainBatch.dhat_rec / cas_rec.
	cas_rate_i: u32,
	cas_dhat: u32,
	// CTRL-48 (ABI 45), appended at END of BOTH structs in lockstep: the residual
	// block, recomputed from the SAME recorded six values (d̂·inv_a + w·(I/L)).
	cas_resid: u32,
	cas_resid_inv_a: [f32; 3],
	cas_resid_w: [f32; 3],
	// CTRL-46 (ABI 46), appended at END of BOTH structs in lockstep: the replay writes
	// the recorded bias prediction (abp_rec) into the sensors' last two slots.
	abp_on: u32,
	// ARM 3 (12/11/2026), appended at END of BOTH structs in lockstep: the yaw-integral leak.
	yaw_integral_leak: f32,
	// L1 of block 10 (ABI 51), appended at END of BOTH structs in lockstep: the
	// tilt-reference, bias-corrected roll/pitch error (TiltRefErr::shape) — recomputed
	// by the replay from horiz_obs / att_up / abp_rec, nothing new recorded.
	tre_on: u32,
	tre_shape: [f32; 4],
	// + 2 (L2y of block 10, ABI 51), appended in lockstep with the shader twin: the yaw
	// error against the trim-shifted target, target2 − κ·cresid_z (YawTrimErr::kappa).
	yte_on: u32,
	yte_kappa: f32,
	// + 1 (L2y' of block 10, ABI 52), appended in lockstep with the shader twin: κ of the
	// proportional-only yaw shift; read only by the FC_YAW_TRIM_P(4) specialization.
	ytp_kappa: f32,
	// + 1 (lever 1, ABI 55), appended in lockstep with the shader twin: the anchored yaw
	// heading follows the student's own Mahony quaternion (score: live; train/record: yh_rec).
	yfe_on: u32,
	// + 2 (ABI 62, CTRL-69), appended in lockstep with the shader twin: rate-I's emitted
	// axes and the rate-error block's (0 = off) — read only by the FC_RATE_LOOP_OBS(5)
	// specialization, which writes the recorded rate-error values into the sensors tail.
	cas_rate_i_mask: u32,
	cas_rerr_mask: u32,
	// the rate-error values' float offset in the cas_rec device buffer (total_steps*6):
	// the train kernel's 31 buffer slots are all taken, so rerr_rec rides cas_rec's tail.
	cas_rerr_off: u32,
	// + 1 (ABI 64, CTRL-80, --obs-yaw-lead), appended in lockstep with the shader twin: τ of
	// the yaw LEAD input; read only by the FC_YAW_LEAD(6) specialization.
	ylead_tau: f32,
	// + 4 (ABI 78, CTRL-101), appended in lockstep with the shader twin, read only by the
	// FC_TRACK(12) specialization: the tracking rows (count, ev on, ar on) and the float offset
	// of the recorded reference stream in the horiz_obs buffer (total_steps × 4 — the train
	// kernel has no free buffer slot, flatten_gated appends the stream there).
	trk_n: u32,
	trk_ev: u32,
	trk_ar: u32,
	trk_ref_off: u32,
	// + 17 (CTRL-131/132, ABI 86), appended in lockstep with the shader twin, read only by the
	// FC_XTAIL(13) specialization: the extra tail rows (tail_extra.rs XtGpu) — count (inside
	// trk_n), the position-error integral (on, leak, 1 − leak), the outer twins (count, sources).
	xt_n: u32,
	xt_posi: u32,
	xt_leak: f32,
	xt_gain: f32,
	xt_twin_n: u32,
	xt_src: [u32; crate::tail_extra::MAX_TWINS],
	// + 1 (CTRL-144 arm B, ABI 88), appended in lockstep with the shader twin, FC_XTAIL(13) only:
	// 1 ⇒ the fz_err row (the law's shape is tre_shape: the student's own tilt law).
	xt_fz: u32,
}

/// ABI 62: the cas_rec device buffer — the six-value record, with the rate-error stream
/// appended when the population carries it (TrainParams.cas_rerr_off = its offset).
fn cas_device_rec<'a>(batch: &TrainBatch<'a>, controllers: &[&WnnController]) -> std::borrow::Cow<'a, [f32]>
{
	if !controllers.first().is_some_and(|c| c.cascade_rate_err_on())
	{
		return std::borrow::Cow::Borrowed(batch.cas_rec);
	}
	let mut v = Vec::with_capacity(batch.cas_rec.len() + batch.rerr_rec.len());
	v.extend_from_slice(batch.cas_rec);
	v.extend_from_slice(batch.rerr_rec);
	std::borrow::Cow::Owned(v)
}

/// Per-genome recorded trajectory batch, flat across genomes (matches the kernel's
/// ep_base/ep_count/step_base/step_count layout). gyros/accels/targets are *3 per
/// step; pid_pwms is *4. All in CPU-collection order (episode 0..E, step 0..T).
pub struct TrainBatch<'a>
{
	pub ep_base: &'a [u32],
	pub ep_count: &'a [u32],
	pub step_base: &'a [u32],
	pub step_count: &'a [u32],
	pub gyros: &'a [f32],
	pub accels: &'a [f32],
	pub targets: &'a [f32],
	pub pid_pwms: &'a [f32],
	// Yaw-anchor: per-episode initial quaternion (w,x,y,z), [num_episodes*4]. The
	// train/record kernels derive init_yaw = yaw_from_quat(init_q[ep]) to seed the
	// yaw heading — they have no q0 otherwise (they replay recorded sensor traces).
	pub init_q: &'a [f32],
	// Stale-altitude-features fix: per-step vertical (*3) and horizontal (*4)
	// observation the student addressed on at rollout (ReplayObs twin).
	pub vert_obs: &'a [f32],
	pub horiz_obs: &'a [f32],
	// obs_pwm replay fix (13/09/2026): per-step pwm FEATURE values (*4,
	// accumulator − anchor) the student's compute_features produced at rollout
	// (ReplayObs.pwm_dev twin). The kernels feed them to derive_features as-is.
	pub pwm_dev: &'a [f32],
	// ABI 32: per-step attitude-estimate "up" (*3) the student's estimator
	// produced at rollout (ReplayObs.att_up twin). Zeros when the estimator is off.
	pub att_up: &'a [f32],
	// CTRL-40 (ABI 43): per-step recorded values of the student's applied-actuator
	// inputs — the motor-level d̂ (*3, ReplayObs.dhat twin; zeros when off) and the
	// CTRL-38 cascade blocks (*6, ReplayObs.cascade twin; zeros when off).
	pub dhat_rec: &'a [f32],
	pub cas_rec: &'a [f32],
	// CTRL-46 (ABI 46): per-step recorded Mahony-bias prediction (*2, ReplayObs.att_bias
	// twin; zeros when obs_att_bias_pred is off).
	pub abp_rec: &'a [f32],
	// ABI 55: per-step recorded Mahony heading (*1, ReplayObs.yaw_heading twin; zeros when
	// obs_yaw_from_att_est is off — never read then).
	pub yh_rec: &'a [f32],
	// ABI 62: per-step recorded rate-error block (*3, ReplayObs.rate_err twin). May be
	// EMPTY when obs_rate_err is off (never read then); exactly total_steps*3 when on.
	pub rerr_rec: &'a [f32],
	pub selective: bool,
	pub target_rpy: [f32; 3],
}

/// Host-side twin of WnnController::replay_obs_guard for the Metal replays: a
/// batch whose observation buffers are not exactly total_steps*3 / *4 long would
/// let the kernel index past its data or replay zeros — the stale-altitude-
/// features bug's GPU costume. Checked before every train/record dispatch.
fn replay_obs_batch_guard(batch: &TrainBatch, site: &str)
{
	let total_steps = batch.gyros.len() / 3;
	assert!(
		// CTRL-101: horiz_obs may carry the recorded reference stream after its own floats
		// (dagger_train::append_ref_stream; trk_ref_off checks it against the population).
		batch.vert_obs.len() == total_steps * 3 && (batch.horiz_obs.len() == total_steps * 4 || batch.horiz_obs.len() == total_steps * 8),
		"{site}: replay observation buffers misaligned (vert {} / horiz {} floats for {} steps) — \
		 the kernel would address on a wrong or zero observation (stale-altitude-features bug)",
		batch.vert_obs.len(),
		batch.horiz_obs.len(),
		total_steps
	);
	assert!(
		batch.pwm_dev.len() == total_steps * 4,
		"{site}: replay pwm-feature buffer misaligned (pwm_dev {} floats for {} steps) — \
		 an obs_pwm student would train on a frozen accumulator (obs_pwm replay bug, 13/09/2026)",
		batch.pwm_dev.len(),
		total_steps
	);
	assert!(
		batch.att_up.len() == total_steps * 3,
		"{site}: replay attitude-estimate buffer misaligned (att_up {} floats for {} steps) — \
		 an obs_att_estimator student would replay a wrong or zero attitude",
		batch.att_up.len(),
		total_steps
	);
	assert!(
		batch.dhat_rec.len() == total_steps * 3 && batch.cas_rec.len() == total_steps * 6,
		"{site}: replay applied-actuator buffers misaligned (dhat_rec {} / cas_rec {} floats for {} steps) — \
		 an obs_dhat / cascade-block student would replay values deploy never produced (CTRL-40)",
		batch.dhat_rec.len(),
		batch.cas_rec.len(),
		total_steps
	);
	assert!(
		batch.abp_rec.len() == total_steps * 2,
		"{site}: replay bias-prediction buffer misaligned (abp_rec {} floats for {} steps) — an \
		 obs_att_bias_pred student would replay values deploy never produced (CTRL-46)",
		batch.abp_rec.len(),
		total_steps
	);
	assert!(
		batch.yh_rec.len() == total_steps,
		"{site}: replay heading buffer misaligned (yh_rec {} floats for {} steps) — an \
		 obs_yaw_from_att_est student would replay a heading deploy never used (ABI 55)",
		batch.yh_rec.len(),
		total_steps
	);
	assert!(
		batch.rerr_rec.is_empty() || batch.rerr_rec.len() == total_steps * 3,
		"{site}: replay rate-error buffer misaligned (rerr_rec {} floats for {} steps) (ABI 62)",
		batch.rerr_rec.len(),
		total_steps
	);
}

/// ABI 62: an obs_rate_err population must carry the recorded stream (an empty
/// rerr_rec is legal only with the block off — the kernel never reads it then).
fn rerr_batch_guard(batch: &TrainBatch, controllers: &[&WnnController], site: &str)
{
	let on = controllers.first().is_some_and(|c| c.cascade_rate_err_on());
	assert!(
		!on || batch.rerr_rec.len() == batch.gyros.len(),
		"{site}: obs_rate_err is on but the replay rate-error stream carries {} floats for {} steps — \
		 the replay has no flown rate loop to rebuild it from (ABI 62)",
		batch.rerr_rec.len(),
		batch.gyros.len() / 3
	);
}

pub struct ControllerTrainer
{
	device: Device,
	queue: CommandQueue,
	// ABI 52: kept for the lazily built FC_YAW_TRIM_P(4) specializations of
	// controller_train / controller_record (L2y'), built on first use.
	// ABI 62: keyed (ytp, rate_loop_obs) — FC_RATE_LOOP_OBS(5) composes with it; the
	// (false, false) key is never built (the default pipelines below are it).
	// ABI 64: keyed (ytp, rate_loop_obs, yaw_lead) — FC_YAW_LEAD(6) composes with both.
	library: ram_core::mtl::Library,
	spec_pipelines: std::cell::RefCell<std::collections::HashMap<(bool, bool, bool, bool, bool), (ComputePipelineState, ComputePipelineState)>>,
	pipeline: ComputePipelineState,              // controller_train
	record_pipeline: ComputePipelineState,       // controller_record (P2a)
	scan_pipeline: ComputePipelineState,         // controller_scan (P2b)
	sep_walk_pipeline: ComputePipelineState,     // controller_sep_walk (P3 Type-1)
	sep_counts_pipeline: ComputePipelineState,   // controller_sep_counts (P3 Type-2)
	sep_bidir_pipeline: ComputePipelineState,    // controller_sep_bidir (P3 Type-2, strict-FP lib)
	plant_table_pipeline: ComputePipelineState,  // controller_plant_table (P4 latch + counter)
	plant_bidir_pipeline: ComputePipelineState,  // controller_plant_bidir (P4 bidir counter)
	mht_populate_pipeline: ComputePipelineState, // controller_mht_populate (P5b)
	mht_probe_pipeline: ComputePipelineState,    // controller_mht_probe (P5b)
	state_commit_pipeline: ComputePipelineState, // controller_state_commit — bptt section (c)
	nudge_dist_pipeline: ComputePipelineState,   // controller_nudge_distance_probe — solver cost twin
	proj_addr_pipeline: ComputePipelineState,    // controller_projected_address_probe — MSB-first twin
	cand_rank_pipeline: ComputePipelineState, // controller_candidate_rank_probe — phase-1 ordering key
}

/// One conflict from the GPU scan (twin of controller_split::Conflict). `out_in`
/// is the COARSE bucket key; `instances` are record indices ASCENDING; `spread`
/// is the per-motor PWM spread.
pub struct ScanConflict
{
	pub out_in: Vec<bool>, // coarse bucket key (compared bit-for-bit in the parity test)
	pub instances: Vec<usize>,
	pub spread: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SepParams
{
	num_conflicts: u32,
	num_bits: u32,
	state_words: u32, // stride into PACKED state_ins
}

// Same layout as the Metal CountParams (P3 Type-2 window-count primitive).
#[repr(C)]
#[derive(Clone, Copy)]
struct CountParams
{
	num_conflicts: u32,
	num_bits: u32,
	state_words: u32, // stride into PACKED state_ins
}

// Same layout as the Metal PlantParams (P4 planting truth-table write).
#[repr(C)]
#[derive(Clone, Copy)]
struct PlantParams
{
	num_records: u32,
	sbpn: u32,
	state_words: u32,
	slot_cap: u32,
	num_rel: u32,
}

// Same layout as the Metal BidirPlantParams (P4 dense bidir table).
#[repr(C)]
#[derive(Clone, Copy)]
struct BidirPlantParams
{
	sbpn: u32,
	on_val: u32,  // planted cell for on(a) — cell_mode::plant_cell(true, mode)
	off_val: u32, // planted cell for !on(a) — cell_mode::plant_cell(false, mode)
}

// Same layout as the Metal MhtParams (P5b resident-cell read path).
#[repr(C)]
#[derive(Clone, Copy)]
struct MhtParams
{
	slot_cap: u32,
	num_cells: u32,
	sorted_count: u32,
	num_q: u32,
}

/// Resident GPU record buffers from record_dispatch (P5a) — the packed out_ins /
/// state_ins / pid_pwm the scan + search consume WITHOUT a host round-trip.
struct RecordBuffers
{
	b_ro: Buffer, // rec_out_ins   [total_steps * out_words]
	b_rs: Buffer, // rec_state_ins [total_steps * state_words]
	b_rp: Buffer, // rec_pwm       [total_steps * 4]
	total_steps: usize,
	out_words: usize,
	state_words: usize,
	out_input_len: usize,
	state_input_len: usize,
	n_state: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScanParams
{
	num_records: u32,
	out_input_len: u32,
	out_words: u32,
	frame_bits: u32,
	bpf: u32,
	num_features: u32,
	k: u32,
	key_words: u32,
	slot_capacity: u32,
}

impl ControllerTrainer
{
	pub fn new() -> Result<Self, String>
	{
		let device = Device::system_default().ok_or("No Metal device found")?;
		let queue = device.new_command_queue();
		let src = concat!(
			include_str!("../core/shaders/common.metal"),
			"\n",
			include_str!("../core/shaders/marker_slots.metal"),
			"\n",
			include_str!("shaders/crazyflow.metal"),
		"\n",
		include_str!("shaders/mlp_head_ext.metal"),
			"\n",
			include_str!("shaders/ordinary_day.metal"),
			"\n",
			include_str!("shaders/controller_rollout.metal"),
		);
		let library = device
			.new_library_with_source(src, &rollout_compile_options())
			.map_err(|e| format!("controller_train shader compile failed: {e}"))?;
		let mk = |name: &str| -> Result<ComputePipelineState, String> {
			// Empty constant set: these kernels don't reference the Phase-1
			// function constants, but specialized creation is harmless and
			// future-proofs against Metal's strict validation.
			let func = library
				.get_function(name, Some(ram_core::mtl::FunctionConstantValues::new()))
				.map_err(|e| format!("kernel {name} not found: {e}"))?;
			device
				.new_compute_pipeline_state_with_function(&func)
				.map_err(|e| format!("{name} pipeline creation failed: {e}"))
		};
		let pipeline = mk("controller_train")?;
		let record_pipeline = mk("controller_record")?;
		let scan_pipeline = mk("controller_scan")?;
		let sep_walk_pipeline = mk("controller_sep_walk")?;
		let sep_counts_pipeline = mk("controller_sep_counts")?;
		let plant_table_pipeline = mk("controller_plant_table")?;
		let plant_bidir_pipeline = mk("controller_plant_bidir")?;
		let mht_populate_pipeline = mk("controller_mht_populate")?;
		let mht_probe_pipeline = mk("controller_mht_probe")?;
		let state_commit_pipeline = mk("controller_state_commit")?;
		let nudge_dist_pipeline = mk("controller_nudge_distance_probe")?;
		let proj_addr_pipeline = mk("controller_projected_address_probe")?;
		let cand_rank_pipeline = mk("controller_candidate_rank_probe")?;

		// The bidir Pearson kernel needs STRICT FP (fast-math OFF → IEEE div/sqrt;
		// contract OFF via the in-file pragma → no FMA fusion) to bit-match Rust's
		// f32 two-pass pearson. Compile it in its OWN library so these flags can't
		// perturb the physics kernels' existing parity.
		let strict_opts = CompileOptions::new();
		strict_opts.set_fast_math_enabled(false);
		let sep_lib = device
			.new_library_with_source(include_str!("shaders/controller_sep.metal"), &strict_opts)
			.map_err(|e| format!("controller_sep.metal compile failed: {e}"))?;
		let sep_func = sep_lib
			.get_function("controller_sep_bidir", None)
			.map_err(|e| format!("kernel controller_sep_bidir not found: {e}"))?;
		let sep_bidir_pipeline = device
			.new_compute_pipeline_state_with_function(&sep_func)
			.map_err(|e| format!("controller_sep_bidir pipeline creation failed: {e}"))?;

		Ok(Self {
			device,
			queue,
			library,
			spec_pipelines: std::cell::RefCell::new(std::collections::HashMap::new()),
			pipeline,
			record_pipeline,
			scan_pipeline,
			sep_walk_pipeline,
			sep_counts_pipeline,
			sep_bidir_pipeline,
			plant_table_pipeline,
			plant_bidir_pipeline,
			mht_populate_pipeline,
			mht_probe_pipeline,
			state_commit_pipeline,
			nudge_dist_pipeline,
			proj_addr_pipeline,
			cand_rank_pipeline,
		})
	}

	/// CTRL-101 (ABI 78): the float offset of the recorded reference stream in a batch's horiz_obs
/// buffer — total_steps × 4 (dagger_train::append_ref_stream) — when the population reads
/// tracking rows; 0 (never read) otherwise. A batch without the stream is refused (the replay
/// would address on a stale reference).
fn trk_ref_off(batch: &TrainBatch, c0: &WnnController) -> Result<u32, String>
{
	let n4 = batch.gyros.len() / 3 * 4;
	if !c0.track_obs().any()
	{
		return Ok(0);
	}
	if batch.horiz_obs.len() != 2 * n4
	{
		return Err(format!(
			"Metal train/record: the population reads tracking rows but the batch carries {} horiz_obs floats, need {} \
			 (horizontal + the recorded reference stream, CTRL-101)",
			batch.horiz_obs.len(),
			2 * n4
		));
	}
	Ok(n4 as u32)
}

/// L2y' (ABI 52) / ABI 62: the (train, record) specialization the population needs —
	/// FC_YAW_TRIM_P(4) and/or FC_RATE_LOOP_OBS(5), each set only when on (uniform across
	/// the population, like every replay option) — else None (the default pipelines).
	fn spec_for(&self, controllers: &[&WnnController]) -> Result<Option<(ComputePipelineState, ComputePipelineState)>, String>
	{
		let Some(c0) = controllers.first()
		else
		{
			return Ok(None);
		};
		let key = (
			c0.yaw_trim_p_kappa().is_some(),
			CascadeGpu::from_controller(c0).rate_loop_obs(),
			c0.yaw_lead_tau().is_some(),
			c0.track_obs().any(), // ABI 78: FC_TRACK(12)
			c0.tail_extra().any(), // ABI 86: FC_XTAIL(13)
		);
		if controllers.iter().any(|c| !c.tail_extra().same_rows(c0.tail_extra()))
		{
			return Err("Metal train/record: the population mixes extra tail rows (obs_pos_err_xy_i / obs_outer_twins / obs_thrust_err)".into());
		}
		if key == (false, false, false, false, false)
		{
			return Ok(None);
		}
		if let Some(p) = self.spec_pipelines.borrow().get(&key)
		{
			return Ok(Some(p.clone()));
		}
		let mk = |name: &str| -> Result<ComputePipelineState, String> {
			let fcv = ram_core::mtl::FunctionConstantValues::new();
			let on = true;
			if key.0
			{
				fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 4);
			}
			if key.1
			{
				fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 5);
			}
			if key.2
			{
				fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 6);
			}
			if key.3
			{
				fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 12);
			}
			if key.4
			{
				fcv.set_constant_value_at_index(&on as *const bool as *const _, MTLDataType::Bool, 13);
			}
			let func = self.library.get_function(name, Some(fcv)).map_err(|e| format!("{name} {key:?} specialization failed: {e}"))?;
			self.device.new_compute_pipeline_state_with_function(&func).map_err(|e| format!("{name} {key:?} pipeline creation failed: {e}"))
		};
		let p = (mk("controller_train")?, mk("controller_record")?);
		self.spec_pipelines.borrow_mut().insert(key, p.clone());
		Ok(Some(p))
	}

	fn buf<T>(&self, data: &[T]) -> Buffer
	{
		let n = data.len().max(1);
		let bytes = (n * mem::size_of::<T>()) as u64;
		if data.is_empty()
		{
			self
				.device
				.new_buffer(bytes, MTLResourceOptions::StorageModeShared)
		}
		else
		{
			self.device.new_buffer_with_data(
				data.as_ptr() as *const _,
				bytes,
				MTLResourceOptions::StorageModeShared,
			)
		}
	}

	/// GPU twin of the bptt walk's section (c): apply `commits` IN ORDER to a resident,
	/// writable STATE table, returning each (genome, neuron) region's resulting cells.
	///
	/// Order is semantic — nudge is a read-modify-write, so the kernel puts exactly ONE
	/// thread on each (genome, neuron) region and that thread replays the list in index
	/// order. Concurrency across regions is free because regions are disjoint.
	pub(crate) fn state_commit(
		&self,
		table: &SlotTable,
		commits: &[StateCommit],
		num_genomes: usize,
		n_state: usize,
		memory_mode: u8,
	) -> Result<Vec<Vec<(u64, u8)>>, String>
	{
		let (cg, cn): (Vec<u32>, Vec<u32>) = commits.iter().map(|c| (c.genome, c.neuron)).unzip();
		let ca: Vec<u64> = commits.iter().map(|c| c.addr).collect();
		let ct: Vec<u8> = commits.iter().map(|c| c.target_true as u8).collect();
		let (b_cg, b_cn, b_ca, b_ct) = (self.buf(&cg), self.buf(&cn), self.buf(&ca), self.buf(&ct));
		let b_mk = self.buf(&table.markers);
		let b_ky = self.buf(&table.keys);
		let b_vl = self.buf(&table.values);
		let (b_off, b_cap) = (self.buf(&table.off), self.buf(&table.cap));
		let writes = vec![0u32; num_genomes];
		let b_w = self.buf(&writes);
		let p = StateCommitParams {
			num_genomes: num_genomes as u32,
			n_state: n_state as u32,
			num_commits: commits.len() as u32,
			memory_mode: memory_mode as u32,
		};
		let b_par = self.device.new_buffer_with_data(
			&p as *const _ as *const _,
			mem::size_of::<StateCommitParams>() as u64,
			MTLResourceOptions::StorageModeShared,
		);

		let cmd = self.queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		enc.set_compute_pipeline_state(&self.state_commit_pipeline);
		let bufs: [&Buffer; 11] = [
			&b_cg, &b_cn, &b_ca, &b_ct, &b_mk, &b_ky, &b_vl, &b_off, &b_cap, &b_par, &b_w,
		];
		for (i, b) in bufs.iter().enumerate()
		{
			enc.set_buffer(i as u64, Some(b), 0);
		}
		let total = num_genomes * n_state;
		let tg = self
			.state_commit_pipeline
			.max_total_threads_per_threadgroup()
			.min(total as u64)
			.max(1);
		enc.dispatch_threads(MTLSize::new(total as u64, 1, 1), MTLSize::new(tg, 1, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();
		if cmd.status() != MTLCommandBufferStatus::Completed
		{
			return Err(format!(
				"controller_state_commit failed: {:?}",
				cmd.status()
			));
		}

		let mk =
			unsafe { std::slice::from_raw_parts(b_mk.contents() as *const u32, table.markers.len()) };
		let ky = unsafe { std::slice::from_raw_parts(b_ky.contents() as *const u64, table.keys.len()) };
		let vl =
			unsafe { std::slice::from_raw_parts(b_vl.contents() as *const u32, table.values.len()) };
		Ok(
			(0..total)
				.map(|gn| {
					let (o, c) = (table.off[gn] as usize, table.cap[gn] as usize);
					let mut e: Vec<(u64, u8)> = (o..o + c)
						.filter(|&s| mk[s] == MARKER_FINAL_U32)
						.map(|s| (ky[s], (vl[s] & 0xFF) as u8))
						.collect();
					e.sort_unstable();
					e
				})
				.collect(),
		)
	}

	/// the GPU twin of each genome's output_memory after split_retrain_output.
	/// Outer index = g*num_out + n.
	pub fn train(
		&self,
		controllers: &[&WnnController],
		batch: &TrainBatch,
	) -> Result<Vec<Vec<(u64, u8)>>, String>
	{
		self.train_impl(controllers, batch, false)
	}

	/// Train output cells on the GPU SEEDED from each controller's CURRENT output
	/// cells. split_retrain_output ACCUMULATES (each round's nudge starts from
	/// read_cell of the existing cell), so rounds 2+ must seed the marker table
	/// with the controller's present cells before nudging. The seed is host-side:
	/// replay the existing cells into the marker buffers with the same slot_hash +
	/// linear probe find_or_claim_slot uses, so the kernel finds each and nudges
	/// from its accumulated value. Returns the same per-(genome,neuron) layout.
	pub fn train_seeded(
		&self,
		controllers: &[&WnnController],
		batch: &TrainBatch,
	) -> Result<Vec<Vec<(u64, u8)>>, String>
	{
		self.train_impl(controllers, batch, true)
	}

	fn train_impl(
		&self,
		controllers: &[&WnnController],
		batch: &TrainBatch,
		seed: bool,
	) -> Result<Vec<Vec<(u64, u8)>>, String>
	{
		let g = controllers.len();
		if g == 0
		{
			return Ok(vec![]);
		}
		let (num_motors, levels, n_state, sbpn, obpn, bpf, window) = controllers[0].gpu_dims();
		let (
			num_features,
			obs_tilt_p,
			obs_tilt_i,
			obs_peraxis_p,
			obs_peraxis_i,
			obs_pwm,
			integral_leak,
			integral_scale,
			decouple_outputs,
			obs_peraxis_yaw,
			obs_yaw_err,
			obs_yaw_err_i,
			ctrl_dt,
		) = controllers[0].obs_params();
		let (delta_control, _dmax, _dleak, _dgamma) = controllers[0].delta_params();
		kernel_feature_dims_ok("controller_train (metal)", num_features, window)?;
		CascadeGpu::from_controller(controllers[0]).refuse_replay("controller_train (metal)")?;
		let num_out = num_motors * levels;
		let frame_bits = num_features * bpf;
		let sensor_total = window * frame_bits;

		// Concatenate frozen state memory + connections (rebased), as in score().
		let mut state_conns: Vec<i32> = Vec::with_capacity(g * n_state * sbpn);
		let mut out_conns: Vec<i32> = Vec::with_capacity(g * num_out * obpn);
		let mut s_keys: Vec<u64> = Vec::new();
		let mut s_vals: Vec<u8> = Vec::new();
		let mut s_off: Vec<u32> = Vec::with_capacity(g * n_state);
		let mut s_cnt: Vec<u32> = Vec::with_capacity(g * n_state);
		for c in controllers
		{
			let (sc, oc, sexp, _oexp) = c.gpu_export();
			state_conns.extend(sc.iter().map(|&x| x as i32));
			out_conns.extend(oc.iter().map(|&x| x as i32));
			let s_base = s_keys.len() as u32;
			s_keys.extend_from_slice(&sexp.keys);
			s_vals.extend_from_slice(&sexp.values);
			for n in 0..n_state
			{
				s_off.push(s_base + sexp.offsets[n]);
				s_cnt.push(sexp.counts[n]);
			}
		}

		// Output marker table: per (genome, neuron) a slot region sized for that
		// genome's step count (≤ one distinct address per step per neuron), 50% load.
		// When seeding (round 2+), the region must ALSO hold the genome's existing
		// output cells, so size it for (seeded + new) with the worst-case neuron.
		let steps_per_genome: Vec<u64> = (0..g)
			.map(|gi| {
				let (e0, ne) = (batch.ep_base[gi] as usize, batch.ep_count[gi] as usize);
				(e0..e0 + ne).map(|ep| batch.step_count[ep] as u64).sum()
			})
			.collect();
		let seed_exports: Option<Vec<_>> = seed.then(|| {
			controllers
				.iter()
				.map(|c| {
					let (_, _, _, oexp) = c.gpu_export();
					oexp
				})
				.collect()
		});
		let table = SlotTable::build(&steps_per_genome, num_out, seed_exports.as_deref());
		let SlotTable {
			off: slot_off,
			cap: slot_cap,
			markers,
			keys,
			values,
		} = table;
		let total_slots = markers.len();

		let p = TrainParams {
			num_genomes: g as u32,
			n_state: n_state as u32,
			sbpn: sbpn as u32,
			obpn: obpn as u32,
			num_motors: num_motors as u32,
			levels: levels as u32,
			bpf: bpf as u32,
			window: window as u32,
			frame_bits: frame_bits as u32,
			sensor_total: sensor_total as u32,
			num_features: num_features as u32,
			obs_tilt_p: obs_tilt_p as u32,
			obs_tilt_i: obs_tilt_i as u32,
			obs_peraxis_p: obs_peraxis_p as u32,
			obs_peraxis_i: obs_peraxis_i as u32,
			obs_peraxis_yaw: obs_peraxis_yaw as u32,
			obs_pwm: obs_pwm as u32,
			obs_yaw_err: obs_yaw_err as u32,
			obs_yaw_err_i: obs_yaw_err_i as u32,
			integral_leak,
			integral_scale,
			dt: ctrl_dt,
			decouple_outputs: decouple_outputs as u32,
			delta_control: if delta_control { 1 } else { 0 },
			selective: if batch.selective { 1 } else { 0 },
			target0: batch.target_rpy[0],
			target1: batch.target_rpy[1],
			target2: batch.target_rpy[2],
			action_repeat: controllers[0].action_repeat_n() as u32,
			memory_mode: controllers[0].memory_mode_u8() as u32,
			output_decode: controllers[0].output_decode_u8() as u32,
			// L1 d̂ — from the controller, same source as the score path.
			dhat_on: if controllers[0].dhat_params().is_some()
			{
				1
			}
			else
			{
				0
			},
			dhat_b: controllers[0].dhat_params().map_or([0.0; 3], |(b, _)| b),
			dhat_l_gain: controllers[0].dhat_params().map_or(0.05, |(_, g)| g),
			out_full_window: if controllers[0].output_full_window_pub()
			{
				1
			}
			else
			{
				0
			},
			frame_stride: controllers[0].frame_stride_pub() as u32,
			target_levels: controllers[0].target_levels_pub() as u32,
			obs_collective_cmd: controllers[0].vert_params().0 as u32,
			obs_alt_err: controllers[0].vert_params().1 as u32,
			obs_vz: controllers[0].vert_params().2 as u32,
			obs_pos_err_xy: controllers[0].horiz_params().0 as u32,
			obs_vel_xy: controllers[0].horiz_params().1 as u32,
			att_est_on: controllers[0].att_estimator_gains().is_some() as u32,
			cas_rate_i: CascadeGpu::from_controller(controllers[0]).rate_i as u32,
			cas_dhat: CascadeGpu::from_controller(controllers[0]).dhat as u32,
			cas_resid: CascadeGpu::from_controller(controllers[0]).resid.is_some() as u32,
			cas_resid_inv_a: CascadeGpu::from_controller(controllers[0]).resid.map_or([0.0; 3], |r| r.inv_a),
			cas_resid_w: CascadeGpu::from_controller(controllers[0]).resid.map_or([0.0; 3], |r| r.w),
			abp_on: controllers[0].att_bias_pred_on() as u32,
			yaw_integral_leak: controllers[0].yaw_integral_leak_value(),
			tre_on: controllers[0].tilt_ref_err_shape().is_some() as u32,
			tre_shape: controllers[0].tilt_ref_err_shape().unwrap_or([0.0; 4]),
			yte_on: controllers[0].yaw_trim_kappa().is_some() as u32,
			yte_kappa: controllers[0].yaw_trim_kappa().unwrap_or(0.0),
			ytp_kappa: controllers[0].yaw_trim_p_kappa().unwrap_or(0.0),
				yfe_on: controllers[0].yaw_from_att_est() as u32,
			cas_rate_i_mask: CascadeGpu::from_controller(controllers[0]).masks().0,
			cas_rerr_mask: CascadeGpu::from_controller(controllers[0]).masks().1,
			cas_rerr_off: batch.cas_rec.len() as u32,
			ylead_tau: controllers[0].yaw_lead_tau().unwrap_or(0.0),
			trk_n: controllers[0].track_obs().count() as u32 + controllers[0].tail_extra().gpu().n,
			trk_ev: controllers[0].track_obs().vel_err() as u32,
			trk_ar: controllers[0].track_obs().acc_ref() as u32,
			trk_ref_off: Self::trk_ref_off(batch, controllers[0])?,
			xt_n: controllers[0].tail_extra().gpu().n,
			xt_posi: controllers[0].tail_extra().gpu().posi,
			xt_leak: controllers[0].tail_extra().gpu().leak,
			xt_gain: controllers[0].tail_extra().gpu().gain,
			xt_twin_n: controllers[0].tail_extra().gpu().twin_n,
			xt_src: controllers[0].tail_extra().gpu().src,
			xt_fz: controllers[0].tail_extra().gpu().fz,
		};

		let b_sc = self.buf(&state_conns);
		let b_oc = self.buf(&out_conns);
		let b_sk = self.buf(&s_keys);
		let b_sv = self.buf(&s_vals);
		let b_so = self.buf(&s_off);
		let b_scn = self.buf(&s_cnt);
		let b_th = self.buf(controllers[0].thresholds_ref());
		let b_epb = self.buf(batch.ep_base);
		let b_epc = self.buf(batch.ep_count);
		let b_stb = self.buf(batch.step_base);
		let b_stc = self.buf(batch.step_count);
		let b_gy = self.buf(batch.gyros);
		let b_ac = self.buf(batch.accels);
		let b_tg = self.buf(batch.targets);
		// ABI 38: the labels as the train kernel's odt_train must see them (CTBR decode-space
		// targets; the motor delta-label scale pre-applied) — WnnController::gpu_train_labels.
		let train_labels = controllers[0].gpu_train_labels(batch.pid_pwms);
		let b_pp = self.buf(&train_labels[..]);
		let b_mk = self.buf(&markers);
		let b_ky = self.buf(&keys);
		let b_vl = self.buf(&values);
		let b_soff = self.buf(&slot_off);
		let b_scap = self.buf(&slot_cap);
		let b_par = self.device.new_buffer_with_data(
			&p as *const _ as *const _,
			mem::size_of::<TrainParams>() as u64,
			MTLResourceOptions::StorageModeShared,
		);
		let writes = vec![0u32; g];
		let b_wr = self.buf(&writes);
		let b_iy = self.buf(batch.init_q); // yaw-anchor: per-episode q0 (buffer 22)
		replay_obs_batch_guard(batch, "controller_train");
		let b_vo = self.buf(batch.vert_obs); // stale-altitude-features fix (buffer 23)
		let b_ho = self.buf(batch.horiz_obs); // (buffer 24)
		let b_pa = self.buf(batch.pwm_dev); // obs_pwm replay fix (buffer 25)
		let b_au = self.buf(batch.att_up); // ABI 32 attitude estimate (buffer 26)
		let b_dr = self.buf(batch.dhat_rec); // CTRL-40 motor d̂ (buffer 27)
		rerr_batch_guard(batch, controllers, "controller_train");
		let b_cr = self.buf(&cas_device_rec(batch, controllers)); // CTRL-40 cascade blocks (+ ABI 62 rate error) (buffer 28)
		let b_ab = self.buf(batch.abp_rec); // CTRL-46 bias prediction (buffer 29)
		let b_yh = self.buf(batch.yh_rec); // ABI 55 Mahony heading (buffer 30)

		let cmd = self.queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		let ytp = self.spec_for(controllers)?;
		enc.set_compute_pipeline_state(ytp.as_ref().map_or(&self.pipeline, |p| &p.0));
		let bufs: [&Buffer; 31] = [
			&b_sc, &b_oc, &b_sk, &b_sv, &b_so, &b_scn, &b_th, &b_epb, &b_epc, &b_stb, &b_stc, &b_gy,
			&b_ac, &b_tg, &b_pp, &b_mk, &b_ky, &b_vl, &b_soff, &b_scap, &b_par, &b_wr, &b_iy, &b_vo,
			&b_ho, &b_pa, &b_au, &b_dr, &b_cr, &b_ab, &b_yh,
		];
		for (i, b) in bufs.iter().enumerate()
		{
			enc.set_buffer(i as u64, Some(b), 0);
		}
		let tw = self
			.pipeline
			.max_total_threads_per_threadgroup()
			.min(g as u64)
			.max(1);
		enc.dispatch_threads(MTLSize::new(g as u64, 1, 1), MTLSize::new(tw, 1, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();

		// Read back the marker table → sorted (addr, cell) per (genome, neuron).
		let mk = unsafe { std::slice::from_raw_parts(b_mk.contents() as *const u32, total_slots) };
		let ky = unsafe { std::slice::from_raw_parts(b_ky.contents() as *const u64, total_slots) };
		let vl = unsafe { std::slice::from_raw_parts(b_vl.contents() as *const u32, total_slots) };
		let mut out: Vec<Vec<(u64, u8)>> = Vec::with_capacity(g * num_out);
		for gn in 0..g * num_out
		{
			let off = slot_off[gn] as usize;
			let cap = slot_cap[gn] as usize;
			let mut entries: Vec<(u64, u8)> = Vec::new();
			for s in off..off + cap
			{
				if mk[s] == MARKER_FINAL_U32
				{
					entries.push((ky[s], (vl[s] & 0xFF) as u8));
				}
			}
			entries.sort_by_key(|&(k, _)| k);
			out.push(entries);
		}
		Ok(out)
	}

	/// P2/P5a: GPU split_record dispatch — forward-rolls the batch and emits the
	/// packed records to GPU buffers, returning them RESIDENT (no readback). The
	/// public `record()` reads them back; `record_and_scan()` (P5a) feeds them
	/// straight to the scan kernel.
	fn record_dispatch(
		&self,
		controllers: &[&WnnController],
		batch: &TrainBatch,
	) -> Result<RecordBuffers, String>
	{
		let g = controllers.len();
		let (num_motors, levels, n_state, sbpn, obpn, bpf, window) = controllers[0].gpu_dims();
		let (
			num_features,
			obs_tilt_p,
			obs_tilt_i,
			obs_peraxis_p,
			obs_peraxis_i,
			obs_pwm,
			integral_leak,
			integral_scale,
			decouple_outputs,
			obs_peraxis_yaw,
			obs_yaw_err,
			obs_yaw_err_i,
			ctrl_dt,
		) = controllers[0].obs_params();
		let (delta_control, _dmax, _dleak, _dgamma) = controllers[0].delta_params();
		let _ = (num_motors, levels, obpn);
		kernel_feature_dims_ok("controller_record (metal)", num_features, window)?;
		CascadeGpu::from_controller(controllers[0]).refuse_replay("controller_record (metal)")?;
		let frame_bits = num_features * bpf;
		let sensor_total = window * frame_bits;
		let out_input_len = frame_bits + n_state;
		let state_input_len = sensor_total + n_state;
		let out_words = (out_input_len + 31) / 32;
		let state_words = (state_input_len + 31) / 32;
		// Action-repeat: records exist only at DECISION steps → the record layout
		// is decision-space. rec_base[ep] = first record index per episode (prefix
		// sums of ceil(T/N)); the kernel writes rec = rec_base[ep] + decision_idx.
		// N=1 ⇒ rec_base == step_base and total_records == total_steps (identical).
		let action_repeat = controllers[0].action_repeat_n().max(1);
		let mut rec_base: Vec<u32> = Vec::with_capacity(batch.step_count.len());
		let mut total_records: usize = 0;
		for &s in batch.step_count.iter()
		{
			rec_base.push(total_records as u32);
			total_records += (s as usize).div_ceil(action_repeat);
		}

		// Frozen state memory + connections (rebased), as in train().
		let mut state_conns: Vec<i32> = Vec::new();
		let mut s_keys: Vec<u64> = Vec::new();
		let mut s_vals: Vec<u8> = Vec::new();
		let mut s_off: Vec<u32> = Vec::new();
		let mut s_cnt: Vec<u32> = Vec::new();
		for c in controllers
		{
			let (sc, _oc, sexp, _oexp) = c.gpu_export();
			state_conns.extend(sc.iter().map(|&x| x as i32));
			let s_base = s_keys.len() as u32;
			s_keys.extend_from_slice(&sexp.keys);
			s_vals.extend_from_slice(&sexp.values);
			for n in 0..n_state
			{
				s_off.push(s_base + sexp.offsets[n]);
				s_cnt.push(sexp.counts[n]);
			}
		}

		let p = TrainParams {
			num_genomes: g as u32,
			n_state: n_state as u32,
			sbpn: sbpn as u32,
			obpn: obpn as u32,
			num_motors: num_motors as u32,
			levels: levels as u32,
			bpf: bpf as u32,
			window: window as u32,
			frame_bits: frame_bits as u32,
			sensor_total: sensor_total as u32,
			num_features: num_features as u32,
			obs_tilt_p: obs_tilt_p as u32,
			obs_tilt_i: obs_tilt_i as u32,
			obs_peraxis_p: obs_peraxis_p as u32,
			obs_peraxis_i: obs_peraxis_i as u32,
			obs_peraxis_yaw: obs_peraxis_yaw as u32,
			obs_pwm: obs_pwm as u32,
			obs_yaw_err: obs_yaw_err as u32,
			obs_yaw_err_i: obs_yaw_err_i as u32,
			integral_leak,
			integral_scale,
			dt: ctrl_dt,
			decouple_outputs: decouple_outputs as u32,
			delta_control: if delta_control { 1 } else { 0 },
			selective: 0,
			target0: batch.target_rpy[0],
			target1: batch.target_rpy[1],
			target2: batch.target_rpy[2],
			action_repeat: action_repeat as u32,
			memory_mode: controllers[0].memory_mode_u8() as u32,
			output_decode: controllers[0].output_decode_u8() as u32,
			// L1 d̂ — from the controller, same source as the score path.
			dhat_on: if controllers[0].dhat_params().is_some()
			{
				1
			}
			else
			{
				0
			},
			dhat_b: controllers[0].dhat_params().map_or([0.0; 3], |(b, _)| b),
			dhat_l_gain: controllers[0].dhat_params().map_or(0.05, |(_, g)| g),
			out_full_window: if controllers[0].output_full_window_pub()
			{
				1
			}
			else
			{
				0
			},
			frame_stride: controllers[0].frame_stride_pub() as u32,
			target_levels: controllers[0].target_levels_pub() as u32,
			obs_collective_cmd: controllers[0].vert_params().0 as u32,
			obs_alt_err: controllers[0].vert_params().1 as u32,
			obs_vz: controllers[0].vert_params().2 as u32,
			obs_pos_err_xy: controllers[0].horiz_params().0 as u32,
			obs_vel_xy: controllers[0].horiz_params().1 as u32,
			att_est_on: controllers[0].att_estimator_gains().is_some() as u32,
			cas_rate_i: CascadeGpu::from_controller(controllers[0]).rate_i as u32,
			cas_dhat: CascadeGpu::from_controller(controllers[0]).dhat as u32,
			cas_resid: CascadeGpu::from_controller(controllers[0]).resid.is_some() as u32,
			cas_resid_inv_a: CascadeGpu::from_controller(controllers[0]).resid.map_or([0.0; 3], |r| r.inv_a),
			cas_resid_w: CascadeGpu::from_controller(controllers[0]).resid.map_or([0.0; 3], |r| r.w),
			abp_on: controllers[0].att_bias_pred_on() as u32,
			yaw_integral_leak: controllers[0].yaw_integral_leak_value(),
			tre_on: controllers[0].tilt_ref_err_shape().is_some() as u32,
			tre_shape: controllers[0].tilt_ref_err_shape().unwrap_or([0.0; 4]),
			yte_on: controllers[0].yaw_trim_kappa().is_some() as u32,
			yte_kappa: controllers[0].yaw_trim_kappa().unwrap_or(0.0),
			ytp_kappa: controllers[0].yaw_trim_p_kappa().unwrap_or(0.0),
				yfe_on: controllers[0].yaw_from_att_est() as u32,
			cas_rate_i_mask: CascadeGpu::from_controller(controllers[0]).masks().0,
			cas_rerr_mask: CascadeGpu::from_controller(controllers[0]).masks().1,
			cas_rerr_off: batch.cas_rec.len() as u32,
			ylead_tau: controllers[0].yaw_lead_tau().unwrap_or(0.0),
			trk_n: controllers[0].track_obs().count() as u32 + controllers[0].tail_extra().gpu().n,
			trk_ev: controllers[0].track_obs().vel_err() as u32,
			trk_ar: controllers[0].track_obs().acc_ref() as u32,
			trk_ref_off: Self::trk_ref_off(batch, controllers[0])?,
			xt_n: controllers[0].tail_extra().gpu().n,
			xt_posi: controllers[0].tail_extra().gpu().posi,
			xt_leak: controllers[0].tail_extra().gpu().leak,
			xt_gain: controllers[0].tail_extra().gpu().gain,
			xt_twin_n: controllers[0].tail_extra().gpu().twin_n,
			xt_src: controllers[0].tail_extra().gpu().src,
			xt_fz: controllers[0].tail_extra().gpu().fz,
		};

		let rec_out = vec![0u32; total_records * out_words];
		let rec_state = vec![0u32; total_records * state_words];
		let rec_pwm = vec![0f32; total_records * 4];

		let b_sc = self.buf(&state_conns);
		let b_sk = self.buf(&s_keys);
		let b_sv = self.buf(&s_vals);
		let b_so = self.buf(&s_off);
		let b_scn = self.buf(&s_cnt);
		let b_th = self.buf(controllers[0].thresholds_ref());
		let b_epb = self.buf(batch.ep_base);
		let b_epc = self.buf(batch.ep_count);
		let b_stb = self.buf(batch.step_base);
		let b_stc = self.buf(batch.step_count);
		let b_gy = self.buf(batch.gyros);
		let b_ac = self.buf(batch.accels);
		let b_tg = self.buf(batch.targets);
		// ABI 38: the scan label (CTBR decode space) — WnnController::gpu_record_labels,
		// the GPU twin of split_record's split_scan_label.
		let scan_labels = controllers[0].gpu_record_labels(batch.pid_pwms);
		let b_pp = self.buf(&scan_labels[..]);
		let b_ro = self.buf(&rec_out);
		let b_rs = self.buf(&rec_state);
		let b_rp = self.buf(&rec_pwm);
		let b_par = self.device.new_buffer_with_data(
			&p as *const _ as *const _,
			mem::size_of::<TrainParams>() as u64,
			MTLResourceOptions::StorageModeShared,
		);
		let b_iy = self.buf(batch.init_q); // yaw-anchor: per-episode q0 (buffer 18)
		let b_rb = self.buf(&rec_base); // action-repeat: per-episode record base (buffer 19)
		replay_obs_batch_guard(batch, "controller_record");
		let b_vo = self.buf(batch.vert_obs); // stale-altitude-features fix (buffer 20)
		let b_ho = self.buf(batch.horiz_obs); // (buffer 21)
		let b_pa = self.buf(batch.pwm_dev); // obs_pwm replay fix (buffer 22)
		let b_au = self.buf(batch.att_up); // ABI 32 attitude estimate (buffer 23)
		let b_dr = self.buf(batch.dhat_rec); // CTRL-40 motor d̂ (buffer 24)
		rerr_batch_guard(batch, controllers, "controller_record");
		let b_cr = self.buf(&cas_device_rec(batch, controllers)); // CTRL-40 cascade blocks (+ ABI 62 rate error) (buffer 25)
		let b_ab = self.buf(batch.abp_rec); // CTRL-46 bias prediction (buffer 26)
		let b_yh = self.buf(batch.yh_rec); // ABI 55 Mahony heading (buffer 27)

		let cmd = self.queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		let ytp = self.spec_for(controllers)?;
		enc.set_compute_pipeline_state(ytp.as_ref().map_or(&self.record_pipeline, |p| &p.1));
		let bufs: [&Buffer; 28] = [
			&b_sc, &b_sk, &b_sv, &b_so, &b_scn, &b_th, &b_epb, &b_epc, &b_stb, &b_stc, &b_gy, &b_ac,
			&b_tg, &b_pp, &b_ro, &b_rs, &b_rp, &b_par, &b_iy, &b_rb, &b_vo, &b_ho, &b_pa, &b_au, &b_dr, &b_cr, &b_ab, &b_yh,
		];
		for (i, b) in bufs.iter().enumerate()
		{
			enc.set_buffer(i as u64, Some(b), 0);
		}
		let max_ep = batch.ep_count.iter().copied().max().unwrap_or(0) as u64;
		let tw = 8u64.min(g as u64).max(1);
		let th = 8u64.min(max_ep).max(1);
		enc.dispatch_threads(MTLSize::new(g as u64, max_ep, 1), MTLSize::new(tw, th, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();

		Ok(RecordBuffers {
			// total_steps is the RECORD count (decision-space; == physical steps at N=1).
			b_ro,
			b_rs,
			b_rp,
			total_steps: total_records,
			out_words,
			state_words,
			out_input_len,
			state_input_len,
			n_state,
		})
	}

	/// P2: GPU split_record. Returns, per global step (in step_base order), the
	/// (out_ins, state_ins, pid_pwm) record the conflict scan + separator consume.
	pub fn record(
		&self,
		controllers: &[&WnnController],
		batch: &TrainBatch,
	) -> Result<Vec<(Vec<bool>, Vec<bool>, [f32; 4])>, String>
	{
		if controllers.is_empty()
		{
			return Ok(vec![]);
		}
		let rb = self.record_dispatch(controllers, batch)?;
		let ro = unsafe {
			std::slice::from_raw_parts(
				rb.b_ro.contents() as *const u32,
				rb.total_steps * rb.out_words,
			)
		};
		let rs = unsafe {
			std::slice::from_raw_parts(
				rb.b_rs.contents() as *const u32,
				rb.total_steps * rb.state_words,
			)
		};
		let rp =
			unsafe { std::slice::from_raw_parts(rb.b_rp.contents() as *const f32, rb.total_steps * 4) };
		let unpack = |buf: &[u32], base_w: usize, len: usize| -> Vec<bool> {
			(0..len)
				.map(|pos| (buf[base_w + (pos >> 5)] >> (pos & 31)) & 1 != 0)
				.collect()
		};
		let mut out = Vec::with_capacity(rb.total_steps);
		for r in 0..rb.total_steps
		{
			out.push((
				unpack(ro, r * rb.out_words, rb.out_input_len),
				unpack(rs, r * rb.state_words, rb.state_input_len),
				[rp[r * 4], rp[r * 4 + 1], rp[r * 4 + 2], rp[r * 4 + 3]],
			));
		}
		Ok(out)
	}

	/// P2b: GPU scan_conflicts_coarse. The GPU computes each record's COARSE
	/// `coarse_key` and hash-claims a bucket slot for it (controller_scan kernel);
	/// the host then groups records by slot (ascending index = bit-exact instance
	/// order), computes PWM spread, filters >tau, and runs the adaptive-k loop —
	/// the bit-exact twin of controller_split::scan_conflicts_coarse. Returns
	/// (conflicts sorted by descending spread, chosen_k). `out_ins` are the
	/// per-record output-layer input vectors (length frame_bits + n_state).
	#[allow(clippy::too_many_arguments)]
	/// P2b/P5a core: scan a packed records buffer (`b_recs`, [num_records*out_words])
	/// for conflicts. Same as scan() but operates on a buffer that may be RESIDENT
	/// (from record_dispatch) — no host out_ins required. `out_ins` is Some only to
	/// reconstruct the diagnostic coarse key (Conflict.out_in); None leaves it empty
	/// (the resident chain — downstream resolve uses only instances).
	#[allow(clippy::too_many_arguments)]
	fn scan_buffer(
		&self,
		b_recs: &Buffer,
		num_records: usize,
		out_input_len: usize,
		out_words: usize,
		n_state: usize,
		pwms: &[[f32; 4]],
		tau: f32,
		bpf: usize,
		num_features: usize,
		frame_bits: usize,
		target_min: usize,
		out_ins: Option<&[Vec<bool>]>,
	) -> Result<(Vec<ScanConflict>, usize), String>
	{
		let n = num_records;
		// Adaptive coarseness: largest k whose conflict count reaches target_min.
		for k in (1..=bpf).rev()
		{
			let key_bits = num_features * k + n_state;
			let key_words = key_bits.div_ceil(64).max(1);
			let cap = (n.saturating_mul(2)).max(16).next_power_of_two();

			let markers = vec![0u32; cap]; // MARKER_EMPTY
			let keys = vec![0u64; cap * key_words];
			let slot_of = vec![0u32; n];
			let b_mk = self.buf(&markers);
			let b_ky = self.buf(&keys);
			let b_so = self.buf(&slot_of);
			let p = ScanParams {
				num_records: n as u32,
				out_input_len: out_input_len as u32,
				out_words: out_words as u32,
				frame_bits: frame_bits as u32,
				bpf: bpf as u32,
				num_features: num_features as u32,
				k: k as u32,
				key_words: key_words as u32,
				slot_capacity: cap as u32,
			};
			let b_par = self.device.new_buffer_with_data(
				&p as *const _ as *const _,
				mem::size_of::<ScanParams>() as u64,
				MTLResourceOptions::StorageModeShared,
			);

			let cmd = self.queue.new_command_buffer();
			let enc = cmd.new_compute_command_encoder();
			enc.set_compute_pipeline_state(&self.scan_pipeline);
			let bufs: [&Buffer; 5] = [b_recs, &b_mk, &b_ky, &b_so, &b_par];
			for (i, b) in bufs.iter().enumerate()
			{
				enc.set_buffer(i as u64, Some(b), 0);
			}
			let tw = self
				.scan_pipeline
				.max_total_threads_per_threadgroup()
				.min(n as u64)
				.max(1);
			enc.dispatch_threads(MTLSize::new(n as u64, 1, 1), MTLSize::new(tw, 1, 1));
			enc.end_encoding();
			cmd.commit();
			cmd.wait_until_completed();

			let so = unsafe { std::slice::from_raw_parts(b_so.contents() as *const u32, n) };
			if so.iter().any(|&s| s == 0xFFFF_FFFF)
			{
				return Err(format!(
					"controller_scan: hash table full at k={k} (cap={cap})"
				));
			}

			// Group by slot — ascending i preserves CPU insertion order within a
			// bucket; slot↔distinct-key is a bijection (full-key compare), so this
			// reproduces the CPU HashMap<coarse_key> grouping exactly.
			let mut buckets: std::collections::HashMap<u32, Vec<usize>> =
				std::collections::HashMap::new();
			for (i, &s) in so.iter().enumerate()
			{
				buckets.entry(s).or_default().push(i);
			}
			let mut conflicts: Vec<ScanConflict> = buckets
				.into_iter()
				.filter(|(_, idxs)| idxs.len() >= 2)
				.filter_map(|(_, idxs)| {
					let spread = crate::controller_split::pwm_spread(&idxs, pwms);
					(spread > tau).then(|| ScanConflict {
						out_in: out_ins.map_or_else(Vec::new, |oi| {
							crate::controller_split::coarse_key(&oi[idxs[0]], k, bpf, num_features, frame_bits)
						}),
						instances: idxs,
						spread,
					})
				})
				.collect();
			conflicts.sort_by(|a, b| {
				b.spread
					.partial_cmp(&a.spread)
					.unwrap_or(std::cmp::Ordering::Equal)
			});
			if conflicts.len() >= target_min || k == 1
			{
				return Ok((conflicts, k));
			}
		}
		Ok((Vec::new(), 1))
	}

	/// P2b: GPU scan_conflicts_coarse. The GPU computes each record's COARSE
	/// `coarse_key` and hash-claims a bucket slot for it (controller_scan kernel);
	/// the host then groups records by slot (ascending index = bit-exact instance
	/// order), computes PWM spread, filters >tau, and runs the adaptive-k loop —
	/// the bit-exact twin of controller_split::scan_conflicts_coarse. `out_ins` are
	/// the per-record output-layer input vectors (length frame_bits + n_state).
	#[allow(clippy::too_many_arguments)]
	pub fn scan(
		&self,
		out_ins: &[Vec<bool>],
		pwms: &[[f32; 4]],
		tau: f32,
		bpf: usize,
		num_features: usize,
		frame_bits: usize,
		target_min: usize,
	) -> Result<(Vec<ScanConflict>, usize), String>
	{
		let n = out_ins.len();
		if bpf == 0 || n == 0
		{
			return Ok((Vec::new(), bpf));
		}
		let out_input_len = out_ins[0].len();
		let n_state = out_input_len - frame_bits;
		let out_words = (out_input_len + 31) / 32;
		// Pack out_ins → words (matches the controller_record packing convention).
		let mut packed = vec![0u32; n * out_words];
		for (i, oi) in out_ins.iter().enumerate()
		{
			let base = i * out_words;
			for (pos, &b) in oi.iter().enumerate()
			{
				if b
				{
					packed[base + (pos >> 5)] |= 1u32 << (pos & 31);
				}
			}
		}
		let b_recs = self.buf(&packed);
		self.scan_buffer(
			&b_recs,
			n,
			out_input_len,
			out_words,
			n_state,
			pwms,
			tau,
			bpf,
			num_features,
			frame_bits,
			target_min,
			Some(out_ins),
		)
	}

	/// P5a: resident record→scan chain. Forward-rolls the batch (record_dispatch),
	/// keeps the packed out_ins buffer RESIDENT on the GPU, reads back only the small
	/// pid_pwm (needed host-side for spread), and feeds the resident buffer straight
	/// to the scan kernel — NO out_ins/state_ins round-trip. Returns the conflicts
	/// (instances + spread; out_in left empty — diagnostic only) + chosen_k. Single
	/// controller (the per-genome live call). Bit-exact composition of P2a+P2b.
	#[allow(clippy::too_many_arguments)]
	pub fn record_and_scan(
		&self,
		controller: &WnnController,
		batch: &TrainBatch,
		tau: f32,
		bpf: usize,
		num_features: usize,
		frame_bits: usize,
		target_min: usize,
	) -> Result<(Vec<ScanConflict>, usize), String>
	{
		let rb = self.record_dispatch(&[controller], batch)?;
		if rb.total_steps == 0
		{
			return Ok((Vec::new(), bpf));
		}
		// Only the pwm reads back (small); out_ins stays resident in rb.b_ro.
		let rp =
			unsafe { std::slice::from_raw_parts(rb.b_rp.contents() as *const f32, rb.total_steps * 4) };
		let pwms: Vec<[f32; 4]> = (0..rb.total_steps)
			.map(|r| [rp[r * 4], rp[r * 4 + 1], rp[r * 4 + 2], rp[r * 4 + 3]])
			.collect();
		self.scan_buffer(
			&rb.b_ro,
			rb.total_steps,
			rb.out_input_len,
			rb.out_words,
			rb.n_state,
			&pwms,
			tau,
			bpf,
			num_features,
			frame_bits,
			target_min,
			None,
		)
	}

	/// P3 (Type-1): GPU discriminative_walk, batched over conflicts. For each
	/// conflict the GPU scores every (candidate bit, lag) over the HIGH/LOW-labelled
	/// instances; the host reduces over bits in candidate order with the CPU's
	/// `gain>best || (gain==best && lag<best.lag)` rule → the exact global Separator
	/// (or None). `conflicts`/`labels` are per-conflict (instances already sampled,
	/// labels from label_high_low); `max_lags` is per-conflict. Bit-exact twin of
	/// controller_split::discriminative_walk.
	#[allow(clippy::too_many_arguments)]
	pub fn sep_walk(
		&self,
		conflicts: &[Vec<usize>],
		labels: &[Vec<bool>],
		ep_of: &[usize],
		step_of: &[usize],
		ep_start: &[usize],
		state_ins_flat: &[u32],
		sil: usize,
		candidate_bits: &[usize],
		max_lags: &[usize],
	) -> Result<Vec<Option<crate::controller_split::Separator>>, String>
	{
		// Pack host state_ins → resident word layout, then run the buffer core.
		let state_words = (sil + 31) / 32;
		let state_packed = state_ins_flat; // already in kernel word layout
		let b_state = self.buf(&state_packed);
		self.sep_walk_buffer(
			&b_state,
			state_words,
			conflicts,
			labels,
			ep_of,
			step_of,
			ep_start,
			candidate_bits,
			max_lags,
		)
	}

	/// P5a.2: sep_walk core operating on a PACKED state buffer that may be RESIDENT
	/// (record's b_rs) — no host state_ins round-trip. `b_state` is
	/// [num_records*state_words] packed; everything else as sep_walk.
	#[allow(clippy::too_many_arguments)]
	pub fn sep_walk_buffer(
		&self,
		b_state: &Buffer,
		state_words: usize,
		conflicts: &[Vec<usize>],
		labels: &[Vec<bool>],
		ep_of: &[usize],
		step_of: &[usize],
		ep_start: &[usize],
		candidate_bits: &[usize],
		max_lags: &[usize],
	) -> Result<Vec<Option<crate::controller_split::Separator>>, String>
	{
		let c = conflicts.len();
		let b = candidate_bits.len();
		if c == 0 || b == 0
		{
			return Ok((0..c).map(|_| None).collect());
		}

		// Flatten per-conflict instances + labels (aligned).
		let mut conf_inst_base = Vec::with_capacity(c);
		let mut conf_inst_count = Vec::with_capacity(c);
		let mut conf_inst: Vec<u32> = Vec::new();
		let mut labels_flat: Vec<u8> = Vec::new();
		for (insts, labs) in conflicts.iter().zip(labels.iter())
		{
			conf_inst_base.push(conf_inst.len() as u32);
			conf_inst_count.push(insts.len() as u32);
			conf_inst.extend(insts.iter().map(|&x| x as u32));
			labels_flat.extend(labs.iter().map(|&x| x as u8));
		}
		let ep_of_u: Vec<u32> = ep_of.iter().map(|&x| x as u32).collect();
		let step_of_u: Vec<u32> = step_of.iter().map(|&x| x as u32).collect();
		let ep_start_u: Vec<u32> = ep_start.iter().map(|&x| x as u32).collect();
		let cb_u: Vec<u32> = candidate_bits.iter().map(|&x| x as u32).collect();
		let maxlag_u: Vec<u32> = max_lags.iter().map(|&x| x as u32).collect();

		let out_correct = vec![0xFFFF_FFFFu32; c * b];
		let out_lag = vec![0u32; c * b];
		let out_high = vec![0u32; c * b];

		let b_base = self.buf(&conf_inst_base);
		let b_cnt = self.buf(&conf_inst_count);
		let b_inst = self.buf(&conf_inst);
		let b_lab = self.buf(&labels_flat);
		let b_epof = self.buf(&ep_of_u);
		let b_stof = self.buf(&step_of_u);
		let b_epst = self.buf(&ep_start_u);
		let b_st = b_state;
		let b_cb = self.buf(&cb_u);
		let b_ml = self.buf(&maxlag_u);
		let b_og = self.buf(&out_correct);
		let b_ol = self.buf(&out_lag);
		let b_oh = self.buf(&out_high);
		let p = SepParams {
			num_conflicts: c as u32,
			num_bits: b as u32,
			state_words: state_words as u32,
		};
		let b_par = self.device.new_buffer_with_data(
			&p as *const _ as *const _,
			mem::size_of::<SepParams>() as u64,
			MTLResourceOptions::StorageModeShared,
		);

		let cmd = self.queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		enc.set_compute_pipeline_state(&self.sep_walk_pipeline);
		let bufs: [&Buffer; 14] = [
			&b_base, &b_cnt, &b_inst, &b_lab, &b_epof, &b_stof, &b_epst, b_st, &b_cb, &b_ml, &b_og,
			&b_ol, &b_oh, &b_par,
		];
		for (i, bf) in bufs.iter().enumerate()
		{
			enc.set_buffer(i as u64, Some(bf), 0);
		}
		let tw = 8u64.min(c as u64).max(1);
		let th = 8u64.min(b as u64).max(1);
		enc.dispatch_threads(MTLSize::new(c as u64, b as u64, 1), MTLSize::new(tw, th, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();

		let oc = unsafe { std::slice::from_raw_parts(b_og.contents() as *const u32, c * b) };
		let ol = unsafe { std::slice::from_raw_parts(b_ol.contents() as *const u32, c * b) };
		let oh = unsafe { std::slice::from_raw_parts(b_oh.contents() as *const u32, c * b) };

		// Compute gain on the host (exact CPU separation_score) and reduce over bits
		// in candidate order — reproduces the CPU global winner bit-for-bit.
		let mut out: Vec<Option<crate::controller_split::Separator>> = Vec::with_capacity(c);
		for ci in 0..c
		{
			let n = conf_inst_count[ci] as f32;
			let mut best: Option<crate::controller_split::Separator> = None;
			for bi in 0..b
			{
				let correct = oc[ci * b + bi];
				if correct == 0xFFFF_FFFF
				{
					continue;
				} // no valid lag
				let purity = correct as f32 / n;
				let g = (2.0 * (purity - 0.5)).clamp(0.0, 1.0);
				if g <= 0.0
				{
					continue;
				} // CPU `gain > 0.0` guard
				let lag = ol[ci * b + bi] as usize;
				let high_on = oh[ci * b + bi] != 0;
				let better = match &best
				{
					None => true,
					Some(s) => g > s.gain || (g == s.gain && lag < s.lag),
				};
				if better
				{
					best = Some(crate::controller_split::Separator {
						bit: candidate_bits[bi],
						lag,
						gain: g,
						high_on,
					});
				}
			}
			out.push(best);
		}
		Ok(out)
	}

	/// P3 (Type-2): GPU window-counts + host pearson for both the increment
	/// (detect_accumulator) and bidirectional (detect_accumulator_bidir) searches.
	/// The GPU computes per-(conflict, bit) per-instance window counts (integer,
	/// exact); the host runs the EXACT CPU pearson + argmax on them, so the
	/// correlation path is bit-exact (no Metal fast-math div/sqrt). `scalars` is the
	/// per-conflict disagreeing-motor PWM per instance (host best_m). Returns, per
	/// conflict, (best Accumulator, best BidirAccumulator) — the latter None unless
	/// `do_bidir`. Bit-exact twin of detect_accumulator / detect_accumulator_bidir.
	#[allow(clippy::too_many_arguments)]
	pub fn accumulator_search(
		&self,
		conflicts: &[Vec<usize>],
		scalars: &[Vec<f32>],
		ep_of: &[usize],
		step_of: &[usize],
		ep_start: &[usize],
		state_ins_flat: &[u32],
		sil: usize,
		candidate_bits: &[usize],
		max_lags: &[usize],
		do_bidir: bool,
	) -> Result<
		Vec<(
			Option<crate::controller_split::Accumulator>,
			Option<crate::controller_split::BidirAccumulator>,
		)>,
		String,
	>
	{
		// Pack host state_ins → resident word layout, then run the buffer core.
		let state_words = (sil + 31) / 32;
		let state_packed = state_ins_flat; // already in kernel word layout
		let b_state = self.buf(&state_packed);
		self.accumulator_search_buffer(
			&b_state,
			state_words,
			conflicts,
			scalars,
			ep_of,
			step_of,
			ep_start,
			candidate_bits,
			max_lags,
			do_bidir,
		)
	}

	/// P5a.2: accumulator_search core on a PACKED state buffer that may be RESIDENT
	/// (record's b_rs) — no host state_ins round-trip.
	#[allow(clippy::too_many_arguments)]
	pub fn accumulator_search_buffer(
		&self,
		b_state: &Buffer,
		state_words: usize,
		conflicts: &[Vec<usize>],
		scalars: &[Vec<f32>],
		ep_of: &[usize],
		step_of: &[usize],
		ep_start: &[usize],
		candidate_bits: &[usize],
		max_lags: &[usize],
		do_bidir: bool,
	) -> Result<
		Vec<(
			Option<crate::controller_split::Accumulator>,
			Option<crate::controller_split::BidirAccumulator>,
		)>,
		String,
	>
	{
		let c = conflicts.len();
		let b = candidate_bits.len();
		if c == 0 || b == 0
		{
			return Ok((0..c).map(|_| (None, None)).collect());
		}

		// Flatten instances + per-conflict count-block offsets (block_base = prefix
		// sum of B*n_c). counts[block_base[c] + bi*n_c + j].
		let mut conf_inst_base = Vec::with_capacity(c);
		let mut conf_inst_count = Vec::with_capacity(c);
		let mut conf_inst: Vec<u32> = Vec::new();
		let mut block_base: Vec<u32> = Vec::with_capacity(c);
		let mut total_counts: usize = 0;
		for insts in conflicts.iter()
		{
			conf_inst_base.push(conf_inst.len() as u32);
			conf_inst_count.push(insts.len() as u32);
			conf_inst.extend(insts.iter().map(|&x| x as u32));
			block_base.push(total_counts as u32);
			total_counts += b * insts.len();
		}
		let ep_of_u: Vec<u32> = ep_of.iter().map(|&x| x as u32).collect();
		let step_of_u: Vec<u32> = step_of.iter().map(|&x| x as u32).collect();
		let ep_start_u: Vec<u32> = ep_start.iter().map(|&x| x as u32).collect();
		let cb_u: Vec<u32> = candidate_bits.iter().map(|&x| x as u32).collect();
		let maxlag_u: Vec<u32> = max_lags.iter().map(|&x| x as u32).collect();
		let counts = vec![0.0f32; total_counts.max(1)];

		let b_base = self.buf(&conf_inst_base);
		let b_cnt = self.buf(&conf_inst_count);
		let b_inst = self.buf(&conf_inst);
		let b_epof = self.buf(&ep_of_u);
		let b_stof = self.buf(&step_of_u);
		let b_epst = self.buf(&ep_start_u);
		let b_st = b_state;
		let b_cb = self.buf(&cb_u);
		let b_ml = self.buf(&maxlag_u);
		let b_bb = self.buf(&block_base);
		let b_co = self.buf(&counts);
		let p = CountParams {
			num_conflicts: c as u32,
			num_bits: b as u32,
			state_words: state_words as u32,
		};
		let b_par = self.device.new_buffer_with_data(
			&p as *const _ as *const _,
			mem::size_of::<CountParams>() as u64,
			MTLResourceOptions::StorageModeShared,
		);

		let cmd = self.queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		enc.set_compute_pipeline_state(&self.sep_counts_pipeline);
		let bufs: [&Buffer; 12] = [
			&b_base, &b_cnt, &b_inst, &b_epof, &b_stof, &b_epst, b_st, &b_cb, &b_ml, &b_bb, &b_co, &b_par,
		];
		for (i, bf) in bufs.iter().enumerate()
		{
			enc.set_buffer(i as u64, Some(bf), 0);
		}
		let tw = 8u64.min(c as u64).max(1);
		let th = 8u64.min(b as u64).max(1);
		enc.dispatch_threads(MTLSize::new(c as u64, b as u64, 1), MTLSize::new(tw, th, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();

		let co =
			unsafe { std::slice::from_raw_parts(b_co.contents() as *const f32, total_counts.max(1)) };

		// Bidir: the heavy O(B²·instances) pair-correlation runs on the GPU in the
		// strict-FP library (one thread = one (conflict, up, dn) pair → corr table
		// [C·B·B]); the host argmaxes the small table. corr is bit-exact with the CPU
		// pearson thanks to fast-math-off + contract-off in controller_sep.metal.
		let bidir_corr: Vec<f32> = if do_bidir
		{
			let scalar_flat: Vec<f32> = scalars.iter().flatten().copied().collect();
			let b_sc = self.buf(&scalar_flat);
			let out_corr = vec![0.0f32; c * b * b];
			let b_oc = self.buf(&out_corr);
			let bp = CountParams {
				num_conflicts: c as u32,
				num_bits: b as u32,
				state_words: 0,
			};
			let b_bp = self.device.new_buffer_with_data(
				&bp as *const _ as *const _,
				mem::size_of::<CountParams>() as u64,
				MTLResourceOptions::StorageModeShared,
			);
			let cmd2 = self.queue.new_command_buffer();
			let enc2 = cmd2.new_compute_command_encoder();
			enc2.set_compute_pipeline_state(&self.sep_bidir_pipeline);
			let bufs2: [&Buffer; 7] = [&b_cnt, &b_base, &b_bb, &b_co, &b_sc, &b_oc, &b_bp];
			for (i, bf) in bufs2.iter().enumerate()
			{
				enc2.set_buffer(i as u64, Some(bf), 0);
			}
			let g = MTLSize::new(c as u64, b as u64, b as u64);
			let tg = MTLSize::new(
				4u64.min(c as u64).max(1),
				4u64.min(b as u64).max(1),
				4u64.min(b as u64).max(1),
			);
			enc2.dispatch_threads(g, tg);
			enc2.end_encoding();
			cmd2.commit();
			cmd2.wait_until_completed();
			unsafe { std::slice::from_raw_parts(b_oc.contents() as *const f32, c * b * b) }.to_vec()
		}
		else
		{
			Vec::new()
		};

		// increment search on host (cheap O(B·instances), exact CPU pearson); bidir
		// argmax over the GPU corr table.
		use crate::controller_split::{pearson, Accumulator, BidirAccumulator};
		let mut out = Vec::with_capacity(c);
		for ci in 0..c
		{
			let n = conf_inst_count[ci] as usize;
			let bb = block_base[ci] as usize;
			let scalar = &scalars[ci];
			let bit_counts = |bi: usize| -> &[f32] { &co[bb + bi * n..bb + bi * n + n] };

			let mut acc: Option<Accumulator> = None;
			for bi in 0..b
			{
				let corr = pearson(bit_counts(bi), scalar);
				if corr.abs() > acc.as_ref().map(|a| a.corr).unwrap_or(0.0)
				{
					acc = Some(Accumulator {
						bit: candidate_bits[bi],
						up: corr >= 0.0,
						corr: corr.abs(),
					});
				}
			}

			let mut bid: Option<BidirAccumulator> = None;
			if do_bidir
			{
				for ai in 0..b
				{
					for bi in 0..b
					{
						if ai == bi
						{
							continue;
						}
						let corr = bidir_corr[(ci * b + ai) * b + bi];
						if corr > bid.as_ref().map(|x| x.corr).unwrap_or(0.0)
						{
							bid = Some(BidirAccumulator {
								up: candidate_bits[ai],
								dn: candidate_bits[bi],
								corr,
							});
						}
					}
				}
			}
			out.push((acc, bid));
		}
		Ok(out)
	}

	/// Shared P4 dispatch: scan `num_records` packed state-input records through one
	/// neuron's connections and write its sparse truth table (combo_vals over the
	/// rel_pos bits) into a fresh MarkerHashTable. Returns the sorted (addr, cell)
	/// entries. Drives controller_plant_table — the common core of latch + counter.
	fn plant_table_dispatch(
		&self,
		packed: &[u32],
		conns: &[i32],
		sbpn: usize,
		state_words: usize,
		num_records: usize,
		rel_pos: &[u32],
		combo_vals: &[u8],
	) -> Result<Vec<(u64, u8)>, String>
	{
		plant_width_ok(sbpn)?;
		let ncombo = combo_vals.len();
		// ≤ one distinct addr per record × ncombo combos, 50% load.
		let cap = ((num_records.saturating_mul(2 * ncombo)).max(16)).next_power_of_two();
		let markers = vec![0u32; cap];
		let keys = vec![0u64; cap];
		let values = vec![2u32; cap]; // EMPTY=2 default (unwritten reads as hover)

		let b_si = self.buf(packed);
		let b_cn = self.buf(conns);
		let b_rp = self.buf(rel_pos);
		let b_cv = self.buf(combo_vals);
		let b_mk = self.buf(&markers);
		let b_ky = self.buf(&keys);
		let b_vl = self.buf(&values);
		let p = PlantParams {
			num_records: num_records as u32,
			sbpn: sbpn as u32,
			state_words: state_words as u32,
			slot_cap: cap as u32,
			num_rel: rel_pos.len() as u32,
		};
		let b_par = self.device.new_buffer_with_data(
			&p as *const _ as *const _,
			mem::size_of::<PlantParams>() as u64,
			MTLResourceOptions::StorageModeShared,
		);

		let cmd = self.queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		enc.set_compute_pipeline_state(&self.plant_table_pipeline);
		let bufs: [&Buffer; 8] = [&b_si, &b_cn, &b_rp, &b_cv, &b_mk, &b_ky, &b_vl, &b_par];
		for (i, bf) in bufs.iter().enumerate()
		{
			enc.set_buffer(i as u64, Some(bf), 0);
		}
		let tw = self
			.plant_table_pipeline
			.max_total_threads_per_threadgroup()
			.min(num_records.max(1) as u64)
			.max(1);
		enc.dispatch_threads(
			MTLSize::new(num_records.max(1) as u64, 1, 1),
			MTLSize::new(tw, 1, 1),
		);
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();

		let mk = unsafe { std::slice::from_raw_parts(b_mk.contents() as *const u32, cap) };
		let ky = unsafe { std::slice::from_raw_parts(b_ky.contents() as *const u64, cap) };
		let vl = unsafe { std::slice::from_raw_parts(b_vl.contents() as *const u32, cap) };
		let mut entries: Vec<(u64, u8)> = Vec::new();
		for s in 0..cap
		{
			if mk[s] == MARKER_FINAL_U32
			{
				entries.push((ky[s], (vl[s] & 0xFF) as u8));
			}
		}
		entries.sort_by_key(|&(k, _)| k);
		Ok(entries)
	}

	/// P4 (Type-1 planting): GPU split_plant_latch. Selects the latch neuron on the
	/// host (plant_latch_neuron — shared with the CPU planter), then the GPU writes
	/// the 4-combo set/hold latch truth table (combo bit0=trigger@tp, bit1=self@sp;
	/// on = sv || (tv==high_on)). Returns (planted neuron, sorted (addr, cell)) or
	/// (None, []). Bit-exact twin of WnnController::split_plant_latch.
	pub fn plant_latch(
		&self,
		controller: &WnnController,
		state_ins_flat: &[u32],
		sil: usize,
		bit: usize,
		high_on: bool,
		used: &[bool],
	) -> Result<(Option<usize>, Vec<(u64, u8)>), String>
	{
		let (c, tp, sp) = match controller.plant_latch_neuron(bit, used)
		{
			Some(t) => t,
			None => return Ok((None, Vec::new())),
		};
		let (_nm, _lv, _ns, sbpn, _ob, _bpf, _w) = controller.gpu_dims();
		let (sc, _oc, _se, _oe) = controller.gpu_export();
		let conns: Vec<i32> = sc[c * sbpn..(c + 1) * sbpn]
			.iter()
			.map(|&x| x as i32)
			.collect();
		let state_words = (sil + 31) / 32;
		let num_records = if state_words == 0
		{
			0
		}
		else
		{
			state_ins_flat.len() / state_words
		};
		let packed = state_ins_flat; // already in kernel word layout

		// combo bit0=tv@tp, bit1=sv@sp; on = sv==1 || (tv==1)==high_on.
		let mode = controller.memory_mode_u8();
		let combo_vals: Vec<u8> = (0..4)
			.map(|combo| {
				let (tv, sv) = (combo & 1, (combo >> 1) & 1);
				let on = sv == 1 || (tv == 1) == high_on;
				CellMode::of(mode).plant_cell(on)
			})
			.collect();
		let entries = self.plant_table_dispatch(
			&packed,
			&conns,
			sbpn,
			state_words,
			num_records,
			&[tp as u32, sp as u32],
			&combo_vals,
		)?;
		Ok((Some(c), entries))
	}

	/// P4 (Type-2 increment planting): GPU split_install_counter. Selects the trigger
	/// chain on the host (plant_counter_chain — shared with the CPU planter); needs
	/// ≥2 levels. Per level k the GPU writes the gated increment+hold truth table:
	/// level 0 = latch (on = self||trigger); level k>0 = on = self||(trigger&&lower).
	/// Returns (chain, per-neuron sorted (addr, cell) entries) or (None, []) if no
	/// ≥2-level chain exists or a level isn't wired (trigger/self/lower not observed).
	/// Bit-exact twin of WnnController::split_install_counter.
	#[allow(clippy::type_complexity)]
	pub fn plant_counter(
		&self,
		controller: &WnnController,
		state_ins_flat: &[u32],
		sil: usize,
		trigger: usize,
		max_levels: usize,
		used: &[bool],
	) -> Result<(Option<Vec<usize>>, Vec<usize>, Vec<Vec<(u64, u8)>>), String>
	{
		let (_nm, _lv, _ns, sbpn, _ob, _bpf, _w) = controller.gpu_dims();
		if sbpn < 2
		{
			return Ok((None, Vec::new(), Vec::new()));
		}
		let chain = controller.plant_counter_chain(trigger, max_levels, used);
		if chain.len() < 2
		{
			return Ok((None, Vec::new(), Vec::new()));
		}
		let (num_features, ..) = controller.obs_params();
		let (_, _, _, _, _, bpf, window) = controller.gpu_dims();
		let sensor_window = window * num_features * bpf;
		let (sc, _oc, _se, _oe) = controller.gpu_export();
		let state_words = (sil + 31) / 32;
		let num_records = if state_words == 0
		{
			0
		}
		else
		{
			state_ins_flat.len() / state_words
		};
		let packed = state_ins_flat; // already in kernel word layout

		let pos = |conns: &[i64], target: usize| -> Option<usize> {
			conns.iter().position(|&x| x as usize == target)
		};
		// `written` stays parallel to `per_neuron`. The position lookups mirror the
		// CPU split_install_counter's `?` EXACTLY: a missing trigger/self/lower bit
		// STOPS the chain (returns None) but KEEPS the levels already planted (CPU
		// has already written them to state_memory before its `?` fires). The caller
		// applies `written`/`per_neuron` regardless, so partial planting matches.
		let mut written: Vec<usize> = Vec::with_capacity(chain.len());
		let mut per_neuron: Vec<Vec<(u64, u8)>> = Vec::with_capacity(chain.len());
		for k in 0..chain.len()
		{
			let c = chain[k];
			let conns_i64 = &sc[c * sbpn..(c + 1) * sbpn];
			let conns: Vec<i32> = conns_i64.iter().map(|&x| x as i32).collect();
			let tp = match pos(conns_i64, trigger)
			{
				Some(p) => p as u32,
				None => return Ok((None, written, per_neuron)),
			};
			let sp = match pos(conns_i64, sensor_window + c)
			{
				Some(p) => p as u32,
				None => return Ok((None, written, per_neuron)),
			};
			let mode = controller.memory_mode_u8();
			let (rel_pos, combo_vals): (Vec<u32>, Vec<u8>) = if k == 0
			{
				// level 0 = latch: on = sv || tv (combo bit0=tv@tp, bit1=sv@sp).
				let cv: Vec<u8> = (0..4)
					.map(|combo| {
						let (tv, sv) = (combo & 1, (combo >> 1) & 1);
						CellMode::of(mode).plant_cell(sv == 1 || tv == 1)
					})
					.collect();
				(vec![tp, sp], cv)
			}
			else
			{
				// level k>0: on = sv || (tv && lv); combo bit0=tv@tp, bit1=lv@lp, bit2=sv@sp.
				let lp = match pos(conns_i64, sensor_window + chain[k - 1])
				{
					Some(p) => p as u32,
					None => return Ok((None, written, per_neuron)),
				};
				let cv: Vec<u8> = (0..8)
					.map(|combo| {
						let (tv, lv, sv) = (combo & 1, (combo >> 1) & 1, (combo >> 2) & 1);
						CellMode::of(mode).plant_cell(sv == 1 || (tv == 1 && lv == 1))
					})
					.collect();
				(vec![tp, lp, sp], cv)
			};
			per_neuron.push(self.plant_table_dispatch(
				&packed,
				&conns,
				sbpn,
				state_words,
				num_records,
				&rel_pos,
				&combo_vals,
			)?);
			written.push(c);
		}
		Ok((Some(chain), written, per_neuron))
	}

	/// P4 (Type-2 bidirectional planting): GPU split_install_counter_bidir. Verifies
	/// the up/down chain wiring on the host (plant_counter_bidir_ok — shared with the
	/// CPU planter); on success the GPU computes the DENSE 2^sbpn on-table (a pure
	/// function of the address bits up/dn/lower/self/upper), which every chain neuron
	/// 0..n_levels shares. Returns (levels, per-neuron (addr, cell)) or (None, []).
	/// Bit-exact twin of WnnController::split_install_counter_bidir.
	#[allow(clippy::type_complexity)]
	pub fn plant_counter_bidir(
		&self,
		controller: &WnnController,
		up: usize,
		dn: usize,
		n_levels: usize,
		used: &[bool],
	) -> Result<(Option<Vec<usize>>, Vec<Vec<(u64, u8)>>), String>
	{
		if !controller.plant_counter_bidir_ok(up, dn, n_levels, used)
		{
			return Ok((None, Vec::new()));
		}
		let (_nm, _lv, _ns, sbpn, _ob, _bpf, _w) = controller.gpu_dims();
		let naddr = 1usize << sbpn;
		let out_vals = vec![0u8; naddr];
		let b_ov = self.buf(&out_vals);
		let mode = controller.memory_mode_u8();
		let p = BidirPlantParams {
			sbpn: sbpn as u32,
			on_val: CellMode::of(mode).plant_cell(true) as u32,
			off_val: CellMode::of(mode).plant_cell(false) as u32,
		};
		let b_par = self.device.new_buffer_with_data(
			&p as *const _ as *const _,
			mem::size_of::<BidirPlantParams>() as u64,
			MTLResourceOptions::StorageModeShared,
		);
		let cmd = self.queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		enc.set_compute_pipeline_state(&self.plant_bidir_pipeline);
		enc.set_buffer(0, Some(&b_ov), 0);
		enc.set_buffer(1, Some(&b_par), 0);
		let tw = self
			.plant_bidir_pipeline
			.max_total_threads_per_threadgroup()
			.min(naddr as u64)
			.max(1);
		enc.dispatch_threads(MTLSize::new(naddr as u64, 1, 1), MTLSize::new(tw, 1, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();

		let ov = unsafe { std::slice::from_raw_parts(b_ov.contents() as *const u8, naddr) };
		// Every chain neuron shares the same dense table.
		let table: Vec<(u64, u8)> = (0..naddr).map(|a| (a as u64, ov[a])).collect();
		let per_neuron: Vec<Vec<(u64, u8)>> = (0..n_levels).map(|_| table.clone()).collect();
		Ok((Some((0..n_levels).collect()), per_neuron))
	}

	/// P5-integrate: GPU twin of WnnController::split_resolve_conflict. Mirrors the
	/// CPU decision exactly — subsample → label → Type-1 (discriminative_walk →
	/// plant_latch); else Type-2 (best-spread motor → bidir then increment
	/// accumulator → plant_counter_bidir / plant_counter) — but the search + planting
	/// run on the GPU, and the planted cells are applied to the controller's
	/// state_memory (the hybrid apply-back). Returns (mode, neurons) like the CPU.
	#[allow(clippy::too_many_arguments)]
	pub fn resolve_conflict_gpu(
		&self,
		controller: &WnnController,
		instances: &[usize],
		pwms: &[[f32; 4]],
		ep_of: &[usize],
		step_of: &[usize],
		ep_start: &[usize],
		state_ins_flat: &[u32],
		sil: usize,
		candidate_bits: &[usize],
		clean_gain: f32,
		accum_corr: f32,
		used: &[bool],
	) -> Result<(i64, Vec<usize>), String>
	{
		let (num_motors, _lv, n_state, sbpn, _ob, _bpf, _w) = controller.gpu_dims();
		let sampled =
			crate::controller::subsample_instances(instances, crate::controller::SPLIT_INST_CAP);
		let labels = crate::controller_split::label_high_low(&sampled, pwms);
		let max_lag = sampled
			.iter()
			.map(|&i| step_of[i])
			.min()
			.unwrap_or(0)
			.min(crate::controller::SPLIT_LAG_CAP);

		// TYPE-1: discriminative_walk → set/hold latch.
		let seps = self.sep_walk(
			&[sampled.clone()],
			&[labels],
			ep_of,
			step_of,
			ep_start,
			state_ins_flat,
			sil,
			candidate_bits,
			&[max_lag],
		)?;
		if let Some(s) = seps[0].as_ref().filter(|s| s.gain >= clean_gain)
		{
			let (n_opt, cells) =
				self.plant_latch(controller, state_ins_flat, sil, s.bit, s.high_on, used)?;
			if let Some(n) = n_opt
			{
				for (addr, val) in cells
				{
					controller.plant_state_cell(n, addr, val);
				}
				return Ok((1, vec![n]));
			}
		}

		// TYPE-2: disagreeing motor → window-count correlation.
		let mut best_m = 0usize;
		let mut best_s = -1.0f32;
		for m in 0..num_motors
		{
			let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
			for &i in &sampled
			{
				lo = lo.min(pwms[i][m]);
				hi = hi.max(pwms[i][m]);
			}
			if hi - lo > best_s
			{
				best_s = hi - lo;
				best_m = m;
			}
		}
		let scalar: Vec<f32> = sampled.iter().map(|&i| pwms[i][best_m]).collect();

		let do_bidir = sbpn >= 5;
		let accs = self.accumulator_search(
			&[sampled],
			&[scalar],
			ep_of,
			step_of,
			ep_start,
			state_ins_flat,
			sil,
			candidate_bits,
			&[max_lag],
			do_bidir,
		)?;
		let (acc, bid) = &accs[0];

		// BIDIRECTIONAL (mode 3) first when the chain can hold an up/down counter.
		if do_bidir
		{
			if let Some(b) = bid.as_ref().filter(|b| b.corr >= accum_corr)
			{
				let (lv_opt, per_neuron) =
					self.plant_counter_bidir(controller, b.up, b.dn, n_state, used)?;
				if let Some(levels) = lv_opt
				{
					for (k, &nn) in levels.iter().enumerate()
					{
						for &(addr, val) in &per_neuron[k]
						{
							controller.plant_state_cell(nn, addr, val);
						}
					}
					return Ok((3, levels));
				}
			}
		}

		// INCREMENT-only (mode 2). Apply whatever levels were planted (CPU persists
		// partial chains too), then commit as mode 2 only if the full chain succeeded.
		if let Some(a) = acc.as_ref().filter(|a| a.corr >= accum_corr)
		{
			let (chain_opt, written, per_neuron) =
				self.plant_counter(controller, state_ins_flat, sil, a.bit, n_state, used)?;
			for (k, &nn) in written.iter().enumerate()
			{
				for &(addr, val) in &per_neuron[k]
				{
					controller.plant_state_cell(nn, addr, val);
				}
			}
			if let Some(chain) = chain_opt
			{
				return Ok((2, chain));
			}
		}
		Ok((0, vec![]))
	}

	/// P5 THE END: GPU twin of WnnController::split_train_loop — the full multi-round
	/// state-splitting loop, every phase on GPU. Per round: GPU record → GPU scan →
	/// resolve_conflict_gpu per conflict (committed/k cap + `used` guard) → GPU
	/// train_seeded, applied back so the next round seeds from the accumulated output.
	/// State plants are applied back inside resolve_conflict_gpu. The CPU only
	/// sequences the rounds + holds the small conflict metadata (mirrors the design's
	/// "orchestration stays CPU"). batch.selective is the retrain selective_output.
	/// Returns (rounds_run, conflicts_final, planted_total, committed_per_round).
	#[allow(clippy::too_many_arguments)]
	pub fn split_train_loop_gpu(
		&self,
		controller: &WnnController,
		batch: &TrainBatch,
		tau: f32,
		clean_gain: f32,
		accum_corr: f32,
		max_rounds: usize,
		k_start: usize,
		coarse_target: usize,
	) -> Result<(usize, usize, usize, Vec<usize>), String>
	{
		let (_nm, _lv, n_state, sbpn, _ob, bpf, window) = controller.gpu_dims();
		// Refuse BEFORE any plant is applied back, so the CPU-split fallback
		// starts from an untouched controller (and fails loudly there).
		plant_width_ok(sbpn)?;
		let (num_features, ..) = controller.obs_params();
		let frame_bits = num_features * bpf;
		let sensor_window = window * frame_bits;
		let num_out = {
			let (nm, lv, ..) = controller.gpu_dims();
			nm * lv
		};

		// candidate bits = frame bits (< sensor_window) some state neuron observes.
		let (sc, _oc, _se, _oe) = controller.gpu_export();
		let mut candidate_bits: Vec<usize> = sc
			.iter()
			.map(|&x| x as usize)
			.filter(|&b| b < sensor_window)
			.collect();
		candidate_bits.sort_unstable();
		candidate_bits.dedup();

		// Episode metadata for this single genome (episode-major record order),
		// reconstructed from the flat batch — the GPU record() returns records in the
		// same rec_base ordering split_record uses. Action-repeat: records exist only
		// at decision steps, so lengths are ceil(T/N) (== T at N=1) and ep_start /
		// step_of are DECISION-space — matching the CPU split_record indexing.
		let action_repeat = controller.action_repeat_n().max(1);
		let e0 = batch.ep_base[0] as usize;
		let ne = batch.ep_count[0] as usize;
		let epl: Vec<usize> = (0..ne)
			.map(|j| (batch.step_count[e0 + j] as usize).div_ceil(action_repeat))
			.collect();
		let mut ep_start = vec![0usize; ne];
		let mut acc = 0usize;
		for (e, &len) in epl.iter().enumerate()
		{
			ep_start[e] = acc;
			acc += len;
		}
		let mut ep_of: Vec<usize> = Vec::new();
		let mut step_of: Vec<usize> = Vec::new();
		for (ej, &len) in epl.iter().enumerate()
		{
			for t in 0..len
			{
				ep_of.push(ej);
				step_of.push(t);
			}
		}

		let mut used = vec![false; n_state];
		let mut planted_total = 0usize;
		let mut per_round: Vec<usize> = Vec::new();
		let mut rounds_run = 0usize;

		for round in 0..max_rounds
		{
			// 1+2. GPU record → host out_ins/state_ins/pwm, then GPU scan.
			let recs = self.record(&[controller], batch)?;
			if recs.is_empty()
			{
				break;
			}
			let sil = recs[0].1.len();
			let out_ins: Vec<Vec<bool>> = recs.iter().map(|r| r.0.clone()).collect();
			let pwms: Vec<[f32; 4]> = recs.iter().map(|r| r.2).collect();
			let mut state_ins_bools: Vec<bool> = Vec::with_capacity(recs.len() * sil);
			for r in &recs
			{
				state_ins_bools.extend_from_slice(&r.1);
			}
			let state_ins_flat = crate::controller_split::pack_sif(&state_ins_bools, sil);
			drop(state_ins_bools);

			let (conflicts, _k) = self.scan(
				&out_ins,
				&pwms,
				tau,
				bpf,
				num_features,
				frame_bits,
				coarse_target,
			)?;
			if conflicts.is_empty()
			{
				break;
			} // converged
			rounds_run = round + 1;

			// 3. resolve up to k(round) conflicts, worst-first, honoring `used`.
			let k = k_start + round; // greedy → batch anneal
			let mut committed = 0usize;
			for c in conflicts.iter()
			{
				if committed >= k
				{
					break;
				}
				let (mode, neurons) = self.resolve_conflict_gpu(
					controller,
					&c.instances,
					&pwms,
					&ep_of,
					&step_of,
					&ep_start,
					&state_ins_flat,
					sil,
					&candidate_bits,
					clean_gain,
					accum_corr,
					&used,
				)?;
				if mode != 0
				{
					for n in neurons
					{
						if n < used.len()
						{
							used[n] = true;
						}
					}
					committed += 1;
					planted_total += 1;
				}
			}
			per_round.push(committed);
			if committed == 0
			{
				break;
			} // stalled

			// 4. GPU output retrain (seeded from current cells) → apply back.
			let cells = self.train_seeded(&[controller], batch)?;
			for n in 0..num_out
			{
				for &(addr, val) in &cells[n]
				{
					controller.set_output_cell(n, addr, val);
				}
			}
		}

		// Final scan for conflicts_final (no retrain — mirrors split_train_loop).
		let recs = self.record(&[controller], batch)?;
		let conflicts_final = if recs.is_empty()
		{
			0
		}
		else
		{
			let out_ins: Vec<Vec<bool>> = recs.iter().map(|r| r.0.clone()).collect();
			let pwms: Vec<[f32; 4]> = recs.iter().map(|r| r.2).collect();
			self
				.scan(
					&out_ins,
					&pwms,
					tau,
					bpf,
					num_features,
					frame_bits,
					coarse_target,
				)?
				.0
				.len()
		};

		Ok((rounds_run, conflicts_final, planted_total, per_round))
	}

	/// P5b foundation: parity of the read-only MHT cell lookup (mht_lookup) vs the
	/// sorted-array bsearch (bsearch_cell) the forward uses today. Populates an MHT
	/// from `cells`, builds the sorted arrays, then probes both for every query addr
	/// and counts disagreements. This is the cell-read path the resident-cell forward
	/// (P5b) will use; gating it here de-risks the shared-forward change. Returns the
	/// number of mismatching queries.
	pub fn mht_lookup_parity(&self, cells: &[(u64, u8)], queries: &[u64]) -> Result<usize, String>
	{
		let nc = cells.len();
		let nq = queries.len();
		if nq == 0
		{
			return Ok(0);
		}

		// Sorted bsearch arrays (the gpu_export format).
		let mut sorted: Vec<(u64, u8)> = cells.to_vec();
		sorted.sort_by_key(|&(a, _)| a);
		let sorted_keys: Vec<u64> = sorted.iter().map(|&(a, _)| a).collect();
		let sorted_vals: Vec<u8> = sorted.iter().map(|&(_, v)| v).collect();
		let cell_addrs: Vec<u64> = cells.iter().map(|&(a, _)| a).collect();
		let cell_vals: Vec<u8> = cells.iter().map(|&(_, v)| v).collect();

		let cap = ((nc.saturating_mul(2)).max(16)).next_power_of_two();
		let markers = vec![0u32; cap];
		let keys = vec![0u64; cap];
		let values = vec![2u32; cap]; // EMPTY=2 default

		let b_ca = self.buf(&cell_addrs);
		let b_cv = self.buf(&cell_vals);
		let b_mk = self.buf(&markers);
		let b_ky = self.buf(&keys);
		let b_vl = self.buf(&values);
		let p = MhtParams {
			slot_cap: cap as u32,
			num_cells: nc as u32,
			sorted_count: nc as u32,
			num_q: nq as u32,
		};
		let b_par = self.device.new_buffer_with_data(
			&p as *const _ as *const _,
			mem::size_of::<MhtParams>() as u64,
			MTLResourceOptions::StorageModeShared,
		);

		// 1) populate the MHT.
		let cmd = self.queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		enc.set_compute_pipeline_state(&self.mht_populate_pipeline);
		for (i, bf) in [&b_ca, &b_cv, &b_mk, &b_ky, &b_vl, &b_par]
			.iter()
			.enumerate()
		{
			enc.set_buffer(i as u64, Some(bf), 0);
		}
		let tw = 8u64.min(nc.max(1) as u64).max(1);
		enc.dispatch_threads(MTLSize::new(nc.max(1) as u64, 1, 1), MTLSize::new(tw, 1, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();

		// 2) probe both paths.
		let b_sk = self.buf(&sorted_keys);
		let b_sv = self.buf(&sorted_vals);
		let b_q = self.buf(queries);
		let out_bsearch = vec![0u32; nq];
		let out_mht = vec![0u32; nq];
		let b_ob = self.buf(&out_bsearch);
		let b_om = self.buf(&out_mht);
		let cmd2 = self.queue.new_command_buffer();
		let enc2 = cmd2.new_compute_command_encoder();
		enc2.set_compute_pipeline_state(&self.mht_probe_pipeline);
		for (i, bf) in [
			&b_sk, &b_sv, &b_mk, &b_ky, &b_vl, &b_q, &b_ob, &b_om, &b_par,
		]
		.iter()
		.enumerate()
		{
			enc2.set_buffer(i as u64, Some(bf), 0);
		}
		let tw2 = 8u64.min(nq as u64).max(1);
		enc2.dispatch_threads(MTLSize::new(nq as u64, 1, 1), MTLSize::new(tw2, 1, 1));
		enc2.end_encoding();
		cmd2.commit();
		cmd2.wait_until_completed();

		let ob = unsafe { std::slice::from_raw_parts(b_ob.contents() as *const u32, nq) };
		let om = unsafe { std::slice::from_raw_parts(b_om.contents() as *const u32, nq) };
		Ok((0..nq).filter(|&q| ob[q] != om[q]).count())
	}
}

/// PyO3: self-contained bit-exact parity test for the GPU controller_train kernel
/// vs the CPU split_retrain_output. Builds a controller (seeded), plants state so
/// the selective gate is exercised, generates deterministic trajectories, runs GPU
/// THEN CPU (CPU mutates output_memory; GPU read the frozen state first), and
/// compares the cell FUNCTION over every touched address. Returns a list of
/// (name, passed, detail) tuples (mirrors run_marker_train_parity_test).
#[pyfunction]
pub fn run_controller_train_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_train_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	// Mode 2 (QUAD) is the historical anchor; TERNARY / BINARY / PLN (12/11/2026,
	// write-rule consolidation) pin the direct-set writer — the GPU kernel used to
	// send PLN through the QUAD nudge while the CPU set PLN cells directly.
	for &(mode, selective) in &[(2u8, false), (2, true), (0, false), (3, false), (5, false)]
	{
		match controller_train_parity_once(selective, mode)
		{
			Ok((mismatches, cpu_cells, addrs)) =>
			{
				let name = if mode == 2
				{
					format!("controller_train_parity(selective={selective})")
				}
				else
				{
					format!("controller_train_parity(mode={mode}, selective={selective})")
				};
				results.push((
					name,
					mismatches == 0,
					format!("addresses={addrs}, cpu_nonempty_cells={cpu_cells}, mismatches={mismatches}"),
				));
			}
			Err(e) => results.push((
				format!("controller_train_parity(mode={mode}, selective={selective})"),
				false,
				e,
			)),
		}
	}
	results
}

// Deterministic xorshift for the self-contained fixture (no Math.random in tests).
/// State-splitting plants mask individual address bits (`1 << (sbpn-1-p)`): a
/// raw-address operation, undefined once the state layer is wide (hashed, > 64
/// bits) — the GPU kernel's shift then exceeds 63. Twin of the CPU assert in
/// WnnController::split_visited_bases (WNN-3 #5).
fn plant_width_ok(sbpn: usize) -> Result<(), String>
{
	if sbpn > ram_core::neuron_memory::WIDE_ADDRESS_THRESHOLD
	{
		return Err(format!(
			"GPU state-splitting plant: state layer is {sbpn} bits, wider than {} (hashed address); \
			 splitting decodes address bits",
			ram_core::neuron_memory::WIDE_ADDRESS_THRESHOLD
		));
	}
	Ok(())
}

fn xs(state: &mut u64) -> u64
{
	let mut x = *state;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*state = x;
	x
}
fn xf(state: &mut u64) -> f32
{
	(xs(state) >> 40) as f32 / (1u64 << 24) as f32
} // [0,1)

/// Shared deterministic fixture for the GPU-training parity tests (P1, P2, …):
/// a seeded controller (absolute + decouple, the bug-prone config) with planted
/// state, and trajectories in BOTH the CPU nested form and the GPU flat form from
/// the same RNG. num_out + dims derive from the controller.
struct ParityFixture
{
	c: WnnController,
	num_out: usize,
	cpu_g: Vec<Vec<[f32; 3]>>,
	cpu_a: Vec<Vec<[f32; 3]>>,
	cpu_t: Vec<Vec<[f32; 3]>>,
	cpu_p: Vec<Vec<[f32; 4]>>,
	gyros: Vec<f32>,
	accels: Vec<f32>,
	targets: Vec<f32>,
	pids: Vec<f32>,
	ep_base: Vec<u32>,
	ep_count: Vec<u32>,
	step_base: Vec<u32>,
	step_count: Vec<u32>,
	init_q: Vec<f32>, // per-episode q0 (identity here; fixtures run anchor-off)
	// Stale-altitude-features fix: flat per-step observation (zeros — the anchor
	// fixtures run the channels OFF; the vertical parity test builds its own).
	vert_obs: Vec<f32>,
	horiz_obs: Vec<f32>,
	pwm_dev: Vec<f32>, // obs_pwm replay fix: zeros (fixtures run obs_pwm OFF)
	att_up: Vec<f32>,  // ABI 32: zeros (fixtures run obs_att_estimator OFF)
	cpu_obs: Vec<ReplayObs>, // nested twin, per episode
}

fn build_parity_fixture(seed_salt: u64) -> Result<ParityFixture, String>
{
	build_parity_fixture_mode(seed_salt, 2, None) // QUAD + mode default: the bit-identical anchor
}

/// Mode-parameterized fixture (ABI 12 split-trainer T/B support): identical RNG
/// stream to the QUAD anchor; only the controller's memory_mode, the planted
/// fixture cells' encoding (true_cell), and the output-decode TOPOLOGY differ.
///
/// `output_decode` is None for every historical case, which resolves to
/// bank_decode::default_output_decode and keeps those fixtures bit-identical. Passing
/// Some(DECODE_ANTAGONIST) with a QUAD mode is the 03/08/2026 combination — the one
/// where the shader's `bin_half` and `wnn_bank_target_bit (common.metal)` had to stop keying on
/// memory_mode, and therefore the one a mode-only fixture could never have caught.
fn build_parity_fixture_mode(
	seed_salt: u64,
	memory_mode: u8,
	output_decode: Option<u8>,
) -> Result<ParityFixture, String>
{
	build_parity_fixture_variant(seed_salt, memory_mode, output_decode, FixtureVariant::Legacy)
}

/// ABI 38: the split-parity fixture's output law. Legacy = the decoupled absolute
/// controller every existing case flies (bit-identical); Ctbr = the cascade (the
/// same fixture, motor banks → CTBR banks); DeltaScale = a delta student with
/// delta_label_scale 2 (the GPU-split label-scale bug fixed 06/11/2026).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum FixtureVariant
{
	Legacy,
	#[cfg(test)]
	Ctbr,
	#[cfg(test)]
	DeltaScale,
}

fn build_parity_fixture_variant(
	seed_salt: u64,
	memory_mode: u8,
	output_decode: Option<u8>,
	variant: FixtureVariant,
) -> Result<ParityFixture, String>
{
	let legacy = variant == FixtureVariant::Legacy;
	#[cfg(test)]
	let delta = variant == FixtureVariant::DeltaScale;
	#[cfg(not(test))]
	let delta = false;
	let (num_motors, levels, n_state, sbpn, obpn, bpf, window) =
		(4usize, 8usize, 8usize, 12usize, 12usize, 4usize, 4usize);
	let num_features = 9usize; // no H2 extras
	let frame_bits = num_features * bpf;
	let sensor_total = window * frame_bits;
	let total_state_in = sensor_total + n_state;
	let num_out = num_motors * levels;
	let total_out_in = frame_bits + n_state;

	let mut rng = 0x9E3779B97F4A7C15u64 ^ seed_salt.wrapping_mul(0xD1B54A32D192ED03);
	let thresholds: Vec<f32> = (0..num_features * bpf)
		.map(|_| xf(&mut rng) - 0.5)
		.collect();
	let state_conns: Vec<i64> = (0..n_state * sbpn)
		.map(|_| (xs(&mut rng) % total_state_in as u64) as i64)
		.collect();
	let output_conns: Vec<i64> = (0..num_out * obpn)
		.map(|_| (xs(&mut rng) % total_out_in as u64) as i64)
		.collect();

	let c = WnnController::new(
		num_motors,
		levels,
		bpf,
		window,
		n_state,
		sbpn,
		obpn,
		thresholds,
		state_conns,
		output_conns,
		delta,
		0.1,
		0.95,
		1.0,
		false,
		false,
		false,
		false,
		true,
		false,
		false,
		false,
		0.99,
		1.0,
		0.001,
		legacy, // decouple_outputs (the legacy fixture); off for the ABI-38 variants
		1, // action_repeat: parity fixtures stay at N=1 (bit-identical anchor)
		memory_mode,
		output_decode,
		None,
		0.05,
		false,
		0.30, // dhat_b/ff: parity fixtures keep the observer OFF
		false,
		false,
		false, // stage-1 vertical channel OFF
		false,
		false, // stage-2 horizontal channel OFF
		false, // output_full_window OFF (legacy layout)
		1,     // frame_stride = 1 (legacy every-step window)
		if delta { 2.0 } else { 1.0 }, // delta_label_scale (2 only for DeltaScale)
		false, // dagger_label_delta OFF (legacy absolute label)
		false, 2.0, 0.1, // obs_att_estimator OFF (ABI 32)
		fixture_ctbr(variant),
		false, None, None, false, false, false, None, false, None,
		None, // obs_yaw_lead (ABI 64)
		false, false, // obs_vel_err_xy, obs_acc_ref_xy (CTRL-101, ABI 78)
		None, Vec::new(), false, // obs_pos_err_xy_i, obs_outer_twins (CTRL-131/132, ABI 86), obs_thrust_err (CTRL-144 B, ABI 88)
	)
	.map_err(|e| format!("{e}"))?;
	for _ in 0..(n_state * 4)
	{
		let n = (xs(&mut rng) % n_state as u64) as usize;
		let addr = xs(&mut rng) % (1u64 << sbpn);
		c.plant_state_cell(n, addr, CellMode::of(memory_mode).true_cell());
	}

	let (e_count, t_steps) = (3usize, 40usize);
	let (mut gyros, mut accels, mut targets, mut pids) =
		(Vec::new(), Vec::new(), Vec::new(), Vec::new());
	let (mut step_base, mut step_count) = (Vec::new(), Vec::new());
	let (mut cpu_g, mut cpu_a, mut cpu_t, mut cpu_p) =
		(Vec::new(), Vec::new(), Vec::new(), Vec::new());
	let mut sbase = 0u32;
	for _ in 0..e_count
	{
		step_base.push(sbase);
		step_count.push(t_steps as u32);
		sbase += t_steps as u32;
		let (mut eg, mut ea, mut et, mut ep): (
			Vec<[f32; 3]>,
			Vec<[f32; 3]>,
			Vec<[f32; 3]>,
			Vec<[f32; 4]>,
		) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
		for _ in 0..t_steps
		{
			let gy = [xf(&mut rng) - 0.5, xf(&mut rng) - 0.5, xf(&mut rng) - 0.5];
			let ac = [xf(&mut rng) - 0.5, xf(&mut rng) - 0.5, xf(&mut rng) + 0.5];
			let tg = [0.0f32, 0.0, 0.0];
			let pw = [
				xf(&mut rng),
				xf(&mut rng) * 2.0 - 1.0,
				xf(&mut rng) * 2.0 - 1.0,
				xf(&mut rng) * 2.0 - 1.0,
			];
			gyros.extend_from_slice(&gy);
			accels.extend_from_slice(&ac);
			targets.extend_from_slice(&tg);
			pids.extend_from_slice(&pw);
			eg.push(gy);
			ea.push(ac);
			et.push(tg);
			ep.push(pw);
		}
		cpu_g.push(eg);
		cpu_a.push(ea);
		cpu_t.push(et);
		cpu_p.push(ep);
	}
	// Identity quaternion per episode (anchor-off fixtures never read this).
	let init_q: Vec<f32> = (0..e_count).flat_map(|_| [1.0f32, 0.0, 0.0, 0.0]).collect();
	let total_steps = gyros.len() / 3;
	let cpu_obs: Vec<ReplayObs> = cpu_g
		.iter()
		.map(|g| ReplayObs { vert: vec![[0.0; 3]; g.len()], horiz: vec![[0.0; 4]; g.len()], pwm_dev: vec![], att_up: vec![], cascade: vec![], dhat: vec![], att_bias: vec![], yaw_heading: vec![], rate_err: vec![], ref_obs: vec![], sp_prev: vec![] })
		.collect();
	Ok(ParityFixture {
		c,
		num_out,
		cpu_g,
		cpu_a,
		cpu_t,
		cpu_p,
		gyros,
		accels,
		targets,
		pids,
		ep_base: vec![0u32],
		ep_count: vec![e_count as u32],
		step_base,
		step_count,
		init_q,
		vert_obs: vec![0.0; total_steps * 3],
		horiz_obs: vec![0.0; total_steps * 4],
		pwm_dev: vec![0.0; total_steps * 4],
		att_up: vec![0.0; total_steps * 3],
		cpu_obs,
	})
}

#[cfg(test)]
fn fixture_ctbr(variant: FixtureVariant) -> Option<crate::ctbr::CtbrSpec>
{
	(variant == FixtureVariant::Ctbr).then(crate::abi38_tests::spec)
}

#[cfg(not(test))]
fn fixture_ctbr(_variant: FixtureVariant) -> Option<crate::ctbr::CtbrSpec>
{
	None
}

fn controller_train_parity_once(selective: bool, memory_mode: u8) -> Result<(usize, usize, usize), String>
{
	let f = build_parity_fixture_mode(selective as u64, memory_mode, None)?;
	let num_out = f.num_out;
	let mut c = f.c;

	// GPU FIRST (reads frozen state + empty output table).
	let trainer = ControllerTrainer::new()?;
	let batch = TrainBatch {
		ep_base: &f.ep_base,
		ep_count: &f.ep_count,
		step_base: &f.step_base,
		step_count: &f.step_count,
		gyros: &f.gyros,
		accels: &f.accels,
		targets: &f.targets,
		pid_pwms: &f.pids,
		init_q: &f.init_q,
		vert_obs: &f.vert_obs,
		horiz_obs: &f.horiz_obs,
		pwm_dev: &f.pwm_dev,
		att_up: &f.att_up,
		dhat_rec: &vec![0.0f32; f.gyros.len()],
		cas_rec: &vec![0.0f32; f.gyros.len() * 2],
		abp_rec: &vec![0.0f32; f.gyros.len() / 3 * 2],
		yh_rec: &vec![0.0f32; f.gyros.len() / 3],
		rerr_rec: &[],
		selective,
		target_rpy: [0.0, 0.0, 0.0],
	};
	let gpu = trainer.train(&[&c], &batch)?;

	// CPU reference (mutates c.output_memory).
	let _writes = c.split_retrain_output_pub(&f.cpu_g, &f.cpu_a, &f.cpu_t, &f.cpu_p, Some(&f.cpu_obs), selective);

	// Compare the cell FUNCTION over the union of touched addresses per neuron.
	let mut mismatches = 0usize;
	let mut cpu_cells = 0usize;
	let mut addrs = 0usize;
	for n in 0..num_out
	{
		let gpu_entries = &gpu[n];
		let cpu_entries = c.output_entries(n);
		cpu_cells += cpu_entries.iter().filter(|&&(_, v)| v != 2).count();
		// Union of addresses either side touched.
		let mut all: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
		for &(a, _) in gpu_entries
		{
			all.insert(a);
		}
		for &(a, _) in &cpu_entries
		{
			all.insert(a);
		}
		addrs += all.len();
		let gpu_map: std::collections::HashMap<u64, u8> = gpu_entries.iter().copied().collect();
		// Canonical cells: a miss reads as the memory's canonical default on BOTH
		// sides (the CPU deletes default-valued writes — BINARY FALSE(0) — while the
		// GPU table keeps them; the cell FUNCTION is the same).
		let default = CellMode::of(memory_mode).default_cell(UnwrittenLean::True);
		for a in all
		{
			let gv = *gpu_map.get(&a).unwrap_or(&default);
			let cv = c.output_cell_or_default(n, a);
			if gv != cv
			{
				mismatches += 1;
			}
		}
	}
	Ok((mismatches, cpu_cells, addrs))
}

/// PyO3: bit-exact parity for the GPU train_seeded (round 2+ accumulating output
/// retrain) vs the CPU split_retrain_output called TWICE. split_retrain_output
/// accumulates (each round's nudge starts from the existing cell), so round 2 on
/// GPU must SEED the marker table from round 1's cells. Sequence: CPU round 1 →
/// GPU train_seeded (reads the round-1 cells) → CPU round 2 → compare round 2.
#[pyfunction]
pub fn run_controller_train_seeded_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_train_seeded_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	for &selective in &[false, true]
	{
		match controller_train_seeded_parity_once(selective)
		{
			Ok((mismatches, seeded, cpu_cells, addrs)) =>
			{
				let name = format!("controller_train_seeded_parity(selective={selective})");
				results.push((name, mismatches == 0,
					format!("addresses={addrs}, round1_seeded_cells={seeded}, round2_cpu_cells={cpu_cells}, mismatches={mismatches}")));
			}
			Err(e) => results.push((
				format!("controller_train_seeded_parity(selective={selective})"),
				false,
				e,
			)),
		}
	}
	results
}

fn controller_train_seeded_parity_once(
	selective: bool,
) -> Result<(usize, usize, usize, usize), String>
{
	let f = build_parity_fixture(0xA11CE_u64 ^ selective as u64)?;
	let num_out = f.num_out;
	let mut c = f.c;

	let trainer = ControllerTrainer::new()?;
	let batch = TrainBatch {
		ep_base: &f.ep_base,
		ep_count: &f.ep_count,
		step_base: &f.step_base,
		step_count: &f.step_count,
		gyros: &f.gyros,
		accels: &f.accels,
		targets: &f.targets,
		pid_pwms: &f.pids,
		init_q: &f.init_q,
		vert_obs: &f.vert_obs,
		horiz_obs: &f.horiz_obs,
		pwm_dev: &f.pwm_dev,
		att_up: &f.att_up,
		dhat_rec: &vec![0.0f32; f.gyros.len()],
		cas_rec: &vec![0.0f32; f.gyros.len() * 2],
		abp_rec: &vec![0.0f32; f.gyros.len() / 3 * 2],
		yh_rec: &vec![0.0f32; f.gyros.len() / 3],
		rerr_rec: &[],
		selective,
		target_rpy: [0.0, 0.0, 0.0],
	};

	// ROUND 1 (CPU) — establish the accumulated state the GPU round 2 must seed from.
	let _ = c.split_retrain_output_pub(&f.cpu_g, &f.cpu_a, &f.cpu_t, &f.cpu_p, Some(&f.cpu_obs), selective);
	let seeded: usize = (0..num_out).map(|n| c.output_entries(n).len()).sum();

	// ROUND 2 (GPU, SEEDED) — reads c's round-1 cells, returns round-2 GPU cells.
	// Must run before the CPU round 2 mutates c.output_memory.
	let gpu = trainer.train_seeded(&[&c], &batch)?;

	// ROUND 2 (CPU) — accumulates onto round 1 in place.
	let _ = c.split_retrain_output_pub(&f.cpu_g, &f.cpu_a, &f.cpu_t, &f.cpu_p, Some(&f.cpu_obs), selective);

	// Compare the cell FUNCTION over the union of touched addresses per neuron.
	let mut mismatches = 0usize;
	let mut cpu_cells = 0usize;
	let mut addrs = 0usize;
	for n in 0..num_out
	{
		let gpu_entries = &gpu[n];
		let cpu_entries = c.output_entries(n);
		cpu_cells += cpu_entries.iter().filter(|&&(_, v)| v != 2).count();
		let mut all: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
		for &(a, _) in gpu_entries
		{
			all.insert(a);
		}
		for &(a, _) in &cpu_entries
		{
			all.insert(a);
		}
		addrs += all.len();
		let gpu_map: std::collections::HashMap<u64, u8> = gpu_entries.iter().copied().collect();
		for a in all
		{
			let gv = *gpu_map.get(&a).unwrap_or(&2u8);
			let cv = c.output_cell(n, a);
			if gv != cv
			{
				mismatches += 1;
			}
		}
	}
	Ok((mismatches, seeded, cpu_cells, addrs))
}

/// The split-train parity matrix. ONE definition, shared by the pyfunction and the
/// `cargo test` wrapper, so the two can never drift into testing different things.
///
/// Columns: (selective, coarse_target, memory_mode, output_decode).
/// coarse_target>0 keeps BOTH sides on the coarse scan path (the parity-proven twin);
/// larger targets coarsen harder → surface conflicts → exercise planting + output
/// retrain across the full loop.
///
/// output_decode = None is the mode's historical default, so the first eight rows are
/// the exact pre-03/08/2026 cases. The two QUAD+ANTAGONIST rows are the new
/// combination and the reason this matrix gained a column: they are the only cases
/// where the shader's wnn_bank_target_bit (common.metal) takes the E/I branch under a NON-BINARY
/// mode, which is precisely what the old mode-keyed twin would have got wrong.
const SPLIT_TRAIN_PARITY_CASES: &[(bool, usize, u8, Option<u8>)] = &[
	(false, 8, 2, None),
	(true, 8, 2, None),
	(false, 12, 2, None),
	(true, 16, 2, None),
	(false, 8, 0, None),
	(true, 8, 0, None),
	(false, 8, 3, None),
	(true, 8, 3, None),
	(false, 8, 2, Some(ram_core::bank_decode::DECODE_ANTAGONIST)),
	(true, 8, 2, Some(ram_core::bank_decode::DECODE_ANTAGONIST)),
];

/// CPU/GPU parity for the phase-1 candidate ranking key, AND the claim that makes the
/// port possible: that the integer key orders candidates identically to the CPU's f64
/// cost.
///
/// Two things are checked, and the second is the important one:
///   1. the key itself agrees, over random (cell, target, mode, addr, proj);
///   2. SORTING a candidate set by the integer key produces the SAME ORDER as sorting it
///      by the CPU's f64 `7.0*d + 1.0*h + saturation` — including the address tie-break —
///      for a range of saturation values. If that ever fails, the port's premise is void
///      and no amount of kernel correctness saves it.
#[pyfunction]
pub fn run_controller_candidate_rank_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_candidate_rank_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	let t = match ControllerTrainer::new()
	{
		Ok(t) => t,
		Err(e) =>
		{
			results.push(("controller_candidate_rank_parity".to_string(), false, e));
			return results;
		}
	};
	let mut rng = 0xC4CE_B9FE_1A85_EC53u64;
	let mut next = || {
		rng ^= rng << 13;
		rng ^= rng >> 7;
		rng ^= rng << 17;
		rng
	};

	let n = 4096usize;
	let (mut cells, mut targets, mut modes) = (Vec::new(), Vec::new(), Vec::new());
	let (mut addrs, mut projs) = (Vec::new(), Vec::new());
	for _ in 0..n
	{
		cells.push((next() % 4) as u8);
		targets.push((next() % 2) as u8);
		modes.push((next() % 6) as u8);
		addrs.push(next() & ((1u64 << 30) - 1));
		projs.push(next() & ((1u64 << 30) - 1));
	}
	let (b_c, b_t, b_m) = (t.buf(&cells), t.buf(&targets), t.buf(&modes));
	let (b_a, b_p) = (t.buf(&addrs), t.buf(&projs));
	let b_o = t.buf(&vec![0u32; n]);
	let nn = n as u32;
	let b_n = t.device.new_buffer_with_data(
		&nn as *const _ as *const _,
		mem::size_of::<u32>() as u64,
		MTLResourceOptions::StorageModeShared,
	);

	let cmd = t.queue.new_command_buffer();
	let enc = cmd.new_compute_command_encoder();
	enc.set_compute_pipeline_state(&t.cand_rank_pipeline);
	for (i, b) in [&b_c, &b_t, &b_m, &b_a, &b_p, &b_o, &b_n]
		.iter()
		.enumerate()
	{
		enc.set_buffer(i as u64, Some(b), 0);
	}
	let tg = t
		.cand_rank_pipeline
		.max_total_threads_per_threadgroup()
		.min(n as u64);
	enc.dispatch_threads(MTLSize::new(n as u64, 1, 1), MTLSize::new(tg, 1, 1));
	enc.end_encoding();
	cmd.commit();
	cmd.wait_until_completed();
	if cmd.status() != MTLCommandBufferStatus::Completed
	{
		results.push((
			"controller_candidate_rank_parity".to_string(),
			false,
			format!("dispatch: {:?}", cmd.status()),
		));
		return results;
	}
	let got = unsafe { std::slice::from_raw_parts(b_o.contents() as *const u32, n) };

	let mut bad = 0usize;
	let mut first = String::new();
	for i in 0..n
	{
		let want = crate::controller_training::candidate_rank(
			cells[i],
			targets[i] != 0,
			modes[i],
			addrs[i] as usize,
			projs[i] as usize,
		);
		if want != got[i]
		{
			bad += 1;
			if first.is_empty()
			{
				first = format!(
					"i={i} cell={} tgt={} mode={} cpu={want} gpu={}",
					cells[i], targets[i], modes[i], got[i]
				);
			}
		}
	}
	results.push((
		"candidate_rank_values".to_string(),
		bad == 0,
		if bad == 0
		{
			format!("{n} random candidates agree")
		}
		else
		{
			format!("{bad}/{n} differ; first {first}")
		},
	));

	// THE PREMISE: integer key orders identically to the f64 cost, for any saturation.
	// Saturation is a per-neuron constant, so it must not be able to reorder anything.
	let mut order_bad = 0usize;
	let mut order_first = String::new();
	for &sat in &[0.0f64, 0.37, 7.5, 14.999, 15.0]
	{
		let mut by_int: Vec<usize> = (0..n).collect();
		by_int.sort_by_key(|&i| (got[i], addrs[i]));
		let mut by_f64: Vec<usize> = (0..n).collect();
		by_f64.sort_by(|&a, &b| {
			let ca = 7.0f64
				* CellMode::of(modes[a]).nudge_distance(cells[a], targets[a] != 0) as f64
				+ (addrs[a] ^ projs[a]).count_ones() as f64
				+ sat;
			let cb = 7.0f64
				* CellMode::of(modes[b]).nudge_distance(cells[b], targets[b] != 0) as f64
				+ (addrs[b] ^ projs[b]).count_ones() as f64
				+ sat;
			ca.partial_cmp(&cb).unwrap().then(addrs[a].cmp(&addrs[b]))
		});
		if by_int != by_f64
		{
			order_bad += 1;
			if order_first.is_empty()
			{
				let k = (0..n).find(|&i| by_int[i] != by_f64[i]).unwrap_or(0);
				order_first = format!("sat={sat}: first divergence at position {k}");
			}
		}
	}
	results.push((
		"candidate_rank_orders_like_f64_cost".to_string(),
		order_bad == 0,
		if order_bad == 0
		{
			format!("integer key reproduces the f64 ordering of {n} candidates at 5 saturation values")
		}
		else
		{
			format!("{order_bad}/5 saturations reorder; {order_first}")
		},
	));
	results
}

/// CPU/GPU parity for the beam solver's projected address (MSB-first bit order).
///
/// Every candidate's Hamming term is `popcount(addr ^ proj)`, so a wrong `proj` does not
/// fail loudly — it ranks a different, plausible-looking set of addresses. Bit order is
/// the classic silent divergence here (27dabcf8), so this sweeps several widths and a
/// dense random input, and includes the all-zero and all-one inputs where an LSB-first
/// twin would AGREE by symmetry and hide the bug.
#[pyfunction]
pub fn run_controller_projected_address_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_projected_address_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	let t = match ControllerTrainer::new()
	{
		Ok(t) => t,
		Err(e) =>
		{
			results.push(("controller_projected_address_parity".to_string(), false, e));
			return results;
		}
	};
	let mut rng = 0x9E37_79B9_7F4A_7C15u64;
	let mut next = || {
		rng ^= rng << 13;
		rng ^= rng >> 7;
		rng ^= rng << 17;
		rng
	};

	for &n_bits in &[4usize, 12, 24, 30]
	{
		for (label, fill) in [("random", 2u8), ("all_zero", 0), ("all_one", 1), ("padded", 3)]
		{
			let tag = format!("proj_addr_b{n_bits}_{label}");
			let num_neurons = 24usize;
			let total_input_bits = 512usize;
			let input_bits: Vec<u8> = (0..total_input_bits)
				.map(|_| {
					if fill >= 2
					{
						(next() % 2) as u8
					}
					else
					{
						fill
					}
				})
				.collect();
			// WNN-11 "padded": the first third of every row is `-1` pads (forced 0 bits).
			let conns: Vec<i32> = (0..num_neurons * n_bits)
				.map(|i| if fill == 3 && i % n_bits < n_bits / 3 { -1 } else { (next() % total_input_bits as u64) as i32 })
				.collect();

			let (b_c, b_i) = (t.buf(&conns), t.buf(&input_bits));
			let b_o = t.buf(&vec![0u64; num_neurons]);
			let p: [u32; 2] = [num_neurons as u32, n_bits as u32];
			let b_p = t.device.new_buffer_with_data(
				p.as_ptr() as *const _,
				(2 * mem::size_of::<u32>()) as u64,
				MTLResourceOptions::StorageModeShared,
			);

			let cmd = t.queue.new_command_buffer();
			let enc = cmd.new_compute_command_encoder();
			enc.set_compute_pipeline_state(&t.proj_addr_pipeline);
			for (i, b) in [&b_c, &b_i, &b_o, &b_p].iter().enumerate()
			{
				enc.set_buffer(i as u64, Some(b), 0);
			}
			enc.dispatch_threads(
				MTLSize::new(num_neurons as u64, 1, 1),
				MTLSize::new(num_neurons as u64, 1, 1),
			);
			enc.end_encoding();
			cmd.commit();
			cmd.wait_until_completed();
			if cmd.status() != MTLCommandBufferStatus::Completed
			{
				results.push((tag, false, format!("dispatch: {:?}", cmd.status())));
				continue;
			}
			let got = unsafe { std::slice::from_raw_parts(b_o.contents() as *const u64, num_neurons) };

			// CPU side calls the REAL function the solver uses, not a copy.
			let bits_bool: Vec<bool> = input_bits.iter().map(|&b| b != 0).collect();
			let conns_i64: Vec<i64> = conns.iter().map(|&c| c as i64).collect();
			let mut bad = 0usize;
			let mut first = String::new();
			for n in 0..num_neurons
			{
				let want = crate::controller_training::projected_address(
					&conns_i64[n * n_bits..(n + 1) * n_bits],
					&bits_bool,
					n_bits,
				) as u64;
				if want != got[n]
				{
					bad += 1;
					if first.is_empty()
					{
						first = format!("neuron {n}: cpu={want:#x} gpu={:#x}", got[n]);
					}
				}
			}
			results.push((
				tag,
				bad == 0,
				if bad == 0
				{
					format!("{num_neurons} neurons agree at n_bits={n_bits} ({label})")
				}
				else
				{
					format!("{bad}/{num_neurons} differ; first {first}")
				},
			));
		}
	}
	results
}

/// EXHAUSTIVE CPU/GPU parity for the beam solver's innermost cost term.
///
/// `nudge_distance` ranks every candidate address in section (a) of the bptt walk
/// (cost = QSR_DISTANCE_COST × nudge_distance + HAMMING × popcount + saturation). If the
/// GPU twin disagrees anywhere, the beam is silently reordered and the GPU walk trains on
/// different addresses than the CPU — no crash, no obviously wrong output, just worse
/// training. So it is proven over the WHOLE input space (4 cells × 2 targets × 6 modes =
/// 48 combinations), not sampled.
#[pyfunction]
pub fn run_controller_nudge_distance_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_nudge_distance_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	let t = match ControllerTrainer::new()
	{
		Ok(t) => t,
		Err(e) =>
		{
			results.push(("controller_nudge_distance_parity".to_string(), false, e));
			return results;
		}
	};
	let (mut cells, mut targets, mut modes) = (Vec::new(), Vec::new(), Vec::new());
	for mode in 0u8..6
	{
		for cell in 0u8..4
		{
			for tgt in 0u8..2
			{
				cells.push(cell);
				targets.push(tgt);
				modes.push(mode);
			}
		}
	}
	let n = cells.len() as u32;
	let (b_c, b_t, b_m) = (t.buf(&cells), t.buf(&targets), t.buf(&modes));
	let b_o = t.buf(&vec![0u32; cells.len()]);
	let b_n = t.device.new_buffer_with_data(
		&n as *const _ as *const _,
		mem::size_of::<u32>() as u64,
		MTLResourceOptions::StorageModeShared,
	);

	let cmd = t.queue.new_command_buffer();
	let enc = cmd.new_compute_command_encoder();
	enc.set_compute_pipeline_state(&t.nudge_dist_pipeline);
	for (i, b) in [&b_c, &b_t, &b_m, &b_o, &b_n].iter().enumerate()
	{
		enc.set_buffer(i as u64, Some(b), 0);
	}
	enc.dispatch_threads(
		MTLSize::new(n as u64, 1, 1),
		MTLSize::new(n.min(48) as u64, 1, 1),
	);
	enc.end_encoding();
	cmd.commit();
	cmd.wait_until_completed();
	if cmd.status() != MTLCommandBufferStatus::Completed
	{
		results.push((
			"controller_nudge_distance_parity".to_string(),
			false,
			format!("dispatch: {:?}", cmd.status()),
		));
		return results;
	}
	let got = unsafe { std::slice::from_raw_parts(b_o.contents() as *const u32, cells.len()) };

	let mut bad = Vec::new();
	for i in 0..cells.len()
	{
		let want = CellMode::of(modes[i]).nudge_distance(cells[i], targets[i] != 0) as u32;
		if want != got[i]
		{
			bad.push(format!(
				"(cell={} target={} mode={}) cpu={} gpu={}",
				cells[i], targets[i], modes[i], want, got[i]
			));
		}
	}
	results.push((
		"controller_nudge_distance_parity".to_string(),
		bad.is_empty(),
		if bad.is_empty()
		{
			format!("all {} (cell,target,mode) combinations agree", cells.len())
		}
		else
		{
			format!(
				"{} of {} disagree: {}",
				bad.len(),
				cells.len(),
				bad.join("; ")
			)
		},
	));
	results
}

/// CPU/GPU parity for the bptt walk's section (c) — the STATE-layer commit.
///
/// Section (c) is the half of the walk that had no GPU path at all: controller_train
/// already writes the OUTPUT layer into a resident table, but the state layer was a
/// read-only sorted export, so a GPU walk could not commit to it
/// (docs/gpu_solve_port_design.md). This proves the new controller_state_commit kernel
/// reproduces the CPU's cell function exactly, INCLUDING the read-modify-write ordering
/// that makes nudge order-sensitive.
///
/// Coverage: QUAD (±1 lattice nudge) and TERNARY + BINARY (direct set, last write wins).
/// Repeated addresses are generated ON PURPOSE — a commit list of distinct addresses
/// would pass under any ordering and could not detect a race.
#[pyfunction]
pub fn run_controller_state_commit_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_state_commit_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	let trainer = match ControllerTrainer::new()
	{
		Ok(t) => t,
		Err(e) =>
		{
			results.push(("controller_state_commit_parity".to_string(), false, e));
			return results;
		}
	};
	for &mode in &[2u8, 0u8, 3u8]
	{
		let tag = format!("state_commit_mode{mode}");
		let f = match build_parity_fixture_mode(0x5C0_0000u64, mode, None)
		{
			Ok(f) => f,
			Err(e) =>
			{
				results.push((tag, false, format!("fixture: {e}")));
				continue;
			}
		};
		let n_state = f.c.state_neurons_pub();
		let (_, _, sexp, _) = f.c.gpu_export();

		// Commits over a SMALL address pool so addresses repeat and the nudge lattice
		// is actually walked (QUAD needs repeats to move past one step).
		let mut rng = 0xC0FF_EE00_1234_5678u64;
		let mut next = || {
			rng ^= rng << 13;
			rng ^= rng >> 7;
			rng ^= rng << 17;
			rng
		};
		let commits: Vec<StateCommit> = (0..400)
			.map(|_| {
				let n = (next() % n_state as u64) as u32;
				StateCommit {
					genome: 0,
					neuron: n,
					addr: next() % 24, // tiny pool ⇒ heavy repetition
					target_true: next() % 2 == 0,
				}
			})
			.collect();

		// CPU reference: replay onto the fixture's controller via its own write path.
		// Not `mut`: write_state_cell_internal mutates through interior mutability.
		let cpu = f.c.clone();
		for c in &commits
		{
			let cur = cpu.state_cell(c.neuron as usize, c.addr);
			let nv = CellMode::of(mode).nudge_step(cur, c.target_true);
			cpu.write_state_cell_internal(c.neuron as usize, c.addr, nv);
		}

		let table = SlotTable::build(
			&[commits.len() as u64],
			n_state,
			Some(std::slice::from_ref(&sexp)),
		);
		let gpu = match trainer.state_commit(&table, &commits, 1, n_state, mode)
		{
			Ok(g) => g,
			Err(e) =>
			{
				results.push((tag, false, format!("dispatch: {e}")));
				continue;
			}
		};

		// Compare the cell FUNCTION, not the stored entry set. A cell nudged back to
		// EMPTY(2) reads identically to one that was never visited, and the CPU may
		// drop it while the GPU keeps a FINAL slot holding 2 — the same function, a
		// different representation. This is the convention the existing sweeps use and
		// that `output_cell`'s doc states outright; comparing entries instead makes the
		// test fail on a difference that does not exist.
		let mut mism = 0usize;
		let mut first = String::new();
		let mut checked = 0usize;
		for n in 0..n_state
		{
			let got: std::collections::HashMap<u64, u8> = gpu[n].iter().copied().collect();
			for addr in 0u64..24
			{
				let want = cpu.state_cell(n, addr); // miss → EMPTY
				let have = got
					.get(&addr)
					.copied()
					.unwrap_or(ram_core::neuron_memory::EMPTY_U8);
				checked += 1;
				// Compare the DECODED weight, which is what the controller actually
				// reads. Raw bytes can differ harmlessly: the CPU's sparse layer skips
				// storing a write equal to its mode default, so a BINARY FALSE write
				// leaves a MISS that reads EMPTY(2), while the GPU keeps a FINAL slot
				// holding 0 — and under BINARY cell_to_weight maps BOTH to 0.0
				// (neuron_memory.rs: `if cell == TRUE {1.0} else {0.0}`). Comparing
				// bytes would fail on a difference the substrate defines as none.
				// Under QUAD and TERNARY the weights stay distinct per cell state, so
				// this does not weaken those arms.
				let (wf, hf) = (
					crate::cell_mode::cell_weight(want, mode),
					crate::cell_mode::cell_weight(have, mode),
				);
				if wf != hf
				{
					mism += 1;
					if first.is_empty()
					{
						first =
							format!("neuron {n} addr {addr}: cpu cell={want} w={wf} vs gpu cell={have} w={hf}");
					}
				}
			}
		}
		results.push((
			tag,
			mism == 0,
			if mism == 0
			{
				format!(
					"{} commits, {checked} (neuron,addr) cell reads identical across {n_state} neurons",
					commits.len()
				)
			}
			else
			{
				format!("{mism}/{checked} cell reads differ; first {first}")
			},
		));
	}
	results
}

/// Fingerprint of a controller's WHOLE cell function — both layers, every planted
/// entry, order-independent. The GPU walk must reproduce this exactly, so it is the
/// comparison target the bptt port is written against.
fn memory_digest(c: &WnnController, n_state: usize, num_out: usize) -> u64
{
	// FNV-1a over a canonical (layer, neuron, addr, value) ordering. Entries come back
	// from a DashMap in arbitrary order, so they are SORTED first — otherwise the
	// digest would be nondeterministic for reasons that have nothing to do with the
	// walk, and the determinism assertion below would be measuring hash iteration.
	let mut h: u64 = 0xcbf2_9ce4_8422_2325;
	let mut feed = |v: u64| {
		for b in v.to_le_bytes()
		{
			h ^= b as u64;
			h = h.wrapping_mul(0x1000_0000_01b3);
		}
	};
	for (layer, n_neurons) in [(0u64, n_state), (1u64, num_out)]
	{
		for n in 0..n_neurons
		{
			let mut e = if layer == 0
			{
				c.state_entries(n)
			}
			else
			{
				c.output_entries(n)
			};
			e.sort_unstable();
			feed(layer);
			feed(n as u64);
			feed(e.len() as u64);
			for (addr, val) in e
			{
				feed(addr);
				feed(val as u64);
			}
		}
	}
	h
}

/// bptt window-walk reference sweep — the ACCEPTANCE GATE for the GPU port of the
/// controller's last CPU island (docs/gpu_solve_port_design.md).
///
/// Written BEFORE the kernel, deliberately. Today it has no GPU side to compare
/// against, so it pins the two properties the port depends on and would otherwise
/// discover the expensive way:
///
///   1. DETERMINISM. The same fixture walked twice must produce a bit-identical cell
///      function. If the CPU walk were not deterministic, bit-exact GPU parity would be
///      unachievable and the whole port premise is void. This is the precondition, and
///      nothing asserted it.
///   2. ORDER DEPENDENCE. Record d commits (c)/(d) and record d-1 then SOLVES against
///      the memory those commits changed. Walking the same records in a different order
///      must therefore yield a DIFFERENT cell function. That is the constraint forcing
///      the whole walk in-kernel rather than a per-record dispatch — so it is pinned
///      here, and a future "optimisation" that parallelises records will fail loudly.
///
/// When the GPU walk lands, add a third case per mode: run both, compare digests.
#[pyfunction]
pub fn run_controller_bptt_window_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	// Mode coverage mirrors SPLIT_TRAIN_PARITY_CASES: QUAD is the anchor, TERNARY and
	// BINARY exercise the mode-aware plant/decode paths. BINARY takes the antagonist
	// decode (its default and its only legal one).
	for &(mode, decode) in &[(2u8, None::<u8>), (0u8, None), (3u8, Some(1u8))]
	{
		let tag = format!("bptt_window_mode{mode}");
		let f = match build_parity_fixture_mode(0xB971_0000u64, mode, decode)
		{
			Ok(f) => f,
			Err(e) =>
			{
				results.push((tag, false, format!("fixture: {e}")));
				continue;
			}
		};
		let n_state = f.c.state_neurons_pub();
		let num_out = f.num_out;

		// Walk one episode's records, twice, from the SAME starting controller.
		let walk = |rev: bool| -> (u64, usize, usize) {
			let mut c = f.c.clone();
			let (mut g, mut a, mut t, mut p) = (
				f.cpu_g[0].clone(),
				f.cpu_a[0].clone(),
				f.cpu_t[0].clone(),
				f.cpu_p[0].clone(),
			);
			if rev
			{
				g.reverse();
				a.reverse();
				t.reverse();
				p.reverse();
			}
			let (sw, ow) = c.bptt_train_window(
				g, a, t, p, 4, true, false, None, 0.0, None, false, 0.0, None, None, None
			);
			(memory_digest(&c, n_state, num_out), sw, ow)
		};

		let (d1, sw1, ow1) = walk(false);
		let (d2, sw2, ow2) = walk(false);
		results.push((
			format!("{tag}_deterministic"),
			d1 == d2 && sw1 == sw2 && ow1 == ow2,
			format!("digest {d1:#018x} vs {d2:#018x}, writes s={sw1}/{sw2} o={ow1}/{ow2}"),
		));

		// A walk that wrote nothing would make every other assertion here vacuous.
		results.push((
			format!("{tag}_writes_something"),
			ow1 > 0,
			format!("state_writes={sw1} output_writes={ow1} (output must be >0)"),
		));

		// THE PORT'S ACCEPTANCE GATE (ABI 35): the same window walked by the GPU-resident
		// walk (controller_bptt_walk) must produce an IDENTICAL cell function and write
		// counts. The production-shape / multi-window / whole-dagger_train sweeps live in
		// abi35_tests; this keeps the gate on the historical fixture too.
		#[cfg(target_os = "macos")]
		{
			let mut planner = f.c.clone();
			let plan = planner.bptt_prepare_checked(
				&f.cpu_g[0], &f.cpu_a[0], &f.cpu_t[0], &f.cpu_p[0], true, None, 0.0, None, None, None,
			);
			let mut g = f.c.clone();
			let r = match plan
			{
				Some(p) => crate::bptt_walk_gpu::walk_plans_gpu_with(&mut g, std::slice::from_ref(&p), 4, false, 256),
				None => Err("empty plan".to_string()),
			};
			let ok = matches!(r, Ok((sw, ow)) if sw == sw1 && ow == ow1) && memory_digest(&g, n_state, num_out) == d1;
			results.push((
				format!("{tag}_gpu_walk_matches_cpu"),
				ok,
				format!("gpu {r:?} digest {:#018x} vs cpu {d1:#018x}, writes s={sw1} o={ow1}", memory_digest(&g, n_state, num_out)),
			));
		}

		let (d_rev, _, _) = walk(true);
		results.push((
			format!("{tag}_order_dependent"),
			d_rev != d1,
			format!(
				"forward {d1:#018x} vs reversed {d_rev:#018x} — these MUST differ: \
			         record d's commits are read by record d-1's solve, which is why the \
			         GPU port cannot dispatch per record"
			),
		));
	}
	results
}

/// final state + output memory must agree cell-for-cell. This composes the four
/// parity-gated phases (record, scan, resolve, train_seeded) into one round loop;
/// passing it retires the CPU path to the parity oracle.
#[pyfunction]
pub fn run_controller_split_train_loop_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_split_train_loop_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	// coarse_target>0 keeps BOTH sides on the coarse scan path (the parity-proven
	// twin); larger targets coarsen harder → surface conflicts → exercise planting
	// + output retrain across the full loop. Every case must PLANT (split_parity_salt
	// picks a planting fixture per coarse target); a non-planting case fails.
	// Modes: QUAD(2) is the bit-identical anchor across all 4 configs; TERNARY(0)
	// and BINARY(3) each get one selective + one non-selective config (split-trainer
	// T/B support, Luiz 12/07/2026 — plant_cell + mode-aware retrain must twin).
	for &(selective, coarse_target, mode, decode) in SPLIT_TRAIN_PARITY_CASES
	{
		match controller_split_train_loop_parity_once(selective, coarse_target, split_parity_salt(coarse_target), mode, decode) {
			Ok((s_mism, o_mism, planted, s_addr, o_addr)) => {
				let dec = match decode { Some(1) => "antagonist", Some(0) => "cumulative", _ => "mode-default" };
				let name = format!("controller_split_train_loop_parity(selective={selective}, coarse={coarse_target}, mode={mode}, decode={dec})");
				// A case that plants nothing compares two empty memories — it cannot
				// fail. Until 06/11/2026 the coarse 12/16 cases did exactly that.
				results.push((name, s_mism == 0 && o_mism == 0 && planted > 0 && o_addr > 0, format!(
					"planted={planted}, state_addrs={s_addr} state_mismatch={s_mism}, output_addrs={o_addr} output_mismatch={o_mism}")));
			}
			Err(e) => results.push((format!("controller_split_train_loop_parity(selective={selective}, coarse={coarse_target}, mode={mode}, decode={decode:?})"), false, e)),
		}
	}
	results
}

/// The split-parity fixture salt per coarse target. The coarse 12/16 cases used the
/// bare 0xF0_0DAE ^ coarse<<8 salt and planted NOTHING (a vacuous pass, found
/// 06/11/2026); these are the first planting salts of that family (k << 20).
pub(crate) fn split_parity_salt(coarse_target: usize) -> u64
{
	let k: u64 = match coarse_target
	{
		12 => 1,
		16 => 3,
		_ => 0,
	};
	0xF0_0DAEu64 ^ ((coarse_target as u64) << 8) ^ (k << 20)
}

fn controller_split_train_loop_parity_once(
	selective: bool,
	coarse_target: usize,
	salt: u64,
	memory_mode: u8,
	output_decode: Option<u8>,
) -> Result<(usize, usize, usize, usize, usize), String>
{
	controller_split_train_loop_parity_variant(selective, coarse_target, salt, memory_mode, output_decode, FixtureVariant::Legacy)
}

pub(crate) fn controller_split_train_loop_parity_variant(
	selective: bool,
	coarse_target: usize,
	salt: u64,
	memory_mode: u8,
	output_decode: Option<u8>,
	variant: FixtureVariant,
) -> Result<(usize, usize, usize, usize, usize), String>
{
	// Loosened clean_gain/accum_corr (vs production 0.999/0.9) so the synthetic
	// random fixture actually plants latches/counters/bidir chains — exercising the
	// full resolve+retrain machinery the parity must cover. Parity is threshold-
	// agnostic (it's the same decision both sides).
	let (tau, clean_gain, accum_corr, max_rounds, k_start) = (0.1f32, 0.7f32, 0.6f32, 6usize, 1usize);
	// Two identical controllers from the same deterministic fixture seed.
	let f_cpu = build_parity_fixture_variant(salt, memory_mode, output_decode, variant)?;
	let f_gpu = build_parity_fixture_variant(salt, memory_mode, output_decode, variant)?;
	let mut c_cpu = f_cpu.c;
	let c_gpu = f_gpu.c;
	let (num_motors, levels, n_state, ..) = c_gpu.gpu_dims();
	let num_out = num_motors * levels;

	// GPU loop (reads/writes c_gpu via interior mutability + resolve apply-back).
	let trainer = ControllerTrainer::new()?;
	let batch = TrainBatch {
		ep_base: &f_gpu.ep_base,
		ep_count: &f_gpu.ep_count,
		step_base: &f_gpu.step_base,
		step_count: &f_gpu.step_count,
		gyros: &f_gpu.gyros,
		accels: &f_gpu.accels,
		targets: &f_gpu.targets,
		pid_pwms: &f_gpu.pids,
		init_q: &f_gpu.init_q,
		vert_obs: &f_gpu.vert_obs,
		horiz_obs: &f_gpu.horiz_obs,
		pwm_dev: &f_gpu.pwm_dev,
		att_up: &f_gpu.att_up,
		dhat_rec: &vec![0.0f32; f_gpu.gyros.len()],
		cas_rec: &vec![0.0f32; f_gpu.gyros.len() * 2],
		abp_rec: &vec![0.0f32; f_gpu.gyros.len() / 3 * 2],
		yh_rec: &vec![0.0f32; f_gpu.gyros.len() / 3],
		rerr_rec: &[],
		selective,
		target_rpy: [0.0, 0.0, 0.0],
	};
	let (_rr, _cf, planted, _pr) = trainer.split_train_loop_gpu(
		&c_gpu,
		&batch,
		tau,
		clean_gain,
		accum_corr,
		max_rounds,
		k_start,
		coarse_target,
	)?;

	// CPU reference loop.
	let _ = c_cpu.split_train_loop(
		f_cpu.cpu_g,
		f_cpu.cpu_a,
		f_cpu.cpu_t,
		f_cpu.cpu_p,
		tau,
		clean_gain,
		accum_corr,
		max_rounds,
		k_start,
		coarse_target,
		selective,
		vec![],
		f_cpu.cpu_obs,
	);

	// Compare STATE memory (cell function over union of touched addresses per neuron).
	let mut s_mism = 0usize;
	let mut s_addr = 0usize;
	for n in 0..n_state
	{
		let mut all: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
		for (a, _) in c_cpu.state_entries(n)
		{
			all.insert(a);
		}
		for (a, _) in c_gpu.state_entries(n)
		{
			all.insert(a);
		}
		s_addr += all.len();
		for a in all
		{
			if c_cpu.state_cell(n, a) != c_gpu.state_cell(n, a)
			{
				s_mism += 1;
			}
		}
	}
	// Compare OUTPUT memory.
	let mut o_mism = 0usize;
	let mut o_addr = 0usize;
	for n in 0..num_out
	{
		let mut all: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
		for (a, _) in c_cpu.output_entries(n)
		{
			all.insert(a);
		}
		for (a, _) in c_gpu.output_entries(n)
		{
			all.insert(a);
		}
		o_addr += all.len();
		for a in all
		{
			if c_cpu.output_cell(n, a) != c_gpu.output_cell(n, a)
			{
				o_mism += 1;
			}
		}
	}
	Ok((s_mism, o_mism, planted, s_addr, o_addr))
}

/// PyO3: bit-exact parity for the GPU controller_record kernel (P2) vs CPU
/// split_record — compares out_ins, state_ins, and pwm per record.
#[pyfunction]
pub fn run_controller_record_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_record_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_record_parity_once()
	{
		Ok((records, mism_out, mism_state, mism_pwm)) =>
		{
			let ok = mism_out == 0 && mism_state == 0 && mism_pwm == 0;
			results.push(("controller_record_parity".to_string(), ok, format!(
				"records={records}, out_ins_mismatch={mism_out}, state_ins_mismatch={mism_state}, pwm_mismatch={mism_pwm}")));
		}
		Err(e) => results.push(("controller_record_parity".to_string(), false, e)),
	}
	results
}

fn controller_record_parity_once() -> Result<(usize, usize, usize, usize), String>
{
	let f = build_parity_fixture(0x5EC0_0DE5u64)?;
	let mut c = f.c;

	// GPU records (reads frozen state).
	let trainer = ControllerTrainer::new()?;
	let batch = TrainBatch {
		ep_base: &f.ep_base,
		ep_count: &f.ep_count,
		step_base: &f.step_base,
		step_count: &f.step_count,
		gyros: &f.gyros,
		accels: &f.accels,
		targets: &f.targets,
		pid_pwms: &f.pids,
		init_q: &f.init_q,
		vert_obs: &f.vert_obs,
		horiz_obs: &f.horiz_obs,
		pwm_dev: &f.pwm_dev,
		att_up: &f.att_up,
		dhat_rec: &vec![0.0f32; f.gyros.len()],
		cas_rec: &vec![0.0f32; f.gyros.len() * 2],
		abp_rec: &vec![0.0f32; f.gyros.len() / 3 * 2],
		yh_rec: &vec![0.0f32; f.gyros.len() / 3],
		rerr_rec: &[],
		selective: false,
		target_rpy: [0.0, 0.0, 0.0],
	};
	let gpu = trainer.record(&[&c], &batch)?;

	// CPU reference.
	let (cpu_out_ins, cpu_pwms, cpu_state_flat, state_len) = c.split_record_pub(
		f.cpu_g.clone(),
		f.cpu_a.clone(),
		f.cpu_t.clone(),
		f.cpu_p.clone(),
		Some(&f.cpu_obs),
	);

	let records = gpu.len();
	if records != cpu_out_ins.len()
	{
		return Err(format!(
			"record count mismatch: gpu={records} cpu={}",
			cpu_out_ins.len()
		));
	}
	let (mut mism_out, mut mism_state, mut mism_pwm) = (0usize, 0usize, 0usize);
	for r in 0..records
	{
		let (g_out, g_state, g_pwm) = &gpu[r];
		if *g_out != cpu_out_ins[r]
		{
			mism_out += 1;
		}
		// cpu_state_flat is packed (u32 words); the GPU reads back per-bit bools.
		// Compare bit-for-bit — same test as the old slice equality, just across
		// the two representations.
		if (0..state_len)
			.any(|b| g_state[b] != crate::controller_split::sif_bit(&cpu_state_flat, r, state_len, b))
		{
			mism_state += 1;
		}
		for m in 0..4
		{
			if (g_pwm[m] - cpu_pwms[r][m]).abs() > 1e-6
			{
				mism_pwm += 1;
				break;
			}
		}
	}
	Ok((records, mism_out, mism_state, mism_pwm))
}

/// PyO3: bit-exact parity for the GPU controller_scan (P2b) vs CPU
/// scan_conflicts_coarse. Two cases: (A) single-word key with adaptive
/// coarsening, (B) multi-word key (out_input_len > 64). Compares chosen_k and the
/// SET of conflicts (keyed by ascending-instance tuple, with matching spread) —
/// set comparison is required because both sides sort by descending spread and
/// inherit HashMap tie order, so a strict sequence compare would be flaky.
#[pyfunction]
pub fn run_controller_scan_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_scan_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	for (case, label) in [(0u32, "single_word"), (1u32, "multi_word")]
	{
		match controller_scan_parity_once(case)
		{
			Ok((cpu_k, gpu_k, n_conf, mism)) =>
			{
				let ok = cpu_k == gpu_k && mism == 0;
				results.push((
					format!("controller_scan_parity({label})"),
					ok,
					format!("cpu_k={cpu_k}, gpu_k={gpu_k}, conflicts={n_conf}, mismatches={mism}"),
				));
			}
			Err(e) => results.push((format!("controller_scan_parity({label})"), false, e)),
		}
	}
	results
}

/// Deterministic synthetic record fixture for the scan parity test. Returns
/// (out_ins, pwms, bpf, num_features, frame_bits, tau, target_min). Case 0:
/// random records, single-word key, forces the adaptive-k coarsening loop.
/// Case 1: planted groups of identical out_in (88-bit → 2 key words) with split
/// PWM → conflicts at k=bpf, exercising the multi-word claim/grouping.
fn build_scan_fixture(
	case: u32,
) -> (
	Vec<Vec<bool>>,
	Vec<[f32; 4]>,
	usize,
	usize,
	usize,
	f32,
	usize,
)
{
	let mut rng = 0xC0FFEEu64 ^ (case as u64).wrapping_mul(0x9E3779B97F4A7C15);
	if case == 0
	{
		let (num_features, bpf, n_state) = (4usize, 4usize, 4usize);
		let frame_bits = num_features * bpf; // 16
		let total = frame_bits + n_state; // 20
		let (mut out_ins, mut pwms) = (Vec::new(), Vec::new());
		for _ in 0..300usize
		{
			out_ins.push((0..total).map(|_| xf(&mut rng) < 0.5).collect());
			pwms.push([xf(&mut rng), xf(&mut rng), xf(&mut rng), xf(&mut rng)]);
		}
		(out_ins, pwms, bpf, num_features, frame_bits, 0.4f32, 8usize)
	}
	else
	{
		let (num_features, bpf, n_state) = (8usize, 8usize, 24usize);
		let frame_bits = num_features * bpf; // 64
		let total = frame_bits + n_state; // 88 → 2 key words at k=8
		let (mut out_ins, mut pwms) = (Vec::new(), Vec::new());
		for _ in 0..12
		{
			// 12 conflict groups
			let oi: Vec<bool> = (0..total).map(|_| xf(&mut rng) < 0.5).collect();
			for r in 0..4
			{
				out_ins.push(oi.clone());
				let lvl = if r < 2 { 0.1f32 } else { 0.9f32 }; // motor-0 spread ≈ 0.8 > tau
				pwms.push([lvl, xf(&mut rng), xf(&mut rng), xf(&mut rng)]);
			}
		}
		for _ in 0..100
		{
			// singleton noise
			out_ins.push((0..total).map(|_| xf(&mut rng) < 0.5).collect());
			pwms.push([xf(&mut rng), xf(&mut rng), xf(&mut rng), xf(&mut rng)]);
		}
		(out_ins, pwms, bpf, num_features, frame_bits, 0.5f32, 5usize)
	}
}

fn controller_scan_parity_once(case: u32) -> Result<(usize, usize, usize, usize), String>
{
	let (out_ins, pwms, bpf, num_features, frame_bits, tau, target_min) = build_scan_fixture(case);

	let trainer = ControllerTrainer::new()?;
	let (gpu_conf, gpu_k) = trainer.scan(
		&out_ins,
		&pwms,
		tau,
		bpf,
		num_features,
		frame_bits,
		target_min,
	)?;
	let (cpu_conf, cpu_k) = crate::controller_split::scan_conflicts_coarse(
		&out_ins,
		&pwms,
		tau,
		bpf,
		num_features,
		frame_bits,
		target_min,
	);

	// Canonical set keyed by ascending-instance tuple → (spread bits exact f32,
	// coarse key). Including out_in validates the GPU-side coarse_key reconstruction,
	// not just the bucketing — a wrong key would still group identically here but
	// reconstruct a different bucket signature.
	let cpu_set: std::collections::HashMap<Vec<usize>, (u32, Vec<bool>)> = cpu_conf
		.iter()
		.map(|c| (c.instances.clone(), (c.spread.to_bits(), c.out_in.clone())))
		.collect();
	let gpu_set: std::collections::HashMap<Vec<usize>, (u32, Vec<bool>)> = gpu_conf
		.iter()
		.map(|c| (c.instances.clone(), (c.spread.to_bits(), c.out_in.clone())))
		.collect();

	let mut mism = 0usize;
	for (inst, sp) in &cpu_set
	{
		if gpu_set.get(inst) != Some(sp)
		{
			mism += 1;
		}
	}
	for (inst, sp) in &gpu_set
	{
		if cpu_set.get(inst) != Some(sp)
		{
			mism += 1;
		}
	}
	Ok((cpu_k, gpu_k, cpu_conf.len(), mism))
}

/// PyO3: bit-exact parity for the GPU controller_sep_walk (P3 Type-1) vs CPU
/// discriminative_walk. Builds synthetic conflicts over a deterministic record
/// stream and compares the best Separator per conflict (bit, lag, gain bits,
/// high_on, and None-vs-Some).
#[pyfunction]
pub fn run_controller_sep_walk_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_sep_walk_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_sep_walk_parity_once()
	{
		Ok((n_conf, n_some, mism)) =>
		{
			results.push((
				"controller_sep_walk_parity".to_string(),
				mism == 0,
				format!("conflicts={n_conf}, separators_found={n_some}, mismatches={mism}"),
			));
		}
		Err(e) => results.push(("controller_sep_walk_parity".to_string(), false, e)),
	}
	results
}

fn controller_sep_walk_parity_once() -> Result<(usize, usize, usize), String>
{
	let mut rng = 0x5E9A_5EA70123u64 ^ 0x9E3779B97F4A7C15u64;
	let (e_count, t_steps, sil, num_bits, n_conf) = (6usize, 40usize, 24usize, 16usize, 20usize);
	let r = e_count * t_steps;

	// Episode-major record stream: ep_of/step_of/ep_start.
	let ep_of: Vec<usize> = (0..r).map(|rec| rec / t_steps).collect();
	let step_of: Vec<usize> = (0..r).map(|rec| rec % t_steps).collect();
	let ep_start: Vec<usize> = (0..e_count).map(|ep| ep * t_steps).collect();

	let state_ins_bools: Vec<bool> = (0..r * sil).map(|_| xf(&mut rng) < 0.5).collect();
	let state_ins_flat = crate::controller_split::pack_sif(&state_ins_bools, sil);
	let pwms: Vec<[f32; 4]> = (0..r)
		.map(|_| {
			[
				xf(&mut rng),
				xf(&mut rng) * 2.0 - 1.0,
				xf(&mut rng) * 2.0 - 1.0,
				xf(&mut rng) * 2.0 - 1.0,
			]
		})
		.collect();
	let candidate_bits: Vec<usize> = (0..num_bits).collect();

	// Synthetic conflicts: 4..12 instances each, steps in [5, T) so max_lag ≥ 5.
	let (mut conflicts, mut labels, mut max_lags) = (Vec::new(), Vec::new(), Vec::new());
	for _ in 0..n_conf
	{
		let m = 4 + (xs(&mut rng) % 9) as usize;
		let insts: Vec<usize> = (0..m)
			.map(|_| {
				let ep = (xs(&mut rng) % e_count as u64) as usize;
				let step = 5 + (xs(&mut rng) % (t_steps as u64 - 5)) as usize;
				ep * t_steps + step
			})
			.collect();
		let labs = crate::controller_split::label_high_low(&insts, &pwms);
		let ml = insts.iter().map(|&i| step_of[i]).min().unwrap_or(0).min(48);
		conflicts.push(insts);
		labels.push(labs);
		max_lags.push(ml);
	}

	// GPU.
	let trainer = ControllerTrainer::new()?;
	let gpu = trainer.sep_walk(
		&conflicts,
		&labels,
		&ep_of,
		&step_of,
		&ep_start,
		&state_ins_flat,
		sil,
		&candidate_bits,
		&max_lags,
	)?;

	// CPU reference, per conflict.
	let mut mism = 0usize;
	let mut n_some = 0usize;
	for ci in 0..n_conf
	{
		let cpu = crate::controller_split::discriminative_walk(
			&conflicts[ci],
			&labels[ci],
			&ep_of,
			&step_of,
			&ep_start,
			&state_ins_flat,
			sil,
			&candidate_bits,
			max_lags[ci],
		);
		if cpu.is_some()
		{
			n_some += 1;
		}
		let eq = match (&cpu, &gpu[ci])
		{
			(None, None) => true,
			(Some(a), Some(b)) =>
			{
				a.bit == b.bit
					&& a.lag == b.lag
					&& a.gain.to_bits() == b.gain.to_bits()
					&& a.high_on == b.high_on
			}
			_ => false,
		};
		if !eq
		{
			mism += 1;
		}
	}
	Ok((n_conf, n_some, mism))
}

/// PyO3: bit-exact parity for the GPU controller_sep_counts + host pearson (P3
/// Type-2) vs CPU detect_accumulator AND detect_accumulator_bidir. Compares the
/// best Accumulator (bit, up, corr bits) and BidirAccumulator (up, dn, corr bits)
/// per conflict, plus None-vs-Some.
#[pyfunction]
pub fn run_controller_accumulator_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_accumulator_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_accumulator_parity_once()
	{
		Ok((n_conf, n_inc, n_bid, mism_inc, mism_bid)) =>
		{
			let ok = mism_inc == 0 && mism_bid == 0;
			results.push(("controller_accumulator_parity".to_string(), ok, format!(
				"conflicts={n_conf}, inc_found={n_inc}, bidir_found={n_bid}, inc_mismatch={mism_inc}, bidir_mismatch={mism_bid}")));
		}
		Err(e) => results.push(("controller_accumulator_parity".to_string(), false, e)),
	}
	results
}

fn controller_accumulator_parity_once() -> Result<(usize, usize, usize, usize, usize), String>
{
	let mut rng = 0xACC0_11DE_5EED_0001u64 ^ 0x9E3779B97F4A7C15u64;
	let (e_count, t_steps, sil, num_bits, n_conf) = (6usize, 40usize, 24usize, 12usize, 20usize);
	let r = e_count * t_steps;

	let ep_of: Vec<usize> = (0..r).map(|rec| rec / t_steps).collect();
	let step_of: Vec<usize> = (0..r).map(|rec| rec % t_steps).collect();
	let ep_start: Vec<usize> = (0..e_count).map(|ep| ep * t_steps).collect();
	let state_ins_bools: Vec<bool> = (0..r * sil).map(|_| xf(&mut rng) < 0.5).collect();
	let state_ins_flat = crate::controller_split::pack_sif(&state_ins_bools, sil);
	let pwms: Vec<[f32; 4]> = (0..r)
		.map(|_| {
			[
				xf(&mut rng),
				xf(&mut rng) * 2.0 - 1.0,
				xf(&mut rng) * 2.0 - 1.0,
				xf(&mut rng) * 2.0 - 1.0,
			]
		})
		.collect();
	let candidate_bits: Vec<usize> = (0..num_bits).collect();

	let (mut conflicts, mut scalars, mut max_lags) = (Vec::new(), Vec::new(), Vec::new());
	for _ in 0..n_conf
	{
		let m = 4 + (xs(&mut rng) % 9) as usize;
		let insts: Vec<usize> = (0..m)
			.map(|_| {
				let ep = (xs(&mut rng) % e_count as u64) as usize;
				let step = 5 + (xs(&mut rng) % (t_steps as u64 - 5)) as usize;
				ep * t_steps + step
			})
			.collect();
		// disagreeing motor = max-spread motor (mirrors split_resolve_conflict).
		let (mut best_m, mut best_s) = (0usize, -1.0f32);
		for mo in 0..4
		{
			let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
			for &i in &insts
			{
				lo = lo.min(pwms[i][mo]);
				hi = hi.max(pwms[i][mo]);
			}
			if hi - lo > best_s
			{
				best_s = hi - lo;
				best_m = mo;
			}
		}
		let scalar: Vec<f32> = insts.iter().map(|&i| pwms[i][best_m]).collect();
		let ml = insts.iter().map(|&i| step_of[i]).min().unwrap_or(0).min(48);
		conflicts.push(insts);
		scalars.push(scalar);
		max_lags.push(ml);
	}

	let trainer = ControllerTrainer::new()?;
	let gpu = trainer.accumulator_search(
		&conflicts,
		&scalars,
		&ep_of,
		&step_of,
		&ep_start,
		&state_ins_flat,
		sil,
		&candidate_bits,
		&max_lags,
		true,
	)?;

	let (mut n_inc, mut n_bid, mut mism_inc, mut mism_bid) = (0usize, 0usize, 0usize, 0usize);
	for ci in 0..n_conf
	{
		let cpu_acc = crate::controller_split::detect_accumulator(
			&conflicts[ci],
			&scalars[ci],
			&ep_of,
			&step_of,
			&ep_start,
			&state_ins_flat,
			sil,
			&candidate_bits,
			max_lags[ci],
		);
		let cpu_bid = crate::controller_split::detect_accumulator_bidir(
			&conflicts[ci],
			&scalars[ci],
			&ep_of,
			&step_of,
			&ep_start,
			&state_ins_flat,
			sil,
			&candidate_bits,
			max_lags[ci],
		);
		if cpu_acc.is_some()
		{
			n_inc += 1;
		}
		if cpu_bid.is_some()
		{
			n_bid += 1;
		}
		let (g_acc, g_bid) = &gpu[ci];
		let acc_eq = match (&cpu_acc, g_acc)
		{
			(None, None) => true,
			(Some(a), Some(b)) => a.bit == b.bit && a.up == b.up && a.corr.to_bits() == b.corr.to_bits(),
			_ => false,
		};
		let bid_eq = match (&cpu_bid, g_bid)
		{
			(None, None) => true,
			(Some(a), Some(b)) => a.up == b.up && a.dn == b.dn && a.corr.to_bits() == b.corr.to_bits(),
			_ => false,
		};
		if !acc_eq
		{
			mism_inc += 1;
		}
		if !bid_eq
		{
			mism_bid += 1;
		}
	}
	Ok((n_conf, n_inc, n_bid, mism_inc, mism_bid))
}

/// PyO3: bit-exact parity for the GPU controller_plant_latch (P4) vs CPU
/// split_plant_latch. Compares the planted neuron and the cell FUNCTION over every
/// touched state address, for both high_on directions.
#[pyfunction]
pub fn run_controller_plant_latch_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_plant_latch_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	for high_on in [false, true]
	{
		match controller_plant_latch_parity_once(high_on)
		{
			Ok((addrs, cpu_cells, mism)) =>
			{
				results.push((
					format!("controller_plant_latch_parity(high_on={high_on})"),
					mism == 0,
					format!("addresses={addrs}, cpu_nonempty_cells={cpu_cells}, mismatches={mism}"),
				));
			}
			Err(e) => results.push((
				format!("controller_plant_latch_parity(high_on={high_on})"),
				false,
				e,
			)),
		}
	}
	results
}

fn controller_plant_latch_parity_once(high_on: bool) -> Result<(usize, usize, usize), String>
{
	controller_plant_latch_parity_at(high_on, 12)
}

fn controller_plant_latch_parity_at(high_on: bool, sbpn: usize) -> Result<(usize, usize, usize), String>
{
	let (num_motors, levels, n_state, obpn, bpf, window) =
		(4usize, 8usize, 8usize, 12usize, 4usize, 4usize);
	let num_features = 9usize;
	let frame_bits = num_features * bpf; // 36
	let sensor_window = window * frame_bits; // 144
	let state_input_len = sensor_window + n_state; // 152
	let total_out_in = frame_bits + n_state; // 44
	let num_out = num_motors * levels;
	let trigger = 5usize;
	let self0 = sensor_window; // neuron 0's self bit = 144

	let mut rng = 0x9E3779B97F4A7C15u64 ^ (high_on as u64).wrapping_mul(0xD1B54A32D192ED03);
	let thresholds: Vec<f32> = (0..num_features * bpf)
		.map(|_| xf(&mut rng) - 0.5)
		.collect();

	// Neuron 0 observes trigger@pos0 + self@pos1 (the ONLY qualifying neuron);
	// neurons 1.. use a band [50,152) that excludes the trigger bit.
	let mut state_conns = vec![0i64; n_state * sbpn];
	state_conns[0] = trigger as i64;
	state_conns[1] = self0 as i64;
	for i in 2..sbpn
	{
		state_conns[i] = (20 + i) as i64;
	}
	for c in 1..n_state
	{
		for i in 0..sbpn
		{
			state_conns[c * sbpn + i] = (50 + ((c * sbpn + i) % (state_input_len - 50))) as i64;
		}
	}
	let output_conns: Vec<i64> = (0..num_out * obpn)
		.map(|_| (xs(&mut rng) % total_out_in as u64) as i64)
		.collect();

	let c = WnnController::new(
		num_motors,
		levels,
		bpf,
		window,
		n_state,
		sbpn,
		obpn,
		thresholds,
		state_conns,
		output_conns,
		false,
		0.1,
		0.95,
		1.0,
		false,
		false,
		false,
		false,
		true,
		false,
		false,
		false,
		0.99,
		1.0,
		0.001,
		true,
		1,    // action_repeat: parity fixtures stay at N=1 (bit-identical anchor)
		2,    // memory_mode: parity fixtures are QUAD (bit-identical anchor)
		None, // output_decode: default for the mode — fixtures must not move
		None,
		0.05,
		false,
		0.30, // dhat_b/ff: observer OFF for fixtures (bit-identical anchor)
		false,
		false,
		false, // stage-1 vertical channel OFF
		false,
		false, // stage-2 horizontal channel OFF
		false, // output_full_window OFF (legacy layout)
		1,     // frame_stride = 1 (legacy every-step window)
		1.0,   // delta_label_scale = 1 (legacy label)
		false, // dagger_label_delta OFF (legacy absolute label)
		false, 2.0, 0.1, // obs_att_estimator OFF (ABI 32)
		None, // ctbr OFF (ABI 38: the motor-level controller)
		false, None, None, false, false, false, None, false, None,
		None, // obs_yaw_lead (ABI 64)
		false, false, // obs_vel_err_xy, obs_acc_ref_xy (CTRL-101, ABI 78)
		None, Vec::new(), false, // obs_pos_err_xy_i, obs_outer_twins (CTRL-131/132, ABI 86), obs_thrust_err (CTRL-144 B, ABI 88)
	)
	.map_err(|e| format!("{e}"))?;

	// Synthetic state-layer input records (the scan source for visited bases).
	let num_records = 200usize;
	let sif_bools: Vec<bool> = (0..num_records * state_input_len)
		.map(|_| xf(&mut rng) < 0.5)
		.collect();
	let sif = crate::controller_split::pack_sif(&sif_bools, state_input_len);

	// GPU plant (reads records, writes the latch cells).
	let trainer = ControllerTrainer::new()?;
	let used = vec![false; n_state];
	let (gpu_n, gpu_cells) =
		trainer.plant_latch(&c, &sif, state_input_len, trigger, high_on, &used)?;

	// CPU reference (mutates state_memory).
	let cpu_n = c.split_plant_latch_pub(trigger, high_on, &sif, state_input_len);
	if gpu_n != cpu_n
	{
		return Err(format!(
			"planted-neuron mismatch: gpu={gpu_n:?} cpu={cpu_n:?}"
		));
	}
	let n = cpu_n.ok_or_else(|| "no neuron planted".to_string())?;

	// Compare the cell FUNCTION over the union of touched addresses (miss → EMPTY=2).
	let cpu_entries = c.state_entries(n);
	let cpu_cells = cpu_entries.iter().filter(|&&(_, v)| v != 2).count();
	let mut all: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
	for &(a, _) in &gpu_cells
	{
		all.insert(a);
	}
	for &(a, _) in &cpu_entries
	{
		all.insert(a);
	}
	let gpu_map: std::collections::HashMap<u64, u8> = gpu_cells.iter().copied().collect();
	let mut mism = 0usize;
	for a in &all
	{
		let gv = *gpu_map.get(a).unwrap_or(&2u8);
		let cv = c.state_cell(n, *a);
		if gv != cv
		{
			mism += 1;
		}
	}
	Ok((all.len(), cpu_cells, mism))
}

/// PyO3: bit-exact parity for the GPU controller_plant_table COUNTER path (P4) vs
/// CPU split_install_counter. Wires a 3-level increment chain (neurons 0,1,2 observe
/// trigger + self + lower) and compares the planted chain + per-neuron cell function.
#[pyfunction]
pub fn run_controller_plant_counter_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_plant_counter_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_plant_counter_parity_once()
	{
		Ok((levels, addrs, mism)) =>
		{
			results.push((
				"controller_plant_counter_parity".to_string(),
				mism == 0,
				format!("chain_levels={levels}, addresses={addrs}, mismatches={mism}"),
			));
		}
		Err(e) => results.push(("controller_plant_counter_parity".to_string(), false, e)),
	}
	results
}

fn controller_plant_counter_parity_once() -> Result<(usize, usize, usize), String>
{
	let (num_motors, levels, n_state, sbpn, obpn, bpf, window) =
		(4usize, 8usize, 8usize, 12usize, 12usize, 4usize, 4usize);
	let num_features = 9usize;
	let frame_bits = num_features * bpf; // 36
	let sensor_window = window * frame_bits; // 144
	let state_input_len = sensor_window + n_state; // 152
	let total_out_in = frame_bits + n_state;
	let num_out = num_motors * levels;
	let trigger = 5usize;

	let mut rng = 0xC0117E20F1A57u64 ^ 0x9E3779B97F4A7C15u64;
	let thresholds: Vec<f32> = (0..num_features * bpf)
		.map(|_| xf(&mut rng) - 0.5)
		.collect();

	// 3-level increment chain. Neuron k observes trigger@0, lower@1 (self of k-1, or
	// trigger for k=0), self@2; neurons 3.. avoid the trigger so the chain is exactly
	// [0,1,2]. self(k)=sensor_window+k; lower(k>0)=sensor_window+(k-1).
	let mut state_conns = vec![0i64; n_state * sbpn];
	let set = |sc: &mut [i64], c: usize, vals: &[i64]| {
		for (i, &v) in vals.iter().enumerate()
		{
			sc[c * sbpn + i] = v;
		}
		for i in vals.len()..sbpn
		{
			sc[c * sbpn + i] = (60 + c * sbpn + i) as i64;
		} // fillers (<152, ≠5)
	};
	set(
		&mut state_conns,
		0,
		&[trigger as i64, (sensor_window) as i64],
	); // n0: trig, self144
	set(
		&mut state_conns,
		1,
		&[
			trigger as i64,
			(sensor_window) as i64,
			(sensor_window + 1) as i64,
		],
	); // n1: trig, lower144, self145
	set(
		&mut state_conns,
		2,
		&[
			trigger as i64,
			(sensor_window + 1) as i64,
			(sensor_window + 2) as i64,
		],
	); // n2: trig, lower145, self146
	for c in 3..n_state
	{
		for i in 0..sbpn
		{
			state_conns[c * sbpn + i] = (50 + ((c * sbpn + i) % (state_input_len - 50))) as i64;
		}
	}
	let output_conns: Vec<i64> = (0..num_out * obpn)
		.map(|_| (xs(&mut rng) % total_out_in as u64) as i64)
		.collect();

	let c = WnnController::new(
		num_motors,
		levels,
		bpf,
		window,
		n_state,
		sbpn,
		obpn,
		thresholds,
		state_conns,
		output_conns,
		false,
		0.1,
		0.95,
		1.0,
		false,
		false,
		false,
		false,
		true,
		false,
		false,
		false,
		0.99,
		1.0,
		0.001,
		true,
		1,    // action_repeat: parity fixtures stay at N=1 (bit-identical anchor)
		2,    // memory_mode: parity fixtures are QUAD (bit-identical anchor)
		None, // output_decode: default for the mode — fixtures must not move
		None,
		0.05,
		false,
		0.30, // dhat_b/ff: observer OFF for fixtures (bit-identical anchor)
		false,
		false,
		false, // stage-1 vertical channel OFF
		false,
		false, // stage-2 horizontal channel OFF
		false, // output_full_window OFF (legacy layout)
		1,     // frame_stride = 1 (legacy every-step window)
		1.0,   // delta_label_scale = 1 (legacy label)
		false, // dagger_label_delta OFF (legacy absolute label)
		false, 2.0, 0.1, // obs_att_estimator OFF (ABI 32)
		None, // ctbr OFF (ABI 38: the motor-level controller)
		false, None, None, false, false, false, None, false, None,
		None, // obs_yaw_lead (ABI 64)
		false, false, // obs_vel_err_xy, obs_acc_ref_xy (CTRL-101, ABI 78)
		None, Vec::new(), false, // obs_pos_err_xy_i, obs_outer_twins (CTRL-131/132, ABI 86), obs_thrust_err (CTRL-144 B, ABI 88)
	)
	.map_err(|e| format!("{e}"))?;

	let num_records = 200usize;
	let sif_bools: Vec<bool> = (0..num_records * state_input_len)
		.map(|_| xf(&mut rng) < 0.5)
		.collect();
	let sif = crate::controller_split::pack_sif(&sif_bools, state_input_len);

	let trainer = ControllerTrainer::new()?;
	let used = vec![false; n_state];
	let (gpu_chain, _written, gpu_cells) =
		trainer.plant_counter(&c, &sif, state_input_len, trigger, n_state, &used)?;

	let cpu_chain = c.split_install_counter_pub(trigger, n_state, &sif, state_input_len);
	if gpu_chain != cpu_chain
	{
		return Err(format!(
			"chain mismatch: gpu={gpu_chain:?} cpu={cpu_chain:?}"
		));
	}
	let chain = cpu_chain.ok_or_else(|| "no counter chain installed".to_string())?;

	let mut total_addrs = 0usize;
	let mut mism = 0usize;
	for (k, &n) in chain.iter().enumerate()
	{
		let cpu_entries = c.state_entries(n);
		let mut all: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
		for &(a, _) in &gpu_cells[k]
		{
			all.insert(a);
		}
		for &(a, _) in &cpu_entries
		{
			all.insert(a);
		}
		let gpu_map: std::collections::HashMap<u64, u8> = gpu_cells[k].iter().copied().collect();
		total_addrs += all.len();
		for a in &all
		{
			let gv = *gpu_map.get(a).unwrap_or(&2u8);
			let cv = c.state_cell(n, *a);
			if gv != cv
			{
				mism += 1;
			}
		}
	}
	Ok((chain.len(), total_addrs, mism))
}

/// PyO3: bit-exact parity for the GPU controller_plant_bidir (P4) vs CPU
/// split_install_counter_bidir. Wires a 3-level bidirectional chain and compares
/// the planted levels + per-neuron dense 2^sbpn truth table.
#[pyfunction]
pub fn run_controller_plant_bidir_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_plant_bidir_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_plant_bidir_parity_once()
	{
		Ok((levels, addrs, mism)) =>
		{
			results.push((
				"controller_plant_bidir_parity".to_string(),
				mism == 0,
				format!("levels={levels}, addresses={addrs}, mismatches={mism}"),
			));
		}
		Err(e) => results.push(("controller_plant_bidir_parity".to_string(), false, e)),
	}
	results
}

fn controller_plant_bidir_parity_once() -> Result<(usize, usize, usize), String>
{
	let (num_motors, levels, n_state, sbpn, obpn, bpf, window) =
		(4usize, 8usize, 8usize, 12usize, 12usize, 4usize, 4usize);
	let num_features = 9usize;
	let frame_bits = num_features * bpf;
	let sensor_window = window * frame_bits; // 144
	let state_input_len = sensor_window + n_state; // 152
	let total_out_in = frame_bits + n_state;
	let num_out = num_motors * levels;
	let (up, dn) = (5usize, 6usize);
	let n_levels = 3usize;

	let mut rng = 0xB1D14_C0117E2u64 ^ 0x9E3779B97F4A7C15u64;
	let thresholds: Vec<f32> = (0..num_features * bpf)
		.map(|_| xf(&mut rng) - 0.5)
		.collect();

	// Wire neurons 0..n_levels as the bidir chain: [up, dn, lower, self, upper].
	// lower(k)=up if k==0 else sensor_window+(k-1); self=sensor_window+k;
	// upper=sensor_window+(k+1) for non-top (top's upper is unchecked).
	let mut state_conns = vec![0i64; n_state * sbpn];
	for k in 0..n_levels
	{
		let lower = if k == 0 { up } else { sensor_window + (k - 1) };
		let upper = sensor_window + (k + 1); // for top this is unchecked; any value is fine
		let vals = [
			up as i64,
			dn as i64,
			lower as i64,
			(sensor_window + k) as i64,
			upper as i64,
		];
		for (i, &v) in vals.iter().enumerate()
		{
			state_conns[k * sbpn + i] = v;
		}
		for i in 5..sbpn
		{
			state_conns[k * sbpn + i] = (60 + k * sbpn + i) as i64;
		}
	}
	for c in n_levels..n_state
	{
		for i in 0..sbpn
		{
			state_conns[c * sbpn + i] = (50 + ((c * sbpn + i) % (state_input_len - 50))) as i64;
		}
	}
	let output_conns: Vec<i64> = (0..num_out * obpn)
		.map(|_| (xs(&mut rng) % total_out_in as u64) as i64)
		.collect();

	let c = WnnController::new(
		num_motors,
		levels,
		bpf,
		window,
		n_state,
		sbpn,
		obpn,
		thresholds,
		state_conns,
		output_conns,
		false,
		0.1,
		0.95,
		1.0,
		false,
		false,
		false,
		false,
		true,
		false,
		false,
		false,
		0.99,
		1.0,
		0.001,
		true,
		1,    // action_repeat: parity fixtures stay at N=1 (bit-identical anchor)
		2,    // memory_mode: parity fixtures are QUAD (bit-identical anchor)
		None, // output_decode: default for the mode — fixtures must not move
		None,
		0.05,
		false,
		0.30, // dhat_b/ff: observer OFF for fixtures (bit-identical anchor)
		false,
		false,
		false, // stage-1 vertical channel OFF
		false,
		false, // stage-2 horizontal channel OFF
		false, // output_full_window OFF (legacy layout)
		1,     // frame_stride = 1 (legacy every-step window)
		1.0,   // delta_label_scale = 1 (legacy label)
		false, // dagger_label_delta OFF (legacy absolute label)
		false, 2.0, 0.1, // obs_att_estimator OFF (ABI 32)
		None, // ctbr OFF (ABI 38: the motor-level controller)
		false, None, None, false, false, false, None, false, None,
		None, // obs_yaw_lead (ABI 64)
		false, false, // obs_vel_err_xy, obs_acc_ref_xy (CTRL-101, ABI 78)
		None, Vec::new(), false, // obs_pos_err_xy_i, obs_outer_twins (CTRL-131/132, ABI 86), obs_thrust_err (CTRL-144 B, ABI 88)
	)
	.map_err(|e| format!("{e}"))?;

	let trainer = ControllerTrainer::new()?;
	let used = vec![false; n_state];
	let (gpu_levels, gpu_cells) = trainer.plant_counter_bidir(&c, up, dn, n_levels, &used)?;

	let cpu_levels = c.split_install_counter_bidir_pub(up, dn, n_levels);
	if gpu_levels != cpu_levels
	{
		return Err(format!(
			"levels mismatch: gpu={gpu_levels:?} cpu={cpu_levels:?}"
		));
	}
	let lv = cpu_levels.ok_or_else(|| "no bidir counter installed".to_string())?;

	let mut total_addrs = 0usize;
	let mut mism = 0usize;
	for (k, &n) in lv.iter().enumerate()
	{
		let gpu_map: std::collections::HashMap<u64, u8> = gpu_cells[k].iter().copied().collect();
		// CPU wrote the full 2^sbpn table; compare every address.
		for a in 0..(1u64 << sbpn)
		{
			total_addrs += 1;
			let gv = *gpu_map.get(&a).unwrap_or(&2u8);
			let cv = c.state_cell(n, a);
			if gv != cv
			{
				mism += 1;
			}
		}
	}
	Ok((lv.len(), total_addrs, mism))
}

/// PyO3: parity for the P5b read-only MHT cell lookup (mht_lookup) vs bsearch_cell.
/// Builds a random cell set + a query mix (present + absent addresses) and checks
/// the two read paths agree on every query.
#[pyfunction]
pub fn run_controller_mht_lookup_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_mht_lookup_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_mht_lookup_parity_once()
	{
		Ok((nc, nq, mism)) =>
		{
			results.push((
				"controller_mht_lookup_parity".to_string(),
				mism == 0,
				format!("cells={nc}, queries={nq}, mismatches={mism}"),
			));
		}
		Err(e) => results.push(("controller_mht_lookup_parity".to_string(), false, e)),
	}
	results
}

fn controller_mht_lookup_parity_once() -> Result<(usize, usize, usize), String>
{
	let mut rng = 0x4D17_10F0_0CA7u64 ^ 0x9E3779B97F4A7C15u64;
	// Random distinct cells (addr in a 20-bit space, val in 0..4).
	let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
	let mut cells: Vec<(u64, u8)> = Vec::new();
	while cells.len() < 500
	{
		let a = xs(&mut rng) % (1u64 << 20);
		if seen.insert(a)
		{
			cells.push((a, (xs(&mut rng) % 4) as u8));
		}
	}
	// Queries: half present (some addresses we stored), half random (mostly absent).
	let mut queries: Vec<u64> = cells.iter().take(300).map(|&(a, _)| a).collect();
	for _ in 0..300
	{
		queries.push(xs(&mut rng) % (1u64 << 20));
	}

	let trainer = ControllerTrainer::new()?;
	let mism = trainer.mht_lookup_parity(&cells, &queries)?;
	Ok((cells.len(), queries.len(), mism))
}

/// PyO3: parity for the P5a resident record→scan chain (record_and_scan) vs the CPU
/// split_record → scan_conflicts_coarse. Validates that keeping the records GPU-
/// resident (only pwm reads back) produces the same conflicts as the host-roundtrip
/// path. Compares chosen_k + the conflict set (instances → spread bits).
#[pyfunction]
pub fn run_controller_record_and_scan_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_record_and_scan_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_record_and_scan_parity_once()
	{
		Ok((cpu_k, gpu_k, n_conf, mism)) =>
		{
			let ok = cpu_k == gpu_k && mism == 0;
			results.push((
				"controller_record_and_scan_parity".to_string(),
				ok,
				format!("cpu_k={cpu_k}, gpu_k={gpu_k}, conflicts={n_conf}, mismatches={mism}"),
			));
		}
		Err(e) => results.push(("controller_record_and_scan_parity".to_string(), false, e)),
	}
	results
}

fn controller_record_and_scan_parity_once() -> Result<(usize, usize, usize, usize), String>
{
	let f = build_parity_fixture(0x2EC0_5CA2u64)?;
	let (bpf, num_features, frame_bits, target_min, tau) = (4usize, 9usize, 36usize, 2usize, 0.05f32);

	let trainer = ControllerTrainer::new()?;
	let batch = TrainBatch {
		ep_base: &f.ep_base,
		ep_count: &f.ep_count,
		step_base: &f.step_base,
		step_count: &f.step_count,
		gyros: &f.gyros,
		accels: &f.accels,
		targets: &f.targets,
		pid_pwms: &f.pids,
		init_q: &f.init_q,
		vert_obs: &f.vert_obs,
		horiz_obs: &f.horiz_obs,
		pwm_dev: &f.pwm_dev,
		att_up: &f.att_up,
		dhat_rec: &vec![0.0f32; f.gyros.len()],
		cas_rec: &vec![0.0f32; f.gyros.len() * 2],
		abp_rec: &vec![0.0f32; f.gyros.len() / 3 * 2],
		yh_rec: &vec![0.0f32; f.gyros.len() / 3],
		rerr_rec: &[],
		selective: false,
		target_rpy: [0.0, 0.0, 0.0],
	};
	let (gpu_conf, gpu_k) =
		trainer.record_and_scan(&f.c, &batch, tau, bpf, num_features, frame_bits, target_min)?;

	let mut c = f.c;
	let (out_ins, pwms, _sf, _sl) = c.split_record_pub(
		f.cpu_g.clone(),
		f.cpu_a.clone(),
		f.cpu_t.clone(),
		f.cpu_p.clone(),
		Some(&f.cpu_obs),
	);
	let (cpu_conf, cpu_k) = crate::controller_split::scan_conflicts_coarse(
		&out_ins,
		&pwms,
		tau,
		bpf,
		num_features,
		frame_bits,
		target_min,
	);

	let cpu_set: std::collections::HashMap<Vec<usize>, u32> = cpu_conf
		.iter()
		.map(|c| (c.instances.clone(), c.spread.to_bits()))
		.collect();
	let gpu_set: std::collections::HashMap<Vec<usize>, u32> = gpu_conf
		.iter()
		.map(|c| (c.instances.clone(), c.spread.to_bits()))
		.collect();
	let mut mism = 0usize;
	for (k, v) in &cpu_set
	{
		if gpu_set.get(k) != Some(v)
		{
			mism += 1;
		}
	}
	for (k, v) in &gpu_set
	{
		if cpu_set.get(k) != Some(v)
		{
			mism += 1;
		}
	}
	Ok((cpu_k, gpu_k, cpu_conf.len(), mism))
}

/// PyO3: parity for the P5a.2 resident record→search chain. record_dispatch keeps
/// the packed state_ins (b_rs) RESIDENT; sep_walk_buffer + accumulator_search_buffer
/// read it directly (no state_ins round-trip) and must match the CPU search
/// (discriminative_walk / detect_accumulator(_bidir)) on the CPU split_record state.
#[pyfunction]
pub fn run_controller_record_search_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_record_search_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_record_search_parity_once()
	{
		Ok((n, mism_sep, mism_acc)) =>
		{
			let ok = mism_sep == 0 && mism_acc == 0;
			results.push((
				"controller_record_search_parity".to_string(),
				ok,
				format!("conflicts={n}, sep_mismatch={mism_sep}, accum_mismatch={mism_acc}"),
			));
		}
		Err(e) => results.push(("controller_record_search_parity".to_string(), false, e)),
	}
	results
}

fn controller_record_search_parity_once() -> Result<(usize, usize, usize), String>
{
	use crate::controller_split::{
		detect_accumulator, detect_accumulator_bidir, discriminative_walk,
	};
	let f = build_parity_fixture(0x5EA2_C4D5u64)?;
	let trainer = ControllerTrainer::new()?;
	let batch = TrainBatch {
		ep_base: &f.ep_base,
		ep_count: &f.ep_count,
		step_base: &f.step_base,
		step_count: &f.step_count,
		gyros: &f.gyros,
		accels: &f.accels,
		targets: &f.targets,
		pid_pwms: &f.pids,
		init_q: &f.init_q,
		vert_obs: &f.vert_obs,
		horiz_obs: &f.horiz_obs,
		pwm_dev: &f.pwm_dev,
		att_up: &f.att_up,
		dhat_rec: &vec![0.0f32; f.gyros.len()],
		cas_rec: &vec![0.0f32; f.gyros.len() * 2],
		abp_rec: &vec![0.0f32; f.gyros.len() / 3 * 2],
		yh_rec: &vec![0.0f32; f.gyros.len() / 3],
		rerr_rec: &[],
		selective: false,
		target_rpy: [0.0, 0.0, 0.0],
	};
	// record → RESIDENT packed state_ins (b_rs).
	let rb = trainer.record_dispatch(&[&f.c], &batch)?;
	let (sil, total_steps, state_words) = (rb.state_input_len, rb.total_steps, rb.state_words);

	// episode/step maps from the batch (cheap, derived — not a GPU readback).
	let e_count = f.ep_count[0] as usize;
	let (step_base, step_count): (Vec<usize>, Vec<usize>) = (
		f.step_base.iter().map(|&x| x as usize).collect(),
		f.step_count.iter().map(|&x| x as usize).collect(),
	);
	let mut ep_of = vec![0usize; total_steps];
	let mut step_of = vec![0usize; total_steps];
	let mut ep_start = vec![0usize; e_count];
	for ep in 0..e_count
	{
		ep_start[ep] = step_base[ep];
		for s in 0..step_count[ep]
		{
			ep_of[step_base[ep] + s] = ep;
			step_of[step_base[ep] + s] = s;
		}
	}

	// CPU split_record state_ins (== GPU b_rs by P2a record parity) — the reference.
	let mut c = f.c;
	let (_oi, _pw, cpu_state_flat, cpu_sil) = c.split_record_pub(
		f.cpu_g.clone(),
		f.cpu_a.clone(),
		f.cpu_t.clone(),
		f.cpu_p.clone(),
		Some(&f.cpu_obs),
	);
	// state_flat is bit-PACKED into u32 words (the 20/07/2026 Metal word-layout
	// packing, worth 985 -> 758 B/cell), so its length is total_steps * state_words —
	// NOT total_steps * state_input_len, which is a count of BITS. This assertion
	// compared a packed length against a bit count and had been failing since the
	// packing landed; it went unnoticed because the sweep was reachable only from
	// Python and nothing ran it. state_words is already unpacked above.
	if cpu_sil != sil || cpu_state_flat.len() != total_steps * state_words
	{
		return Err(format!(
			"state shape mismatch: cpu_sil={cpu_sil} sil={sil} words={state_words} \
			 len={} expected={}",
			cpu_state_flat.len(),
			total_steps * state_words
		));
	}

	// Synthetic conflicts within single episodes (steps ≥5 so max_lag ≥5).
	let mut rng = 0x515E_A2C4u64 ^ 0x9E3779B97F4A7C15u64;
	let candidate_bits: Vec<usize> = (0..16).collect();
	let (mut conflicts, mut labels, mut scalars, mut max_lags) =
		(Vec::new(), Vec::new(), Vec::new(), Vec::new());
	for _ in 0..12
	{
		let ep = (xs(&mut rng) % e_count as u64) as usize;
		let t = step_count[ep];
		let m = 4 + (xs(&mut rng) % 5) as usize;
		let insts: Vec<usize> = (0..m)
			.map(|_| step_base[ep] + 5 + (xs(&mut rng) % (t as u64 - 5)) as usize)
			.collect();
		let labs: Vec<bool> = insts.iter().map(|_| xf(&mut rng) < 0.5).collect();
		let scal: Vec<f32> = insts.iter().map(|_| xf(&mut rng) * 2.0 - 1.0).collect();
		let ml = insts.iter().map(|&i| step_of[i]).min().unwrap_or(0).min(48);
		conflicts.push(insts);
		labels.push(labs);
		scalars.push(scal);
		max_lags.push(ml);
	}

	// GPU resident search (reads b_rs directly).
	let gpu_sep = trainer.sep_walk_buffer(
		&rb.b_rs,
		state_words,
		&conflicts,
		&labels,
		&ep_of,
		&step_of,
		&ep_start,
		&candidate_bits,
		&max_lags,
	)?;
	let gpu_acc = trainer.accumulator_search_buffer(
		&rb.b_rs,
		state_words,
		&conflicts,
		&scalars,
		&ep_of,
		&step_of,
		&ep_start,
		&candidate_bits,
		&max_lags,
		true,
	)?;

	let n = conflicts.len();
	let (mut mism_sep, mut mism_acc) = (0usize, 0usize);
	for ci in 0..n
	{
		let cpu_sep = discriminative_walk(
			&conflicts[ci],
			&labels[ci],
			&ep_of,
			&step_of,
			&ep_start,
			&cpu_state_flat,
			sil,
			&candidate_bits,
			max_lags[ci],
		);
		let sep_eq = match (&cpu_sep, &gpu_sep[ci])
		{
			(None, None) => true,
			(Some(a), Some(b)) =>
			{
				a.bit == b.bit
					&& a.lag == b.lag
					&& a.gain.to_bits() == b.gain.to_bits()
					&& a.high_on == b.high_on
			}
			_ => false,
		};
		if !sep_eq
		{
			mism_sep += 1;
		}

		let cpu_acc = detect_accumulator(
			&conflicts[ci],
			&scalars[ci],
			&ep_of,
			&step_of,
			&ep_start,
			&cpu_state_flat,
			sil,
			&candidate_bits,
			max_lags[ci],
		);
		let cpu_bid = detect_accumulator_bidir(
			&conflicts[ci],
			&scalars[ci],
			&ep_of,
			&step_of,
			&ep_start,
			&cpu_state_flat,
			sil,
			&candidate_bits,
			max_lags[ci],
		);
		let (g_acc, g_bid) = &gpu_acc[ci];
		let acc_eq = match (&cpu_acc, g_acc)
		{
			(None, None) => true,
			(Some(a), Some(b)) => a.bit == b.bit && a.up == b.up && a.corr.to_bits() == b.corr.to_bits(),
			_ => false,
		};
		let bid_eq = match (&cpu_bid, g_bid)
		{
			(None, None) => true,
			(Some(a), Some(b)) => a.up == b.up && a.dn == b.dn && a.corr.to_bits() == b.corr.to_bits(),
			_ => false,
		};
		if !acc_eq || !bid_eq
		{
			mism_acc += 1;
		}
	}
	Ok((n, mism_sep, mism_acc))
}

/// PyO3: parity for the P5-integrate resolve glue — resolve_conflict_gpu vs the CPU
/// split_resolve_conflict. Two identical controllers (same fixture seed) resolve the
/// SAME conflict; we compare the returned (mode, neurons) AND the resulting state
/// memory (the apply-back must reproduce the CPU planting exactly).
#[pyfunction]
pub fn run_controller_resolve_conflict_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_resolve_conflict_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_resolve_conflict_parity_once()
	{
		Ok((cpu_mode, gpu_mode, neurons_eq, cell_mism)) =>
		{
			let ok = cpu_mode == gpu_mode && neurons_eq && cell_mism == 0;
			results.push(("controller_resolve_conflict_parity".to_string(), ok, format!(
				"cpu_mode={cpu_mode}, gpu_mode={gpu_mode}, neurons_match={neurons_eq}, cell_mismatch={cell_mism}")));
		}
		Err(e) => results.push(("controller_resolve_conflict_parity".to_string(), false, e)),
	}
	results
}

fn controller_resolve_conflict_parity_once() -> Result<(i64, i64, bool, usize), String>
{
	let salt = 0x2EC0_5CA2u64; // a seed whose records produce conflicts (see record_and_scan)
	let f = build_parity_fixture(salt)?;
	let (_nm, _lv, n_state, _sb, _ob, bpf, window) = f.c.gpu_dims();
	let (num_features, ..) = f.c.obs_params();
	let frame_bits = num_features * bpf;
	let sensor_window = window * frame_bits;

	// Records (+ episode maps + candidate_bits) from a controller at its initial state.
	let mut c_rec = f.c;
	let (out_ins, pwms, state_flat, sil) = c_rec.split_record_pub(
		f.cpu_g.clone(),
		f.cpu_a.clone(),
		f.cpu_t.clone(),
		f.cpu_p.clone(),
		Some(&f.cpu_obs),
	);
	let total_steps = out_ins.len();
	let e_count = f.ep_count[0] as usize;
	let step_base: Vec<usize> = f.step_base.iter().map(|&x| x as usize).collect();
	let step_count: Vec<usize> = f.step_count.iter().map(|&x| x as usize).collect();
	let mut ep_of = vec![0usize; total_steps];
	let mut step_of = vec![0usize; total_steps];
	let mut ep_start = vec![0usize; e_count];
	for ep in 0..e_count
	{
		ep_start[ep] = step_base[ep];
		for s in 0..step_count[ep]
		{
			ep_of[step_base[ep] + s] = ep;
			step_of[step_base[ep] + s] = s;
		}
	}
	let (sc, _oc, _se, _oe) = c_rec.gpu_export();
	let mut candidate_bits: Vec<usize> = sc
		.iter()
		.map(|&x| x as usize)
		.filter(|&b| b < sensor_window)
		.collect();
	candidate_bits.sort_unstable();
	candidate_bits.dedup();

	// A conflict to resolve (worst by spread).
	let (conflicts, _k) = crate::controller_split::scan_conflicts_coarse(
		&out_ins,
		&pwms,
		0.05,
		bpf,
		num_features,
		frame_bits,
		2,
	);
	if conflicts.is_empty()
	{
		return Ok((0, 0, true, 0)); // no conflict — trivial agreement
	}
	let instances = &conflicts[0].instances;
	// Thresholds at 0 force BOTH sides through the full Type-1 → Type-2 plant-attempt
	// chain (every search result clears the filter), maximizing exercised paths while
	// still demanding exact agreement on the decision + the resulting memory.
	let (clean_gain, accum_corr) = (0.0f32, 0.0f32);
	let used = vec![false; n_state];

	// CPU + GPU resolve on two identical fresh controllers.
	let c_cpu = build_parity_fixture(salt)?.c;
	let (cpu_mode, cpu_neurons) = c_cpu.split_resolve_conflict_pub(
		instances,
		&pwms,
		&ep_of,
		&step_of,
		&ep_start,
		&state_flat,
		sil,
		&candidate_bits,
		clean_gain,
		accum_corr,
		&used,
	);

	let c_gpu = build_parity_fixture(salt)?.c;
	let trainer = ControllerTrainer::new()?;
	let (gpu_mode, gpu_neurons) = trainer.resolve_conflict_gpu(
		&c_gpu,
		instances,
		&pwms,
		&ep_of,
		&step_of,
		&ep_start,
		&state_flat,
		sil,
		&candidate_bits,
		clean_gain,
		accum_corr,
		&used,
	)?;

	// Compare decision + the resulting state memory over every touched address.
	let neurons_eq = cpu_neurons == gpu_neurons;
	let mut cell_mism = 0usize;
	for n in 0..n_state
	{
		let mut addrs: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
		for (a, _) in c_cpu.state_entries(n)
		{
			addrs.insert(a);
		}
		for (a, _) in c_gpu.state_entries(n)
		{
			addrs.insert(a);
		}
		for a in addrs
		{
			if c_cpu.state_cell(n, a) != c_gpu.state_cell(n, a)
			{
				cell_mism += 1;
			}
		}
	}
	Ok((cpu_mode, gpu_mode, neurons_eq, cell_mism))
}

#[cfg(test)]
/// Stale-altitude-features fix (11/09/2026) — the Metal record kernel must build
/// each step's frame from the RECORDED per-step vertical observation, exactly as
/// the CPU split_record does. Before the fix the replay kernels left the vertical
/// values at zero with the flags off (and the host simply refused the path).
/// Non-vacuous by construction: the CPU rows under a CONSTANT stream must differ
/// from the rows under the varying stream, else the vertical bits never reached
/// the comparison and the parity would pass for the wrong reason.
pub fn run_controller_record_vertical_obs_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push((
			"controller_record_vertical_obs_parity".to_string(),
			true,
			"skipped: no Metal device".to_string(),
		));
		return results;
	}
	match controller_record_vertical_obs_parity_once()
	{
		Ok((mism, n_cpu, n_gpu, sensitive)) =>
		{
			results.push((
				"controller_record_vertical_obs_parity".to_string(),
				mism == 0 && sensitive,
				format!("cpu_conflicts={n_cpu} gpu_conflicts={n_gpu} mismatch={mism} stream_sensitive={sensitive}"),
			));
		}
		Err(e) => results.push(("controller_record_vertical_obs_parity".to_string(), false, e)),
	}
	results
}

/// obs_pwm replay parity (13/09/2026): the record kernel restores the per-step
/// pwm feature from the `pwm_dev` buffer (buffer 22) exactly as the CPU
/// split_record applies it from ReplayObs.pwm_dev. Same shape as the vertical
/// test: zero mismatch AND stream-sensitive (a constant stream must change the
/// CPU rows, else the pwm bits never reached the comparison).
#[cfg(test)]
pub fn run_controller_record_obs_pwm_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push(("controller_record_obs_pwm_parity".to_string(), true, "skipped: no Metal device".to_string()));
		return results;
	}
	match controller_record_obs_pwm_parity_once()
	{
		Ok((mism, n_cpu, n_gpu, sensitive)) => results.push((
			"controller_record_obs_pwm_parity".to_string(),
			mism == 0 && sensitive,
			format!("cpu_conflicts={n_cpu} gpu_conflicts={n_gpu} mismatch={mism} stream_sensitive={sensitive}"),
		)),
		Err(e) => results.push(("controller_record_obs_pwm_parity".to_string(), false, e)),
	}
	results
}

#[cfg(test)]
fn controller_record_obs_pwm_parity_once() -> Result<(usize, usize, usize, bool), String>
{
	let f = build_parity_fixture(0x0B5E_5A1Eu64)?;
	let (num_motors, levels, n_state, sbpn, obpn, bpf, window) =
		(4usize, 8usize, 8usize, 12usize, 12usize, 4usize, 4usize);
	let num_features = 13usize; // 9 base + 4 pwm slots
	let frame_bits = num_features * bpf;
	let sensor_total = window * frame_bits;
	let total_state_in = sensor_total + n_state;
	let num_out = num_motors * levels;
	let total_out_in = frame_bits + n_state;
	let mut rng = 0x9E3779B97F4A7C15u64 ^ 0x0B5E_5A1Eu64.wrapping_mul(0xD1B54A32D192ED03);
	let mut thresholds: Vec<f32> = (0..frame_bits).map(|_| xf(&mut rng) - 0.5).collect();
	for fi in 9..13
	{
		for b in 0..bpf
		{
			thresholds[fi * bpf + b] = -0.15 + 0.1 * b as f32; // deviation ladder −.15 −.05 .05 .15
		}
	}
	let state_conns: Vec<i64> = (0..n_state * sbpn)
		.map(|_| (xs(&mut rng) % total_state_in as u64) as i64)
		.collect();
	let output_conns: Vec<i64> = (0..num_out * obpn)
		.map(|_| (xs(&mut rng) % total_out_in as u64) as i64)
		.collect();
	let mut c = WnnController::new(
		num_motors, levels, bpf, window, n_state, sbpn, obpn, thresholds, state_conns, output_conns,
		true, 0.05, 0.95, 1.0,
		false, false, false, false, false, true, false, false, // obs_pwm ON
		0.99, 1.0, 0.001, false, 1,
		2, None, None, 0.05, false, 0.30,
		false, false, false,
		false, false,
		false, 1, 1.0, false, false, 2.0, 0.1, None,
		false, None, None, false, false, false, None, false, None,
		None, // obs_yaw_lead (ABI 64)
		false, false, // obs_vel_err_xy, obs_acc_ref_xy (CTRL-101, ABI 78)
		None, Vec::new(), false, // obs_pos_err_xy_i, obs_outer_twins (CTRL-131/132, ABI 86), obs_thrust_err (CTRL-144 B, ABI 88)
	)
	.map_err(|e| format!("{e}"))?;

	// Per-step accumulator stream: each motor sweeps the ladder on its own phase.
	let total_steps = f.gyros.len() / 3;
	let vert_flat = vec![0.0f32; total_steps * 3];
	let horiz_flat = vec![0.0f32; total_steps * 4];
	let mut pwm_flat = Vec::with_capacity(total_steps * 4);
	let mut cpu_obs: Vec<ReplayObs> = Vec::with_capacity(f.cpu_g.len());
	for g in &f.cpu_g
	{
		let n = g.len().max(1);
		let pwm_dev: Vec<[f32; 4]> = (0..g.len())
			.map(|t| {
				let u = t as f32 / n as f32;
				[-0.2 + 0.4 * u, 0.2 - 0.4 * u, 0.2 * ((t % 5) as f32 - 2.0) / 2.0, -0.1 + 0.3 * ((t % 3) as f32) / 2.0]
			})
			.collect();
		for v in &pwm_dev
		{
			pwm_flat.extend_from_slice(v);
		}
		cpu_obs.push(ReplayObs { vert: vec![[0.0; 3]; g.len()], horiz: vec![[0.0; 4]; g.len()], pwm_dev, att_up: vec![], cascade: vec![], dhat: vec![], att_bias: vec![], yaw_heading: vec![], rate_err: vec![], ref_obs: vec![], sp_prev: vec![] });
	}
	let (tau, target_min) = (0.05f32, 2usize);
	let trainer = ControllerTrainer::new()?;
	let batch = TrainBatch {
		ep_base: &f.ep_base,
		ep_count: &f.ep_count,
		step_base: &f.step_base,
		step_count: &f.step_count,
		gyros: &f.gyros,
		accels: &f.accels,
		targets: &f.targets,
		pid_pwms: &f.pids,
		init_q: &f.init_q,
		vert_obs: &vert_flat,
		horiz_obs: &horiz_flat,
		pwm_dev: &pwm_flat,
		att_up: &vec![0.0f32; f.gyros.len()],
		dhat_rec: &vec![0.0f32; f.gyros.len()],
		cas_rec: &vec![0.0f32; f.gyros.len() * 2],
		abp_rec: &vec![0.0f32; f.gyros.len() / 3 * 2],
		yh_rec: &vec![0.0f32; f.gyros.len() / 3],
		rerr_rec: &[],
		selective: false,
		target_rpy: [0.0, 0.0, 0.0],
	};
	let (gpu_conf, _gpu_k) =
		trainer.record_and_scan(&c, &batch, tau, bpf, num_features, frame_bits, target_min)?;

	let (out_ins, pwms, _sf, _sl) = c.split_record_pub(
		f.cpu_g.clone(), f.cpu_a.clone(), f.cpu_t.clone(), f.cpu_p.clone(), Some(&cpu_obs),
	);
	let (cpu_conf, _cpu_k) = crate::controller_split::scan_conflicts_coarse(
		&out_ins, &pwms, tau, bpf, num_features, frame_bits, target_min,
	);
	let cpu_set: std::collections::HashMap<Vec<usize>, u32> = cpu_conf
		.iter()
		.map(|c| (c.instances.clone(), c.spread.to_bits()))
		.collect();
	let gpu_set = conflict_set(&gpu_conf);
	let mut mism = 0usize;
	for (k, v) in &cpu_set
	{
		if gpu_set.get(k) != Some(v)
		{
			mism += 1;
		}
	}
	for (k, v) in &gpu_set
	{
		if cpu_set.get(k) != Some(v)
		{
			mism += 1;
		}
	}

	// Sensitivity: a CONSTANT (hover) stream must change the CPU rows.
	let const_obs: Vec<ReplayObs> = f
		.cpu_g
		.iter()
		.map(|g| ReplayObs { vert: vec![[0.0; 3]; g.len()], horiz: vec![[0.0; 4]; g.len()], pwm_dev: vec![[0.0; 4]; g.len()], att_up: vec![], cascade: vec![], dhat: vec![], att_bias: vec![], yaw_heading: vec![], rate_err: vec![], ref_obs: vec![], sp_prev: vec![] })
		.collect();
	let mut c2 = c.clone();
	let (rows_const, ..) = c2.split_record_pub(
		f.cpu_g.clone(), f.cpu_a.clone(), f.cpu_t.clone(), f.cpu_p.clone(), Some(&const_obs),
	);
	let sensitive = rows_const != out_ins;
	Ok((mism, cpu_conf.len(), gpu_conf.len(), sensitive))
}

/// ABI 32 obs_att_estimator replay parity (31/10/2026): the record kernel reads
/// the per-step attitude-estimate "up" from the `att_up` buffer (buffer 23)
/// exactly as the CPU split_record applies it from ReplayObs.att_up. Same shape
/// as the obs_pwm test: zero mismatch AND stream-sensitive (a constant level
/// stream must change the CPU rows, else the attitude bits never reached the
/// comparison).
#[cfg(test)]
pub fn run_controller_record_att_est_parity_test() -> Vec<(String, bool, String)>
{
	let mut results = Vec::new();
	if Device::system_default().is_none()
	{
		results.push(("controller_record_att_est_parity".to_string(), true, "skipped: no Metal device".to_string()));
		return results;
	}
	match controller_record_att_est_parity_once()
	{
		Ok((mism, n_cpu, n_gpu, sensitive)) => results.push((
			"controller_record_att_est_parity".to_string(),
			mism == 0 && sensitive,
			format!("cpu_conflicts={n_cpu} gpu_conflicts={n_gpu} mismatch={mism} stream_sensitive={sensitive}"),
		)),
		Err(e) => results.push(("controller_record_att_est_parity".to_string(), false, e)),
	}
	results
}

#[cfg(test)]
fn controller_record_att_est_parity_once() -> Result<(usize, usize, usize, bool), String>
{
	let f = build_parity_fixture(0xA7E5_7001u64)?;
	let (num_motors, levels, n_state, sbpn, obpn, bpf, window) =
		(4usize, 8usize, 8usize, 12usize, 12usize, 4usize, 4usize);
	let num_features = 11usize; // 9 base + roll_err + pitch_err (peraxis_p, yaw dropped)
	let frame_bits = num_features * bpf;
	let sensor_total = window * frame_bits;
	let total_state_in = sensor_total + n_state;
	let num_out = num_motors * levels;
	let total_out_in = frame_bits + n_state;
	let mut rng = 0x9E3779B97F4A7C15u64 ^ 0xA7E5_7001u64.wrapping_mul(0xD1B54A32D192ED03);
	let mut thresholds: Vec<f32> = (0..frame_bits).map(|_| xf(&mut rng) - 0.5).collect();
	for fi in 9..11
	{
		for b in 0..bpf
		{
			thresholds[fi * bpf + b] = -0.3 + 0.2 * b as f32; // ±0.3 rad ladder
		}
	}
	let state_conns: Vec<i64> = (0..n_state * sbpn)
		.map(|_| (xs(&mut rng) % total_state_in as u64) as i64)
		.collect();
	let output_conns: Vec<i64> = (0..num_out * obpn)
		.map(|_| (xs(&mut rng) % total_out_in as u64) as i64)
		.collect();
	let c = WnnController::new(
		num_motors, levels, bpf, window, n_state, sbpn, obpn, thresholds, state_conns, output_conns,
		true, 0.05, 0.95, 1.0,
		false, false, true, false, false, false, false, false, // obs_peraxis_p ON, yaw dropped
		0.99, 1.0, 0.001, false, 1,
		2, None, None, 0.05, false, 0.30,
		false, false, false,
		false, false,
		false, 1, 1.0, false,
		true, 2.0, 0.1, None, // obs_att_estimator ON; ctbr OFF
		false, None, None, false, false, false, None, false, None,
		None, // obs_yaw_lead (ABI 64)
		false, false, // obs_vel_err_xy, obs_acc_ref_xy (CTRL-101, ABI 78)
		None, Vec::new(), false, // obs_pos_err_xy_i, obs_outer_twins (CTRL-131/132, ABI 86), obs_thrust_err (CTRL-144 B, ABI 88)
	)
	.map_err(|e| format!("{e}"))?;

	// Per-step "up" stream: a slow roll/pitch sweep through the ladder.
	let total_steps = f.gyros.len() / 3;
	let vert_flat = vec![0.0f32; total_steps * 3];
	let horiz_flat = vec![0.0f32; total_steps * 4];
	let pwm_flat = vec![0.0f32; total_steps * 4];
	let mut up_flat = Vec::with_capacity(total_steps * 3);
	let mut cpu_obs: Vec<ReplayObs> = Vec::with_capacity(f.cpu_g.len());
	for g in &f.cpu_g
	{
		let n = g.len().max(1);
		let att_up: Vec<[f32; 3]> = (0..g.len())
			.map(|t| {
				let u = t as f32 / n as f32;
				let (r, p) = (-0.35 + 0.7 * u, 0.25 * ((t % 7) as f32 - 3.0) / 3.0);
				crate::att_estimator::up_from_quat([
					(r * 0.5).cos() * (p * 0.5).cos(),
					(r * 0.5).sin() * (p * 0.5).cos(),
					(r * 0.5).cos() * (p * 0.5).sin(),
					-(r * 0.5).sin() * (p * 0.5).sin(),
				])
			})
			.collect();
		for v in &att_up
		{
			up_flat.extend_from_slice(v);
		}
		cpu_obs.push(ReplayObs {
			vert: vec![[0.0; 3]; g.len()],
			horiz: vec![[0.0; 4]; g.len()],
			pwm_dev: vec![],
			att_up,
			cascade: vec![],
			dhat: vec![],
			att_bias: vec![],
			yaw_heading: vec![],
			rate_err: vec![],
			ref_obs: vec![],
			sp_prev: vec![],
		});
	}
	let (tau, target_min) = (0.05f32, 2usize);
	let trainer = ControllerTrainer::new()?;
	let batch = TrainBatch {
		ep_base: &f.ep_base,
		ep_count: &f.ep_count,
		step_base: &f.step_base,
		step_count: &f.step_count,
		gyros: &f.gyros,
		accels: &f.accels,
		targets: &f.targets,
		pid_pwms: &f.pids,
		init_q: &f.init_q,
		vert_obs: &vert_flat,
		horiz_obs: &horiz_flat,
		pwm_dev: &pwm_flat,
		att_up: &up_flat,
		dhat_rec: &vec![0.0f32; f.gyros.len()],
		cas_rec: &vec![0.0f32; f.gyros.len() * 2],
		abp_rec: &vec![0.0f32; f.gyros.len() / 3 * 2],
		yh_rec: &vec![0.0f32; f.gyros.len() / 3],
		rerr_rec: &[],
		selective: false,
		target_rpy: [0.0, 0.0, 0.0],
	};
	let (gpu_conf, _gpu_k) =
		trainer.record_and_scan(&c, &batch, tau, bpf, num_features, frame_bits, target_min)?;
	let mut c1 = c.clone();
	let (out_ins, pwms, _sf, _sl) = c1.split_record_pub(
		f.cpu_g.clone(), f.cpu_a.clone(), f.cpu_t.clone(), f.cpu_p.clone(), Some(&cpu_obs),
	);
	let (cpu_conf, _cpu_k) = crate::controller_split::scan_conflicts_coarse(
		&out_ins, &pwms, tau, bpf, num_features, frame_bits, target_min,
	);
	let cpu_set: std::collections::HashMap<Vec<usize>, u32> = cpu_conf
		.iter()
		.map(|c| (c.instances.clone(), c.spread.to_bits()))
		.collect();
	let gpu_set = conflict_set(&gpu_conf);
	let mism = cpu_set.iter().filter(|(k, v)| gpu_set.get(*k) != Some(*v)).count()
		+ gpu_set.iter().filter(|(k, v)| cpu_set.get(*k) != Some(*v)).count();
	// Sensitivity: a CONSTANT level stream must change the CPU rows.
	let const_obs: Vec<ReplayObs> = f
		.cpu_g
		.iter()
		.map(|g| ReplayObs {
			vert: vec![[0.0; 3]; g.len()],
			horiz: vec![[0.0; 4]; g.len()],
			pwm_dev: vec![],
			att_up: vec![[0.0, 0.0, 1.0]; g.len()],
			cascade: vec![],
			dhat: vec![],
			att_bias: vec![],
			yaw_heading: vec![],
			rate_err: vec![],
			ref_obs: vec![],
			sp_prev: vec![],
		})
		.collect();
	let mut c2 = c.clone();
	let (rows_const, ..) = c2.split_record_pub(
		f.cpu_g.clone(), f.cpu_a.clone(), f.cpu_t.clone(), f.cpu_p.clone(), Some(&const_obs),
	);
	let sensitive = rows_const != out_ins;
	Ok((mism, cpu_conf.len(), gpu_conf.len(), sensitive))
}

#[cfg(test)]
fn conflict_set(conf: &[ScanConflict]) -> std::collections::HashMap<Vec<usize>, u32>
{
	conf.iter().map(|c| (c.instances.clone(), c.spread.to_bits())).collect()
}

#[cfg(test)]
fn controller_record_vertical_obs_parity_once() -> Result<(usize, usize, usize, bool), String>
{
	// Trajectories + episode layout from the anchor fixture; the CONTROLLER is a
	// fresh one with the three vertical features ON (12 features x bpf 4 = 48 bits).
	let f = build_parity_fixture(0x5A1E_0B5Eu64)?;
	let (num_motors, levels, n_state, sbpn, obpn, bpf, window) =
		(4usize, 8usize, 8usize, 12usize, 12usize, 4usize, 4usize);
	let num_features = 12usize;
	let frame_bits = num_features * bpf;
	let sensor_total = window * frame_bits;
	let total_state_in = sensor_total + n_state;
	let num_out = num_motors * levels;
	let total_out_in = frame_bits + n_state;
	let mut rng = 0x9E3779B97F4A7C15u64 ^ 0x5A1E_0B5Eu64.wrapping_mul(0xD1B54A32D192ED03);
	let mut thresholds: Vec<f32> = (0..frame_bits).map(|_| xf(&mut rng) - 0.5).collect();
	for fi in 9..12
	{
		for b in 0..bpf
		{
			thresholds[fi * bpf + b] = -0.75 + 0.5 * b as f32; // ladder −.75 −.25 .25 .75
		}
	}
	let state_conns: Vec<i64> = (0..n_state * sbpn)
		.map(|_| (xs(&mut rng) % total_state_in as u64) as i64)
		.collect();
	let output_conns: Vec<i64> = (0..num_out * obpn)
		.map(|_| (xs(&mut rng) % total_out_in as u64) as i64)
		.collect();
	let mut c = WnnController::new(
		num_motors, levels, bpf, window, n_state, sbpn, obpn, thresholds, state_conns, output_conns,
		false, 0.1, 0.95, 1.0,
		false, false, false, false, true, false, false, false,
		0.99, 1.0, 0.001, true, 1,
		2, None, None, 0.05, false, 0.30,
		true, true, true, // stage-1 vertical channel ON
		false, false,     // stage-2 horizontal OFF
		false, 1, 1.0, false, false, 2.0, 0.1, None,
		false, None, None, false, false, false, None, false, None,
		None, // obs_yaw_lead (ABI 64)
		false, false, // obs_vel_err_xy, obs_acc_ref_xy (CTRL-101, ABI 78)
		None, Vec::new(), false, // obs_pos_err_xy_i, obs_outer_twins (CTRL-131/132, ABI 86), obs_thrust_err (CTRL-144 B, ABI 88)
	)
	.map_err(|e| format!("{e}"))?;

	// Per-step streams: alt_err sweeps the ladder within each episode, vz wobbles,
	// the collective is constant; horizontal stays zero (flags off).
	let total_steps = f.gyros.len() / 3;
	let mut vert_flat = Vec::with_capacity(total_steps * 3);
	let horiz_flat = vec![0.0f32; total_steps * 4];
	let pwm_flat = vec![0.0f32; total_steps * 4];
	let mut cpu_obs: Vec<ReplayObs> = Vec::with_capacity(f.cpu_g.len());
	for g in &f.cpu_g
	{
		let n = g.len().max(1);
		let vert: Vec<[f32; 3]> = (0..g.len())
			.map(|t| [0.7, -1.0 + 2.0 * t as f32 / n as f32, 0.05 * ((t % 7) as f32) - 0.15])
			.collect();
		for v in &vert
		{
			vert_flat.extend_from_slice(v);
		}
		cpu_obs.push(ReplayObs { vert, horiz: vec![[0.0; 4]; g.len()], pwm_dev: vec![], att_up: vec![], cascade: vec![], dhat: vec![], att_bias: vec![], yaw_heading: vec![], rate_err: vec![], ref_obs: vec![], sp_prev: vec![] });
	}
	let (tau, target_min) = (0.05f32, 2usize);
	let trainer = ControllerTrainer::new()?;
	let batch = TrainBatch {
		ep_base: &f.ep_base,
		ep_count: &f.ep_count,
		step_base: &f.step_base,
		step_count: &f.step_count,
		gyros: &f.gyros,
		accels: &f.accels,
		targets: &f.targets,
		pid_pwms: &f.pids,
		init_q: &f.init_q,
		vert_obs: &vert_flat,
		horiz_obs: &horiz_flat,
		pwm_dev: &pwm_flat,
		att_up: &vec![0.0f32; f.gyros.len()],
		dhat_rec: &vec![0.0f32; f.gyros.len()],
		cas_rec: &vec![0.0f32; f.gyros.len() * 2],
		abp_rec: &vec![0.0f32; f.gyros.len() / 3 * 2],
		yh_rec: &vec![0.0f32; f.gyros.len() / 3],
		rerr_rec: &[],
		selective: false,
		target_rpy: [0.0, 0.0, 0.0],
	};
	let (gpu_conf, _gpu_k) =
		trainer.record_and_scan(&c, &batch, tau, bpf, num_features, frame_bits, target_min)?;

	let (out_ins, pwms, _sf, _sl) = c.split_record_pub(
		f.cpu_g.clone(), f.cpu_a.clone(), f.cpu_t.clone(), f.cpu_p.clone(), Some(&cpu_obs),
	);
	let (cpu_conf, _cpu_k) = crate::controller_split::scan_conflicts_coarse(
		&out_ins, &pwms, tau, bpf, num_features, frame_bits, target_min,
	);
	let cpu_set: std::collections::HashMap<Vec<usize>, u32> = cpu_conf
		.iter()
		.map(|c| (c.instances.clone(), c.spread.to_bits()))
		.collect();
	let gpu_set = conflict_set(&gpu_conf);
	let mut mism = 0usize;
	for (k, v) in &cpu_set
	{
		if gpu_set.get(k) != Some(v)
		{
			mism += 1;
		}
	}
	for (k, v) in &gpu_set
	{
		if cpu_set.get(k) != Some(v)
		{
			mism += 1;
		}
	}

	// Sensitivity: a CONSTANT stream must change the CPU rows (else the vertical
	// bits never took part and parity would be vacuous).
	let const_obs: Vec<ReplayObs> = f
		.cpu_g
		.iter()
		.map(|g| ReplayObs { vert: vec![[0.7, 0.0, 0.0]; g.len()], horiz: vec![[0.0; 4]; g.len()], pwm_dev: vec![], att_up: vec![], cascade: vec![], dhat: vec![], att_bias: vec![], yaw_heading: vec![], rate_err: vec![], ref_obs: vec![], sp_prev: vec![] })
		.collect();
	let mut c2 = c.clone();
	let (rows_const, ..) = c2.split_record_pub(
		f.cpu_g.clone(), f.cpu_a.clone(), f.cpu_t.clone(), f.cpu_p.clone(), Some(&const_obs),
	);
	let sensitive = rows_const != out_ins;
	Ok((mism, cpu_conf.len(), gpu_conf.len(), sensitive))
}

#[cfg(test)]
mod tests
{
	use super::*;

	// ---- CPU/GPU parity sweeps as first-class `cargo test` cases -----------------
	//
	// 04/08/2026. These 14 sweeps existed as pure-Rust functions returning
	// Vec<(case, ok, detail)> but were reachable ONLY from Python, via the
	// pyfunctions registered in lib.rs. That was carried in the notes as a hard
	// constraint — "parity is Python-only, a #[test] cannot link (pyo3
	// extension-module, no libpython in a test binary)" — and it is simply FALSE:
	// every sweep is pure Rust with no PyO3 type in its signature, and this module
	// already ran 11 Metal #[test]s against the same device. Nobody had wired them.
	//
	// The cost of that gap was real: CPU/GPU parity only ran when a human remembered
	// to invoke it from Python after an install, so a regression could land and sit.
	// As #[test]s they run on every `cargo test -p ram_controller --lib`.
	//
	// A sweep self-skips (ok=true, "skipped: no Metal device") on a machine without
	// Metal, so this stays green on CI boxes that have no GPU.
	macro_rules! parity_sweep_test {
		($name:ident, $sweep:path) => {
			#[test]
			fn $name()
			{
				let results = $sweep();
				assert!(
					!results.is_empty(),
					concat!(
						stringify!($sweep),
						" returned no cases — a sweep that ",
						"asserts nothing passes vacuously, which is worse than failing"
					)
				);
				let failed: Vec<&(String, bool, String)> =
					results.iter().filter(|(_, ok, _)| !ok).collect();
				assert!(
					failed.is_empty(),
					"{}/{} parity cases FAILED: {:#?}",
					failed.len(),
					results.len(),
					failed
				);
			}
		};
	}

	parity_sweep_test!(parity_controller_train, run_controller_train_parity_test);
	parity_sweep_test!(
		parity_controller_train_seeded,
		run_controller_train_seeded_parity_test
	);
	parity_sweep_test!(
		parity_split_train_loop,
		run_controller_split_train_loop_parity_test
	);
	parity_sweep_test!(parity_bptt_window, run_controller_bptt_window_parity_test);
	parity_sweep_test!(
		parity_record_vertical_obs,
		run_controller_record_vertical_obs_parity_test
	);
	parity_sweep_test!(parity_record_obs_pwm, run_controller_record_obs_pwm_parity_test);
	parity_sweep_test!(parity_record_att_est, run_controller_record_att_est_parity_test);
	parity_sweep_test!(parity_state_commit, run_controller_state_commit_parity_test);
	parity_sweep_test!(
		parity_nudge_distance,
		run_controller_nudge_distance_parity_test
	);
	parity_sweep_test!(
		parity_projected_address,
		run_controller_projected_address_parity_test
	);
	parity_sweep_test!(
		parity_candidate_rank,
		run_controller_candidate_rank_parity_test
	);

	/// The STATE layer must become an in-kernel-WRITABLE resident table, because the
	/// bptt walk's section (c) commits to it — today it is only a read-only sorted
	/// export, which is why the walk cannot run on the GPU
	/// (docs/gpu_solve_port_design.md). This proves the state layer lays out and seeds
	/// through the SAME parity-proven SlotTable the output layer uses, so no second
	/// hand-rolled table is introduced.
	#[test]
	fn state_layer_slot_table_seeds_and_round_trips()
	{
		let f = build_parity_fixture(0x57A7_E000).expect("fixture");
		let (_, _, sexp, _) = f.c.gpu_export();
		let n_state = f.c.state_neurons_pub();
		let planted: usize = (0..n_state).map(|n| sexp.counts[n] as usize).sum();
		assert!(
			planted > 0,
			"fixture planted no state cells — the test would be vacuous"
		);

		// One genome, sized like a real window (steps bound the NEW addresses).
		let t = SlotTable::build(&[40u64], n_state, Some(std::slice::from_ref(&sexp)));

		// Layout invariants the kernel's probe mask depends on.
		assert_eq!(
			t.off.len(),
			n_state,
			"one region per (genome, state neuron)"
		);
		for gn in 0..n_state
		{
			let c = t.cap[gn];
			assert!(
				c.is_power_of_two(),
				"cap {c} must be a power of two — the probe uses cap-1 as a mask"
			);
			assert!(
				t.off[gn] as usize + c as usize <= t.markers.len(),
				"region {gn} overruns the table"
			);
			if gn > 0
			{
				assert!(
					t.off[gn] >= t.off[gn - 1] + t.cap[gn - 1],
					"regions {} and {gn} overlap",
					gn - 1
				);
			}
		}

		// Every planted cell must be findable at the slot find_or_claim_slot would
		// probe to, carrying its value — otherwise the kernel would nudge from EMPTY
		// instead of from the accumulated cell, silently changing what training means.
		let mut found = 0usize;
		for n in 0..n_state
		{
			let (e0, ec) = (sexp.offsets[n] as usize, sexp.counts[n] as usize);
			for i in 0..ec
			{
				let (addr, val) = (sexp.keys[e0 + i], sexp.values[e0 + i]);
				let slot = host_lookup_slot(
					&t.markers,
					&t.keys,
					t.off[n] as usize,
					t.cap[n] as usize,
					addr,
				)
				.unwrap_or_else(|| panic!("state cell (n={n}, addr={addr:#x}) not found after seeding"));
				assert_eq!(
					t.values[slot] & 0xFF,
					val as u32,
					"state cell (n={n}, addr={addr:#x}) seeded with the wrong value"
				);
				found += 1;
			}
		}
		assert_eq!(found, planted, "seeded {found} of {planted} state cells");

		// entries() is the readback shape the CPU comparison will use.
		let total: usize = (0..n_state).map(|n| t.entries(n).len()).sum();
		assert_eq!(
			total, planted,
			"entries() must enumerate exactly the planted cells"
		);

		// An address that was never planted must MISS, or the walk would read cells
		// that do not exist.
		let absent = sexp
			.keys
			.iter()
			.max()
			.copied()
			.unwrap_or(0)
			.wrapping_add(0x5EED);
		assert!(
			host_lookup_slot(
				&t.markers,
				&t.keys,
				t.off[0] as usize,
				t.cap[0] as usize,
				absent
			)
			.is_none(),
			"an unplanted address must not resolve to a slot"
		);
	}
	parity_sweep_test!(parity_controller_record, run_controller_record_parity_test);
	parity_sweep_test!(parity_controller_scan, run_controller_scan_parity_test);
	parity_sweep_test!(parity_sep_walk, run_controller_sep_walk_parity_test);
	parity_sweep_test!(parity_accumulator, run_controller_accumulator_parity_test);
	parity_sweep_test!(parity_plant_latch, run_controller_plant_latch_parity_test);

	/// WNN-3 #5: a 72-bit (hashed) state layer is refused by the GPU planter
	/// with Err — before the fix the kernel shifted by up to 71 and returned
	/// garbage cells, and only the CPU reference's assert caught it.
	#[test]
	fn gpu_plant_refuses_wide_state_layer()
	{
		if ControllerTrainer::new().is_err()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		let err = super::controller_plant_latch_parity_at(true, 72).expect_err("sbpn=72 must be refused");
		assert!(err.contains("wider than 64"), "unexpected error: {err}");
		assert!(super::controller_plant_latch_parity_at(true, 64).is_ok(), "64 bits is still a raw address");
	}
	parity_sweep_test!(
		parity_plant_counter,
		run_controller_plant_counter_parity_test
	);
	parity_sweep_test!(parity_plant_bidir, run_controller_plant_bidir_parity_test);
	parity_sweep_test!(parity_mht_lookup, run_controller_mht_lookup_parity_test);
	parity_sweep_test!(
		parity_record_and_scan,
		run_controller_record_and_scan_parity_test
	);
	parity_sweep_test!(
		parity_record_search,
		run_controller_record_search_parity_test
	);
	parity_sweep_test!(
		parity_resolve_conflict,
		run_controller_resolve_conflict_parity_test
	);

	/// Force runtime compilation of controller_rollout.metal with the common.metal
	/// preamble (now sourced from ../core/shaders after the 2026-06-19 crate split).
	/// A bad include_str! path or a common.metal/controller_rollout collision fails
	/// HERE, not mid-run.
	#[test]
	fn controller_rollout_shader_compiles()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		ControllerRolloutEvaluator::new().expect("controller_rollout.metal");
	}

	/// W2 layout guard: RolloutParams is all-4-byte tightly packed and must
	/// stay in field-for-field lockstep with the Metal `Params` struct
	/// (71 fields as of the ABI-12 memory_mode; verified against
	/// shaders/controller_rollout.metal `struct Params` 12/07/2026). A size
	/// change here without the matching Metal edit is the layout-drift bug
	/// class this pins — when it fires, count the Metal fields FIRST, then
	/// update both sides together.
	#[test]
	fn rollout_params_size_lockstep()
	{
		// 71 pre-W2.4 + 4 (D5 dropout_prob/len, D6 obs_delay, D7 torque jitter)
		// + 1 (output_decode, 03/08/2026) = 76, both sides counted field-for-field
		// against shaders/controller_rollout.metal `struct Params`.
		//
		// output_decode was inserted right after memory_mode rather than appended
		// after the W2.4 block — in BOTH structs, at the same position, so the
		// layouts still agree. The "append at END" convention is about keeping the
		// two in step, not about any absolute ordering; what matters is that the
		// edits are paired. This assert is what makes that enforceable.
		// + 35 (firmware PID cascade, 05/08/2026) = 111. The cascade block is
		// pidfw_on(1) + att(12) + rate(12) + out_limit_n(1) + hover_n(1) +
		// k_thrust(1) + decimation(1) + lpf(5) + filter_on(1), appended at the END of
		// BOTH structs in the same order. Every field is 4 bytes, so the two layouts
		// stay sequential with no padding to reason about — and THIS assert is what
		// caught the mismatch the moment only one side had been edited.
		// + 5 (L1 d̂ observer, 06/08/2026) = 116. The count is in 4-byte WORDS, not
		// fields: dhat_on(1) + dhat_b[3](3) + dhat_l_gain(1). Appended at the END of
		// BOTH structs in the same order.
		// + 1 (delta_gamma, non-uniform delta alphabet, 09/08/2026) = 117. Appended
		// at the END of BOTH structs. This assert did its job again: the gamma work
		// edited the Rust struct first and the suite failed until the Metal Params
		// gained the matching trailing float.
		// + 2 (dhat_ff + dhat_ff_clamp, output-side disturbance observer,
		// 10/08/2026) = 119. Same lockstep rule.
		// + 1 (motor_settling_time_s, Molchanov eq. 7 motor lag, 12/08/2026)
		// = 120. This assert did its job a third time: the lag work edited the
		// Rust struct and the suite failed until the Metal Params gained the
		// matching trailing float.
		// + 8 (scope C stage 1, 13/08/2026) = 128: obs_collective_cmd(1) +
		// obs_alt_err(1) + obs_vz(1) + translation_on(1) + mass(1) +
		// target_altitude(1) + collective_cmd_frac(1) + lambda_alt(1). The
		// per-step vert_* observation is NOT here: it lives in the kernel's
		// stack-local FwdParams, refreshed in-loop from its own z/vz.
		// + 3 (scope C stage 2, 14/08/2026) = 131: obs_pos_err_xy(1) +
		// obs_vel_xy(1) + lambda_pos(1). Same lockstep rule; the per-step
		// horizontal obs lives in FwdParams like the vertical one.
		// + 10 (ABI 32, 31/10/2026) = 143: imu_specific_force(1) + rotor_drag(1) +
		// att_ref_on(1) + att_ref_bxy/omega/zeta/max_tilt(4) + att_est_on(1) +
		// est_kp(1) + est_ki(1). Same lockstep rule.
		// + 11 (ABI 38 CTBR): ctbr_on(1) + ctbr_range(4) + ctbr_gamma(4) +
		// ctbr_hover_pwm(1) + ctbr_outer_pid(1). Same lockstep rule.
		// + 10 (CTRL-38, ABI 41): cas_rate_i(1) + cas_dhat(1) + cas_c(3) + cas_clamp(3)
		// + cas_kt(1) + cas_l_gain(1). Same lockstep rule.
		// + 7 (CTRL-48, ABI 45): cas_resid(1) + cas_resid_inv_a(3) + cas_resid_w(3).
		// + 1 (CTRL-46, ABI 46): abp_on.
		// + 1 (ARM 3, 12/11/2026): yaw_integral_leak.
		// + 8 (L3 of block 10, ABI 51): alt_int_on + alt_int_g[7].
		// + 5 (L1 of block 10, ABI 51): tre_on + tre_shape[4].
		// + 2 (L2y of block 10, ABI 51): yte_on + yte_kappa.
		// + 1 (L2y' of block 10, ABI 52): ytp_kappa.
		// + 1 (lever 1, ABI 55): yfe_on.
		// + 1 (ABI 57): delta_max_yaw.
		// + 2 (ABI 58): yff_on + yff_ct.
		// + 6 (ABI 62): cas_rate_i_mask + cas_rerr_mask + cas_rerr_alpha + cas_rerr_inv[3].
		// + 1 (ABI 63): delta_leak_yaw.
		// + 1 (ABI 64): ylead_tau.
		// + 2 (ABI 65, CTRL-86): motor_settling_time_down_s + pwm_min.
		// + 3 (ABI 66, CTRL-83): twin_settling_time_s + payload_step_idx + payload_mass_scale.
		// (ABI 68, CTRL-87: no new word — the lag spread is the FC_EP_LAG(8) specialization.)
		// + 7 (ABI 71, CTRL-84): mlp_in/h0/h1/out/act/off/stride.
		// + 12 (ABI 75, CTRL-100): ps_f[8] + ps_u[4], the position sensor = 225.
		// + 9 (ABI 78, CTRL-101): trk_n/ev/ar/rows/lead/per_ep/off/w0 + trk_crash_m = 234.
		// + 2 (Amendment 2): trk_g5_cos / trk_g5_sin = 236.
		// + 1 (CTRL-117, ABI 85): trk_att_lead = 237.
		// + 17 (CTRL-131/132, ABI 86): xt_n, xt_posi, xt_leak, xt_gain, xt_twin_n, xt_src[12] = 254.
		// + 1 (CTRL-144 arm B, ABI 88): xt_fz = 255.
		// + 4 (ABI 101, CTRL-157): xt_src[12] -> xt_src[16] (MAX_TWINS) = 259.
		// + 1 (ABI 101, CTRL-155 A1): ctbr_abs_mask = 260.
		// + 1 (ABI 101, CTRL-155 A2): cas_sp_prev = 261.
		// + 1 (ABI 114, CTRL-173): ain_fail_m = 262. + 1 (ABI 115, CTRL-173): pidfw_dt = 263.
		assert_eq!(mem::size_of::<RolloutParams>(), 280 * 4); // 263 + 17 (ABI 116, CTRL-175): xp_off, mlpx // +1 frame_stride (15/08/2026)  // +1 out_full_window (14/08/2026 arm D)
	}

	// ===== Overactuated Phase 1 (step 2): geometry rollout parity ============
	//
	// CPU oracle = the SAME closed loop the production CPU eval runs, but on
	// step_n (generic N-rotor torque). The kernel's geometry branch mirrors
	// body_torque_asym's accumulation order exactly, so CPU↔GPU on the SAME
	// path gets a tight tolerance; quad-geometry vs the legacy quad expression
	// computes the same value with DIFFERENT float rounding order (cross
	// products vs the closed-form mixer), so that cross-check is loose.

	use crate::controller::{
		compute_reward, monotonicity_violations_core, yaw_from_quat_rs, AttitudeSim,
	};
	use crate::overactuated::RotorGeometry;
	use rand::{rngs::SmallRng, Rng, SeedableRng};

	const SIM_DT: f32 = 0.001;
	const SIM_ARM: f32 = 0.075;
	const SIM_KT: f32 = 2.4;
	const SIM_KD: f32 = 0.05;
	const SIM_INERTIA: [f32; 3] = [0.0023, 0.0023, 0.0046];
	const SIM_G: f32 = 9.81;

	/// 9-float geometry rows (the set_geometry contract) from a RotorGeometry.
	fn rows_from(geo: &RotorGeometry) -> Vec<[f32; 9]>
	{
		geo
			.rotors
			.iter()
			.map(|r| {
				[
					r.position[0],
					r.position[1],
					r.position[2],
					r.axis[0],
					r.axis[1],
					r.axis[2],
					r.spin,
					r.k_thrust,
					r.k_drag,
				]
			})
			.collect()
	}

	/// Tiny controller (9 base features, no extras, absolute PWM). `plant`
	/// fills EVERY address of both memories with pseudorandom QUAD cells so
	/// the rollout exercises real state/output dynamics; false leaves them
	/// EMPTY (decode = hover 0.5 → constant-PWM, physics-only rollout).
	fn test_controller(num_motors: usize, seed: u64, plant: bool) -> WnnController
	{
		test_controller_mode(num_motors, seed, plant, 2)
	}

	/// Mode-parameterized twin (ABI 12): plants MODE-NATIVE cells — QUAD draws
	/// 0..3; TERNARY/BINARY draw {FALSE=0, TRUE=1} (2 is the EMPTY/unwritten
	/// sentinel and 3 is invalid outside QUAD).
	fn test_controller_mode(
		num_motors: usize,
		seed: u64,
		plant: bool,
		memory_mode: u8,
	) -> WnnController
	{
		let (levels, bpf, window, n_state, sbpn, obpn) =
			(4usize, 3usize, 2usize, 8usize, 8usize, 8usize);
		let num_features = 9usize;
		let frame_bits = num_features * bpf;
		let mut rng = SmallRng::seed_from_u64(seed);
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|_| rng.gen_range(-5.0f32..5.0))
			.collect();
		// Connections stay inside the POPULATED input regions ([K frames |
		// prev-state MSBs] for state; [current frame | new-state MSBs] for output).
		let state_in = window * frame_bits + n_state;
		let state_connections: Vec<i64> = (0..n_state * sbpn)
			.map(|_| rng.gen_range(0..state_in) as i64)
			.collect();
		let num_out = num_motors * levels;
		let out_in = frame_bits + n_state;
		let output_connections: Vec<i64> = (0..num_out * obpn)
			.map(|_| rng.gen_range(0..out_in) as i64)
			.collect();
		let mut c = WnnController::new_core(
			num_motors,
			levels,
			bpf,
			window,
			n_state,
			sbpn,
			obpn,
			thresholds,
			state_connections,
			output_connections,
			false,
			0.15,
			0.98,
			1.0, // delta-control off (absolute PWM)
			false,
			false,
			false,
			false,
			false, // H2 obs extras off
			false,
			false,
			false,
			0.99,
			1.0,
			SIM_DT,
			false,
			1, // decouple off, action_repeat 1
			memory_mode,
			None, // output_decode: mode default (anchor)
			None,
			0.05,
			false,
			0.30, // dhat_b/ff: observer OFF (anchor)
			false,
			false,
			false, // stage-1 vertical channel OFF
			false,
			false, // stage-2 horizontal channel OFF
			false, // output_full_window OFF (legacy layout)
			1,     // frame_stride = 1 (legacy every-step window)
		)
		.expect("test controller");
		if plant
		{
			let cell_hi = if CellMode::of(memory_mode).is_quad_family()
			{
				4u8
			}
			else
			{
				2u8
			};
			let mut state_cells = Vec::new();
			for n in 0..n_state
			{
				for a in 0..(1u64 << sbpn)
				{
					state_cells.push((n, a, rng.gen_range(0u8..cell_hi)));
				}
			}
			let mut output_cells = Vec::new();
			for n in 0..num_out
			{
				for a in 0..(1u64 << obpn)
				{
					output_cells.push((n, a, rng.gen_range(0u8..cell_hi)));
				}
			}
			c.restore_cells(state_cells, output_cells);
		}
		c
	}

	/// Per-episode initial conditions: random small tilts (≤ ~17°, w-first
	/// quats, normalized) + modest body rates.
	fn test_episodes(seed: u64, n: usize) -> (Vec<f32>, Vec<f32>)
	{
		let mut rng = SmallRng::seed_from_u64(seed);
		let mut q0 = Vec::with_capacity(n * 4);
		let mut w0 = Vec::with_capacity(n * 3);
		for _ in 0..n
		{
			let ax = [
				rng.gen_range(-1.0f32..1.0),
				rng.gen_range(-1.0f32..1.0),
				rng.gen_range(-1.0f32..1.0),
			];
			let norm = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
				.sqrt()
				.max(1e-6);
			let half = rng.gen_range(-0.3f32..0.3) * 0.5;
			let (s, c) = half.sin_cos();
			q0.extend_from_slice(&[c, ax[0] / norm * s, ax[1] / norm * s, ax[2] / norm * s]);
			for _ in 0..3
			{
				w0.push(rng.gen_range(-1.0f32..1.0));
			}
		}
		(q0, w0)
	}

	/// CPU oracle: the cpu_score closed loop on step_n (geometry edition).
	/// Aggregation mirrors the GPU host exactly: per-episode means, averaged
	/// over episodes; jerk normalized per episode; mono = LAST decision step's
	/// violations (the kernel's mono_last). Returns [reward, err, stable, jerk, mono].
	fn cpu_oracle_geometry(
		c: &mut WnnController,
		rows: &[[f32; 9]],
		asym: Option<Vec<f32>>,
		q0: &[f32],
		omega0: &[f32],
		num_eps: usize,
		steps: usize,
	) -> [f64; 5]
	{
		let mut sim = AttitudeSim::new(SIM_DT, SIM_ARM, SIM_KT, SIM_KD, SIM_INERTIA, SIM_G);
		sim
			.set_geometry_core(rows.to_vec())
			.expect("oracle geometry");
		sim.set_rotor_asym_core(asym).expect("oracle asym");
		let (num_motors, levels, ..) = c.gpu_dims();
		let stable_thresh = 5.0_f64.to_radians();
		let (mut sum_reward, mut sum_err, mut sum_jerk, mut sum_mono) =
			(0.0f64, 0.0f64, 0.0f64, 0.0f64);
		let mut n_stable = 0usize;
		for ep in 0..num_eps
		{
			let q = [q0[ep * 4], q0[ep * 4 + 1], q0[ep * 4 + 2], q0[ep * 4 + 3]];
			let om = [omega0[ep * 3], omega0[ep * 3 + 1], omega0[ep * 3 + 2]];
			c.reset(yaw_from_quat_rs(q));
			sim.reset(Some(q), Some(om));
			let mut ep_sum_err = 0.0f64;
			let mut ep_jerk = 0.0f64;
			let mut ep_jerk_count = 0usize;
			let mut prev_pwm = vec![0.5f32; num_motors];
			let mut first = true;
			let mut ep_steps = 0usize;
			let mut diverged = false;
			let mut mono_last = 0.0f64;
			for _t in 0..steps
			{
				if sim.is_unstable()
				{
					diverged = true;
					break;
				}
				let (gyro, accel) = sim.read_imu();
				let pwm = c.step(gyro, accel, [0.0, 0.0, 0.0]);
				if !first
				{
					let mut dj = 0.0f64;
					for m in 0..num_motors
					{
						let d = (pwm[m] - prev_pwm[m]) as f64;
						dj += d * d;
					}
					ep_jerk += dj.sqrt();
					ep_jerk_count += 1;
				}
				prev_pwm.copy_from_slice(&pwm);
				first = false;
				mono_last = monotonicity_violations_core(
					&c.get_last_output_cells(),
					levels,
					num_motors,
					c.memory_mode_u8(),
					c.output_decode_u8(),
				)
				.expect("mono") as f64;
				sim.step_n_core(&pwm).expect("step_n");
				let err = sim.attitude_error(None);
				sum_reward += compute_reward(err, 0.0, 0, 0.0, 0.0) as f64;
				ep_sum_err += err as f64;
				ep_steps += 1;
			}
			let mean_err = ep_sum_err / ep_steps.max(1) as f64;
			sum_err += mean_err;
			sum_jerk += if ep_jerk_count > 0
			{
				ep_jerk / ep_jerk_count as f64
			}
			else
			{
				0.0
			};
			sum_mono += mono_last;
			if !diverged && mean_err <= stable_thresh
			{
				n_stable += 1;
			}
		}
		let n = num_eps as f64;
		[
			sum_reward / n,
			sum_err / n,
			n_stable as f64 / n,
			sum_jerk / n,
			sum_mono / n,
		]
	}

	// ===== Firmware PID cascade: GPU (pidfw_step) vs CPU (AttitudePidFirmwareRs) ====
	//
	// The cascade's oracle is the Rust twin, NOT cpu_score::rollout_one — that scorer has
	// no quad-PID residual path at all (alloc baseline only), which is also why Metal's
	// LEGACY pid_step never had a Rust parity test. See pid_firmware.rs for the twin's own
	// golden test against the Python reference; this test closes the last link in the
	// chain Python -> Rust -> Metal.
	//
	// Plant is cf21_brushless (fixed moment arm) so the loop is genuinely stable —
	// parity on a diverging trajectory is meaningless, because chaos amplifies the
	// f32-kernel / f64-CPU difference without any bug being present.
	const BL_ARM: f32 = 0.070710678;
	const BL_KT: f32 = 0.2;
	const BL_KD: f32 = 0.0056927884437141703;
	const BL_INERTIA: [f32; 3] = [3.003982457e-05, 3.019189704e-05, 5.304310132e-05];
	const BL_HOVER_N: f32 = 0.096383250;

	/// SI gains from wnn.control.pid_firmware `_SiGains.from_firmware(cf21_brushless)`,
	/// and lpf2p coefficients precomputed exactly as the host does at 500 Hz / 30 Hz.
	fn bl_pidfw_cfg(decimation: u32) -> PidFwCfg
	{
		// Filter coefficients come FROM the Rust filter rather than a hardcoded copy, so
		// the two implementations cannot drift and so a non-500 Hz cascade is handed the
		// right filter automatically.
		let lpf = bl_pidfw_rs(decimation)
			.rate_lpf_coeffs()
			.expect("filter on");
		PidFwCfg {
			att: [
				6.0, 3.0, 0.0, 0.34906585, 6.0, 3.0, 0.0, 0.34906585, 6.0, 1.0, 0.35, 6.28318531,
			],
			rate: [
				0.0349711022,
				0.0699422043,
				0.000437138777,
				0.581194641,
				0.0349711022,
				0.0699422043,
				0.000437138777,
				0.581194641,
				0.0209826613,
				0.00292008703,
				0.0,
				2.90946386,
			],
			out_limit_n: 0.0999984741,
			hover_n: BL_HOVER_N,
			k_thrust: BL_KT,
			decimation, // 1 kHz sim / ATTITUDE_RATE
			dt: bl_pidfw_rs(decimation).rate_stage().dt_rate() as f32, // CTRL-173 (ABI 115)
			lpf: [
				lpf[0] as f32,
				lpf[1] as f32,
				lpf[2] as f32,
				lpf[3] as f32,
				lpf[4] as f32,
			],
			filter_on: 1,
		}
	}

	/// SI gains as above. attitude_hz = 1000 / decimation, so decimation 2 is the real
	/// 500 Hz firmware rate and larger values are deliberate probes of the HOLD path.
	fn bl_pidfw_rs(decimation: u32) -> crate::pid_firmware::AttitudePidFirmwareRs
	{
		const ATT: [f64; 12] = [
			6.0, 3.0, 0.0, 0.34906585, 6.0, 3.0, 0.0, 0.34906585, 6.0, 1.0, 0.35, 6.28318531,
		];
		const RATE: [f64; 12] = [
			0.0349711022,
			0.0699422043,
			0.000437138777,
			0.581194641,
			0.0349711022,
			0.0699422043,
			0.000437138777,
			0.581194641,
			0.0209826613,
			0.00292008703,
			0.0,
			2.90946386,
		];
		crate::pid_firmware::AttitudePidFirmwareRs::from_si_arrays(
			ATT,
			RATE,
			0.0999984741,
			BL_HOVER_N as f64,
			BL_KT as f64,
			1000,
			1000.0 / decimation as f64,
			30.0,
		)
		.expect("cascade builds")
	}

	/// CPU oracle: mirrors the kernel's composed loop exactly — cascade base, WNN signed
	/// residual on top, jerk measured on the COMPOSED pwm.
	fn cpu_oracle_pidfw(
		c: &mut WnnController,
		q0: &[f32],
		omega0: &[f32],
		num_eps: usize,
		steps: usize,
		scale: f32,
		clamp_r: f32,
		decimation: u32,
	) -> [f64; 5]
	{
		let mut sim = AttitudeSim::new(SIM_DT, BL_ARM, BL_KT, BL_KD, BL_INERTIA, SIM_G);
		let (num_motors, levels, ..) = c.gpu_dims();
		let stable_thresh = 5.0_f64.to_radians();
		let (mut sum_reward, mut sum_err, mut sum_jerk, mut sum_mono) =
			(0.0f64, 0.0f64, 0.0f64, 0.0f64);
		let mut n_stable = 0usize;
		for ep in 0..num_eps
		{
			let q = [q0[ep * 4], q0[ep * 4 + 1], q0[ep * 4 + 2], q0[ep * 4 + 3]];
			let om = [omega0[ep * 3], omega0[ep * 3 + 1], omega0[ep * 3 + 2]];
			c.reset(yaw_from_quat_rs(q));
			sim.reset(Some(q), Some(om));
			let mut pid = bl_pidfw_rs(decimation);
			pid.reset();
			let (mut ep_sum_err, mut ep_jerk) = (0.0f64, 0.0f64);
			let mut ep_jerk_count = 0usize;
			let mut prev_pwm = [0.5f32; 4];
			let (mut first, mut ep_steps, mut diverged) = (true, 0usize, false);
			let mut mono_last = 0.0f64;
			for _t in 0..steps
			{
				if sim.is_unstable()
				{
					diverged = true;
					break;
				}
				let (gyro, accel) = sim.read_imu();
				let wnn = c.step(gyro, accel, [0.0, 0.0, 0.0]);
				// Same q/gyro the kernel's pidfw_step sees: true attitude, noisy gyro.
				let base = pid.step_f32(sim.quaternion(), gyro, [0.0, 0.0, 0.0]);
				let neutral = c.neutral_f32();
				let mut pwm = [0.0f32; 4];
				for m in 0..4
				{
					let r = ((wnn[m] - neutral) * scale).clamp(-clamp_r, clamp_r);
					pwm[m] = (base[m] + r).clamp(0.0, 1.0);
				}
				if !first
				{
					let mut dj = 0.0f64;
					for m in 0..num_motors
					{
						let d = (pwm[m] - prev_pwm[m]) as f64;
						dj += d * d;
					}
					ep_jerk += dj.sqrt();
					ep_jerk_count += 1;
				}
				prev_pwm = pwm;
				first = false;
				mono_last = monotonicity_violations_core(
					&c.get_last_output_cells(),
					levels,
					num_motors,
					c.memory_mode_u8(),
					c.output_decode_u8(),
				)
				.expect("mono") as f64;
				sim.step(pwm);
				let err = sim.attitude_error(None);
				sum_reward += compute_reward(err, 0.0, 0, 0.0, 0.0) as f64;
				ep_sum_err += err as f64;
				ep_steps += 1;
			}
			let mean_err = ep_sum_err / ep_steps.max(1) as f64;
			sum_err += mean_err;
			sum_jerk += if ep_jerk_count > 0
			{
				ep_jerk / ep_jerk_count as f64
			}
			else
			{
				0.0
			};
			sum_mono += mono_last;
			if !diverged && mean_err <= stable_thresh
			{
				n_stable += 1;
			}
		}
		let n = num_eps as f64;
		[
			sum_reward / n,
			sum_err / n,
			n_stable as f64 / n,
			sum_jerk / n,
			sum_mono / n,
		]
	}

	#[test]
	fn gpu_pidfw_cascade_matches_cpu_twin()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		let (num_eps, steps) = (8usize, 2000usize);
		let (q0, w0) = test_episodes(0xF19FA, num_eps);
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		// TWO decimations on purpose. 2 is the real firmware rate (500 Hz). 10 is a probe
		// of the HOLD path: the cascade output is then reused for 10 physical steps, so a
		// kernel that failed to hold — or held the wrong value, or used the wrong dt —
		// diverges far outside tolerance. At decimation 2 alone the difference between
		// holding and not holding hides inside the tolerance, because the output moves
		// slowly against a 1 ms step; that was a measured gap in the first version of
		// this test, and this is the fix for it.
		for decimation in [2u32, 10u32]
		{
			// EMPTY memories ⇒ the WNN decodes to neutral ⇒ residual is exactly 0, so the
			// composed action IS the cascade. That isolates pidfw_step, which is the point.
			let mut c = test_controller(4, 0xC5, false);
			let residual = ResidualCfg {
				scale: 1.0,
				clamp: 0.4,
				pid: [0.0; 10],
				cascade: Some(bl_pidfw_cfg(decimation)),
			};
			let gpu = ev
				.score(
					&[&c],
					&q0,
					&w0,
					num_eps,
					steps,
					(SIM_DT, BL_ARM, BL_KT, BL_INERTIA, SIM_G),
					BL_KD,
					0.0,
					[0.0, 0.0, 0.0],
					None,
					Some(residual),
					None,
					None,
					None,
				)
				.expect("gpu score");
			let cpu = cpu_oracle_pidfw(&mut c, &q0, &w0, num_eps, steps, 1.0, 0.4, decimation);
			// f32 kernel vs f64 CPU over 2000 steps through a decimated cascade with a
			// 2-pole filter: the filter's recursion accumulates the rounding difference,
			// so this is looser than the memoryless alloc parity. Anything structural (a
			// swapped mixer sign, a dropped hold, an unfiltered D) is orders of magnitude
			// larger.
			for (i, name) in ["reward", "err", "stable", "jerk", "mono"]
				.iter()
				.enumerate()
			{
				assert_rel_close(
					gpu[0][i],
					cpu[i],
					2e-2,
					1e-3,
					&format!("pidfw dec={decimation} {name}"),
				);
			}
			// Guard against a vacuous pass: the cascade must actually be flying.
			assert!(
				gpu[0][1] > 1e-4,
				"vacuous rollout at dec={decimation} (err={})",
				gpu[0][1]
			);
		}
		// At the real firmware rate the cascade must also STABILIZE the vehicle — a
		// parity test that agreed on a diverging trajectory would be worthless.
		let mut c = test_controller(4, 0xC5, false);
		let residual = ResidualCfg {
			scale: 1.0,
			clamp: 0.4,
			pid: [0.0; 10],
			cascade: Some(bl_pidfw_cfg(2)),
		};
		let gpu = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, BL_ARM, BL_KT, BL_INERTIA, SIM_G),
				BL_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				Some(residual),
				None,
				None,
				None,
			)
			.expect("gpu score");
		let _ = &mut c;
		assert_eq!(
			gpu[0][2], 1.0,
			"cascade failed to stabilize (stable={})",
			gpu[0][2]
		);
	}
	/// ABI 38 pin: the GPU residual firmware-cascade rows (pidfw_step, which ABI 38
	/// splits into an attitude half and a rate half for the cascade controller) at
	/// decimation 2 and 10, captured on the ABI-37 kernel (15d5bbf0) before the
	/// split. Not a bit may move.
	// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
	// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
	// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0x3c0f_f20c_e3de_b130, 0x7d9c_76ce_bc6b_6ebb
	const ABI37_GPU_PIDFW_ROWS: [u64; 2] = [0x5fda_4d06_0a15_fd10 /* ABI 116: 0x577c_dea7_ab2c_414e */, 0xa262_7957_c033_9ae0 /* ABI 116: 0x549c_006c_167d_9665 */ /* ABI 114: 0x87ac_39f7_3cde_76d3 */];

	#[test]
	fn abi38_gpu_pidfw_residual_rows_bit_identical_to_abi37()
	{
		if std::env::var("WNN_SKIP_GPU_TESTS").is_ok() || Device::system_default().is_none()
		{
			return;
		}
		let (num_eps, steps) = (8usize, 2000usize);
		let (q0, w0) = test_episodes(0xF19FA, num_eps);
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		let mut got = Vec::new();
		for decimation in [2u32, 10u32]
		{
			let c = test_controller(4, 0xC5, false);
			let residual = ResidualCfg { scale: 1.0, clamp: 0.4, pid: [0.0; 10], cascade: Some(bl_pidfw_cfg(decimation)) };
			let gpu = ev
				.score(&[&c], &q0, &w0, num_eps, steps, (SIM_DT, BL_ARM, BL_KT, BL_INERTIA, SIM_G), BL_KD, 0.20, [0.0; 3], None, Some(residual), None, None, None)
				.expect("gpu score");
			got.push(digest_rows(&gpu[0]));
		}
		eprintln!("[abi38-pin] gpu pidfw residual rows {got:#018x?}");
		assert_eq!(got[..], ABI37_GPU_PIDFW_ROWS[..], "GPU residual firmware cascade moved vs ABI 37");
	}

	/// ABI 38 LABEL-REPLAY IDENTITY on the GPU (design §2.1): a cascade population
	/// whose outer setpoint is the kernel's firmware ATTITUDE half (ctbr_outer_pid —
	/// "a decode equal to the PID teacher's label") flown through the CTBR rate half
	/// scores like the firmware cascade itself (the residual baseline with a zero
	/// residual), at lag 0 and 0.20, with L4C-like weather. To f32 ROUNDING, not
	/// bit-exact: the residual's pidfw_step keeps its ABI-37 fused text (pinned) and
	/// Metal contracts the split halves differently (measured worst rel 2.2e-7 over
	/// 2000 steps). The CPU identity (abi38_tests::label_replay_identity_cpu) is
	/// bit-exact.
	#[test]
	fn abi38_gpu_label_replay_identity()
	{
		if std::env::var("WNN_SKIP_GPU_TESTS").is_ok() || Device::system_default().is_none()
		{
			return;
		}
		let (num_eps, steps) = (8usize, 2000usize);
		let (q0, w0) = test_episodes(0xF19FA, num_eps);
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		let rs = bl_pidfw_rs(2);
		let spec = crate::ctbr::CtbrSpec {
			rate_gains: [
				0.0349711022, 0.0699422043, 0.000437138777, 0.581194641, 0.0349711022, 0.0699422043, 0.000437138777,
				0.581194641, 0.0209826613, 0.00292008703, 0.0, 2.90946386,
			],
			out_limit_n: 0.0999984741,
			hover_n: BL_HOVER_N as f64,
			k_thrust: BL_KT as f64,
			main_loop_hz: 1000,
			attitude_hz: 500.0,
			lpf_hz: 30.0,
			range: [0.25, 4.2, 4.2, 1.6],
			gamma: [1.0, 2.0, 2.0, 2.0],
			obs_rate_i: false,
			obs_dhat_plant: None,
			obs_dhat_residual_plant: None,
			obs_rate_i_axes: crate::rate_err_lpf::AXES_ALL,
			obs_rate_err_tau: None,
			obs_rate_err_axes: crate::rate_err_lpf::AXES_ALL,
			absolute_banks: 0,
		obs_sp_prev: false,
		};
		assert_eq!(spec.rate_stage().decimation(), rs.decimation());
		let att = bl_pidfw_cfg(2).att;
		let dist = crate::controller::Disturbance {
			tau_bias: [0.0; 3],
			gust_sigma: 0.0,
			gust_tau_c: 0.1,
			motor_asym: [1.12, 0.9, 1.05, 0.95],
			gyro_sigma: 0.0107,
			gyro_bias_walk: 3.9e-5,
			accel_sigma: 0.126,
			dropout_prob: 0.0,
			dropout_len_steps: 0,
			obs_delay_steps: 0,
			torque_scale_jitter: 0.2,
			seed: 99,
		};
		for lag in [0.0f32, 0.20]
		{
			let mut cascade = test_controller(4, 0xC5, false);
			cascade.enable_ctbr(spec.clone()).expect("ctbr");
			// The residual reference flies the SAME f32 stage the CTBR kernel is handed.
			let stage = CtbrGpu::from_controller(&cascade).expect("ctbr gpu").stage;
			let plain = test_controller(4, 0xC5, false);
			let residual = ResidualCfg { scale: 1.0, clamp: 0.4, pid: [0.0; 10], cascade: Some(PidFwCfg { att, ..stage }) };
			let reference = ev
				.score(&[&plain], &q0, &w0, num_eps, steps, (SIM_DT, BL_ARM, BL_KT, BL_INERTIA, SIM_G), BL_KD, lag, [0.0; 3], Some(dist), Some(residual), None, None, None)
				.expect("residual score");
			ev.test_ctbr_outer_pid.set(Some(att));
			let got = ev
				.score(&[&cascade], &q0, &w0, num_eps, steps, (SIM_DT, BL_ARM, BL_KT, BL_INERTIA, SIM_G), BL_KD, lag, [0.0; 3], Some(dist), None, None, None, None)
				.expect("ctbr score");
			ev.test_ctbr_outer_pid.set(None);
			eprintln!("[abi38] GPU identity T={lag}: err {:.6}/{:.6} stable {}/{}", got[0][1], reference[0][1], got[0][2], reference[0][2]);
			let worst = got[0].iter().zip(&reference[0]).map(|(a, b)| ((a - b).abs() / b.abs().max(1e-12), a, b)).fold((0.0f64, 0.0, 0.0), |m, (r, a, b)| if r > m.0 { (r, *a, *b) } else { m });
			eprintln!("[abi38] GPU identity T={lag}: worst rel diff {:.3e} ({} vs {})", worst.0, worst.1, worst.2);
			assert!(reference[0][1] > 1e-4 && reference[0][2] > 0.5, "vacuous reference rollout");
			assert_eq!(got[0][2], reference[0][2], "T={lag}: stable fraction differs");
			assert!(worst.0 < 1e-6, "T={lag}: GPU cascade departs from the GPU firmware cascade (rel {:.3e})", worst.0);
		}
	}

	// SENSITIVITY, MEASURED BY MUTATION (05/08/2026) — recorded so nobody assumes more
	// coverage than this test has:
	//   - GPU filter_on 1 -> 0 (CPU oracle unchanged): FAILS. Good; the filter is the term
	//     that decides stability and it is covered.
	//   - GPU decimation mismatched against the oracle: FAILS at dec=10 (it passed when the
	//     test only ran dec=2, which is why dec=10 is here). The HOLD path is covered.

	fn assert_rel_close(gpu: f64, cpu: f64, rel: f64, abs_floor: f64, what: &str)
	{
		let tol = abs_floor.max(cpu.abs() * rel);
		assert!(
			(gpu - cpu).abs() <= tol,
			"{what}: gpu={gpu} cpu={cpu} (|Δ|={} > tol={tol})",
			(gpu - cpu).abs()
		);
	}

	/// The perturbed octo the physics tests share: baked per-rotor asym +
	/// tilt/position error — every new field of the RotorGpu table is live.
	fn perturbed_octo() -> (Vec<[f32; 9]>, Vec<f32>)
	{
		let tilt = [0.8f32, -1.2, 0.5, -0.3, 1.0, -0.7, 0.2, -0.9].map(|d: f32| d.to_radians());
		let pos_err: Vec<[f32; 3]> = (0..8)
			.map(|i| [0.001 * (i as f32 - 3.5), -0.0008 * (i as f32 - 3.5), 0.0005])
			.collect();
		let geo = RotorGeometry::octo_x(SIM_ARM, SIM_KT, SIM_KD).perturbed(&tilt, &pos_err);
		let asym = vec![0.98f32, 1.02, 1.01, 0.99, 1.015, 0.985, 1.005, 0.995];
		(rows_from(&geo), asym)
	}

	#[test]
	fn rotor_table_builder_validates_and_bakes()
	{
		// Length gates.
		assert!(build_rotor_table(&[], None).is_err());
		assert!(build_rotor_table(&vec![[0.0f32; 9]; 9], None).is_err());
		let rows = rows_from(&RotorGeometry::quad_plus(SIM_ARM, SIM_KT, SIM_KD));
		assert!(
			build_rotor_table(&rows, Some(&[1.0, 1.0])).is_err(),
			"asym len mismatch"
		);
		// Axis normalization mirrors set_geometry_core; asym bakes into k_thrust.
		let raw = [[0.1f32, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, SIM_KT, SIM_KD]];
		let t = build_rotor_table(&raw, Some(&[0.9])).unwrap();
		assert!(
			(t[0].az - 1.0).abs() < 1e-6,
			"axis must normalize: {}",
			t[0].az
		);
		assert!(
			(t[0].k_thrust - SIM_KT * 0.9).abs() < 1e-6,
			"asym must bake: {}",
			t[0].k_thrust
		);
	}

	/// Physics-only tight parity: EMPTY memory ⇒ constant hover PWM ⇒ the
	/// trajectory is pure step_n integration (no discrete controller feedback
	/// to amplify float drift). Perturbed octo + asym makes the torque loop,
	/// table upload, and specialized pipeline all load-bearing.
	#[test]
	fn gpu_octo_geometry_matches_cpu_step_n_hover()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		let (rows, asym) = perturbed_octo();
		let table = build_rotor_table(&rows, Some(&asym)).unwrap();
		let (num_eps, steps) = (16usize, 300usize);
		let (q0, w0) = test_episodes(0xA11CE, num_eps);
		let mut c = test_controller(8, 0xBEEF, false);
		let oracle = cpu_oracle_geometry(&mut c, &rows, Some(asym), &q0, &w0, num_eps, steps);
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		let rows_gpu = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				Some(&table),
				None,
				None,
			)
			.expect("gpu score");
		assert_rel_close(rows_gpu[0][0], oracle[0], 1e-3, 1e-6, "reward");
		assert_rel_close(rows_gpu[0][1], oracle[1], 1e-3, 1e-6, "err");
		assert_eq!(rows_gpu[0][2], oracle[2], "stable rate");
		assert_rel_close(rows_gpu[0][3], oracle[3], 1e-3, 1e-7, "jerk");
		assert_eq!(rows_gpu[0][4], oracle[4], "mono");
		// Non-vacuity: the tilted ICs + perturbed/asym table must produce real
		// attitude error, or the parity above proves nothing about the torque path.
		assert!(
			oracle[1] > 1e-3,
			"hover rollout has no attitude error (err={})",
			oracle[1]
		);
	}

	/// Closed-loop parity on the octo: planted pseudorandom cells drive real
	/// state/output dynamics through the N=8 decode + torque path. Discrete
	/// thermometer decisions amplify float drift near thresholds, so the
	/// tolerance is looser than the hover test — this is the wiring gate
	/// (wrong buffer/pipeline/N would be off by far more than 2%).
	#[test]
	fn gpu_octo_geometry_matches_cpu_step_n_closed_loop()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		let (rows, asym) = perturbed_octo();
		let table = build_rotor_table(&rows, Some(&asym)).unwrap();
		let (num_eps, steps) = (24usize, 300usize);
		let (q0, w0) = test_episodes(0x0C70, num_eps);
		let mut c = test_controller(8, 0xD00D, true);
		let oracle = cpu_oracle_geometry(&mut c, &rows, Some(asym), &q0, &w0, num_eps, steps);
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		let rows_gpu = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				Some(&table),
				None,
				None,
			)
			.expect("gpu score");
		assert_rel_close(rows_gpu[0][0], oracle[0], 2e-2, 1e-4, "reward");
		assert_rel_close(rows_gpu[0][1], oracle[1], 2e-2, 1e-4, "err");
		assert_rel_close(
			rows_gpu[0][2],
			oracle[2],
			0.0,
			1.0 / num_eps as f64 + 1e-9,
			"stable rate",
		);
		assert_rel_close(rows_gpu[0][3], oracle[3], 2e-2, 1e-4, "jerk");
		// Non-vacuity: planted cells must actually vary the PWM (jerk > 0) and
		// the tilted ICs must produce real attitude error — an all-EMPTY memory
		// or a zeroed rotor table would pass the parity above trivially.
		assert!(
			oracle[3] > 1e-4,
			"closed-loop rollout is trivially constant (jerk={})",
			oracle[3]
		);
		assert!(
			oracle[1] > 1e-3,
			"closed-loop rollout has no attitude error (err={})",
			oracle[1]
		);
		// PRODUCTION CPU scorer parity (mono unification 12/07/2026): the rayon
		// batch scorer's rollout_one must agree with the kernel on ALL 5 fitness
		// metrics — including mono (last decision step) and per-episode jerk.
		let mut c2 = test_controller(8, 0xD00D, true);
		let (rows2, asym2) = perturbed_octo();
		let cpu_row = crate::cpu_score::rollout_one(
			&mut c2,
			&q0,
			&w0,
			num_eps,
			steps,
			SIM_DT,
			SIM_ARM,
			SIM_KT,
			SIM_KD,
			SIM_INERTIA,
			SIM_G,
			0.0, // motor_lag_s OFF (axis F anchor)
			[0.0, 0.0, 0.0],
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
			4,
			8,
			Some(&rows2),
			Some(&asym2),
			None,
			1.0,
			0.4,
			None,
			None, None, None,
		);
		for (i, name) in ["reward", "err", "stable", "jerk", "mono"]
			.iter()
			.enumerate()
		{
			assert_rel_close(
				rows_gpu[0][i],
				cpu_row[i],
				2e-2,
				1e-4,
				&format!("cpu_score {name}"),
			);
		}
		// Allocation-effort metric (row index 12): GPU ↔ CPU scorer parity +
		// non-vacuity (an 8-rotor hoverish rollout has effort ≈ 8·0.25 = 2).
		assert_rel_close(rows_gpu[0][12], cpu_row[12], 2e-2, 1e-3, "cpu_score effort");
		assert!(cpu_row[12] > 0.5, "effort metric vacuous: {}", cpu_row[12]);
		// Transient/display metrics (indices 5..12, implemented on CPU 20/07/2026 —
		// they used to be hardcoded 0.0, so CPU-scored runs reported steady=0.00°).
		// Same kernel definitions ⇒ same tolerance family as the fitness metrics.
		for (i, name) in [
			(5usize, "steady"),
			(6, "rise"),
			(7, "settle_abs"),
			(8, "settle_rel"),
			(9, "itae"),
			(10, "iae"),
			(11, "ise"),
		]
		{
			assert_rel_close(
				rows_gpu[0][i],
				cpu_row[i],
				3e-2,
				1e-4,
				&format!("cpu_score {name}"),
			);
		}
		// Non-vacuity: the OLD behavior (all seven hardcoded 0.0) must fail here.
		// A tilted-IC rollout has real steady-state error and non-zero integrals.
		assert!(
			cpu_row[5] > 1e-4,
			"steady vacuous (regressed to hardcoded 0?): {}",
			cpu_row[5]
		);
		assert!(cpu_row[9] > 1e-4, "itae vacuous: {}", cpu_row[9]);
		assert!(cpu_row[10] > 1e-4, "iae vacuous: {}", cpu_row[10]);
		assert!(cpu_row[11] > 1e-6, "ise vacuous: {}", cpu_row[11]);
	}

	/// Quad-as-geometry tracks the legacy quad pipeline on the SAME controller
	/// and episodes. Same physics, different float op order (generic r×F vs
	/// the closed-form mixer) ⇒ loose tolerance. Also proves geometry=None
	/// still dispatches the legacy pipeline after the plumbing.
	#[test]
	fn gpu_quad_geometry_tracks_legacy_quad()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		let rows = rows_from(&RotorGeometry::quad_plus(SIM_ARM, SIM_KT, SIM_KD));
		let table = build_rotor_table(&rows, None).unwrap();
		let (num_eps, steps) = (24usize, 300usize);
		let (q0, w0) = test_episodes(0x5EED, num_eps);
		let c = test_controller(4, 0xF00D, true);
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		let legacy = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				None,
			)
			.expect("legacy score");
		let geom = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				Some(&table),
				None,
				None,
			)
			.expect("geometry score");
		assert_rel_close(
			geom[0][1],
			legacy[0][1],
			2e-2,
			1e-4,
			"err quad-geom vs legacy",
		);
		assert_rel_close(
			geom[0][0],
			legacy[0][0],
			2e-2,
			1e-4,
			"reward quad-geom vs legacy",
		);
	}

	/// L1 (06/08/2026): a controller with `obs_dhat` ON must roll out identically on
	/// GPU and CPU. The d̂ observer is a RECURRENCE over the gyro finite-difference and
	/// the throttle accumulator, so a kernel that dropped the state, seeded it wrong, or
	/// mis-ordered the feature would diverge — the exact class the yaw-anchor bug was.
	/// Quad path (obs_dhat requires the '+' mixer inverse), planted cells so the decode
	/// is live, and BOTH the kernel and the production rayon scorer are checked.
	#[test]
	fn gpu_dhat_feature_matches_cpu_closed_loop()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		let (num_eps, steps) = (16usize, 300usize);
		let (q0, w0) = test_episodes(0x0D8A, num_eps);
		let b = crate::controller::calibrate_control_gains_rs(
			SIM_DT,
			SIM_ARM,
			SIM_KT,
			SIM_KD,
			SIM_INERTIA,
			SIM_G,
			0.5,
			0.05,
		);
		let mut c = test_controller_dhat(0xDEA7, Some(b), false);
		// Sanity: the feature is actually on — 9 base + 3 d̂.
		assert_eq!(c.obs_params().0, 12, "obs_dhat must add exactly 3 features");
		let oracle = cpu_oracle_quad(&mut c, &q0, &w0, num_eps, steps);
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		let rows_gpu = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				None,
			)
			.expect("gpu score");
		assert_rel_close(rows_gpu[0][1], oracle[1], 2e-2, 1e-4, "dhat err");
		assert_rel_close(rows_gpu[0][0], oracle[0], 2e-2, 1e-4, "dhat reward");
		assert_rel_close(rows_gpu[0][3], oracle[3], 2e-2, 1e-4, "dhat jerk");
		// Production rayon scorer must agree too (it shares rollout_one with the
		// held-out path, so a divergence here would only surface in a real run).
		let mut c2 = test_controller_dhat(0xDEA7, Some(b), false);
		let cpu_row = crate::cpu_score::rollout_one(
			&mut c2,
			&q0,
			&w0,
			num_eps,
			steps,
			SIM_DT,
			SIM_ARM,
			SIM_KT,
			SIM_KD,
			SIM_INERTIA,
			SIM_G,
			0.0, // motor_lag_s OFF (axis F anchor)
			[0.0, 0.0, 0.0],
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
			4,
			4,
			None,
			None,
			None,
			1.0,
			0.4,
			None,
			None, None, None,
		);
		assert_rel_close(
			cpu_row[1],
			oracle[1],
			1e-6, // CTRL-173 (ABI 114): f32 episode sums (kernel order) vs the f64 oracle
			1e-12,
			"rollout_one vs oracle err",
		);
		// Non-vacuity: planted cells must move the PWM, and the rollout must show
		// real attitude error — otherwise the parity above proves nothing.
		assert!(
			oracle[3] > 1e-4,
			"trivially constant rollout (jerk={})",
			oracle[3]
		);
		assert!(oracle[1] > 1e-3, "no attitude error (err={})", oracle[1]);
		// MUTATION GUARD: the d̂ features must actually CHANGE the trajectory. A
		// controller identical but for obs_dhat OFF has a different feature count
		// (9 vs 12) and therefore different addresses — if these agreed, the feature
		// would be inert and every parity assert above would be vacuous.
		let mut c_off = test_controller_dhat(0xDEA7, None, false);
		assert_eq!(
			c_off.obs_params().0,
			9,
			"control arm must be the 9-feature anchor"
		);
		let off = cpu_oracle_quad(&mut c_off, &q0, &w0, num_eps, steps);
		assert!(
			(off[1] - oracle[1]).abs() > 1e-6,
			"obs_dhat did not change the rollout (on={} off={}) — feature is inert",
			oracle[1],
			off[1]
		);
	}

	/// Quad (no-geometry) twin of cpu_oracle_geometry — the legacy sim.step path.
	fn cpu_oracle_quad(
		c: &mut WnnController,
		q0: &[f32],
		omega0: &[f32],
		num_eps: usize,
		steps: usize,
	) -> [f64; 5]
	{
		cpu_oracle_quad_lag(c, q0, omega0, num_eps, steps, 0.0)
	}

	/// Motor-lag-aware oracle. lag=0.0 is the legacy path, bit-identical.
	fn cpu_oracle_quad_lag(
		c: &mut WnnController,
		q0: &[f32],
		omega0: &[f32],
		num_eps: usize,
		steps: usize,
		motor_lag_s: f32,
	) -> [f64; 5]
	{
		let mut sim = AttitudeSim::new(SIM_DT, SIM_ARM, SIM_KT, SIM_KD, SIM_INERTIA, SIM_G);
		sim.set_motor_lag(motor_lag_s);
		let (num_motors, levels, ..) = c.gpu_dims();
		let stable_thresh = 5.0_f64.to_radians();
		let (mut sum_reward, mut sum_err, mut sum_jerk, mut sum_mono) =
			(0.0f64, 0.0f64, 0.0f64, 0.0f64);
		let mut n_stable = 0usize;
		for ep in 0..num_eps
		{
			let q = [q0[ep * 4], q0[ep * 4 + 1], q0[ep * 4 + 2], q0[ep * 4 + 3]];
			let om = [omega0[ep * 3], omega0[ep * 3 + 1], omega0[ep * 3 + 2]];
			c.reset(yaw_from_quat_rs(q));
			sim.reset(Some(q), Some(om));
			let (mut ep_sum_err, mut ep_jerk) = (0.0f64, 0.0f64);
			let mut ep_jerk_count = 0usize;
			let mut prev_pwm = vec![0.5f32; num_motors];
			let (mut first, mut ep_steps, mut diverged) = (true, 0usize, false);
			let mut mono_last = 0.0f64;
			for _t in 0..steps
			{
				if sim.is_unstable()
				{
					diverged = true;
					break;
				}
				let (gyro, accel) = sim.read_imu();
				let pwm = c.step(gyro, accel, [0.0, 0.0, 0.0]);
				if !first
				{
					let mut dj = 0.0f64;
					for m in 0..num_motors
					{
						let d = (pwm[m] - prev_pwm[m]) as f64;
						dj += d * d;
					}
					ep_jerk += dj.sqrt();
					ep_jerk_count += 1;
				}
				prev_pwm.copy_from_slice(&pwm);
				first = false;
				if let Ok(mv) = monotonicity_violations_core(
					&c.get_last_output_cells(),
					levels,
					num_motors,
					c.memory_mode_u8(),
					c.output_decode_u8(),
				)
				{
					mono_last = mv as f64;
				}
				sim.step([pwm[0], pwm[1], pwm[2], pwm[3]]);
				let err = sim.attitude_error(None);
				sum_reward += crate::controller::compute_reward(err, 0.0, 0, 0.0, 0.0) as f64;
				ep_sum_err += err as f64;
				ep_steps += 1;
			}
			let mean_err = ep_sum_err / ep_steps.max(1) as f64;
			sum_err += mean_err;
			sum_jerk += if ep_jerk_count > 0
			{
				ep_jerk / ep_jerk_count as f64
			}
			else
			{
				0.0
			};
			sum_mono += mono_last;
			if !diverged && mean_err <= stable_thresh
			{
				n_stable += 1;
			}
		}
		let n = num_eps.max(1) as f64;
		[
			sum_reward / n,
			sum_err / n,
			n_stable as f64 / n,
			sum_jerk / n,
			sum_mono / n,
		]
	}

	/// MOTOR-LAG GPU PARITY — the score kernel runs its OWN sim, so a lagged
	/// cohort scored on the GPU would silently fly an UNLAGGED plant unless the
	/// shader mirrors AttitudeSim::apply_motor_lag exactly.
	///
	/// Two assertions, because either alone is insufficient:
	///   1. lag ON: CPU and GPU must agree (the mirror is correct).
	///   2. lag ON vs OFF on the GPU must DIFFER (the shader's filter is
	///      actually reached — otherwise assertion 1 passes trivially by both
	///      sides ignoring the parameter, which is exactly the silent-no-op
	///      trap this project has hit three times).
	#[test]
	fn parity_motor_lag_quad()
	{
		if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
		{
			return;
		}
		let (num_eps, steps) = (8usize, 400usize);
		let (q0, w0) = test_episodes(0x1A6, num_eps);
		let lag = 0.15f32; // Molchanov nominal 2% settling time

		let mut c = sn0_controller_for_parity(0xB1A5);
		let oracle_lag = cpu_oracle_quad_lag(&mut c, &q0, &w0, num_eps, steps, lag);
		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		let gpu_lag = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				lag,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				None,
			)
			.expect("gpu score (lag on)");
		assert_rel_close(
			gpu_lag[0][1],
			oracle_lag[1],
			2e-2,
			1e-4,
			"motor-lag err parity",
		);

		let gpu_off = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				None,
			)
			.expect("gpu score (lag off)");
		assert!(
			(gpu_lag[0][1] - gpu_off[0][1]).abs() > 1e-6,
			"GPU lag=0.15 scored identically to lag=0 (err {} vs {}) — the shader \
			 is ignoring motor_settling_time_s, so the parity assertion above \
			 passed trivially",
			gpu_lag[0][1],
			gpu_off[0][1]
		);
	}

	/// AXIS F (19/09/2026): the PRODUCTION CPU scorer (cpu_score::rollout_one, the
	/// path score_controllers_cpu fans out over) with motor_lag_s set. The lag
	/// model and its shader twin were already pinned (parity_motor_lag_quad) —
	/// this pins the PLUMBING at the two values the axis flies:
	/// T = 0.15 (nominal, τ = 37.5 ms) and T = 0.0375 (a 4x faster actuator, the
	/// value a τ/T confusion would pass), against the SAME kernel argument.
	fn cpu_scorer_row(c: &mut WnnController, q0: &[f32], w0: &[f32], eps: usize, steps: usize, lag: f32) -> [f64; crate::cpu_score::ROW_METRICS]
	{
		let (num_motors, levels, ..) = c.gpu_dims();
		crate::cpu_score::rollout_one(
			c, q0, w0, eps, steps,
			SIM_DT, SIM_ARM, SIM_KT, SIM_KD, SIM_INERTIA, SIM_G,
			lag,
			[0.0, 0.0, 0.0],
			false, [0.0; 3], 0.0, 0.1, [1.0; 4], 0.0, 0.0, 0.0, 0,
			0.0, 0, 0, 0.0,
			levels, num_motors, None, None, None, 1.0, 0.4, None, None, None, None,
		)
	}

	/// CPU-only half (runs without a GPU): lag 0.0 through rollout_one equals the
	/// test oracle's explicit set_motor_lag(0.0) path, and a non-zero lag CHANGES
	/// the scorer's row — the dead-plumbing check for score_controllers_cpu.
	#[test]
	fn motor_lag_reaches_the_cpu_scorer()
	{
		let (num_eps, steps) = (6usize, 300usize);
		let (q0, w0) = test_episodes(0x1A7, num_eps);
		let mut c = sn0_controller_for_parity(0xB1A6);
		let off = cpu_scorer_row(&mut c, &q0, &w0, num_eps, steps, 0.0);
		let oracle = cpu_oracle_quad(&mut c, &q0, &w0, num_eps, steps);
		for (i, name) in ["reward", "err", "stable", "jerk", "mono"].iter().enumerate()
		{
			assert_rel_close(off[i], oracle[i], 1e-6, 1e-12, &format!("lag-off cpu_score {name}")); // CTRL-173: f32 episode sums vs f64 oracle
		}
		for lag in [0.0375f32, 0.15]
		{
			let on = cpu_scorer_row(&mut c, &q0, &w0, num_eps, steps, lag);
			assert!(
				(on[1] - off[1]).abs() > 1e-9,
				"rollout_one ignored motor_lag_s={lag}: err {} vs {}",
				on[1], off[1]
			);
			// The oracle applies the same lag via set_motor_lag directly.
			let oracle_lag = cpu_oracle_quad_lag(&mut c, &q0, &w0, num_eps, steps, lag);
			for (i, name) in ["reward", "err", "stable", "jerk", "mono"].iter().enumerate()
			{
				assert_rel_close(on[i], oracle_lag[i], 1e-6, 1e-12, &format!("lag={lag} cpu_score {name}"));
			}
		}
	}

	/// GPU half: CPU scorer ↔ Metal kernel at lag ON, all 5 fitness metrics, at
	/// both axis values. Extends the parity_motor_lag_quad pattern to the
	/// PRODUCTION CPU scorer (the oracle there is a test-local twin).
	#[test]
	fn parity_motor_lag_cpu_scorer_vs_gpu()
	{
		if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
		{
			return;
		}
		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		let (num_eps, steps) = (8usize, 400usize);
		let (q0, w0) = test_episodes(0x1A8, num_eps);
		let mut c = sn0_controller_for_parity(0xB1A7);
		for lag in [0.0375f32, 0.15]
		{
			let cpu = cpu_scorer_row(&mut c, &q0, &w0, num_eps, steps, lag);
			let gpu = ev
				.score(
					&[&c], &q0, &w0, num_eps, steps,
					(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G), SIM_KD,
					lag,
					[0.0, 0.0, 0.0],
					None, None, None, None, None,
				)
				.expect("gpu score (lag on)");
			for (i, name) in ["reward", "err", "stable", "jerk", "mono"].iter().enumerate()
			{
				assert_rel_close(gpu[0][i], cpu[i], 2e-2, 1e-4, &format!("lag={lag} {name}"));
			}
			assert!(cpu[1] > 1e-3, "lag={lag}: rollout has no attitude error (err={})", cpu[1]);
		}
	}

	/// SCOPE C STAGE 1 — two-sided GPU parity, the motor-lag precedent:
	/// (a) with the vertical channel ON, GPU must match the CPU rollout, and
	/// (b) ON must differ from OFF, or (a) passed trivially against a shader
	/// that ignores the new params.
	///
	/// The controller carries all three vertical FEATURES, so this also proves
	/// the shader appends them in the same canonical order the CPU does —
	/// a mis-ordered append changes every address and would blow up (a).
	#[test]
	fn parity_stage1_vertical_channel()
	{
		if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
		{
			return;
		}
		let (num_eps, steps) = (6usize, 300usize);
		let (q0, w0) = test_episodes(0x5C10, num_eps);
		let mut c = test_controller_stage1(0x5C11);

		// Per-episode vertical draws: non-trivial altitudes, velocities, masses
		// and commanded collectives, so every channel is actually exercised.
		let s1 = crate::stage1::Stage1Cfg {
			target_altitude: 0.0,
			lambda_alt: 4.0,
			init_z: (0..num_eps).map(|e| -0.3 + 0.12 * e as f32).collect(),
			init_vz: (0..num_eps).map(|e| 0.2 - 0.08 * e as f32).collect(),
			mass: (0..num_eps)
				.map(|e| 0.0393 * (0.9 + 0.04 * e as f32))
				.collect(),
			collective_frac: (0..num_eps).map(|e| -0.05 + 0.02 * e as f32).collect(),
			lambda_pos: 0.0,
			init_x: vec![],
			init_y: vec![],
			plant: crate::plant_opts::PlantOpts::OFF,
			att_ref: crate::att_err_ref::AttErrRef::LEVEL,
			alt_int: crate::altitude_integrator::AltitudeIntegrator::OFF,
			stress: crate::stress_opts::StressOpts::OFF,
			ep_motor_lag: Vec::new(),
			ep_plant: crate::plant_jitter::EpisodePlant::OFF,
			pos_sensor: None,
			track: None,
		};
		s1.validate(num_eps).expect("fixture config must validate");

		let cpu = crate::cpu_score::rollout_one(
			&mut c,
			&q0,
			&w0,
			num_eps,
			steps,
			SIM_DT,
			SIM_ARM,
			SIM_KT,
			SIM_KD,
			SIM_INERTIA,
			SIM_G,
			0.0, // motor_lag_s OFF (axis F anchor)
			[0.0, 0.0, 0.0],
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
			4,
			4,
			None,
			None,
			None,
			1.0,
			0.4,
			None,
			Some(&s1), None, None,
		);
		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		let gpu_on = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				Some(&s1),
			)
			.expect("gpu score (stage 1 on)");
		// (a) CPU == GPU on the SAME vertical draws.
		assert_rel_close(gpu_on[0][1], cpu[1], 2e-2, 1e-4, "stage-1 err parity");
		assert_rel_close(gpu_on[0][0], cpu[0], 5e-2, 1e-3, "stage-1 reward parity");

		// (b) the channel must MOVE the reward: a different lambda_alt on the same
		// trajectory changes the altitude penalty, so equality here would mean the
		// shader is ignoring the stage-1 params entirely.
		let mut s1_noalt = crate::stage1::Stage1Cfg {
			target_altitude: s1.target_altitude,
			lambda_alt: 0.0,
			init_z: s1.init_z.clone(),
			init_vz: s1.init_vz.clone(),
			mass: s1.mass.clone(),
			collective_frac: s1.collective_frac.clone(),
			lambda_pos: 0.0,
			init_x: vec![],
			init_y: vec![],
			plant: crate::plant_opts::PlantOpts::OFF,
			att_ref: crate::att_err_ref::AttErrRef::LEVEL,
			alt_int: crate::altitude_integrator::AltitudeIntegrator::OFF,
			stress: crate::stress_opts::StressOpts::OFF,
			ep_motor_lag: Vec::new(),
			ep_plant: crate::plant_jitter::EpisodePlant::OFF,
			pos_sensor: None,
			track: None,
		};
		let gpu_noalt = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				Some(&s1_noalt),
			)
			.expect("gpu score (lambda_alt = 0)");
		assert!(
			(gpu_on[0][0] - gpu_noalt[0][0]).abs() > 1e-6,
			"lambda_alt=4 scored the same reward as lambda_alt=0 ({} vs {}) — the \
			 shader is ignoring the stage-1 reward term, so the parity assertion \
			 above passed trivially",
			gpu_on[0][0],
			gpu_noalt[0][0]
		);

		// ...and the PLANT must move too: doubling every mass changes the vertical
		// trajectory, hence the altitude penalty, on the same attitude ICs.
		s1_noalt.lambda_alt = s1.lambda_alt;
		s1_noalt.mass = s1.mass.iter().map(|m| m * 2.0).collect();
		let gpu_heavy = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				Some(&s1_noalt),
			)
			.expect("gpu score (double mass)");
		assert!(
			(gpu_on[0][0] - gpu_heavy[0][0]).abs() > 1e-6,
			"doubling the per-episode mass did not change the reward — the kernel \
			 is not reading ep_vert[e*4+2]"
		);
	}

	/// SCOPE C STAGE 2 (14/08/2026): two-sided CPU/GPU parity for the HORIZONTAL
	/// channel, the same discipline that caught the stage-1 quaternion component-
	/// order bug: (a) with the channel ON, GPU must match the CPU rollout; (b)
	/// the channel must MOVE the result — lambda_pos and the horizontal starts
	/// must each change the reward, or (a) passed trivially.
	#[test]
	fn parity_stage2_horizontal_channel()
	{
		let mut c = test_controller_stage2(0xC0FFEE2);
		let (num_eps, steps) = (4usize, 400usize);
		let mut rng = SmallRng::seed_from_u64(77);
		let (mut q0, mut w0) = (Vec::new(), Vec::new());
		for _ in 0..num_eps
		{
			let ang: f32 = rng.gen_range(-0.15..0.15);
			let (hx, hy): (f32, f32) = (rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0));
			let n = (hx * hx + hy * hy).sqrt().max(1e-6);
			let h = ang / 2.0;
			q0.extend_from_slice(&[h.cos(), h.sin() * hx / n, h.sin() * hy / n, 0.0]);
			w0.extend_from_slice(&[rng.gen_range(-0.3..0.3), rng.gen_range(-0.3..0.3), 0.0]);
		}
		let s2 = crate::stage1::Stage1Cfg {
			target_altitude: 0.0,
			lambda_alt: 1.0,
			init_z: (0..num_eps).map(|e| -0.2 + 0.1 * e as f32).collect(),
			init_vz: vec![0.0; num_eps],
			mass: vec![0.0393; num_eps],
			collective_frac: vec![0.0; num_eps],
			lambda_pos: 2.0,
			init_x: (0..num_eps).map(|e| 0.4 - 0.2 * e as f32).collect(),
			init_y: (0..num_eps).map(|e| -0.5 + 0.25 * e as f32).collect(),
			plant: crate::plant_opts::PlantOpts::OFF,
			att_ref: crate::att_err_ref::AttErrRef::LEVEL,
			alt_int: crate::altitude_integrator::AltitudeIntegrator::OFF,
			stress: crate::stress_opts::StressOpts::OFF,
			ep_motor_lag: Vec::new(),
			ep_plant: crate::plant_jitter::EpisodePlant::OFF,
			pos_sensor: None,
			track: None,
		};
		s2.validate(num_eps).expect("stage-2 fixture must validate");

		let cpu = crate::cpu_score::rollout_one(
			&mut c,
			&q0,
			&w0,
			num_eps,
			steps,
			SIM_DT,
			SIM_ARM,
			SIM_KT,
			SIM_KD,
			SIM_INERTIA,
			SIM_G,
			0.0, // motor_lag_s OFF (axis F anchor)
			[0.0, 0.0, 0.0],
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
			4,
			4,
			None,
			None,
			None,
			1.0,
			0.4,
			None,
			Some(&s2), None, None,
		);
		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		let gpu_on = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				Some(&s2),
			)
			.expect("gpu score (stage 2 on)");
		// (a) CPU == GPU on the SAME horizontal draws — reward, err, AND the new
		// 14th row element (mean 3D position error, metres).
		assert_rel_close(gpu_on[0][1], cpu[1], 2e-2, 1e-4, "stage-2 err parity");
		assert_rel_close(gpu_on[0][0], cpu[0], 5e-2, 1e-3, "stage-2 reward parity");
		assert_rel_close(
			gpu_on[0][13],
			cpu[13],
			5e-2,
			1e-3,
			"stage-2 pos_err_m parity",
		);
		assert!(
			cpu[13] > 0.0,
			"the position-error metric is zero with displaced starts — it is not wired"
		);
		// Row 14 (15/08/2026): the VERTICAL component on its own, so a drifting run
		// can be told apart from a falling one. Two properties, because a row that
		// merely matches its twin can still be the wrong quantity: it must be a
		// genuine CPU/GPU twin, AND it must be strictly smaller than the 3-D error
		// on these horizontally-displaced draws (pos² = horiz² + alt²).
		assert_rel_close(
			gpu_on[0][14],
			cpu[14],
			5e-2,
			1e-3,
			"stage-2 alt_err_m parity",
		);
		assert!(
			cpu[14] > 0.0,
			"the altitude-error metric is zero — it is not wired"
		);
		assert!(
			cpu[14] < cpu[13],
			"alt_err ({}) must be strictly below the 3-D pos_err ({}) with x/y \
			 displaced — the row is carrying the wrong quantity",
			cpu[14],
			cpu[13]
		);

		// (b1) lambda_pos must move the reward on the same trajectory.
		let mut s2_nopos = crate::stage1::Stage1Cfg {
			target_altitude: s2.target_altitude,
			lambda_alt: s2.lambda_alt,
			init_z: s2.init_z.clone(),
			init_vz: s2.init_vz.clone(),
			mass: s2.mass.clone(),
			collective_frac: s2.collective_frac.clone(),
			lambda_pos: 0.0,
			init_x: s2.init_x.clone(),
			init_y: s2.init_y.clone(),
			plant: crate::plant_opts::PlantOpts::OFF,
			att_ref: crate::att_err_ref::AttErrRef::LEVEL,
			alt_int: crate::altitude_integrator::AltitudeIntegrator::OFF,
			stress: crate::stress_opts::StressOpts::OFF,
			ep_motor_lag: Vec::new(),
			ep_plant: crate::plant_jitter::EpisodePlant::OFF,
			pos_sensor: None,
			track: None,
		};
		let gpu_nopos = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				Some(&s2_nopos),
			)
			.expect("gpu score (lambda_pos = 0)");
		assert!(
			(gpu_on[0][0] - gpu_nopos[0][0]).abs() > 1e-6,
			"lambda_pos=2 scored the same reward as lambda_pos=0 ({} vs {}) — the \
			 shader is ignoring the stage-2 reward term",
			gpu_on[0][0],
			gpu_nopos[0][0]
		);

		// (b2) the horizontal STARTS must move the metric: from the origin the
		// position error must be smaller than from the displaced starts.
		s2_nopos.lambda_pos = s2.lambda_pos;
		s2_nopos.init_x = vec![0.0; num_eps];
		s2_nopos.init_y = vec![0.0; num_eps];
		let gpu_origin = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				Some(&s2_nopos),
			)
			.expect("gpu score (origin starts)");
		assert!(
			gpu_origin[0][13] < gpu_on[0][13],
			"origin starts scored a LARGER position error than displaced starts \
			 ({} vs {}) — the kernel is not reading ep_vert[e*6+4/5]",
			gpu_origin[0][13],
			gpu_on[0][13]
		);
	}

	/// Quad sn=0 fixture carrying the full stage-1 + stage-2 channel (16 features:
	/// 9 base + 3 vertical + 4 horizontal).
	/// FRAME-STRIDE parity (15/08/2026, Luiz). stride decimates the ring so k=4
	/// spans stride*4 steps (40 ms at stride=10) instead of 4 ms, where t-1 is
	/// nearly a copy of t-0 and the rate gyro already carries that derivative.
	/// (a) CPU==GPU with stride>1 — the sample-and-hold tick must fire on the
	/// same push index on both sides (`pushes` counts forward_state CALLS, not
	/// physical steps, so action_repeat cannot desync them); (b) stride must
	/// CHANGE the result vs stride=1 on identical everything else, or the
	/// decimation is not reaching the ring; (c) stride=1 must be bit-identical
	/// to a controller built without the knob (the legacy anchor).
	#[test]
	fn parity_frame_stride()
	{
		let (num_motors, levels, bpf, window, obpn) = (4usize, 4usize, 3usize, 4usize, 8usize);
		let num_features = 9usize;
		let frame_bits = num_features * bpf;
		let sensor_total = window * frame_bits;
		let mut rng = SmallRng::seed_from_u64(0x5721DE);
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|_| rng.gen_range(-5.0f32..5.0))
			.collect();
		let num_out = num_motors * levels;
		// sn>0 so the STATE layer (the k-window's real consumer) exercises the ring.
		let n_state = 4usize;
		let sbpn = 10usize;
		let state_conns: Vec<i64> = (0..n_state * sbpn)
			.map(|_| rng.gen_range(0..sensor_total) as i64)
			.collect();
		let output_connections: Vec<i64> = (0..num_out * obpn)
			.map(|_| rng.gen_range(0..(frame_bits + n_state)) as i64)
			.collect();
		let build = |stride: usize| {
			WnnController::new_core(
				num_motors,
				levels,
				bpf,
				window,
				n_state,
				sbpn,
				obpn,
				thresholds.clone(),
				state_conns.clone(),
				output_connections.clone(),
				false,
				0.15,
				0.98,
				1.0,
				false,
				false,
				false,
				false,
				false,
				false,
				false,
				false,
				0.99,
				1.0,
				SIM_DT,
				false,
				1,
				ram_core::neuron_memory::BINARY,
				None,
				None,
				0.05,
				false,
				0.30,
				false,
				false,
				false,
				false,
				false,
				false,
				stride,
			)
			.expect("stride fixture must construct")
		};

		// DENSE memory on purpose: with only a handful of writes over a 2^sbpn
		// address space ~99% of reads hit EMPTY and return the same default
		// regardless of address, so a decimated ring would score identically for
		// reasons that have nothing to do with decimation (this test's first run
		// failed exactly that way). Fill EVERY address so any address change is
		// a value change.
		let bit = |n: usize, a: u64| -> u8 {
			let h =
				(n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ a.wrapping_mul(0xD1B5_4A32_D192_ED03);
			((h >> 33) & 1) as u8
		};
		let fill = |c: &mut WnnController| {
			for n in 0..num_out
			{
				for a in 0u64..(1u64 << obpn)
				{
					let _ = c.write_output_cell_internal(n, a, bit(n, a));
				}
			}
			for n in 0..n_state
			{
				for a in 0u64..(1u64 << sbpn)
				{
					let _ = c.write_state_cell_internal(n, a, bit(n + 1000, a));
				}
			}
		};

		let (num_eps, steps) = (3usize, 400usize);
		let mut erng = SmallRng::seed_from_u64(11);
		let (mut q0, mut w0) = (Vec::new(), Vec::new());
		for _ in 0..num_eps
		{
			let h: f32 = erng.gen_range(-0.12..0.12);
			q0.extend_from_slice(&[h.cos(), h.sin(), 0.0, 0.0]);
			w0.extend_from_slice(&[erng.gen_range(-0.4..0.4), erng.gen_range(-0.4..0.4), 0.0]);
		}
		let roll = |c: &mut WnnController| {
			crate::cpu_score::rollout_one(
				c,
				&q0,
				&w0,
				num_eps,
				steps,
				SIM_DT,
				SIM_ARM,
				SIM_KT,
				SIM_KD,
				SIM_INERTIA,
				SIM_G,
				0.0, // motor_lag_s OFF (axis F anchor)
				[0.0, 0.0, 0.0],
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
				4,
				4,
				None,
				None,
				None,
				1.0,
				0.4,
				None,
				None, None, None,
			)
		};

		let (mut c10, mut c1) = (build(10), build(1));
		fill(&mut c10);
		fill(&mut c1);
		let cpu10 = roll(&mut c10);
		let cpu1 = roll(&mut c1);

		// (b) decimation must MOVE the trajectory.
		assert!(
			(cpu10[0] - cpu1[0]).abs() > 1e-9 || (cpu10[1] - cpu1[1]).abs() > 1e-9,
			"stride=10 scored identically to stride=1 — the ring is not being decimated"
		);

		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		// (a) CPU == GPU under stride.
		let gpu10 = ev
			.score(
				&[&c10],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				None,
			)
			.expect("gpu score (stride=10)");
		assert_rel_close(gpu10[0][1], cpu10[1], 2e-2, 1e-4, "stride err parity");
		assert_rel_close(gpu10[0][0], cpu10[0], 5e-2, 1e-3, "stride reward parity");

		// (c) stride=1 is the legacy anchor: GPU must match it too.
		let gpu1 = ev
			.score(
				&[&c1],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				None,
			)
			.expect("gpu score (stride=1)");
		assert_rel_close(
			gpu1[0][1],
			cpu1[1],
			2e-2,
			1e-4,
			"stride=1 legacy err parity",
		);
	}

	/// TARGET-LEVELS parity (16/08/2026). Same harness as controller_train_parity:
	/// GPU split-train vs CPU split_retrain_output must agree cell-for-cell with
	/// T < levels — the GPU reads Params.target_levels, the CPU reads the field,
	/// and a one-sided implementation would diverge on every redundancy group.
	/// Plus a discriminator: T=4 must WRITE A DIFFERENT CELL FUNCTION than
	/// legacy T=8 somewhere, or the flag is dead plumbing.
	#[test]
	fn parity_target_levels()
	{
		if Device::system_default().is_none()
		{
			return;
		}
		let f = build_parity_fixture(0xA11).expect("fixture");
		let num_out = f.num_out;
		let mut c = f.c;
		c.set_target_levels_core(4).expect("T=4 divides levels=8");
		let trainer = ControllerTrainer::new().expect("trainer");
		let batch = TrainBatch {
			ep_base: &f.ep_base,
			ep_count: &f.ep_count,
			step_base: &f.step_base,
			step_count: &f.step_count,
			gyros: &f.gyros,
			accels: &f.accels,
			targets: &f.targets,
			pid_pwms: &f.pids,
			init_q: &f.init_q,
			vert_obs: &f.vert_obs,
			horiz_obs: &f.horiz_obs,
			pwm_dev: &f.pwm_dev,
			att_up: &f.att_up,
			dhat_rec: &vec![0.0f32; f.gyros.len()],
			cas_rec: &vec![0.0f32; f.gyros.len() * 2],
			abp_rec: &vec![0.0f32; f.gyros.len() / 3 * 2],
			yh_rec: &vec![0.0f32; f.gyros.len() / 3],
			rerr_rec: &[],
			selective: false,
			target_rpy: [0.0, 0.0, 0.0],
		};
		let gpu = trainer.train(&[&c], &batch).expect("gpu train (T=4)");
		let _ = c.split_retrain_output_pub(&f.cpu_g, &f.cpu_a, &f.cpu_t, &f.cpu_p, Some(&f.cpu_obs), false);
		let mut mismatches = 0usize;
		for n in 0..num_out
		{
			let mut all: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
			for &(a, _) in &gpu[n]
			{
				all.insert(a);
			}
			for &(a, _) in &c.output_entries(n)
			{
				all.insert(a);
			}
			let gpu_map: std::collections::HashMap<u64, u8> = gpu[n].iter().copied().collect();
			for a in all
			{
				if *gpu_map.get(&a).unwrap_or(&2u8) != c.output_cell(n, a)
				{
					mismatches += 1;
				}
			}
		}
		assert_eq!(mismatches, 0, "CPU/GPU disagree under target_levels=4");

		// Discriminator vs legacy: same fixture, T=8 (identity) on a fresh pair.
		let f2 = build_parity_fixture(0xA11).expect("fixture 2");
		let mut c2 = f2.c;
		let _ = c2.split_retrain_output_pub(&f2.cpu_g, &f2.cpu_a, &f2.cpu_t, &f2.cpu_p, Some(&f2.cpu_obs), false);
		let mut differs = false;
		'outer: for n in 0..num_out
		{
			let mut all: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
			for &(a, _) in &c.output_entries(n)
			{
				all.insert(a);
			}
			for &(a, _) in &c2.output_entries(n)
			{
				all.insert(a);
			}
			for a in all
			{
				if c.output_cell(n, a) != c2.output_cell(n, a)
				{
					differs = true;
					break 'outer;
				}
			}
		}
		assert!(
			differs,
			"T=4 trained cells identical to legacy T=8 — the mapping never reached a trainer"
		);
	}

	/// ARM D TRAINERS (15/08/2026 regression). `parity_output_full_window` below
	/// covers only the ROLLOUT — and the rollout was never the broken half. The
	/// three trainers (bptt_train_window / split_record / split_retrain_output)
	/// each sized the output-layer input as [frame | state] while arm-D
	/// connections span the whole K-frame window, so the first real launch died
	/// with `index out of bounds: the len is 72 but the index is 172` in
	/// compute_address_sparse — at the GRID stage, i.e. before any run could
	/// produce a number. 171 green tests missed it because none of them TRAINED
	/// with the flag on.
	///
	/// Asserts the semantic property, not merely absence of a panic: the
	/// recorded output-layer input must be `window * frame_bits` wide (the whole
	/// ring), and the output trainer must actually write cells.
	#[test]
	fn arm_d_trainers_use_full_window()
	{
		let (num_motors, levels, bpf, window, obpn) = (4usize, 4usize, 3usize, 4usize, 8usize);
		let num_features = 9usize;
		let frame_bits = num_features * bpf;
		let sensor_total = window * frame_bits;
		let num_out = num_motors * levels;
		let mut rng = 0x5EEDD00Du64;
		let thresholds: Vec<f32> = (0..frame_bits).map(|_| xf(&mut rng) - 0.5).collect();
		// Conns span the WHOLE window — indices past one frame are the ones that
		// used to index off the end of a frame-sized vector.
		let output_conns: Vec<i64> = (0..num_out * obpn)
			.map(|_| (xs(&mut rng) % sensor_total as u64) as i64)
			.collect();
		assert!(
			output_conns.iter().any(|&c| (c as usize) >= frame_bits),
			"fixture must reach beyond the newest frame or it cannot regress the bug"
		);

		let mut c = WnnController::new_core(
			num_motors,
			levels,
			bpf,
			window,
			0,
			0,
			obpn,
			thresholds,
			Vec::new(),
			output_conns,
			false,
			0.15,
			0.98,
			1.0,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			0.99,
			1.0,
			SIM_DT,
			false,
			1,
			ram_core::neuron_memory::BINARY,
			None,
			None,
			0.05,
			false,
			0.30,
			false,
			false,
			false,
			false,
			false,
			true, // ARM D on
			1,
		)
		.expect("arm D trainer fixture must construct");

		let (e_count, t_steps) = (2usize, 30usize);
		let (mut g, mut a, mut t, mut p) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
		for _ in 0..e_count
		{
			let (mut eg, mut ea, mut et, mut ep): (
				Vec<[f32; 3]>,
				Vec<[f32; 3]>,
				Vec<[f32; 3]>,
				Vec<[f32; 4]>,
			) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
			for _ in 0..t_steps
			{
				eg.push([xf(&mut rng) - 0.5, xf(&mut rng) - 0.5, xf(&mut rng) - 0.5]);
				ea.push([xf(&mut rng) - 0.5, xf(&mut rng) - 0.5, xf(&mut rng) + 0.5]);
				et.push([0.0, 0.0, 0.0]);
				ep.push([xf(&mut rng), xf(&mut rng), xf(&mut rng), xf(&mut rng)]);
			}
			g.push(eg);
			a.push(ea);
			t.push(et);
			p.push(ep);
		}

		// (1) split_record: the recorded output input must BE the window.
		let (out_ins, _pwms, _sf, _sl) = c.split_record_pub(g.clone(), a.clone(), t.clone(), p.clone(), None);
		assert!(!out_ins.is_empty(), "split_record recorded nothing");
		assert_eq!(
			out_ins[0].len(),
			sensor_total,
			"arm D output input must be the whole {window}-frame window ({sensor_total} bits), \
			 got {} — the trainer is still sizing it frame-only",
			out_ins[0].len()
		);

		// (2) split_retrain_output: the production output trainer must run and write.
		let writes = c.split_retrain_output_pub(&g, &a, &t, &p, None, false);
		assert!(writes > 0, "arm D output retrain wrote no cells");

		// (3) bptt_train_window: the other trainer over the same controller.
		let _ = c.bptt_train_window(
			g[0].clone(),
			a[0].clone(),
			t[0].clone(),
			p[0].clone(),
			1,
			true,
			false,
			None,
			0.0,
			None,
			false,
			0.0,
			None, None, None
		);
	}

	/// ARM D parity (14/08/2026). The output layer samples the FULL K-frame
	/// window. (a) GPU must match the CPU rollout with the flag on and conns
	/// spanning old frames; (b) the ring must actually be READ: folding the
	/// same conns onto the newest frame (t-0) must change the result, or the
	/// shader is quietly serving current-frame bits for historical indices.
	#[test]
	fn parity_output_full_window()
	{
		let (num_motors, levels, bpf, window, obpn) = (4usize, 4usize, 3usize, 4usize, 8usize);
		let num_features = 9usize; // base features only — the axis under test is TIME
		let frame_bits = num_features * bpf;
		let sensor_total = window * frame_bits;
		let mut rng = SmallRng::seed_from_u64(0xA43D);
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|_| rng.gen_range(-5.0f32..5.0))
			.collect();
		let num_out = num_motors * levels;
		// Conns span the WHOLE window; force a healthy share into old frames.
		let output_connections: Vec<i64> = (0..num_out * obpn)
			.map(|_| rng.gen_range(0..sensor_total) as i64)
			.collect();
		assert!(
			output_connections
				.iter()
				.any(|&c| (c as usize) < (window - 1) * frame_bits),
			"fixture must include historical-frame indices"
		);
		let build = |conns: Vec<i64>, full: bool| {
			WnnController::new_core(
				num_motors,
				levels,
				bpf,
				window,
				0,
				0,
				obpn,
				thresholds.clone(),
				Vec::new(),
				conns,
				false,
				0.15,
				0.98,
				1.0,
				false,
				false,
				false,
				false,
				false,
				false,
				false,
				false,
				0.99,
				1.0,
				SIM_DT,
				false,
				1,
				ram_core::neuron_memory::BINARY,
				None,
				None,
				0.05,
				false,
				0.30,
				false,
				false,
				false,
				false,
				false,
				full,
				1,
			)
			.expect("arm D fixture must construct")
		};
		let mut c = build(output_connections.clone(), true);
		// Deterministic non-empty memory: same writes for every controller build.
		let mut wrng = SmallRng::seed_from_u64(99);
		let writes: Vec<(usize, u64)> = (0..num_out * 6)
			.map(|_| {
				(
					wrng.gen_range(0..num_out),
					wrng.gen::<u64>() & ((1 << obpn) - 1),
				)
			})
			.collect();
		for &(n, a) in &writes
		{
			let _ = c.write_output_cell_internal(n, a, 1);
		}

		let (num_eps, steps) = (4usize, 400usize);
		let mut erng = SmallRng::seed_from_u64(7);
		let (mut q0, mut w0) = (Vec::new(), Vec::new());
		for _ in 0..num_eps
		{
			let h: f32 = erng.gen_range(-0.1..0.1);
			q0.extend_from_slice(&[h.cos(), h.sin(), 0.0, 0.0]);
			w0.extend_from_slice(&[erng.gen_range(-0.3..0.3), erng.gen_range(-0.3..0.3), 0.0]);
		}
		let cpu = crate::cpu_score::rollout_one(
			&mut c,
			&q0,
			&w0,
			num_eps,
			steps,
			SIM_DT,
			SIM_ARM,
			SIM_KT,
			SIM_KD,
			SIM_INERTIA,
			SIM_G,
			0.0, // motor_lag_s OFF (axis F anchor)
			[0.0, 0.0, 0.0],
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
			4,
			4,
			None,
			None,
			None,
			1.0,
			0.4,
			None,
			None, None, None,
		);
		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		let gpu = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				None,
				None,
				None,
			)
			.expect("gpu score (arm D)");
		assert_rel_close(gpu[0][1], cpu[1], 2e-2, 1e-4, "arm-D err parity");
		assert_rel_close(gpu[0][0], cpu[0], 5e-2, 1e-3, "arm-D reward parity");

		// (b) fold every conn onto the NEWEST slot; same cells written. If the
		// wide rollout equals the folded one, historical indices silently read t-0.
		let folded: Vec<i64> = output_connections
			.iter()
			.map(|&cn| ((window - 1) * frame_bits + (cn as usize % frame_bits)) as i64)
			.collect();
		let mut cf = build(folded, true);
		for &(n, a) in &writes
		{
			let _ = cf.write_output_cell_internal(n, a, 1);
		}
		let cpu_folded = crate::cpu_score::rollout_one(
			&mut cf,
			&q0,
			&w0,
			num_eps,
			steps,
			SIM_DT,
			SIM_ARM,
			SIM_KT,
			SIM_KD,
			SIM_INERTIA,
			SIM_G,
			0.0, // motor_lag_s OFF (axis F anchor)
			[0.0, 0.0, 0.0],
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
			4,
			4,
			None,
			None,
			None,
			1.0,
			0.4,
			None,
			None, None, None,
		);
		assert!(
			(cpu[0] - cpu_folded[0]).abs() > 1e-9 || (cpu[1] - cpu_folded[1]).abs() > 1e-9,
			"full-window conns scored identically to t-0-folded conns — the ring is not being read"
		);
	}

	fn test_controller_stage2(seed: u64) -> WnnController
	{
		let (num_motors, levels, bpf, window, obpn) = (4usize, 4usize, 3usize, 2usize, 8usize);
		let num_features = 16usize;
		let frame_bits = num_features * bpf;
		let mut rng = SmallRng::seed_from_u64(seed);
		// Thresholds must straddle each channel's real range or the thermometer
		// saturates and the test goes blind (metres for position, m/s for rates).
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|i| {
				let f = i / bpf;
				if f >= 9
				{
					rng.gen_range(-0.6f32..0.6)
				}
				else
				{
					rng.gen_range(-5.0f32..5.0)
				}
			})
			.collect();
		let num_out = num_motors * levels;
		let output_connections: Vec<i64> = (0..num_out * obpn)
			.map(|_| rng.gen_range(0..frame_bits) as i64)
			.collect();
		WnnController::new_core(
			num_motors,
			levels,
			bpf,
			window,
			0,
			0,
			obpn,
			thresholds,
			Vec::new(),
			output_connections,
			false,
			0.15,
			0.98,
			1.0,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			0.99,
			1.0,
			SIM_DT,
			false,
			1,
			ram_core::neuron_memory::BINARY,
			None,
			None,
			0.05,
			false,
			0.30,
			true,
			true,
			true, // stage-1 vertical channel ON
			true,
			true,  // stage-2 horizontal channel ON
			false, // arm D output_full_window OFF (legacy)
			1,     // frame_stride = 1 (legacy every-step window)
		)
		.expect("stage-2 parity controller must construct")
	}

	/// Quad sn=0 fixture carrying all three stage-1 vertical features (12 total).
	fn test_controller_stage1(seed: u64) -> WnnController
	{
		let (num_motors, levels, bpf, window, obpn) = (4usize, 4usize, 3usize, 2usize, 8usize);
		let num_features = 12usize; // 9 base + collective + alt_err + vz
		let frame_bits = num_features * bpf;
		let mut rng = SmallRng::seed_from_u64(seed);
		// Thresholds must straddle the vertical channels' real ranges (metres,
		// m/s, fraction) or the thermometer saturates and the test is blind.
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|i| {
				let f = i / bpf;
				if f >= 9
				{
					rng.gen_range(-0.4f32..0.4)
				}
				else
				{
					rng.gen_range(-5.0f32..5.0)
				}
			})
			.collect();
		let num_out = num_motors * levels;
		// sn=0 ⇒ the output layer sees the CURRENT frame only (no state bits, and
		// the K-window feeds the state layer, which does not exist here).
		let output_connections: Vec<i64> = (0..num_out * obpn)
			.map(|_| rng.gen_range(0..frame_bits) as i64)
			.collect();
		WnnController::new_core(
			num_motors,
			levels,
			bpf,
			window,
			0,
			0,
			obpn,
			thresholds,
			Vec::new(),
			output_connections,
			false,
			0.15,
			0.98,
			1.0,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			0.99,
			1.0,
			SIM_DT,
			false,
			1,
			ram_core::neuron_memory::BINARY,
			None,
			None,
			0.05,
			false,
			0.30,
			true,
			true,
			true, // stage-1 vertical channel ON
			false,
			false, // stage-2 horizontal channel OFF
			false, // arm D output_full_window OFF (legacy)
			1,     // frame_stride = 1 (legacy every-step window)
		)
		.expect("stage-1 parity controller must construct")
	}

	/// Minimal sn=0 controller for the lag parity test (own seed so it cannot
	/// interact with the dhat fixtures' RNG stream).
	fn sn0_controller_for_parity(seed: u64) -> WnnController
	{
		test_controller_dhat(seed, None, false)
	}

	/// Quad test controller with obs_dhat switchable. Same shape as
	/// test_controller_mode but 4 motors and the d̂ feature under test.
	/// DOB Fix A theorem (12/08/2026): with the observer fed the APPLIED action
	/// (trim included, via observe_applied — exactly what optimal.rs::observe
	/// gets), the closed d̂+feedforward loop converges to the TRUE disturbance:
	/// residual = rate_dot − b·u_applied − d̂ = d − d̂ → 0. The pre-fix observer
	/// read the pre-trim accumulator instead, making the loop's fixed point d/2
	/// (residual = d − d̂ − b·ff stalls once b·ff = d − d̂) — this test FAILS on
	/// that code at every axis, so the bug cannot ship twice.
	#[test]
	fn dhat_full_convergence_with_feedforward()
	{
		let b64 = [200.0f64, 200.0, 40.0];
		let mut c = test_controller_dhat(0xF1A4, Some(b64), true);
		let b = [b64[0] as f32, b64[1] as f32, b64[2] as f32];
		let d = [3.0f32, -2.0, 0.8]; // true constant disturbance (rad/s²)
		let dt = SIM_DT as f32;
		let clamp_c = 0.30f32;
		let mut gyro = [0.0f32; 3];
		for _ in 0..4000
		{
			// Controller side: the features tick the observer from pwm_applied.
			let _ = c.compute_features(gyro, [0.0, 0.0, 9.81], [0.0; 3]);
			// Hover policy + the exact apply_dhat_feedforward math.
			let dh = c.dhat_estimate();
			let mut ffv = [0.0f32; 3];
			for a in 0..3
			{
				ffv[a] = (dh[a] / b[a]).clamp(-clamp_c, clamp_c);
			}
			let off = crate::controller::mix_torque_offsets(ffv[0], ffv[1], ffv[2]);
			let mut applied = [0.5f32; 4];
			for m in 0..4
			{
				applied[m] = (applied[m] - off[m]).clamp(0.0, 1.0);
			}
			c.observe_applied(applied);
			// Plant: ω̇ = b·u_applied + d, u via the '+' mixer inverse.
			let u = [
				(applied[3] - applied[1]) * 0.5,
				(applied[2] - applied[0]) * 0.5,
				((applied[0] + applied[2]) - (applied[1] + applied[3])) * 0.25,
			];
			for a in 0..3
			{
				gyro[a] += dt * (b[a] * u[a] + d[a]);
			}
		}
		let dh = c.dhat_estimate();
		for a in 0..3
		{
			let rel = (dh[a] - d[a]).abs() / d[a].abs();
			assert!(
				rel < 0.05,
				"axis {a}: d\u{302}={} vs d={} ({:.1}% off) — the pre-fix loop stalls at d/2",
				dh[a],
				d[a],
				rel * 100.0
			);
		}
		// And the trim now cancels the disturbance: the plant rate is quiescent.
		// (With d̂=d the applied torque is −d/b ⇒ ω̇≈0.)
	}

	/// ABI 34: the GPU score rows for the lag x obs fixtures, digested to one u64.
	fn lag_obs_gpu_rows(ev: &ControllerRolloutEvaluator, c: &WnnController, q0: &[f32], w0: &[f32], eps: usize, steps: usize, lag: f32) -> Vec<f64>
	{
		ev.score(
			&[c], q0, w0, eps, steps,
			(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G), SIM_KD,
			lag,
			[0.0, 0.0, 0.0],
			None, None, None, None, None,
		)
		.expect("gpu score (lag x obs)")[0]
			.to_vec()
	}

	fn lag_obs_fixture(obs_pwm: bool) -> WnnController
	{
		let b = crate::controller::calibrate_control_gains_rs(
			SIM_DT, SIM_ARM, SIM_KT, SIM_KD, SIM_INERTIA, SIM_G, 0.5, 0.05,
		);
		test_controller_dhat_pwm(0xA834, Some(b), false, obs_pwm)
	}

	fn digest_rows(rows: &[f64]) -> u64
	{
		// ABI 51 appended the hold-window column: the pinned digests cover the
		// metrics that existed when they were captured.
		let rows = &rows[..rows.len().min(crate::cpu_score::PRE_ABI51_ROW_METRICS)];
		let mut h = 0xcbf2_9ce4_8422_2325u64;
		for v in rows
		{
			for b in v.to_bits().to_le_bytes()
			{
				h ^= b as u64;
				h = h.wrapping_mul(0x0000_0100_0000_01B3);
			}
		}
		h
	}

	/// ABI-33 digests of the T = 0 GPU score rows (d̂ observer on; obs_pwm off/on),
	/// captured on the pre-change build (commit e56d6084). ABI 34 moved the
	/// kernel's pwm_applied store ABOVE the lag filter; at T = 0 the filter is
	/// skipped, so the rows must not move by a single bit.
	// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
	// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
	// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0xd1a0_5f5c_c870_4b19, 0x8c3c_cc0c_784d_df9c
	const ABI33_T0_GPU_DIGESTS: [u64; 2] = [0xaac8_d4b1_f1e4_71ac /* ABI 116: 0x241e_d704_50e2_6bd4 */, 0x0ad6_b660_b315_494e /* ABI 116: 0x2f1b_77c2_ad90_0109 */];

	#[test]
	fn t0_gpu_lag_obs_rows_bit_identical_to_abi33()
	{
		if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
		{
			return;
		}
		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		let (num_eps, steps) = (8usize, 400usize);
		let (q0, w0) = test_episodes(0xA833, num_eps);
		let got: Vec<u64> = [false, true]
			.iter()
			.map(|&p| digest_rows(&lag_obs_gpu_rows(&ev, &lag_obs_fixture(p), &q0, &w0, num_eps, steps, 0.0)))
			.collect();
		assert_eq!(got, ABI33_T0_GPU_DIGESTS.to_vec(), "T=0 GPU rows moved vs ABI 33 (got {got:#x?})");
	}

	/// ABI 34 — LAG x OBS PARITY (finding 1 of the 05/11 flight-dynamics review).
	/// Under motor lag the kernel stored pwm_applied AFTER the lag filter while the
	/// CPU (WnnController.pwm_applied, the teachers' last_applied) held the
	/// COMMANDED pwm, so the d̂ observer — the consumer of pwm_applied — read a
	/// different u on the GPU scorer than on the CPU trainer. ONE convention now:
	/// COMMANDED (what an IMU-only flight controller knows). Crossed with --obs-pwm
	/// (whose accumulator is the commanded command on both sides) at
	/// T ∈ {0, 0.15, 0.30}, against the PRODUCTION CPU scorer, all 5 metrics.
	/// Non-vacuity: lag must move the GPU row, and the d̂ features must move it
	/// at T > 0 (else the observer convention is untested).
	#[test]
	fn parity_lag_x_obs_pwm_dhat_cpu_vs_gpu()
	{
		if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
		{
			return;
		}
		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		let (num_eps, steps) = (8usize, 400usize);
		let (q0, w0) = test_episodes(0xA833, num_eps);
		for obs_pwm in [false, true]
		{
			let mut c = lag_obs_fixture(obs_pwm);
			let mut t0_row = Vec::new();
			for lag in [0.0f32, 0.15, 0.30]
			{
				let cpu = cpu_scorer_row(&mut c, &q0, &w0, num_eps, steps, lag);
				let gpu = lag_obs_gpu_rows(&ev, &c, &q0, &w0, num_eps, steps, lag);
				for (i, name) in ["reward", "err", "stable", "jerk", "mono"].iter().enumerate()
				{
					assert_rel_close(gpu[i], cpu[i], 2e-2, 1e-4, &format!("obs_pwm={obs_pwm} lag={lag} {name}"));
				}
				assert!(cpu[1] > 1e-3, "lag={lag}: rollout has no attitude error (err={})", cpu[1]);
				if lag == 0.0
				{
					t0_row = gpu.clone();
				}
				else
				{
					assert!(
						(gpu[1] - t0_row[1]).abs() > 1e-6,
						"obs_pwm={obs_pwm}: GPU lag={lag} scored like lag=0 — the filter is unreached"
					);
				}
			}
		}
	}

	/// ABI 35 — the d̂ observer reads the LAGGED actuator on BOTH sides. The
	/// tolerance parity above would pass even if one side still read the
	/// command, so this pins the convention: against two CPU oracles on the same
	/// lagged plant — observer lag = T (ABI 35) and observer lag = 0 (the ABI-34
	/// command convention) — the two must differ materially (the convention is
	/// reached), the production CPU scorer must equal the lag-aware oracle
	/// exactly (it arms the observer), and the GPU row must sit closer to the
	/// lag-aware oracle than to the command one on every metric that separates.
	#[test]
	fn parity_lag_dhat_observer_reads_lagged_actuator()
	{
		if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
		{
			return;
		}
		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		let (num_eps, steps) = (8usize, 400usize);
		let (q0, w0) = test_episodes(0xA835, num_eps);
		for obs_pwm in [false, true]
		{
			for lag in [0.15f32, 0.30]
			{
				let mut c = lag_obs_fixture(obs_pwm);
				c.set_observer_motor_lag_core(lag);
				let aware = cpu_oracle_quad_lag(&mut c, &q0, &w0, num_eps, steps, lag);
				c.set_observer_motor_lag_core(0.0);
				let blind = cpu_oracle_quad_lag(&mut c, &q0, &w0, num_eps, steps, lag);
				let scorer = cpu_scorer_row(&mut c, &q0, &w0, num_eps, steps, lag);
				let gpu = lag_obs_gpu_rows(&ev, &c, &q0, &w0, num_eps, steps, lag);
				eprintln!("[abi35] obs_pwm={obs_pwm} T={lag}: err aware {:.6} blind {:.6} scorer {:.6} gpu {:.6}", aware[1], blind[1], scorer[1], gpu[1]);
				assert!(
					(aware[1] - blind[1]).abs() > 1e-4 * aware[1].abs().max(1e-6),
					"obs_pwm={obs_pwm} T={lag}: observer convention unreached (aware {} == blind {})",
					aware[1], blind[1]
				);
				// CTRL-173 (ABI 114): the scorer accumulates in f32 (the kernel's order), the oracle in f64 — equal to
				// 1e-6, far below the aware/blind gap the test separates.
				assert!((scorer[1] - aware[1]).abs() <= 1e-6 * aware[1].abs() && (aware[1] - blind[1]).abs() > 1e-4 * aware[1].abs(), "obs_pwm={obs_pwm} T={lag}: CPU scorer did not arm the observer lag: scorer {} aware {} blind {}", scorer[1], aware[1], blind[1]);
				let mut separating = 0;
				for i in 0..5
				{
					if (aware[i] - blind[i]).abs() > 1e-9
					{
						separating += 1;
						assert!(
							(gpu[i] - aware[i]).abs() < (gpu[i] - blind[i]).abs(),
							"obs_pwm={obs_pwm} T={lag} metric {i}: GPU {} nearer the command convention {} than lag-aware {}",
							gpu[i], blind[i], aware[i]
						);
					}
				}
				assert!(separating > 0);
			}
		}
	}

	fn test_controller_dhat(seed: u64, dhat_b: Option<[f64; 3]>, ff: bool) -> WnnController
	{
		test_controller_dhat_pwm(seed, dhat_b, ff, false)
	}

	/// test_controller_dhat with the --obs-pwm feature (and delta control, so the
	/// accumulator it reads is a real state) switchable. obs_pwm = false is
	/// test_controller_dhat exactly (same RNG stream, same feature count).
	fn test_controller_dhat_pwm(seed: u64, dhat_b: Option<[f64; 3]>, ff: bool, obs_pwm: bool) -> WnnController
	{
		let (num_motors, levels, bpf, window, n_state, sbpn, obpn) =
			(4usize, 4usize, 3usize, 2usize, 8usize, 8usize, 8usize);
		let num_features = 9usize + if dhat_b.is_some() { 3 } else { 0 } + if obs_pwm { num_motors } else { 0 };
		let frame_bits = num_features * bpf;
		let mut rng = SmallRng::seed_from_u64(seed);
		// d̂ is small (rate-accel residual), so its thresholds must straddle a small
		// range or all 3 features would be constant-TRUE and the feature inert.
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|i| {
				if i >= 9 * bpf
				{
					rng.gen_range(-0.5f32..0.5)
				}
				else
				{
					rng.gen_range(-5.0f32..5.0)
				}
			})
			.collect();
		let state_in = window * frame_bits + n_state;
		let state_connections: Vec<i64> = (0..n_state * sbpn)
			.map(|_| rng.gen_range(0..state_in) as i64)
			.collect();
		let num_out = num_motors * levels;
		let out_in = frame_bits + n_state;
		let output_connections: Vec<i64> = (0..num_out * obpn)
			.map(|_| rng.gen_range(0..out_in) as i64)
			.collect();
		let c = WnnController::new_core(
			num_motors,
			levels,
			bpf,
			window,
			n_state,
			sbpn,
			obpn,
			thresholds,
			state_connections,
			output_connections,
			obs_pwm, // delta_control rides with obs_pwm (the production pairing)
			0.15,
			0.98,
			1.0,
			false,
			false,
			false,
			false,
			false,
			obs_pwm,
			false,
			false,
			0.99,
			1.0,
			SIM_DT,
			false,
			1,
			2,
			None,
			dhat_b,
			0.05,
			ff,
			0.30,
			false,
			false,
			false,
			false,
			false, // stage-2 horizontal channel OFF
			false, // arm D output_full_window OFF (legacy)
			1,     // frame_stride = 1 (legacy every-step window)
		)
		.expect("dhat test controller");
		let mut state_cells = Vec::new();
		for n in 0..n_state
		{
			for a in 0..(1u64 << sbpn)
			{
				state_cells.push((n, a, rng.gen_range(0u8..4u8)));
			}
		}
		let mut out_cells = Vec::new();
		for n in 0..num_out
		{
			for a in 0..(1u64 << obpn)
			{
				out_cells.push((n, a, rng.gen_range(0u8..4u8)));
			}
		}
		for (n, a, v) in state_cells
		{
			let _ = c.write_state_cell_internal(n, a, v);
		}
		for (n, a, v) in out_cells
		{
			let _ = c.write_output_cell_internal(n, a, v);
		}
		c
	}

	/// ABI 12 mode parity: TERNARY and BINARY controllers (planted mode-native
	/// cells) must roll out identically on GPU and CPU — same fire-bit rule,
	/// same cell weights (TERNARY empty=0.5), same BINARY antagonist decode.
	/// Uses the octo geometry harness so the whole decode+torque path is live.
	#[test]
	fn gpu_mode_parity_ternary_binary_closed_loop()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		for mode in [0u8, 3u8]
		{
			let (rows, asym) = perturbed_octo();
			let table = build_rotor_table(&rows, Some(&asym)).unwrap();
			let (num_eps, steps) = (24usize, 300usize);
			let (q0, w0) = test_episodes(0x0C71 + mode as u64, num_eps);
			let mut c = test_controller_mode(8, 0xD11D + mode as u64, true, mode);
			let oracle = cpu_oracle_geometry(&mut c, &rows, Some(asym), &q0, &w0, num_eps, steps);
			let ev = ControllerRolloutEvaluator::new().expect("evaluator");
			let rows_gpu = ev
				.score(
					&[&c],
					&q0,
					&w0,
					num_eps,
					steps,
					(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
					SIM_KD,
					0.0,
					[0.0, 0.0, 0.0],
					None,
					None,
					Some(&table),
					None,
					None,
				)
				.expect("gpu score");
			assert_rel_close(
				rows_gpu[0][0],
				oracle[0],
				2e-2,
				1e-4,
				&format!("mode {mode} reward"),
			);
			assert_rel_close(
				rows_gpu[0][1],
				oracle[1],
				2e-2,
				1e-4,
				&format!("mode {mode} err"),
			);
			assert_rel_close(
				rows_gpu[0][2],
				oracle[2],
				0.0,
				1.0 / num_eps as f64 + 1e-9,
				&format!("mode {mode} stable rate"),
			);
			assert_rel_close(
				rows_gpu[0][3],
				oracle[3],
				2e-2,
				1e-4,
				&format!("mode {mode} jerk"),
			);
			// Non-vacuity: planted cells must actually vary the PWM, else the
			// parity proves nothing about the mode decode path.
			assert!(
				oracle[3] > 1e-4,
				"mode {mode}: closed loop trivially constant (jerk={})",
				oracle[3]
			);
			assert!(
				oracle[1] > 1e-3,
				"mode {mode}: no attitude error (err={})",
				oracle[1]
			);
		}
	}

	/// ABI 12 neutral invariant: an UNTRAINED TERNARY (empty=0.5) or BINARY
	/// (antagonist ΣE−ΣI=0) controller decodes EXACTLY 0.5 — absolute-mode
	/// hover, and residual anchor 0 by construction.
	#[test]
	fn untrained_ternary_binary_decode_exact_hover()
	{
		for mode in [0u8, 3u8]
		{
			let mut c = test_controller_mode(4, 0xAB, false, mode);
			let pwm = c.step([0.01, -0.02, 0.005], [0.1, -0.05, 9.7], [0.0, 0.0, 0.0]);
			for (m, &p) in pwm.iter().enumerate()
			{
				assert_eq!(
					p, 0.5,
					"mode {mode} motor {m}: untrained absolute decode must be exactly neutral"
				);
			}
		}
	}

	/// Phase 2 residual→0 sanity: an all-EMPTY controller decodes exactly 0.5
	/// ⇒ residual = 0 ⇒ the composed rollout IS the allocator-LQR baseline.
	/// GPU (in-kernel alloc_step) vs the production CPU scorer must agree, and
	/// the baseline must actually FLY (stable=1 from small tilts) — the
	/// nominal-geometry sanity gate Phase 3's first run rests on.
	#[test]
	fn gpu_alloc_residual_zero_equals_teacher()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		let (rows, asym) = perturbed_octo();
		let nominal = rows_from(&RotorGeometry::octo_x(SIM_ARM, SIM_KT, SIM_KD));
		let table = build_rotor_table(&rows, Some(&asym)).unwrap();
		let ab = crate::optimal::AllocBaseline::build(
			&nominal,
			SIM_INERTIA,
			12.0,
			1.0,
			1.0,
			0.144,
			None,
			1e-6,
		)
		.unwrap();
		// 2500 steps (2.5 s): the mean err must be dominated by the SETTLED
		// phase, not the 17°-tilt transient, for the stable=1.0 gate below.
		let (num_eps, steps) = (12usize, 2500usize);
		let (q0, w0) = test_episodes(0xA110C, num_eps);
		let mut c = test_controller(8, 0xE0, false); // EMPTY memories → residual 0
		let residual = ResidualCfg {
			scale: 1.0,
			clamp: 0.4,
			pid: [0.0; 10],
			cascade: None,
		};
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		let gpu = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				Some(residual),
				Some(&table),
				Some(&ab),
				None,
			)
			.expect("gpu score");
		let cpu = crate::cpu_score::rollout_one(
			&mut c,
			&q0,
			&w0,
			num_eps,
			steps,
			SIM_DT,
			SIM_ARM,
			SIM_KT,
			SIM_KD,
			SIM_INERTIA,
			SIM_G,
			0.0, // motor_lag_s OFF (axis F anchor)
			[0.0, 0.0, 0.0],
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
			4,
			8,
			Some(&rows),
			Some(&asym),
			Some(&crate::residual_baseline::ResidualBaseline::Alloc(ab.clone())),
			1.0,
			0.4,
			None,
			None, None, None,
		);
		// f32 kernel euler vs f64 CPU euler drifts ~0.006° over 2500 steps —
		// the 3e-4 abs floor absorbs that; anything structural is far larger.
		for (i, name) in ["reward", "err", "stable", "jerk", "mono"]
			.iter()
			.enumerate()
		{
			assert_rel_close(gpu[0][i], cpu[i], 1e-2, 3e-4, &format!("alloc-zero {name}"));
		}
		// The baseline must stabilize the perturbed vehicle from ≤17° tilts.
		assert_eq!(
			gpu[0][2], 1.0,
			"alloc-LQR baseline failed to stabilize (stable={})",
			gpu[0][2]
		);
		assert!(gpu[0][1] > 1e-4, "vacuous rollout (err={})", gpu[0][1]);
	}

	/// Phase 2 residual parity with a LIVE residual: planted cells make the
	/// WNN push nonzero Δu on the alloc baseline — GPU vs the production CPU
	/// scorer on all 5 fitness metrics (discrete decisions ⇒ loose 2%).
	#[test]
	fn gpu_alloc_residual_matches_cpu_scorer()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		let (rows, asym) = perturbed_octo();
		let nominal = rows_from(&RotorGeometry::octo_x(SIM_ARM, SIM_KT, SIM_KD));
		let table = build_rotor_table(&rows, Some(&asym)).unwrap();
		let ab = crate::optimal::AllocBaseline::build(
			&nominal,
			SIM_INERTIA,
			12.0,
			1.0,
			1.0,
			0.144,
			None,
			1e-6,
		)
		.unwrap();
		let (num_eps, steps) = (24usize, 300usize);
		let (q0, w0) = test_episodes(0xA111, num_eps);
		let mut c = test_controller(8, 0xA5, true); // planted → live residual
		let residual = ResidualCfg {
			scale: 0.5,
			clamp: 0.15,
			pid: [0.0; 10],
			cascade: None,
		};
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		let gpu = ev
			.score(
				&[&c],
				&q0,
				&w0,
				num_eps,
				steps,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				Some(residual),
				Some(&table),
				Some(&ab),
				None,
			)
			.expect("gpu score");
		let cpu = crate::cpu_score::rollout_one(
			&mut c,
			&q0,
			&w0,
			num_eps,
			steps,
			SIM_DT,
			SIM_ARM,
			SIM_KT,
			SIM_KD,
			SIM_INERTIA,
			SIM_G,
			0.0, // motor_lag_s OFF (axis F anchor)
			[0.0, 0.0, 0.0],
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
			4,
			8,
			Some(&rows),
			Some(&asym),
			Some(&crate::residual_baseline::ResidualBaseline::Alloc(ab.clone())),
			0.5,
			0.15,
			None,
			None, None, None,
		);
		for (i, name) in ["reward", "err", "stable", "jerk", "mono"]
			.iter()
			.enumerate()
		{
			assert_rel_close(
				gpu[0][i],
				cpu[i],
				2e-2,
				2e-3,
				&format!("alloc-residual {name}"),
			);
		}
		// CTRL-173 (ABI 114): the whole row bit-identical (det euler in alloc_step / AllocBaseline::pwm).
		let bits = |r: &[f64]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
		assert_eq!(bits(&gpu[0]), bits(&cpu[..]), "alloc-residual rows: gpu {:?} cpu {:?}", gpu[0], cpu);
		assert!(
			cpu[3] > 1e-4,
			"residual never moved the PWM (jerk={})",
			cpu[3]
		);
	}

	/// Geometry misuse fails loudly (CPU-fallback contract): rotor-count vs
	/// num_motors mismatch, and residual hybrid on a non-quad geometry.
	#[test]
	fn geometry_guards_fail_loudly()
	{
		if Device::system_default().is_none()
		{
			eprintln!("skipping: no Metal device");
			return;
		}
		let (rows, _) = perturbed_octo();
		let table = build_rotor_table(&rows, None).unwrap();
		let (q0, w0) = test_episodes(1, 2);
		let ev = ControllerRolloutEvaluator::new().expect("evaluator");
		// 8-rotor table, 4-motor controller → mismatch.
		let c4 = test_controller(4, 42, false);
		assert!(
			ev.score(
				&[&c4],
				&q0,
				&w0,
				2,
				10,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				None,
				Some(&table),
				None,
				None,
			)
			.is_err(),
			"rotor/motor mismatch must be refused"
		);
		// Residual hybrid (quad PID baseline) on an N=8 geometry → refused.
		let c8 = test_controller(8, 43, false);
		let residual = ResidualCfg {
			scale: 1.0,
			clamp: 0.4,
			pid: [1.2, 0.0, 0.3, 0.5, 0.6, 0.0, 0.2, 0.5, 0.5, 0.4],
			cascade: None,
		};
		assert!(
			ev.score(
				&[&c8],
				&q0,
				&w0,
				2,
				10,
				(SIM_DT, SIM_ARM, SIM_KT, SIM_INERTIA, SIM_G),
				SIM_KD,
				0.0,
				[0.0, 0.0, 0.0],
				None,
				Some(residual),
				Some(&table),
				None,
				None,
			)
			.is_err(),
			"residual + N≠4 geometry must be refused"
		);
	}

	// ===================================================================
	// ABI 36 (06/11/2026): under motor lag the --obs-pwm feature reports the
	// student's DELIVERED actuator estimate u_a − anchor (the plant-filter twin
	// of its own applied commands), not the command. Fixtures: the lag x obs
	// controller with the d̂ observer OFF (the production recipe) and ON.
	// ===================================================================

	fn abi36_fixture(dhat_on: bool) -> WnnController
	{
		let b = crate::controller::calibrate_control_gains_rs(
			SIM_DT, SIM_ARM, SIM_KT, SIM_KD, SIM_INERTIA, SIM_G, 0.5, 0.05,
		);
		test_controller_dhat_pwm(0xA836, if dhat_on { Some(b) } else { None }, false, true)
	}

	/// ABI-35 digests [CPU ×3, GPU ×3] of the cases in the test below (T = 0
	/// obs_pwm with d̂ off/on; d̂-only at T = 0.20), captured on the pre-change build (ABI 35, commit 0c693ef0) by
	/// running this test there. T = 0 never writes the twin ⇒ not a bit may move.
	// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
	// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
	// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0xdb19_219c_4c0b_0602, 0x4b46_5573_8f4e_2598, 0xcf7e_5176_8f8c_3cd6, 0xe8c6_12ec_82dd_e3ed, 0x69a5_5d2e_e49e_10d5, 0x5e1d_d89a_355a_61c3
	const ABI35_T0_OBS_PWM_DIGESTS: [u64; 6] = [0xca96_83cc_b2ab_f41a /* ABI 116: 0x8589_133c_3dd7_01cc */ /* main ABI 113: 0x4772_cc73_f736_ba60 */, 0xe5e3_bbf5_e3be_597b /* ABI 116: 0x2a25_b2aa_3a23_ae68 */ /* main ABI 113: 0x324d_88d1_5491_2586 */, 0xc0b7_75a7_9b01_c137 /* ABI 116: 0xad34_f410_cf79_9edb */ /* main ABI 113: 0xb3f7_a1e3_2517_120c */, 0xca96_83cc_b2ab_f41a /* ABI 116: 0x8589_133c_3dd7_01cc */, 0xe5e3_bbf5_e3be_597b /* ABI 116: 0x2a25_b2aa_3a23_ae68 */, 0xc0b7_75a7_9b01_c137 /* ABI 116: 0xad34_f410_cf79_9edb */];

	#[test]
	fn abi36_t0_obs_pwm_rows_bit_identical_to_abi35()
	{
		let (num_eps, steps) = (8usize, 400usize);
		let (q0, w0) = test_episodes(0xA836, num_eps);
		// (d̂ on, obs_pwm on, lag): T = 0 with obs_pwm, plus the d̂-only lagged
		// controller (obs_pwm off) — the twin's d̂ consumer must not move either.
		let cases = [(false, true, 0.0f32), (true, true, 0.0), (true, false, 0.20)];
		let fixture = |dhat_on: bool, obs: bool| {
			let b = crate::controller::calibrate_control_gains_rs(
				SIM_DT, SIM_ARM, SIM_KT, SIM_KD, SIM_INERTIA, SIM_G, 0.5, 0.05,
			);
			test_controller_dhat_pwm(0xA836, if dhat_on { Some(b) } else { None }, false, obs)
		};
		let mut got = Vec::new();
		for &(d, o, lag) in &cases
		{
			let mut c = fixture(d, o);
			got.push(digest_rows(&cpu_scorer_row(&mut c, &q0, &w0, num_eps, steps, lag)));
		}
		let ev = if std::env::var("WNN_SKIP_GPU_TESTS").is_ok() { None } else { ControllerRolloutEvaluator::new().ok() };
		if let Some(ev) = ev.as_ref()
		{
			for &(d, o, lag) in &cases
			{
				got.push(digest_rows(&lag_obs_gpu_rows(ev, &fixture(d, o), &q0, &w0, num_eps, steps, lag)));
			}
		}
		eprintln!("[abi36] ABI-35 pin digests {got:#x?}");
		assert_eq!(got[..], ABI35_T0_OBS_PWM_DIGESTS[..got.len()], "obs_pwm T=0 / d̂-only lagged rows moved vs ABI 35");
	}

	/// The feature IS the delivered actuator: on a lagged plant, every step's
	/// obs_pwm features equal the plant-expression reference filter of the
	/// commands that flew, minus the anchor (bit-exact), from the step after the
	/// first command; t = 0 reads the accumulator. pwm_feature_obs() (what the
	/// DAgger rollout records for the replay) equals what compute_features then
	/// produces, bit for bit, at every step. At T = 0 the feature is the command.
	#[test]
	fn abi36_obs_pwm_reports_delivered_actuator_under_lag()
	{
		for lag in [0.0f32, 0.20]
		{
			let mut c = abi36_fixture(false);
			c.set_observer_motor_lag_core(lag);
			let mut sim = AttitudeSim::new(SIM_DT, SIM_ARM, SIM_KT, SIM_KD, SIM_INERTIA, SIM_G);
			sim.set_motor_lag(lag);
			c.reset(0.0);
			sim.reset(Some([0.995, 0.07, -0.05, 0.0]), Some([0.3, -0.2, 0.1]));
			let alpha = 4.0f32 * SIM_DT / lag.max(4.0 * SIM_DT);
			let off = 9usize; // obs_pwm sits right after the 9 base features (d̂ off)
			let mut filt = [0.0f32; 4];
			let mut last_cmd = [0.0f32; 4];
			assert_eq!(c.obs_pwm_delivered(), lag > 0.0, "T={lag}: obs_pwm_delivered");
			let mut separated = false;
			for t in 0..600usize
			{
				let (gyro, accel) = sim.read_imu();
				let preview = c.pwm_feature_obs();
				let cmd_feat: Vec<f32> = (0..4).map(|m| c.pwm_feature_obs_command(m)).collect();
				let out = c.step(gyro, accel, [0.0; 3]);
				let feats = c.last_feature_vector_ref().to_vec();
				for m in 0..4
				{
					assert_eq!(feats[off + m].to_bits(), preview[m].to_bits(), "T={lag} t={t} m={m}: pwm_feature_obs != feature");
					let want = if lag > 0.0 && t >= 1 { filt[m] - c.bank_anchor(m) } else { cmd_feat[m] };
					assert_eq!(feats[off + m].to_bits(), want.to_bits(), "T={lag} t={t} m={m}: feature {} vs want {}", feats[off + m], want);
					if (feats[off + m] - cmd_feat[m]).abs() > 1e-6
					{
						separated = true;
					}
				}
				// What flies: a wobbled command (the observe_applied path), so the
				// twin must follow what FLEW, not step()'s return.
				let wob = 0.01 * ((t as f32) * 0.07).sin();
				let applied = [
					(out[0] + wob).clamp(0.0, 1.0),
					out[1],
					(out[2] - wob).clamp(0.0, 1.0),
					out[3],
				];
				c.observe_applied(applied);
				for m in 0..4
				{
					filt[m] = if t == 0 { applied[m] } else { filt[m] + alpha * (applied[m] - filt[m]) };
				}
				last_cmd = applied;
				sim.step(applied);
			}
			let _ = last_cmd;
			assert_eq!(separated, lag > 0.0, "T={lag}: delivered vs command separation {separated}");
		}
	}

	/// ABI 36 CPU/GPU parity under lag with the d̂ observer OFF (the production
	/// recipe — the twin now runs without it): GPU rows track the production CPU
	/// scorer, and the convention is REACHED — the CPU scorer equals the
	/// delivered-convention oracle exactly, differs from the command-convention
	/// oracle (observer lag 0 on the same lagged plant), and the GPU row sits
	/// nearer the delivered oracle on every metric that separates.
	#[test]
	fn abi36_parity_lag_obs_pwm_delivered_cpu_vs_gpu()
	{
		if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
		{
			return;
		}
		let ev = match ControllerRolloutEvaluator::new()
		{
			Ok(e) => e,
			Err(_) => return,
		};
		let (num_eps, steps) = (8usize, 400usize);
		let (q0, w0) = test_episodes(0xA836, num_eps);
		for dhat_on in [false, true]
		{
			for lag in [0.15f32, 0.20, 0.30]
			{
				let mut c = abi36_fixture(dhat_on);
				c.set_observer_motor_lag_core(lag);
				let aware = cpu_oracle_quad_lag(&mut c, &q0, &w0, num_eps, steps, lag);
				c.set_observer_motor_lag_core(0.0);
				let blind = cpu_oracle_quad_lag(&mut c, &q0, &w0, num_eps, steps, lag);
				let scorer = cpu_scorer_row(&mut c, &q0, &w0, num_eps, steps, lag);
				let gpu = lag_obs_gpu_rows(&ev, &c, &q0, &w0, num_eps, steps, lag);
				eprintln!("[abi36] dhat={dhat_on} T={lag}: err delivered {:.6} command {:.6} scorer {:.6} gpu {:.6}", aware[1], blind[1], scorer[1], gpu[1]);
				// CTRL-173 (ABI 114): the scorer accumulates in f32 (the kernel's order), the oracle in f64 — equal to
				// 1e-6, far below the aware/blind gap the test separates.
				assert!((scorer[1] - aware[1]).abs() <= 1e-6 * aware[1].abs() && (aware[1] - blind[1]).abs() > 1e-4 * aware[1].abs(), "dhat={dhat_on} T={lag}: CPU scorer did not arm the actuator twin: scorer {} aware {} blind {}", scorer[1], aware[1], blind[1]);
				for (i, name) in ["reward", "err", "stable", "jerk", "mono"].iter().enumerate()
				{
					assert_rel_close(gpu[i], scorer[i], 2e-2, 1e-4, &format!("abi36 dhat={dhat_on} T={lag} {name}"));
				}
				let mut separating = 0;
				for i in 0..5
				{
					if (aware[i] - blind[i]).abs() > 1e-9
					{
						separating += 1;
						assert!(
							(gpu[i] - aware[i]).abs() < (gpu[i] - blind[i]).abs(),
							"dhat={dhat_on} T={lag} metric {i}: GPU {} nearer the command convention {} than delivered {}",
							gpu[i], blind[i], aware[i]
						);
					}
				}
				assert!(separating > 0, "dhat={dhat_on} T={lag}: delivered and command conventions indistinguishable");
			}
		}
	}
}
