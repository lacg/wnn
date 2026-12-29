//! Drone-controller hot-path: attitude simulator, WNN controller wrapper,
//! Strategy-5 QSR-weighted decoder, monotonicity violation count, and
//! reward computation.
//!
//! Per the design memory `project_drone_controller_paper1.md`:
//! - `AttitudeSim`: rigid-body rotational dynamics + motor torques (no
//!   translation; attitude stabilization only for paper #1).
//! - `WnnController`: stateful per-step wrapper that thermometer-encodes
//!   IMU + setpoint, forwards through a `RAMRecurrentNetwork`, decodes
//!   Strategy-5, and emits 4 normalized motor PWM in [0, 1].
//! - `strategy_5_qsr_weighted`: per-motor decode of 256 raw QSR cell
//!   values (0..3) into a bucket index in [0, 255] via the weighted-sum
//!   mapping FALSE=0.0, WEAK_FALSE=0.25, WEAK_TRUE=0.75, TRUE=1.0.
//! - `monotonicity_violations`: counts thermometer-pattern violations
//!   for the soft regularizer in the training reward.
//! - `compute_reward`: scalar reward = -attitude_error²
//!                       - λ_smooth × motor_command_jerk²
//!                       - λ_mono × monotonicity_violations
//!
//! This file is the in-Rust hot path. The Python side
//! (`src/wnn/control/`) holds the GA orchestration + episode runner.
//!
//! STATUS: sim physics LIVE; controller forward + thermometer encoding
//! still TODO. AttitudeSim integrates real rigid-body rotational dynamics
//! via RK4. Decoders + reward + monotonicity are pure-data utilities that
//! work end-to-end.

use ram_core::cell_mode::{CellMode, UnwrittenLean};
use std::collections::VecDeque;

use pyo3::prelude::*;

use crate::cell_mode::decode_motor_cells;
use ram_core::bank_decode::output_target_bit;
use crate::controller_training::solve_partial_connectivity_qsr_reachable;
use ram_core::neuron_memory::compute_address_sparse;
use ram_core::sparse_memory::SparseLayerMemory;

// ABI 35: bptt window PREPARE + CPU WALK (child module: reaches private fields).
#[path = "bptt_walk_cpu.rs"]
mod bptt_walk_cpu;

// WNN-11: read-only decision probe (child module: reaches private fields; additive only).
#[path = "decide_probe.rs"]
mod decide_probe;

// Strategy-5 QSR weight lookup = the canonical QUAD table (single source of
// truth in neuron_memory.rs; the GPU twin lives in shaders/common.metal).
use ram_core::neuron_memory::QUAD_WEIGHTS as QSR_WEIGHTS;

// Neutral decode = the untrained-cell decode value, DERIVED from the active
// cell semantics (Luiz 12/07/2026): unwritten sparse cells read EMPTY_U8 and
// decode to QSR_WEIGHTS[EMPTY_U8] — 0.75 under QUAD; a TERNARY substrate
// (empty→0.5) would yield 0.5 automatically. Single anchor for BOTH
// delta-control (delta=0 ⇒ untrained controller HOLDS throttle — the stable
// bootstrap) and residual composition (residual=0 ⇒ untrained hybrid IS the
// analytic baseline EXACTLY — pre-ABI-11 anchored at a hardcoded 0.5, which
// silently composed a +clamp collective offset).
pub(crate) const NEUTRAL_DECODE: f32 = QSR_WEIGHTS[ram_core::neuron_memory::EMPTY_U8 as usize];

/// Map a Strategy-5 decode in [0,1] to a per-step PWM delta in
/// [-delta_max, +delta_max], piecewise-linear with neutral at `n` — the
/// controller's mode-derived neutral (cell_mode::neutral_decode; ABI 12) —
/// so both decode halves reach the full ± range.
///
/// NON-UNIFORM ALPHABET (`gamma`, 09/08/2026). The decode is quantized: with
/// `levels` per motor the normalized offset t = (decoded−n)/half arrives in
/// steps of 2/levels, so a LINEAR map spaces the reachable deltas uniformly and
/// the smallest nonzero correction is delta_max/(levels/2) — at 16 levels /
/// delta_max 0.1 that is 0.0125 PWM, and holding an equilibrium means orbiting
/// it in a limit cycle of that amplitude. The alphabet probe refined that
/// uniformly (levels 32/64) and REFUTED at its bar: L64 halved hold on one seed,
/// lost on the other, and tripled the cell count (Σ36M vs Σ11M) — footprint the
/// FPGA/MCU claim cannot spend.
///
/// gamma applies |t|^gamma before scaling: same range, same neutral, same level
/// count, same footprint — but resolution CONCENTRATED near zero where the limit
/// cycle lives, at the cost of coarser steps near full authority (where the
/// transient dominates and precision is worthless). At 16 levels the finest step
/// goes 0.0125 → 0.0125^gamma·delta_max^(1−gamma): gamma=2 gives 0.0016 (8×
/// finer) with no extra neurons. gamma=1.0 is EXACTLY the old piecewise-linear
/// map (bit-identical: powf(x,1.0) is exact), so it is a no-op default.
#[inline]
fn shape_gamma(t: f32, gamma: f32) -> f32
{
	if gamma == 1.0
	{
		t
	}
	else
	{
		// CTRL-173 (ABI 114): the det pow (ram_core::det_math ↔ common.metal wnn_det_pow).
		ram_core::det_math::pow_det(t.abs(), gamma).copysign(t)
	}
}

/// ABI 57: the yaw output bank (r under CTBR [T, p, q, r]; τ_yaw under decouple [T, τr, τp, τy]).
pub(crate) const YAW_BANK: usize = 3;

#[inline]
pub(crate) fn decoded_to_delta(decoded: f32, delta_max: f32, n: f32, gamma: f32) -> f32
{
	let t = if decoded >= n
	{
		(decoded - n) / (1.0 - n)
	}
	else
	{
		(decoded - n) / n
	};
	shape_gamma(t, gamma) * delta_max
}

/// Inverse of decoded_to_delta: the decode target that yields a desired delta.
/// Used to turn the teacher's (target_pwm - current_pwm) into an output target.
/// MUST invert the gamma shaping too — a DAgger label encoded with the wrong
/// inverse teaches the student a delta it will never emit.
#[inline]
pub(crate) fn delta_to_decoded(delta: f32, delta_max: f32, n: f32, gamma: f32) -> f32
{
	let d = delta.clamp(-delta_max, delta_max);
	let t = shape_gamma(d / delta_max, 1.0 / gamma); // inverse of |t|^gamma
	if t >= 0.0
	{
		n + t * (1.0 - n)
	}
	else
	{
		n + t * n
	}
}

// Controller input feature layout used by WnnController::step():
//   features 0..3 = body-frame gyro (rad/s)
//   features 3..6 = body-frame specific force (m/s²)
//   features 6..9 = target attitude RPY (rad)
const NUM_FEATURES: usize = 9;

// =============================================================================
// Quaternion + vector math helpers (private; not exposed via PyO3).
//
// Convention (right-hand frame, z-up body):
//   q = (w, x, y, z) unit quaternion, body-to-world.
//   q = identity (1, 0, 0, 0) means body is level with world.
// Body axes:
//   +x = forward, +y = left, +z = up (right-handed).
// =============================================================================

#[inline]
pub(crate) fn q_normalize(q: [f32; 4]) -> [f32; 4]
{
	let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
	if n > 0.0
	{
		[q[0] / n, q[1] / n, q[2] / n, q[3] / n]
	}
	else
	{
		[1.0, 0.0, 0.0, 0.0]
	}
}

#[inline]
fn q_conjugate(q: [f32; 4]) -> [f32; 4]
{
	[q[0], -q[1], -q[2], -q[3]]
}

/// Hamilton product a ⊗ b (in w, x, y, z order).
#[inline]
pub(crate) fn q_multiply(a: [f32; 4], b: [f32; 4]) -> [f32; 4]
{
	let (aw, ax, ay, az) = (a[0], a[1], a[2], a[3]);
	let (bw, bx, by, bz) = (b[0], b[1], b[2], b[3]);
	[
		aw * bw - ax * bx - ay * by - az * bz,
		aw * bx + ax * bw + ay * bz - az * by,
		aw * by - ax * bz + ay * bw + az * bx,
		aw * bz + ax * by - ay * bx + az * bw,
	]
}

/// Rotate a 3-vector v in WORLD frame to BODY frame using q (body-to-world).
/// v_body = q* · v_world · q  (with v promoted to pure quaternion (0, vx, vy, vz)).
#[inline]
pub(crate) fn rotate_world_to_body(q: [f32; 4], v: [f32; 3]) -> [f32; 3]
{
	let v_q = [0.0, v[0], v[1], v[2]];
	let tmp = q_multiply(q_conjugate(q), v_q);
	let res = q_multiply(tmp, q);
	[res[1], res[2], res[3]]
}

/// Rotate a 3-vector v in BODY frame to WORLD frame using q (body-to-world).
/// v_world = q · v_body · q*.
#[cfg(test)]
pub(crate) fn rotate_body_to_world_pub(q: [f32; 4], v: [f32; 3]) -> [f32; 3]
{
	rotate_body_to_world(q, v)
}

#[inline]
fn rotate_body_to_world(q: [f32; 4], v: [f32; 3]) -> [f32; 3]
{
	let v_q = [0.0, v[0], v[1], v[2]];
	let tmp = q_multiply(q, v_q);
	let res = q_multiply(tmp, q_conjugate(q));
	[res[1], res[2], res[3]]
}

#[inline]
fn vec_add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3]
{
	[a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec_scale3(v: [f32; 3], s: f32) -> [f32; 3]
{
	[v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3]
{
	[
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	]
}

#[inline]
fn q_add(a: [f32; 4], b: [f32; 4]) -> [f32; 4]
{
	[a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline]
fn q_scale(q: [f32; 4], s: f32) -> [f32; 4]
{
	[q[0] * s, q[1] * s, q[2] * s, q[3] * s]
}

// =============================================================================
// Disturbances (W2 — weather). SINGLE SOURCE OF TRUTH for the counter-based
// noise RNG; the Metal twin lives in shaders/controller_rollout.metal and MUST
// mirror the integer path bit-for-bit (the `should_skip_sample` precedent,
// shaders/marker_train.metal:87).
//
// Every stochastic draw is a PURE FUNCTION of (seed, step_idx, axis, channel)
// — no stateful RNG to sync between CPU and GPU. Gaussian draws use Box-Muller
// over two consecutive hashed uniforms (sub-draw k ∈ {0, 1}).
//
// CHANNEL IDS (canonical registry — do not renumber; Metal mirrors these):
//   0 = D2 gust OU innovation            (axis 0..2, drawn post-step)
//   1 = D4 gyro white noise              (axis 0..2, drawn at read_imu)
//   2 = D4 gyro bias random walk         (axis 0..2, drawn post-step)
//   3 = D4 accel white noise             (axis 0..2, drawn at read_imu)
//   4 = QSR/PLN decode coin              (axis = motor, k = level, per step)
//   5 = D5 sensor-freeze start draw      (axis 0, k 0; uniform per step)
//   6 = D7 per-episode torque scale      (axis 0..2, k 0; step 0 only)
//   7 = TRAINING per-episode motor asym δ (ram_core::counter_rng layer 7, index = motor)
//   8 = TRAINING per-episode motor lag T  (ram_core::counter_rng layer 8; HOST-side only —
//       the Metal scorer reads the drawn T from buffer 30, train_lag_range.rs, CTRL-87)
//   9 = per-episode plant inertia scale    (counter_rng layer 9; host-side, plant_jitter.rs)
//  10 = per-episode control latency steps  (counter_rng layer 10; host-side, plant_jitter.rs)
//  15 = per-episode seed derivation      (axis 0, k 0; step = episode index)
// =============================================================================

pub const DIST_CH_GUST: u32 = 0;
pub const DIST_CH_GYRO: u32 = 1;
pub const DIST_CH_GYRO_BIAS: u32 = 2;
pub const DIST_CH_ACCEL: u32 = 3;
/// QSR/PLN stochastic-decode coin channel. axis=motor, k=level → a fresh coin
/// per (seed, step_idx, motor, level): PER-TIMESTEP firing (no masking). Drawn
/// with the same counter PRNG as the disturbances so it is bit-mirrored CPU↔GPU.
pub const DIST_CH_MEM_COIN: u32 = 4;
/// D5 sensor dropout/freeze: one uniform per step (axis 0, k 0) — a freeze
/// episode STARTS when u < dropout_prob (drawn only while not frozen).
pub const DIST_CH_DROPOUT: u32 = 5;
/// D7 dynamics randomization: per-axis torque scale drawn ONCE per episode at
/// step 0 — uniform in [1-j, 1+j] (axis 0..2, k 0).
pub const DIST_CH_TORQUE_SCALE: u32 = 6;
/// D3 TRAINING draw (ABI 38, Luiz 06/11 "train the same way, asymmetric"): the
/// per-episode motor-asymmetry δ of a TRAINING episode, one uniform per motor —
/// drawn on ram_core::counter_rng with this id as the layer (see train_motor_asym).
pub const DIST_CH_MOTOR_ASYM: u32 = 7;
/// CTRL-87 (ABI 68): the per-episode TRAINING motor-lag draw (train_lag_range.rs) — one
/// uniform per episode on ram_core::counter_rng with this id as the layer. Host-side only.
pub const DIST_CH_MOTOR_LAG: u32 = 8;
/// CTRL-89 (ABI 70): the per-episode plant INERTIA scale and CONTROL LATENCY draws
/// (plant_jitter.rs) — one uniform each per episode on ram_core::counter_rng. Host-side only.
pub const DIST_CH_INERTIA: u32 = 9;
pub const DIST_CH_LATENCY: u32 = 10;
/// CTRL-100 (ABI 75): the position sensor's noise / drop / scale / offset streams
/// (pos_sensor.rs, hashed per stream first). Metal twin: DIST_CH_POS_SENSOR.
pub const DIST_CH_POS_SENSOR: u32 = 11;
// 12 = tw_tail.rs DIST_CH_TW_TAIL (ABI 89); 13 = reward_writes.rs DIST_CH_RW_EXPLORE (CTRL-147,
// ABI 91: the reward-write trainer's exploration coin, host-side only). Never renumber.
pub const DIST_CH_EP_SEED: u32 = 15;

/// Fold the u64 disturbance seed into the u32 the counter hash consumes.
/// Hosts that pre-fold (metal_controller) and the sim itself must agree.
#[inline]
pub fn dist_seed32(seed: u64) -> u32
{
	(seed ^ (seed >> 32)) as u32
}

/// xorshift32 counter hash of (seed, step, axis, channel, sub-draw k) — same
/// style as `should_skip_sample` (marker_train.metal:87 / tiered_sparse.rs):
/// linear index mixing with large odd constants, then xorshift32.
#[inline]
pub fn dist_hash_u32(seed: u32, step: u32, axis: u32, channel: u32, k: u32) -> u32
{
	let mut rng = seed
		.wrapping_add(step.wrapping_mul(2_654_435_761))
		.wrapping_add(axis.wrapping_mul(1_000_003))
		.wrapping_add(channel.wrapping_mul(97_780_813))
		.wrapping_add(k.wrapping_mul(668_265_263));
	if rng == 0
	{
		rng = 1;
	}
	rng ^= rng << 13;
	rng ^= rng >> 17;
	rng ^= rng << 5;
	rng
}

/// Uniform in [0, 1) from the counter hash (top 24 bits, like should_skip_sample).
#[inline]
fn dist_uniform(seed: u32, step: u32, axis: u32, channel: u32, k: u32) -> f32
{
	(dist_hash_u32(seed, step, axis, channel, k) >> 8) as f32 / 16_777_216.0
}

/// Standard-normal draw via Box-Muller over sub-draws k=0 (radius) and k=1
/// (angle). u1 is clamped away from 0 so ln() is finite (same clamp in Metal).
#[inline]
pub fn dist_gauss(seed: u32, step: u32, axis: u32, channel: u32) -> f32
{
	let u1 = dist_uniform(seed, step, axis, channel, 0).max(1e-7);
	let u2 = dist_uniform(seed, step, axis, channel, 1);
	// CTRL-173 (ABI 114): basic-op ln / cos (ram_core::det_math), bit-identical to the kernel's
	// wnn_det_box_muller — libm's f32 ln / cos are not reproducible on Metal.
	ram_core::det_math::box_muller_det(u1, u2)
}

/// ABI 38: the motor asymmetry a TRAINING episode flies — the fixed per-motor
/// multipliers × (1 + δ_m), δ_m ~ U(−mag, +mag) iid per motor: the SAME
/// distribution the scorer resolves (training.DisturbanceConfig.resolved_motor_asym:
/// x·(1 + U(−mag, mag))), drawn per EPISODE from the episode's weather seed on the
/// shared counter RNG (ram_core::counter_rng, SplitMix64-finalised; layer = channel
/// 7, index = motor) instead of once per scoring pool. NOT dist_hash_u32: its single
/// xorshift32 round over a linear (axis·1_000_003) mix correlates neighbouring axes
/// (measured ρ ≈ 0.4 between motors 0/1 on this draw — train_asym_tests). The training
/// episode seeds come from the trainer's own fold-seeded loop rng, so a training
/// draw never reproduces a scorer pool's airframe.
///
/// mag == 0 returns `base` untouched (no draw), so every run without
/// --motor-asym-mag is bit-identical to ABI 37. Expression order: −mag + 2·mag·u.
pub fn train_motor_asym(base: [f32; 4], mag: f32, seed: u64) -> [f32; 4]
{
	if mag == 0.0
	{
		return base;
	}
	let mut out = base;
	for (m, v) in out.iter_mut().enumerate()
	{
		let u = ram_core::counter_rng::uniform(seed, 0, 0, DIST_CH_MOTOR_ASYM as u64, m as u64, 0) as f32;
		*v = base[m] * (1.0 + (-mag + 2.0 * mag * u));
	}
	out
}

/// Per-episode disturbance seed from a base seed + episode index — the SAME
/// derivation the Metal rollout kernel uses (channel 15), exposed to Python so
/// hosts/tests never re-implement the hash. Batched paths (Metal scoring,
/// eval_ensemble) use this; run_episode instead draws its per-episode seed from
/// the numpy episode rng (documented there).
#[pyfunction]
pub fn disturbance_episode_seed(seed: u64, episode_idx: u64) -> u64
{
	dist_hash_u32(dist_seed32(seed), episode_idx as u32, 0, DIST_CH_EP_SEED, 0) as u64
}

/// W2 disturbance parameters (all four primitives). Plain data; `AttitudeSim`
/// holds an `Option<Disturbance>` — None ⇒ the bit-identical clean sim.
#[derive(Clone, Copy, Debug)]
pub struct Disturbance
{
	// D1: constant body-frame torque bias (N·m) — the integrator test.
	pub tau_bias: [f32; 3],
	// D2: Ornstein-Uhlenbeck gust torque per axis:
	//     gust += -gust/tau_c·dt + sigma·sqrt(dt)·ξ  (updated AFTER use).
	pub gust_sigma: f32,
	pub gust_tau_c: f32,
	// D3: per-motor k_thrust multipliers (1.0 = clean motor).
	pub motor_asym: [f32; 4],
	// D4: sensor noise — gyro white σ + slow bias walk; accel white σ.
	pub gyro_sigma: f32,
	pub gyro_bias_walk: f32,
	pub accel_sigma: f32,
	// D5: sensor dropout/freeze — per-step probability a freeze episode
	// STARTS + its duration in steps. While frozen read_imu returns the LAST
	// pre-freeze cached reading (frozen sensors, not zeros). 0 = off.
	pub dropout_prob: f32,
	pub dropout_len_steps: u32,
	// D6: observation latency — read_imu returns the NOISY reading from this
	// many steps ago (ring-buffered; clamped to IMU_RING_LEN). 0 = off.
	pub obs_delay_steps: u32,
	// D7: dynamics randomization — per-EPISODE per-axis torque scale drawn
	// uniform in [1-j, 1+j] (channel 6, step 0); multiplies the TOTAL torque
	// (base+bias+gust) in step() ⇒ inertia/mass mismatch. 0 = off.
	pub torque_scale_jitter: f32,
	// Base seed for the counter RNG (folded to u32 via dist_seed32).
	pub seed: u64,
}

/// D6 observation-latency ring length (post-noise IMU readings). obs_delay_steps
/// is clamped to this: the entry for step t-8 survives until step() t pushes over
/// it, and lookups happen BEFORE that push on both the CPU and Metal paths.
pub const IMU_RING_LEN: usize = 8;

/// CTRL-172: floats in one external-plant truth row (AttitudeSim::export_truth layout).
pub(crate) const TRUTH_LEN: usize = 16;

// =============================================================================
// AttitudeSim
// =============================================================================
//
// '+' quadcopter motor layout (body frame, z-up, x forward, y left):
//   Motor 0 = front, at  ( +L,  0, 0)
//   Motor 1 = right, at  (  0, -L, 0)
//   Motor 2 = rear,  at  ( -L,  0, 0)
//   Motor 3 = left,  at  (  0, +L, 0)
//
// Each motor produces upward (+z) thrust = k_thrust × pwm². Body-frame torque
// per motor i is r_i × F_i. Yaw drag torque comes from prop counter-rotation:
//   Motors 0, 2 spin CCW (+z aerodynamic drag torque on the airframe)
//   Motors 1, 3 spin CW  (-z aerodynamic drag torque on the airframe)
// Net yaw torque ∝ k_drag × (T_0 - T_1 + T_2 - T_3).

// CTRL-170 (ABI 103): Clone — route 1 branches a flight from a snapshot (rollout_improvement.rs).
// Every field is plain data or Clone; a clone steps bit for bit like the original (the per-step
// noise is a counter RNG keyed by (dist.seed, step_idx), so branches share common random numbers).
#[pyclass]
#[derive(Clone)]
pub struct AttitudeSim
{
	// Unit quaternion (w, x, y, z), body-to-world. Identity = level.
	q: [f32; 4],
	// Angular velocity in body frame (rad/s).
	omega: [f32; 3],
	// Simulator time (s).
	t: f32,
	// Integration step (s). Default 1 ms = 1 kHz update.
	dt: f32,

	// MOTOR LAG (12/08/2026). First-order actuator dynamics, Molchanov et al.
	// arXiv:1903.04628 eq. (7) VERBATIM:
	//     u'_t = (4·dt / T)·(u_t − u'_{t−1}) + u'_{t−1},     T ≥ 4·dt
	// where T is the 2% SETTLING TIME, not the time constant: τ = T/4, and the
	// 4 in the numerator IS that conversion (4dt/T = dt/τ). Their nominal is
	// T = 0.15 s ⇒ τ = 0.0375 s, randomized U(0.1, 0.2). Reading T as τ would
	// make the actuator 4× more sluggish than the source and bias any transfer
	// test toward failure — see docs/disturbance_param_sources.md S8/S8b.
	//
	// 0.0 ⇒ OFF and BIT-IDENTICAL to every result flown before this (the filter
	// is skipped entirely, not run with a unity coefficient). Continuous rather
	// than a boolean so the breaking point can be SWEPT (Luiz, 12/08): "how much
	// lag survives" is a far more useful number than a pass/fail.
	motor_settling_time_s: f32,
	// CTRL-86 S1 (ABI 65): the SPIN-DOWN settling time. 0.0 ⇒ symmetric (down = up):
	// the ABI-64 coefficient on every step, bit-identical. Per motor per step the
	// filter uses T_up when the command is above the filtered value, T_down otherwise
	// (actuator_spec.rs).
	motor_settling_time_down_s: f32,
	// CTRL-86 S2 (ABI 65): the armed-idle floor of every motor command. 0.0 ⇒ the
	// ABI-64 clamp [0, 1] (the same f32 operation), bit-identical.
	pwm_min: f32,
	// Filtered rotor commands u'. Episode-scoped: reset() seeds them to the
	// neutral hover expression, matching the controller's own accumulator init,
	// so a lagged episode does not open with a spurious spin-up transient.
	motor_filt: [f32; 8],
	motor_filt_init: bool,

	// Physical parameters (defaults model a ~250 g class quadcopter).
	arm_length: f32,   // motor-to-CG distance L (m)
	k_thrust: f32,     // N per pwm² unit (so pwm=1.0 → k_thrust N per motor)
	k_drag: f32,       // yaw-drag-torque to thrust ratio (dimensionless)
	inertia: [f32; 3], // diagonal inertia tensor (Ixx, Iyy, Izz) in kg·m² — the PLANT's
	gravity: f32,      // m/s² (default 9.81)
	// CTRL-89 (ABI 70): the as-built inertia; set_inertia_scale_core flies nominal × s
	// (absolute, so a reused sim never compounds episodes). Never read otherwise.
	inertia_nominal: [f32; 3],
	// CTRL-89 (ABI 70): CONTROL LATENCY — the plant receives the command issued
	// `cmd_delay_steps` physics steps earlier (plant_jitter.rs). 0 ⇒ the ring is never
	// touched (the ABI-68 actuator, bit-identical). The delay persists across reset like
	// the motor lag; the ring is episode-scoped (re-seeded with the first command).
	cmd_delay_steps: u32,
	cmd_ring: [[f32; 4]; crate::plant_jitter::MAX_LATENCY_STEPS as usize],
	cmd_ring_pos: u32,
	cmd_ring_init: bool,

	// STAGE 1 TRANSLATION (scope C, 13/08/2026): vertical DOF only — z, vz,
	// mass. v̇z = (ΣT·cosθ)/m − g with cosθ = R33 = 1 − 2(qx² + qy²), integrated
	// semi-implicit Euler OUTSIDE the attitude RK4. The coupling is ONE-WAY:
	// attitude tilts the thrust vector, translation never feeds back into
	// rotation — so enabling it cannot perturb any attitude trajectory
	// (asserted bit-exact in translation_on_leaves_attitude_bit_identical).
	// x/y and the full 13-state RK4 are stage 2
	// (docs/scope_c_full_controller_spec.md). DISABLED by default ⇒
	// bit-identical to every result flown before 13/08/2026.
	translation_enabled: bool,
	// Vehicle mass (kg). A PLANT parameter, randomized across episodes by the
	// hosts, NEVER a feature (Luiz, 12/08 — a controller observes that it is
	// sinking, not its own mass; Molchanov randomizes thrust-to-weight
	// U(1.8, 2.5) and never inputs it).
	mass: f32,
	// World-frame altitude (m, +up, 0 = episode reference) and vertical
	// velocity (m/s). Episode-scoped: reset() zeroes them; per-episode ICs go
	// through set_vertical_state() after reset.
	z: f32,
	vz: f32,
	// STAGE 2 (scope C, 13/08/2026): world-frame HORIZONTAL position (m) and
	// velocity (m/s), integrated by the same semi-implicit Euler as (z, vz) and
	// for the same reason — horizontal motion is driven by TILT, so it is slower
	// still than the vertical channel, and the coupling stays ONE-WAY (with only
	// thrust and gravity modelled, attitude never depends on p or v). Riding
	// under `translation_enabled` with the vertical states means stage-1 runs
	// gain x/y for free while staying bit-identical: at zero tilt the horizontal
	// acceleration is exactly zero, so x/y never leave the origin unless the
	// vehicle actually tips. See docs/scope_c_stage2_chunk_b_teacher.md
	// (decision 2) for why these are NOT folded into the attitude RK4.
	x: f32,
	y: f32,
	vx: f32,
	vy: f32,
	// ABI 32 (31/10/2026, Luiz option A — "that is the real life"): the IMU's
	// accelerometer reads SPECIFIC FORCE (thrust + drag over mass, body frame)
	// instead of the ideal inclinometer −g_body. A free-flying quad's
	// accelerometer carries NO tilt by itself (≈ (0, 0, T/m)); real flight
	// controllers get tilt from gyro integration, corrected by the accelerometer
	// on average (an attitude estimator). Only meaningful with translation on;
	// OFF by default ⇒ every ABI ≤ 31 result reproduces bit-identically.
	imu_specific_force: bool,
	// Linear rotor drag coefficient k_d (1/s): body-frame horizontal force
	// −k_d·m·v_body_xy (the blade-flapping / induced-drag term that gives a real
	// quad's accelerometer its small velocity signal). Acts on TRANSLATION only,
	// so the one-way coupling (attitude never depends on p, v) holds. 0 = off.
	rotor_drag: f32,
	// The specific force (m/s², body frame) produced by the LAST step's thrust +
	// drag — what the accelerometer reads at the next read_imu. Hover (0, 0, g)
	// before the first step of an episode.
	spec_force_body: [f32; 3],

	// --- W2 disturbances (None = bit-identical clean sim; the hot loops
	//     branch on the Option BEFORE touching torque/IMU floats). ---
	dist: Option<Disturbance>,
	// D2 OU gust torque state (N·m, body frame). Zeroed at reset().
	gust: [f32; 3],
	// D4 gyro bias-walk state (rad/s). Zeroed at reset().
	gyro_bias: [f32; 3],
	// Physical-step counter driving the counter-based noise RNG. Incremented
	// once per step(); read_imu() at step t and the post-step updates of step t
	// both draw with step_idx = t. Zeroed at reset().
	step_idx: u64,
	// --- W2.4 D5/D6/D7 observation + dynamics state (all inert when the
	//     matching Disturbance fields are 0 — bit-identical legacy paths). ---
	// D5 freeze: frozen while step_idx < frozen_until_step; imu_cache = the
	// LAST pre-freeze OBSERVED (post-latency) reading. Transitions advance at
	// the top of step() (advance_imu_state); read_imu() stays a pure read.
	frozen_until_step: u64,
	imu_cache: Option<([f32; 3], [f32; 3])>,
	// D6 ring of POST-NOISE readings [gx,gy,gz, ax,ay,az], tagged by the step
	// that produced them (u64::MAX = empty). Pushed at the top of step().
	imu_ring_steps: [u64; IMU_RING_LEN],
	imu_ring: [[f32; 6]; IMU_RING_LEN],
	// D7 per-axis torque scale for THIS episode (1.0 = clean). Derived purely
	// from (dist.seed, dist.torque_scale_jitter) at set_disturbance.
	torque_scale: [f32; 3],

	// --- Overactuated Phase 1 (None = legacy quad, bit-identical path). ---
	// N-rotor geometry consumed by step_n(); step() never reads it. Persists
	// across reset() like `dist`. See docs/OVERACTUATED_RESIDUAL_DESIGN.md.
	geometry: Option<crate::overactuated::RotorGeometry>,
	// Per-rotor thrust multipliers for the geometry path (N-rotor D3 twin of
	// Disturbance.motor_asym, which stays quad-only).
	rotor_asym: Option<Vec<f32>>,
	// CTRL-100 (ABI 75): the position sensor between the translational truth and every
	// controller that reads it (pos_sensor.rs). None ⇒ pos_obs() IS the truth (ABI 74).
	// Armed per episode by the hosts (arm_pos_sensor); its history is episode-scoped.
	pos_sensor: Option<crate::pos_sensor::PosSensor>,
	// CTRL-101 (ABI 78): this episode's REFERENCE (ref_table.rs), row = step_idx. None ⇒ the
	// position-hold task (target = origin), every host on its pre-tracking path. Armed per
	// episode by the hosts AFTER reset (reset() disarms it).
	reference: Option<std::sync::Arc<crate::ref_table::RefTable>>,
	// CTRL-219: this episode's ordinary day (day_plant.rs): the true drone's motors, centre of gravity, drag and battery, and the constant
	// errors on the measured attitude and velocity. None ⇒ every path below is the earlier one. Armed per episode AFTER reset.
	day: Option<crate::day_plant::DayState>,
}

// Overactuated Phase-1 core (plain Rust, String errors): keeps the fallible
// logic out of the PyO3 error machinery so cargo tests can exercise it
// without linking libpython (house pattern — pymethods are thin wrappers).
impl AttitudeSim
{
	pub(crate) fn set_geometry_core(&mut self, rotors: Vec<[f32; 9]>) -> Result<(), String>
	{
		let geo = crate::overactuated::RotorGeometry::from_rows(&rotors)?;
		if self
			.rotor_asym
			.as_ref()
			.is_some_and(|a| a.len() != geo.num_rotors())
		{
			self.rotor_asym = None;
		}
		self.geometry = Some(geo);
		Ok(())
	}

	pub(crate) fn perturb_geometry_core(
		&mut self,
		tilt_err_deg: Vec<f32>,
		pos_err: Vec<[f32; 3]>,
	) -> Result<(), String>
	{
		let Some(geo) = &self.geometry
		else
		{
			return Err("no geometry set".into());
		};
		let tilt_rad: Vec<f32> = tilt_err_deg.iter().map(|d| d.to_radians()).collect();
		self.geometry = Some(geo.perturbed(&tilt_rad, &pos_err));
		Ok(())
	}

	pub(crate) fn set_rotor_asym_core(&mut self, asym: Option<Vec<f32>>) -> Result<(), String>
	{
		if let (Some(a), Some(g)) = (&asym, &self.geometry)
		{
			if a.len() != g.num_rotors()
			{
				return Err(format!(
					"rotor_asym len {} != num_rotors {}",
					a.len(),
					g.num_rotors()
				));
			}
		}
		self.rotor_asym = asym;
		Ok(())
	}

	/// Crate-visible vertical state for the scorers (the #[getter]s are the
	/// Python surface and are private to the pyclass).
	#[inline]
	pub(crate) fn altitude_rs(&self) -> f32
	{
		self.z
	}

	/// The physics timestep (s) of this plant.
	#[inline]
	pub(crate) fn dt_rs(&self) -> f32
	{
		self.dt
	}

	/// The gravity (m/s²) of this plant.
	#[inline]
	pub(crate) fn gravity_rs(&self) -> f32
	{
		self.gravity
	}

	/// CTRL-110: the TRUE body-frame angular rate (rad/s) — the PPO reward's yaw-rate term.
	#[inline]
	pub(crate) fn omega_rs(&self) -> [f32; 3]
	{
		self.omega
	}
	/// STAGE 2: world-frame horizontal position (m) and velocity (m/s).
	pub(crate) fn position_xy_rs(&self) -> [f32; 2]
	{
		[self.x, self.y]
	}
	pub(crate) fn velocity_xy_rs(&self) -> [f32; 2]
	{
		[self.vx, self.vy]
	}
	#[inline]
	pub(crate) fn vertical_velocity_rs(&self) -> f32
	{
		self.vz
	}

	/// The plant's linear rotor-drag constant k_d (1/s; 0 = off).
	pub(crate) fn rotor_drag_rs(&self) -> f32
	{
		self.rotor_drag
	}

	/// CTRL-100: the translational truth [x, y, z, vx, vy, vz].
	pub(crate) fn pos_truth(&self) -> crate::pos_sensor::PosState
	{
		[self.x, self.y, self.z, self.vx, self.vy, self.vz]
	}

	/// CTRL-100: what a controller MEASURES of [x, y, z, vx, vy, vz] at this step (pure;
	/// the truth, bit for bit, when no sensor is armed).
	pub(crate) fn pos_obs(&self) -> crate::pos_sensor::PosState
	{
		let mut m = match self.pos_sensor.as_ref()
		{
			None => self.pos_truth(),
			Some(p) => p.observe(self.step_idx, self.pos_truth()),
		};
		if let Some(d) = self.day.as_ref()
		{
			for a in 0..3
			{
				m[3 + a] += d.plant.velocity[a];
			}
		}
		m
	}

	/// CTRL-219: this episode's ordinary day (ordinary_day.rs). Call after reset.
	pub(crate) fn arm_day(&mut self, plant: crate::day_plant::DayPlant)
	{
		self.day = Some(plant.start());
	}

	/// CTRL-219: the attitude a controller is told when the true one is `q`: `q` itself without an ordinary day.
	pub(crate) fn measured_attitude(&self, q: [f32; 4]) -> [f32; 4]
	{
		self.day.as_ref().map_or(q, |d| d.plant.measured_attitude(q))
	}

	/// CTRL-100: arm (Some) or disarm (None) this episode's position sensor, keyed on the
	/// episode seed. Call after reset; the history starts empty either way.
	pub(crate) fn arm_pos_sensor(&mut self, spec: Option<crate::pos_sensor::PosSensorSpec>, ep_seed: u64)
	{
		self.pos_sensor = spec.map(|s| crate::pos_sensor::PosSensor::new(s, ep_seed));
	}

	/// CTRL-101 (ABI 78): arm (Some) or disarm (None) this episode's reference. Call after
	/// reset (reset disarms); the row read at a step is the step counter's.
	/// CTRL-170 route 1: re-key the PER-STEP disturbance noise (gusts, IMU noise, dropout draws) from
	/// this step on — a second, independent future from the same state. The episode's drawn plant
	/// (motor asymmetry, torque scale) and every state variable stay. No-op without a disturbance.
	pub(crate) fn reseed_step_noise(&mut self, seed: u64)
	{
		if let Some(d) = self.dist.as_mut()
		{
			d.seed = seed;
		}
	}

	pub(crate) fn arm_reference(&mut self, r: Option<std::sync::Arc<crate::ref_table::RefTable>>)
	{
		self.reference = r;
	}

	/// CTRL-101: (this episode's reference, the current row = physical steps taken), or None
	/// on the position-hold task. Pre-step it is the start-of-step row k; after step() it is
	/// row k + 1 — the post-step metric reference.
	#[inline]
	pub(crate) fn reference(&self) -> Option<(&crate::ref_table::RefTable, usize)>
	{
		self.reference.as_deref().map(|r| (r, self.step_idx as usize))
	}

	/// CTRL-101: the horizontal TRUE position relative to the target at the current row —
	/// [x, y] (the hold metric's operand, bit for bit) without a reference, [x − p_ref_x,
	/// y − p_ref_y] with one. Every metric site squares it or takes |·|.
	#[inline]
	pub(crate) fn horiz_offset(&self) -> [f32; 2]
	{
		match self.reference()
		{
			None => [self.x, self.y],
			Some((t, k)) =>
			{
				let p = t.p_ref(k);
				[self.x - p[0], self.y - p[1]]
			}
		}
	}

	/// CTRL-101: the 3-D reference − TRUE position at the current row (z_ref = `target_z`); the
	/// origin target when no reference is armed (−position, the hold metric).
	#[inline]
	pub(crate) fn ref_error_truth(&self, target_z: f32) -> [f32; 3]
	{
		let p = self.reference().map_or([0.0f32; 2], |(t, k)| t.p_ref(k));
		[p[0] - self.x, p[1] - self.y, target_z - self.z]
	}

	fn advance_pos_sensor(&mut self)
	{
		let truth = self.pos_truth();
		let t = self.step_idx;
		if let Some(p) = self.pos_sensor.as_mut()
		{
			p.advance(t, truth);
		}
	}

	/// CTRL-83 D3 (ABI 66): change the translating plant's mass MID-EPISODE (a payload
	/// step) — the mass only: position, velocity and attitude carry on. The payload is a
	/// point mass at the CoM, so the inertia is untouched (payload_step.rs).
	pub(crate) fn set_mass_core(&mut self, mass: f32)
	{
		debug_assert!(self.translation_enabled && mass.is_finite() && mass > 0.0);
		self.mass = mass;
	}

	pub(crate) fn set_translation_core(&mut self, mass: f32) -> Result<(), String>
	{
		if !mass.is_finite() || mass <= 0.0
		{
			return Err(format!(
				"set_translation: mass must be finite and > 0 kg, got {mass}"
			));
		}
		if self.geometry.is_some()
		{
			return Err(
				"set_translation: stage 1 translation is quad-only (ΣT assumes 4 \
				upward rotors); clear_geometry() first — N-rotor thrust axes land with \
				stage 2"
					.into(),
			);
		}
		self.translation_enabled = true;
		self.mass = mass;
		self.z = 0.0;
		self.vz = 0.0;
		self.x = 0.0;
		self.y = 0.0;
		self.vx = 0.0;
		self.vy = 0.0;
		Ok(())
	}

	pub(crate) fn hover_pwm_core(&self) -> Result<f32, String>
	{
		if !self.translation_enabled
		{
			return Err(
				"hover_pwm: translation is not enabled (no mass set) — the hover \
				point is undefined without one"
					.into(),
			);
		}
		Ok((self.mass * self.gravity / (4.0 * self.k_thrust)).sqrt())
	}

	// --- W2.4 D5/D6/D7 helpers (Metal twin: controller_rollout.metal keeps the
	//     SAME per-thread ring/freeze state — no recompute; bit-equal by
	//     construction in the one-read-per-step regime both scorers run). ---

	/// Clean IMU reading of the CURRENT state, under an ordinary day in the measured body frame (CTRL-219).
	fn imu_base(&self) -> ([f32; 3], [f32; 3])
	{
		let (gyro, accel) = self.imu_true();
		(gyro, self.day.as_ref().map_or(accel, |d| d.plant.measured_force(accel)))
	}

	/// The exact legacy read_imu math.
	fn imu_true(&self) -> ([f32; 3], [f32; 3])
	{
		let gyro = self.omega;
		// ABI 32: a free-flying vehicle's accelerometer reads specific force.
		if self.imu_specific_force && self.translation_enabled
		{
			return (gyro, self.spec_force_body);
		}
		// gravity in WORLD frame points DOWN: (0, 0, -g)
		let gravity_world = [0.0, 0.0, -self.gravity];
		// rotate to body frame; specific force = -gravity_body (support force)
		let gravity_body = rotate_world_to_body(self.q, gravity_world);
		(gyro, [-gravity_body[0], -gravity_body[1], -gravity_body[2]])
	}

	/// D4 noisy reading at the current step (pure; the legacy Some-branch of
	/// read_imu, channel usage untouched).
	fn imu_noisy(&self, d: &Disturbance, gyro: [f32; 3], accel: [f32; 3]) -> ([f32; 3], [f32; 3])
	{
		let s32 = dist_seed32(d.seed);
		let t32 = self.step_idx as u32;
		let mut g = gyro;
		let mut a2 = accel;
		for a in 0..3
		{
			g[a] += self.gyro_bias[a];
			if d.gyro_sigma > 0.0
			{
				g[a] += d.gyro_sigma * dist_gauss(s32, t32, a as u32, DIST_CH_GYRO);
			}
			if d.accel_sigma > 0.0
			{
				a2[a] += d.accel_sigma * dist_gauss(s32, t32, a as u32, DIST_CH_ACCEL);
			}
		}
		(g, a2)
	}

	/// D6: the noisy reading from `obs_delay_steps` ago (pure ring lookup; the
	/// pushes happen in step()). Falls back to `now` when the delayed entry is
	/// unavailable (episode start — the Metal twin's ts==t / ts<t clamp).
	fn imu_delayed(&self, d: &Disturbance, now: ([f32; 3], [f32; 3])) -> ([f32; 3], [f32; 3])
	{
		let delay = (d.obs_delay_steps as u64).min(IMU_RING_LEN as u64);
		if delay == 0
		{
			return now;
		}
		let ts = self.step_idx.saturating_sub(delay);
		if ts == self.step_idx
		{
			return now; // step 0: nothing older exists yet
		}
		let slot = (ts % IMU_RING_LEN as u64) as usize;
		if self.imu_ring_steps[slot] != ts
		{
			return now; // host stepped without reading — stale slot, keep current
		}
		let r = self.imu_ring[slot];
		([r[0], r[1], r[2]], [r[3], r[4], r[5]])
	}

	/// D5: freeze status of the CURRENT step (pure — the same counter-hash
	/// start-draw step() commits in advance_imu_state).
	fn imu_frozen_now(&self, d: &Disturbance) -> bool
	{
		if d.dropout_prob <= 0.0
		{
			return false;
		}
		if self.step_idx < self.frozen_until_step
		{
			return true;
		}
		let u = dist_uniform(
			dist_seed32(d.seed),
			self.step_idx as u32,
			0,
			DIST_CH_DROPOUT,
			0,
		);
		u < d.dropout_prob
	}

	/// The OBSERVED IMU at the current step: (existing noise) → latency →
	/// dropout/freeze on the result. Pure; new fields at 0 ⇒ exactly imu_noisy.
	fn imu_observed(&self, d: &Disturbance, gyro: [f32; 3], accel: [f32; 3]) -> ([f32; 3], [f32; 3])
	{
		let noisy = self.imu_noisy(d, gyro, accel);
		let post_lat = self.imu_delayed(d, noisy);
		if self.imu_frozen_now(d)
		{
			if let Some(c) = self.imu_cache
			{
				return c;
			}
		}
		post_lat
	}

	/// D5/D6 state transition for the step being taken. Called at the TOP of
	/// step()/step_n_core, BEFORE physics and BEFORE step_idx increments — the
	/// buffered/cached values are exactly what read_imu() returned this step.
	/// Order matters: the freeze-cache lookup (imu_delayed) runs BEFORE the
	/// ring push so a delay-8 lookup still sees the entry this push overwrites.
	fn advance_imu_state(&mut self, d: &Disturbance)
	{
		let (gyro, accel) = self.imu_base();
		let noisy = self.imu_noisy(d, gyro, accel);
		if d.dropout_prob > 0.0
		{
			let frozen = self.step_idx < self.frozen_until_step;
			if !frozen
			{
				let u = dist_uniform(
					dist_seed32(d.seed),
					self.step_idx as u32,
					0,
					DIST_CH_DROPOUT,
					0,
				);
				if u < d.dropout_prob
				{
					// Freeze covers steps [t, t+len): this step already read the
					// cache (imu_frozen_now saw the same draw).
					self.frozen_until_step = self.step_idx + d.dropout_len_steps as u64;
				}
				else
				{
					// Unfrozen step: cache the OBSERVED (post-latency) reading as
					// the last-pre-freeze value a future freeze will return.
					self.imu_cache = Some(self.imu_delayed(d, noisy));
				}
			}
		}
		if d.obs_delay_steps > 0
		{
			let slot = (self.step_idx % IMU_RING_LEN as u64) as usize;
			self.imu_ring_steps[slot] = self.step_idx;
			self.imu_ring[slot] = [
				noisy.0[0], noisy.0[1], noisy.0[2], noisy.1[0], noisy.1[1], noisy.1[2],
			];
		}
	}

	/// D7: per-axis torque scales from the (per-episode) seed — uniform in
	/// [1-j, 1+j] via channel 6 at step 0. Pure; [1,1,1] when jitter == 0.
	/// Expression order matches the Metal twin: 1.0 - j + 2.0*j*u.
	fn torque_scales_for(seed: u64, jitter: f32) -> [f32; 3]
	{
		if jitter == 0.0
		{
			return [1.0, 1.0, 1.0];
		}
		let s32 = dist_seed32(seed);
		let mut sc = [1.0f32; 3];
		for (a, s) in sc.iter_mut().enumerate()
		{
			let u = dist_uniform(s32, 0, a as u32, DIST_CH_TORQUE_SCALE, 0);
			*s = 1.0 - jitter + 2.0 * jitter * u;
		}
		sc
	}

	/// CTRL-172: the sensor-state HEAD of a physical step — commit the position sensor's held
	/// values / drift and record this step's truth for its delay, then advance the IMU's D5/D6
	/// observation state (freeze transition + ring push). Runs BEFORE physics on the
	/// start-of-step state: read_imu() / pos_obs() at this step saw exactly these values. Zero
	/// fields ⇒ no-op (bit-identical legacy step). step() and the flight-stack shadow
	/// (advance_sensing) share it.
	fn sensing_head(&mut self)
	{
		self.advance_pos_sensor();
		if let Some(d) = self.dist
		{
			if d.obs_delay_steps > 0 || d.dropout_prob > 0.0
			{
				self.advance_imu_state(&d);
			}
		}
	}

	/// CTRL-172: the post-step TAIL of a physical step (once per step, AFTER the gust was used
	/// in this step's torque): D2 OU gust innovation + D4 gyro bias walk, counter-based draws at
	/// step_idx = the step just taken; then the step counter advances. step(), step_n_core and
	/// the flight-stack shadow share it.
	fn noise_tail(&mut self)
	{
		let dt = self.dt;
		if let Some(d) = self.dist
		{
			let s32 = dist_seed32(d.seed);
			let t32 = self.step_idx as u32;
			let sqrt_dt = dt.sqrt();
			for a in 0..3
			{
				if d.gust_sigma > 0.0
				{
					let xi = dist_gauss(s32, t32, a as u32, DIST_CH_GUST);
					self.gust[a] += -self.gust[a] / d.gust_tau_c * dt + d.gust_sigma * sqrt_dt * xi;
				}
				if d.gyro_bias_walk > 0.0
				{
					let xi = dist_gauss(s32, t32, a as u32, DIST_CH_GYRO_BIAS);
					self.gyro_bias[a] += d.gyro_bias_walk * sqrt_dt * xi;
				}
			}
		}
		self.step_idx += 1;
	}

	/// CTRL-172 (FlightStackBatch): the truth an external plant hands the flight stack, in OUR
	/// conventions — [qw, qx, qy, qz (body→world), ωx, ωy, ωz (BODY, rad/s), x, y, z (WORLD, m,
	/// z up), vx, vy, vz (WORLD, m/s), fx, fy, fz (BODY specific force, m/s², +g on z at hover)].
	pub(crate) fn export_truth(&self) -> [f32; TRUTH_LEN]
	{
		let (q, w, f) = (self.q, self.omega, self.spec_force_body);
		[q[0], q[1], q[2], q[3], w[0], w[1], w[2], self.x, self.y, self.z, self.vx, self.vy, self.vz, f[0], f[1], f[2]]
	}

	/// CTRL-172: overwrite the state the sensors read with an external plant's truth (the
	/// export_truth layout, verbatim — no normalisation, so a round trip is bit-exact). The
	/// sensor STATE (step counter, bias walk, ring, freeze, position-sensor history) is left
	/// alone: it advances in advance_sensing exactly as step() advances it.
	pub(crate) fn import_truth(&mut self, s: &[f32])
	{
		debug_assert_eq!(s.len(), TRUTH_LEN);
		self.q = [s[0], s[1], s[2], s[3]];
		self.omega = [s[4], s[5], s[6]];
		self.x = s[7];
		self.y = s[8];
		self.z = s[9];
		self.vx = s[10];
		self.vy = s[11];
		self.vz = s[12];
		self.spec_force_body = [s[13], s[14], s[15]];
	}

	/// CTRL-172: the flight-stack shadow's physical step WITHOUT physics — the sensor head on the
	/// state just imported (the start-of-step state the stack decided on), the clock, and the
	/// noise tail. What step() does around its integrator, in the same order.
	pub(crate) fn advance_sensing(&mut self)
	{
		self.sensing_head();
		self.t += self.dt;
		self.noise_tail();
	}

	/// CTRL-172: the control latency alone (the CTRL-89 command ring), for the flight stack in
	/// front of an external plant: the command issued `cmd_delay_steps` steps ago (0 ⇒ the
	/// command). The clamp and the motor lag are the plant's.
	pub(crate) fn delay_only(&mut self, cmd: [f32; 4]) -> [f32; 4]
	{
		if self.cmd_delay_steps > 0 { self.delay_command(cmd) } else { cmd }
	}

	/// CTRL-172: the BODY disturbance torque the NEXT physical step adds before the torque scale
	/// (D1 τ-bias + D2 OU gust, N·m; zero without disturbances) — step()'s `base + tau_bias + gust`
	/// minus the rotor torque, so a foreign plant flies OUR drawn gust realisation.
	pub(crate) fn disturbance_torque_body(&self) -> [f32; 3]
	{
		self.dist.as_ref().map_or([0.0; 3], |d| std::array::from_fn(|a| d.tau_bias[a] + self.gust[a]))
	}

	/// CTRL-172: this episode's drawn plant, for an external plant to fly the same perturbation
	/// on its own parameters (flight_stack_shared.rs EPISODE_PLANT layout).
	pub(crate) fn episode_plant_row(&self) -> [f64; crate::flight_stack_shared::EPISODE_PLANT_LEN]
	{
		let (asym, ts, gust, bias) = match self.dist.as_ref()
		{
			Some(d) => (d.motor_asym, if d.torque_scale_jitter != 0.0 { self.torque_scale } else { [1.0; 3] }, [d.gust_sigma, d.gust_tau_c], d.tau_bias),
			None => ([1.0; 4], [1.0; 3], [0.0, 0.1], [0.0; 3]),
		};
		let i = self.inertia;
		let n = self.inertia_nominal;
		[
			self.mass as f64,
			(i[0] / n[0]) as f64,
			(i[1] / n[1]) as f64,
			(i[2] / n[2]) as f64,
			self.motor_settling_time_s as f64,
			self.motor_settling_time_down_s as f64,
			self.pwm_min as f64,
			asym[0] as f64,
			asym[1] as f64,
			asym[2] as f64,
			asym[3] as f64,
			self.cmd_delay_steps as f64,
			ts[0] as f64,
			ts[1] as f64,
			ts[2] as f64,
			gust[0] as f64,
			gust[1] as f64,
			bias[0] as f64,
			bias[1] as f64,
			bias[2] as f64,
		]
	}

	/// CTRL-175: the call's plant constants (read from the un-armed sim a scorer call built).
	pub(crate) fn call_constants(&self) -> crate::call_constants::CallConstants
	{
		crate::call_constants::CallConstants {
			dt: self.dt,
			arm: self.arm_length,
			k_thrust: self.k_thrust,
			k_drag: self.k_drag,
			inertia: self.inertia_nominal,
			gravity: self.gravity,
			motor_lag_s: self.motor_settling_time_s,
		}
	}

	/// CTRL-175: OUR armed plant as the kernel's XP_HOME record: [mass, Ix, Iy, Iz, k_thrust, k_drag, lag up,
	/// lag down (0 = symmetric), rotor drag].
	pub(crate) fn home_record(&self) -> Vec<f32>
	{
		let i = self.inertia;
		vec![self.mass, i[0], i[1], i[2], self.k_thrust, self.k_drag, self.motor_settling_time_s, self.motor_settling_time_down_s, self.rotor_drag]
	}

	/// CTRL-172: disarm the control latency (the flight stack holds it in front of the plant).
	pub(crate) fn disarm_latency(&mut self)
	{
		self.set_control_latency_core(0);
	}

	/// Zero the D5/D6 observation state (freeze counter, cache, ring).
	fn clear_imu_obs_state(&mut self)
	{
		self.frozen_until_step = 0;
		self.imu_cache = None;
		self.imu_ring_steps = [u64::MAX; IMU_RING_LEN];
		// CTRL-100: the position sensor's history restarts with the step counter (reset /
		// set_disturbance zero it); its per-episode draws persist.
		if let Some(p) = self.pos_sensor.as_mut()
		{
			p.clear();
		}
	}

	pub(crate) fn step_n_core(&mut self, motor_pwm: &[f32]) -> Result<(), String>
	{
		let Some(geo) = &self.geometry
		else
		{
			if motor_pwm.len() != 4
			{
				return Err(format!(
					"no geometry set: expected 4 PWMs, got {}",
					motor_pwm.len()
				));
			}
			self.step([motor_pwm[0], motor_pwm[1], motor_pwm[2], motor_pwm[3]]);
			return Ok(());
		};
		if motor_pwm.len() != geo.num_rotors()
		{
			return Err(format!(
				"expected {} PWMs, got {}",
				geo.num_rotors(),
				motor_pwm.len()
			));
		}
		if self.translation_enabled
		{
			return Err(
				"stage 1 translation is quad-only (ΣT assumes 4 upward rotors); \
				clear_translation() before stepping an N-rotor geometry — stage 2 \
				generalizes the thrust axes"
					.into(),
			);
		}
		// W2.4 D5/D6: advance the observation-channel state (freeze transition +
		// ring push) BEFORE physics — lockstep copy of step()'s head. Zero
		// fields ⇒ no-op (bit-identical legacy step_n).
		if let Some(d) = self.dist
		{
			if d.obs_delay_steps > 0 || d.dropout_prob > 0.0
			{
				self.advance_imu_state(&d);
			}
		}
		let geo = self.geometry.as_ref().expect("checked above");
		// Torque: generic geometry model (pwm clamped inside), then the same
		// disturbance composition as step() (D3-twin rotor_asym is folded
		// into the thrust model; D1 bias + D2 gust add on top; D7 episode
		// torque scale multiplies the TOTAL — guarded, 0 ⇒ no multiply).
		let base = geo.body_torque_asym(motor_pwm, self.rotor_asym.as_deref());
		let torque = match self.dist
		{
			None => base,
			Some(d) =>
			{
				let mut tq = [
					base[0] + d.tau_bias[0] + self.gust[0],
					base[1] + d.tau_bias[1] + self.gust[1],
					base[2] + d.tau_bias[2] + self.gust[2],
				];
				if d.torque_scale_jitter != 0.0
				{
					tq[0] *= self.torque_scale[0];
					tq[1] *= self.torque_scale[1];
					tq[2] *= self.torque_scale[2];
				}
				tq
			}
		};
		let dt = self.dt;

		// RK4 on state y = (omega: 3, q: 4) — lockstep copy of step()'s body;
		// any integrator change must be applied to both.
		let (k1o, k1q) = self.derivatives(self.omega, self.q, torque);
		let omega2 = vec_add3(self.omega, vec_scale3(k1o, dt * 0.5));
		let q2 = q_add(self.q, q_scale(k1q, dt * 0.5));
		let (k2o, k2q) = self.derivatives(omega2, q2, torque);
		let omega3 = vec_add3(self.omega, vec_scale3(k2o, dt * 0.5));
		let q3 = q_add(self.q, q_scale(k2q, dt * 0.5));
		let (k3o, k3q) = self.derivatives(omega3, q3, torque);
		let omega4 = vec_add3(self.omega, vec_scale3(k3o, dt));
		let q4 = q_add(self.q, q_scale(k3q, dt));
		let (k4o, k4q) = self.derivatives(omega4, q4, torque);
		let omega_delta = vec_scale3(
			vec_add3(
				vec_add3(k1o, vec_scale3(k2o, 2.0)),
				vec_add3(vec_scale3(k3o, 2.0), k4o),
			),
			dt / 6.0,
		);
		let q_delta = q_scale(
			q_add(q_add(k1q, q_scale(k2q, 2.0)), q_add(q_scale(k3q, 2.0), k4q)),
			dt / 6.0,
		);
		self.omega = vec_add3(self.omega, omega_delta);
		self.q = q_normalize(q_add(self.q, q_delta));
		self.t += dt;

		// W2 post-step updates — step()'s tail (one function since CTRL-172).
		self.noise_tail();
		Ok(())
	}
}

#[pymethods]
impl AttitudeSim
{
	#[new]
	#[pyo3(signature = (
		dt = 0.001,
		arm_length = 0.075,
		k_thrust = 2.4,
		k_drag = 0.05,
		inertia = [0.0023, 0.0023, 0.0046],
		gravity = 9.81,
	))]
	pub fn new(
		dt: f32,
		arm_length: f32,
		k_thrust: f32,
		k_drag: f32,
		inertia: [f32; 3],
		gravity: f32,
	) -> Self
	{
		Self {
			q: [1.0, 0.0, 0.0, 0.0],
			omega: [0.0, 0.0, 0.0],
			t: 0.0,
			dt,
			// Motor lag OFF by default ⇒ every pre-12/08 result reproduces bit-identically.
			motor_settling_time_s: 0.0,
			motor_settling_time_down_s: 0.0,
			pwm_min: 0.0,
			motor_filt: [0.0; 8],
			motor_filt_init: false,
			arm_length,
			k_thrust,
			k_drag,
			inertia,
			gravity,
			inertia_nominal: inertia,
			cmd_delay_steps: 0,
			cmd_ring: [[0.0; 4]; crate::plant_jitter::MAX_LATENCY_STEPS as usize],
			cmd_ring_pos: 0,
			cmd_ring_init: false,
			// Translation OFF by default ⇒ every pre-13/08 result reproduces bit-identically.
			translation_enabled: false,
			mass: 0.0,
			z: 0.0,
			vz: 0.0,
			x: 0.0,
			y: 0.0,
			vx: 0.0,
			vy: 0.0,
			imu_specific_force: false,
			rotor_drag: 0.0,
			spec_force_body: [0.0, 0.0, gravity],
			dist: None,
			gust: [0.0, 0.0, 0.0],
			gyro_bias: [0.0, 0.0, 0.0],
			step_idx: 0,
			frozen_until_step: 0,
			imu_cache: None,
			imu_ring_steps: [u64::MAX; IMU_RING_LEN],
			imu_ring: [[0.0; 6]; IMU_RING_LEN],
			torque_scale: [1.0, 1.0, 1.0],
			geometry: None,
			rotor_asym: None,
			pos_sensor: None,
			reference: None,
			day: None,
		}
	}

	/// Reset the simulator. Optional initial quaternion (defaults to identity)
	/// and initial angular velocity (defaults to zero). Disturbance PARAMS
	/// (dist) persist across reset; the disturbance STATE (gust, gyro bias,
	/// step counter) is zeroed so every episode starts clean-and-reproducible.
	#[pyo3(signature = (q = None, omega = None))]
	pub fn reset(&mut self, q: Option<[f32; 4]>, omega: Option<[f32; 3]>)
	{
		self.q = q_normalize(q.unwrap_or([1.0, 0.0, 0.0, 0.0]));
		self.omega = omega.unwrap_or([0.0, 0.0, 0.0]);
		self.t = 0.0;
		self.gust = [0.0, 0.0, 0.0];
		self.gyro_bias = [0.0, 0.0, 0.0];
		self.step_idx = 0;
		// CTRL-101: the reference is episode-scoped; the host re-arms it after reset.
		self.reference = None;
		self.day = None; // CTRL-219: episode-scoped like the reference
		// Motor-lag filter is episode-scoped: re-seeded on the first step of the
		// next episode (see apply_motor_lag), so no cross-episode carry.
		self.motor_filt = [0.0; 8];
		self.motor_filt_init = false;
		// CTRL-89: the latency ring is episode-scoped like the lag filter (re-seeded with
		// the next episode's first command); the delay itself persists.
		self.cmd_ring_pos = 0;
		self.cmd_ring_init = false;
		// Vertical state is episode-scoped like q/omega; ICs via set_vertical_state().
		// mass persists (a plant parameter, like inertia).
		self.z = 0.0;
		self.vz = 0.0;
		self.x = 0.0;
		self.y = 0.0;
		self.vx = 0.0;
		self.vy = 0.0;
		self.spec_force_body = [0.0, 0.0, self.gravity];
		// D5/D6 state is episode-scoped like gust/bias; torque_scale persists
		// (a pure function of the persisting dist params — same seed, same scale).
		self.clear_imu_obs_state();
	}

	/// Set the motor-lag 2% SETTLING TIME T (seconds). 0.0 = off (default, and
	/// bit-identical to every result flown before 12/08/2026).
	///
	/// This is Molchanov's T, NOT the time constant: τ = T/4. Their nominal is
	/// T = 0.15 s (τ = 0.0375 s), randomized U(0.1, 0.2). Passing 0.15 here is
	/// therefore CORRECT and gives a 37.5 ms time constant — passing 0.0375
	/// would model an actuator 4× faster than the paper's. See S8/S8b.
	pub fn set_motor_lag(&mut self, settling_time_s: f32)
	{
		self.motor_settling_time_s = settling_time_s.max(0.0);
		self.motor_filt = [0.0; 8];
		self.motor_filt_init = false;
	}

	/// The lag currently configured (s, 2% settling time). 0.0 = off.
	pub fn motor_lag(&self) -> f32
	{
		self.motor_settling_time_s
	}

	/// ABI 32: the accelerometer reads specific force (thrust + drag over mass,
	/// body frame) while translation is on — what a real free-flying IMU reads.
	/// false = the legacy ideal inclinometer −g_body (ABI ≤ 31, bit-identical).
	pub fn set_imu_specific_force(&mut self, on: bool)
	{
		self.imu_specific_force = on;
	}

	/// ABI 32: linear rotor drag k_d (1/s) on the horizontal body-frame velocity
	/// (translation only; no torque). 0.0 = off (bit-identical dynamics).
	pub fn set_rotor_drag(&mut self, k_d: f32) -> PyResult<()>
	{
		if !k_d.is_finite() || k_d < 0.0
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"set_rotor_drag: k_d must be finite and >= 0 (1/s), got {k_d}"
			)));
		}
		self.set_rotor_drag_core(k_d);
		Ok(())
	}

	/// STAGE 1 (scope C): enable vertical translation with the given vehicle
	/// mass (kg). Mass is a PLANT parameter — randomize it across episodes,
	/// never expose it as a feature. Zeroes (z, vz). Refused while an N-rotor
	/// geometry is set: stage 1's ΣT model is quad-only (stage 2 generalizes).
	pub fn set_translation(&mut self, mass: f32) -> PyResult<()>
	{
		self
			.set_translation_core(mass)
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Back to the attitude-only sim (bit-identical legacy path).
	pub fn clear_translation(&mut self)
	{
		self.translation_enabled = false;
		self.mass = 0.0;
		self.z = 0.0;
		self.vz = 0.0;
		self.x = 0.0;
		self.y = 0.0;
		self.vx = 0.0;
		self.vy = 0.0;
	}

	/// Whether vertical translation is being integrated.
	pub fn translation_enabled(&self) -> bool
	{
		self.translation_enabled
	}

	/// Per-motor hover PWM for the CURRENT plant: solves 4·k_thrust·pwm² = m·g.
	/// The derivable constant that replaces the magic 0.5 (scope C spec, stage 1).
	pub fn hover_pwm(&self) -> PyResult<f32>
	{
		self
			.hover_pwm_core()
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Per-episode vertical initial conditions. Call AFTER reset() — reset()
	/// zeroes (z, vz), keeping its signature (and every existing caller) intact.
	#[pyo3(signature = (z = 0.0, vz = 0.0))]
	pub fn set_vertical_state(&mut self, z: f32, vz: f32)
	{
		self.z = z;
		self.vz = vz;
	}

	/// STAGE 2 twin of set_vertical_state: the episode's horizontal initial
	/// condition. Defaults keep the origin, so existing callers are unaffected.
	#[pyo3(signature = (x = 0.0, y = 0.0, vx = 0.0, vy = 0.0))]
	pub fn set_horizontal_state(&mut self, x: f32, y: f32, vx: f32, vy: f32)
	{
		self.x = x;
		self.y = y;
		self.vx = vx;
		self.vy = vy;
	}

	/// STAGE 2: world-frame horizontal position (m), as a Python-visible pair.
	pub fn position_xy(&self) -> (f32, f32)
	{
		(self.x, self.y)
	}
	/// STAGE 2: world-frame horizontal velocity (m/s).
	pub fn velocity_xy(&self) -> (f32, f32)
	{
		(self.vx, self.vy)
	}

	/// Enable W2 disturbances (D1 τ-bias, D2 OU gusts, D3 motor asymmetry,
	/// D4 sensor noise). Explicit typed params — see `Disturbance` for units.
	/// Resets the disturbance state (gust/bias/step counter) so the noise
	/// stream restarts from (seed, step 0). `seed` should be a PER-EPISODE
	/// seed (hosts derive it via `disturbance_episode_seed` or the episode rng).
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (
		tau_bias = [0.0, 0.0, 0.0],
		gust_sigma = 0.0,
		gust_tau_c = 0.1,
		motor_asym = [1.0, 1.0, 1.0, 1.0],
		gyro_sigma = 0.0,
		gyro_bias_walk = 0.0,
		accel_sigma = 0.0,
		seed = 0,
		dropout_prob = 0.0,
		dropout_len_steps = 0,
		obs_delay_steps = 0,
		torque_scale_jitter = 0.0,
	))]
	pub fn set_disturbance(
		&mut self,
		tau_bias: [f32; 3],
		gust_sigma: f32,
		gust_tau_c: f32,
		motor_asym: [f32; 4],
		gyro_sigma: f32,
		gyro_bias_walk: f32,
		accel_sigma: f32,
		seed: u64,
		dropout_prob: f32,
		dropout_len_steps: u32,
		obs_delay_steps: u32,
		torque_scale_jitter: f32,
	)
	{
		self.dist = Some(Disturbance {
			tau_bias,
			gust_sigma,
			gust_tau_c,
			motor_asym,
			gyro_sigma,
			gyro_bias_walk,
			accel_sigma,
			dropout_prob,
			dropout_len_steps,
			obs_delay_steps,
			torque_scale_jitter,
			seed,
		});
		self.gust = [0.0, 0.0, 0.0];
		self.gyro_bias = [0.0, 0.0, 0.0];
		self.step_idx = 0;
		self.clear_imu_obs_state();
		// D7: draw this episode's torque scales from the (per-episode) seed.
		self.torque_scale = Self::torque_scales_for(seed, torque_scale_jitter);
	}

	/// Disable disturbances — back to the bit-identical clean sim.
	pub fn clear_disturbance(&mut self)
	{
		self.dist = None;
		self.gust = [0.0, 0.0, 0.0];
		self.gyro_bias = [0.0, 0.0, 0.0];
		self.step_idx = 0;
		self.clear_imu_obs_state();
		self.torque_scale = [1.0, 1.0, 1.0];
	}

	/// Advance one timestep under the given 4-motor PWM (each clipped to [0, 1]).
	/// Uses RK4 integration of Euler's rotational equation + quaternion update.
	pub fn step(&mut self, motor_pwm: [f32; 4])
	{
		let pwm = self.actuate(motor_pwm);
		// CTRL-172: the sensor-state head (position sensor + IMU ring/freeze), before physics.
		self.sensing_head();
		// W2 GUARD: None ⇒ the exact legacy torque path (no extra float ops).
		// Some ⇒ D3 per-motor thrust asymmetry + D1 constant bias + D2 OU gust,
		// all held constant over the RK4 step (same convention as motor torque);
		// D7 episode torque scale multiplies the TOTAL (guarded, 0 ⇒ no multiply).
		let torque = match self.dist
		{
			None => match self.day.as_ref()
			{
				None => self.body_torque(pwm),
				Some(_) => self.day_torque(pwm, [1.0; 4]),
			},
			Some(d) =>
			{
				let base = if self.day.is_some() { self.day_torque(pwm, d.motor_asym) } else { self.body_torque_asym(pwm, d.motor_asym) };
				let mut tq = [
					base[0] + d.tau_bias[0] + self.gust[0],
					base[1] + d.tau_bias[1] + self.gust[1],
					base[2] + d.tau_bias[2] + self.gust[2],
				];
				if d.torque_scale_jitter != 0.0
				{
					tq[0] *= self.torque_scale[0];
					tq[1] *= self.torque_scale[1];
					tq[2] *= self.torque_scale[2];
				}
				tq
			}
		};
		// STAGE 1 translation (guarded; disabled ⇒ bit-identical legacy step).
		// One-way coupling: reads (pwm, q) at the SAME start-of-step snapshot
		// the torque uses, writes only (z, vz) — the attitude RK4 below never
		// sees it.
		if self.translation_enabled
		{
			self.step_translation(pwm);
		}
		let dt = self.dt;

		// RK4 on state y = (omega: 3, q: 4). torque is held constant over the step.
		let (k1o, k1q) = self.derivatives(self.omega, self.q, torque);
		let omega2 = vec_add3(self.omega, vec_scale3(k1o, dt * 0.5));
		let q2 = q_add(self.q, q_scale(k1q, dt * 0.5));
		let (k2o, k2q) = self.derivatives(omega2, q2, torque);
		let omega3 = vec_add3(self.omega, vec_scale3(k2o, dt * 0.5));
		let q3 = q_add(self.q, q_scale(k2q, dt * 0.5));
		let (k3o, k3q) = self.derivatives(omega3, q3, torque);
		let omega4 = vec_add3(self.omega, vec_scale3(k3o, dt));
		let q4 = q_add(self.q, q_scale(k3q, dt));
		let (k4o, k4q) = self.derivatives(omega4, q4, torque);

		// y_{n+1} = y_n + (dt/6)(k1 + 2 k2 + 2 k3 + k4)
		let omega_delta = vec_scale3(
			vec_add3(
				vec_add3(k1o, vec_scale3(k2o, 2.0)),
				vec_add3(vec_scale3(k3o, 2.0), k4o),
			),
			dt / 6.0,
		);
		let q_delta = q_scale(
			q_add(q_add(k1q, q_scale(k2q, 2.0)), q_add(q_scale(k3q, 2.0), k4q)),
			dt / 6.0,
		);
		self.omega = vec_add3(self.omega, omega_delta);
		self.q = q_normalize(q_add(self.q, q_delta));
		self.t += dt;

		// W2 post-step state updates (CTRL-172: noise_tail, shared with the flight-stack shadow).
		self.noise_tail();
	}

	/// Set an N-rotor geometry for step_n(). Rows are
	/// [px, py, pz, ax, ay, az, spin, k_thrust, k_drag] (body frame; axis
	/// need not be pre-normalized — it is normalized here). Clears rotor_asym
	/// if its length no longer matches. Persists across reset(), like `dist`.
	pub fn set_geometry(&mut self, rotors: Vec<[f32; 9]>) -> PyResult<()>
	{
		self
			.set_geometry_core(rotors)
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Preset: flat octo-X (8 rotors, alternating spin).
	pub fn set_geometry_octo_x(&mut self, arm: f32, k_thrust: f32, k_drag: f32)
	{
		self.geometry = Some(crate::overactuated::RotorGeometry::octo_x(
			arm, k_thrust, k_drag,
		));
		self.rotor_asym = None;
	}

	/// Preset: canted hex (Voliro-style fixed tilt, `cant_deg` about each arm).
	pub fn set_geometry_canted_hex(&mut self, arm: f32, k_thrust: f32, k_drag: f32, cant_deg: f32)
	{
		self.geometry = Some(crate::overactuated::RotorGeometry::canted_hex(
			arm, k_thrust, k_drag, cant_deg,
		));
		self.rotor_asym = None;
	}

	/// Preset: the legacy '+' quad as a geometry (for parity tests; the
	/// production quad path stays step() with geometry=None).
	pub fn set_geometry_quad_plus(&mut self, arm: f32, k_thrust: f32, k_drag: f32)
	{
		self.geometry = Some(crate::overactuated::RotorGeometry::quad_plus(
			arm, k_thrust, k_drag,
		));
		self.rotor_asym = None;
	}

	/// Perturb the CURRENT geometry in place: per-rotor tilt error (deg,
	/// about each arm direction) + position error (m). This is the
	/// true-vehicle-vs-nominal-allocator mismatch the residual must learn.
	#[pyo3(signature = (tilt_err_deg = vec![], pos_err = vec![]))]
	pub fn perturb_geometry(&mut self, tilt_err_deg: Vec<f32>, pos_err: Vec<[f32; 3]>)
		-> PyResult<()>
	{
		self
			.perturb_geometry_core(tilt_err_deg, pos_err)
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Export the CURRENT geometry as 9-float rows
	/// [px,py,pz, ax,ay,az, spin, k_thrust, k_drag] — the set_geometry /
	/// score_controllers_* row contract. Lets Python build the presets +
	/// perturbations HERE (single implementation) and hand the resulting
	/// table to GeometryConfig / the scorers. None ⇒ no geometry set.
	pub fn geometry_rows(&self) -> Option<Vec<[f32; 9]>>
	{
		self.geometry.as_ref().map(|g| {
			g.rotors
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
		})
	}

	/// Back to the legacy quad-only sim (step_n then requires 4 PWMs).
	pub fn clear_geometry(&mut self)
	{
		self.geometry = None;
		self.rotor_asym = None;
	}

	/// Per-rotor thrust multipliers for the geometry path (N-rotor D3 twin).
	/// None resets to clean motors.
	#[pyo3(signature = (asym = None))]
	pub fn set_rotor_asym(&mut self, asym: Option<Vec<f32>>) -> PyResult<()>
	{
		self
			.set_rotor_asym_core(asym)
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Rotor count of the active geometry (4 when running the legacy quad).
	pub fn num_rotors(&self) -> usize
	{
		self.geometry.as_ref().map_or(4, |g| g.num_rotors())
	}

	/// N-rotor twin of step(). With geometry=None it REQUIRES 4 PWMs and
	/// delegates to the legacy (bit-identical) quad path. With a geometry it
	/// computes torque via the generic r x F + spin-drag model (per-rotor
	/// asym + shared D1 bias/D2 gust), then runs the SAME RK4 + post-step
	/// noise updates as step() — kept in lockstep with step()'s body; any
	/// integrator change must be applied to both.
	pub fn step_n(&mut self, motor_pwm: Vec<f32>) -> PyResult<()>
	{
		self
			.step_n_core(&motor_pwm)
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	/// Read the simulated IMU: (gyro_xyz, accel_xyz) in body frame.
	///   gyro  = body-frame angular velocity (rad/s)
	///   accel = body-frame specific force (m/s²) — the negative of gravity
	///           rotated into body frame. At rest with q=identity, this reads
	///           (0, 0, +g) (the support force pushing UP through the IMU).
	pub fn read_imu(&self) -> ([f32; 3], [f32; 3])
	{
		let (gyro, accel) = self.imu_base();
		// W2 D4: gyro bias + white noise; accel white noise (imu_noisy — the
		// legacy channels, untouched). W2.4 then applies D6 latency and D5
		// dropout/freeze on the RESULT (imu_observed); both are exactly-off at
		// their zero defaults. Still a pure function of (seed, step_idx, state)
		// → idempotent (a second read_imu at the same step returns the same
		// values); the bias walk / freeze / ring transitions advance in step().
		// None ⇒ the exact legacy return (no extra float ops).
		match self.dist
		{
			None => (gyro, accel),
			Some(d) => self.imu_observed(&d, gyro, accel),
		}
	}

	/// Geodesic angle (rad) between current attitude and target attitude.
	/// Target defaults to identity (level). The standard geodesic metric on SO(3), accurate down to
	/// zero (axis_split::angle_rel, CTRL-176).
	#[pyo3(signature = (target = None))]
	pub fn attitude_error(&self, target: Option<[f32; 4]>) -> f32
	{
		let t = q_normalize(target.unwrap_or([1.0, 0.0, 0.0, 0.0]));
		crate::axis_split::angle_rel(t, self.q)
	}

	/// True if the simulator state has diverged (omega above safety threshold
	/// or NaN in state).
	pub fn is_unstable(&self) -> bool
	{
		for v in self.omega.iter()
		{
			if !v.is_finite() || v.abs() > 50.0
			{
				return true;
			}
		}
		for v in self.q.iter()
		{
			if !v.is_finite()
			{
				return true;
			}
		}
		// Guarded: with translation disabled z/vz stay 0.0 and this is one
		// branch — the legacy answer is unchanged.
		if self.translation_enabled
			&& (!self.z.is_finite()
				|| !self.vz.is_finite()
				|| !self.x.is_finite()
				|| !self.vx.is_finite()
				|| !self.y.is_finite()
				|| !self.vy.is_finite())
		{
			return true;
		}
		false
	}

	#[getter]
	fn time(&self) -> f32
	{
		self.t
	}

	#[getter]
	pub fn quaternion(&self) -> [f32; 4]
	{
		self.q
	}

	#[getter]
	fn angular_velocity(&self) -> [f32; 3]
	{
		self.omega
	}

	/// World-frame altitude (m, +up, 0 = episode reference). Stays 0.0 while
	/// translation is disabled.
	#[getter]
	fn altitude(&self) -> f32
	{
		self.z
	}

	/// Vertical velocity (m/s, +up). Stays 0.0 while translation is disabled.
	#[getter]
	fn vertical_velocity(&self) -> f32
	{
		self.vz
	}

	/// Vehicle mass (kg). 0.0 while translation is disabled.
	#[getter]
	pub(crate) fn vehicle_mass(&self) -> f32
	{
		self.mass
	}
}

// =============================================================================
// WnnController GPU export (crate-visible; consumed by metal_controller.rs).
// =============================================================================

impl WnnController
{
	/// Width of the output layer's input vector — the SINGLE definition shared by
	/// forward(), bptt_train_window(), split_record() and split_retrain_output().
	/// ARM D points the output layer at the whole K-frame window (sn=0 is enforced
	/// at construction, so there is no state tail); legacy is [frame | state bits].
	/// Trainers that sized this as frame-only while arm-D connections spanned the
	/// window indexed past the end of input_bits — a panic, not a wrong answer.
	fn output_input_len(&self) -> usize
	{
		let frame_bits = self.num_features * self.bits_per_feature;
		if self.output_full_window
		{
			self.input_window_k * frame_bits
		}
		else
		{
			frame_bits + self.state_neurons
		}
	}

	/// The output layer's input for ONE decision step, in the layout
	/// `output_input_len()` describes. `state_layer_input` is the assembled
	/// state-layer vector (K frames then state bits); `frame` is the current
	/// frame; `new_state` is this step's state cells (empty when sn=0).
	fn build_output_input(
		&self,
		state_layer_input: &[bool],
		frame: &[bool],
		new_state: &[u8],
	) -> Vec<bool>
	{
		let frame_bits = self.num_features * self.bits_per_feature;
		if self.output_full_window
		{
			return state_layer_input[0..self.input_window_k * frame_bits].to_vec();
		}
		let mut oi = vec![false; frame_bits + self.state_neurons];
		// forward() may call this before any frame exists; a short slice leaves the
		// frame section zero, exactly as the old inline `if let Some(..)` guard did.
		if frame.len() == frame_bits
		{
			oi[0..frame_bits].copy_from_slice(frame);
		}
		for (n, &v) in new_state.iter().enumerate()
		{
			oi[frame_bits + n] = CellMode::of(self.memory_mode).fire_bit(v);
		}
		oi
	}

	/// TARGET-LEVELS setter (16/08/2026). 0 or >= levels resets to legacy;
	/// under ANTAGONIST T must be even (E/I halves). Divisibility is NOT
	/// required — the map is proportional (see bank_decode::map_target_level),
	/// because the NEURONS stage mutates per-genome output counts freely and a
	/// divisibility gate would kill mid-search offspring. Training-side only.
	pub(crate) fn set_target_levels_core(&mut self, t: usize) -> Result<(), String>
	{
		if t == 0 || t >= self.levels_per_motor
		{
			self.target_levels = self.levels_per_motor;
			return Ok(());
		}
		if self.output_decode == ram_core::bank_decode::DECODE_ANTAGONIST && t % 2 != 0
		{
			return Err(format!(
				"target_levels {t} must be even under ANTAGONIST (E/I halves)"
			));
		}
		if t < 2
		{
			return Err("target_levels must be >= 2 (one threshold cannot encode direction)".to_string());
		}
		self.target_levels = t;
		Ok(())
	}

	/// GPU twin reads this into Params.target_levels.
	pub(crate) fn target_levels_pub(&self) -> usize
	{
		self.target_levels
	}

	/// The ONE training-target entry point: every trainer's per-neuron target
	/// goes through here so target-levels redundancy cannot desynchronize a
	/// call site (the arm-D lesson: four inlined copies, one taught).
	#[inline]
	fn otb(&self, d_target: f32, level_idx: usize) -> bool
	{
		let (v, l) = ram_core::bank_decode::map_target_level(
			level_idx,
			self.levels_per_motor,
			self.target_levels,
			self.output_decode,
		);
		output_target_bit(d_target, v, l, self.output_decode)
	}

	/// Export this controller's connectivity + trained memory for the GPU
	/// rollout kernel. Connections are flat i64; memories export to sorted
	/// (key,value) arrays for in-kernel binary search (untrained → EMPTY=2).
	pub(crate) fn gpu_export(
		&self,
	) -> (
		&[i64],
		&[i64],
		ram_core::sparse_memory::SparseGpuExport,
		ram_core::sparse_memory::SparseGpuExport,
	)
	{
		(
			&self.state_connections,
			&self.output_connections,
			self.state_memory.export_for_gpu(),
			self.output_memory.export_for_gpu(),
		)
	}

	/// Shape dims the kernel needs (uniform across a population).
	pub(crate) fn gpu_dims(&self) -> (usize, usize, usize, usize, usize, usize, usize)
	{
		// (num_motors, levels, n_state, sbpn, obpn, bpf, window)
		(
			self.num_motors,
			self.levels_per_motor,
			self.state_neurons,
			self.state_bits_per_neuron,
			self.output_bits_per_neuron,
			self.bits_per_feature,
			self.input_window_k,
		)
	}

	pub(crate) fn thresholds_ref(&self) -> &[f32]
	{
		&self.thresholds
	}

	/// TEST-ONLY (ctrl62): overwrite the ladder in place (same length), cells untouched.
	#[cfg(test)]
	pub(crate) fn thresholds_mut_for_test(&mut self) -> &mut [f32]
	{
		&mut self.thresholds
	}

	/// DIAGNOSTIC (imitation_probe, 06/11/2026): per output neuron, the address
	/// the LAST step() read (from the cached output-layer input). Read-only.
	pub(crate) fn diag_output_addresses(&self) -> Vec<u64>
	{
		let num_out = self.num_motors * self.levels_per_motor;
		let b = self.output_bits_per_neuron;
		(0..num_out)
			.map(|n| compute_address_sparse(&self.last_output_layer_input, &self.output_connections[n * b..(n + 1) * b], b))
			.collect()
	}

	/// DIAGNOSTIC (imitation_probe): whether the LAST step() was a DECISION step
	/// (a fresh forward + decode) rather than an action-repeat hold. step()
	/// increments step_counter on both; a decision happens at counter % N == 0.
	pub(crate) fn diag_last_step_was_decision(&self) -> bool
	{
		self.action_repeat <= 1 || self.step_counter.wrapping_sub(1) % self.action_repeat == 0
	}

	/// A cascade's inner rate loop as it stands now (None on the motor path) — the
	/// DAgger rollout snapshots it BEFORE step() so the teacher plans from the loop
	/// that is actually flying (dagger_train::rollout_and_label_inner).
	pub(crate) fn ctbr_rate_stage(&self) -> Option<crate::pid_firmware::RateStageFw>
	{
		self.ctbr.as_ref().map(|c| c.rate_stage_copy())
	}

	/// DIAGNOSTIC (imitation_probe, ctbr): the student's REAL inner rate loop —
	/// [integrator ×3, held axis force ×3]; None on the motor path.
	pub(crate) fn diag_ctbr_inner_state(&self) -> Option<[f64; 6]>
	{
		self.ctbr.as_ref().map(|c| {
			let mut s = [0.0f64; 6];
			for a in 0..3
			{
				let st = c.rate_axis_state(a);
				s[a] = st.integ;
				s[3 + a] = st.held;
			}
			s
		})
	}

	/// DIAGNOSTIC: the raw per-bank decode ∈ [0,1] of the LAST step()'s cells
	/// (deterministic modes) — what the trainer's target is compared against.
	pub(crate) fn diag_raw_decode(&self) -> [f32; 4]
	{
		let mut d = [0.5f32; 4];
		let l = self.levels_per_motor;
		for (m, slot) in d.iter_mut().enumerate().take(self.num_motors.min(4))
		{
			*slot = crate::cell_mode::decode_motor_cells(&self.last_output_cells[m * l..(m + 1) * l], self.memory_mode, self.output_decode);
		}
		d
	}

	/// DIAGNOSTIC (CTRL-154 P5): the command the LAST decision produced, in the label's units —
	/// CTBR: the held setpoint [collective deviation, p, q, r] (the delta accumulator included);
	/// motor path: the setpoint / accumulator `pwm` per motor. Read only.
	pub(crate) fn diag_command(&self) -> [f32; 4]
	{
		match self.ctbr.as_ref()
		{
			Some(c) => c.held().map(|v| v as f32),
			None => std::array::from_fn(|m| self.pwm.get(m).copied().unwrap_or(0.0)),
		}
	}

	/// DIAGNOSTIC: the decode target and per-neuron target bits the live sn=0
	/// trainer derives from a bank-space label (output_target_at's ABSOLUTE
	/// branch — the probe refuses dagger_label_delta).
	pub(crate) fn diag_targets(&self, label: [f32; 4]) -> ([f32; 4], Vec<bool>)
	{
		assert!(!self.dagger_label_delta, "imitation_probe: dagger_label_delta not supported");
		let mut d = [0.5f32; 4];
		let l = self.levels_per_motor;
		let mut bits = Vec::with_capacity(self.num_motors * l);
		for m in 0..self.num_motors.min(4)
		{
			d[m] = self.output_decode_target(m, label[m]);
			for i in 0..l
			{
				bits.push(self.otb(d[m], i));
			}
		}
		(d, bits)
	}

	/// Delta-control mode params the GPU scorer needs so it matches step()'s
	/// delta-mode decode (previously the kernel was absolute-only, scoring
	/// delta controllers in the WRONG mode). Uniform across a population.
	/// ABI 57: the delta_max of output bank `m` — the yaw bank's override when set, else
	/// the shared delta_max (the SAME value, so flag-off arithmetic is unchanged).
	#[inline]
	pub(crate) fn delta_max_bank(&self, m: usize) -> f32
	{
		match (m, self.delta_max_yaw)
		{
			(YAW_BANK, Some(v)) => v,
			_ => self.delta_max,
		}
	}

	/// ABI 57: set the yaw bank's delta_max (None = the shared delta_max). Needs the delta
	/// law and a yaw BANK (CTBR or decouple_outputs; the raw motor path has none).
	pub(crate) fn set_delta_max_yaw(&mut self, v: Option<f32>) -> Result<(), String>
	{
		if let Some(x) = v
		{
			if !(x.is_finite() && x > 0.0)
			{
				return Err(format!("delta_max_yaw must be finite and > 0 (got {x})"));
			}
			if !self.delta_control
			{
				return Err("delta_max_yaw needs delta_control (the delta law)".into());
			}
			if self.ctbr.is_none() && !self.decouple_outputs
			{
				return Err("delta_max_yaw needs a yaw bank: output_mode ctbr or decouple_outputs".into());
			}
		}
		self.delta_max_yaw = v;
		Ok(())
	}

	/// ABI 63 (CTRL-74, --delta-leak-yaw): the output-accumulator leak of bank `m` — the yaw
	/// bank's override when set, else the shared delta_leak (the SAME value, so flag-off
	/// arithmetic is unchanged). Read by leaked_baseline, i.e. by every decode AND by the
	/// DAgger label baseline (label_baselines), so the label and the decoder share one leak.
	#[inline]
	pub(crate) fn delta_leak_bank(&self, m: usize) -> f32
	{
		match (m, self.delta_leak_yaw)
		{
			(YAW_BANK, Some(v)) => v,
			_ => self.delta_leak,
		}
	}

	/// ABI 63: set the yaw bank's output leak (None = the shared delta_leak). Needs the delta
	/// law and a yaw BANK (CTBR or decouple_outputs; the raw motor path has none). (0, 1].
	pub(crate) fn set_delta_leak_yaw(&mut self, v: Option<f32>) -> Result<(), String>
	{
		if let Some(x) = v
		{
			if !(x.is_finite() && x > 0.0 && x <= 1.0)
			{
				return Err(format!("delta_leak_yaw must be finite and in (0, 1] (got {x})"));
			}
			if !self.delta_control
			{
				return Err("delta_leak_yaw needs delta_control (the delta law)".into());
			}
			if self.ctbr.is_none() && !self.decouple_outputs
			{
				return Err("delta_leak_yaw needs a yaw bank: output_mode ctbr or decouple_outputs".into());
			}
		}
		self.delta_leak_yaw = v;
		Ok(())
	}

	/// CTRL-80 (ABI 64): the obs toggles ahead of the lead slot (yaw_lead.rs) — the SAME
	/// struct the constructor builds from its arguments, so the slot the rows were lifted
	/// from is the slot they are put back at.
	fn yaw_channel_layout(&self) -> crate::yaw_lead::YawChannelLayout
	{
		crate::yaw_lead::YawChannelLayout {
			num_motors: self.num_motors,
			tilt_p: self.obs_tilt_p,
			tilt_i: self.obs_tilt_i,
			peraxis_p: self.obs_peraxis_p,
			peraxis_i: self.obs_peraxis_i,
			peraxis_yaw: self.obs_peraxis_yaw,
			pwm: self.obs_pwm,
			yaw_err: self.obs_yaw_err,
			yaw_err_i: self.obs_yaw_err_i,
		}
	}

	/// CTRL-80 (ABI 64, --obs-yaw-lead): add the yaw LEAD input yaw_err − τ·gyro_z
	/// (yaw_lead.rs) as ONE feature directly after the yaw-anchor pair; `rows` = its
	/// bits_per_feature thermometer rows. Refused without obs_yaw_err (the value it leads)
	/// — both operands must already be student inputs.
	pub(crate) fn enable_yaw_lead(&mut self, tau: f32, rows: Vec<f32>) -> Result<(), String>
	{
		if !self.obs_yaw_err
		{
			return Err("obs_yaw_lead needs obs_yaw_err: the lead is built from the proportional yaw input".into());
		}
		if self.yaw_lead.is_some()
		{
			return Err("obs_yaw_lead is already on".into());
		}
		if rows.len() != self.bits_per_feature
		{
			return Err(format!("obs_yaw_lead: need {} thermometer thresholds (1 feature), got {}", self.bits_per_feature, rows.len()));
		}
		let lead = crate::yaw_lead::YawLead::new(tau)?;
		let at = self.yaw_channel_layout().yaw_channel_end() * self.bits_per_feature;
		self.thresholds.splice(at..at, rows);
		self.num_features += 1;
		self.last_feature_vector = vec![0.0f32; self.num_features];
		self.yaw_lead = Some(lead);
		Ok(())
	}

	/// CTRL-80: τ of the lead input for the GPU hosts (None ⇒ off).
	pub(crate) fn yaw_lead_tau(&self) -> Option<f32>
	{
		self.yaw_lead.map(|l| l.tau())
	}

	pub(crate) fn delta_params(&self) -> (bool, f32, f32, f32)
	{
		(
			self.delta_control,
			self.delta_max,
			self.delta_leak,
			self.delta_gamma,
		)
	}

	/// num_features (9 + enabled H2 extras) + obs-feature config the GPU scorer
	/// needs to mirror compute_features. Uniform across a population.
	/// ARM 3 (12/11/2026): set the yaw-integral leak. None keeps integral_leak (the
	/// bit-identical default). Refuses a leak outside (0, 1].
	pub(crate) fn set_yaw_integral_leak(&mut self, leak: Option<f32>) -> Result<(), String>
	{
		let Some(v) = leak else { return Ok(()) };
		if !(v > 0.0 && v <= 1.0)
		{
			return Err(format!("yaw_integral_leak must be in (0, 1]; got {v}"));
		}
		self.yaw_integral_leak = v;
		Ok(())
	}

	/// ARM 3: the yaw-integral leak for the GPU hosts (a separate accessor so the
	/// positionally-destructured obs_params tuple does not move).
	pub(crate) fn yaw_integral_leak_value(&self) -> f32
	{
		self.yaw_integral_leak
	}

	pub(crate) fn obs_params(
		&self,
	) -> (
		usize,
		bool,
		bool,
		bool,
		bool,
		bool,
		f32,
		f32,
		bool,
		bool,
		bool,
		bool,
		f32,
	)
	{
		(
			self.num_features,
			self.obs_tilt_p,
			self.obs_tilt_i,
			self.obs_peraxis_p,
			self.obs_peraxis_i,
			self.obs_pwm,
			self.integral_leak,
			self.integral_scale,
			self.decouple_outputs,
			self.obs_peraxis_yaw,
			self.obs_yaw_err,
			self.obs_yaw_err_i,
			self.dt,
		)
	}

	/// L1: the d̂ observer's plant constants, for the GPU hosts to mirror
	/// compute_features. A SEPARATE accessor rather than a widening of obs_params —
	/// that tuple is positionally destructured at six call sites, and appending to it
	/// would silently shift every one of them.
	/// Returns ([b_roll,b_pitch,b_yaw], l_gain) or None when the feature is off.
	pub(crate) fn dhat_params(&self) -> Option<([f32; 3], f32)>
	{
		self.dhat_b.map(|b| (b, self.dhat_l_gain))
	}

	/// SCOPE C STAGE 1: the vertical-channel toggles, for the GPU hosts to mirror
	/// compute_features' tail. A SEPARATE accessor for the same reason dhat_params
	/// is one — obs_params is positionally destructured at several call sites, so
	/// appending to it would silently shift every one of them.
	/// Returns (obs_collective_cmd, obs_alt_err, obs_vz); all false ⇒ off.
	pub(crate) fn vert_params(&self) -> (bool, bool, bool)
	{
		(self.obs_collective_cmd, self.obs_alt_err, self.obs_vz)
	}

	/// ABI 32: turn on obs_att_estimator (Mahony, kp/ki = the rivals' defaults
	/// unless overridden). Refused when no feature reads the derived attitude —
	/// the flag would be silently inert.
	pub(crate) fn enable_att_estimator(&mut self, kp: f32, ki: f32) -> Result<(), String>
	{
		if !(self.obs_tilt_p || self.obs_tilt_i || self.obs_peraxis_p || self.obs_peraxis_i)
		{
			return Err("obs_att_estimator needs an attitude feature (obs_tilt_p/i or \
			            obs_peraxis_p/i) — no feature reads the estimate otherwise"
				.into());
		}
		self.att_est = Some(crate::att_estimator::AttEstimator::new(self.dt, kp, ki)?);
		Ok(())
	}

	/// CTRL-46 item 3: append the Mahony-bias predictor block (att_bias_pred.rs) — 2
	/// features at the layout's TAIL, `obs_thresholds` their 2·bpf thermometer rows.
	/// Refused unless the student runs the estimator (its quaternion and gains drive
	/// the model) AND already reads the horizontal velocity (`obs_vel_xy`) — the
	/// predictor may use no signal the student is not already given.
	pub(crate) fn enable_att_bias_pred(&mut self, obs_thresholds: Vec<f32>) -> Result<(), String>
	{
		let Some((kp, ki)) = self.att_est.as_ref().map(|e| e.gains())
		else
		{
			return Err("obs_att_bias_pred needs obs_att_estimator: it predicts THAT filter's bias \
			            from its own quaternion and gains"
				.into());
		};
		if !self.obs_vel_xy
		{
			return Err("obs_att_bias_pred needs obs_vel_xy: its only motion input is the horizontal \
			            velocity estimate the student already reads (no new signal)"
				.into());
		}
		if self.att_bias.is_some()
		{
			return Err("obs_att_bias_pred is already on".into());
		}
		let n = crate::att_bias_pred::ABP_FEATURES;
		if obs_thresholds.len() != n * self.bits_per_feature
		{
			return Err(format!(
				"obs_att_bias_pred: need {} thermometer thresholds ({n} features × {} bits), got {}",
				n * self.bits_per_feature,
				self.bits_per_feature,
				obs_thresholds.len()
			));
		}
		self.thresholds.extend_from_slice(&obs_thresholds);
		self.num_features += n;
		self.last_feature_vector = vec![0.0f32; self.num_features];
		self.att_bias = Some(crate::att_bias_pred::AttBiasPredictor::new(kp, ki, self.dt));
		Ok(())
	}

	/// CTRL-101 (ABI 78): append the tracking-reference rows at the layout's VERY tail —
	/// ev (2) when `vel_err`, then ar (2) when `acc_ref` — `thresholds` their thermometer
	/// rows. Refused unless the student already reads e_x/e_y and v_x/v_y (the tracking task
	/// needs the horizontal channel), and, with obs_tilt_ref_err, ar without ev (the law's
	/// tracking branch damps on the velocity error). Must be the LAST layout-changing enable.
	pub(crate) fn enable_track_obs(&mut self, vel_err: bool, acc_ref: bool, thresholds: Vec<f32>) -> Result<(), String>
	{
		let t = crate::track_obs::TrackObs::new(vel_err, acc_ref);
		if !t.any()
		{
			return if thresholds.is_empty() { Ok(()) } else { Err("track obs: thresholds given with both rows off".into()) };
		}
		if !(self.obs_pos_err_xy && self.obs_vel_xy)
		{
			return Err("obs_vel_err_xy / obs_acc_ref_xy need obs_pos_err_xy and obs_vel_xy (the tracking task's horizontal channel)".into());
		}
		if self.tilt_ref_err.is_some() && !vel_err
		{
			return Err("obs_acc_ref_xy with obs_tilt_ref_err needs obs_vel_err_xy: the tracking tilt law damps on v_ref − v".into());
		}
		if thresholds.len() != t.count() * self.bits_per_feature
		{
			return Err(format!(
				"track obs: need {} thermometer thresholds ({} rows × {} bits), got {}",
				t.count() * self.bits_per_feature,
				t.count(),
				self.bits_per_feature,
				thresholds.len()
			));
		}
		self.thresholds.extend_from_slice(&thresholds);
		self.num_features += t.count();
		self.last_feature_vector = vec![0.0f32; self.num_features];
		self.track_obs = t;
		Ok(())
	}

	/// CTRL-101: the tracking rows (the GPU hosts' and Python's view).
	pub(crate) fn track_obs(&self) -> crate::track_obs::TrackObs
	{
		self.track_obs
	}

	/// CTRL-131/132 (ABI 86): append the extra tail rows AFTER the tracking rows — the leaky
	/// position-error integral [e_x_i, e_y_i] (`posi_leak`) and the outer twins (`twins` = source
	/// row indices), `thresholds` their thermometer rows. Refused without the tracking rows: the
	/// Metal kernels count the block into the tracking tail (trk_n, FC_TRACK), so a hold-only
	/// controller would mis-anchor every tail-relative row. That limit is RAISED in
	/// docs/ctrl131_pos_err_xy_i_prereg.md (Rule 6b), not a permanent answer. Must follow
	/// enable_track_obs (the LAST layout-changing enable before it).
	/// CTRL-144 arm B (ABI 88): `thrust_err` adds the fz_err row LAST, measured against the
	/// student's own tilt law (obs_tilt_ref_err) on its velocity-error rows (refused without them).
	pub(crate) fn enable_tail_extra(
		&mut self,
		posi_leak: Option<f32>,
		twins: Vec<u32>,
		thrust_err: bool,
		thresholds: Vec<f32>,
	) -> Result<(), String>
	{
		// CTRL-221: a number below 0 is the plain sum's bound with its sign turned (m·s), not a leak.
		let sum = posi_leak.filter(|&l| l < 0.0);
		let rows = crate::tail_extra::TailExtra::new(posi_leak.filter(|_| sum.is_none()), twins, self.num_features)?;
		let t = self.thrust_err_block(match sum { Some(l) => rows.with_sum(-l, self.dt)?, None => rows }, thrust_err)?;
		if !t.any()
		{
			return if thresholds.is_empty() { Ok(()) } else { Err("tail extra: thresholds given with every row off".into()) };
		}
		self.check_tail_extra_needs(&t)?;
		if thresholds.len() != t.count() * self.bits_per_feature
		{
			return Err(format!("tail extra: need {} thermometer thresholds ({} rows × {} bits), got {}",
				t.count() * self.bits_per_feature, t.count(), self.bits_per_feature, thresholds.len()));
		}
		self.thresholds.extend_from_slice(&thresholds);
		self.num_features += t.count();
		self.last_feature_vector = vec![0.0f32; self.num_features];
		self.tail_extra = t;
		Ok(())
	}

	/// CTRL-144 B: `t` with the fz_err row when asked — the law is the student's tilt law, and the
	/// row reads the tracking law's ev (and ar when the student reads it), so both must be inputs.
	fn thrust_err_block(&self, t: crate::tail_extra::TailExtra, on: bool) -> Result<crate::tail_extra::TailExtra, String>
	{
		if !on
		{
			return Ok(t);
		}
		let Some(law) = self.tilt_ref_err
		else
		{
			return Err("obs_thrust_err needs obs_tilt_ref_err: fz_err is measured against the student's own tilt law \
			            (its ωn, ζ, g)".into());
		};
		if !self.track_obs.vel_err()
		{
			return Err("obs_thrust_err needs obs_vel_err_xy: the tracking law's command a_cmd reads ev".into());
		}
		Ok(t.with_thrust_err(law))
	}

	fn check_tail_extra_needs(&self, t: &crate::tail_extra::TailExtra) -> Result<(), String>
	{
		if !self.track_obs.any()
		{
			return Err("obs_pos_err_xy_i / obs_outer_twins need the tracking rows (obs_vel_err_xy or obs_acc_ref_xy): \
			            the GPU kernels count the block into the tracking tail".into());
		}
		if t.posi().is_some() && !self.obs_pos_err_xy
		{
			return Err("obs_pos_err_xy_i needs obs_pos_err_xy (it integrates e_x / e_y)".into());
		}
		Ok(())
	}

	/// CTRL-131/132: the extra tail rows (the GPU hosts' view).
	pub(crate) fn tail_extra(&self) -> &crate::tail_extra::TailExtra
	{
		&self.tail_extra
	}

	/// CTRL-101: the reference observation the NEXT step() addresses on (ReplayObs.ref_obs).
	pub fn ref_obs(&self) -> [f32; 4]
	{
		self.ref_obs
	}

	/// L1 of block 10 (ABI 51): measure roll_err / pitch_err (and their integrals)
	/// against the position loop's tilt reference, bias-corrected (tilt_ref_err.rs).
	/// The arguments are the position loop's plant and shape (b_xy = gravity). Refused
	/// unless every signal the new value is built from is ALREADY a student input: the
	/// per-axis error inputs it replaces, the bias predictor (so also the estimator and
	/// obs_vel_xy), and the horizontal position error.
	pub(crate) fn enable_tilt_ref_err(&mut self, gravity: f32, omega_n: f32, zeta: f32, max_tilt_rad: f32) -> Result<(), String>
	{
		if !self.obs_peraxis_p
		{
			return Err("obs_tilt_ref_err needs obs_peraxis_p: it redefines the roll_err / pitch_err inputs".into());
		}
		if self.att_bias.is_none()
		{
			return Err("obs_tilt_ref_err needs obs_att_bias_pred: the error is corrected by the predicted 			            Mahony bias (which needs obs_att_estimator and obs_vel_xy)"
				.into());
		}
		if !(self.obs_pos_err_xy && self.obs_vel_xy)
		{
			return Err("obs_tilt_ref_err needs obs_pos_err_xy and obs_vel_xy: the tilt reference is the 			            position law on the horizontal observation the student already reads"
				.into());
		}
		if self.tilt_ref_err.is_some()
		{
			return Err("obs_tilt_ref_err is already on".into());
		}
		self.tilt_ref_err = Some(crate::tilt_ref_err::TiltRefErr::new(gravity, omega_n, zeta, max_tilt_rad)?);
		Ok(())
	}

	/// L1 of block 10: the tilt-reference law's shape [b_xy, omega_n, zeta, max_tilt]
	/// for the GPU hosts (None ⇒ off).
	pub(crate) fn tilt_ref_err_shape(&self) -> Option<[f32; 4]>
	{
		self.tilt_ref_err.map(|t| t.shape())
	}

	/// L2y of block 10 (ABI 51): measure the yaw error inputs (and their integrals)
	/// against the yaw target shifted by the trim the yaw rate loop rides on,
	/// target − κ·cresid_z (yaw_trim_err.rs). κ is derived from this student's own
	/// cascade contract (rate gains, residual airframe) at its decision hold. Refused
	/// unless the student reads a yaw error and the residual block it is built from.
	pub(crate) fn enable_yaw_trim_err(&mut self) -> Result<(), String>
	{
		if !(self.obs_yaw_err || (self.obs_peraxis_p && self.obs_peraxis_yaw))
		{
			return Err("obs_yaw_trim_err needs a yaw-error input: obs_yaw_err (or obs_peraxis_p with obs_peraxis_yaw)".into());
		}
		let spec = self
			.ctbr
			.as_ref()
			.map(|c| c.spec.clone())
			.ok_or("obs_yaw_trim_err needs the cascade (output_mode=ctbr): the trim is the CTBR rate loop's")?;
		if self.cascade_obs.as_ref().and_then(|o| o.residual()).is_none()
		{
			return Err("obs_yaw_trim_err needs the cascade residual block (obs_dhat_residual_plant): cresid_z is the trim it reads".into());
		}
		if self.yaw_trim_err.is_some()
		{
			return Err("obs_yaw_trim_err is already on".into());
		}
		if self.yaw_trim_p.is_some()
		{
			return Err("obs_yaw_trim_err (L2y) and obs_yaw_trim_err_p (L2y') are alternatives — pick one".into());
		}
		if self.yaw_trim_ff.is_some()
		{
			return Err("yaw_trim_ff and obs_yaw_trim_err[_p] (L2y / L2y') are alternatives — pick one".into());
		}
		self.yaw_trim_err = Some(crate::yaw_trim_err::YawTrimErr::from_spec(&spec, self.dt, self.action_repeat)?);
		Ok(())
	}

	/// L2y' of block 10 (ABI 52, Luiz 15/11/2026): shift ONLY the proportional yaw
	/// inputs (yaw_err, and yaw_err_pa when per-axis yaw is on) by the trim,
	/// yaw_err − κ·cresid_z; the yaw integrals (yaw_err_i, yaw_i_pa) keep integrating
	/// the RAW heading error, exactly as without the option. Same κ and the same
	/// requirements as L2y (yaw_trim_err.rs); the two are alternatives.
	pub(crate) fn enable_yaw_trim_err_p(&mut self) -> Result<(), String>
	{
		if !(self.obs_yaw_err || (self.obs_peraxis_p && self.obs_peraxis_yaw))
		{
			return Err("obs_yaw_trim_err_p needs a yaw-error input: obs_yaw_err (or obs_peraxis_p with obs_peraxis_yaw)".into());
		}
		let spec = self
			.ctbr
			.as_ref()
			.map(|c| c.spec.clone())
			.ok_or("obs_yaw_trim_err_p needs the cascade (output_mode=ctbr): the trim is the CTBR rate loop's")?;
		if self.cascade_obs.as_ref().and_then(|o| o.residual()).is_none()
		{
			return Err("obs_yaw_trim_err_p needs the cascade residual block (obs_dhat_residual_plant): cresid_z is the trim it reads".into());
		}
		if self.yaw_trim_p.is_some()
		{
			return Err("obs_yaw_trim_err_p is already on".into());
		}
		if self.yaw_trim_err.is_some()
		{
			return Err("obs_yaw_trim_err (L2y) and obs_yaw_trim_err_p (L2y') are alternatives — pick one".into());
		}
		if self.yaw_trim_ff.is_some()
		{
			return Err("yaw_trim_ff and obs_yaw_trim_err[_p] (L2y / L2y') are alternatives — pick one".into());
		}
		self.yaw_trim_p = Some(crate::yaw_trim_err::YawTrimErr::from_spec(&spec, self.dt, self.action_repeat)?);
		Ok(())
	}

	/// ABI 58 (--yaw-trim-ff, Luiz 17/11/2026): feed the yaw rate loop's unabsorbed trim FORWARD
	/// into the yaw-rate setpoint: sp_r = clamp(bank_r + cT·cresid_z, ±range_r), cT = K_I·L
	/// (YawTrimErr::ff_gain). The bank's own value (the delta-law accumulator) stays in pwm[3],
	/// so the leak never bleeds the FF; the DAgger label of bank 3 is recorded as sp_T − FF
	/// (dagger_train), so the bank learns only the remainder. Needs the cascade + its residual
	/// block + a yaw rate integrator; refused together with L2y / L2y' (they feed the same trim
	/// through the yaw-error INPUT).
	pub(crate) fn enable_yaw_trim_ff(&mut self) -> Result<(), String>
	{
		let spec = self
			.ctbr
			.as_ref()
			.map(|c| c.spec.clone())
			.ok_or("yaw_trim_ff needs the cascade (output_mode=ctbr): the trim is the CTBR rate loop's")?;
		if self.cascade_obs.as_ref().and_then(|o| o.residual()).is_none()
		{
			return Err("yaw_trim_ff needs the cascade residual block (obs_dhat_residual_plant): cresid_z is the trim it feeds forward".into());
		}
		if self.yaw_trim_ff.is_some()
		{
			return Err("yaw_trim_ff is already on".into());
		}
		if self.yaw_trim_err.is_some() || self.yaw_trim_p.is_some()
		{
			return Err("yaw_trim_ff and obs_yaw_trim_err[_p] (L2y / L2y') are alternatives — pick one".into());
		}
		self.yaw_trim_ff = Some(crate::yaw_trim_err::YawTrimErr::ff_gain(&spec, self.dt, self.action_repeat)?);
		Ok(())
	}

	/// ABI 58 test hook: bank m's own value (the delta-law accumulator; what the leak reads).
	#[cfg(test)]
	pub(crate) fn bank_value(&self, m: usize) -> f32
	{
		self.pwm[m]
	}

	/// ABI 58: cT (rad/s per unit of cresid_z) for the GPU hosts and Python (None ⇒ off).
	pub(crate) fn yaw_trim_ff_gain(&self) -> Option<f32>
	{
		self.yaw_trim_ff
	}

	/// ABI 58: this tick's yaw-rate feed-forward cT·cresid_z (rad/s) from the cascade values the
	/// LAST compute_features produced — the value decode_ctbr adds and the recorder subtracts
	/// from the label. 0 when off. ONE formula (CasResidual::of), the kernels' twin.
	pub(crate) fn yaw_ff_value(&self) -> f32
	{
		match (self.yaw_trim_ff, self.cascade_obs.as_ref())
		{
			(Some(ct), Some(o)) => o.residual().map_or(0.0, |r| ct * r.of(&o.last())[2]),
			_ => 0.0,
		}
	}

	/// L2y': κ for the GPU hosts (None ⇒ off).
	pub(crate) fn yaw_trim_p_kappa(&self) -> Option<f32>
	{
		self.yaw_trim_p.map(|y| y.kappa())
	}

	/// L2y of block 10: κ (rad per unit of cresid_z) for the GPU hosts (None ⇒ off).
	pub(crate) fn yaw_trim_kappa(&self) -> Option<f32>
	{
		self.yaw_trim_err.map(|y| y.kappa())
	}

	/// CTRL-46: the predictor's last emitted [abp_r, abp_p] (what a rollout records);
	/// zeros when the block is off.
	pub(crate) fn att_bias_last(&self) -> [f32; 2]
	{
		self.att_bias.as_ref().map_or([0.0; 2], |p| p.last())
	}

	/// CTRL-46: the block is on (the GPU's abp_on; it reads the estimator's gains,
	/// att_estimator_gains).
	pub(crate) fn att_bias_pred_on(&self) -> bool
	{
		self.att_bias.is_some()
	}

	/// ABI 38 (CTRL-27): make this a CASCADE controller (ctbr.rs). Refused on the
	/// combinations the design rules out (docs/ctrl_cascade_design.md §1.2, §5.1):
	///   * a non-quad airframe — the inner stage is the firmware '+' mixer;
	///   * decouple_outputs — the banks are already the control axes;
	///   * obs_pwm — it existed for the hidden delta accumulator and the lagged
	///     actuator; absolute decode removes the first and the inner loop owns the
	///     second (the outer loop's action no longer depends on motor state);
	///   * the d̂ observer (dhat_b / dhat_ff) — the torque disturbance is the inner
	///     integrator's job;
	///   * delta_label_scale ≠ 1 — a motor-delta label knob with no CTBR meaning.
	/// delta_control is allowed (the delta-law ablation).
	#[cfg(test)]
	pub(crate) fn enable_ctbr(&mut self, spec: crate::ctbr::CtbrSpec) -> Result<(), String>
	{
		self.enable_ctbr_with_obs(spec, Vec::new())
	}

	/// enable_ctbr + the spec's CTRL-38 feature blocks. `obs_thresholds` = the
	/// thermometer rows of the appended features (cascade_feature_count ×
	/// bits_per_feature, in canonical order: rate-I then d̂) — the pymethod
	/// constructor splits them off the tail of the full ladder, because new_core
	/// sizes the ladder before the cascade exists. Empty with both blocks off.
	pub(crate) fn enable_ctbr_with_obs(&mut self, spec: crate::ctbr::CtbrSpec, obs_thresholds: Vec<f32>) -> Result<(), String>
	{
		let n_obs = spec.cascade_feature_count();
		if obs_thresholds.len() != n_obs * self.bits_per_feature
		{
			return Err(format!(
				"CTBR: the cascade feature blocks (obs_rate_i={}, obs_rate_err={}, obs_cascade_dhat={}, \
				 obs_cascade_dhat_residual={}) need {} thermometer thresholds, got {}",
				spec.obs_rate_i,
				spec.obs_rate_err_tau.is_some(),
				spec.obs_dhat_plant.is_some(),
				spec.obs_dhat_residual_plant.is_some(),
				n_obs * self.bits_per_feature,
				obs_thresholds.len()
			));
		}
		let obs = spec.cascade_obs(self.dt);
		self.enable_ctbr_core(spec)?;
		if let Some(o) = obs
		{
			self.thresholds.extend_from_slice(&obs_thresholds);
			self.num_features += o.count();
			self.last_feature_vector = vec![0.0f32; self.num_features];
			self.cascade_obs = Some(o);
		}
		Ok(())
	}

	/// The refusals documented on enable_ctbr, then the inner stage itself.
	fn enable_ctbr_core(&mut self, spec: crate::ctbr::CtbrSpec) -> Result<(), String>
	{
		let mut why = Vec::new();
		if self.num_motors != 4
		{
			why.push(format!("num_motors = {} (the inner stage is the quad '+' mixer)", self.num_motors));
		}
		if self.decouple_outputs
		{
			why.push("decouple_outputs (the CTBR banks already are the control axes)".to_string());
		}
		if self.obs_pwm
		{
			// Rule 6b (CTRL-155): the old reason "no hidden accumulator" was false under the delta
			// law. obs_pwm is the MOTOR-level actuator feature (pwm deviation, lagged twin); the
			// CTBR accumulator is exposed by the cascade block a5 (CtbrSpec.obs_sp_prev).
			why.push("obs_pwm (the motor-level actuator feature; the inner loop owns the motors — the CTBR \
			          accumulator is CtbrSpec.obs_sp_prev, --obs-ctbr-sp-prev)".to_string());
		}
		if spec.obs_sp_prev && !self.delta_control
		{
			why.push("obs_sp_prev without the delta law (an absolute decode holds no accumulator to expose)".to_string());
		}
		if self.dhat_b.is_some() || self.dhat_ff
		{
			why.push("the d̂ observer (the inner rate integrator rejects torque disturbances)".to_string());
		}
		if self.delta_label_scale != 1.0
		{
			why.push(format!("delta_label_scale = {} (a motor-delta label knob)", self.delta_label_scale));
		}
		if spec.absolute_banks != 0 && !self.delta_control
		{
			// ABI 101: a mask on the absolute law is a no-op (every bank already decodes absolutely).
			why.push("absolute_banks without the delta law (every bank is already absolute)".to_string());
		}
		if !why.is_empty()
		{
			return Err(format!("CTBR (output_mode=ctbr) cannot be combined with: {}", why.join("; ")));
		}
		self.ctbr = Some(crate::ctbr::CtbrInner::new(spec)?);
		// The accumulators are bank deviations from here on.
		self.pwm.iter_mut().for_each(|v| *v = 0.0);
		self.pwm_prev.iter_mut().for_each(|v| *v = 0.0);
		Ok(())
	}

	/// ABI 101 test hook: set the CTBR absolute-bank mask on a built cascade controller (the pymethod
	/// path carries it inside CtbrSpec; fixtures built through new_core set it here).
	#[cfg(test)]
	pub(crate) fn set_ctbr_absolute_banks_for_test(&mut self, mask: u8)
	{
		self.ctbr.as_mut().expect("a CTBR controller").spec.absolute_banks = mask;
	}

	/// CTRL-160 tests: widen the K-window of a fresh student (no state layer reads it at sn = 0).
	#[cfg(test)]
	pub(crate) fn set_input_window_for_test(&mut self, window: usize)
	{
		assert!(self.state_neurons == 0 && self.input_history.is_empty(), "a fresh single-layer student");
		self.input_window_k = window;
	}

	/// The cascade state, None on the motor path — the GPU scorer's and the
	/// trainers' view.
	pub(crate) fn ctbr_ref(&self) -> Option<&crate::ctbr::CtbrInner>
	{
		self.ctbr.as_ref()
	}

	/// CTRL-38: the cascade feature block, None when both halves are off.
	pub(crate) fn cascade_obs_ref(&self) -> Option<&crate::cascade_obs::CascadeObs>
	{
		self.cascade_obs.as_ref()
	}

	/// CTRL-38: [rate I/i_limit ×3, d̂ ×3] as the LAST compute_features produced
	/// them (zeros for an off half) — what a rollout records per step
	/// (TrajectoryRs.cascade_obs) for the replay.
	pub fn cascade_obs_last(&self) -> [f32; 6]
	{
		self.cascade_obs.as_ref().map_or([0.0; 6], |o| o.last())
	}

	/// ABI 62: a4's three values as the LAST compute_features produced them (zeros when
	/// off) — what a rollout records per step (TrajectoryRs.rate_err) for the replay.
	pub fn cascade_rate_err_last(&self) -> [f32; 3]
	{
		self.cascade_obs.as_ref().map_or([0.0; 3], |o| o.last_rate_err())
	}

	/// ABI 101 (CTRL-155 A2): a5's four values (previous setpoint / range) as the LAST
	/// compute_features produced them — what a rollout records (TrajectoryRs.sp_prev).
	pub fn cascade_sp_prev_last(&self) -> [f32; 4]
	{
		self.cascade_obs.as_ref().map_or([0.0; 4], |o| o.last_sp_prev())
	}

	/// ABI 101 (CTRL-155 A2): a TEACHER-flown rollout (calibration sampler, recorder,
	/// expert_drives) hands a CTBR student the setpoint that FLEW last step (the teacher's CTBR
	/// label, clamped to the bank range as the student's own decode clamps it), before step() —
	/// the CTBR twin of the obs_pwm accumulator proxy (set_pwm_accumulator). The a5 feature and
	/// the delta-label baseline (leak·pwm_prev) then read the state the vehicle actually holds,
	/// not the untrained student's discarded decode. Callers gate it (a5 on, or delta labels);
	/// a motor-level controller is untouched.
	pub(crate) fn lend_ctbr_setpoint(&mut self, sp: [f32; 4])
	{
		let Some(c) = self.ctbr.as_ref()
		else
		{
			return;
		};
		let range = c.spec.range;
		for m in 0..crate::ctbr::CTBR_BANKS.min(self.pwm.len())
		{
			self.pwm[m] = sp[m].clamp(-range[m], range[m]);
		}
	}

	/// ABI 101 (CTRL-155 A2): a teacher-flown rollout must lend the CTBR setpoint (a5 on, or
	/// delta labels under CTBR — both read the accumulator).
	pub(crate) fn needs_ctbr_setpoint_proxy(&self) -> bool
	{
		self.ctbr.is_some() && (self.cascade_sp_prev_on() || self.dagger_label_delta)
	}

	/// ABI 101 (CTRL-155 A2): true when the previous-setpoint block (a5) is on.
	pub(crate) fn cascade_sp_prev_on(&self) -> bool
	{
		self.cascade_obs.as_ref().is_some_and(|o| o.sp_prev_on())
	}

	/// ABI 62: true when the rate-error block (a4) is on.
	pub(crate) fn cascade_rate_err_on(&self) -> bool
	{
		self.cascade_obs.as_ref().is_some_and(|o| o.rate_err().is_some())
	}

	/// CTRL-38 a1 / ABI 62 a4: true when a cascade block reads the FLOWN rate loop
	/// (its integrator or its tracking error).
	pub(crate) fn cascade_reads_flown_rate(&self) -> bool
	{
		self.cascade_obs.as_ref().is_some_and(|o| o.reads_flown_rate())
	}

	/// CTRL-38 a1: a teacher-flown rollout (calibration, recorder, expert_drives)
	/// hands the student the rate loop that ACTUALLY flies, before step(), so the
	/// rate-I / rate-error features read the vehicle's loop rather than the student's
	/// own unflown one. No-op unless such a feature is on (bit-identical off).
	pub(crate) fn ctbr_adopt_flown_rate_stage(&mut self, flown: &crate::pid_firmware::RateStageFw)
	{
		if !self.cascade_reads_flown_rate()
		{
			return;
		}
		if let Some(c) = self.ctbr.as_mut()
		{
			c.adopt_rate_stage(flown);
		}
	}

	/// TEST-ONLY: the label-replay identity — the NEXT decision step holds `sp`
	/// exactly (f64) instead of the decoded setpoint, as if the decode had produced
	/// the teacher's label.
	#[cfg(test)]
	pub(crate) fn ctbr_inject_setpoint(&mut self, sp: [f64; 4])
	{
		self.ctbr_inject = Some(sp);
	}

	/// ABI 32: (kp, ki) of the attitude estimator, None when off — the GPU twin.
	pub(crate) fn att_estimator_gains(&self) -> Option<(f32, f32)>
	{
		self.att_est.as_ref().map(|e| e.gains())
	}

	/// STAGE 2 horizontal feature flags (pos_err_xy, vel_xy) — the GPU twin.
	pub(crate) fn horiz_params(&self) -> (bool, bool)
	{
		(self.obs_pos_err_xy, self.obs_vel_xy)
	}

	/// The vertical observation the NEXT step() will address on — what the rollout
	/// records per step so the replay can re-apply it (ReplayObs).
	pub fn vert_obs(&self) -> [f32; 3]
	{
		self.vert_obs
	}

	/// The horizontal observation the NEXT step() will address on (ReplayObs).
	pub fn horiz_obs(&self) -> [f32; 4]
	{
		self.horiz_obs
	}

	/// Diagnostic: how many output cells the LAST step() read as EMPTY (address
	/// never written) — the address-miss count of that step.
	pub(crate) fn last_output_empty_count(&self) -> usize
	{
		let e = ram_core::neuron_memory::EMPTY as u8;
		self.last_output_cells.iter().filter(|&&c| c == e).count()
	}

	pub fn pwm_accumulator_obs(&self) -> [f32; 4]
	{
		let mut p = [0.0f32; 4];
		for (m, slot) in p.iter_mut().enumerate().take(self.num_motors.min(4))
		{
			*slot = self.pwm[m];
		}
		p
	}

	/// The obs_pwm FEATURE the NEXT compute_features() will produce: the
	/// accumulator's deviation from its bank anchor, exactly the expression
	/// compute_features evaluates. The rollout records it per step (before
	/// step()) into ReplayObs.pwm_dev so the replay can apply it verbatim.
	pub fn pwm_feature_obs(&self) -> [f32; 4]
	{
		let mut p = [0.0f32; 4];
		// ABI 36: under motor lag, from the step after the first command flew, the
		// feature is the DELIVERED actuator (the twin's next value) — see
		// act_twin_next. Lag off, or t = 0: the accumulator (ABI 35, bit-identical).
		if self.dhat_lag_alpha > 0.0 && self.act_have_last && !self.obs_pwm_force_command
		{
			let d = self.delivered_feature(&self.act_twin_next());
			p[..self.num_motors.min(4)].copy_from_slice(&d[..self.num_motors.min(4)]);
			return p;
		}
		for (m, slot) in p.iter_mut().enumerate().take(self.num_motors.min(4))
		{
			*slot = self.pwm[m] - self.bank_anchor(m);
		}
		p
	}

	/// Overwrite the throttle accumulator with an externally supplied value —
	/// the threshold fitter drives an UNTRAINED feature controller alongside the
	/// teacher, whose own accumulator never leaves the anchor (empty memory ⇒
	/// neutral delta), so the pwm features it samples were CONSTANT and the
	/// quantile ladder degenerate (all thresholds = anchor, 13/09/2026). The
	/// fitter hands in the teacher's previous-step action (motor space; un-mixed
	/// here under decouple) so the ladder is fitted on a real operating spread.
	/// Deploy never calls this: step() owns the accumulator.
	pub fn set_pwm_accumulator(&mut self, motor_pwm: [f32; 4])
	{
		let v = if self.decouple_outputs { crate::dagger_train::unmix_motors_to_controls(motor_pwm) } else { motor_pwm };
		for m in 0..self.num_motors.min(4)
		{
			self.pwm[m] = v[m];
		}
	}

	/// True when the vertical/horizontal features need a per-step replay stream.
	fn vert_horiz_obs_required(&self) -> bool
	{
		self.obs_collective_cmd
			|| self.obs_alt_err
			|| self.obs_vz
			|| self.obs_pos_err_xy
			|| self.obs_vel_xy
	}

	/// True when any feature that needs a per-step replay stream is on.
	fn replay_obs_required(&self) -> bool
	{
		self.vert_horiz_obs_required() || self.obs_pwm || self.att_est.is_some() || self.cascade_obs.is_some() || self.att_bias.is_some()
			|| self.yaw_from_att_est || self.track_obs.any()
	}

	/// Fail-LOUD guard (Fix A shape): a controller whose vertical/horizontal
	/// features are on must never replay `w` steps without a stream of exactly
	/// `w` observations — that is the stale-altitude-features bug, and it
	/// completes cleanly while measuring nothing.
	pub(crate) fn replay_obs_guard(&self, obs: Option<&ReplayObs>, w: usize, site: &str)
	{
		self.replay_dhat_guard(obs, w, site);
		if !self.replay_obs_required()
		{
			return;
		}
		let vh_ok = !self.vert_horiz_obs_required()
			|| obs.map(|o| o.vert.len() == w && o.horiz.len() == w).unwrap_or(false);
		assert!(
			vh_ok,
			"{site}: vertical/horizontal features are on but the replay observation \
			 stream is missing or misaligned (got vert {:?} / horiz {:?}, need {} steps) — \
			 the replay would address on a STALE observation (stale-altitude-features \
			 bug, 11/09/2026)",
			obs.map(|o| o.vert.len()),
			obs.map(|o| o.horiz.len()),
			w
		);
		let pwm_ok = !self.obs_pwm || obs.map(|o| o.pwm_dev.len() == w).unwrap_or(false);
		assert!(
			pwm_ok,
			"{site}: obs_pwm is on but the replay pwm-feature stream is missing or \
			 misaligned (got pwm_dev {:?}, need {} steps) — the pwm features would sit \
			 at the hover init in train and evolve in deploy (obs_pwm replay bug, \
			 13/09/2026)",
			obs.map(|o| o.pwm_dev.len()),
			w
		);
		let att_ok = self.att_est.is_none() || obs.map(|o| o.att_up.len() == w).unwrap_or(false);
		assert!(
			att_ok,
			"{site}: obs_att_estimator is on but the replay attitude-estimate stream is \
			 missing or misaligned (got att_up {:?}, need {} steps) — the replay has no \
			 live filter and would run one from identity",
			obs.map(|o| o.att_up.len()),
			w
		);
		let cas_ok = self.cascade_obs.is_none() || obs.map(|o| o.cascade.len() == w).unwrap_or(false);
		assert!(
			cas_ok,
			"{site}: a cascade feature block (obs_rate_i / obs_cascade_dhat) is on but the replay \
			 cascade stream is missing or misaligned (got cascade {:?}, need {} steps) — the replay \
			 has no flown inner loop and no flown commands, so it would train on values deploy \
			 never produces (CTRL-38)",
			obs.map(|o| o.cascade.len()),
			w
		);
		let re_ok = !self.cascade_rate_err_on() || obs.map(|o| o.rate_err.len() == w).unwrap_or(false);
		assert!(
			re_ok,
			"{site}: the rate-error block (obs_rate_err) is on but the replay rate-error stream is \
			 missing or misaligned (got rate_err {:?}, need {} steps) — the replay has no flown rate \
			 loop and no filter history, so it would train on values deploy never produces (ABI 62)",
			obs.map(|o| o.rate_err.len()),
			w
		);
		let sp_ok = !self.cascade_sp_prev_on() || obs.map(|o| o.sp_prev.len() == w).unwrap_or(false);
		assert!(
			sp_ok,
			"{site}: the previous-setpoint block (obs_sp_prev) is on but the replay sp_prev stream is \
			 missing or misaligned (got sp_prev {:?}, need {} steps) — the replay has no flown decode, \
			 so it would train on setpoints deploy never held (CTRL-155 A2)",
			obs.map(|o| o.sp_prev.len()),
			w
		);
		let yh_ok = !self.yaw_from_att_est || obs.map(|o| o.yaw_heading.len() == w).unwrap_or(false);
		assert!(
			yh_ok,
			"{site}: obs_yaw_from_att_est is on but the replay heading stream is missing or misaligned \
			 (got yaw_heading {:?}, need {} steps) — the replay has no live Mahony quaternion and \
			 would dead-reckon a heading deploy never used (ABI 55)",
			obs.map(|o| o.yaw_heading.len()),
			w
		);
		let trk_ok = !self.track_obs.any() || obs.map(|o| o.ref_obs.len() == w).unwrap_or(false);
		assert!(
			trk_ok,
			"{site}: a tracking-reference row (obs_vel_err_xy / obs_acc_ref_xy) is on but the replay \
			 reference stream is missing or misaligned (got ref_obs {:?}, need {} steps) — the replay \
			 would address on a STALE reference (CTRL-101)",
			obs.map(|o| o.ref_obs.len()),
			w
		);
		let abp_ok = self.att_bias.is_none() || obs.map(|o| o.att_bias.len() == w).unwrap_or(false);
		assert!(
			abp_ok,
			"{site}: obs_att_bias_pred is on but the replay bias-prediction stream is missing or \
			 misaligned (got att_bias {:?}, need {} steps) — the predictor's state lives in the \
			 rollout; a replay window cannot rebuild it (CTRL-46)",
			obs.map(|o| o.att_bias.len()),
			w
		);
	}

	/// CTRL-40: the motor d̂ stream. A replay that carries one must carry exactly `w`
	/// values; the state-split replays (split_record / split_retrain_output — CPU and
	/// Metal) have no applied-pwm stream at all, so for them it is REQUIRED. The bptt
	/// replay may instead re-derive d̂ from student_pwms (Fix A, asserted there).
	fn replay_dhat_guard(&self, obs: Option<&ReplayObs>, w: usize, site: &str)
	{
		if self.dhat_b.is_none()
		{
			return;
		}
		let n = obs.map_or(0, |o| o.dhat.len());
		let required = site.starts_with("split");
		assert!(
			n == w || (n == 0 && !required),
			"{site}: obs_dhat is on but the replay d̂ stream is missing or misaligned (got {n}, need {w} \
			 steps) — the replay would re-run the observer on a stream deploy never fed it (CTRL-40)"
		);
	}

	/// Re-apply step `t`'s recorded observation before compute_features(t), so the
	/// replayed frame carries the SAME vertical/horizontal bits deploy addressed.
	pub(crate) fn apply_replay_obs(&mut self, obs: Option<&ReplayObs>, t: usize)
	{
		if let Some(o) = obs
		{
			// Alignment is enforced by replay_obs_guard whenever the features are
			// on; a shorter stream on a features-off controller is simply inert.
			if let Some(v) = o.vert.get(t)
			{
				self.vert_obs = *v;
			}
			if let Some(h) = o.horiz.get(t)
			{
				self.horiz_obs = *h;
			}
			// obs_pwm: hand compute_features the recorded FEATURE value (the
			// replay has neither the deploy accumulator nor that episode's anchor).
			// Only when the feature is on — a features-off controller stays
			// byte-identical.
			if self.obs_pwm
			{
				if let Some(p) = o.pwm_dev.get(t)
				{
					self.pwm_feat_override = Some(*p);
				}
			}
			// ABI 32: the recorded attitude estimate (no live filter in a replay).
			if let (Some(e), Some(u)) = (self.att_est.as_mut(), o.att_up.get(t))
			{
				e.set_override(*u);
			}
			// CTRL-40: the recorded motor d̂ (when the rollout recorded it).
			if self.dhat_b.is_some()
			{
				if let Some(v) = o.dhat.get(t)
				{
					self.dhat_feat_override = Some(*v);
				}
			}
			// CTRL-38: the recorded cascade-block values (no flown loop in a replay).
			if let (Some(c), Some(v)) = (self.cascade_obs.as_mut(), o.cascade.get(t))
			{
				c.set_replay(*v);
			}
			// ABI 62: the recorded rate-error values (only with the block on).
			if self.cascade_rate_err_on()
			{
				if let (Some(c), Some(v)) = (self.cascade_obs.as_mut(), o.rate_err.get(t))
				{
					c.set_replay_rate_err(*v);
				}
			}
			// ABI 101 (CTRL-155 A2): the recorded previous setpoints (only with the block on).
			if self.cascade_sp_prev_on()
			{
				if let (Some(c), Some(v)) = (self.cascade_obs.as_mut(), o.sp_prev.get(t))
				{
					c.set_replay_sp_prev(*v);
				}
			}
			// CTRL-46: the recorded bias prediction (its state lives in the rollout).
			if let (Some(p), Some(v)) = (self.att_bias.as_mut(), o.att_bias.get(t))
			{
				p.set_replay(*v);
			}
			// CTRL-101: the recorded reference observation (only with a tracking row on).
			if self.track_obs.any()
			{
				if let Some(r) = o.ref_obs.get(t)
				{
					self.ref_obs = *r;
				}
			}
			// ABI 55: the recorded Mahony heading (only with the option on).
			if self.yaw_from_att_est
			{
				if let Some(h) = o.yaw_heading.get(t)
				{
					self.yaw_heading_override = Some(*h);
				}
			}
		}
	}

	/// Output-side DOB config for the GPU scorer: (enabled, clamp). MUST reach the
	/// kernel — a student trained with the trim and scored without it is the L2
	/// wrong-plant failure in a new costume.
	pub(crate) fn dhat_ff_params(&self) -> (bool, f32)
	{
		(self.dhat_ff, self.dhat_ff_clamp)
	}

	/// Current d̂ estimate (rate-accel units) — telemetry/trace twin of the
	/// teacher's `dhat()` getter in optimal.rs.
	pub(crate) fn dhat_estimate(&self) -> [f32; 3]
	{
		self.dhat
	}

	/// ABI 36: the student's ACTUATOR TWIN — its estimate u_a of what the rotors
	/// deliver under motor lag (Molchanov eq. 7, AttitudeSim::apply_motor_lag),
	/// built from the commands that FLEW (pwm_applied: step()'s return, or what
	/// the loop owner observe_applied()) with the plant's own f32 coefficient,
	/// seeded at the first command exactly as the plant seeds. It is the value
	/// the twin takes at THIS step's compute_features — pure, so pwm_feature_obs
	/// (called by the rollouts BEFORE step()) and compute_features agree to the
	/// bit. Advanced ONCE per physical step after the first (compute_features),
	/// the plant filter's cadence. ABI 35 advanced it only inside the d̂ block;
	/// since ABI 36 it advances whenever the lag is on — the obs_pwm feature
	/// reads it too (the 06/11/2026 lag-collapse fix).
	fn act_twin_next(&self) -> [f32; 8]
	{
		let n = self.num_motors.min(8);
		let mut ua = self.dhat_ua;
		for m in 0..n
		{
			// CTRL-86 S2: the plant filters the command clamped to its idle floor.
			let cmd = if self.obs_pwm_min > 0.0 { self.pwm_applied[m].clamp(self.obs_pwm_min, 1.0) } else { self.pwm_applied[m] };
			ua[m] = if self.dhat_ua_seeded
			{
				crate::actuator_spec::lag_step(ua[m], cmd, self.dhat_lag_alpha, self.dhat_lag_alpha_down)
			}
			else
			{
				cmd
			};
		}
		ua
	}

	/// ABI 36: the obs_pwm feature value for bank `m` under motor lag once the
	/// twin is seeded: u_a − bank anchor, in BANK space (under decouple the
	/// motor-space twin is un-mixed to controls [T, τr, τp, τy] first — linear,
	/// so filtering then un-mixing equals un-mixing the filtered commands).
	fn delivered_feature(&self, ua: &[f32; 8]) -> [f32; 8]
	{
		let mut out = [0.0f32; 8];
		let bank = if self.decouple_outputs
		{
			let c = crate::dagger_train::unmix_motors_to_controls([ua[0], ua[1], ua[2], ua[3]]);
			let mut b = *ua;
			b[..4].copy_from_slice(&c);
			b
		}
		else
		{
			*ua
		};
		for m in 0..self.num_motors.min(8)
		{
			out[m] = bank[m] - self.bank_anchor(m);
		}
		out
	}

	/// ABI 36 (tests): the COMMAND-convention obs_pwm value for bank m — the
	/// accumulator − anchor that ABI ≤ 35 always reported.
	#[cfg(test)]
	pub(crate) fn pwm_feature_obs_command(&self, m: usize) -> f32
	{
		self.pwm[m] - self.bank_anchor(m)
	}

	/// DIAGNOSTIC (tests only): force the ABI-35 command convention under lag.
	#[cfg(test)]
	pub(crate) fn set_obs_pwm_force_command(&mut self, on: bool)
	{
		self.obs_pwm_force_command = on;
	}

	/// ABI 36: true when the obs_pwm feature reports the DELIVERED actuator
	/// (motor lag on) rather than the command — the provenance token.
	pub(crate) fn obs_pwm_delivered(&self) -> bool
	{
		self.obs_pwm && self.dhat_lag_alpha > 0.0 && !self.obs_pwm_force_command
	}

	/// ABI 35: tell the d̂ observer the plant's motor-lag settling time T (s), the
	/// SAME quantity AttitudeSim::set_motor_lag takes. T <= 0 ⇒ off (the command,
	/// bit-identical to ABI 34). The coefficient is the plant's own f32
	/// expression 4dt/max(T, 4dt) on this controller's dt.
	pub(crate) fn set_observer_motor_lag_core(&mut self, settling_s: f32)
	{
		self.set_observer_actuator_core(crate::actuator_spec::ActuatorSpec::symmetric(settling_s));
	}

	/// CTRL-86 (ABI 65): arm every twin of the plant's actuator filter with the
	/// plant's own actuator (`AttitudeSim::actuator()`): lag up/down + idle floor. A
	/// symmetric, floor-free spec is exactly the ABI-64 set_observer_motor_lag. The
	/// floor is only modelled where the lag twin runs (lag on) — every CTRL-86
	/// airframe flies a lag.
	pub(crate) fn set_observer_actuator_core(&mut self, spec: crate::actuator_spec::ActuatorSpec)
	{
		let (a_up, a_down) = spec.alphas(self.dt);
		self.dhat_lag_alpha = if spec.lag_on() { a_up } else { 0.0 };
		self.dhat_lag_alpha_down = if spec.lag_on() { a_down } else { 0.0 };
		self.obs_pwm_min = spec.pwm_min;
		self.dhat_ua = [0.0; 8];
		self.dhat_ua_seeded = false;
		// CTRL-38: the cascade d̂ observer models the same plant lag, with the
		// teacher's own coefficient (actuator_lag::motor_lag_alpha).
		if let Some(o) = self.cascade_obs.as_mut()
		{
			o.set_actuator(spec, self.dt);
		}
	}

	/// The observer's lag coefficient (0.0 = lag off) — the GPU hosts check it
	/// against the plant they score on.
	#[cfg(test)]
	pub(crate) fn observer_lag_alpha(&self) -> f32
	{
		self.dhat_lag_alpha
	}

	/// DOB Fix A: record the motor PWM the plant ACTUALLY received this step —
	/// the student-side twin of `Teacher::observe()`. step() stores its own
	/// return as the default; any loop that modifies the action afterwards
	/// (expert_drives, exploration, replay of recorded trajectories) must call
	/// this with what really flew, BEFORE the next step's compute_features.
	/// observe_applied for any rotor count (the alloc/residual scorer path).
	pub(crate) fn observe_applied_slice(&mut self, applied: &[f32])
	{
		let n = self.pwm_applied.len().min(applied.len());
		self.pwm_applied[..n].copy_from_slice(&applied[..n]);
	}

	pub(crate) fn observe_applied(&mut self, applied: [f32; 4])
	{
		for (m, v) in self.pwm_applied.iter_mut().enumerate().take(4)
		{
			*v = applied[m];
		}
	}

	/// H3: true when the 4 output banks are controls [T,τr,τp,τy]. Used by the
	/// DAGGER collector to un-mix teacher/student MOTOR targets into CONTROL targets.
	pub(crate) fn decouple_outputs_flag(&self) -> bool
	{
		self.decouple_outputs
	}
	pub(crate) fn delta_control_flag(&self) -> bool
	{
		self.delta_control
	}
	/// Whether the obs_pwm (accumulator-deviation) features are on — the
	/// calibration sampler's accumulator proxy is gated on it (calib_sampler.rs).
	pub(crate) fn obs_pwm_flag(&self) -> bool
	{
		self.obs_pwm
	}
	/// CTRL-84 (ABI 71): install the MLP baseline head (mlp_head.rs). Refused where the
	/// head would not be the ONLY difference from the WNN: a state layer (the head is
	/// memoryless, like the sn=0 output layer it replaces), a stochastic decode (QSR/PLN
	/// draw a per-level coin the head has no levels for), or a feature/bank count mismatch.
	pub(crate) fn set_mlp_head_core(&mut self, h: crate::mlp_head::MlpHead) -> Result<(), String>
	{
		if self.state_neurons != 0
		{
			return Err(format!("mlp head: state_neurons = {} (the head replaces the sn=0 output layer)", self.state_neurons));
		}
		if CellMode::of(self.memory_mode).is_stochastic()
		{
			return Err("mlp head: a stochastic decode mode (QSR/PLN) has no meaning for a dense head".into());
		}
		// CTRL-110: the input width is the head's observation spec's (features only ⇒ num_features,
		// the ABI-83 check verbatim).
		let want = h.obs().dim(self.num_features, self.num_motors);
		if h.in_dim() != want
		{
			if h.obs().is_features_only()
			{
				return Err(format!("mlp head: in_dim {} != the controller's num_features {}", h.in_dim(), self.num_features));
			}
			return Err(format!("mlp head: in_dim {} != the observation {:?}'s width {want}", h.in_dim(), h.obs().spelling()));
		}
		if h.out_dim() != self.num_motors
		{
			return Err(format!("mlp head: out_dim {} != num_motors {}", h.out_dim(), self.num_motors));
		}
		if h.obs().needs_rot() && self.att_est.is_none()
		{
			return Err(format!(
				"mlp head: observation {:?} reads the sensed attitude (rot / a body-frame preview) — the controller needs obs_att_estimator",
				h.obs().spelling()
			));
		}
		if let Some(p) = h.obs().preview()
		{
			p.stride_steps(self.dt as f64)?;
		}
		self.mlp = Some(h);
		self.mlp_out = vec![0.0f32; self.num_motors];
		self.preview_world.clear();
		self.mlp_extra.clear();
		self.mlp_action_override = None;
		Ok(())
	}

	/// CTRL-110: the reference preview the installed head reads (None: no head, or no preview
	/// block) — the hosts feed it (episode_regime::feed_horizontal_obs).
	pub(crate) fn mlp_preview(&self) -> Option<crate::ref_preview::RefPreview>
	{
		self.mlp.as_ref().and_then(|h| h.obs().preview())
	}

	/// CTRL-110: the physical step (s) the preview stride is rounded on.
	pub(crate) fn physical_dt(&self) -> f32
	{
		self.dt
	}

	/// CTRL-110: hand the controller THIS step's WORLD-frame preview (RefPreview::compute_into).
	pub(crate) fn set_preview_obs_world(&mut self, v: &[f32])
	{
		self.preview_world.clear();
		self.preview_world.extend_from_slice(v);
	}

	/// CTRL-110: this step's extras (None for no head / a features-only head).
	pub(crate) fn mlp_extra_last(&self) -> Option<&[f32]>
	{
		match self.mlp.as_ref()
		{
			Some(h) if !h.obs().is_features_only() => Some(&self.mlp_extra),
			_ => None,
		}
	}

	/// CTRL-110 Step 2: fly `a` (per bank, clamped to [0, 1]) at the next decision step instead
	/// of the head's forward. Needs an installed head (its observation and bank count).
	pub(crate) fn set_mlp_action_override(&mut self, a: &[f32]) -> Result<(), String>
	{
		if self.mlp.is_none()
		{
			return Err("mlp action override: no MLP head installed".into());
		}
		if a.len() != self.num_motors || a.iter().any(|v| !v.is_finite())
		{
			return Err(format!("mlp action override: need {} finite banks, got {:?}", self.num_motors, a));
		}
		self.mlp_action_override = Some(a.iter().map(|v| v.clamp(0.0, 1.0)).collect());
		Ok(())
	}

	/// CTRL-147 (ABI 91): arm (Some) or disarm (None) the reward-write trainer's exploration decode.
	/// Refused off its substrate: an MLP head, a non-antagonist decode, or a mode other than
	/// QUAD_WEIGHTED / BINARY (reward_writes.rs ExploreDecode::validate).
	pub(crate) fn set_explore(&mut self, x: Option<crate::reward_writes::ExploreDecode>) -> Result<(), String>
	{
		if let Some(e) = x.as_ref()
		{
			if self.mlp.is_some()
			{
				return Err("explore decode: an MLP head has no output cells".into());
			}
			if self.bank_perturb.is_some()
			{
				return Err("explore decode: refused with the CTRL-170 bank perturbation armed".into());
			}
			e.validate(self.memory_mode, self.output_decode)?;
		}
		self.explore = x;
		Ok(())
	}

	/// CTRL-147: the armed exploration decode (None off the reward-write trainer's clones).
	pub(crate) fn explore_ref(&self) -> Option<&crate::reward_writes::ExploreDecode>
	{
		self.explore.as_ref()
	}

	/// CTRL-170 (ABI 103): arm (Some) or disarm (None) the teacher-free trainers' bank perturbation.
	/// Refused off its substrate: an MLP head, a stochastic decode mode (QSR / PLN draw their own
	/// coin), or together with the arm-R exploration decode (one noise source per trainer).
	pub(crate) fn set_bank_perturb(&mut self, x: Option<crate::bank_perturb::BankPerturb>) -> Result<(), String>
	{
		if let Some(p) = x.as_ref()
		{
			if self.mlp.is_some()
			{
				return Err("bank perturbation: an MLP head has no output banks".into());
			}
			if CellMode::of(self.memory_mode).is_stochastic()
			{
				return Err("bank perturbation: a stochastic decode mode (QSR / PLN) is refused".into());
			}
			if self.explore.is_some()
			{
				return Err("bank perturbation: refused with the arm-R exploration decode armed".into());
			}
			p.validate(self.num_motors)?;
		}
		self.bank_perturb = x;
		Ok(())
	}

	/// CTRL-170 route 1: write ONE label through the DAgger output writer (output_visit_write.rs: the
	/// open vote round's tally, else the mode's nudge): every output neuron of a bank with
	/// `banks[m]` toward the target bit of `d_target[m]` (a RAW decode) at its address `addrs[n]`
	/// (the addresses the branch state's decision read). Returns the cells changed.
	pub(crate) fn write_output_label(&mut self, addrs: &[u64], d_target: &[f32], banks: &[bool]) -> usize
	{
		let levels = self.levels_per_motor;
		let mut vote = self.vote_tally.take();
		let mut writes = 0usize;
		for (m, _) in banks.iter().enumerate().filter(|(_, &on)| on)
		{
			for l in 0..levels
			{
				let n = m * levels + l;
				let target = self.otb(d_target[m], l);
				writes += crate::output_visit_write::output_visit_write(&self.output_memory, self.memory_mode, vote.as_mut(), n, addrs[n], target, false).is_some() as usize;
			}
		}
		self.vote_tally = vote;
		writes
	}

	/// CTRL-170: the armed bank perturbation (None off the CTRL-170 trainers' clones).
	pub(crate) fn bank_perturb_ref(&self) -> Option<&crate::bank_perturb::BankPerturb>
	{
		self.bank_perturb.as_ref()
	}

	/// CTRL-170: bank `m`'s GREEDY raw decode from the LAST decision's output cells (no perturbation,
	/// no exploration coin) — the decode the perturbation was added to.
	pub(crate) fn greedy_bank_decode(&self, m: usize) -> f32
	{
		let start = m * self.levels_per_motor;
		decode_motor_cells(&self.last_output_cells[start..start + self.levels_per_motor], self.memory_mode, self.output_decode)
	}

	/// CTRL-170: the training target bit of output level `level_idx` for a desired raw decode
	/// `d_target` — THE target every trainer writes toward (otb: target-levels map + topology).
	pub(crate) fn output_target_bit_for(&self, d_target: f32, level_idx: usize) -> bool
	{
		self.otb(d_target, level_idx)
	}

	/// CTRL-147: the cells and coin index of the LAST decision's exploration decode — what the
	/// trainer recomputes the fired bits from (step_decide advanced decode_step past it).
	pub(crate) fn last_decision_cells(&self) -> (&[u8], u32)
	{
		(&self.last_output_cells, self.decode_step.wrapping_sub(1))
	}

	/// CTRL-110 Step 2: the CTBR setpoint the last decision decoded, per bank / its range (the
	/// normalised action SimpleFlight's smoothness reward differences). None off CTBR.
	pub(crate) fn ctbr_setpoint_norm(&self) -> Option<[f32; 4]>
	{
		let c = self.ctbr.as_ref()?;
		Some(std::array::from_fn(|m| self.pwm[m] / c.spec.range[m]))
	}

	/// CTRL-110: the head input for (this step's feature vector, extras) — the exact vector the
	/// forward reads. `out` cleared. Panics without a head (callers check).
	pub(crate) fn mlp_input_into(&self, feats: &[f32], extras: &[f32], out: &mut Vec<f32>)
	{
		let h = self.mlp.as_ref().expect("mlp_input_into: no MLP head");
		if h.obs().is_features_only()
		{
			out.clear();
			out.extend_from_slice(feats);
		}
		else
		{
			h.obs().assemble_into(feats, extras, self.num_motors, out);
		}
	}

	/// CTRL-110: cut THIS step's extras (every physical step, right after compute_features —
	/// holds included, so a rollout records one row per step). No-op without a non-feature head.
	fn mlp_obs_step(&mut self)
	{
		match self.mlp.as_ref()
		{
			Some(h) if !h.obs().is_features_only() => {}
			_ => return,
		}
		let q = self.att_est_quat();
		let uprev: Vec<f32> = (0..self.num_motors).map(|m| self.pwm[m] - self.bank_anchor(m)).collect();
		let vel = [self.horiz_obs[2], self.horiz_obs[3], self.vert_obs[2]];
		let anchor = self.vert_obs[0];
		let h = self.mlp.as_ref().expect("checked");
		let mut pv = std::mem::take(&mut self.preview_frame);
		if let Some(p) = h.obs().preview()
		{
			if self.preview_world.len() != p.dim()
			{
				panic!(
					"CTRL-110 mlp head {:?}: the reference preview was not fed this episode ({} floats, need {}) — \
					 every host must feed it through episode_regime::feed_horizontal_obs (the GPU scorers cannot: CPU only)",
					h.obs().spelling(),
					self.preview_world.len(),
					p.dim()
				);
			}
			p.apply_frame(&self.preview_world, q, &mut pv).unwrap_or_else(|e| panic!("CTRL-110 mlp head: {e}"));
		}
		let ctx = crate::mlp_obs::ObsCtx { preview: &pv, vel, rot: q.map(crate::ref_preview::rot_matrix), uprev: &uprev, anchor };
		let mut ex = std::mem::take(&mut self.mlp_extra);
		h.obs().extras_into(&ctx, &mut ex).unwrap_or_else(|e| panic!("CTRL-110 mlp head: {e}"));
		self.mlp_extra = ex;
		self.preview_frame = pv;
	}

	/// The installed MLP head (None = the WNN).
	pub(crate) fn mlp_head_ref(&self) -> Option<&crate::mlp_head::MlpHead>
	{
		self.mlp.as_ref()
	}

	/// Borrow of the last compute_features output (no clone) — the calibration
	/// sampler reads it once per step.
	pub(crate) fn last_feature_vector_ref(&self) -> &[f32]
	{
		&self.last_feature_vector
	}

	/// Action-repeat N (arm R; uniform across a population). The GPU score /
	/// train / record hosts read it so the kernels mirror step()'s decision mask.
	/// CTRL-170: the decode coin index the NEXT decision will read (= the physical step index).
	pub(crate) fn decode_step_now(&self) -> u32
	{
		self.decode_step
	}

	pub(crate) fn action_repeat_n(&self) -> usize
	{
		self.action_repeat
	}

	/// Memory mode + derived neutral (ABI 12; uniform across a population).
	/// The GPU hosts read these so the kernels decode/nudge in the same mode.
	pub(crate) fn memory_mode_u8(&self) -> u8
	{
		self.memory_mode
	}
	pub(crate) fn output_decode_u8(&self) -> u8
	{
		self.output_decode
	}
	pub(crate) fn neutral_f32(&self) -> f32
	{
		self.neutral
	}

	/// Plain-Rust constructor twin of the pymethod `new` (house pattern: String
	/// errors keep cargo tests off the libpython link path — the GPU rollout
	/// parity suite builds controllers through THIS). The pymethod is a thin
	/// wrapper mapping to PyValueError.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn new_core(
		num_motors: usize,
		levels_per_motor: usize,
		bits_per_feature: usize,
		input_window_k: usize,
		state_neurons: usize,
		state_bits_per_neuron: usize,
		output_bits_per_neuron: usize,
		thresholds: Vec<f32>,
		state_connections: Vec<i64>,
		output_connections: Vec<i64>,
		delta_control: bool,
		delta_max: f32,
		delta_leak: f32,
		delta_gamma: f32,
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
		action_repeat: usize,
		memory_mode: u8,
		// Output decode TOPOLOGY, orthogonal to memory_mode (03/08/2026).
		// None => bank_decode::default_output_decode(memory_mode), i.e. exactly the
		// pre-flag behaviour, so every cohort measured before this reproduces.
		output_decode: Option<u8>,
		// L1 (06/08/2026): d̂ disturbance-estimate features. `dhat_b` is the plant's
		// control effectiveness [b_roll, b_pitch, b_yaw] from calibrate_control_gains_rs
		// — the SAME derivation the mpcof teacher uses. None ⇒ feature OFF (3 fewer
		// features), which is the parity anchor for every pre-L1 run.
		dhat_b: Option<[f64; 3]>,
		dhat_l_gain: f32,
		dhat_ff: bool,
		dhat_ff_clamp: f32,
		// Scope C stage 1 vertical channel (all false ⇒ pre-stage-1 layout).
		obs_collective_cmd: bool,
		obs_alt_err: bool,
		obs_vz: bool,
		// Scope C stage 2 horizontal channel (both false ⇒ stage-1 layout).
		obs_pos_err_xy: bool,
		obs_vel_xy: bool,
		// ARM D (14/08/2026): output layer samples the FULL K-frame window (the
		// same [oldest..newest, front-zero-padded] layout the state layer reads)
		// instead of frame t-0 only. Requires sn=0 — the EDRA/state-solve paths
		// assume the [current frame | state] output layout and are not taught
		// the wide one; arm D is DEFINED at sn=0, so refuse rather than half-support.
		output_full_window: bool,
		// FRAME STRIDE (15/08/2026, Luiz). Decimate the K-window so it spans
		// stride*K steps instead of K: at dt=1ms, k=4/stride=1 is a 4 ms lookback
		// in which t-1 barely differs from t-0 (the rate gyro already carries that
		// derivative), while stride=10 gives 40 ms — long enough for history to
		// be NEW information. SAMPLE-AND-HOLD semantics: the NEWEST slot always
		// holds the CURRENT frame (reactivity is never traded away), and the ring
		// SHIFTS once every `stride` pushes, so slot k-2 is 0..stride-1 pushes old,
		// k-3 is stride..2*stride-1, etc. stride<=1 ⇒ bit-identical legacy.
		frame_stride: usize,
	) -> Result<Self, String>
	{
		// H3 needs exactly 4 control banks [T, τ_roll, τ_pitch, τ_yaw] → 4 motors.
		if decouple_outputs && num_motors != 4
		{
			return Err(
				"decouple_outputs requires num_motors == 4 (T + 3 torques → 4 motors)".to_string(),
			);
		}
		crate::cell_mode::validate_mode(memory_mode)?;
		if frame_stride == 0
		{
			return Err("frame_stride must be >= 1 (1 = every step, the legacy window)".to_string());
		}
		if output_full_window && state_neurons > 0
		{
			return Err(format!(
				"output_full_window requires state_neurons == 0 (arm D is single-layer); got sn={state_neurons}"));
		}
		// L1: the observer divides the model residual by b per axis, so a zero/NaN b
		// is fatal — reject at construction rather than emit silent garbage features.
		if let Some(b) = dhat_b
		{
			if b.iter().any(|x| !x.is_finite() || x.abs() < 1e-9)
			{
				return Err(format!(
					"obs_dhat: control-effectiveness b must be finite and non-zero per axis, got {b:?}"
				));
			}
			// The '+' mixer this inverts is quad-only (u_roll=(m3−m1)/2, etc.).
			if num_motors != 4
			{
				return Err(format!(
					"obs_dhat requires num_motors == 4 (the '+' mixer inverse), got {num_motors}"
				));
			}
			// The observer reads the throttle accumulator as its applied action; under
			// decouple_outputs the banks are CONTROLS, not motors, so the mixer inverse
			// would be applied to the wrong quantity.
			if decouple_outputs
			{
				return Err(
					"obs_dhat is incompatible with decouple_outputs (banks are \
					controls, not motors — the mixer inverse does not apply)"
						.to_string(),
				);
			}
		}
		let output_decode =
			output_decode.unwrap_or_else(|| ram_core::bank_decode::default_output_decode(memory_mode));
		ram_core::bank_decode::validate_output_decode(output_decode, memory_mode)?;
		// The antagonist decode splits each motor's levels into halves (E | I), so it
		// needs an EVEN levels_per_motor whatever the cell format — odd L drifts the
		// neutral off 0.5. Keyed on topology now, not on BINARY.
		if output_decode == ram_core::bank_decode::DECODE_ANTAGONIST && levels_per_motor % 2 != 0
		{
			return Err(format!(
				"BINARY needs an even levels_per_motor (antagonist E/I halves), got {levels_per_motor}"
			));
		}
		// num_features = base 9 + enabled extras (canonical order). All-off ⇒ 9.
		// Per-axis features carry 3 channels (roll/pitch/yaw) or 2 when yaw is dropped.
		let peraxis_n = if obs_peraxis_yaw { 3 } else { 2 };
		let num_extra = (obs_tilt_p as usize) + (obs_tilt_i as usize)
			+ (obs_peraxis_p as usize) * peraxis_n + (obs_peraxis_i as usize) * peraxis_n
			+ (obs_pwm as usize) * num_motors
			+ (obs_yaw_err as usize) + (obs_yaw_err_i as usize)  // clean scalar yaw channel
			+ (dhat_b.is_some() as usize) * 3                    // L1: d̂ roll/pitch/yaw
			+ (obs_collective_cmd as usize) + (obs_alt_err as usize) + (obs_vz as usize)
			// Scope C stage 2: x and y are the same physics rotated 90° on a
			// symmetric quad, so each flag carries BOTH axes — a controller with
			// e_x but not e_y would be asymmetric in a way no airframe justifies.
			+ (obs_pos_err_xy as usize) * 2 + (obs_vel_xy as usize) * 2;
		let num_features = NUM_FEATURES + num_extra;
		// One integral accumulator per enabled "_i" feature (tilt_i + peraxis_n×peraxis_i + yaw_err_i).
		let num_integral =
			(obs_tilt_i as usize) + (obs_peraxis_i as usize) * peraxis_n + (obs_yaw_err_i as usize);
		let expected_thresholds = num_features * bits_per_feature;
		if thresholds.len() != expected_thresholds
		{
			return Err(format!(
				"thresholds length {} != num_features * bits_per_feature = {} ({} base + {} extra features)",
				thresholds.len(), expected_thresholds, NUM_FEATURES, num_extra
			));
		}
		let expected_state_conn = state_neurons * state_bits_per_neuron;
		if state_connections.len() != expected_state_conn
		{
			return Err(format!(
				"state_connections length {} != state_neurons * state_bits_per_neuron = {}",
				state_connections.len(),
				expected_state_conn
			));
		}
		let num_output_neurons = num_motors * levels_per_motor;
		let expected_output_conn = num_output_neurons * output_bits_per_neuron;
		if output_connections.len() != expected_output_conn
		{
			return Err(format!(
				"output_connections length {} != num_motors * levels_per_motor * output_bits_per_neuron = {}",
				output_connections.len(), expected_output_conn
			));
		}
		let output_widths = crate::output_widths::output_widths_of(&output_connections, output_bits_per_neuron)?;

		Ok(Self {
			num_motors,
			levels_per_motor,
			bits_per_feature,
			input_window_k,
			memory_mode,
			output_decode,
			neutral: crate::cell_mode::neutral_decode_for(memory_mode, output_decode),
			state_neurons,
			state_bits_per_neuron,
			state_memory: SparseLayerMemory::new_with_default(
				state_neurons,
				state_bits_per_neuron,
				CellMode::of(memory_mode).default_cell(UnwrittenLean::True),
			),
			state_connections,
			output_bits_per_neuron,
			output_memory: SparseLayerMemory::new_with_default(
				num_output_neurons,
				output_bits_per_neuron,
				CellMode::of(memory_mode).default_cell(UnwrittenLean::True),
			),
			output_connections,
			output_widths,
			thresholds,
			prev_state: vec![0u8; state_neurons],
			input_history: VecDeque::with_capacity(input_window_k),
			last_output_cells: vec![0u8; num_output_neurons],
			pwm_feat_override: None,
			dhat_feat_override: None,
			last_state_layer_input: Vec::new(),
			last_output_layer_input: Vec::new(),
			delta_control,
			delta_max,
			delta_max_yaw: None,
			delta_leak,
			delta_leak_yaw: None,
			delta_gamma: if delta_gamma > 0.0 { delta_gamma } else { 1.0 },
			delta_label_scale: 1.0,
			dagger_label_delta: false,
			// Accumulator neutral: hover 0.5 per motor, OR (decouple) T→0.5, torques→0.
			pwm: (0..num_motors)
				.map(|m| {
					if decouple_outputs && m >= 1
					{
						0.0
					}
					else
					{
						0.5
					}
				})
				.collect(),
			pwm_prev: (0..num_motors)
				.map(|m| {
					if decouple_outputs && m >= 1
					{
						0.0
					}
					else
					{
						0.5
					}
				})
				.collect(),
			obs_tilt_p,
			obs_tilt_i,
			obs_peraxis_p,
			obs_peraxis_i,
			obs_peraxis_yaw,
			obs_pwm,
			obs_yaw_err,
			obs_yaw_err_i,
			integral_leak,
			yaw_integral_leak: integral_leak,
			integral_scale,
			dt,
			decouple_outputs,
			ctbr: None,
			#[cfg(test)]
			ctbr_inject: None,
			cascade_obs: None,
			num_features,
			integral_acc: vec![0.0f32; num_integral],
			yaw_heading: 0.0,
			yaw_from_att_est: false,
			yaw_heading_override: None,
			pending_init_yaws: Vec::new(),
			last_feature_vector: vec![0.0f32; num_features],
			// Action-repeat: N<1 makes no sense; normalize to 1 (= no repeat).
			action_repeat: action_repeat.max(1),
			step_counter: 0,
			last_pwm: (0..num_motors)
				.map(|m| {
					if decouple_outputs && m >= 1
					{
						0.0
					}
					else
					{
						0.5
					}
				})
				.collect(),
			pwm_applied: (0..num_motors)
				.map(|m| {
					if decouple_outputs && m >= 1
					{
						0.0
					}
					else
					{
						0.5
					}
				})
				.collect(),
			// QSR/PLN stochastic decode: unseeded until set_decode_seed (the coin is
			// only read for is_stochastic modes, which the scorers always seed).
			decode_run_seed: 0,
			decode_step: 0,
			// CTRL-84 (ABI 71): no MLP head = the WNN lookup (bit-identical).
			mlp: None,
			mlp_out: vec![0.0f32; num_motors],
			preview_world: Vec::new(),
			preview_frame: Vec::new(),
			mlp_extra: Vec::new(),
			mlp_in: Vec::new(),
			mlp_action_override: None,
			explore: None,
			bank_perturb: None,
			// L1 d̂ observer state. b is stored as f32 (the feature path is f32
			// throughout); the division guard mirrors the teacher's — a zero b axis
			// would make the estimate meaningless, so it is rejected at construction.
			dhat_b: dhat_b.map(|b| [b[0] as f32, b[1] as f32, b[2] as f32]),
			dhat_l_gain,
			dhat_ff,
			dhat_ff_clamp: if dhat_ff_clamp > 0.0
			{
				dhat_ff_clamp
			}
			else
			{
				0.30
			},
			dhat: [0.0f32; 3],
			dhat_last_gyro: [0.0f32; 3],
			dhat_have_last: false,
			dhat_lag_alpha: 0.0,
			dhat_lag_alpha_down: 0.0,
			obs_pwm_min: 0.0,
			dhat_ua: [0.0f32; 8],
			dhat_ua_seeded: false,
			act_have_last: false,
			obs_pwm_force_command: false,
			// Scope C stage 1 vertical channel.
			obs_collective_cmd,
			obs_alt_err,
			obs_vz,
			obs_pos_err_xy,
			obs_vel_xy,
			output_full_window,
			frame_stride,
			target_levels: levels_per_motor,
			frame_pushes: 0,
			vert_obs: [0.0f32; 3],
			horiz_obs: [0.0f32; 4],
			att_est: None,
			vote_tally: None,
			att_bias: None,
			track_obs: crate::track_obs::TrackObs::OFF,
			tail_extra: crate::tail_extra::TailExtra::default(),
			ref_obs: [0.0f32; 4],
			tilt_ref_err: None,
			yaw_trim_err: None,
			yaw_trim_p: None,
			yaw_trim_ff: None,
			yaw_lead: None,
			collective_anchor: 0.5,
		})
	}

	// ---- GPU-train parity helpers (pub(crate); used by metal_controller's
	//      run_controller_train_parity_test to compare against the CPU reference) ----

	/// CPU reference: the LIVE production output trainer (split_retrain_output).
	pub(crate) fn split_retrain_output_pub(
		&mut self,
		gyros: &[Vec<[f32; 3]>],
		accels: &[Vec<[f32; 3]>],
		targets: &[Vec<[f32; 3]>],
		pid_pwms: &[Vec<[f32; 4]>],
		replay_obs: Option<&[ReplayObs]>,
		selective: bool,
	) -> usize
	{
		self.split_retrain_output(gyros, accels, targets, pid_pwms, replay_obs, selective)
	}

	/// Plant a STATE cell (so state_active varies → exercises the selective gate).
	pub(crate) fn plant_state_cell(&self, neuron: usize, addr: u64, v: u8)
	{
		self.state_memory.write_cell(neuron, addr, v, true);
	}

	/// Apply a trained OUTPUT cell (used by the GPU split_train_loop wrapper to
	/// write train_seeded's results back, so the next round seeds from them).
	pub(crate) fn set_output_cell(&self, neuron: usize, addr: u64, v: u8)
	{
		self.output_memory.write_cell(neuron, addr, v, true);
	}

	/// CPU reference for the GPU plant-latch parity (P4): runs split_plant_latch and
	/// returns the neuron it planted (or None). Mutates state_memory.
	pub(crate) fn split_plant_latch_pub(
		&self,
		bit: usize,
		high_on: bool,
		sif: &[u32],
		sil: usize,
	) -> Option<usize>
	{
		self.split_plant_latch(bit, high_on, &vec![false; self.state_neurons], sif, sil)
	}

	/// CPU reference for the GPU plant-counter parity (P4): runs split_install_counter
	/// and returns the planted chain (or None). Mutates state_memory.
	pub(crate) fn split_install_counter_pub(
		&self,
		trigger: usize,
		max_levels: usize,
		sif: &[u32],
		sil: usize,
	) -> Option<Vec<usize>>
	{
		self.split_install_counter(
			trigger,
			max_levels,
			&vec![false; self.state_neurons],
			sif,
			sil,
		)
	}

	/// CPU reference for the GPU plant-counter-bidir parity (P4): runs
	/// split_install_counter_bidir and returns the planted levels (or None).
	pub(crate) fn split_install_counter_bidir_pub(
		&self,
		up: usize,
		dn: usize,
		n_levels: usize,
	) -> Option<Vec<usize>>
	{
		self.split_install_counter_bidir(up, dn, n_levels, &vec![false; self.state_neurons])
	}

	/// CPU reference for the GPU resolve-conflict parity (P5-integrate): runs
	/// split_resolve_conflict and returns (mode, neurons). Mutates state_memory.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn split_resolve_conflict_pub(
		&self,
		instances: &[usize],
		pwms: &[[f32; 4]],
		ep_of: &[usize],
		step_of: &[usize],
		ep_start: &[usize],
		sif: &[u32],
		sil: usize,
		candidate_bits: &[usize],
		clean_gain: f32,
		accum_corr: f32,
		used: &[bool],
	) -> (i64, Vec<usize>)
	{
		self.split_resolve_conflict(
			instances,
			pwms,
			ep_of,
			step_of,
			ep_start,
			sif,
			sil,
			candidate_bits,
			clean_gain,
			accum_corr,
			used,
		)
	}

	/// Effective state cell value (CPU read_cell, miss → EMPTY=2) — for the P4 parity
	/// comparison over the whole cell FUNCTION.
	pub(crate) fn state_cell(&self, neuron: usize, addr: u64) -> u8
	{
		self.state_memory.read_cell(neuron, addr)
	}

	/// All planted state cells (neuron → (addr, value)).
	pub(crate) fn state_entries(&self, neuron: usize) -> Vec<(u64, u8)>
	{
		self.state_memory.neuron_entries(neuron)
	}

	/// State-layer width. Needed to enumerate the state memory when fingerprinting the
	/// whole cell function (the bptt-window parity gate) without the caller having to
	/// re-derive the fixture's shape and drift from it.
	/// WNN-11: per output neuron, its real (unpadded) width (tests; Python reads the getter).
	#[cfg(test)]
	pub(crate) fn output_widths_ref(&self) -> &[u16]
	{
		&self.output_widths
	}

	pub(crate) fn state_neurons_pub(&self) -> usize
	{
		self.state_neurons
	}

	/// Total stored cells (state + output). Used by the batch scorer to size its
	/// clone chunks — a heavy mode (TERNARY accumulates ~30× QUAD's cells) must not
	/// deep-clone the whole population at once (the 15/07 40GB OOM).
	pub(crate) fn total_cells(&self) -> usize
	{
		self.state_memory.total_cells() + self.output_memory.total_cells()
	}

	/// Effective output cell value for (neuron, addr) — the CPU read_cell (miss →
	/// EMPTY=2), so the parity comparison is over the whole cell FUNCTION (a cell
	/// nudged back to 2 reads identically to an unvisited one).
	pub(crate) fn output_cell(&self, neuron: usize, addr: u64) -> u8
	{
		self.output_memory.read_cell(neuron, addr)
	}

	/// `output_cell` with a miss resolving to the memory's canonical default
	/// (BINARY FALSE writes are deleted on the CPU but kept by the GPU table).
	pub(crate) fn output_cell_or_default(&self, neuron: usize, addr: u64) -> u8
	{
		self.output_memory.read_cell_or_default(neuron, addr)
	}

	/// All trained output cells (neuron → (addr, value)), for enumerating the
	/// addresses the CPU touched.
	pub(crate) fn output_entries(&self, neuron: usize) -> Vec<(u64, u8)>
	{
		self.output_memory.neuron_entries(neuron)
	}

	/// CPU reference for the GPU controller_record parity (P2): returns
	/// (out_ins per record, pid pwm per record, state_ins FLAT, state_input_len).
	/// Rust-side views of the cached layer inputs / visited addresses. The
	/// #[pymethods] twins are private to the pyclass; record_ops needs them from
	/// Rust, and a borrow avoids rebuilding the Vec per step.
	pub(crate) fn last_state_layer_input_ref(&self) -> &[bool]
	{
		&self.last_state_layer_input
	}
	pub(crate) fn last_output_layer_input_ref(&self) -> &[bool]
	{
		&self.last_output_layer_input
	}
	pub(crate) fn last_state_addresses_pub(&self) -> Vec<(usize, u64)>
	{
		let mut v = Vec::with_capacity(self.state_neurons);
		if self.last_state_layer_input.is_empty()
		{
			return v;
		}
		for n in 0..self.state_neurons
		{
			let cs = n * self.state_bits_per_neuron;
			let ce = cs + self.state_bits_per_neuron;
			v.push((
				n,
				compute_address_sparse(
					&self.last_state_layer_input,
					&self.state_connections[cs..ce],
					self.state_bits_per_neuron,
				),
			));
		}
		v
	}
	pub(crate) fn last_output_addresses_pub(&self) -> Vec<(usize, u64)>
	{
		let num_out = self.num_motors * self.levels_per_motor;
		let mut v = Vec::with_capacity(num_out);
		if self.last_output_layer_input.is_empty()
		{
			return v;
		}
		for n in 0..num_out
		{
			let cs = n * self.output_bits_per_neuron;
			let ce = cs + self.output_bits_per_neuron;
			v.push((
				n,
				compute_address_sparse(
					&self.last_output_layer_input,
					&self.output_connections[cs..ce],
					self.output_bits_per_neuron,
				),
			));
		}
		v
	}

	pub(crate) fn split_record_pub(
		&mut self,
		gyros: Vec<Vec<[f32; 3]>>,
		accels: Vec<Vec<[f32; 3]>>,
		targets: Vec<Vec<[f32; 3]>>,
		pid_pwms: Vec<Vec<[f32; 4]>>,
		replay_obs: Option<&[ReplayObs]>,
	) -> (Vec<Vec<bool>>, Vec<[f32; 4]>, Vec<u32>, usize)
	{
		let (out_ins, pwms, _ep, _st, state_flat, state_len, _epl) =
			self.split_record(&gyros, &accels, &targets, &pid_pwms, replay_obs);
		(out_ins, pwms, state_flat, state_len)
	}
}

// =============================================================================
// AttitudeSim private helpers.
// =============================================================================

impl AttitudeSim
{
	/// The actuator between the command and the rotors: the clamp to [pwm_min, 1]
	/// (CTRL-86 S2; pwm_min = 0 is the ABI-64 clamp [0, 1]) then the motor lag (0.0 ⇒
	/// the clamped command unchanged, the bit-identical legacy path).
	fn actuate(&mut self, motor_pwm: [f32; 4]) -> [f32; 4]
	{
		// CTRL-89 (ABI 70): the control latency sits FIRST — between the controller's
		// command (which every controller has already recorded) and the actuator.
		let motor_pwm = if self.cmd_delay_steps > 0 { self.delay_command(motor_pwm) } else { motor_pwm };
		let cmd = motor_pwm.map(|p| p.clamp(self.pwm_min, 1.0));
		if let Some(d) = self.day.as_mut()
		{
			let down = if self.motor_settling_time_down_s > 0.0 { self.motor_settling_time_down_s } else { self.motor_settling_time_s };
			return d.actuate(cmd, (self.motor_settling_time_s, down), self.dt);
		}
		let lagged = self.apply_motor_lag(&cmd, 4);
		[lagged[0], lagged[1], lagged[2], lagged[3]]
	}

	/// CTRL-89: the command issued `cmd_delay_steps` steps ago (the episode's first command
	/// before then). The ring holds exactly `cmd_delay_steps` commands: read the oldest slot,
	/// overwrite it with this one, advance — a delay of exactly n steps.
	fn delay_command(&mut self, cmd: [f32; 4]) -> [f32; 4]
	{
		let n = self.cmd_delay_steps as usize;
		if !self.cmd_ring_init
		{
			for slot in self.cmd_ring[..n].iter_mut()
			{
				*slot = cmd;
			}
			self.cmd_ring_pos = 0;
			self.cmd_ring_init = true;
		}
		let pos = self.cmd_ring_pos as usize;
		let out = self.cmd_ring[pos];
		self.cmd_ring[pos] = cmd;
		self.cmd_ring_pos = if pos + 1 == n { 0 } else { (pos + 1) as u32 };
		out
	}

	/// CTRL-89 (ABI 70): this episode's control latency in physics steps (plant_jitter.rs
	/// validated it <= MAX_LATENCY_STEPS). Re-seeds the ring; 0 ⇒ no delay.
	pub(crate) fn set_control_latency_core(&mut self, steps: u32)
	{
		debug_assert!(steps <= crate::plant_jitter::MAX_LATENCY_STEPS);
		self.cmd_delay_steps = steps.min(crate::plant_jitter::MAX_LATENCY_STEPS);
		self.cmd_ring_pos = 0;
		self.cmd_ring_init = false;
	}

	/// CTRL-89: the configured control latency (steps). 0 = off.
	#[cfg(test)]
	pub(crate) fn control_latency_steps(&self) -> u32
	{
		self.cmd_delay_steps
	}

	/// CTRL-89 (ABI 70): fly the PLANT at the as-built inertia × s (joint diagonal scale).
	/// Absolute, not cumulative. Every model of the vehicle keeps its own nominal inertia.
	pub(crate) fn set_inertia_scale_core(&mut self, s: f32)
	{
		debug_assert!(s.is_finite() && s > 0.0);
		let n = self.inertia_nominal;
		self.inertia = [n[0] * s, n[1] * s, n[2] * s];
	}

	/// CTRL-89: the plant's current inertia diagonal (kg·m²).
	#[cfg(test)]
	pub(crate) fn plant_inertia(&self) -> [f32; 3]
	{
		self.inertia
	}

	/// TEST-ONLY: one actuator step (clamp + lag) without the physics.
	#[cfg(test)]
	pub(crate) fn actuate_for_test(&mut self, motor_pwm: [f32; 4]) -> [f32; 4]
	{
		self.actuate(motor_pwm)
	}

	/// CTRL-86 S1/S2: the spin-down settling time (0 ⇒ symmetric) and the idle floor
	/// (0 ⇒ none), for Rust hosts (PlantOpts::apply). The caller has validated them
	/// (ActuatorSpec::new). Like the lag they persist across `reset`.
	pub(crate) fn set_actuator_extras_core(&mut self, lag_down_s: f32, pwm_min: f32)
	{
		debug_assert!(lag_down_s.is_finite() && lag_down_s >= 0.0 && (0.0..1.0).contains(&pwm_min));
		self.motor_settling_time_down_s = lag_down_s;
		self.pwm_min = pwm_min;
		self.motor_filt = [0.0; 8];
		self.motor_filt_init = false;
	}

	/// CTRL-92 (ABI 72): the TRUE plant this episode flies, read-only — the privileged
	/// teacher's knowledge (privileged.rs). Call AFTER the episode's plant draw (mass,
	/// weather / wear, lag, inertia). Never read by any student or scorer path.
	pub(crate) fn true_plant(&self) -> crate::privileged::TruePlant
	{
		let (factor, ts) = match self.dist.as_ref()
		{
			Some(d) => (d.motor_asym, if d.torque_scale_jitter != 0.0 { self.torque_scale } else { [1.0; 3] }),
			None => ([1.0; 4], [1.0; 3]),
		};
		let truth = crate::privileged::TruePlant {
			factor: factor.map(|v| v as f64),
			mass: self.mass as f64,
			actuator: self.actuator(),
			inertia: self.inertia,
			torque_scale: ts.map(|v| v as f64),
			arm_length: self.arm_length,
			k_drag: self.k_drag,
			k_thrust: self.k_thrust as f64,
			gravity: self.gravity as f64,
		};
		// CTRL-219: with the day's motors; None ⇒ untouched.
		self.day.as_ref().map_or(truth, |d| d.plant.as_true_plant(truth))
	}

	/// The actuator this plant flies (lag up/down + idle floor) — what every twin of
	/// its filter is armed from.
	pub(crate) fn actuator(&self) -> crate::actuator_spec::ActuatorSpec
	{
		crate::actuator_spec::ActuatorSpec {
			lag_up_s: self.motor_settling_time_s,
			lag_down_s: self.motor_settling_time_down_s,
			pwm_min: self.pwm_min,
		}
	}

	/// ABI 32: rotor-drag setter for Rust hosts (PlantOpts::apply). The caller
	/// has validated k_d (PlantOpts::new); the pymethod twin validates itself.
	pub(crate) fn set_rotor_drag_core(&mut self, k_d: f32)
	{
		debug_assert!(k_d.is_finite() && k_d >= 0.0);
		self.rotor_drag = k_d;
	}

	/// CTRL-172 (report-only H2): multiply the plant AS ARMED for its episode by `r`
	/// (plant_rescale.rs). The rotor-lag filter state is kept (it was seeded at the arming); a
	/// symmetric lag (spin-down 0) becomes an explicit spin-down so the two factors may differ.
	pub(crate) fn rescale_plant_core(&mut self, r: &crate::plant_rescale::PlantRescale)
	{
		debug_assert!(r.validate().is_ok());
		self.mass *= r.mass;
		self.inertia = std::array::from_fn(|a| self.inertia[a] * r.inertia[a]);
		self.k_thrust *= r.thrust;
		self.k_drag *= r.k_drag;
		let up = self.motor_settling_time_s;
		let down = if self.motor_settling_time_down_s > 0.0 { self.motor_settling_time_down_s } else { up };
		if up > 0.0
		{
			self.motor_settling_time_s = up * r.lag_up;
			self.motor_settling_time_down_s = down * r.lag_down;
		}
		self.rotor_drag *= r.rotor_drag;
	}

	/// Body-frame torque vector from 4-motor PWM. See top-of-file convention.
	#[inline]
	/// Molchanov eq. (7) — first-order motor lag, applied to the COMMANDED
	/// rotor speeds before they reach the plant. Returns the input unchanged
	/// when lag is off (T ≤ 0), which is the bit-identical legacy path.
	///
	/// `T ≥ 4·dt` is the paper's own admissibility condition; below it the
	/// coefficient exceeds 1 and the filter overshoots instead of lagging, so a
	/// too-small T is clamped to 4·dt rather than silently producing garbage.
	fn apply_motor_lag(&mut self, cmd: &[f32], n: usize) -> [f32; 8]
	{
		let mut out = [0.0f32; 8];
		out[..n].copy_from_slice(&cmd[..n]);
		let tt = self.motor_settling_time_s;
		if tt <= 0.0
		{
			return out; // OFF — bit-identical legacy path
		}
		// == dt/τ, τ = T/4. CTRL-86 S1: α_down = α_up when symmetric (the ABI-64 update).
		let (a_up, a_down) = self.actuator().alphas(self.dt);
		if !self.motor_filt_init
		{
			// Seed at the commanded value on the first step of an episode: the
			// vehicle is already flying at that throttle, so there is no
			// spin-up transient to model.
			self.motor_filt[..n].copy_from_slice(&cmd[..n]);
			self.motor_filt_init = true;
		}
		for m in 0..n
		{
			self.motor_filt[m] = crate::actuator_spec::lag_step(self.motor_filt[m], cmd[m], a_up, a_down);
			out[m] = self.motor_filt[m];
		}
		out
	}

	/// STAGE 1+2 translation: the thrust vector, rotated into the world frame,
	/// minus gravity — semi-implicit Euler at dt, OUTSIDE the attitude RK4
	/// (translation is far slower than the 1 kHz step and never feeds back into
	/// rotation; see docs/scope_c_stage2_chunk_b_teacher.md decision 2).
	///
	/// ΣT mirrors the torque path's thrust model exactly — D3 per-motor
	/// asymmetry included when disturbances are active — and consumes the LAGGED
	/// pwm, same as torque.
	///
	/// The body-z axis expressed in world coordinates is the THIRD COLUMN of R:
	///   R13 = 2(qx·qz + qw·qy)      → world x
	///   R23 = 2(qy·qz − qw·qx)      → world y
	///   R33 = 1 − 2(qx² + qy²)      → world z
	/// so a = (ΣT/m)·[R13, R23, R33] − [0, 0, g]. All three components are
	/// UNCLAMPED: an inverted vehicle's thrust genuinely pushes it downward, and
	/// a tilted one genuinely accelerates sideways — that sideways term IS the
	/// horizontal control authority stage 2's position loop inverts.
	///
	/// STAGE-1 BIT-IDENTITY: R33 is algebraically unchanged, and at zero roll/
	/// pitch R13 = R23 = 0, so a stage-1 episode that never tilts sees exactly
	/// the vertical dynamics it saw before. (Pinned by
	/// stage2_horizontal_is_inert_without_tilt.)
	fn step_translation(&mut self, pwm: [f32; 4])
	{
		let asym = self.dist.map_or([1.0f32; 4], |d| d.motor_asym);
		let total_thrust = match self.day.as_ref()
		{
			None => self.k_thrust
			* (asym[0] * pwm[0] * pwm[0]
				+ asym[1] * pwm[1] * pwm[1]
				+ asym[2] * pwm[2] * pwm[2]
				+ asym[3] * pwm[3] * pwm[3]),
			Some(_) =>
			{
				let f = self.day_forces(pwm, asym).0;
				f[0] + f[1] + f[2] + f[3]
			}
		};
		let (qw, qx, qy, qz) = (self.q[0], self.q[1], self.q[2], self.q[3]);
		let r13 = 2.0 * (qx * qz + qw * qy);
		let r23 = 2.0 * (qy * qz - qw * qx);
		let r33 = 1.0 - 2.0 * (qx * qx + qy * qy);
		let a_over_m = total_thrust / self.mass;
		if self.rotor_drag != 0.0
		{
			// ABI 32 rotor drag: f_body = −k_d·(v_bx, v_by, 0) per unit mass, rotated
			// back to the world frame. Guarded so k_d = 0 keeps the legacy float ops.
			let vb = rotate_world_to_body(self.q, [self.vx, self.vy, self.vz]);
			let kd = self.day.as_ref().map_or([self.rotor_drag; 2], |d| d.plant.drag.map(|f| self.rotor_drag * f));
			let db = [-kd[0] * vb[0], -kd[1] * vb[1], 0.0];
			let dw = rotate_body_to_world(self.q, db);
			self.spec_force_body = [db[0], db[1], a_over_m];
			let az = a_over_m * r33 + dw[2] - self.gravity;
			self.vz += az * self.dt;
			self.z += self.vz * self.dt;
			self.vx += (a_over_m * r13 + dw[0]) * self.dt;
			self.x += self.vx * self.dt;
			self.vy += (a_over_m * r23 + dw[1]) * self.dt;
			self.y += self.vy * self.dt;
			return;
		}
		self.spec_force_body = [0.0, 0.0, a_over_m];
		let az = a_over_m * r33 - self.gravity;
		self.vz += az * self.dt;
		self.z += self.vz * self.dt;
		self.vx += a_over_m * r13 * self.dt;
		self.x += self.vx * self.dt;
		self.vy += a_over_m * r23 * self.dt;
		self.y += self.vy * self.dt;
	}

	fn body_torque(&self, pwm: [f32; 4]) -> [f32; 3]
	{
		// Per-motor thrust (N), quadratic in PWM.
		let t0 = self.k_thrust * pwm[0] * pwm[0];
		let t1 = self.k_thrust * pwm[1] * pwm[1];
		let t2 = self.k_thrust * pwm[2] * pwm[2];
		let t3 = self.k_thrust * pwm[3] * pwm[3];
		let l = self.arm_length;
		let k = self.k_drag;
		// roll  (about +x): -L*T1 + L*T3   (right motor → -x torque; left motor → +x torque)
		// pitch (about +y): -L*T0 + L*T2   (front motor → -y; rear motor → +y)
		// yaw   (about +z): +k(T0 - T1 + T2 - T3)
		[l * (-t1 + t3), l * (-t0 + t2), k * (t0 - t1 + t2 - t3)]
	}

	/// W2 D3 twin of body_torque: per-motor thrust = (k_thrust × asym_i) × pwm².
	/// Kept SEPARATE from body_torque so the clean path stays bit-identical
	/// (no ×1.0 passes through the hot loop). Same torque combination.
	#[inline]
	fn body_torque_asym(&self, pwm: [f32; 4], asym: [f32; 4]) -> [f32; 3]
	{
		let t0 = self.k_thrust * asym[0] * pwm[0] * pwm[0];
		let t1 = self.k_thrust * asym[1] * pwm[1] * pwm[1];
		let t2 = self.k_thrust * asym[2] * pwm[2] * pwm[2];
		let t3 = self.k_thrust * asym[3] * pwm[3] * pwm[3];
		let l = self.arm_length;
		let k = self.k_drag;
		[l * (-t1 + t3), l * (-t0 + t2), k * (t0 - t1 + t2 - t3)]
	}

	/// CTRL-219: per motor (thrust, reaction torque over k_drag) at rotor speeds `w`; `asym` = the call's wear, in both.
	fn day_forces(&self, w: [f32; 4], asym: [f32; 4]) -> ([f32; 4], [f32; 4])
	{
		let p = &self.day.as_ref().expect("armed").plant;
		let t: [f32; 4] = std::array::from_fn(|m| self.k_thrust * asym[m] * w[m] * w[m]);
		(std::array::from_fn(|m| t[m] * p.thrust[m]), std::array::from_fn(|m| t[m] * p.torque[m]))
	}

	/// CTRL-219: the motors' torque about a centre of gravity off their centre by (cx, cy): −c × F on top of the '+' mixer.
	fn day_torque(&self, w: [f32; 4], asym: [f32; 4]) -> [f32; 3]
	{
		let (f, r) = self.day_forces(w, asym);
		let c = self.day.as_ref().expect("armed").plant.cog;
		let total = f[0] + f[1] + f[2] + f[3];
		let l = self.arm_length;
		[l * (-f[1] + f[3]) - c[1] * total, l * (-f[0] + f[2]) + c[0] * total, self.k_drag * (r[0] - r[1] + r[2] - r[3])]
	}

	/// Compute (dω/dt, dq/dt) given (omega, q, body_torque).
	///   dω/dt = I⁻¹ (τ - ω × (I ω))         (Euler's equation, diag I)
	///   dq/dt = 0.5 q ⊗ [0, ω]
	#[inline]
	fn derivatives(&self, omega: [f32; 3], q: [f32; 4], torque: [f32; 3]) -> ([f32; 3], [f32; 4])
	{
		let i = self.inertia;
		let i_omega = [omega[0] * i[0], omega[1] * i[1], omega[2] * i[2]];
		let coriolis = cross3(omega, i_omega);
		let net_torque = [
			torque[0] - coriolis[0],
			torque[1] - coriolis[1],
			torque[2] - coriolis[2],
		];
		let domega_dt = [
			net_torque[0] / i[0],
			net_torque[1] / i[1],
			net_torque[2] / i[2],
		];

		let omega_q = [0.0, omega[0], omega[1], omega[2]];
		let dq_dt_raw = q_multiply(q, omega_q);
		let dq_dt = q_scale(dq_dt_raw, 0.5);

		(domega_dt, dq_dt)
	}
}

// =============================================================================
// WnnController
// =============================================================================

/// Per-step observation streams a REPLAY trainer must re-apply before it rebuilds
/// each step's frame. Recorded at rollout (TrajectoryRs.vert_obs / horiz_obs —
/// exactly what set_vertical_obs / set_horizontal_obs held when the student
/// stepped), sliced like gyros. Without this the replay reads the controller's
/// LAST live value for every record (the stale-altitude-features bug, found
/// 11/09/2026: every altitude-regimen run since 12/08 trained its vertical bits at
/// the address of the last rollout step of the round). Same shape as DOB Fix A's
/// applied-pwm stream: fail LOUDLY when a controller that has the features on
/// replays without it.
#[pyclass]
#[derive(Clone, Debug, Default)]
pub struct ReplayObs
{
	pub vert: Vec<[f32; 3]>,  // (collective_cmd, alt_err, vz) per step
	pub horiz: Vec<[f32; 4]>, // (err_x, err_y, vx, vy) per step
	// obs_pwm replay fix (13/09/2026): the pwm FEATURE VALUE compute_features(t)
	// produced at rollout — the accumulator's deviation from its bank anchor
	// (pwm − bank_anchor, control space under decouple), NOT the raw accumulator:
	// under --translation the per-episode collective jitter moves the anchor by
	// ±10% while the student's own deviation is ±0.01–0.05, so a raw feature
	// encodes "which episode" and splits the memory by context (measured: hits
	// per step 1–6/256 vs 14–25 for the control). The replay never runs
	// decode_outputs and never re-sets the anchor, so the value is recorded
	// ready-made and applied as an override (apply_replay_obs); deploy computes
	// the same expression live. Recorded from the same code path ⇒ bit-identical.
	pub pwm_dev: Vec<[f32; 4]>,
	// ABI 32 (obs_att_estimator): the body "up" the attitude estimator produced
	// at rollout, per step (WnnController::att_up_obs, recorded right after the
	// step). The replay has no live filter, so it applies this as an override
	// (apply_replay_obs). Empty on a trajectory without the estimator.
	pub att_up: Vec<[f32; 3]>,
	// CTRL-38 (ABI 41): the cascade blocks' values compute_features produced at
	// rollout, per step — [rate I/i_limit ×3, d̂ ×3] (WnnController::cascade_obs_last,
	// recorded right after the step). The replay has neither the flown inner loop nor
	// the flown commands, so it applies these as an override (apply_replay_obs).
	// Empty on a trajectory without the blocks.
	pub cascade: Vec<[f32; 6]>,
	// CTRL-40 (ABI 43): the motor-level d̂ (obs_dhat) values compute_features produced
	// at rollout, per step (WnnController::dhat_estimate right after the step). The
	// replay applies them as an override, so neither the CPU split nor the Metal
	// train/record kernels re-run the observer on a stream they cannot reproduce.
	// Empty on a trajectory without the observer.
	pub dhat: Vec<[f32; 3]>,
	// CTRL-46 (ABI 46): the Mahony-bias prediction [abp_r, abp_p] compute_features
	// produced at rollout, per step (WnnController::att_bias_last, read right AFTER the
	// step). The predictor's state lives in the rollout, so a replay applies it as an
	// override. Empty on a trajectory without the block.
	pub att_bias: Vec<[f32; 2]>,
	// ABI 55 (obs_yaw_from_att_est): the anchored yaw heading compute_features used at
	// rollout, per step (WnnController::yaw_heading_est, read right AFTER the step). The
	// replay has no live Mahony quaternion, so it applies this verbatim. Empty otherwise.
	pub yaw_heading: Vec<f32>,
	// ABI 62 (CTRL-69 a4): the rate-error block's three filtered values compute_features
	// produced at rollout, per step (WnnController::cascade_rate_err_last, read right
	// AFTER the step). The replay has no flown rate loop and no filter history, so it
	// applies them as an override. Empty on a trajectory without the block.
	pub rate_err: Vec<[f32; 3]>,
	// ABI 101 (CTRL-155 A2): the previous-setpoint block's four values compute_features
	// produced at rollout, per step (WnnController::cascade_sp_prev_last, read right AFTER
	// the step). The replay has no flown decode, so it applies them as an override. Empty on
	// a trajectory without the block.
	pub sp_prev: Vec<[f32; 4]>,
	// CTRL-101 (ABI 78): the tracking-reference observation [ev_x, ev_y, ar_x, ar_y] the
	// rollout fed, per step (WnnController::ref_obs, read right AFTER the step). Empty
	// unless a tracking row is on.
	pub ref_obs: Vec<[f32; 4]>,
}

#[pymethods]
impl ReplayObs
{
	#[new]
	#[pyo3(signature = (vert, horiz, pwm_dev = vec![], att_up = vec![], cascade = vec![], dhat = vec![], att_bias = vec![], yaw_heading = vec![], rate_err = vec![], ref_obs = vec![], sp_prev = vec![]))]
	fn new(
		vert: Vec<[f32; 3]>,
		horiz: Vec<[f32; 4]>,
		pwm_dev: Vec<[f32; 4]>,
		att_up: Vec<[f32; 3]>,
		cascade: Vec<[f32; 6]>,
		dhat: Vec<[f32; 3]>,
		att_bias: Vec<[f32; 2]>,
		yaw_heading: Vec<f32>,
		rate_err: Vec<[f32; 3]>,
		ref_obs: Vec<[f32; 4]>,
		sp_prev: Vec<[f32; 4]>,
	) -> Self
	{
		Self { vert, horiz, pwm_dev, att_up, cascade, dhat, att_bias, yaw_heading, rate_err, ref_obs, sp_prev }
	}
}

impl ReplayObs
{
	/// The window [start, end) of a trajectory's streams, or None when the
	/// trajectory predates the vertical/horizontal fields (the guard then
	/// decides). `pwm_dev` may be shorter on a trajectory that predates it —
	/// the guard refuses that only when obs_pwm is on.
	pub fn slice(
		vert: &[[f32; 3]],
		horiz: &[[f32; 4]],
		pwm_dev: &[[f32; 4]],
		att_up: &[[f32; 3]],
		start: usize,
		end: usize,
	) -> Option<Self>
	{
		if vert.len() >= end && horiz.len() >= end
		{
			let pwm_dev = if pwm_dev.len() >= end { pwm_dev[start..end].to_vec() } else { Vec::new() };
			let att_up = if att_up.len() >= end { att_up[start..end].to_vec() } else { Vec::new() };
			Some(Self {
				vert: vert[start..end].to_vec(),
				horiz: horiz[start..end].to_vec(),
				pwm_dev,
				att_up,
				cascade: Vec::new(),
				dhat: Vec::new(),
				att_bias: Vec::new(),
				yaw_heading: Vec::new(),
				rate_err: Vec::new(),
				ref_obs: Vec::new(),
				sp_prev: Vec::new(),
			})
		}
		else
		{
			None
		}
	}

	/// CTRL-38: attach the window [start, end) of a trajectory's cascade stream
	/// (left empty when the trajectory has none — the guard then decides).
	pub fn with_cascade(mut self, cascade: &[[f32; 6]], start: usize, end: usize) -> Self
	{
		if cascade.len() >= end
		{
			self.cascade = cascade[start..end].to_vec();
		}
		self
	}

	/// ABI 62: attach the window [start, end) of a trajectory's rate-error stream.
	pub fn with_rate_err(mut self, rate_err: &[[f32; 3]], start: usize, end: usize) -> Self
	{
		if rate_err.len() >= end
		{
			self.rate_err = rate_err[start..end].to_vec();
		}
		self
	}

	/// ABI 101 (CTRL-155 A2): attach the window [start, end) of a trajectory's sp_prev stream.
	pub fn with_sp_prev(mut self, sp_prev: &[[f32; 4]], start: usize, end: usize) -> Self
	{
		if sp_prev.len() >= end
		{
			self.sp_prev = sp_prev[start..end].to_vec();
		}
		self
	}

	/// CTRL-101: attach the window [start, end) of a trajectory's reference stream.
	pub fn with_ref_obs(mut self, ref_obs: &[[f32; 4]], start: usize, end: usize) -> Self
	{
		if ref_obs.len() >= end
		{
			self.ref_obs = ref_obs[start..end].to_vec();
		}
		self
	}

	/// CTRL-46: attach the window [start, end) of a trajectory's bias-prediction stream.
	pub fn with_att_bias(mut self, att_bias: &[[f32; 2]], start: usize, end: usize) -> Self
	{
		if att_bias.len() >= end
		{
			self.att_bias = att_bias[start..end].to_vec();
		}
		self
	}

	/// ABI 55: attach the window [start, end) of a trajectory's Mahony-heading stream.
	pub fn with_yaw_heading(mut self, yaw_heading: &[f32], start: usize, end: usize) -> Self
	{
		if yaw_heading.len() >= end
		{
			self.yaw_heading = yaw_heading[start..end].to_vec();
		}
		self
	}

	/// CTRL-40: attach the window [start, end) of a trajectory's motor d̂ stream.
	pub fn with_dhat(mut self, dhat: &[[f32; 3]], start: usize, end: usize) -> Self
	{
		if dhat.len() >= end
		{
			self.dhat = dhat[start..end].to_vec();
		}
		self
	}
}

/// A layer's cells in CANONICAL (neuron, address) order. SparseLayerMemory::export
/// walks the hash maps in slot order, which depends on each map's capacity history
/// (a cell inserted then deleted grows the table), so two memories with identical
/// cells could export in different orders — and GA-Memory's mutate_values keys its
/// draws by universe POSITION. Found 05/11/2026: the CPU and GPU bptt walks leave
/// identical cells but different histories, so the MEMORY stage flipped different
/// cells. (neuron, address) keys are unique, so the unstable sort is exact.
fn canonical_export(mem: &SparseLayerMemory) -> Vec<(usize, u64, u8)>
{
	use rayon::prelude::*;
	let mut v = mem.export();
	v.par_sort_unstable_by_key(|&(n, a, _)| (n, a));
	v
}

/// Stateful WNN controller. One per drone / one per training episode.
///
/// Input pipeline per step:
///   sensors (9 floats) → thermometer-encode against per-feature thresholds
///   → push into K-step sliding window → concat with QSR-graded recurrent
///   state bits → state-layer forward → next state buffer → output-layer
///   forward → Strategy-5 decode → 4 motor PWMs in [0, 1].
///
/// Memory cells are stored in SparseLayerMemory (the same primitive used
/// by IDS training). A freshly-constructed controller has empty memory →
/// every neuron returns the EMPTY default (WEAK_FALSE = 1) → Strategy-5
/// produces a deterministic mid-throttle output. Training fills the
/// memories via write_state_cell / write_output_cell.
#[pyclass]
#[derive(Clone)]
pub struct WnnController
{
	num_motors: usize,
	levels_per_motor: usize,
	bits_per_feature: usize,
	input_window_k: usize,

	// Memory-mode of BOTH layers' cells (ABI 12 granularity ablation):
	// TERNARY(0) / QUAD_BINARY(1) / QUAD_WEIGHTED(2, default) /
	// BINARY(3, antagonist-pair output decode). See cell_mode.rs.
	memory_mode: u8,
	// Output decode topology: DECODE_CUMULATIVE | DECODE_ANTAGONIST. Independent
	// of memory_mode — see the header of cell_mode.rs for why they were separated.
	output_decode: u8,
	// The untrained-cell decode value = delta-control neutral + residual anchor,
	// derived once from (memory_mode, output_decode) via neutral_decode_for.
	neutral: f32,

	state_neurons: usize,
	state_bits_per_neuron: usize,
	state_memory: SparseLayerMemory,
	state_connections: Vec<i64>, // flat: state_neurons * state_bits_per_neuron

	// Output layer: one neuron per (motor, level). num_motors * levels_per_motor neurons total.
	output_bits_per_neuron: usize,
	output_memory: SparseLayerMemory,
	output_connections: Vec<i64>, // flat: (num_motors * levels_per_motor) * output_bits_per_neuron
	// WNN-11: per output neuron, its real width inside the stride `output_bits_per_neuron` (the
	// row's leading `-1` pads are the rest). DERIVED from output_connections at construction
	// (output_widths.rs); == stride everywhere when no row is padded (every pre-WNN-11 genome).
	output_widths: Vec<u16>,

	// Per-feature thermometer thresholds, flat: NUM_FEATURES * bits_per_feature.
	// thresholds[f*bits_per_feature + b] is the b-th threshold for feature f.
	thresholds: Vec<f32>,

	// Runtime state (mutable across step()).
	// One u8 QSR value per state neuron from the previous timestep.
	prev_state: Vec<u8>,
	// Last K thermometer-encoded sensor frames. Each frame is
	// NUM_FEATURES * bits_per_feature bools. Oldest is at .front(), newest at .back().
	input_history: VecDeque<Vec<bool>>,
	// Cached output cells from last step (for monotonicity-reward inspection).
	last_output_cells: Vec<u8>,
	// Cached state-layer input that step() used (windowed sensors + prev_state
	// at step-time). Needed for train_state_step to compute the SAME addresses
	// step() read from. Cleared on reset().
	last_state_layer_input: Vec<bool>,

	// Cached output-layer input step() used: [current sensor frame | new_state]
	// (Mealy: the output sees the input + the FULL state). edra_train_step
	// solves only the state bits (the frame is immutable). Cleared on reset().
	last_output_layer_input: Vec<bool>,

	// --- Delta-control mode ---
	// When true, the output decodes to a per-step PWM DELTA rather than an
	// absolute throttle: pwm[m] += delta, clamped to [0,1]. The accumulator IS
	// the integrator (it offloads PID's integral term out of the learned state).
	// The neutral decode point is the UNTRAINED value (QSR EMPTY -> 0.75), so an
	// untrained controller HOLDS throttle (delta 0) — a stable bootstrap that
	// doesn't tumble, which behavioral cloning of absolute PWM could not give.
	delta_control: bool,
	delta_max: f32,
	// ABI 57 (Luiz 17/11/2026, --delta-max-yaw): the YAW bank's (m = 3: r under CTBR, τ_yaw
	// under decouple) own delta_max; None ⇒ delta_max (bit-identical). Read only through
	// delta_max_bank(m) — every encode/decode of the delta alphabet goes through it.
	delta_max_yaw: Option<f32>,
	// Leaky integrator: each step the accumulator's deviation from hover (0.5)
	// decays by delta_leak before the delta is added (pwm = 0.5 + leak*(pwm-0.5)
	// + delta). leak=1.0 = pure integrator (bias can run away to saturation);
	// leak<1.0 bounds the steady-state offset to delta/(1-leak), preventing the
	// runaway drift that made raw delta-control tumble.
	delta_leak: f32,
	// ABI 63 (CTRL-74, --delta-leak-yaw): the YAW bank's (m = 3) own output leak; None ⇒
	// delta_leak (bit-identical). Read only through delta_leak_bank(m) (leaked_baseline).
	delta_leak_yaw: Option<f32>,
	// Non-uniform delta alphabet (09/08/2026): |t|^gamma shaping before scaling —
	// same range/neutral/level-count/footprint, resolution concentrated near zero.
	// 1.0 = the original piecewise-linear map (shape_gamma short-circuits).
	delta_gamma: f32,
	// DAgger LABEL SCALE (08/09/2026). In delta mode the live trainer hands the
	// teacher's ABSOLUTE pwm to output_decode_target and the output layer's
	// antagonist grid FLOORS it to 1/levels — so any teacher deviation under one
	// grid step (0.0625 pwm at L=16) is labelled "neutral". mpcof spends ~85% of
	// every episode inside that band, the whole hold regime included. The scale
	// widens the label's deviation from the decode neutral before flooring:
	// decoded = neutral + s·(p − neutral). Pair with delta_max/s to keep the
	// loop gain G = 2·delta_max/(1−leak) unchanged; then s shrinks the dead zone
	// s× at the same cells and alphabet. 1.0 = bit-identical legacy label.
	delta_label_scale: f32,
	// TRUE-DELTA DAGGER LABEL (08/09/2026, Luiz: "let's try again"). When on,
	// bptt_train_window labels the output layer with the DELTA the teacher's
	// target needs from the accumulator step() actually adds to — recorded per
	// step at rollout (TrajectoryRs.label_base) — encoded on the delta alphabet
	// via delta_to_decoded. No absolute-space dead zone: resolution is the
	// alphabet step (0.0125 at defaults) instead of 1/levels of full range.
	// The label then depends on the accumulator, so pair it with obs_pwm or the
	// student is being taught a function it cannot see (the 18/06 1 % result).
	// sn=0 only; the split trainer keeps the absolute label. false = legacy.
	dagger_label_delta: bool,
	pwm: Vec<f32>, // delta-accumulator: per-motor throttle, OR (decouple_outputs)
	// per-CONTROL [T, τ_roll, τ_pitch, τ_yaw] (Option A)
	pwm_prev: Vec<f32>, // accumulator at the START of the current step (train baseline)
	// obs_pwm replay: the recorded feature value for the NEXT compute_features
	// (one-shot, set by apply_replay_obs). None on every deploy path.
	pwm_feat_override: Option<[f32; 4]>,
	// CTRL-40: the recorded motor d̂ for the NEXT compute_features (one-shot, set
	// by apply_replay_obs). None on every deploy path.
	dhat_feat_override: Option<[f32; 3]>,

	// --- H3: decoupled outputs (18/06/2026) ---
	// When true, the 4 output banks are CONTROLS [common thrust T, τ_roll, τ_pitch,
	// τ_yaw] instead of 4 motor PWMs; a fixed mixing matrix converts controls→motors
	// AFTER the (per-control) delta accumulator (Option A). Gives the net an orthogonal
	// action space (one knob per physical axis) so each axis is a near-independent
	// SISO problem — and makes H4's per-axis curriculum warm-start cleanly. Requires
	// num_motors==4. delta accumulator neutral: T→0.5 (hover), torques→0 (no rotation).
	decouple_outputs: bool,

	// --- ABI 38 (CTRL-27): the CASCADE output contract (ctbr.rs) ---
	// Some ⇒ the 4 banks are [collective deviation, p_sp, q_sp, r_sp], decoded on
	// the spec's per-bank range/γ, held across action-repeat, and flown every
	// physical step through the firmware RATE PID (pid_firmware::RateStageFw) on
	// the measured gyro. step() still returns 4 motor pwm, so every rollout host is
	// unchanged. None ⇒ the motor-level controller, bit-identical to ABI 37
	// (abi38_pins).
	ctbr: Option<crate::ctbr::CtbrInner>,
	#[cfg(test)]
	ctbr_inject: Option<[f64; 4]>,
	// CTRL-38 (ABI 41): the cascade's two default-OFF input blocks (cascade_obs.rs):
	// the inner rate loop's integrator and the teacher's d̂ observer. None ⇒ the
	// ABI-40 feature layout (ctrl38_pins). Only a cascade controller can carry it.
	cascade_obs: Option<crate::cascade_obs::CascadeObs>,

	// --- H2: configurable error/integral observation features (18/06/2026) ---
	// The base sensor frame is always the 9 raw values (NUM_FEATURES). These
	// toggles APPEND derived error/integral features in a FIXED canonical order
	// (tilt_p, tilt_i, roll_p, pitch_p, yaw_p, roll_i, pitch_i, yaw_i); only the
	// enabled ones are present, so `num_features` = 9 + enabled count (max 17).
	// All-off (the default) ⇒ num_features==9 ⇒ behaviour is bit-identical to the
	// pre-H2 controller (the parity anchor). The "_p" features are PROPORTIONAL
	// (the error itself); the "_i" features are LEAKY INTEGRALS of that error,
	// fed to the net as observations (the integral term as a SENSOR, not a control
	// law) — directly attacking the steady-state offset (H1 ruled out saturation).
	obs_tilt_p: bool,    // scalar tilt-to-vertical error (gravity ref, accel-only)
	obs_tilt_i: bool,    // leaky integral of the tilt error
	obs_peraxis_p: bool, // per-axis roll/pitch/yaw error (3 features, or 2 if yaw off)
	obs_peraxis_i: bool, // leaky integrals of the 3-axis error (3 features, or 2 if yaw off)
	// When false, the per-axis features push only roll+pitch (both gravity-observable
	// from accel) and DROP yaw — whose estimate is dead-reckoned (gyro-z integral, no
	// absolute reference → drifts) and was shown to poison the controller. Default true
	// preserves the original 3-axis behaviour (parity anchor).
	obs_peraxis_yaw: bool,
	// obs_pwm: expose the RAW throttle accumulator (current pwm, num_motors values)
	// as observations. This is the DIRECT fix for delta-mode's hidden state — the
	// optimal delta depends on the accumulator, which is otherwise unobservable
	// (∫error via obs_tilt_i is only a proxy and decorrelates from it in the
	// untrained regime — confirmed 18/06: delta+tilt_i pinned at 1% like bare delta).
	obs_pwm: bool,      // current throttle accumulator (num_motors features)
	integral_leak: f32, // leaky-integral decay for the "_i" features (DISTINCT
	// from delta_leak, which is the OUTPUT accumulator's leak)
	// ARM 3 (Luiz 12/11/2026, docs/ctrl_steady_gap_block6.md §3-4): the leak of the
	// YAW integrals only (yaw_err_i, and yaw_i_pa when obs_peraxis_yaw). Defaults to
	// integral_leak (bit-identical); --yaw-integral-leak sets it so the yaw channel
	// can carry a true integrator (0.9995 ≈ 2 s memory at 1 kHz) against a per-unit
	// yaw-torque trim while roll_i / pitch_i / tilt_i keep integral_leak.
	yaw_integral_leak: f32,
	integral_scale: f32, // pre-threshold scale applied to integral features
	// --- Yaw-anchor (Phase A, 26/06/2026): a CLEAN scalar yaw-error channel ---
	// obs_yaw_err exposes (target_yaw − anchored yaw_heading) as ONE proportional
	// feature; obs_yaw_err_i its leaky integral. Distinct from obs_peraxis (which
	// degenerates on roll/pitch atan2 at large tilt) — yaw rides a dedicated scalar.
	// When EITHER is on the controller is "yaw-anchored": yaw_heading is SEEDED to
	// the episode's true initial yaw (init_yaw, from q0) at reset() and integrated
	// with the real dt (yaw_heading += gyro_z·dt), giving an absolute yaw reference.
	// Both off (default) ⇒ legacy behaviour (yaw_heading=0 seed, += gyro_z, no dt).
	obs_yaw_err: bool,   // scalar target_yaw − yaw_heading (1 feature)
	obs_yaw_err_i: bool, // leaky integral of the yaw error (1 feature)
	// SCOPE C STAGE 1 (13/08/2026) — vertical channel. Canonical order LAST (after
	// d̂), so every pre-stage-1 feature layout stays bit-identical when these are
	// off. See docs/scope_c_full_controller_spec.md §"Stage 1".
	//   obs_collective_cmd — the collective handed down by the outer loop. THIS is
	//     what makes the controller composable: any outer loop (including
	//     pybullet's DSLPID) can drive it.
	//   obs_alt_err        — altitude error (target − z). The controller cannot
	//     hold what it cannot see.
	//   obs_vz             — vertical velocity, the damping channel.
	// Mass and g are NEVER features (Luiz, 12/08): a controller observes that it is
	// sinking, not its own mass. They are randomized PLANT parameters.
	obs_collective_cmd: bool,
	obs_alt_err: bool,
	obs_vz: bool,
	//   SCOPE C STAGE 2 horizontal channel. Both flags carry BOTH axes (see
	//   docs/scope_c_stage2_chunk_b_teacher.md decision 5): x and y are the same
	//   physics rotated 90° on a symmetric quad.
	//   obs_pos_err_xy — (e_x, e_y), target − position, world frame.
	//   obs_vel_xy     — (v_x, v_y), the horizontal damping channel.
	obs_pos_err_xy: bool,
	obs_vel_xy: bool,
	// ARM D (14/08/2026): output layer reads the full K-frame window (sn=0 only).
	output_full_window: bool,
	// Frame stride: ring shifts once every `frame_stride` pushes (1 = legacy).
	frame_stride: usize,
	// TARGET-LEVELS redundancy (16/08/2026): N output neurons per motor share
	// target_levels (<N) distinct thermometer thresholds; == levels_per_motor is
	// legacy. Training-side only — see bank_decode::map_target_level. Set via
	// set_target_levels_core AFTER construction (validated there), so the 20
	// constructor call sites stay untouched and bit-identical.
	target_levels: usize,
	// Pushes since reset — the tick source, shared bit-for-bit with the GPU twin
	// (which counts forward_state calls, NOT physical steps, so action_repeat
	// cannot desync the two).
	frame_pushes: u64,
	// SCOPE C STAGE 1 (13/08/2026) — the OPERATING POINT the delta accumulator
	// rides on, in absolute PWM. 0.5 = the legacy neutral, so every pre-stage-1
	// run is bit-identical.
	//
	// WHY THIS EXISTS. The spec's own words: "A real inner loop is HANDED a
	// collective from above and adds torque around it." With translation on, an
	// accumulator anchored at 0.5 makes the student free-fall from step one
	// (cf21 hover is 0.694), and — the damaging part — a falling vehicle's
	// accelerometer reads ~5.09 m/s² instead of 9.81, so the three raw accel
	// features land far outside the thermometer ladder they were calibrated on.
	// The controller's only attitude sense is corrupted BY ITS OWN throttle
	// error. Anchoring at the commanded collective removes that coupling and
	// spends the quantized output range on torque, not on re-deriving a constant
	// the outer loop already knows.
	collective_anchor: f32,
	// Current vertical observation [collective_cmd, alt_err, vz], written by
	// set_vertical_obs() before each step. Zeros while the features are off, so a
	// controller that never receives one behaves exactly as before.
	vert_obs: [f32; 3],
	// STAGE 2: (e_x, e_y, v_x, v_y) for this step, via set_horizontal_obs.
	// Zeros while the flags are off, so a caller that never sets them is
	// bit-identical to a pre-stage-2 controller.
	horiz_obs: [f32; 4],
	// ABI 32 (obs_att_estimator): the WNN's attitude features read a Mahony
	// estimate (att_estimator.rs) instead of the raw accelerometer. None ⇒ the
	// legacy accel-only features, bit-identical.
	att_est: Option<crate::att_estimator::AttEstimator>,
	// CTRL-46 (ABI 46): the DAgger round's vote tally while `--write-rule vote` trains a
	// round (vote_begin_round .. vote_commit_round); None ⇒ the walk writes cells directly
	// (LastWrite / Nudge, bit-identical). Transient — never persisted or exported.
	vote_tally: Option<crate::vote_tally::VoteTally>,
	// CTRL-46 item 3 (--obs-att-bias-pred): the onboard predictor of the Mahony
	// estimator's specific-force bias, 2 features at the layout tail. None ⇒ off.
	att_bias: Option<crate::att_bias_pred::AttBiasPredictor>,
	// CTRL-101 (ABI 78, --obs-vel-err-xy / --obs-acc-ref-xy): the tracking reference rows at
	// the layout's VERY tail (after the att-bias block), [ev_x, ev_y] then [ar_x, ar_y].
	// ref_obs holds this step's [ev_x, ev_y, ar_x, ar_y] (set_reference_obs). Off ⇒ no rows.
	track_obs: crate::track_obs::TrackObs,
	// CTRL-131/132 (ABI 86, --obs-pos-err-xy-i / --obs-outer-twins): the extra rows AFTER the
	// tracking rows (tail_extra.rs). Off ⇒ no rows, no state.
	tail_extra: crate::tail_extra::TailExtra,
	ref_obs: [f32; 4],
	// L1 of block 10 (ABI 51, --obs-tilt-ref-err): measure roll_err / pitch_err
	// against the position loop's tilt reference, bias-corrected (tilt_ref_err.rs).
	// None ⇒ target − estimate, bit-identical.
	tilt_ref_err: Option<crate::tilt_ref_err::TiltRefErr>,
	// L2y of block 10 (ABI 51, --obs-yaw-trim-err): measure the yaw error inputs
	// against the yaw target shifted by the unabsorbed trim, target − κ·cresid_z
	// (yaw_trim_err.rs). None ⇒ target − heading, bit-identical.
	yaw_trim_err: Option<crate::yaw_trim_err::YawTrimErr>,
	// L2y' of block 10 (ABI 52, --obs-yaw-trim-err-p): shift ONLY the proportional yaw
	// inputs by the trim; the integrals keep the raw heading error. None ⇒ off.
	yaw_trim_p: Option<crate::yaw_trim_err::YawTrimErr>,
	// ABI 58 (--yaw-trim-ff): cT of the yaw-rate feed-forward (None ⇒ off, bit-identical).
	yaw_trim_ff: Option<f32>,
	// CTRL-80 (ABI 64, --obs-yaw-lead): the yaw LEAD input yaw_err − τ·gyro_z, one feature
	// directly after the yaw-anchor pair (yaw_lead.rs). None ⇒ off, bit-identical.
	yaw_lead: Option<crate::yaw_lead::YawLead>,
	// L1 (06/08/2026) — d̂ disturbance observer, the mpcof teacher's instrument moved
	// into the student. Some(b) ⇒ 3 extra features (roll/pitch/yaw estimated external
	// angular acceleration). The screen's D2 decomposition showed the student's error
	// is dominated by HOLDING attitude against an unobservable torque, which is exactly
	// what d̂ estimates. See docs/hold_floor_levers_spec.md.
	dhat_b: Option<[f32; 3]>, // control effectiveness per axis (calibrate_control_gains_rs)
	dhat_l_gain: f32,         // observer gain (teacher default 0.05)
	// OUTPUT-SIDE DISTURBANCE OBSERVER (10/08/2026). L1 handed d̂ to the student as
	// an INPUT and it lost 4/4 — a quantized LUT cannot learn to subtract a
	// continuous bias. mpcof does not learn it either: it computes
	// u_cmd = u_policy − d̂/b in f64, DOWNSTREAM of the policy, which is why it posts
	// 0.00±0.00 steady. dhat_ff moves that one line into the student's actuator
	// path: the LUT stays a memoryless quantized policy and the bias cancellation
	// happens continuously after it. ~6 flops/axis/step against the measured 820
	// instr/step, so the MCU claim survives. Honest framing: "WNN policy + a 3-line
	// disturbance observer", NOT pure WNN — and distinct from L2, which replaced the
	// policy with a cascade and made hold WORSE.
	dhat_ff: bool,
	dhat_ff_clamp: f32,       // per-axis bound on d̂/b (teacher default 0.30)
	dhat: [f32; 3],           // the estimate itself (rate-accel units)
	dhat_last_gyro: [f32; 3], // previous step's gyro, for the finite-difference ω̇
	dhat_have_last: bool,     // false on step 0 of an episode (no ω̇ available yet)
	// ABI 35 (05/11/2026): the d̂ observer under motor lag. The plant's torque comes
	// from the LAGGED actuator (Molchanov eq. 7, AttitudeSim::apply_motor_lag), so
	// subtracting b·u_commanded reads every command change the rotors have not yet
	// followed as a disturbance — the same defect ABI 34 fixed in the mpcof
	// teacher. dhat_lag_alpha is the PLANT's coefficient 4dt/max(T, 4dt) (0.0 =
	// lag off ⇒ the command, bit-identical to ABI 34); dhat_ua is the student's
	// twin of the plant filter, fed the same commands, seeded at the first one
	// exactly as the plant seeds (and as actuator_lag::ActuatorLag does for the
	// teachers). Set by the HOST that owns the plant (set_observer_motor_lag),
	// like the teachers' lag.
	dhat_lag_alpha: f32,
	// CTRL-86 S1/S2 (ABI 65): the twin's spin-down coefficient (== dhat_lag_alpha when
	// the plant's lag is symmetric — the ABI-64 update) and the plant's idle floor
	// (0 ⇒ the command is filtered unclamped, as in ABI 64). Set with the lag by
	// set_observer_actuator_core.
	dhat_lag_alpha_down: f32,
	obs_pwm_min: f32,
	dhat_ua: [f32; 8], // ABI 36: the actuator twin, per motor (≤ 8), shared by obs_pwm + d̂
	dhat_ua_seeded: bool,
	act_have_last: bool, // ABI 36: a command has flown since reset (twin advances from then on)
	// DIAGNOSTIC ONLY (tests): report the ABI-35 command even under lag, for the
	// delivered-vs-command A/B on the real trainer. Never set by any host.
	obs_pwm_force_command: bool,
	dt: f32,                  // physics timestep (s); used to scale gyro-z when anchored
	num_features: usize,      // 9 + enabled extra features (drives all frame sizing)
	// Per-step integral accumulators, one per enabled "_i" feature, in canonical
	// order (tilt_i first, then roll_i/pitch_i/yaw_i). Zeroed in reset().
	integral_acc: Vec<f32>,
	// Gyro-integrated yaw heading estimate (rad), for the yaw error feature. The
	// IMU gives no absolute yaw, so we integrate gyro-z. Zeroed in reset().
	yaw_heading: f32,
	// ABI 54 (lever 1, heading estimate; OPT-IN, false = ABI 53 bit-identical): the
	// anchored heading follows the Euler yaw of the student's OWN Mahony quaternion
	// (att_est — gyro + accel only, seeded from q0 exactly like the dead-reckon's yaw
	// anchor) instead of the body-rate sum gyro_z·dt, which is not the Euler yaw rate
	// under tilt (ψ̇ = (q sinφ + r cosφ)/cosθ). ABI 55: the Metal score / train / record
	// kernels carry it too (RolloutParams / TrainParams.yfe_on, FwdParams.yfe_yaw).
	yaw_from_att_est: bool,
	// ABI 55: a replay's recorded heading for THIS step (ReplayObs.yaw_heading, applied by
	// apply_replay_obs; consumed by the next compute_features). The replay has no live
	// Mahony quaternion (att_est runs on the recorded "up" override), so it takes the
	// heading deploy computed, verbatim.
	yaw_heading_override: Option<f32>,
	// Yaw-anchor: per-episode initial yaw (rad) for the CURRENT training batch, set by
	// split_train_loop (and the dagger before bptt) so split_record/split_retrain_output
	// re-seed yaw_heading to match score-time when they replay recorded traces. Empty ⇒
	// legacy 0.0 seed (anchor-off). Transient batch state — NOT part of the genome.
	pending_init_yaws: Vec<f32>,
	// Raw (pre-threshold) feature values from the last compute_features() call,
	// length num_features. Exposed via get_last_feature_vector() so the Python
	// threshold-fitter calibrates the thermometer on the SAME values step() sees.
	last_feature_vector: Vec<f32>,

	// --- Action-repeat (arm R, 02/07/2026 — Sajus frame-skip adapted) ---
	// Decide every Nth physical step, HOLD the PWM in between. 1 = today's
	// behavior (bit-identical; the hold branch is guarded behind >1). Decision
	// steps are step_counter % N == 0, counter zeroed at reset() so episodes
	// align at t=0. Hold steps still tick compute_features (integ[]/yaw_heading
	// are physical-time) but do NO frame-encode/ring-push/forward/decode — the
	// K-window then holds the last K DECISION frames (spans K·N physical steps).
	// The SAME mask threads through every trainer re-forward (bptt_train_window,
	// split_record, split_retrain_output + the GPU twins) via step_counter, or
	// trainer addresses would diverge from deploy (the +55pp mode-mismatch class).
	action_repeat: usize,
	// Physical-step counter driving the decision mask. Shared by step() AND the
	// bptt forward roll (reset_state=false chunks carry it, keeping W-chunked
	// replays episode-aligned even when W % action_repeat != 0).
	step_counter: usize,
	// The motor PWM emitted at the last DECISION step, returned verbatim on hold
	// steps. Init/reset to the accumulator-neutral hover expression (never read
	// before the first decision — t=0 is always a decision step).
	last_pwm: Vec<f32>,
	// DOB Fix A (12/08/2026): the motor PWM the PLANT actually received last
	// step — dhat feedforward trim, exploration perturbation and expert_drives
	// override all included. The d̂ observer's model term reads THIS, never the
	// pre-trim accumulator `self.pwm`: an observer must explain the measured ω̇
	// with the input that caused it. optimal.rs::observe() (the teacher, the
	// 0.00°-steady existence proof) always got the applied action; the student's
	// observer read the pre-trim accumulator instead, capping cancellation at
	// d/2 and — worse — diverging train-replay features from deploy features
	// (the 12/08 DOB post-mortem; the shipped DOB arm measured that bug).
	// step() stores its own return as the default; a loop owner that modifies
	// the action before sim.step() MUST override via observe_applied(), exactly
	// as rollout_and_label_rs already does for teacher.observe().
	pwm_applied: Vec<f32>,

	// --- QSR/PLN stochastic decode (ABI 12, Part 5) ---
	// Per-episode coin seed = disturbance_episode_seed(dist_seed, ep), the SAME
	// pre-folded u32-in-u64 the GPU derives via channel 15; used DIRECTLY as the
	// counter-hash seed (NOT re-folded). Set by set_decode_seed AFTER reset.
	decode_run_seed: u64,
	// PHYSICAL step index driving the per-timestep coin. Ticked every step()
	// (incl. action-repeat holds) and zeroed at reset()/set_decode_seed(), so the
	// decode coin is a pure fn of (seed, decode_step, motor, level) — bit-mirrored
	// by controller_rollout.metal's run_episode decode. Read ONLY when
	// cell_mode::is_stochastic(memory_mode) (QSR/PLN); deterministic modes never
	// touch these two fields → the QUAD/TERNARY/BINARY parity anchor is untouched.
	decode_step: u32,

	// --- CTRL-84 (ABI 71): the MLP baseline head (mlp_head.rs) ---
	// Some ⇒ each decision step's per-bank raw decode is the head's output on the
	// pre-thermometer feature vector instead of the output-layer lookup; every other
	// stage of the controller (features, decode, delta law, inner rate loop) is unchanged.
	// None (default) ⇒ the WNN, bit-identical to ABI 68.
	mlp: Option<crate::mlp_head::MlpHead>,
	// The head's outputs at the last decision step (read by raw_bank_decode).
	mlp_out: Vec<f32>,

	// --- CTRL-110 (ABI 84): the head's NON-feature observation (mlp_obs.rs) ---
	// The host-fed WORLD-frame reference preview of THIS step (ref_preview.rs; set by
	// episode_regime::feed_horizontal_obs when the head reads a preview). Empty until fed: a
	// preview head that is never fed panics at its first step instead of reading zeros.
	preview_world: Vec<f32>,
	// Scratch: the preview in the head's frame.
	preview_frame: Vec<f32>,
	// THIS step's extras (every block but `feat`, in spec order), cut every physical step right
	// after compute_features — what a rollout records (TrajectoryRs::mlp_extra) so the DAgger
	// records carry exactly the deploy input. Empty for a features-only head.
	mlp_extra: Vec<f32>,
	// Scratch: the assembled head input.
	mlp_in: Vec<f32>,
	// CTRL-110 Step 2 (PPO): the action to fly at the NEXT decision step instead of the head's
	// forward (each bank clamped to [0, 1] like the forward's output). One-shot; None ⇒ the
	// forward (every non-PPO path never sets it).
	mlp_action_override: Option<Vec<f32>>,
	// CTRL-147 (ABI 91): the reward-write trainer's STOCHASTIC exploration decode (reward_writes.rs
	// ExploreDecode: a counter-RNG coin per output cell on DIST_CH_RW_EXPLORE). None ⇒ the normal
	// deterministic read — every scorer, every other trainer; only the trainer's own rollout clones
	// set it (set_explore), so no score or Metal path can see it.
	explore: Option<crate::reward_writes::ExploreDecode>,
	// CTRL-170 (ABI 103): the teacher-free trainers' additive BANK perturbation (bank_perturb.rs: R3's
	// antithetic ±δ coin per bank, route 1's held branch offset) on the raw decode. None ⇒ the decode
	// as before, bit for bit; only the trainers' own rollout clones set it (set_bank_perturb).
	bank_perturb: Option<crate::bank_perturb::BankPerturb>,
}

#[pymethods]
impl WnnController
{
	/// True when the vertical/horizontal features are on, i.e. any replay trainer
	/// MUST be handed the per-step observation stream (ReplayObs). The Python
	/// fallback trainer reads this to refuse loudly instead of replaying stale
	/// observations (stale-altitude-features bug, 11/09/2026).
	#[getter]
	fn needs_replay_obs(&self) -> bool
	{
		self.replay_obs_required()
	}

	/// Construct a controller. All connectivity and thresholds must be supplied
	/// up front. Memory cells start empty (EMPTY=WEAK_FALSE) — call
	/// write_state_cell / write_output_cell to populate during training.
	#[new]
	#[pyo3(signature = (
		num_motors,
		levels_per_motor,
		bits_per_feature,
		input_window_k,
		state_neurons,
		state_bits_per_neuron,
		output_bits_per_neuron,
		thresholds,
		state_connections,
		output_connections,
		delta_control = false,
		delta_max = 0.1,
		delta_leak = 1.0,
		delta_gamma = 1.0,
		obs_tilt_p = false,
		obs_tilt_i = false,
		obs_peraxis_p = false,
		obs_peraxis_i = false,
		obs_peraxis_yaw = true,
		obs_pwm = false,
		obs_yaw_err = false,
		obs_yaw_err_i = false,
		integral_leak = 0.99,
		integral_scale = 1.0,
		dt = 0.001,
		decouple_outputs = false,
		action_repeat = 1,
		memory_mode = 2,
		output_decode = None,
		dhat_b = None,
		dhat_l_gain = 0.05,
		dhat_ff = false,
		dhat_ff_clamp = 0.30,
		obs_collective_cmd = false,
		obs_alt_err = false,
		obs_vz = false,
		obs_pos_err_xy = false,
		obs_vel_xy = false,
		output_full_window = false,
		frame_stride = 1,
		delta_label_scale = 1.0,
		dagger_label_delta = false,
		obs_att_estimator = false,
		est_kp = 2.0,
		est_ki = 0.1,
		ctbr = None,
		obs_att_bias_pred = false,
		yaw_integral_leak = None,
		obs_tilt_ref_err = None,
		obs_yaw_trim_err = false,
		obs_yaw_trim_err_p = false,
		obs_yaw_from_att_est = false,
		delta_max_yaw = None,
		yaw_trim_ff = false,
		delta_leak_yaw = None,
		obs_yaw_lead = None,
		obs_vel_err_xy = false,
		obs_acc_ref_xy = false,
		obs_pos_err_xy_i = None,
		obs_outer_twins = Vec::new(),
		obs_thrust_err = false,
	))]
	#[allow(clippy::too_many_arguments)]
	pub fn new(
		num_motors: usize,
		levels_per_motor: usize,
		bits_per_feature: usize,
		input_window_k: usize,
		state_neurons: usize,
		state_bits_per_neuron: usize,
		output_bits_per_neuron: usize,
		thresholds: Vec<f32>,
		state_connections: Vec<i64>,
		output_connections: Vec<i64>,
		delta_control: bool,
		delta_max: f32,
		delta_leak: f32,
		delta_gamma: f32,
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
		action_repeat: usize,
		memory_mode: u8,
		output_decode: Option<u8>,
		dhat_b: Option<[f64; 3]>,
		dhat_l_gain: f32,
		dhat_ff: bool,
		dhat_ff_clamp: f32,
		obs_collective_cmd: bool,
		obs_alt_err: bool,
		obs_vz: bool,
		obs_pos_err_xy: bool,
		obs_vel_xy: bool,
		output_full_window: bool,
		frame_stride: usize,
		delta_label_scale: f32,
		dagger_label_delta: bool,
		obs_att_estimator: bool,
		est_kp: f32,
		est_ki: f32,
		ctbr: Option<crate::ctbr::CtbrSpec>,
		obs_att_bias_pred: bool,
		yaw_integral_leak: Option<f32>,
		// L1 of block 10 (ABI 51): Some((gravity, pos_omega_n, pos_zeta,
		// pos_max_tilt_rad)) — the position loop's plant and shape — turns on the
		// tilt-reference, bias-corrected roll/pitch error. None ⇒ off, bit-identical.
		obs_tilt_ref_err: Option<(f32, f32, f32, f32)>,
		// L2y of block 10 (ABI 51): measure the yaw error inputs against the yaw target
		// shifted by the trim the cascade's yaw rate loop rides on (κ derived from the
		// ctbr contract). false ⇒ off, bit-identical.
		obs_yaw_trim_err: bool,
		// L2y' of block 10 (ABI 52): shift only the proportional yaw inputs by the
		// trim; the yaw integrals stay on the raw heading error. false ⇒ off.
		obs_yaw_trim_err_p: bool,
		// Lever 1 (ABI 55): the anchored yaw heading from the student's own Mahony
		// quaternion (set_yaw_from_att_est). false ⇒ off, bit-identical.
		obs_yaw_from_att_est: bool,
		// ABI 57 (--delta-max-yaw): the yaw bank's own delta_max; None ⇒ delta_max.
		delta_max_yaw: Option<f32>,
		// ABI 58 (--yaw-trim-ff): the yaw-rate feed-forward cT·cresid_z. false ⇒ off.
		yaw_trim_ff: bool,
		// ABI 63 (--delta-leak-yaw): the yaw bank's own output leak; None ⇒ delta_leak.
		delta_leak_yaw: Option<f32>,
		// CTRL-80 (ABI 64, --obs-yaw-lead): τ (s) of the yaw LEAD input yaw_err − τ·gyro_z,
		// one feature directly after the yaw-anchor pair (yaw_lead.rs). None ⇒ off.
		obs_yaw_lead: Option<f32>,
		// CTRL-101 (ABI 78, --obs-vel-err-xy / --obs-acc-ref-xy): the tracking-reference rows
		// [ev_x, ev_y] / [ar_x, ar_y] at the layout's VERY tail (track_obs.rs). false ⇒ off.
		obs_vel_err_xy: bool,
		obs_acc_ref_xy: bool,
		// CTRL-131 (ABI 86, --obs-pos-err-xy-i): the leak of the student's leaky position-error
		// integral [e_x_i, e_y_i], after the tracking rows (tail_extra.rs). None ⇒ off.
		// CTRL-221: −B (below 0) = the same rows as the plain sum of e·dt, bounded at B m·s.
		obs_pos_err_xy_i: Option<f32>,
		// CTRL-132 (ABI 86, --obs-outer-twins): the source row index of every outer twin, after
		// the integral pair. Empty ⇒ off.
		obs_outer_twins: Vec<u32>,
		// CTRL-144 arm B (ABI 88, --obs-thrust-err): the fz_err row (acc_z − the tracking law's
		// specific-thrust command), LAST, after the twins. false ⇒ off.
		obs_thrust_err: bool,
	) -> PyResult<Self>
	{
		let mut thresholds = thresholds;
		// CTRL-131/132 (+ CTRL-144 B): the extra rows are the VERY tail (after the tracking rows).
		let n_xt = (2 * obs_pos_err_xy_i.is_some() as usize + obs_outer_twins.len() + obs_thrust_err as usize) * bits_per_feature;
		if thresholds.len() < n_xt
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"thresholds length {} is shorter than the extra tail rows' {n_xt}",
				thresholds.len()
			)));
		}
		let xt_thresholds = thresholds.split_off(thresholds.len() - n_xt);
		// CTRL-101: the tracking rows are the VERY tail (after the att-bias block).
		let n_trk = crate::track_obs::TrackObs::new(obs_vel_err_xy, obs_acc_ref_xy).count() * bits_per_feature;
		if thresholds.len() < n_trk
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"thresholds length {} is shorter than the tracking rows' {n_trk}",
				thresholds.len()
			)));
		}
		let trk_thresholds = thresholds.split_off(thresholds.len() - n_trk);
		// CTRL-80: the lead input's rows sit in the MIDDLE of the ladder (head-relative
		// slot, so independent of the tail blocks below); new_core sizes the ladder without them.
		let lead_layout = crate::yaw_lead::YawChannelLayout {
			num_motors,
			tilt_p: obs_tilt_p,
			tilt_i: obs_tilt_i,
			peraxis_p: obs_peraxis_p,
			peraxis_i: obs_peraxis_i,
			peraxis_yaw: obs_peraxis_yaw,
			pwm: obs_pwm,
			yaw_err: obs_yaw_err,
			yaw_err_i: obs_yaw_err_i,
		};
		let lead_rows = match obs_yaw_lead
		{
			Some(_) => crate::yaw_lead::take_rows(&mut thresholds, lead_layout.yaw_channel_end(), bits_per_feature)
				.map_err(pyo3::exceptions::PyValueError::new_err)?,
			None => Vec::new(),
		};
		// CTRL-46: the bias-predictor rows are the VERY tail (after the cascade blocks).
		let n_abp = if obs_att_bias_pred { crate::att_bias_pred::ABP_FEATURES * bits_per_feature } else { 0 };
		if thresholds.len() < n_abp
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"thresholds length {} is shorter than the att-bias block's {n_abp} rows",
				thresholds.len()
			)));
		}
		let abp_thresholds = thresholds.split_off(thresholds.len() - n_abp);
		// CTRL-38: the cascade blocks' thermometer rows sit at the TAIL of the ladder
		// (canonical order LAST); new_core sizes the ladder without them.
		let n_obs = ctbr.as_ref().map_or(0, |s| s.cascade_feature_count()) * bits_per_feature;
		if thresholds.len() < n_obs
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"thresholds length {} is shorter than the cascade feature blocks' {n_obs} rows",
				thresholds.len()
			)));
		}
		let obs_thresholds = thresholds.split_off(thresholds.len() - n_obs);
		let mut c = Self::new_core(
			num_motors,
			levels_per_motor,
			bits_per_feature,
			input_window_k,
			state_neurons,
			state_bits_per_neuron,
			output_bits_per_neuron,
			thresholds,
			state_connections,
			output_connections,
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
			obs_pos_err_xy,
			obs_vel_xy,
			output_full_window,
			frame_stride,
		)
		.map_err(pyo3::exceptions::PyValueError::new_err)?;
		c.set_delta_label_scale_core(delta_label_scale)
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
		c.dagger_label_delta = dagger_label_delta;
		// CTRL-80: FIRST of the layout-changing enables (its slot is head-relative).
		if let Some(tau) = obs_yaw_lead
		{
			c.enable_yaw_lead(tau, lead_rows).map_err(pyo3::exceptions::PyValueError::new_err)?;
		}
		if obs_att_estimator
		{
			c.enable_att_estimator(est_kp, est_ki)
				.map_err(pyo3::exceptions::PyValueError::new_err)?;
		}
		// ABI 38: LAST, so its refusals see the finished configuration.
		if let Some(spec) = ctbr
		{
			c.enable_ctbr_with_obs(spec, obs_thresholds)
				.map_err(pyo3::exceptions::PyValueError::new_err)?;
		}
		// CTRL-46: after the cascade blocks (its features are the layout's tail).
		if obs_att_bias_pred
		{
			c.enable_att_bias_pred(abp_thresholds)
				.map_err(pyo3::exceptions::PyValueError::new_err)?;
		}
		c.set_yaw_integral_leak(yaw_integral_leak).map_err(pyo3::exceptions::PyValueError::new_err)?;
		// L1 of block 10: after the bias predictor (it is one of its requirements).
		if let Some((g, w, z, m)) = obs_tilt_ref_err
		{
			c.enable_tilt_ref_err(g, w, z, m).map_err(pyo3::exceptions::PyValueError::new_err)?;
		}
		// L2y of block 10: after the cascade (its residual block is the requirement).
		if obs_yaw_trim_err
		{
			c.enable_yaw_trim_err().map_err(pyo3::exceptions::PyValueError::new_err)?;
		}
		if obs_yaw_trim_err_p
		{
			c.enable_yaw_trim_err_p().map_err(pyo3::exceptions::PyValueError::new_err)?;
		}
		if obs_yaw_from_att_est
		{
			c.set_yaw_from_att_est(true)?;
		}
		// ABI 57: after the cascade / decouple are set (the yaw bank must exist).
		c.set_delta_max_yaw(delta_max_yaw).map_err(pyo3::exceptions::PyValueError::new_err)?;
		// ABI 63: same placement rule as ABI 57 (the yaw bank must exist).
		c.set_delta_leak_yaw(delta_leak_yaw).map_err(pyo3::exceptions::PyValueError::new_err)?;
		if yaw_trim_ff
		{
			c.enable_yaw_trim_ff().map_err(pyo3::exceptions::PyValueError::new_err)?;
		}
		// CTRL-101: LAST (its rows are the tail; its refusals read tilt_ref_err).
		c.enable_track_obs(obs_vel_err_xy, obs_acc_ref_xy, trk_thresholds).map_err(pyo3::exceptions::PyValueError::new_err)?;
		// CTRL-131/132: after the tracking rows (the block's refusals read them).
		c.enable_tail_extra(obs_pos_err_xy_i, obs_outer_twins, obs_thrust_err, xt_thresholds)
			.map_err(pyo3::exceptions::PyValueError::new_err)?;
		Ok(c)
	}

	/// CTRL-144 arm B (ABI 88): the --obs-thrust-err row (fz_err) is on.
	#[getter]
	pub fn obs_thrust_err(&self) -> bool
	{
		self.tail_extra.thrust_err()
	}

	/// CTRL-131 (ABI 86): the --obs-pos-err-xy-i leak (None when off); CTRL-221: −bound when the rows are the plain sum.
	#[getter]
	pub fn obs_pos_err_xy_i(&self) -> Option<f32>
	{
		self.tail_extra.posi()
	}

	/// CTRL-132 (ABI 86): the --obs-outer-twins source rows (empty when off).
	#[getter]
	pub fn obs_outer_twins(&self) -> Vec<u32>
	{
		self.tail_extra.twins().to_vec()
	}

	/// CTRL-101 (ABI 78): the --obs-vel-err-xy row pair is on.
	#[getter]
	pub fn obs_vel_err_xy(&self) -> bool
	{
		self.track_obs.vel_err()
	}

	/// CTRL-101 (ABI 78): the --obs-acc-ref-xy row pair is on.
	#[getter]
	pub fn obs_acc_ref_xy(&self) -> bool
	{
		self.track_obs.acc_ref()
	}

	/// L1 of block 10: the tilt-reference error option — None when off, else the
	/// position loop's (b_xy = gravity, omega_n, zeta, max_tilt_rad) it was built with.
	#[getter]
	pub fn obs_tilt_ref_err(&self) -> Option<(f32, f32, f32, f32)>
	{
		self.tilt_ref_err.map(|t| {
			let s = t.shape();
			(s[0], s[1], s[2], s[3])
		})
	}

	/// L2y of block 10: the yaw-trim error option — None when off, else κ (rad of yaw
	/// per unit of cresid_z) it was derived with.
	#[getter]
	pub fn obs_yaw_trim_err(&self) -> Option<f32>
	{
		self.yaw_trim_kappa()
	}

	/// L2y': the proportional-only yaw-trim option — None when off, else κ.
	#[getter]
	pub fn obs_yaw_trim_err_p(&self) -> Option<f32>
	{
		self.yaw_trim_p_kappa()
	}

	/// ARM 3: the leak of the yaw integral features (== integral_leak unless
	/// --yaw-integral-leak set it).
	#[getter]
	pub fn yaw_integral_leak(&self) -> f32
	{
		self.yaw_integral_leak
	}

	/// ABI 54 (lever 1): take the anchored yaw heading from the student's own Mahony
	/// estimate (see the field). Needs obs_att_estimator and an anchored yaw input
	/// (obs_yaw_err / obs_yaw_err_i). ABI 55: every path (CPU, Metal score/train/record).
	pub fn set_yaw_from_att_est(&mut self, on: bool) -> PyResult<()>
	{
		if on && (self.att_est.is_none() || !(self.obs_yaw_err || self.obs_yaw_err_i))
		{
			return Err(pyo3::exceptions::PyValueError::new_err(
				"set_yaw_from_att_est: needs obs_att_estimator and obs_yaw_err/obs_yaw_err_i",
			));
		}
		self.yaw_from_att_est = on;
		Ok(())
	}

	/// ABI 54: whether the heading follows the Mahony estimate.
	#[getter]
	pub fn yaw_from_att_est(&self) -> bool
	{
		self.yaw_from_att_est
	}

	/// ABI 58: cT of the yaw-rate feed-forward (None ⇒ off).
	#[getter]
	pub fn yaw_trim_ff(&self) -> Option<f32>
	{
		self.yaw_trim_ff
	}

	/// ABI 57: the yaw bank's delta_max override (None = the shared delta_max).
	#[getter]
	pub fn delta_max_yaw(&self) -> Option<f32>
	{
		self.delta_max_yaw
	}

	/// ABI 63: the yaw bank's output-leak override (None = the shared delta_leak).
	#[getter]
	pub fn delta_leak_yaw(&self) -> Option<f32>
	{
		self.delta_leak_yaw
	}

	/// CTRL-80 (ABI 64): the yaw LEAD input — None when off, else τ (s).
	#[getter]
	pub fn obs_yaw_lead(&self) -> Option<f32>
	{
		self.yaw_lead_tau()
	}

	/// ABI 56: whether the yaw heading is ANCHORED (an absolute angle: obs_yaw_err /
	/// obs_yaw_err_i) — else yaw_heading is the legacy raw gyro-z sum.
	pub(crate) fn yaw_anchored(&self) -> bool
	{
		self.obs_yaw_err || self.obs_yaw_err_i
	}

	/// ABI 54: the heading estimate (rad) the last compute_features used.
	#[getter]
	pub fn yaw_heading_est(&self) -> f32
	{
		self.yaw_heading
	}

	/// CTRL-46: whether the Mahony-bias predictor block (`--obs-att-bias-pred`) is on.
	#[getter]
	pub fn obs_att_bias_pred(&self) -> bool
	{
		self.att_bias.is_some()
	}

	/// ABI 38: "pwm" (motor-level, the ABI-37 lineage) or "ctbr" (the cascade).
	#[getter]
	pub fn output_mode(&self) -> &'static str
	{
		if self.ctbr.is_some() { "ctbr" } else { "pwm" }
	}

	/// ABI 38: the cascade contract this controller was built with (None ⇒ pwm).
	#[getter]
	pub fn ctbr_spec(&self) -> Option<crate::ctbr::CtbrSpec>
	{
		self.ctbr.as_ref().map(|c| c.spec.clone())
	}

	/// ABI 38: the setpoint the inner loop is tracking — [collective deviation,
	/// p, q, r] of the last decision (None ⇒ pwm). Telemetry / label histograms.
	#[getter]
	pub fn ctbr_held_setpoint(&self) -> Option<[f64; 4]>
	{
		self.ctbr.as_ref().map(|c| c.held())
	}

	/// ABI 32: warm-start the attitude estimator from the episode's initial
	/// attitude q0 = (w, x, y, z) — call AFTER reset(), before the first step,
	/// exactly like the rivals' estimator reset. No-op when obs_att_estimator is
	/// off (so hosts may call it unconditionally).
	pub fn seed_att_estimator(&mut self, q0: [f32; 4])
	{
		if let Some(e) = self.att_est.as_mut()
		{
			e.seed(q0);
		}
	}

	/// CTRL-46 item 2: the Mahony estimate quaternion this step's compute_features
	/// read (None: estimator off, not yet stepped, or a replay step).
	pub(crate) fn att_est_quat(&self) -> Option<[f32; 4]>
	{
		self.att_est.as_ref().and_then(|e| e.last_quat())
	}

	/// ABI 32: whether the attitude features read the Mahony estimate.
	#[getter]
	pub fn obs_att_estimator(&self) -> bool
	{
		self.att_est.is_some()
	}

	/// ABI 32: the body "up" the LAST compute_features read (the estimator's
	/// output) — what a rollout records per step for the replay (ReplayObs.att_up).
	/// [0, 0, 0] when the estimator is off.
	pub fn att_up_obs(&self) -> [f32; 3]
	{
		self.att_est.as_ref().map_or([0.0; 3], |e| e.last_up())
	}

	/// SCOPE C STAGE 1: hand the controller its vertical observation for THIS
	/// step — (collective_cmd, alt_err, vz). Call before step(); the values are
	/// held until overwritten. No-op in effect while the three obs_* flags are
	/// off (the features are simply never read), so a caller that never invokes
	/// this is bit-identical to a pre-stage-1 controller.
	///
	/// alt_err is target − z (positive ⇒ climb), vz is +up, collective_cmd is the
	/// normalized collective handed down by the outer loop. Mass and gravity are
	/// deliberately absent: they are plant parameters, never observations.
	pub fn set_vertical_obs(&mut self, collective_cmd: f32, alt_err: f32, vz: f32)
	{
		self.vert_obs = [collective_cmd, alt_err, vz];
	}

	/// SCOPE C STAGE 2: hand the controller its horizontal observation for THIS
	/// step — (e_x, e_y, v_x, v_y). Call before step(); the values are held
	/// until overwritten. No-op in effect while both obs_* flags are off, so a
	/// caller that never invokes this is bit-identical to a stage-1 controller.
	///
	/// Errors are target − position (positive ⇒ move that way) and velocities
	/// are world-frame. Mass, gravity and the vehicle's own heading are
	/// deliberately absent: the first two are plant parameters, and a controller
	/// that observed its heading here would be observing the same yaw the
	/// attitude channel already carries.
	pub fn set_horizontal_obs(&mut self, err_x: f32, err_y: f32, vx: f32, vy: f32)
	{
		self.horiz_obs = [err_x, err_y, vx, vy];
	}

	/// CTRL-101 (ABI 78): hand the controller its tracking-reference observation for THIS
	/// step — [ev_x, ev_y, ar_x, ar_y] = [v_ref − v, a_ref(t + τ)] (ref_table::RefTable::
	/// student_obs). Held until overwritten; inert while both tracking rows are off.
	pub fn set_reference_obs(&mut self, r: [f32; 4])
	{
		self.ref_obs = r;
	}

	/// ARM D accessor for the GPU scorer's RolloutParams.
	pub(crate) fn output_full_window_pub(&self) -> bool
	{
		self.output_full_window
	}

	/// Frame stride for the GPU twin's Params.
	pub(crate) fn frame_stride_pub(&self) -> usize
	{
		self.frame_stride
	}

	/// Returns (obs_pos_err_xy, obs_vel_xy); both false ⇒ off.
	pub fn horizontal_obs_flags(&self) -> (bool, bool)
	{
		(self.obs_pos_err_xy, self.obs_vel_xy)
	}

	/// SCOPE C STAGE 1: set the OPERATING POINT the delta accumulator rides on,
	/// in absolute PWM — the collective handed down by the outer loop. Re-seeds
	/// the accumulators, so call it AFTER reset() (reset itself seeds from
	/// whatever anchor is current).
	///
	/// Default 0.5 reproduces the legacy neutral exactly. Torque banks under
	/// decouple_outputs are unaffected (they stay at 0).
	/// DAgger label scale (see the field). Training-only: decode is untouched.
	pub fn set_delta_label_scale(&mut self, s: f32) -> PyResult<()>
	{
		self
			.set_delta_label_scale_core(s)
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	pub fn delta_label_scale(&self) -> f32
	{
		self.delta_label_scale
	}

	/// True-delta DAgger label (see the field). Training-only.
	pub fn set_dagger_label_delta(&mut self, on: bool)
	{
		self.dagger_label_delta = on;
	}

	pub fn dagger_label_delta(&self) -> bool
	{
		self.dagger_label_delta
	}

	pub fn set_collective_anchor(&mut self, pwm: f32)
	{
		let a = pwm.clamp(0.0, 1.0);
		self.collective_anchor = a;
		// CTBR: the banks are deviations (accumulators stay at 0); the anchor moves
		// the inner stage's operating point instead — the D0 transport onto the
		// episode's commanded collective (ctbr.rs).
		if let Some(c) = self.ctbr.as_mut()
		{
			c.set_anchor(a);
			return;
		}
		for m in 0..self.num_motors
		{
			if self.decouple_outputs && m >= 1
			{
				continue;
			}
			self.pwm[m] = a;
			self.pwm_prev[m] = a;
			self.last_pwm[m] = a;
			self.pwm_applied[m] = a;
		}
	}

	/// The current operating point (0.5 = legacy neutral).
	pub fn collective_anchor(&self) -> f32
	{
		self.collective_anchor
	}

	/// Zero the recurrent state buffer and clear the input history. In
	/// delta-control mode also reset the throttle accumulator to hover (0.5).
	/// `init_yaw` seeds the yaw-heading estimate when yaw-anchored (obs_yaw_err[_i]) —
	/// the episode's true initial yaw, giving an absolute reference. Un-anchored ⇒
	/// the legacy 0.0 seed (bit-identical to the pre-anchor controller).
	#[pyo3(signature = (init_yaw = 0.0))]
	pub fn reset(&mut self, init_yaw: f32)
	{
		// ABI 32: the estimator forgets the episode; the host re-seeds it.
		if let Some(e) = self.att_est.as_mut()
		{
			e.unseed();
		}
		for v in self.prev_state.iter_mut()
		{
			*v = 0;
		}
		self.input_history.clear();
		self.frame_pushes = 0;
		for v in self.last_output_cells.iter_mut()
		{
			*v = 0;
		}
		self.last_state_layer_input.clear();
		self.last_output_layer_input.clear();
		// Reset to accumulator neutral (decouple: T→anchor, torques→0; else all
		// at the anchor). STAGE 1: the anchor is the commanded collective, so the
		// episode OPENS at hover instead of falling from step one; it is 0.5
		// unless set_collective_anchor was called, keeping legacy runs identical.
		// ABI 38 CTBR: the accumulators are bank deviations (0) and the inner
		// stage forgets the episode; the motor path below is untouched.
		if let Some(c) = self.ctbr.as_mut()
		{
			c.reset();
		}
		// CTRL-38: the d̂ observer is per-episode state (a stale estimate would encode
		// the PREVIOUS episode's airframe draw).
		// CTRL-46: the bias model starts each episode at 0 (the estimator is re-seeded).
		if let Some(p) = self.att_bias.as_mut()
		{
			p.reset();
		}
		if let Some(o) = self.cascade_obs.as_mut()
		{
			o.reset();
		}
		let anchor = if self.ctbr.is_some() { 0.0 } else { self.collective_anchor };
		for (m, v) in self.pwm.iter_mut().enumerate()
		{
			*v = if self.decouple_outputs && m >= 1
			{
				0.0
			}
			else
			{
				anchor
			};
		}
		for (m, v) in self.pwm_prev.iter_mut().enumerate()
		{
			*v = if self.decouple_outputs && m >= 1
			{
				0.0
			}
			else
			{
				anchor
			};
		}
		// H2: zero the error-integral accumulators so each episode starts with no
		// accumulated error (matches per-episode reset).
		for v in self.integral_acc.iter_mut()
		{
			*v = 0.0;
		}
		self.tail_extra.reset(); // CTRL-131: the position-error integral is per-episode state
		// Yaw-anchored ⇒ seed heading to the episode's true initial yaw (absolute
		// reference for the obs_yaw_err channel). Un-anchored ⇒ legacy 0.0 seed.
		self.yaw_heading = if self.obs_yaw_err || self.obs_yaw_err_i
		{
			init_yaw
		}
		else
		{
			0.0
		};
		self.yaw_heading_override = None; // ABI 55: a replay override never crosses an episode
		// L1: the d̂ observer is per-episode state — a stale estimate carried across a
		// reset would encode the PREVIOUS episode's disturbance draw.
		self.dhat = [0.0; 3];
		self.dhat_last_gyro = [0.0; 3];
		self.dhat_have_last = false;
		// ABI 35: the observer's actuator twin re-seeds with the plant's filter.
		self.dhat_ua = [0.0; 8];
		self.dhat_ua_seeded = false;
		self.act_have_last = false;
		// Action-repeat: episodes align decisions at t=0; held PWM back to hover.
		self.step_counter = 0;
		for (m, v) in self.last_pwm.iter_mut().enumerate()
		{
			*v = if self.decouple_outputs && m >= 1
			{
				0.0
			}
			else
			{
				anchor
			};
		}
		// DOB Fix A: applied-pwm memory back to hover (never read before the
		// first update anyway — dhat_have_last=false skips step 0).
		for (m, v) in self.pwm_applied.iter_mut().enumerate()
		{
			*v = if self.decouple_outputs && m >= 1
			{
				0.0
			}
			else
			{
				0.5
			};
		}
		// QSR/PLN coin: align the physical-step counter to t=0. decode_run_seed is
		// (re)set per episode by set_decode_seed AFTER this reset, so it is left as-is
		// here (the bptt reset_state path never decodes, so it needs no coin seed).
		self.decode_step = 0;
	}

	/// Seed the per-episode QSR/PLN decode coin and reset its per-step counter.
	/// The scorers (cpu_score::rollout_one, the dagger committee/collection loops)
	/// call this AFTER reset() with the per-episode seed disturbance_episode_seed(
	/// dist_seed, ep) — the SAME channel-15 derivation the Metal scorer uses — so
	/// the stochastic decode is reproducible AND, on the GPU-scored path, bit-
	/// identical to controller_rollout.metal (same seed, step, motor, level). It is
	/// a pure function of the seed; deterministic modes never read decode_run_seed,
	/// so calling it unconditionally is harmless (no shared RNG stream is touched).
	pub fn set_decode_seed(&mut self, seed: u64)
	{
		self.decode_run_seed = seed;
		self.decode_step = 0;
	}

	/// Snapshot all trained cells (state + output) — for best-checkpoint
	/// selection: the reward-gated trainer snapshots the controller at its best
	/// inner round and restores it at the end (the chaotic final round is often
	/// worse than the best). Returns (state_cells, output_cells) as
	/// (neuron_idx, address, value) triples.
	pub fn export_cells(&self) -> (Vec<(usize, u64, u8)>, Vec<(usize, u64, u8)>)
	{
		(canonical_export(&self.state_memory), canonical_export(&self.output_memory))
	}

	/// (neuron_idx, address) the STATE layer read on the last step() call.
	/// Computed from the cached step-input — used by GA-Memory (paradigm B) to
	/// record the visited-address universe along reference rollouts (the cells
	/// whose QSR values the GA will evolve; unvisited addresses stay EMPTY).
	fn last_state_addresses(&self) -> Vec<(usize, u64)>
	{
		let mut v = Vec::with_capacity(self.state_neurons);
		if self.last_state_layer_input.is_empty()
		{
			return v;
		}
		for n in 0..self.state_neurons
		{
			let cs = n * self.state_bits_per_neuron;
			let ce = cs + self.state_bits_per_neuron;
			let addr = compute_address_sparse(
				&self.last_state_layer_input,
				&self.state_connections[cs..ce],
				self.state_bits_per_neuron,
			);
			v.push((n, addr));
		}
		v
	}

	/// (neuron_idx, address) the OUTPUT layer read on the last step() call.
	fn last_output_addresses(&self) -> Vec<(usize, u64)>
	{
		let num_out = self.num_motors * self.levels_per_motor;
		let mut v = Vec::with_capacity(num_out);
		if self.last_output_layer_input.is_empty()
		{
			return v;
		}
		for n in 0..num_out
		{
			let cs = n * self.output_bits_per_neuron;
			let ce = cs + self.output_bits_per_neuron;
			let addr = compute_address_sparse(
				&self.last_output_layer_input,
				&self.output_connections[cs..ce],
				self.output_bits_per_neuron,
			);
			v.push((n, addr));
		}
		v
	}

	/// The cached STATE-layer input bit-vector from the last step() —
	/// [K sensor frames | prev_state bits]. Exposed so Python can profile
	/// per-input-bit activation ENTROPY over a reference rollout, which drives
	/// stats-guided axonogenesis (rewire connections off near-constant input bits
	/// toward high-entropy ones). Entropy is a property of the input distribution,
	/// so one reference rollout serves all genomes.
	fn last_state_layer_input(&self) -> Vec<bool>
	{
		self.last_state_layer_input.clone()
	}

	/// The cached OUTPUT-layer input bit-vector from the last step() —
	/// [current sensor frame | new_state bits].
	fn last_output_layer_input(&self) -> Vec<bool>
	{
		self.last_output_layer_input.clone()
	}

	/// Bulk warm-start load with EXACTLY the per-cell write_state_cell /
	/// write_output_cell semantics, in ONE FFI call instead of one per cell
	/// (~500k cells/genome x 5 folds was ~2.5M crossings per genome).
	///
	/// Deliberately NOT restore_cells: that one calls SparseLayerMemory::import,
	/// a raw `insert` that (a) skips canonicalisation, so a cell equal to the
	/// layer default gets STORED where the write path deletes it, (b) does not
	/// mask the value to 2 bits, and (c) silently drops a bad neuron_idx. Reads
	/// agree either way — read_cell falls back to the same default — but
	/// total_cells / export_cells / the per-neuron fill counts would diverge, and
	/// those feed the Lamarckian payload and hence the next generation.
	///
	/// Addresses arrive as i128 so an out-of-u64 address is SKIPPED rather than
	/// raising at the PyO3 boundary. That unifies two call sites which disagreed:
	/// reward_gated.py filtered `0 <= a < 2^64` by hand while evaluator.py did
	/// not (and would have raised OverflowError). `_filter_inherited_cells` caps
	/// upstream, so in practice neither fires — this is the belt-and-suspenders,
	/// now in one place.
	#[pyo3(signature = (state_cells, output_cells))]
	pub(crate) fn load_cells(
		&mut self,
		state_cells: Vec<(usize, i128, u8)>,
		output_cells: Vec<(usize, i128, u8)>,
	) -> PyResult<()>
	{
		const U64_HI: i128 = 1i128 << 64;
		for (n, addr, v) in state_cells
		{
			if n >= self.state_neurons
			{
				return Err(pyo3::exceptions::PyValueError::new_err(format!(
					"state neuron_idx {} >= state_neurons {}",
					n, self.state_neurons
				)));
			}
			if (0..U64_HI).contains(&addr)
			{
				self.state_memory.write_cell(n, addr as u64, v & 0x3, true);
			}
		}
		let num_out = self.num_motors * self.levels_per_motor;
		for (n, addr, v) in output_cells
		{
			if n >= num_out
			{
				return Err(pyo3::exceptions::PyValueError::new_err(format!(
					"output neuron_idx {} >= output neurons {}",
					n, num_out
				)));
			}
			if (0..U64_HI).contains(&addr)
			{
				self.output_memory.write_cell(n, addr as u64, v & 0x3, true);
			}
		}
		Ok(())
	}

	/// Bulk-load cells from a GenomeCells handle — the Stage-B ingress. Same
	/// canonicalising write path as load_cells (write_cell, 2-bit mask, neuron
	/// bound check), but the cells arrive as Rust columns: no per-cell Python
	/// tuples, no i128 skip needed (handle addresses are u64 by construction).
	fn load_cells_handle(&mut self, cells: PyRef<crate::genome_cells::GenomeCells>) -> PyResult<()>
	{
		for i in 0..cells.sn.len()
		{
			let n = cells.sn.get(i) as usize;
			if n >= self.state_neurons
			{
				return Err(pyo3::exceptions::PyValueError::new_err(format!(
					"state neuron_idx {} >= state_neurons {}",
					n, self.state_neurons
				)));
			}
			self
				.state_memory
				.write_cell(n, cells.sa.get(i), cells.sv[i] & 0x3, true);
		}
		let num_out = self.num_motors * self.levels_per_motor;
		for i in 0..cells.on_.len()
		{
			let n = cells.on_.get(i) as usize;
			if n >= num_out
			{
				return Err(pyo3::exceptions::PyValueError::new_err(format!(
					"output neuron_idx {} >= output neurons {}",
					n, num_out
				)));
			}
			self
				.output_memory
				.write_cell(n, cells.oa.get(i), cells.ov[i] & 0x3, true);
		}
		Ok(())
	}

	/// Export trained cells as a GenomeCells handle — the Stage-B egress
	/// (Lamarckian write-back). Replaces export_cells() -> Python triples ->
	/// MemoryPayload rebuild, which materialised one 3-tuple per cell per
	/// genome per generation.
	fn export_cells_handle(&self) -> crate::genome_cells::GenomeCells
	{
		let (st, ot) = (canonical_export(&self.state_memory), canonical_export(&self.output_memory));
		let mut out = crate::genome_cells::GenomeCells::default();
		out.sn.reserve(st.len());
		out.sa.reserve(st.len());
		out.sv.reserve(st.len());
		for (n, a, v) in st
		{
			out.sn.push(n as u32);
			out.sa.push(a);
			out.sv.push(v);
		}
		out.on_.reserve(ot.len());
		out.oa.reserve(ot.len());
		out.ov.reserve(ot.len());
		for (n, a, v) in ot
		{
			out.on_.push(n as u32);
			out.oa.push(a);
			out.ov.push(v);
		}
		out
	}

	/// Per-neuron distinct-address counts for both layers, computed in Rust.
	/// Replaces a Python loop over export_cells() that materialised one 3-tuple
	/// PER CELL PER GENOME PER GENERATION just to increment two counters.
	fn cell_fill_counts(&self) -> (Vec<usize>, Vec<usize>)
	{
		let s = (0..self.state_neurons)
			.map(|n| self.state_memory.neuron_entries(n).len())
			.collect();
		let o = (0..self.num_motors * self.levels_per_motor)
			.map(|n| self.output_memory.neuron_entries(n).len())
			.collect();
		(s, o)
	}

	/// Restore a snapshot from export_cells: clear both memories and re-import.
	pub fn restore_cells(
		&mut self,
		state_cells: Vec<(usize, u64, u8)>,
		output_cells: Vec<(usize, u64, u8)>,
	)
	{
		self.state_memory.reset();
		self.output_memory.reset();
		self.state_memory.import(&state_cells);
		self.output_memory.import(&output_cells);
	}

	/// Overwrite the throttle accumulator (delta-control integrator). DAGGER
	/// calls this when the EXPERT drives the sim, so the controller's
	/// integrator stays synced to the actually-applied PWM and the next step's
	/// delta is computed from the correct baseline.
	fn set_pwm(&mut self, pwm: Vec<f32>)
	{
		let n = self.num_motors.min(pwm.len());
		self.pwm[..n].copy_from_slice(&pwm[..n]);
	}

	/// Write a single cell into the state layer memory.
	fn write_state_cell(&self, neuron_idx: usize, address: u64, value: u8) -> PyResult<bool>
	{
		if neuron_idx >= self.state_neurons
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"state neuron_idx {} >= state_neurons {}",
				neuron_idx, self.state_neurons
			)));
		}
		Ok(
			self
				.state_memory
				.write_cell(neuron_idx, address, value & 0x3, true),
		)
	}

	/// Write a single cell into the output layer memory.
	fn write_output_cell(&self, neuron_idx: usize, address: u64, value: u8) -> PyResult<bool>
	{
		let n_out = self.num_motors * self.levels_per_motor;
		if neuron_idx >= n_out
		{
			return Err(pyo3::exceptions::PyValueError::new_err(format!(
				"output neuron_idx {} >= num_motors * levels_per_motor = {}",
				neuron_idx, n_out
			)));
		}
		Ok(
			self
				.output_memory
				.write_cell(neuron_idx, address, value & 0x3, true),
		)
	}

	/// Non-PyResult versions for crate-internal use (e.g. dagger_train batch
	/// path). Silently drop out-of-range writes — bad init-cell triples would
	/// already have been filtered upstream by `_filter_inherited_cells`.
	pub fn write_state_cell_internal(&self, neuron_idx: usize, address: u64, value: u8) -> bool
	{
		if neuron_idx >= self.state_neurons
		{
			return false;
		}
		self
			.state_memory
			.write_cell(neuron_idx, address, value & 0x3, true)
	}
	pub fn write_output_cell_internal(&self, neuron_idx: usize, address: u64, value: u8) -> bool
	{
		let n_out = self.num_motors * self.levels_per_motor;
		if neuron_idx >= n_out
		{
			return false;
		}
		self
			.output_memory
			.write_cell(neuron_idx, address, value & 0x3, true)
	}

	/// Read the raw output cells from the last step() call (or zeros if step
	/// has not yet been called this episode). Length = num_motors * levels_per_motor.
	/// Each entry is a QSR value in [0, 3]. Pass to monotonicity_violations()
	/// or strategy_5_qsr_weighted() to derive auxiliary signals.
	pub fn get_last_output_cells(&self) -> Vec<u8>
	{
		self.last_output_cells.clone()
	}

	/// Raw (pre-threshold) observation feature values from the last compute_features
	/// call — length num_features (9 base + enabled H2 extras). The Python threshold-
	/// fitter drives an untrained controller and collects these so the thermometer is
	/// calibrated on the SAME values step() encodes (single source of truth, no Python
	/// re-derivation of the stateful integral). Zeros before the first step().
	pub fn get_last_feature_vector(&self) -> Vec<f32>
	{
		self.last_feature_vector.clone()
	}

	/// WNN-11 (FSM12 response sweep): READ-ONLY — what the output banks decide for `feats`
	/// (length num_features), without stepping the plant. Runs the in-flight decision
	/// (encode, ring, state + output lookups, decode, inner loop) on a CLONE: this
	/// controller is untouched. `obs = (gyro, accel, target_attitude)` first advances the
	/// clone's observation context as the next step() would; with `feats` = that step's
	/// features the result IS that step's decision. `obs = None` decides in the context
	/// the last step left. Returns (raw_decode per bank ∈ [0,1] pre action scaling,
	/// action = what step() returns, CTBR held setpoint or None, output cells).
	#[pyo3(signature = (feats, gyro, obs = None))]
	pub fn decide_from_features(
		&self,
		feats: Vec<f32>,
		gyro: [f32; 3],
		obs: Option<([f32; 3], [f32; 3], [f32; 3])>,
	) -> PyResult<(Vec<f32>, Vec<f32>, Option<[f64; 4]>, Vec<u8>)>
	{
		let p = self.decide_probe(&feats, gyro, obs).map_err(pyo3::exceptions::PyValueError::new_err)?;
		Ok((p.raw_decode, p.action, p.setpoint, p.output_cells))
	}

	/// Threshold-fitter hook (obs_pwm ladder fix, 13/09/2026): hand the feature
	/// controller the teacher's PREVIOUS-step motor pwm before step(), so the pwm
	/// features it samples follow a real operating spread instead of sitting at
	/// the anchor (which made the quantile ladder degenerate: every threshold =
	/// anchor, and any deploy deviation flipped all 32 pwm bits). Motor space in;
	/// un-mixed to controls under decouple. Deploy never calls this.
	#[pyo3(name = "set_pwm_accumulator")]
	pub fn set_pwm_accumulator_py(&mut self, motor_pwm: [f32; 4])
	{
		self.set_pwm_accumulator(motor_pwm);
	}

	/// CTRL-39 (ABI 42): tell the controller what the plant ACTUALLY received this
	/// step (every rotor), after step() — DOB Fix A's observe_applied, for Python
	/// hosts where something else flies (the threshold fitter's PID rollout). The
	/// d̂ observers and the lagged obs_pwm actuator twin read it on the next step.
	#[pyo3(name = "observe_applied")]
	pub fn observe_applied_py(&mut self, applied: Vec<f32>)
	{
		self.observe_applied_slice(&applied);
	}

	/// Number of observation features (9 base + enabled H2 error/integral extras).
	pub fn num_features(&self) -> usize
	{
		self.num_features
	}

	/// QSR-aware single-step training of the OUTPUT layer.
	///
	/// Call AFTER step() — this uses the state buffer that step() just
	/// produced as the input to the output layer, and nudges the output
	/// cells at the addresses that step() just read toward the supplied
	/// target PWM (thermometer-encoded: bit i of motor m is "TRUE" iff
	/// target_pwm[m] * levels_per_motor >= i + 1).
	///
	/// This is the simplified one-step "EDRA on output only" — the state
	/// layer is NOT trained here. It's the minimum viable QSR-aware
	/// training: enough to validate that PID-supervised cells actually
	/// produce PID-like PWM at inference time.
	///
	/// SINGLE SOURCE OF TRUTH for encoding a per-motor ABSOLUTE commit target
	/// (motor PWM, or under decouple a control: throttle∈[0,1] / torque∈[-1,1])
	/// into the [0,1] raw-decode target that `decode_outputs` inverts. Under
	/// absolute+decouple, torque banks (m>=1) decode as (raw-0.5)*2 ∈ [-1,1], so
	/// the inverse is raw = τ/2 + 0.5 — without it, neutral torque (0) would train
	/// toward raw 0 = MAX NEGATIVE torque, making hover unlearnable. Throttle,
	/// non-decouple, and the delta path (which encodes via delta_to_decoded at its
	/// own call sites) all map directly with a clamp. EVERY training-commit site
	/// MUST call this so the encode can never drift from decode_outputs again
	/// (the absolute+decouple torque bug, 20/06/2026, was this drift across 6
	/// duplicated sites).
	///
	/// ABI 38 CTBR: the label is a bank setpoint (collective deviation / body rate)
	/// and encodes through the bank alphabet (CtbrSpec::encode) — delta or not, the
	/// same absolute-label convention the motor delta path keeps.
	#[inline]
	pub(crate) fn output_decode_target(&self, motor: usize, target: f32) -> f32
	{
		if let Some(c) = self.ctbr.as_ref()
		{
			c.spec.encode(motor, target, self.neutral)
		}
		else if !self.delta_control && self.decouple_outputs && motor >= 1
		{
			(target * 0.5 + 0.5).clamp(0.0, 1.0)
		}
		else if self.delta_control && self.delta_label_scale != 1.0
		{
			// Label scale (see the field): widen the deviation from the decode
			// neutral BEFORE the antagonist grid floors it. s == 1 takes the
			// legacy branch below, bit-identical.
			(self.neutral + self.delta_label_scale * (target - self.neutral)).clamp(0.0, 1.0)
		}
		else
		{
			target.clamp(0.0, 1.0)
		}
	}

	/// Returns the number of cells modified.
	fn train_output_step(&mut self, target_pwm: [f32; 4]) -> usize
	{
		// Use the EXACT output-layer input step() built (Mealy: [frame | state]),
		// so we nudge the cells at the addresses step() actually read.
		let output_input = self.last_output_layer_input.clone();
		if output_input.is_empty()
		{
			return 0; // step() not called yet
		}

		let num_out = self.num_motors * self.levels_per_motor;
		let levels = self.levels_per_motor;
		let mut writes = 0usize;
		for n in 0..num_out
		{
			let motor = n / levels;
			let level_idx = n % levels;
			// Delta-control: target the DELTA decode level (from pwm_prev), not
			// the absolute PWM — matches what step() decodes.
			let d_target = if self.delta_control
			{
				self.delta_label_target(motor, target_pwm[motor] - self.leaked_baseline(motor))
			}
			else
			{
				self.output_decode_target(motor, target_pwm[motor])
			};
			let target_true = self.otb(d_target, level_idx);

			let conn_start = n * self.output_bits_per_neuron;
			let conn_end = conn_start + self.output_bits_per_neuron;
			let address = ram_core::neuron_memory::compute_address_sparse(
				&output_input,
				&self.output_connections[conn_start..conn_end],
				self.output_bits_per_neuron,
			);
			let current = self.output_memory.read_cell(n, address);
			let new_value = CellMode::of(self.memory_mode).nudge_step(current, target_true);
			if new_value != current
			{
				self.output_memory.write_cell(n, address, new_value, true);
				writes += 1;
			}
		}
		writes
	}

	/// QSR-aware training of the STATE layer. Requires
	/// `state_neurons == num_motors * levels_per_motor` (matches the
	/// identity-mapping assumption from Python's _solve_output).
	///
	/// Uses the LAST sensor frame + recurrent state that step() built
	/// (cached internally in `input_history` and `prev_state`). For each
	/// state neuron, nudges its cell at the recently-read address toward
	/// the target PWM bit corresponding to (this neuron's index).
	///
	/// Returns the number of cells modified (or 0 if the architecture
	/// constraint is violated).
	fn train_state_step(&mut self, target_pwm: [f32; 4]) -> usize
	{
		let total_target_bits = self.num_motors * self.levels_per_motor;
		if self.state_neurons != total_target_bits
		{
			return 0;
		}
		if self.last_state_layer_input.is_empty()
		{
			// step() must run first to populate last_state_layer_input.
			return 0;
		}
		let input_bits = &self.last_state_layer_input;

		let levels = self.levels_per_motor;
		let mut writes = 0usize;
		for n in 0..self.state_neurons
		{
			let motor = n / levels;
			let level_idx = n % levels;
			let p = self.output_decode_target(motor, target_pwm[motor]);
			let target_true = (p * levels as f32) as usize > level_idx;

			let conn_start = n * self.state_bits_per_neuron;
			let conn_end = conn_start + self.state_bits_per_neuron;
			let address = ram_core::neuron_memory::compute_address_sparse(
				input_bits,
				&self.state_connections[conn_start..conn_end],
				self.state_bits_per_neuron,
			);
			let current = self.state_memory.read_cell(n, address);
			let new_value = CellMode::of(self.memory_mode).nudge_step(current, target_true);
			if new_value != current
			{
				self.state_memory.write_cell(n, address, new_value, true);
				writes += 1;
			}
		}
		writes
	}

	/// Combined: do one step() + one train_state_step() + one
	/// train_output_step() in a single Python call. This is the
	/// per-timestep hot path for training. The `target_pwm` is the PID
	/// teacher's action at this step.
	///
	/// When `state_neurons == num_motors * levels_per_motor`, both
	/// layers get trained (the "identity assumption" path). Otherwise
	/// only the output layer is trained (state-layer training is a
	/// no-op pending the full constraint-solver port).
	///
	/// Returns (pwm_from_controller, total_cells_written).
	fn step_and_train(
		&mut self,
		gyro: [f32; 3],
		accel: [f32; 3],
		target_attitude: [f32; 3],
		target_pwm: [f32; 4],
	) -> (Vec<f32>, usize)
	{
		let pwm = self.step(gyro, accel, target_attitude);
		let s_writes = self.train_state_step(target_pwm);
		let o_writes = self.train_output_step(target_pwm);
		(pwm, s_writes + o_writes)
	}

	/// Real per-motor EDRA-BPTT training step (lifts the n_state==n_output
	/// identity-assumption restriction of step_and_train).
	///
	/// Call AFTER step(). For each motor independently (256 neurons over the
	/// 2·state_neurons state-bit input space — tractable, unlike the joint
	/// 1024-neuron solve), the QSR constraint solver finds the desired
	/// state-layer output that would make that motor's thermometer PWM
	/// correct. The 4 per-motor desired states are vote-aggregated into a
	/// single state target; then:
	///   - the output layer is committed toward the target PWM (direct nudge), and
	///   - the state layer is committed toward the aggregated desired state.
	///
	/// Returns (state_cells_written, output_cells_written).
	fn edra_train_step(&mut self, target_pwm: [f32; 4], topk_per_neuron: usize) -> (usize, usize)
	{
		let levels = self.levels_per_motor;
		let obpn = self.output_bits_per_neuron;
		let state_bits_in = self.state_neurons; // 1 bit (QSR MSB) per state neuron (was 2·)

		// Output-layer input step() used (Mealy): [current frame | new_state].
		// The frame bits are immutable inputs; the solve adjusts only the state
		// bits (the tail), so n_immutable = frame_bits.
		let output_input = self.last_output_layer_input.clone();
		if output_input.is_empty()
		{
			return (0, 0); // step() not called yet
		}
		let frame_bits = self.num_features * self.bits_per_feature;
		let out_input_len = output_input.len(); // frame_bits + state_bits_in

		// Per-motor output solve -> vote per STATE bit (the solvable tail).
		// vote[i] > 0 -> motors want state bit i TRUE; < 0 -> FALSE; 0 -> keep.
		let mut vote = vec![0i32; state_bits_in];
		for m in 0..self.num_motors
		{
			// Output target: in delta-control mode the teacher's absolute
			// target_pwm becomes the DELTA needed from the pre-step throttle
			// (pwm_prev), encoded back to a decode level; otherwise it is the
			// absolute PWM. Then thermometer-encode it.
			let d_target = if self.delta_control
			{
				self.delta_label_target(m, target_pwm[m] - self.leaked_baseline(m))
			}
			else
			{
				self.output_decode_target(m, target_pwm[m])
			};
			let motor_target: Vec<bool> = (0..levels).map(|i| self.otb(d_target, i)).collect();

			let conn_start = m * levels * obpn;
			let conn_end = (m + 1) * levels * obpn;
			let motor_conns = &self.output_connections[conn_start..conn_end];

			let base = m * levels;
			// Reachable-address solver: enumerate trained cells from the sparse
			// memory + low-Hamming untrained, instead of scanning 2^obpn. Exact
			// (verified vs exhaustive) and ~1000x fewer address evaluations.
			let entries_fn = |nn: usize| self.output_memory.neuron_entries(base + nn);
			let solved = solve_partial_connectivity_qsr_reachable(
				entries_fn,
				ram_core::neuron_memory::EMPTY_U8,
				motor_conns,
				levels,
				obpn,
				out_input_len,
				&output_input,
				&motor_target,
				frame_bits,
				topk_per_neuron,
				self.memory_mode,
			);
			if let Some(sol) = solved
			{
				for i in 0..state_bits_in
				{
					vote[i] += if sol[frame_bits + i] { 1 } else { -1 };
				}
			}
		}

		let desired_state_bits: Vec<bool> = (0..state_bits_in)
			.map(|i| {
				if vote[i] > 0
				{
					true
				}
				else if vote[i] < 0
				{
					false
				}
				else
				{
					output_input[frame_bits + i]
				}
			})
			.collect();

		// Commit OUTPUT layer toward target PWM at the current state address.
		let o_writes = self.train_output_step(target_pwm);

		// Commit STATE layer toward the aggregated desired state, at the
		// state-layer input step() cached. desired QSR value per neuron =
		// 2·bit_msb + bit_lsb (matches step()'s QSR encode/decode).
		let input = self.last_state_layer_input.clone();
		let mut s_writes = 0usize;
		if !input.is_empty()
		{
			for n in 0..self.state_neurons
			{
				// desired_state_bits is now sn bits (fire-bit/side per neuron) →
				// drive the cell fully to that side (mode-native TRUE/FALSE).
				let target_val: u8 = if desired_state_bits[n]
				{
					CellMode::of(self.memory_mode).true_cell()
				}
				else
				{
					CellMode::of(self.memory_mode).false_cell()
				};
				let conn_start = n * self.state_bits_per_neuron;
				let conn_end = conn_start + self.state_bits_per_neuron;
				let address = compute_address_sparse(
					&input,
					&self.state_connections[conn_start..conn_end],
					self.state_bits_per_neuron,
				);
				let current = self.state_memory.read_cell(n, address);
				let new_value = CellMode::of(self.memory_mode).nudge_toward_value(current, target_val);
				if new_value != current
				{
					self.state_memory.write_cell(n, address, new_value, true);
					s_writes += 1;
				}
			}
		}
		(s_writes, o_writes)
	}

	/// ABI 35: the plant's motor-lag settling time T (s) for the d̂ observer —
	/// the host passes the SAME T it gives AttitudeSim::set_motor_lag (and the
	/// teachers). T <= 0 ⇒ off (bit-identical to ABI 34).
	pub fn set_observer_motor_lag(&mut self, settling_time_s: f32)
	{
		self.set_observer_motor_lag_core(settling_time_s);
	}

	/// ABI 36: true when the obs_pwm feature reports the DELIVERED actuator (obs_pwm
	/// on and an observer lag armed by the host) — the provenance convention.
	#[pyo3(name = "obs_pwm_delivered")]
	pub fn obs_pwm_delivered_py(&self) -> bool
	{
		self.obs_pwm_delivered()
	}

	/// Multi-step EDRA-BPTT over a teacher-forced window (absolute-PWM mode).
	///
	/// Given W steps of (gyro, accel, target, pid_pwm) -- typically a PID-driven
	/// rollout segment -- this:
	///   1. Forward-rolls the controller W steps, RECORDING each step's
	///      state-layer input, output-layer input, and recurrent state.
	///   2. Propagates desired states BACKWARD through the recurrence. Each
	///      step's desired state combines (a) the state that makes its output
	///      match PID (per-motor output solve + vote) and (b) the state that
	///      TRANSITIONS into the next step's desired state (solve the state layer
	///      for the prev-state that yields d_s[t+1], sensor bits immutable).
	///   3. Commits both layers per step toward those targets.
	///
	/// This trains the recurrence at the TRAJECTORY level -- the thing per-step
	/// EDRA cannot -- so the recurrent state can carry a stable integral instead
	/// of accumulating per-step-imitation noise. Resets the recurrent buffers at
	/// window start. Returns (state_writes, output_writes).
	/// TARGET-LEVELS redundancy (16/08/2026): N output neurons per motor share
	/// `t` distinct thermometer thresholds (training-side only; decode
	/// unchanged). 0 or >= levels resets to legacy. Errors on divisibility.
	pub fn set_target_levels(&mut self, t: usize) -> PyResult<()>
	{
		self
			.set_target_levels_core(t)
			.map_err(pyo3::exceptions::PyValueError::new_err)
	}

	#[pyo3(signature = (gyros, accels, targets, pid_pwms, topk_per_neuron = 4, reset_state = true, protect_learned = false, state_integral_targets = None, init_yaw = 0.0, att_errs = None, write_priority_err = false, write_err_floor_deg = 0.0, student_pwms = None, label_base = None, replay_obs = None))]
	#[allow(clippy::too_many_arguments)]
	pub fn bptt_train_window(
		&mut self,
		gyros: Vec<[f32; 3]>,
		accels: Vec<[f32; 3]>,
		targets: Vec<[f32; 3]>,
		pid_pwms: Vec<[f32; 4]>,
		topk_per_neuron: usize,
		reset_state: bool,
		protect_learned: bool,
		// Option A: per-step NORMALIZED PID integral (roll,pitch,yaw)∈[-1,1]. When
		// provided AND WNN_STATE_INTEGRAL_TARGET=1, the state layer is committed
		// toward a thermometer encoding of this integral (a DIRECT, dense target)
		// instead of the fragile indirect output∧transition solve — so the
		// recurrent state actually learns to be the integrator. Default None →
		// unchanged behaviour.
		state_integral_targets: Option<Vec<[f32; 3]>>,
		// Yaw-anchor: this window's trajectory initial yaw (rad); seeds yaw_heading on
		// the reset_state window. 0.0 ⇒ legacy. Stashed so the shared reader picks it up.
		init_yaw: f32,
		// L4 (magnitude-priority writes): per-step |attitude err| (rad), aligned
		// with `gyros`. None / wrong length ⇒ both L4 features silently OFF (the
		// legacy walk). Single-layer (sn=0) only — sn>0 records are order-coupled
		// (d's commits feed d-1's solve), so the flags are ignored there.
		att_errs: Option<Vec<f32>>,
		// Arm A: commit records in ascending-|err| order (highest-error record
		// writes LAST and owns contested cells; BINARY is last-writer-wins).
		write_priority_err: bool,
		// Arm B: skip output commits for records below this |err| floor (deg).
		write_err_floor_deg: f32,
		// DOB Fix A: the APPLIED motor pwm per step, recorded at rollout
		// (traj.student_pwms — trim/exploration/expert override included), so the
		// replay's d̂ observer sees the same input stream deploy saw. Without it
		// the accumulator sat frozen at hover through the whole replay and the
		// dhat feature bits trained on addresses deploy never reads. REQUIRED
		// (length-aligned with gyros) whenever the observer is on; None is only
		// legal for dhat-free controllers.
		student_pwms: Option<Vec<[f32; 4]>>,
		// True-delta label: the per-step baseline recorded at rollout
		// (TrajectoryRs.label_base), length-aligned with gyros. REQUIRED when
		// dagger_label_delta is on; ignored otherwise.
		label_base: Option<Vec<[f32; 4]>>,
		// Stale-altitude-features fix (11/09/2026): the per-step vertical/horizontal
		// observation this window's steps were addressed on at rollout
		// (TrajectoryRs.vert_obs/horiz_obs), sliced like gyros. REQUIRED (guard)
		// whenever any vertical/horizontal feature is on; None is only legal for a
		// controller with all of them off.
		replay_obs: Option<ReplayObs>,
	) -> (usize, usize)
	{
		let w = gyros.len();
		let plan = match self.bptt_prepare_checked(
			&gyros,
			&accels,
			&targets,
			&pid_pwms,
			reset_state,
			state_integral_targets.as_deref(),
			init_yaw,
			student_pwms.as_deref(),
			label_base.as_deref(),
			replay_obs.as_ref(),
		)
		{
			Some(p) => p,
			None => return (0, 0),
		};
		let l4 = crate::bptt_plan::BpttL4 {
			att_errs: att_errs.as_deref(),
			window_len: w,
			write_priority_err,
			write_err_floor_deg,
		};
		self.bptt_walk_cpu(&plan, topk_per_neuron, protect_learned, &l4)
	}

	// =========================================================================
	// State-splitting trainer (WNN_STATE_SPLIT). Design doc:
	// .claude/plans/controller_state_splitting_design.md
	//
	// A sibling to bptt_train_window — it does NOT replace it. Conflict-driven
	// constructive state induction: roll episodes on the CURRENT memory, find
	// where the SAME output-layer input is forced to DIFFERENT PWMs (a conflict
	// the memoryless output cannot satisfy), then plant a state distinction that
	// separates the histories. Phase 2 = scan + discriminative walk (Type-1).
	// =========================================================================

	/// Phase-2 scan: roll + record + bucket by output-layer input + flag PWM
	/// disagreement beyond `tau`. Read-only. Returns
	/// (num_records, [(spread, [(ep, step), ...]), ...]) worst-conflict-first —
	/// for inspection and the Phase-2 test.
	#[pyo3(signature = (gyros, accels, targets, pid_pwms, replay_obs, tau = 0.1))]
	#[allow(clippy::type_complexity)]
	fn split_scan(
		&mut self,
		gyros: Vec<Vec<[f32; 3]>>,
		accels: Vec<Vec<[f32; 3]>>,
		targets: Vec<Vec<[f32; 3]>>,
		pid_pwms: Vec<Vec<[f32; 4]>>,
		replay_obs: Vec<ReplayObs>,
		tau: f32,
	) -> (usize, Vec<(f32, Vec<(usize, usize)>)>)
	{
		let (out_ins, pwms, ep_of, step_of, _sif, _sil, _epl) =
			self.split_record(&gyros, &accels, &targets, &pid_pwms, Some(&replay_obs));
		let conflicts = crate::controller_split::scan_conflicts(&out_ins, &pwms, tau);
		let report = conflicts
			.iter()
			.map(|c| {
				let coords: Vec<(usize, usize)> = c
					.instances
					.iter()
					.map(|&i| (ep_of[i], step_of[i]))
					.collect();
				(c.spread, coords)
			})
			.collect();
		(out_ins.len(), report)
	}

	/// Phase-2 state-splitting: ONE greedy round (k=1). Roll + scan; take the
	/// worst conflict; run the discriminative backward walk; if a clean (Type-1)
	/// separator is found plant a latch (TYPE-1); else if the conflict is
	/// explained by an accumulated count install a thermometer counter (TYPE-2);
	/// retrain the output; re-scan to confirm resolution. Design doc §10 Phase 2-3.
	/// Returns:
	///   (conflicts_before, conflicts_after, mode, bit, lag_or_levels, score,
	///    direction, n_planted)
	/// where mode: 0 none / 1 TYPE-1 latch / 2 TYPE-2 counter; bit is the
	/// separator/accumulator feature (-1 if none); lag_or_levels is the TYPE-1 lag
	/// or TYPE-2 level count; score is gain (TYPE-1) or |corr| (TYPE-2); direction
	/// is high_on (TYPE-1) or count-up (TYPE-2); n_planted is state neurons written.
	#[pyo3(signature = (gyros, accels, targets, pid_pwms, replay_obs, tau = 0.1, clean_gain = 0.999, accum_corr = 0.9))]
	#[allow(clippy::type_complexity)]
	fn split_train(
		&mut self,
		gyros: Vec<Vec<[f32; 3]>>,
		accels: Vec<Vec<[f32; 3]>>,
		targets: Vec<Vec<[f32; 3]>>,
		pid_pwms: Vec<Vec<[f32; 4]>>,
		replay_obs: Vec<ReplayObs>,
		tau: f32,
		clean_gain: f32,
		accum_corr: f32,
	) -> (usize, usize, i64, i64, i64, f32, bool, i64)
	{
		// Planting is mode-aware (cell_mode::plant_cell, Luiz 12/07/2026): QUAD
		// keeps the historical strong-on/soft-off lattice; TERNARY/BINARY plant
		// hard TRUE/FALSE (last-write-wins — no soft states to preserve).
		// 1. record (bootstrap roll on current memory)
		let (out_ins, pwms, ep_of, step_of, sif, sil, epl) =
			self.split_record(&gyros, &accels, &targets, &pid_pwms, Some(&replay_obs));
		// 2. scan
		let conflicts = crate::controller_split::scan_conflicts(&out_ins, &pwms, tau);
		let conflicts_before = conflicts.len();
		if conflicts.is_empty()
		{
			return (0, 0, 0, -1, -1, 0.0, false, 0);
		}
		// episode-major record starts
		let mut ep_start = vec![0usize; epl.len()];
		let mut acc = 0usize;
		for (e, &len) in epl.iter().enumerate()
		{
			ep_start[e] = acc;
			acc += len;
		}
		// candidate bits = frame bits (< sensor_window) some state neuron observes
		let frame_bits = self.num_features * self.bits_per_feature;
		let sensor_window = self.input_window_k * frame_bits;
		let mut candidate_bits: Vec<usize> = self
			.state_connections
			.iter()
			.map(|&x| x as usize)
			.filter(|&b| b < sensor_window)
			.collect();
		candidate_bits.sort_unstable();
		candidate_bits.dedup();

		// worst conflict (greedy k=1); label high/low by the max-spread motor
		let c = &conflicts[0];
		let labels = crate::controller_split::label_high_low(&c.instances, &pwms);
		let max_lag = c.instances.iter().map(|&i| step_of[i]).min().unwrap_or(0);

		// 3. TYPE-1: discriminative walk for a clean single-(bit,lag) separator
		let sep = crate::controller_split::discriminative_walk(
			&c.instances,
			&labels,
			&ep_of,
			&step_of,
			&ep_start,
			&sif,
			sil,
			&candidate_bits,
			max_lag,
		);
		let (mut mode, mut sbit, mut slag_lv, mut sscore, mut sdir, mut n_planted) =
			(0i64, -1i64, -1i64, 0.0f32, false, 0i64);

		let no_used = vec![false; self.state_neurons];
		if let Some(s) = sep.as_ref().filter(|s| s.gain >= clean_gain)
		{
			if let Some(neuron) = self.split_plant_latch(s.bit, s.high_on, &no_used, &sif, sil)
			{
				mode = 1;
				sbit = s.bit as i64;
				slag_lv = s.lag as i64;
				sscore = s.gain;
				sdir = s.high_on;
				n_planted = 1;
				let _ = neuron;
				self.split_retrain_output(&gyros, &accels, &targets, &pid_pwms, Some(&replay_obs), false);
			}
		}

		// 4. TYPE-2: no clean stump → is the conflict explained by an accumulated
		//    count? (the integral signal). Correlate each feature's window-count
		//    with the disagreeing motor's PWM.
		if mode == 0
		{
			// disagreeing motor = the one with the largest spread across instances
			let mut best_m = 0usize;
			let mut best_s = -1.0f32;
			for m in 0..self.num_motors
			{
				let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
				for &i in &c.instances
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
			let pwm_scalar: Vec<f32> = c.instances.iter().map(|&i| pwms[i][best_m]).collect();
			// 4a. BIDIRECTIONAL (mode 3): a signed net count that must UNWIND — try
			//     first when the chain is wide enough (sbpn>=5) to hold an up/down
			//     counter. Resolves conflicts an increment-only integral cannot.
			if self.state_bits_per_neuron >= 5
			{
				let bi = crate::controller_split::detect_accumulator_bidir(
					&c.instances,
					&pwm_scalar,
					&ep_of,
					&step_of,
					&ep_start,
					&sif,
					sil,
					&candidate_bits,
					max_lag,
				);
				if let Some(b) = bi.filter(|b| b.corr >= accum_corr)
				{
					if let Some(neurons) =
						self.split_install_counter_bidir(b.up, b.dn, self.state_neurons, &no_used)
					{
						mode = 3;
						sbit = b.up as i64;
						slag_lv = neurons.len() as i64;
						sscore = b.corr;
						sdir = true;
						n_planted = neurons.len() as i64;
						self.split_retrain_output(&gyros, &accels, &targets, &pid_pwms, Some(&replay_obs), false);
					}
				}
			}
			// 4b. INCREMENT-only (mode 2): the saturating integral.
			let accum = crate::controller_split::detect_accumulator(
				&c.instances,
				&pwm_scalar,
				&ep_of,
				&step_of,
				&ep_start,
				&sif,
				sil,
				&candidate_bits,
				max_lag,
			);
			if mode == 0
			{
				if let Some(a) = accum.filter(|a| a.corr >= accum_corr)
				{
					if let Some(neurons) =
						self.split_install_counter(a.bit, self.state_neurons, &no_used, &sif, sil)
					{
						mode = 2;
						sbit = a.bit as i64;
						slag_lv = neurons.len() as i64;
						sscore = a.corr;
						sdir = a.up;
						n_planted = neurons.len() as i64;
						self.split_retrain_output(&gyros, &accels, &targets, &pid_pwms, Some(&replay_obs), false);
					}
				}
			}
		}

		// 5. re-scan
		let (out_ins2, pwms2, _e2, _s2, _f2, _l2, _p2) =
			self.split_record(&gyros, &accels, &targets, &pid_pwms, Some(&replay_obs));
		let conflicts_after = crate::controller_split::scan_conflicts(&out_ins2, &pwms2, tau).len();
		(
			conflicts_before,
			conflicts_after,
			mode,
			sbit,
			slag_lv,
			sscore,
			sdir,
			n_planted,
		)
	}

	/// Phase-4 state-splitting: the MULTI-ROUND consistency loop. Bootstraps from
	/// the memoryless controller and, each round, scans conflicts and commits up
	/// to k(round) of them (the worst first) before re-rolling + retraining the
	/// output. k(round) = k_start + round implements the greedy→batch anneal
	/// (design §7): few splits/round early when distinctions interact strongly,
	/// more later when residual conflicts are independent. A `used` guard enforces
	/// the collision rule (one distinction per neuron). Converges when no conflict
	/// exceeds tau, or stalls when a round resolves nothing. Returns
	///   (rounds_run, conflicts_final, planted_total, committed_per_round,
	///    saturation_pressure, connectivity_wish_bits)
	/// where the last two are the trainer's half of the GA handshake (design §8):
	/// saturation_pressure = unresolved conflicts whose separator IS observed
	/// (grow state_neurons); connectivity_wish_bits = state-input positions a
	/// separator wanted but no neuron observes (route a neuron there).
	#[pyo3(signature = (gyros, accels, targets, pid_pwms, tau = 0.1, clean_gain = 0.999, accum_corr = 0.9, max_rounds = 5, k_start = 1, coarse_target = 0, selective_output = false, init_yaws = vec![], replay_obs = vec![]))]
	#[allow(clippy::type_complexity, clippy::too_many_arguments)]
	pub fn split_train_loop(
		&mut self,
		gyros: Vec<Vec<[f32; 3]>>,
		accels: Vec<Vec<[f32; 3]>>,
		targets: Vec<Vec<[f32; 3]>>,
		pid_pwms: Vec<Vec<[f32; 4]>>,
		tau: f32,
		clean_gain: f32,
		accum_corr: f32,
		max_rounds: usize,
		k_start: usize,
		coarse_target: usize,
		selective_output: bool,
		// Yaw-anchor: per-episode initial yaw (rad), parallel to gyros' episodes. Empty
		// ⇒ legacy 0.0 seed. Stashed so split_record/split_retrain_output re-seed yaw.
		init_yaws: Vec<f32>,
		// Stale-altitude-features fix: per-episode replay observation streams,
		// parallel to gyros' episodes (TrajectoryRs.vert_obs/horiz_obs).
		replay_obs: Vec<ReplayObs>,
	) -> (usize, usize, usize, Vec<usize>, usize, Vec<usize>)
	{
		// Single-layer fast path (sn=0, 19/07/2026): no state layer → nothing to
		// split into. Return zeroed stats so WNN_STATE_SPLIT=1 recipes stay valid;
		// the caller (dagger_train) then trains via the (fast) non-split path.
		if self.state_neurons == 0
		{
			return (0, 0, 0, Vec::new(), 0, Vec::new());
		}
		// CTRL-40 (was the DOB Fix A refusal): the split replays re-apply the RECORDED
		// d̂ (ReplayObs.dhat, required by replay_dhat_guard), so obs_dhat + state-split
		// trains on exactly the values deploy produced.
		// Mode-aware like split_train: planting goes through cell_mode::plant_cell.
		self.pending_init_yaws = init_yaws;
		// Adaptive coarse-signature bucketing when coarse_target>0 (real
		// trajectories); exact full-frame when 0 (synthetic fixtures). Closure
		// captures the frame layout so both scan sites stay consistent.
		let frame_bits_c = self.num_features * self.bits_per_feature;
		let bpf_c = self.bits_per_feature;
		// Capture num_features as a Copy local so the closure does NOT borrow
		// &self (else it conflicts with the &mut self split_record/retrain calls).
		let num_features_c = self.num_features;
		let scan = |outs: &[Vec<bool>], pw: &[[f32; 4]]| -> Vec<crate::controller_split::Conflict> {
			if coarse_target > 0
			{
				crate::controller_split::scan_conflicts_coarse(
					outs,
					pw,
					tau,
					bpf_c,
					num_features_c,
					frame_bits_c,
					coarse_target,
				)
				.0
			}
			else
			{
				crate::controller_split::scan_conflicts(outs, pw, tau)
			}
		};
		let frame_bits = self.num_features * self.bits_per_feature;
		let sensor_window = self.input_window_k * frame_bits;
		let mut candidate_bits: Vec<usize> = self
			.state_connections
			.iter()
			.map(|&x| x as usize)
			.filter(|&b| b < sensor_window)
			.collect();
		candidate_bits.sort_unstable();
		candidate_bits.dedup();

		let mut used = vec![false; self.state_neurons];
		let mut planted_total = 0usize;
		let mut per_round: Vec<usize> = Vec::new();
		let mut rounds_run = 0usize;
		let profile = std::env::var("WNN_SPLIT_PROFILE")
			.map(|s| s == "1")
			.unwrap_or(false);

		for round in 0..max_rounds
		{
			let t_rec = std::time::Instant::now();
			let (out_ins, pwms, ep_of, step_of, sif, sil, epl) =
				self.split_record(&gyros, &accels, &targets, &pid_pwms, Some(&replay_obs));
			let d_rec = t_rec.elapsed();
			let t_scan = std::time::Instant::now();
			let conflicts = scan(&out_ins, &pwms);
			let d_scan = t_scan.elapsed();
			if conflicts.is_empty()
			{
				break; // converged
			}
			rounds_run = round + 1;
			let mut ep_start = vec![0usize; epl.len()];
			let mut acc = 0usize;
			for (e, &len) in epl.iter().enumerate()
			{
				ep_start[e] = acc;
				acc += len;
			}
			if profile
			{
				let tot_inst: usize = conflicts.iter().map(|c| c.instances.len()).sum();
				let max_inst = conflicts
					.iter()
					.map(|c| c.instances.len())
					.max()
					.unwrap_or(0);
				eprintln!(
					"[SPLIT_PROFILE] round {round}: records={} conflicts={} tot_inst={} max_inst={} candidate_bits={} | record={:.2?} scan={:.2?}",
					out_ins.len(), conflicts.len(), tot_inst, max_inst, candidate_bits.len(), d_rec, d_scan
				);
			}
			let t_res = std::time::Instant::now();
			let k = k_start + round; // greedy → batch anneal
			let mut committed = 0usize;
			let mut attempts = 0usize;
			for c in conflicts.iter()
			{
				if committed >= k
				{
					break;
				}
				// Bound the resolve calls per round. `conflicts` is sorted worst-first, and
				// each split_resolve_conflict is O(candidate_bits²·128). Normal genomes reach
				// `k` commits in a few dozen attempts; a pathological genome (low-bit BINARY
				// coarse-scan can surface 10⁴–10⁵ conflicts, most UNRESOLVABLE) would otherwise
				// try them all → millions of resolve calls → ~1.5 h/genome (15/07/2026 hang).
				// After SPLIT_ATTEMPT_CAP attempts we stop: the remaining (lower-spread)
				// conflicts are re-scanned next round anyway, and if truly unresolvable the
				// committed==0 break already retires the loop. Deterministic (count, not time).
				if attempts >= SPLIT_ATTEMPT_CAP
				{
					break;
				}
				attempts += 1;
				let (mode, neurons) = self.split_resolve_conflict(
					&c.instances,
					&pwms,
					&ep_of,
					&step_of,
					&ep_start,
					&sif,
					sil,
					&candidate_bits,
					clean_gain,
					accum_corr,
					&used,
				);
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
			if profile
			{
				eprintln!(
					"[SPLIT_PROFILE] round {round}: resolve_attempts={attempts} committed={committed} | resolve={:.2?}",
					t_res.elapsed()
				);
			}
			if committed == 0
			{
				break; // stalled: no resolvable conflict this round
			}
			// Release the round's records BEFORE the retrain roll. Nothing below reads
			// them, and split_retrain_output re-rolls every episode — so holding the
			// record set plus the conflict list (5-15 MB at the 10^4-10^5 conflict
			// counts a coarse BINARY scan can surface) across it was pure overlap,
			// multiplied by every rayon thread in the fan-out.
			drop(conflicts);
			drop((out_ins, pwms, ep_of, step_of, sif, epl, ep_start));
			let t_rt = std::time::Instant::now();
			self.split_retrain_output(&gyros, &accels, &targets, &pid_pwms, Some(&replay_obs), selective_output);
			if profile
			{
				eprintln!(
					"[SPLIT_PROFILE] round {round}: retrain={:.2?}",
					t_rt.elapsed()
				);
			}
		}

		// Final scan + PRESSURE analysis (Phase 5a): for each conflict the trainer
		// could NOT resolve, ask the discriminative walk over ALL frame bits what
		// WOULD have separated it. If that wish bit is one no neuron observes, it
		// is CONNECTIVITY pressure (route a neuron there); if it IS observed yet
		// the conflict stayed unresolved, the trainer ran out of free/wired neurons
		// → SATURATION pressure (grow state_neurons). These wishes are the trainer's
		// half of the GA handshake (design §8).
		let (out_ins, pwms, ep_of, step_of, sif, sil, epl) =
			self.split_record(&gyros, &accels, &targets, &pid_pwms, Some(&replay_obs));
		let conflicts = scan(&out_ins, &pwms);
		let conflicts_final = conflicts.len();
		let mut ep_start = vec![0usize; epl.len()];
		let mut acc = 0usize;
		for (e, &len) in epl.iter().enumerate()
		{
			ep_start[e] = acc;
			acc += len;
		}
		let t_wish = std::time::Instant::now();
		let all_bits: Vec<usize> = (0..sensor_window).collect();
		let observed: std::collections::HashSet<usize> = candidate_bits.iter().copied().collect();
		let mut saturation = 0usize;
		let mut wish_bits: Vec<usize> = Vec::new();
		for c in conflicts.iter()
		{
			let sampled = subsample_instances(&c.instances, SPLIT_INST_CAP);
			let labels = crate::controller_split::label_high_low(&sampled, &pwms);
			let max_lag = sampled
				.iter()
				.map(|&i| step_of[i])
				.min()
				.unwrap_or(0)
				.min(SPLIT_LAG_CAP);
			if let Some(s) = crate::controller_split::discriminative_walk(
				&sampled, &labels, &ep_of, &step_of, &ep_start, &sif, sil, &all_bits, max_lag,
			)
			.filter(|s| s.gain >= clean_gain)
			{
				if observed.contains(&s.bit)
				{
					saturation += 1; // a separator exists & is seen, but no free neuron
				}
				else
				{
					wish_bits.push(s.bit); // route a neuron to this currently-unseen bit
				}
			}
		}
		wish_bits.sort_unstable();
		wish_bits.dedup();
		if profile
		{
			eprintln!(
				"[SPLIT_PROFILE] wish-analysis: final_conflicts={} all_bits={} | {:.2?}",
				conflicts_final,
				all_bits.len(),
				t_wish.elapsed()
			);
		}
		(
			rounds_run,
			conflicts_final,
			planted_total,
			per_round,
			saturation,
			wish_bits,
		)
	}

	/// Combined step() + per-motor EDRA train in one call. The real-EDRA
	/// analog of step_and_train. Returns (pwm, total_cells_written).
	#[pyo3(signature = (gyro, accel, target_attitude, target_pwm, topk_per_neuron = 4))]
	fn step_and_edra_train(
		&mut self,
		gyro: [f32; 3],
		accel: [f32; 3],
		target_attitude: [f32; 3],
		target_pwm: [f32; 4],
		topk_per_neuron: usize,
	) -> (Vec<f32>, usize)
	{
		let pwm = self.step(gyro, accel, target_attitude);
		let (s, o) = self.edra_train_step(target_pwm, topk_per_neuron);
		(pwm, s + o)
	}

	/// One controller cycle. Returns 4 motor PWMs in [0, 1].
	pub fn step(&mut self, gyro: [f32; 3], accel: [f32; 3], target_attitude: [f32; 3]) -> Vec<f32>
	{
		// CTRL-110 Step 2: the cycle in two halves (step_begin / step_decide, a plain impl block
		// below) so the PPO env (ppo_env.rs) can read the decision's observation BEFORE it picks
		// the action. step() = begin + decide, exactly the pre-ABI-84 body.
		match self.step_begin(gyro, accel, target_attitude)
		{
			StepBegin::Hold(pwm) => pwm,
			StepBegin::Decide(feats) => self.step_decide(gyro, feats),
		}
	}

	/// CTRL-84 (ABI 71): install an MLP head (see mlp_head.rs for the layout). Python:
	/// wnn.control.mlp_payload.MlpPayload.attach(controller).
	/// CTRL-110 (ABI 84): `activation` is the head's kind ("relu" | "elu", optionally "+ln") and
	/// `obs` its observation spec (mlp_obs.rs; default "feat" = the ABI-83 head, whose call is
	/// unchanged). Every head kind scores on Metal too since ABI 116 (CTRL-175, mlp_head_ext.metal).
	#[pyo3(signature = (in_dim, hidden, activation, shift, scale, params, obs = "feat"))]
	#[allow(clippy::too_many_arguments)]
	pub fn set_mlp_head(
		&mut self,
		in_dim: usize,
		hidden: Vec<usize>,
		activation: &str,
		shift: Vec<f32>,
		scale: Vec<f32>,
		params: Vec<f32>,
		obs: &str,
	) -> PyResult<()>
	{
		let verr = pyo3::exceptions::PyValueError::new_err;
		let (act, ln) = crate::mlp_head::parse_kind(activation).map_err(verr)?;
		let obs = crate::mlp_obs::MlpObsSpec::parse(obs).map_err(verr)?;
		let h = if !ln && obs.is_features_only() && hidden.len() <= crate::mlp_head::MLP_MAX_HIDDEN_LAYERS
		{
			crate::mlp_head::MlpHead::new(in_dim, hidden, self.num_motors, act, shift, scale, params)
		}
		else
		{
			crate::mlp_head::MlpHead::new_full(in_dim, hidden, self.num_motors, act, ln, obs, shift, scale, params)
		}
		.map_err(verr)?;
		self.set_mlp_head_core(h).map_err(verr)
	}

	/// CTRL-168 (ABI 108): install a Differentiable Weightless Controller head — the DWC network
	/// inside the MLP head slot (mlp_head.rs MlpHead::new_dwc), so every MLP path (observation,
	/// action override, dagger_train_mlp, the CPU scorers, the PPO env) flies it unchanged. `parts`
	/// = the wire tuple (dwc_pyapi.rs; Python DwcPayload.rust_tuple()). CPU only (gpu_fits refuses).
	#[pyo3(signature = (parts, obs = "feat"))]
	pub fn set_dwc_head(&mut self, parts: &Bound<'_, PyAny>, obs: &str) -> PyResult<()>
	{
		let verr = pyo3::exceptions::PyValueError::new_err;
		let obs = crate::mlp_obs::MlpObsSpec::parse(obs).map_err(verr)?;
		let net = crate::dwc_pyapi::head_from_tuple(parts, self.num_motors).map_err(verr)?;
		self.set_mlp_head_core(crate::mlp_head::MlpHead::new_dwc(obs, net)).map_err(verr)
	}

	/// CTRL-168: the installed DWC head as its wire tuple, or None (no head / a dense MLP head).
	pub fn dwc_head_export<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>>
	{
		match self.mlp.as_ref().and_then(|h| h.dwc())
		{
			Some(d) => crate::dwc_pyapi::to_tuple(py, d).map(Some),
			None => Ok(None),
		}
	}

	/// CTRL-168: (in_dim, threshold compares, LUT reads, popcounts) per decision of the DWC head, or None.
	pub fn dwc_head_info(&self) -> Option<(usize, usize, usize, usize)>
	{
		self.mlp.as_ref().and_then(|h| h.dwc()).map(|d| {
			let (c, l, p) = d.cost();
			(d.in_dim(), c, l, p)
		})
	}

	/// CTRL-110: the width of observation spec `obs` on THIS controller (its features / banks).
	pub fn mlp_obs_dim(&self, obs: &str) -> PyResult<usize>
	{
		let o = crate::mlp_obs::MlpObsSpec::parse(obs).map_err(pyo3::exceptions::PyValueError::new_err)?;
		Ok(o.dim(self.num_features, self.num_motors))
	}

	/// CTRL-110: the width of observation spec `obs` for a controller with these feature / bank
	/// counts (mlp_obs_dim without a controller: a driver sizing a head before it builds one).
	#[staticmethod]
	pub fn mlp_obs_width(obs: &str, num_features: usize, num_motors: usize) -> PyResult<usize>
	{
		let o = crate::mlp_obs::MlpObsSpec::parse(obs).map_err(pyo3::exceptions::PyValueError::new_err)?;
		Ok(o.dim(num_features, num_motors))
	}

	/// CTRL-110: the canonical spelling of an observation spec (aliases expanded).
	#[staticmethod]
	pub fn mlp_obs_canonical(obs: &str) -> PyResult<String>
	{
		Ok(crate::mlp_obs::MlpObsSpec::parse(obs).map_err(pyo3::exceptions::PyValueError::new_err)?.spelling())
	}

	/// CTRL-110: the preview horizon (s) of observation spec `obs` — the reference-table TAIL a
	/// scorer must build for it (0.0 when the spec has no preview block).
	#[staticmethod]
	pub fn mlp_obs_preview_horizon_s(obs: &str) -> PyResult<f64>
	{
		let o = crate::mlp_obs::MlpObsSpec::parse(obs).map_err(pyo3::exceptions::PyValueError::new_err)?;
		Ok(o.preview().map_or(0.0, |p| p.points() as f64 * p.stride_s()))
	}

	/// CTRL-110: the installed head's observation spec (canonical), or None.
	pub fn mlp_head_obs(&self) -> Option<String>
	{
		self.mlp.as_ref().map(|h| h.obs().spelling())
	}

	/// CTRL-110: the head input at the last step (the assembled vector; the feature vector for a
	/// features-only head) — a diagnostic / test hook, None without a head.
	pub fn mlp_last_input(&self) -> Option<Vec<f32>>
	{
		self.mlp.as_ref()?;
		let mut out = Vec::new();
		self.mlp_input_into(&self.last_feature_vector, &self.mlp_extra, &mut out);
		Some(out)
	}

	/// CTRL-84: remove the MLP head (back to the WNN lookup).
	pub fn clear_mlp_head(&mut self)
	{
		self.mlp = None;
	}

	/// CTRL-84: (in_dim, hidden, activation, n_params, macs_per_decision) of the head, or None.
	pub fn mlp_head_info(&self) -> Option<(usize, Vec<usize>, String, usize, usize)>
	{
		self.mlp.as_ref().map(|h| (h.in_dim(), h.hidden().to_vec(), h.kind(), h.params().len(), h.cost().0))
	}

	/// CTRL-84: the installed head as (hidden, activation, shift, scale, params) — the three
	/// arrays as float32 numpy arrays (the dagger_train_mlp callback's return form) — or None.
	/// CTRL-168: None for a DWC head too (dwc_head_export).
	/// The trainer reads back the head the best-checkpoint rule kept.
	#[allow(clippy::type_complexity)]
	pub fn mlp_head_export<'py>(
		&self,
		py: Python<'py>,
	) -> Option<(Vec<usize>, String, Bound<'py, numpy::PyArray1<f32>>, Bound<'py, numpy::PyArray1<f32>>, Bound<'py, numpy::PyArray1<f32>>)>
	{
		use numpy::IntoPyArray;
		// CTRL-168: a DWC head has no dense arrays — dwc_head_export reads it back.
		self.mlp.as_ref().filter(|h| h.dwc().is_none()).map(|h| {
			(h.hidden().to_vec(), h.kind(), h.shift().to_vec().into_pyarray(py), h.scale().to_vec().into_pyarray(py), h.params().to_vec().into_pyarray(py))
		})
	}

	/// CTRL-84: the head's per-bank outputs at the last decision step (diagnostic).
	pub fn mlp_last_outputs(&self) -> Option<Vec<f32>>
	{
		self.mlp.as_ref().map(|_| self.mlp_out.clone())
	}

	#[getter]
	pub fn num_motors(&self) -> usize
	{
		self.num_motors
	}
	#[getter]
	pub fn levels_per_motor(&self) -> usize
	{
		self.levels_per_motor
	}
	#[getter]
	fn state_neurons(&self) -> usize
	{
		self.state_neurons
	}
	/// WNN-11 (ABI 87): per output neuron, its real width inside the stride (leading `-1` pads
	/// are the rest). Equals `[output_bits_per_neuron] * n` for an unpadded (pre-WNN-11) genome.
	#[getter]
	fn output_widths(&self) -> Vec<usize>
	{
		self.output_widths.iter().map(|&w| w as usize).collect()
	}
	#[getter]
	fn input_window_k(&self) -> usize
	{
		self.input_window_k
	}
	#[getter]
	fn bits_per_feature(&self) -> usize
	{
		self.bits_per_feature
	}
	#[getter]
	fn memory_mode(&self) -> u8
	{
		self.memory_mode
	}
	#[getter]
	fn neutral_decode(&self) -> f32
	{
		self.neutral
	}
}

// =============================================================================
// State-splitting recording pass — plain impl (NOT #[pymethods]): it borrows its
// trajectory inputs, and PyO3 cannot expose a &[T] argument.
// =============================================================================
impl WnnController
{
	/// Roll the given episodes on the current memory WITHOUT modifying it, and
	/// record per-step (output-layer input, PID PWM target) plus the per-episode
	/// state-layer-input history the backward walk needs. Returns the records as
	/// flat arrays. This is the Phase-2 recording pass (read-only).
	///
	/// Returns: (out_ins, pwm_targets, ep_of, step_of, state_ins_flat,
	///           state_in_len, ep_lengths) — where state_ins_flat is the
	///           concatenation of every step's state-layer input vector (each
	///           `state_in_len` bools), indexable per record.
	#[allow(clippy::type_complexity)]
	// Borrows rather than consumes: the adaptive split loop re-records every round,
	// and taking ownership forced a full clone of all four trajectory arrays per
	// round on top of the batch clone the caller already made. Read-only here.
	fn split_record(
		&mut self,
		gyros: &[Vec<[f32; 3]>],
		accels: &[Vec<[f32; 3]>],
		targets: &[Vec<[f32; 3]>],
		pid_pwms: &[Vec<[f32; 4]>],
		// Stale-altitude-features fix: per-episode replay observation streams
		// (parallel to gyros' episodes). Guarded per episode.
		replay_obs: Option<&[ReplayObs]>,
	) -> (
		Vec<Vec<bool>>,
		Vec<[f32; 4]>,
		Vec<usize>,
		Vec<usize>,
		Vec<u32>,
		usize,
		Vec<usize>,
	)
	{
		let bpf = self.bits_per_feature;
		let frame_bits = self.num_features * bpf;
		let sensor_window = self.input_window_k * frame_bits;
		let state_bits_in = self.state_neurons;
		let state_input_len = sensor_window + state_bits_in;
		// state_ins_flat is a BITSET, stride state_words per record, in exactly the
		// layout the Metal kernels want (u32 words, bit pos -> word pos>>5, bit
		// pos&31). One byte per bool cost 8x the memory AND forced a pack pass on
		// every GPU hand-off; emitting the packed form directly removes both.
		let state_words = state_input_len.div_ceil(32);

		// Pre-size every record buffer. Growing them from Vec::new() cost TWICE over:
		// the settled capacity is a power of two (up to ~2x the bytes actually used),
		// and the final doubling briefly holds old+new at ~1.5x — a spike that lands
		// on peak RSS, multiplied by every rayon thread in the fan-out. `n_cap` is the
		// exact record count at action_repeat=1 and a tight upper bound above it
		// (decision steps only), so this never under-reserves.
		let n_cap: usize = gyros
			.iter()
			.map(|g| g.len())
			.sum::<usize>()
			.div_ceil(self.action_repeat.max(1));
		let mut out_ins: Vec<Vec<bool>> = Vec::with_capacity(n_cap);
		let mut pwms: Vec<[f32; 4]> = Vec::with_capacity(n_cap);
		let mut ep_of: Vec<usize> = Vec::with_capacity(n_cap);
		let mut step_of: Vec<usize> = Vec::with_capacity(n_cap);
		let mut state_ins_flat: Vec<u32> = Vec::with_capacity(n_cap * state_words);
		let mut ep_lengths: Vec<usize> = Vec::with_capacity(gyros.len());

		for ep in 0..gyros.len()
		{
			let iy = self.pending_init_yaws.get(ep).copied().unwrap_or(0.0); // yaw-anchor seed (0.0 ⇒ legacy)
			self.reset(iy);
			let w = gyros[ep].len();
			let ep_obs = replay_obs.and_then(|o| o.get(ep));
			self.replay_obs_guard(ep_obs, w, "split_record");
			// Action-repeat: records exist only at DECISION steps. step_of is the
			// per-episode RECORD (decision) index because ep_start + step_of index
			// the record arrays downstream (walk lags become decision-space —
			// consistent with "window = last K decision frames"). ep_lengths is the
			// per-episode RECORD count (pushed after the loop). N=1 ⇒ identical.
			let mut dec = 0usize;
			for t in 0..w
			{
				self.apply_replay_obs(ep_obs, t);
				let feats = self.compute_features(gyros[ep][t], accels[ep][t], targets[ep][t]);
				// Hold step: accumulators tick; no ring push / forward / record.
				if self.action_repeat > 1
				{
					let hold = self.step_counter % self.action_repeat != 0;
					self.step_counter += 1;
					if hold
					{
						continue;
					}
				}
				let mut frame = vec![false; frame_bits];
				for f in 0..self.num_features
				{
					let row = f * bpf;
					for b in 0..bpf
					{
						frame[row + b] = feats[f] >= self.thresholds[row + b];
					}
				}
				if self.input_history.len() == self.input_window_k
				{
					self.input_history.pop_front();
				}
				self.input_history.push_back(frame.clone());

				let mut in_state = vec![false; state_input_len];
				let pad = self.input_window_k - self.input_history.len();
				for (i, fr) in self.input_history.iter().enumerate()
				{
					let slot = (pad + i) * frame_bits;
					in_state[slot..slot + frame_bits].copy_from_slice(fr);
				}
				for (n, &v) in self.prev_state.iter().enumerate()
				{
					in_state[sensor_window + n] = CellMode::of(self.memory_mode).fire_bit(v);
				}

				let mut new_state = vec![0u8; self.state_neurons];
				for n in 0..self.state_neurons
				{
					let cs = n * self.state_bits_per_neuron;
					let ce = cs + self.state_bits_per_neuron;
					let addr = compute_address_sparse(
						&in_state,
						&self.state_connections[cs..ce],
						self.state_bits_per_neuron,
					);
					new_state[n] = self.state_memory.read_cell(n, addr);
				}

				let in_out = self.build_output_input(&in_state, &frame, &new_state);

				out_ins.push(in_out);
				pwms.push(self.split_scan_label(pid_pwms[ep][t]));
				ep_of.push(ep);
				step_of.push(dec);
				dec += 1;
				let base = state_ins_flat.len();
				state_ins_flat.resize(base + state_words, 0);
				for (pos, &b) in in_state.iter().enumerate()
				{
					if b
					{
						state_ins_flat[base + (pos >> 5)] |= 1u32 << (pos & 31);
					}
				}
				self.prev_state = new_state;
			}
			ep_lengths.push(dec);
		}
		(
			out_ins,
			pwms,
			ep_of,
			step_of,
			state_ins_flat,
			state_input_len,
			ep_lengths,
		)
	}
}

// =============================================================================
// H2 observation features (18/06/2026) — plain impl, NOT Python-exposed.
// THE single source of truth for the feature vector: step() and every training
// rollout call this, and controller_rollout.metal mirrors it bit-for-bit (the
// cpu/gpu parity test guards the equivalence). Stateful: updates the leaky
// integral accumulators + yaw heading, so call EXACTLY ONCE per timestep, in
// rollout order, after reset() at episode start.
// =============================================================================
impl WnnController
{
	/// Build the length-`num_features` observation vector: the 9 raw sensors
	/// followed by the enabled error/integral extras in canonical order
	/// [tilt_p, tilt_i, roll_p, pitch_p, yaw_p, roll_i, pitch_i, yaw_i].
	/// accel = -gravity_body, so at level accel=(0,0,+g): tilt grows from 0.
	/// Integrals are per-step leaky (acc = leak·acc + err; constant dt folded into
	/// integral_scale) so the Metal twin needs no dt. Caches into last_feature_vector.
	pub(crate) fn compute_features(
		&mut self,
		gyro: [f32; 3],
		accel: [f32; 3],
		target: [f32; 3],
	) -> Vec<f32>
	{
		let mut feats = Vec::with_capacity(self.num_features);
		feats.extend_from_slice(&[
			gyro[0], gyro[1], gyro[2], accel[0], accel[1], accel[2], target[0], target[1], target[2],
		]);
		// Parity anchor: all toggles off ⇒ exactly the original 9 features.
		if self.num_features == NUM_FEATURES
		{
			self.last_feature_vector.clone_from(&feats);
			return feats;
		}
		// ABI 36: advance the actuator twin once per physical step after the first
		// (lag on only — lag off never writes it). Read by the obs_pwm feature and
		// the d̂ observer below.
		if self.dhat_lag_alpha > 0.0 && self.act_have_last
		{
			self.dhat_ua = self.act_twin_next();
			self.dhat_ua_seeded = true;
		}
		let act_delivered = self.dhat_lag_alpha > 0.0 && self.act_have_last && !self.obs_pwm_force_command;
		self.act_have_last = true;
		// Derived errors from the IMU (accel-only attitude; yaw dead-reckoned).
		// ABI 32: with obs_att_estimator the attitude reads the estimator's body
		// "up" instead (same formulas — atan2 is scale-free).
		let src = match self.att_est.as_mut()
		{
			Some(e) => e.up(gyro, accel),
			None => accel,
		};
		let (ax, ay, az) = (src[0], src[1], src[2]);
		// CTRL-173 (ABI 114): basic-op atan2 (det_math), the kernel's wnn_det_atan2 bit for bit
		// (and the MCU's atan2_det) — libm's f32 atan2 is reproducible on neither.
		let atan2 = ram_core::det_math::atan2_det;
		let tilt = atan2((ax * ax + ay * ay).sqrt(), az); // angle-to-up, 0 at level
		let roll_est = atan2(ay, az);
		let pitch_est = atan2(-ax, (ay * ay + az * az).sqrt());
		// Yaw-anchored: integrate gyro-z with the REAL dt (yaw_heading was seeded to
		// the episode's true initial yaw in reset) → an ABSOLUTE yaw estimate.
		// Un-anchored: legacy gyro-z sum (constant dt absorbed) feeding only the
		// dead-reckoned peraxis yaw. Gated so the legacy feature stays bit-unchanged.
		if self.obs_yaw_err || self.obs_yaw_err_i
		{
			// ABI 54: the Mahony yaw (the up() above already advanced it this step),
			// unwrapped onto the running heading so it never jumps at ±π. A step with
			// no fresh quaternion (replay override) keeps dead-reckoning.
			// ABI 55: a replay step takes the recorded heading verbatim (the override is
			// only ever set with the option on).
			match (self.yaw_heading_override.take(), self.yaw_from_att_est, self.att_est.as_ref().and_then(|e| e.last_quat()))
			{
				(Some(h), _, _) => self.yaw_heading = h,
				(None, true, Some(q)) => self.yaw_heading = mahony_heading(self.yaw_heading, q),
				_ => self.yaw_heading += gyro[2] * self.dt,
			}
		}
		else
		{
			self.yaw_heading += gyro[2];
		}
		// L1 of block 10: with obs_tilt_ref_err the roll / pitch error is measured
		// against (target + tilt reference + predicted bias). The predictor is then
		// stepped HERE — once per physical step, before the attitude block — and its
		// value cached for the trailing abp inputs. Off: target − estimate, and the
		// predictor is stepped at the tail as before (bit-identical).
		let abp_early = if self.tilt_ref_err.is_some() { self.step_att_bias() } else { None };
		let (target_r, target_p) = match (self.tilt_ref_err, abp_early)
		{
			(Some(law), Some(abp)) =>
			{
				let t = law.effective_target_track(target, self.horiz_obs, self.track_obs.law_ref(self.ref_obs), abp);
				(t[0], t[1])
			}
			_ => (target[0], target[1]),
		};
		let roll_err = target_r - roll_est;
		let pitch_err = target_p - pitch_est;
		// L2y of block 10: with obs_yaw_trim_err the yaw error is measured against the
		// trim-shifted target, target − κ·cresid_z. The cascade block is then ticked
		// HERE — once per physical step, before the attitude block — and its values
		// cached for the tail. Off: target − heading, and the block ticks at the tail
		// as before (bit-identical).
		let cas_early = if self.yaw_trim_err.is_some() || self.yaw_trim_p.is_some() { self.tick_cascade(gyro) } else { None };
		let resid = self.cascade_obs.as_ref().and_then(|o| o.residual());
		let target_y = match (self.yaw_trim_err, cas_early, resid)
		{
			(Some(law), Some(v), Some(r)) => law.effective_target(target[2], r.of(&v)[2]),
			_ => target[2],
		};
		let yaw_err = target_y - self.yaw_heading;
		// L2y' (ABI 52): the value the PROPORTIONAL yaw inputs carry — yaw_err − κ·cresid_z
		// (the kernels' `yaw_err - F.ytp_kappa * cresid_z`); the integrals below keep
		// yaw_err. Off: yaw_err itself.
		let yaw_push = match (self.yaw_trim_p, cas_early, resid)
		{
			(Some(law), Some(v), Some(r)) => yaw_err - law.kappa() * r.of(&v)[2],
			_ => yaw_err,
		};
		// Append enabled features (canonical order); update integrals in lockstep.
		let mut iacc = 0usize;
		if self.obs_tilt_p
		{
			feats.push(tilt);
		}
		if self.obs_tilt_i
		{
			self.integral_acc[iacc] = self.integral_leak * self.integral_acc[iacc] + tilt;
			feats.push(self.integral_acc[iacc] * self.integral_scale);
			iacc += 1;
		}
		if self.obs_peraxis_p
		{
			feats.push(roll_err);
			feats.push(pitch_err);
			if self.obs_peraxis_yaw
			{
				feats.push(yaw_push);
			} // yaw dropped when ref is unobservable
		}
		if self.obs_peraxis_i
		{
			// roll/pitch always; yaw only when its (dead-reckoned) reference is enabled.
			let errs: &[f32] = if self.obs_peraxis_yaw
			{
				&[roll_err, pitch_err, yaw_err]
			}
			else
			{
				&[roll_err, pitch_err]
			};
			let leaks = [self.integral_leak, self.integral_leak, self.yaw_integral_leak];
			for (&e, &leak) in errs.iter().zip(leaks.iter())
			{
				self.integral_acc[iacc] = leak * self.integral_acc[iacc] + e;
				feats.push(self.integral_acc[iacc] * self.integral_scale);
				iacc += 1;
			}
		}
		if self.obs_pwm
		{
			// The throttle accumulator AS-OF step start (self.pwm is updated only
			// AFTER the output decode) as its DEVIATION from the bank anchor — the
			// hidden state the optimal delta depends on. Raw pwm was the 13/09/2026
			// context-split bug: under --translation the per-episode collective
			// jitter dominates the raw value. A replay applies the recorded value
			// (pwm_feat_override, one-shot) because it has neither the deploy
			// accumulator nor that episode's anchor.
			// ABI 36: under motor lag (from the step after the first command) the
			// feature is the DELIVERED actuator u_a − anchor (act_twin_next): the
			// lag-aware teacher's label depends on u_a, which is not a function of
			// the command when the rotors lag (06/11/2026 collapse, 0%/82°).
			let over = self.pwm_feat_override.take();
			let delivered = if act_delivered { Some(self.delivered_feature(&self.dhat_ua)) } else { None };
			for m in 0..self.num_motors
			{
				let v = match (over, delivered)
				{
					(Some(o), _) if m < 4 => o[m],
					(_, Some(d)) if m < 8 => d[m],
					_ => self.pwm[m] - self.bank_anchor(m),
				};
				feats.push(v);
			}
		}
		// Yaw-anchor (clean scalar channel, canonical order LAST): proportional yaw
		// error + its leaky integral. yaw_heading is the ABSOLUTE anchored estimate
		// (seeded to init_yaw, dt-integrated above). A dedicated scalar — NOT via
		// obs_peraxis — sidesteps the roll/pitch atan2 degeneracy at large tilt.
		if self.obs_yaw_err
		{
			feats.push(yaw_push);
		}
		if self.obs_yaw_err_i
		{
			self.integral_acc[iacc] = self.yaw_integral_leak * self.integral_acc[iacc] + yaw_err;
			feats.push(self.integral_acc[iacc] * self.integral_scale);
		}
		// CTRL-80 (ABI 64): the yaw LEAD input, directly after the yaw-anchor pair — the
		// value the proportional yaw input carries, led by τ·gyro_z (yaw_lead.rs; the
		// kernels' yaw_lead_value). Both operands are replayed streams ⇒ replay == live.
		if let Some(lead) = self.yaw_lead
		{
			feats.push(lead.value(yaw_push, gyro[2]));
		}
		// L1 d̂ observer (canonical order LAST, after the yaw channel). Mirrors
		// optimal.rs::update_dhat — the mpcof teacher's law — INCLUDING its input
		// since Fix A (12/08/2026): the model term reads `pwm_applied`, the action
		// the PLANT actually received last step (trim / exploration / expert
		// override included), exactly as the teacher's observe(gyro, applied_pwm)
		// does. The old code read the pre-trim accumulator `self.pwm`: with
		// dhat_ff active that capped cancellation at d/2 (the trim's own effect
		// read back as disturbance change), and in training REPLAY the
		// accumulator sat frozen at hover, so train-time d̂ diverged from
		// deploy-time d̂ on the same trajectory — the trainer wrote addresses
		// deploy never read. That bug is what the 11-12/08 DOB arm measured.
		if let Some(b) = self.dhat_b
		{
			// CTRL-40: a replay re-applies the value the rollout produced (no update).
			if let Some(v) = self.dhat_feat_override.take()
			{
				self.dhat = v;
			}
			else if self.dhat_have_last
			{
				// ABI 35: under motor lag the model term reads the LAGGED actuator
				// (the plant-filter twin), never the command. Lag off ⇒ the command.
				let m: [f32; 4] = if self.dhat_lag_alpha > 0.0
				{
					[self.dhat_ua[0], self.dhat_ua[1], self.dhat_ua[2], self.dhat_ua[3]]
				}
				else
				{
					[self.pwm_applied[0], self.pwm_applied[1], self.pwm_applied[2], self.pwm_applied[3]]
				};
				// '+' mixer inverse (teacher's observe()): u_roll=(m3−m1)/2,
				// u_pitch=(m2−m0)/2, u_yaw=((m0+m2)−(m1+m3))/4.
				let u = [
					(m[3] - m[1]) * 0.5,
					(m[2] - m[0]) * 0.5,
					((m[0] + m[2]) - (m[1] + m[3])) * 0.25,
				];
				for axis in 0..3
				{
					let rate_dot = (gyro[axis] - self.dhat_last_gyro[axis]) / self.dt;
					let residual = rate_dot - b[axis] * u[axis] - self.dhat[axis];
					self.dhat[axis] += self.dhat_l_gain * residual;
				}
			}
			self.dhat_last_gyro = gyro;
			self.dhat_have_last = true;
			feats.push(self.dhat[0]);
			feats.push(self.dhat[1]);
			feats.push(self.dhat[2]);
		}
		// SCOPE C STAGE 1 vertical channel — canonical order LAST (after d̂), so
		// every pre-13/08 feature layout is byte-for-byte unchanged when these are
		// off. Values come from set_vertical_obs (zeros when never called). Raw
		// pass-through by design: the thermometer thresholds are fit on the flown
		// distribution, so hand-scaling here would only fight the calibration.
		if self.obs_collective_cmd
		{
			feats.push(self.vert_obs[0]);
		}
		if self.obs_alt_err
		{
			feats.push(self.vert_obs[1]);
		}
		if self.obs_vz
		{
			feats.push(self.vert_obs[2]);
		}
		// STAGE 2 horizontal: both axes together, error before velocity — the
		// same (position, then rate) ordering the vertical channel uses.
		if self.obs_pos_err_xy
		{
			feats.push(self.horiz_obs[0]);
			feats.push(self.horiz_obs[1]);
		}
		if self.obs_vel_xy
		{
			feats.push(self.horiz_obs[2]);
			feats.push(self.horiz_obs[3]);
		}
		self.append_cascade_features(&mut feats, gyro, cas_early);
		self.append_att_bias_features(&mut feats, abp_early);
		self.track_obs.append(&mut feats, self.ref_obs);
		let law_ref = self.track_obs.law_ref(self.ref_obs);
		let wait = self.tail_extra.sums() && self.tilt_ref_err.is_some_and(|law| law.at_limit(self.horiz_obs, law_ref));
		self.tail_extra.append(&mut feats, self.horiz_obs, law_ref, wait);
		self.last_feature_vector.clone_from(&feats);
		feats
	}

	/// CTRL-38 (canonical order LAST, after the horizontal channel): the cascade
	/// blocks — the inner rate loop's integrator as it stands BEFORE this step's
	/// tick (step() flies the loop after compute_features, so this is the state the
	/// last tick left: what the firmware holds when the outer loop decides), and the
	/// teacher's d̂ observer ticked on (this gyro, pwm_applied = the command the plant
	/// received last step). No-op with both off.
	/// CTRL-46 item 3 (canonical order LAST, after the cascade blocks): the predicted
	/// Mahony bias [abp_r, abp_p], ticked once per physical step (holds included, like
	/// the estimator it models) on the horizontal velocity the student reads
	/// (horiz_obs[2..4]) and the estimate quaternion this compute_features just
	/// produced. A replay re-applies the recorded value. No-op when off.
	/// `stepped` = this step's value when compute_features already ticked the
	/// predictor before the attitude block (obs_tilt_ref_err); None ⇒ tick it here.
	fn append_att_bias_features(&mut self, feats: &mut Vec<f32>, stepped: Option<[f32; 2]>)
	{
		if let Some(v) = stepped.or_else(|| self.step_att_bias())
		{
			feats.extend_from_slice(&v);
		}
	}

	/// One physical-step tick of the bias predictor (None when the block is off): the
	/// recorded value in a replay, else the model on the horizontal velocity the
	/// student reads and the estimate quaternion this compute_features just produced.
	fn step_att_bias(&mut self) -> Option<[f32; 2]>
	{
		let p = self.att_bias.as_mut()?;
		let v = if p.has_replay()
		{
			p.step([0.0; 2], [1.0, 0.0, 0.0, 0.0]) // returns the recorded value, advances nothing
		}
		else
		{
			let q = self
				.att_est
				.as_ref()
				.and_then(|e| e.last_quat())
				.expect("obs_att_bias_pred: live step without a live estimator quaternion (enable_att_bias_pred guarantees the estimator)");
			p.step([self.horiz_obs[2], self.horiz_obs[3]], q)
		};
		Some(v)
	}

	/// `ticked` = this step's six values when compute_features already ticked the
	/// block before the attitude block (obs_yaw_trim_err); None ⇒ tick it here.
	fn append_cascade_features(&mut self, feats: &mut Vec<f32>, gyro: [f32; 3], ticked: Option<[f32; 6]>)
	{
		if let Some(v) = ticked.or_else(|| self.tick_cascade(gyro))
		{
			self.cascade_obs.as_ref().expect("ticked ⇒ the block is on").emit(feats, &v);
		}
	}

	/// One physical-step tick of the cascade block (None when it is off): the recorded
	/// six (and rate-error three) in a replay, else the live rate-I, rate error and observer.
	fn tick_cascade(&mut self, gyro: [f32; 3]) -> Option<[f32; 6]>
	{
		let ri = self.ctbr.as_ref().map_or([0.0; 3], |c| c.rate_integral_norm());
		let re = self.ctbr.as_ref().map_or([0.0; 3], |c| c.rate_err_raw());
		let applied = &self.pwm_applied;
		// a5 (CTRL-155 A2): the CTBR accumulator = the previous decision's setpoint per bank.
		let sp = std::array::from_fn(|m| self.pwm.get(m).copied().unwrap_or(0.0));
		self.cascade_obs.as_mut().map(|o| o.tick(ri, re, gyro, applied, sp))
	}

	/// Subtract the observer feedforward −d̂/b from the decoded motors (no-op unless
	/// `dhat_ff` and a plant gain `dhat_b` are both set). Quad '+' mixer only: an
	/// overactuated airframe needs its allocator, so it is left untouched rather
	/// than mixed with the wrong table (the L2 lesson).
	fn apply_dhat_feedforward(&self, pwm: &mut [f32])
	{
		let Some(b) = self.dhat_b
		else
		{
			return;
		};
		if !self.dhat_ff || self.num_motors != 4
		{
			return;
		}
		let c = self.dhat_ff_clamp;
		let mut ff = [0.0f32; 3];
		for axis in 0..3
		{
			// b[axis]==0 would be a degenerate calibration; skip that axis rather
			// than emit an infinity into the actuator.
			if b[axis].abs() > f32::EPSILON
			{
				ff[axis] = (self.dhat[axis] / b[axis]).clamp(-c, c);
			}
		}
		let off = mix_torque_offsets(ff[0], ff[1], ff[2]);
		for m in 0..4
		{
			pwm[m] = (pwm[m] - off[m]).clamp(0.0, 1.0);
		}
	}

	/// Decode the last output cells → 4 motor PWMs. Reads self.last_output_cells
	/// (already populated by the output-layer forward pass), applies the delta
	/// accumulator, and — under decouple_outputs (H3) — treats the 4 banks as
	/// CONTROLS [T, τ_roll, τ_pitch, τ_yaw] (Option A: accumulate per control with
	/// neutral T→0.5 / torque→0, THEN mix to motors). Mirrored by the Metal shader.
	/// decouple_outputs==false ⇒ the original per-motor decode (parity anchor).
	/// The accumulator value the NEXT decode adds its delta to: step()'s bleed
	/// applied to pwm_prev, toward this bank's anchor (torque banks 0, thrust /
	/// motors the commanded collective). ONE definition, used by decode_outputs
	/// AND by every delta label, so the label can never again measure from a
	/// point the update law does not start from (the 24/05/2026 leak landed
	/// without updating the per-step labels — a (1−leak)·offset bias since).
	pub(crate) fn set_delta_label_scale_core(&mut self, s: f32) -> Result<(), String>
	{
		if !(s.is_finite() && s > 0.0)
		{
			return Err(format!("delta_label_scale must be a positive finite number, got {s}"));
		}
		if self.ctbr.is_some() && s != 1.0
		{
			return Err(format!("delta_label_scale = {s}: a motor-delta label knob, refused under CTBR"));
		}
		self.delta_label_scale = s;
		Ok(())
	}

	/// The per-motor baseline a delta label must be measured from at THIS step
	/// (call right after step(): pwm_prev is then the pre-step accumulator).
	/// Recorded into TrajectoryRs.label_base by the DAgger rollout.
	pub(crate) fn label_baselines(&self) -> [f32; 4]
	{
		let mut b = [0.5f32; 4];
		for (m, slot) in b.iter_mut().enumerate().take(self.num_motors.min(4))
		{
			*slot = self.leaked_baseline(m);
		}
		b
	}

	/// Output decode target for the live trainer at record step `t`, motor `m`:
	/// the true delta from the recorded baseline (dagger_label_delta) or the
	/// legacy absolute pwm through output_decode_target.
	#[inline]
	fn output_target_at(
		&self,
		m: usize,
		t: usize,
		pid_pwms: &[[f32; 4]],
		label_base: Option<&[[f32; 4]]>,
	) -> f32
	{
		if self.dagger_label_delta && !self.bank_decodes_absolute(m)
		{
			let base = label_base.expect("dagger_label_delta: label_base checked at entry")[t][m];
			self.delta_label_target(m, pid_pwms[t][m] - base)
		}
		else
		{
			self.output_decode_target(m, pid_pwms[t][m])
		}
	}

	/// The label the state-split CONFLICT SCAN reads (spread vs tau, high/low split,
	/// the accumulator correlation): the raw label on the motor path (bit-identical),
	/// the bank's DECODE-space target under CTBR — the scan's tau and spreads are in
	/// pwm-like [0,1] units, and a rate label in rad/s (±4.2) with a collective in pwm
	/// (±0.25) is not one scale.
	#[inline]
	pub(crate) fn split_scan_label(&self, label: [f32; 4]) -> [f32; 4]
	{
		if self.ctbr.is_none()
		{
			return label;
		}
		let mut out = label;
		for (m, v) in out.iter_mut().enumerate()
		{
			*v = self.output_decode_target(m, label[m]);
		}
		out
	}

	/// Flat labels (×4 per step) as the Metal RECORD kernel must see them — the
	/// GPU twin of split_record's scan label (split_scan_label).
	pub(crate) fn gpu_record_labels<'a>(&self, flat: &'a [f32]) -> std::borrow::Cow<'a, [f32]>
	{
		if self.ctbr.is_none()
		{
			return std::borrow::Cow::Borrowed(flat);
		}
		std::borrow::Cow::Owned(
			flat
				.chunks_exact(4)
				.flat_map(|l| self.split_scan_label([l[0], l[1], l[2], l[3]]))
				.collect(),
		)
	}

	/// Flat labels as the Metal TRAIN kernel must see them, so its odt_train
	/// (clamp / decouple-torque map) lands on output_decode_target EXACTLY:
	///   * CTBR: the decode-space target (odt_train's clamp is then the identity);
	///   * motor delta with delta_label_scale ≠ 1: neutral + s·(label − neutral),
	///     computed HERE in the CPU's own f32 arithmetic — the kernel never scaled,
	///     so the GPU split trained an unscaled label the CPU split never wrote
	///     (bug found 06/11/2026 while building CTRL-27; reachable only with
	///     WNN_CONTROLLER_GPU_TRAIN=1 + WNN_STATE_SPLIT=1 + --delta-label-scale);
	///   * otherwise the labels untouched (bit-identical).
	pub(crate) fn gpu_train_labels<'a>(&self, flat: &'a [f32]) -> std::borrow::Cow<'a, [f32]>
	{
		if self.ctbr.is_some()
		{
			return self.gpu_record_labels(flat);
		}
		if self.delta_control && self.delta_label_scale != 1.0
		{
			let (n, sc) = (self.neutral, self.delta_label_scale);
			return std::borrow::Cow::Owned(flat.iter().map(|&p| n + sc * (p - n)).collect());
		}
		std::borrow::Cow::Borrowed(flat)
	}

	/// The raw decode target that makes bank `m` emit the per-step DELTA `delta`
	/// (true-delta labels, the per-step trainers): the global delta alphabet on the
	/// motor path, the bank's delta_max·range / γ alphabet under CTBR.
	#[inline]
	fn delta_label_target(&self, m: usize, delta: f32) -> f32
	{
		match self.ctbr.as_ref()
		{
			Some(c) => c.spec.encode_delta(m, delta, self.neutral, self.delta_max_bank(m)),
			None => delta_to_decoded(delta, self.delta_max_bank(m), self.neutral, self.delta_gamma),
		}
	}

	/// CTRL-84 (ABI 71): append each prepared record's per-bank raw-decode TARGET — the
	/// value the WNN's thermometer target bits encode (output_target_at, the same label,
	/// baseline and alphabet) — to `out` ([n_rec * num_motors]).
	pub(crate) fn mlp_targets_into(
		&self,
		plan: &crate::bptt_plan::BpttWindowPlan,
		pid_pwms: &[[f32; 4]],
		label_base: Option<&[[f32; 4]]>,
		out: &mut Vec<f32>,
	)
	{
		for d in 0..plan.n_rec
		{
			let t = plan.rec_step[d];
			for m in 0..self.num_motors
			{
				out.push(self.output_target_at(m, t, pid_pwms, label_base));
			}
		}
	}

	/// ABI 57 test hook: the label encoder (delta_label_target) and the decode neutral.
	#[cfg(test)]
	pub(crate) fn delta_label_target_pub(&self, m: usize, delta: f32) -> f32
	{
		self.delta_label_target(m, delta)
	}

	#[cfg(test)]
	pub(crate) fn neutral_pub(&self) -> f32
	{
		self.neutral
	}

	/// ABI 63 test hooks: bank `m`'s accumulator value (the decoder's output, the next step's
	/// pwm_prev) and its raw decode ∈ [0,1] from the last output cells.
	#[cfg(test)]
	pub(crate) fn pwm_bank_pub(&self, m: usize) -> f32
	{
		self.pwm[m]
	}

	#[cfg(test)]
	pub(crate) fn raw_bank_decode_pub(&self, m: usize) -> f32
	{
		self.raw_bank_decode(m)
	}

	/// The operating point output bank `m` leaks toward: torque banks 0 under
	/// decouple, the commanded collective otherwise. ONE definition, shared by
	/// leaked_baseline and the D0 label re-base (dagger_train::rebased_label_base),
	/// so a label and the update law can never measure from different anchors.
	#[inline]
	pub(crate) fn bank_anchor(&self, m: usize) -> f32
	{
		// CTBR: every bank is a deviation around 0 (ctbr.rs "THE COORDINATES").
		if self.ctbr.is_some()
		{
			0.0
		}
		else if self.decouple_outputs && m >= 1
		{
			0.0
		}
		else
		{
			self.collective_anchor
		}
	}

	/// ABI 101 (CTRL-155 A1): bank `m` decodes absolutely under CTBR's per-bank mask, so its
	/// label is the absolute target even when dagger_label_delta labels the other banks as deltas.
	#[inline]
	pub(crate) fn bank_decodes_absolute(&self, m: usize) -> bool
	{
		self.ctbr.as_ref().is_some_and(|c| c.spec.bank_absolute(m))
	}

	#[inline]
	fn leaked_baseline(&self, m: usize) -> f32
	{
		let anchor = self.bank_anchor(m);
		anchor + self.delta_leak_bank(m) * (self.pwm_prev[m] - anchor) // ABI 63: per-bank leak
	}

	/// Bank `m`'s raw decode ∈ [0,1] from the last output cells. Mode-aware (ABI
	/// 12): QUAD/TERNARY mean cell weight; BINARY antagonist 0.5 + (ΣE−ΣI)/levels.
	/// QSR/PLN (is_stochastic) draw a FRESH per-timestep coin per level
	/// (decode_motor_cells_coin) whose fire probability is the cell's deterministic
	/// weight — E[coin]=weight, so the decode is an unbiased sample of the
	/// QUAD/TERNARY sibling. See cell_mode.rs.
	#[inline]
	fn raw_bank_decode(&self, m: usize) -> f32
	{
		// CTRL-84: the MLP head's output for bank m (set at this decision step).
		if self.mlp.is_some()
		{
			return self.mlp_out[m];
		}
		let start = m * self.levels_per_motor;
		// CTRL-147: the reward-write trainer's exploration decode (None on every other path).
		if let Some(x) = self.explore.as_ref()
		{
			return x.bank_decode(&self.last_output_cells[start..start + self.levels_per_motor], start, self.decode_step, self.memory_mode);
		}
		if CellMode::of(self.memory_mode).is_stochastic()
		{
			self.decode_motor_cells_coin(m)
		}
		else
		{
			let d = decode_motor_cells(
				&self.last_output_cells[start..start + self.levels_per_motor],
				self.memory_mode,
				self.output_decode,
			);
			// CTRL-170: the trainers' bank perturbation (None on every other path: d unchanged).
			match self.bank_perturb.as_ref()
			{
				Some(p) => (d + p.offset(m, self.decode_step)).clamp(0.0, 1.0),
				None => d,
			}
		}
	}

	/// ABI 38 CTBR decode: the 4 banks → [collective deviation, p, q, r] on the
	/// spec's alphabet. ABSOLUTE by default (the untrained neutral is zero rate at
	/// the anchor's collective — "hold zero body rate", stable over the inner loop
	/// by construction); with delta_control (the ablation) a leaky per-bank
	/// accumulator on a delta_max·range alphabet, clamped to ±range. self.pwm holds
	/// the setpoint either way (the label baseline the delta label measures from).
	fn decode_ctbr(&mut self) -> [f32; crate::ctbr::CTBR_BANKS]
	{
		if self.delta_control
		{
			self.pwm_prev.copy_from_slice(&self.pwm);
		}
		let mut sp = [0.0f32; crate::ctbr::CTBR_BANKS];
		for (m, slot) in sp.iter_mut().enumerate()
		{
			let decoded = self.raw_bank_decode(m);
			let spec = &self.ctbr.as_ref().expect("decode_ctbr: CTBR controller").spec;
			let v = if self.delta_control && !spec.bank_absolute(m) // ABI 101: per-bank absolute decode
			{
				let r = spec.range[m];
				let delta = spec.decode_delta(m, decoded, self.neutral, self.delta_max_bank(m));
				(self.leaked_baseline(m) + delta).clamp(-r, r)
			}
			else
			{
				spec.decode(m, decoded, self.neutral)
			};
			self.pwm[m] = v;
			*slot = v;
		}
		// ABI 58: the yaw-rate feed-forward rides on the SETPOINT only (pwm[3] keeps the bank's
		// value, so the delta law's leak never bleeds it). Off ⇒ untouched.
		if self.yaw_trim_ff.is_some()
		{
			let r = self.ctbr.as_ref().expect("checked").spec.range[crate::controller::YAW_BANK];
			let m = crate::controller::YAW_BANK;
			sp[m] = (sp[m] + self.yaw_ff_value()).clamp(-r, r);
		}
		sp
	}

	fn decode_outputs(&mut self) -> Vec<f32>
	{
		if self.delta_control
		{
			self.pwm_prev.copy_from_slice(&self.pwm);
		}
		let mut out = Vec::with_capacity(self.num_motors);
		for m in 0..self.num_motors
		{
			let decoded = self.raw_bank_decode(m);
			if self.decouple_outputs
			{
				// banks: 0=T (neutral 0.5, [0,1]); 1..=3 = torques (neutral 0, [-1,1]).
				let is_torque = m >= 1;
				let lo = if is_torque { -1.0 } else { 0.0 };
				self.pwm[m] = if self.delta_control
				{
					// Bank anchor (T→collective, torques→0) lives in leaked_baseline.
					let delta = decoded_to_delta(decoded, self.delta_max_bank(m), self.neutral, self.delta_gamma); // ABI 57: decouple banks
					(self.leaked_baseline(m) + delta).clamp(lo, 1.0)
				}
				else if is_torque
				{
					(decoded - 0.5) * 2.0 // absolute: map [0,1] → [-1,1]
				}
				else
				{
					decoded
				};
				out.push(self.pwm[m]);
			}
			else if self.delta_control
			{
				// STAGE 1: leak toward the COMMANDED COLLECTIVE, not a hardcoded
				// 0.5. Identical to the legacy law while the anchor is 0.5.
				let leaked = self.leaked_baseline(m);
				self.pwm[m] = (leaked
					+ decoded_to_delta(decoded, self.delta_max, self.neutral, self.delta_gamma))
				.clamp(0.0, 1.0);
				out.push(self.pwm[m]);
			}
			else
			{
				out.push(decoded);
			}
		}
		if self.decouple_outputs
		{
			self.mix_controls_to_motors()
		}
		else
		{
			out
		}
	}

	/// QSR/PLN per-timestep stochastic raw decode of one motor's output bank
	/// (∈[0,1]). Each level fires 1.0 with probability cell_coin_prob(cell) else
	/// 0.0, using a FRESH coin per physical step: u = dist_uniform(seed32,
	/// decode_step, motor, DIST_CH_MEM_COIN, level). The decode is the mean firing
	/// — an unbiased estimator of the deterministic sibling's mean weight
	/// (QSR≈QUAD, PLN≈TERNARY in expectation, with per-step sampling noise). QSR/PLN
	/// share the QUAD/TERNARY MEAN decode (never the BINARY antagonist split), so
	/// there is only the one branch here. decode_run_seed already holds the pre-
	/// folded per-episode coin seed (= disturbance_episode_seed), so it is used
	/// DIRECTLY as the u32 counter-hash seed — NOT re-folded — bit-identical to the
	/// Metal twin (controller_rollout.metal: dist_uniform(coin_seed, t, m, 4, l)).
	fn decode_motor_cells_coin(&self, motor_idx: usize) -> f32
	{
		let levels = self.levels_per_motor;
		let start = motor_idx * levels;
		let seed32 = self.decode_run_seed as u32;
		let mut fired = 0.0f32;
		for (level, &cell) in self.last_output_cells[start..start + levels]
			.iter()
			.enumerate()
		{
			let u = dist_uniform(
				seed32,
				self.decode_step,
				motor_idx as u32,
				DIST_CH_MEM_COIN,
				level as u32,
			);
			if u < CellMode::of(self.memory_mode).coin_prob(cell, crate::cell_mode::TERNARY_EMPTY_VALUE)
			{
				fired += 1.0;
			}
		}
		ram_core::bank_decode::decode_from_sums(fired, 0.0, levels, ram_core::bank_decode::DECODE_CUMULATIVE)
	}

	/// Fixed control-allocation mix: controls [T, τ_roll, τ_pitch, τ_yaw] (= self.pwm)
	/// → 4 motor PWMs, signs matching the sim's torque convention
	/// (roll=−th1+th3, pitch=−th0+th2, yaw=th0−th1+th2−th3). Motors clamped [0,1].
	fn mix_controls_to_motors(&self) -> Vec<f32>
	{
		let (t, tr, tp, ty) = (self.pwm[0], self.pwm[1], self.pwm[2], self.pwm[3]);
		vec![
			(t - tp + ty).clamp(0.0, 1.0), // 0 front
			(t - tr - ty).clamp(0.0, 1.0), // 1 left
			(t + tp + ty).clamp(0.0, 1.0), // 2 back
			(t + tr - ty).clamp(0.0, 1.0), // 3 right
		]
	}
}

// =============================================================================
// State-splitting helpers (NOT Python-exposed — plain impl so they can take
// slice refs). Called from split_train in the #[pymethods] block above.
// =============================================================================

// Perf caps for the discriminative walk / accumulator detection (Phase 5d perf
// fix). The walk/detect cost is O(conflicts × candidate_bits × instances ×
// max_lag); on real hovering trajectories a single coarse bucket can hold
// hundreds of instances and span the whole episode, making one resolve take
// tens of seconds. The separator scores (purity / Pearson) are STATISTICS — a
// bounded sample of instances gives the same answer — and useful Type-1
// separators are RECENT (long-range memory is the integral's job, Type-2). So
// we cap both. Synthetic fixtures (tiny instances, lag ≤ ~5) are far below these
// caps → unaffected.
pub(crate) const SPLIT_INST_CAP: usize = 128; // max instances used for separator statistics
pub(crate) const SPLIT_LAG_CAP: usize = 48; // max lookback for the Type-1 walk / counts
																						// Max split_resolve_conflict calls per round. Conflicts are sorted worst-first, so the
																						// first attempts are the highest-value ones (a round commits only ~1-3 clean separators);
																						// the rest are re-scanned next round. Low-bit BINARY genomes surface 10²–10³ mostly-
																						// UNRESOLVABLE conflicts/round (median 711) and the resolve grind was ~80% of BINARY's
																						// runtime (MEASURED 15/07/2026: 25% of rounds maxed the old 256 cap at ~340ms each → the
																						// ~50min pop-build). 32 keeps the early worst-first commits (which is where the real DFA
																						// splits are) at ~8× less grind. QUAD/TERNARY commit within a handful of attempts and never
																						// approach this cap → their results are unchanged. Deterministic (count, not time).
pub(crate) const SPLIT_ATTEMPT_CAP: usize = 32;

/// Deterministically subsample instance indices to at most `cap` (even stride),
/// so separator statistics stay O(cap) regardless of bucket size.
pub(crate) fn subsample_instances(instances: &[usize], cap: usize) -> Vec<usize>
{
	if instances.len() <= cap
	{
		return instances.to_vec();
	}
	let stride = (instances.len() / cap).max(1);
	instances
		.iter()
		.step_by(stride)
		.take(cap)
		.copied()
		.collect()
}

impl WnnController
{
	/// Unique base addresses neuron `c` reads across the recorded state-layer
	/// inputs, with the `relevant` connection positions MASKED OUT. Lets the
	/// caller write a truth table over only the few relevant bits at the patterns
	/// the controller ACTUALLY visits — `2^relevant × visited` cells instead of
	/// `2^sbpn` (catastrophic for realistic neurons, sbpn≈35). The other bits take
	/// their visited values, so the addresses the forward-ripple reaches (same
	/// sensor patterns, flipped self/relevant bits) are covered.
	fn split_visited_bases(&self, c: usize, sif: &[u32], sil: usize, relevant: &[usize]) -> Vec<u64>
	{
		// State-splitting masks individual address bits (sbpn-1-p): a raw-address
		// operation, undefined once the layer is wide (hashed). See genome_cells.rs.
		assert!(
			self.state_bits_per_neuron <= ram_core::neuron_memory::WIDE_ADDRESS_THRESHOLD,
			"split_visited_bases: state layer is wider than 64 bits; splitting decodes address bits"
		);
		let sbpn = self.state_bits_per_neuron;
		let conns = &self.state_connections[c * sbpn..(c + 1) * sbpn];
		let mut mask: u64 = if sbpn >= 64
		{
			u64::MAX
		}
		else
		{
			(1u64 << sbpn) - 1
		};
		for &p in relevant
		{
			mask &= !(1u64 << (sbpn - 1 - p));
		}
		let words = sil.div_ceil(32);
		let n_rec = if words == 0 { 0 } else { sif.len() / words };
		// `sif` is packed; compute_address_sparse lives in ram_core and takes &[bool].
		// Unpack one record at a time into a REUSED scratch buffer rather than widening
		// the ram_core signature — that crate is shared with the IDS/LM worker wheel, so
		// touching it would force a worker rebuild + idle swap for zero gain here.
		let mut scratch = vec![false; sil];
		let mut set: std::collections::HashSet<u64> = std::collections::HashSet::new();
		for r in 0..n_rec
		{
			for (b, slot) in scratch.iter_mut().enumerate()
			{
				*slot = crate::controller_split::sif_bit(sif, r, sil, b);
			}
			let addr = compute_address_sparse(&scratch, conns, sbpn);
			set.insert(addr & mask);
		}
		set.into_iter().collect()
	}

	/// Plant a set/hold latch realizing the walk-found distinction. Finds a state
	/// neuron that observes BOTH the separator `bit` AND its own self-loop bit (so
	/// the latch can hold via the recurrence — Departure 3 connectivity gate), then
	/// writes ON where self-loop is set (hold) or the trigger is in the SET
	/// direction (`high_on`). SPARSE: only at visited sensor patterns × the 4
	/// (trigger, self) combos — NOT all 2^sbpn addresses. Returns the neuron used,
	/// or None if no connected neuron can express it (→ Phase-5 GA pressure).
	/// Select the latch neuron for `bit`: the first UNUSED state neuron that observes
	/// BOTH the trigger `bit` AND its own self-loop bit. Returns (neuron, trig_pos,
	/// self_pos), or None. Shared by the CPU planter and the GPU port so selection
	/// can't drift between them.
	pub(crate) fn plant_latch_neuron(
		&self,
		bit: usize,
		used: &[bool],
	) -> Option<(usize, usize, usize)>
	{
		let frame_bits = self.num_features * self.bits_per_feature;
		let sensor_window = self.input_window_k * frame_bits;
		let sbpn = self.state_bits_per_neuron;
		for c in 0..self.state_neurons
		{
			if used.get(c).copied().unwrap_or(false)
			{
				continue; // collision rule: one distinction per neuron (design §5)
			}
			let conns = &self.state_connections[c * sbpn..(c + 1) * sbpn];
			let self_idx = sensor_window + c;
			let trig_pos = conns.iter().position(|&x| x as usize == bit);
			let self_pos = conns.iter().position(|&x| x as usize == self_idx);
			if let (Some(tp), Some(sp)) = (trig_pos, self_pos)
			{
				return Some((c, tp, sp));
			}
		}
		None
	}

	fn split_plant_latch(
		&self,
		bit: usize,
		high_on: bool,
		used: &[bool],
		sif: &[u32],
		sil: usize,
	) -> Option<usize>
	{
		let sbpn = self.state_bits_per_neuron;
		let (c, tp, sp) = self.plant_latch_neuron(bit, used)?;
		let tmask = 1u64 << (sbpn - 1 - tp);
		let smask = 1u64 << (sbpn - 1 - sp);
		for base in self.split_visited_bases(c, sif, sil, &[tp, sp])
		{
			for tv in 0..2u64
			{
				for sv in 0..2u64
				{
					let addr = base | (tv * tmask) | (sv * smask);
					let on = sv == 1 || (tv == 1) == high_on; // hold OR set-direction
					self.state_memory.write_cell(
						c,
						addr,
						CellMode::of(self.memory_mode).plant_cell(on),
						true,
					);
				}
			}
		}
		Some(c)
	}

	/// Install a TYPE-2 integral as a gated thermometer counter on `trigger`.
	/// CONNECTIVITY-AGNOSTIC (Phase 6a): instead of requiring a hand-wired
	/// positional chain, it (1) picks up to `max_levels` FREE neurons that observe
	/// the trigger (each becomes one level — level k's "lower" = level k-1's
	/// feedback bit, always observable via the forced full-state prefix), (2)
	/// position-FINDS {trigger, lower, self} in each neuron's actual connections,
	/// (3) writes the gated increment+hold table SPARSELY — visited bases × the
	/// few relevant bits, NOT 2^sbpn. level 0 is a plain latch (on = self OR
	/// trigger); level k>0 increments when the level below is already on
	/// (on = self OR (trigger AND lower)) so each fire advances one level via the
	/// recurrence. Needs ≥2 trigger-observing free neurons (else None → saturation
	/// pressure). Direction is handled by the output retrain. v1 increment-only.
	/// Select the increment-counter chain for `trigger`: up to `max_levels` UNUSED
	/// state neurons that observe the trigger, in index order. Shared by the CPU
	/// planter and the GPU port. May return <2 (caller rejects).
	pub(crate) fn plant_counter_chain(
		&self,
		trigger: usize,
		max_levels: usize,
		used: &[bool],
	) -> Vec<usize>
	{
		let sbpn = self.state_bits_per_neuron;
		let mut chain: Vec<usize> = Vec::new();
		for c in 0..self.state_neurons
		{
			if used.get(c).copied().unwrap_or(false)
			{
				continue;
			}
			let conns = &self.state_connections[c * sbpn..(c + 1) * sbpn];
			if conns.iter().any(|&x| x as usize == trigger)
			{
				chain.push(c);
				if chain.len() >= max_levels
				{
					break;
				}
			}
		}
		chain
	}

	fn split_install_counter(
		&self,
		trigger: usize,
		max_levels: usize,
		used: &[bool],
		sif: &[u32],
		sil: usize,
	) -> Option<Vec<usize>>
	{
		let frame_bits = self.num_features * self.bits_per_feature;
		let sensor_window = self.input_window_k * frame_bits;
		let sbpn = self.state_bits_per_neuron;
		if sbpn < 2
		{
			return None;
		}
		let chain = self.plant_counter_chain(trigger, max_levels, used);
		if chain.len() < 2
		{
			return None; // need ≥2 levels for an integral (1 = just a latch)
		}
		for k in 0..chain.len()
		{
			let c = chain[k];
			let conns = &self.state_connections[c * sbpn..(c + 1) * sbpn];
			let tp = conns.iter().position(|&x| x as usize == trigger)?;
			let sp = conns
				.iter()
				.position(|&x| x as usize == sensor_window + c)?;
			let tmask = 1u64 << (sbpn - 1 - tp);
			let smask = 1u64 << (sbpn - 1 - sp);
			if k == 0
			{
				// level 0 = latch: on = self OR trigger
				for base in self.split_visited_bases(c, sif, sil, &[tp, sp])
				{
					for tv in 0..2u64
					{
						for sv in 0..2u64
						{
							let addr = base | (tv * tmask) | (sv * smask);
							self.state_memory.write_cell(
								c,
								addr,
								CellMode::of(self.memory_mode).plant_cell(sv == 1 || tv == 1),
								true,
							);
						}
					}
				}
			}
			else
			{
				// level k>0: on = self OR (trigger AND lower=level k-1's feedback bit)
				let lp = conns
					.iter()
					.position(|&x| x as usize == sensor_window + chain[k - 1])?;
				let lmask = 1u64 << (sbpn - 1 - lp);
				for base in self.split_visited_bases(c, sif, sil, &[tp, lp, sp])
				{
					for tv in 0..2u64
					{
						for lv in 0..2u64
						{
							for sv in 0..2u64
							{
								let addr = base | (tv * tmask) | (lv * lmask) | (sv * smask);
								let on = sv == 1 || (tv == 1 && lv == 1);
								self.state_memory.write_cell(
									c,
									addr,
									CellMode::of(self.memory_mode).plant_cell(on),
									true,
								);
							}
						}
					}
				}
			}
		}
		Some(chain)
	}

	/// Install a BIDIRECTIONAL integral (up/down thermometer counter) on the
	/// (up, dn) trigger pair. Verifies state neurons 0..n_levels are wired as the
	/// bidirectional chain — level k observes [up, dn, lower, self, upper] where
	/// lower = up (k=0) or level k-1's self, upper = level k+1's self (k<top); the
	/// TOP level's upper must be wired to a constant-0 bit (the GA/connectivity
	/// provisions this, Phase 5) so the top always "sees nothing above" and can
	/// unwind. Writes the truth table:
	///   on = 0  if (dn AND self AND NOT upper)   # decrement: I'm the top -> unwind
	///        1  elif self                          # hold
	///        1  elif (up AND lower)                # increment
	///        0  else
	/// Returns the neurons used, or None if the chain isn't bidirectional-wired.
	/// Verify neurons 0..n_levels are wired as the bidirectional up/down chain
	/// ([up, dn, lower, self, (upper)] at positions 0..4). Shared by the CPU planter
	/// and the GPU port. (Sbpn≥5, level range, and unused gating included.)
	pub(crate) fn plant_counter_bidir_ok(
		&self,
		up: usize,
		dn: usize,
		n_levels: usize,
		used: &[bool],
	) -> bool
	{
		let frame_bits = self.num_features * self.bits_per_feature;
		let sensor_window = self.input_window_k * frame_bits;
		let sbpn = self.state_bits_per_neuron;
		if sbpn < 5 || n_levels == 0 || n_levels > self.state_neurons
		{
			return false;
		}
		if (0..n_levels).any(|k| used.get(k).copied().unwrap_or(false))
		{
			return false;
		}
		for k in 0..n_levels
		{
			let conns = &self.state_connections[k * sbpn..(k + 1) * sbpn];
			let lower = if k == 0 { up } else { sensor_window + (k - 1) };
			let self_k = sensor_window + k;
			if conns[0] as usize != up
				|| conns[1] as usize != dn
				|| conns[2] as usize != lower
				|| conns[3] as usize != self_k
			{
				return false;
			}
			// non-top: upper must be the level above; top: trust it's a const-0 bit
			if k + 1 < n_levels && conns[4] as usize != sensor_window + (k + 1)
			{
				return false;
			}
		}
		true
	}

	fn split_install_counter_bidir(
		&self,
		up: usize,
		dn: usize,
		n_levels: usize,
		used: &[bool],
	) -> Option<Vec<usize>>
	{
		let sbpn = self.state_bits_per_neuron;
		if !self.plant_counter_bidir_ok(up, dn, n_levels, used)
		{
			return None;
		}
		for k in 0..n_levels
		{
			for a in 0..(1usize << sbpn)
			{
				let up_b = (a >> (sbpn - 1)) & 1; // pos 0
				let dn_b = (a >> (sbpn - 2)) & 1; // pos 1
				let lower_b = (a >> (sbpn - 3)) & 1; // pos 2
				let self_b = (a >> (sbpn - 4)) & 1; // pos 3
				let upper_b = (a >> (sbpn - 5)) & 1; // pos 4
				let on = if dn_b == 1 && self_b == 1 && upper_b == 0
				{
					false // decrement (top active, err_dn)
				}
				else if self_b == 1
				{
					true // hold
				}
				else
				{
					up_b == 1 && lower_b == 1 // increment
				};
				self.state_memory.write_cell(
					k,
					a as u64,
					CellMode::of(self.memory_mode).plant_cell(on),
					true,
				);
			}
		}
		Some((0..n_levels).collect())
	}

	/// Roll the episodes and commit the OUTPUT layer toward the PID PWM at each
	/// step's (now state-aware) output address — the mechanical half of a split
	/// round. Reuses the same nudge primitive as bptt's output commit. Returns
	/// the number of output cells written.
	fn split_retrain_output(
		&mut self,
		gyros: &[Vec<[f32; 3]>],
		accels: &[Vec<[f32; 3]>],
		targets: &[Vec<[f32; 3]>],
		pid_pwms: &[Vec<[f32; 4]>],
		// Stale-altitude-features fix: per-episode replay observation streams.
		replay_obs: Option<&[ReplayObs]>,
		selective: bool,
	) -> usize
	{
		assert!(
			!self.dagger_label_delta,
			"dagger_label_delta is not supported on the split-retrain path (it labels absolute)"
		);
		let bpf = self.bits_per_feature;
		let frame_bits = self.num_features * bpf;
		let sensor_window = self.input_window_k * frame_bits;
		let state_bits_in = self.state_neurons;
		let state_input_len = sensor_window + state_bits_in;
		let levels = self.levels_per_motor;
		let obpn = self.output_bits_per_neuron;
		let num_out = self.num_motors * levels;
		let mut writes = 0usize;
		// Diagnostic (Phase 6c probe): skip ALL output retrain → test whether the
		// PLANTED STATE alone (output left at hover-hold) preserves stability, i.e.
		// whether the destabilizer is output imitation vs the state recurrence.
		if std::env::var("WNN_SPLIT_SKIP_OUTPUT")
			.map(|s| s == "1")
			.unwrap_or(false)
		{
			return 0;
		}
		// ERROR GATE (21/07/2026, opt-in). Default OFF ⇒ bit-identical to before.
		//
		// This retrain writes a cell at EVERY (record, output-neuron) it visits: an
		// EMPTY cell always differs from the nudged target, so first visit always
		// writes. Cells therefore ≈ distinct_output_inputs × num_out. Measured at
		// production settings: 17.3M cells/genome mean, 50.4M max — vs 3k on the
		// non-split BPTT path, which trains only sampled bptt_window chunks. That
		// 5800x is what makes the split trainer cost ~63GB peak, ~1.28h/generation,
		// and produces a memory far too large for the FPGA target.
		//
		// With the gate on, a motor's `levels` neurons are written only when the
		// motor's CURRENTLY DECODED pwm already disagrees with the teacher by more
		// than `tol`. Cells that merely CONFIRM what the network already outputs are
		// skipped — the corrections that change behaviour are kept. Same principle
		// as the reward gate and `selective` (state-active) gate, applied to the
		// axis that actually creates cells.
		let err_gate = std::env::var("WNN_SPLIT_OUTPUT_ERR_GATE")
			.map(|s| s == "1")
			.unwrap_or(false);
		let err_tol: f32 = std::env::var("WNN_SPLIT_OUTPUT_ERR_TOL")
			.ok()
			.and_then(|s| s.parse().ok())
			.unwrap_or(0.02);

		for ep in 0..gyros.len()
		{
			let iy = self.pending_init_yaws.get(ep).copied().unwrap_or(0.0); // yaw-anchor seed (0.0 ⇒ legacy)
			self.reset(iy);
			let ep_obs = replay_obs.and_then(|o| o.get(ep));
			self.replay_obs_guard(ep_obs, gyros[ep].len(), "split_retrain_output");
			for t in 0..gyros[ep].len()
			{
				self.apply_replay_obs(ep_obs, t);
				let feats = self.compute_features(gyros[ep][t], accels[ep][t], targets[ep][t]);
				// Action-repeat hold: accumulators tick; no ring push / forward /
				// output commit (deploy reads NO addresses on hold steps — training
				// them would write cells deploy never reads). prev_state unchanged.
				if self.action_repeat > 1
				{
					let hold = self.step_counter % self.action_repeat != 0;
					self.step_counter += 1;
					if hold
					{
						continue;
					}
				}
				let mut frame = vec![false; frame_bits];
				for f in 0..self.num_features
				{
					let row = f * bpf;
					for b in 0..bpf
					{
						frame[row + b] = feats[f] >= self.thresholds[row + b];
					}
				}
				if self.input_history.len() == self.input_window_k
				{
					self.input_history.pop_front();
				}
				self.input_history.push_back(frame.clone());

				let mut in_state = vec![false; state_input_len];
				let pad = self.input_window_k - self.input_history.len();
				for (i, fr) in self.input_history.iter().enumerate()
				{
					let slot = (pad + i) * frame_bits;
					in_state[slot..slot + frame_bits].copy_from_slice(fr);
				}
				for (n, &v) in self.prev_state.iter().enumerate()
				{
					in_state[sensor_window + n] = CellMode::of(self.memory_mode).fire_bit(v);
				}
				let mut new_state = vec![0u8; self.state_neurons];
				for n in 0..self.state_neurons
				{
					let cs = n * self.state_bits_per_neuron;
					let ce = cs + self.state_bits_per_neuron;
					let addr = compute_address_sparse(
						&in_state,
						&self.state_connections[cs..ce],
						self.state_bits_per_neuron,
					);
					new_state[n] = self.state_memory.read_cell(n, addr);
				}
				let in_out = self.build_output_input(&in_state, &frame, &new_state);
				// SELECTIVE retrain (Phase 6c): when on, only deviate the output where
				// the recurrent state is ACTIVE (some state bit set) — i.e. where a
				// planted distinction is doing something. At state=0 (the hover-hold
				// default), leave the output's empty cells alone, so the stable
				// constant-hover the untrained seed gives is PRESERVED instead of
				// overwritten by destabilizing wholesale PID imitation. The state's
				// targeted corrections then ADD to hover rather than replace it.
				let state_active = new_state
					.iter()
					.any(|&v| CellMode::of(self.memory_mode).fire_bit(v));
				if selective && !state_active
				{
					self.prev_state = new_state;
					continue;
				}
				// Error gate: decode each motor from the cells at THIS record's
				// addresses and skip the motor entirely when it already agrees with
				// the teacher. Done per motor (not per neuron) because a motor's pwm
				// is decoded from all `levels` of its neurons together — gating
				// individual levels would leave a half-corrected, inconsistent code.
				let mut motor_ok = [false; 4];
				if err_gate
				{
					for motor in 0..self.num_motors.min(4)
					{
						let mut cells = vec![0u8; levels];
						for level_idx in 0..levels
						{
							let n = motor * levels + level_idx;
							let cs = n * obpn;
							let ce = cs + obpn;
							let addr = compute_address_sparse(&in_out, &self.output_connections[cs..ce], obpn);
							cells[level_idx] = self.output_memory.read_cell(n, addr);
						}
						let decoded = decode_motor_cells(&cells, self.memory_mode, self.output_decode);
						let want = self.output_decode_target(motor, pid_pwms[ep][t][motor]);
						motor_ok[motor] = (decoded - want).abs() <= err_tol;
					}
				}
				// output commit toward PID (mirrors bptt_train_window step d)
				for n in 0..num_out
				{
					let motor = n / levels;
					if err_gate && motor < 4 && motor_ok[motor]
					{
						continue;
					}
					let level_idx = n % levels;
					let p = self.output_decode_target(motor, pid_pwms[ep][t][motor]);
					let target_true = self.otb(p, level_idx);
					let cs = n * obpn;
					let ce = cs + obpn;
					let addr = compute_address_sparse(&in_out, &self.output_connections[cs..ce], obpn);
					let cur = self.output_memory.read_cell(n, addr);
					let nv = CellMode::of(self.memory_mode).nudge_step(cur, target_true);
					if nv != cur
					{
						self.output_memory.write_cell(n, addr, nv, true);
						writes += 1;
					}
				}
				self.prev_state = new_state;
			}
		}
		writes
	}

	/// Resolve ONE conflict: TYPE-1 discriminative walk (plant a latch) else
	/// TYPE-2 accumulator (install a counter), honoring the `used` neuron guard.
	/// Returns (mode, neurons_planted): mode 0 none / 1 latch / 2 counter. Writes
	/// state cells; the caller marks the returned neurons used and retrains output.
	#[allow(clippy::too_many_arguments)]
	fn split_resolve_conflict(
		&self,
		instances: &[usize],
		pwms: &[[f32; 4]],
		ep_of: &[usize],
		step_of: &[usize],
		ep_start: &[usize],
		sif: &[u32],
		sil: usize,
		candidate_bits: &[usize],
		clean_gain: f32,
		accum_corr: f32,
		used: &[bool],
	) -> (i64, Vec<usize>)
	{
		// Perf caps: bound the separator statistics to a sample of instances and a
		// recent lookback (see SPLIT_INST_CAP / SPLIT_LAG_CAP).
		let sampled = subsample_instances(instances, SPLIT_INST_CAP);
		let instances = &sampled[..];
		let labels = crate::controller_split::label_high_low(instances, pwms);
		let max_lag = instances
			.iter()
			.map(|&i| step_of[i])
			.min()
			.unwrap_or(0)
			.min(SPLIT_LAG_CAP);
		// TYPE-1
		let sep = crate::controller_split::discriminative_walk(
			instances,
			&labels,
			ep_of,
			step_of,
			ep_start,
			sif,
			sil,
			candidate_bits,
			max_lag,
		);
		if let Some(s) = sep.filter(|s| s.gain >= clean_gain)
		{
			if let Some(n) = self.split_plant_latch(s.bit, s.high_on, used, sif, sil)
			{
				return (1, vec![n]);
			}
		}
		// TYPE-2: disagreeing motor → window-count correlation
		let mut best_m = 0usize;
		let mut best_s = -1.0f32;
		for m in 0..self.num_motors
		{
			let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
			for &i in instances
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
		let scalar: Vec<f32> = instances.iter().map(|&i| pwms[i][best_m]).collect();
		// BIDIRECTIONAL (mode 3) first when the chain can hold an up/down counter
		if self.state_bits_per_neuron >= 5
		{
			let bi = crate::controller_split::detect_accumulator_bidir(
				instances,
				&scalar,
				ep_of,
				step_of,
				ep_start,
				sif,
				sil,
				candidate_bits,
				max_lag,
			);
			if let Some(b) = bi.filter(|b| b.corr >= accum_corr)
			{
				if let Some(neurons) =
					self.split_install_counter_bidir(b.up, b.dn, self.state_neurons, used)
				{
					return (3, neurons);
				}
			}
		}
		// INCREMENT-only (mode 2)
		let accum = crate::controller_split::detect_accumulator(
			instances,
			&scalar,
			ep_of,
			step_of,
			ep_start,
			sif,
			sil,
			candidate_bits,
			max_lag,
		);
		if let Some(a) = accum.filter(|a| a.corr >= accum_corr)
		{
			if let Some(neurons) = self.split_install_counter(a.bit, self.state_neurons, used, sif, sil)
			{
				return (2, neurons);
			}
		}
		(0, vec![])
	}
}

// =============================================================================
// Decoders + reward
// =============================================================================

/// Strategy-5 QSR-weighted decode (paper #1 primary decoder).
///
/// Reads `output_cells` shaped (num_motors * levels_per_motor,), where each
/// entry is a raw QSR cell value in [0, 3]. Returns one bucket index per
/// motor in [0, levels_per_motor - 1].
///
/// ZYX (Tait-Bryan) yaw angle (rad) extracted from a (w,x,y,z) unit quaternion —
/// the inverse of `_euler_to_quat_xyz` for the yaw component. Seeds the yaw-anchor:
/// the harness derives each episode's true initial yaw from q0 and passes it to
/// `WnnController.reset(init_yaw=…)`. The Metal twin (`yaw_from_quat` in
/// controller_rollout.metal) mirrors this bit-for-bit so the GPU score/train/record
/// kernels seed identically from their own q0.
/// Plain Rust entry (callable from the Rust dagger/trainer, where there is no
/// Python). The #[pyfunction] yaw_from_quat below just wraps this.
pub(crate) fn yaw_from_quat_rs(q: [f32; 4]) -> f32
{
	// CTRL-173 (ABI 114): through atan2_det (det_math), the kernel's yaw_from_quat bit for bit.
	crate::mahony_f32::yaw_det(q)
}

#[pyfunction]
pub fn yaw_from_quat(q: [f32; 4]) -> f32
{
	yaw_from_quat_rs(q)
}

#[pyfunction]
#[pyo3(signature = (output_cells, levels_per_motor = 256, num_motors = 4, memory_mode = 2,
                    output_decode = None))]
pub fn strategy_5_qsr_weighted(
	output_cells: Vec<u8>,
	levels_per_motor: usize,
	num_motors: usize,
	memory_mode: u8,
	output_decode: Option<u8>,
) -> PyResult<Vec<u32>>
{
	let output_decode =
		output_decode.unwrap_or_else(|| ram_core::bank_decode::default_output_decode(memory_mode));
	if output_cells.len() != num_motors * levels_per_motor
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"output_cells length {} does not match num_motors * levels_per_motor = {}",
			output_cells.len(),
			num_motors * levels_per_motor
		)));
	}
	let mut buckets = Vec::with_capacity(num_motors);
	for m in 0..num_motors
	{
		let start = m * levels_per_motor;
		let max_bucket = (levels_per_motor - 1) as i64;
		let bucket = if CellMode::of(memory_mode).is_quad_family()
		{
			// QUAD path kept as the original literal computation (float-order
			// identical to pre-ABI-12).
			let mut sum: f32 = 0.0;
			for &cell in &output_cells[start..start + levels_per_motor]
			{
				sum += QSR_WEIGHTS[(cell & 0x3) as usize];
			}
			sum.round() as i64
		}
		else
		{
			// TERNARY mean weight / BINARY antagonist decode, scaled to buckets.
			let decoded = decode_motor_cells(
				&output_cells[start..start + levels_per_motor],
				memory_mode,
				output_decode,
			);
			(decoded * levels_per_motor as f32).round() as i64
		};
		buckets.push(bucket.clamp(0, max_bucket) as u32);
	}
	Ok(buckets)
}

/// Strategy-1 count-TRUE decode (ablation baseline). Counts cells with
/// QSR value ≥ 2 (WEAK_TRUE or TRUE) per motor.
#[pyfunction]
#[pyo3(signature = (output_cells, levels_per_motor = 256, num_motors = 4, memory_mode = 2))]
pub fn strategy_1_count_true(
	output_cells: Vec<u8>,
	levels_per_motor: usize,
	num_motors: usize,
	memory_mode: u8,
) -> PyResult<Vec<u32>>
{
	if output_cells.len() != num_motors * levels_per_motor
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"output_cells length {} does not match num_motors * levels_per_motor = {}",
			output_cells.len(),
			num_motors * levels_per_motor
		)));
	}
	let mut buckets = Vec::with_capacity(num_motors);
	for m in 0..num_motors
	{
		let start = m * levels_per_motor;
		let count: u32 = output_cells[start..start + levels_per_motor]
			.iter()
			.filter(|&&c| CellMode::of(memory_mode).fire_bit(c))
			.count() as u32;
		buckets.push(count);
	}
	Ok(buckets)
}

/// Count thermometer-pattern violations across all motors. A violation is
/// a 0→1 transition AFTER any 1 has been observed (which would break the
/// thermometer monotonicity assumption that 1s come first, then 0s).
///
/// Used as a soft regularizer in the training reward:
///   reward += -lambda_mono * monotonicity_violations(output)
#[pyfunction]
#[pyo3(signature = (output_cells, levels_per_motor = 256, num_motors = 4, memory_mode = 2,
                    output_decode = None))]
pub fn monotonicity_violations(
	output_cells: Vec<u8>,
	levels_per_motor: usize,
	num_motors: usize,
	memory_mode: u8,
	output_decode: Option<u8>,
) -> PyResult<u32>
{
	let dec = output_decode.unwrap_or_else(|| ram_core::bank_decode::default_output_decode(memory_mode));
	monotonicity_violations_core(
		&output_cells,
		levels_per_motor,
		num_motors,
		memory_mode,
		dec,
	)
	.map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Plain-Rust twin of `monotonicity_violations` (house pattern: String errors
/// keep cargo tests — the GPU rollout parity oracle — off the libpython link path).
/// Mode-aware (ABI 12): "on" = cell_fire_bit; under BINARY each antagonist
/// half-bank is its OWN thermometer run (the E→I boundary is not a violation).
pub(crate) fn monotonicity_violations_core(
	output_cells: &[u8],
	levels_per_motor: usize,
	num_motors: usize,
	memory_mode: u8,
	output_decode: u8,
) -> Result<u32, String>
{
	if output_cells.len() != num_motors * levels_per_motor
	{
		return Err(format!(
			"output_cells length {} does not match num_motors * levels_per_motor = {}",
			output_cells.len(),
			num_motors * levels_per_motor
		));
	}
	// The E/I reset belongs to the DECODE TOPOLOGY, not the cell format: under the
	// antagonist decode each half is its own thermometer run, whatever the mode. This
	// keyed on `memory_mode == BINARY` until 03/08/2026, which was right only while
	// antagonist and BINARY were the same thing. Under QUAD+ANTAGONIST it would fail
	// to reset and count a spurious violation at every motor's E|I boundary — and the
	// Metal twin (controller_rollout.metal `bin_half`) already keys on topology, so
	// the two would disagree on a term that carries fitness weight 0.1.
	let binary_half = if output_decode == ram_core::bank_decode::DECODE_ANTAGONIST
	{
		levels_per_motor / 2
	}
	else
	{
		0
	};
	let mut violations: u32 = 0;
	for m in 0..num_motors
	{
		let start = m * levels_per_motor;
		let cells = &output_cells[start..start + levels_per_motor];
		let mut seen_one = false;
		let mut prev_was_zero = false;
		for (l, &c) in cells.iter().enumerate()
		{
			if binary_half > 0 && l == binary_half
			{
				seen_one = false; // new antagonist bank = fresh thermometer
				prev_was_zero = false;
			}
			let bit = CellMode::of(memory_mode).fire_bit(c);
			if bit
			{
				if prev_was_zero && seen_one
				{
					violations += 1;
				}
				seen_one = true;
				prev_was_zero = false;
			}
			else
			{
				prev_was_zero = true;
			}
		}
	}
	Ok(violations)
}

/// Compute the scalar reward for a single timestep.
///
/// Args:
///   attitude_error_rad: geodesic angle between current and target attitude (rad).
///   motor_command_jerk: sum of squared deltas between this and previous PWM.
///   mono_violations:    output from monotonicity_violations()
///   lambda_smooth:      weight on the jerk term (default 0.0 → off)
///   lambda_mono:        weight on the monotonicity penalty (default 0.0 → off)
///
/// Returns:
///   reward = -attitude_error²  - λ_smooth × jerk  - λ_mono × violations
#[pyfunction]
#[pyo3(signature = (attitude_error_rad, motor_command_jerk = 0.0, mono_violations = 0, lambda_smooth = 0.0, lambda_mono = 0.0))]
pub fn compute_reward(
	attitude_error_rad: f32,
	motor_command_jerk: f32,
	mono_violations: u32,
	lambda_smooth: f32,
	lambda_mono: f32,
) -> f32
{
	-(attitude_error_rad * attitude_error_rad)
		- lambda_smooth * motor_command_jerk
		- lambda_mono * (mono_violations as f32)
}

/// SCOPE C STAGE 1 (13/08/2026): the reward with an altitude term.
///
/// `-(λ_alt · alt_err²)` added to the attitude reward — squared like the
/// attitude term so the two are commensurable, and gated so λ_alt = 0 returns
/// EXACTLY `compute_reward` (bit-identical: no multiply, no add). Altitude
/// error is in metres and attitude error in radians, so λ_alt also carries the
/// unit conversion between them — which is precisely why it MUST come from a
/// sweep (the C10/S16 discipline) and never from a guess. Until that sweep
/// runs, the only defensible value is 0.
#[inline]
pub fn compute_reward_stage1(
	attitude_error_rad: f32,
	motor_command_jerk: f32,
	mono_violations: u32,
	lambda_smooth: f32,
	lambda_mono: f32,
	altitude_error_m: f32,
	lambda_alt: f32,
) -> f32
{
	let base = compute_reward(
		attitude_error_rad,
		motor_command_jerk,
		mono_violations,
		lambda_smooth,
		lambda_mono,
	);
	if lambda_alt == 0.0
	{
		return base; // OFF — bit-identical to the attitude-only reward
	}
	base - lambda_alt * altitude_error_m * altitude_error_m
}

/// SCOPE C STAGE 2: the reward with a HORIZONTAL position term on top of
/// stage 1's altitude term.
///
/// The penalty is on the SQUARED RADIAL error, `λ_pos·(e_x² + e_y²)`, not on two
/// separately-weighted axis terms. Radial is rotationally symmetric: a vehicle
/// 1 m north of target scores exactly like one 1 m east. Per-axis weights would
/// let the GA discover a preferred compass direction that is an artifact of the
/// reward rather than of the plant.
///
/// λ_pos is gated exactly like λ_alt (0 ⇒ bit-identical to stage 1) and, like
/// it, carries a unit conversion — metres² against radians² — so it MUST come
/// from its own sweep. It is NOT assumed equal to λ_alt: gravity pushes on the
/// altitude channel continuously and on the horizontal one not at all, so a
/// metre of each is not obviously worth the same.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compute_reward_stage2(
	attitude_error_rad: f32,
	motor_command_jerk: f32,
	mono_violations: u32,
	lambda_smooth: f32,
	lambda_mono: f32,
	altitude_error_m: f32,
	lambda_alt: f32,
	pos_err_x_m: f32,
	pos_err_y_m: f32,
	lambda_pos: f32,
) -> f32
{
	let base = compute_reward_stage1(
		attitude_error_rad,
		motor_command_jerk,
		mono_violations,
		lambda_smooth,
		lambda_mono,
		altitude_error_m,
		lambda_alt,
	);
	if lambda_pos == 0.0
	{
		return base; // OFF — bit-identical to the stage-1 reward
	}
	base - lambda_pos * (pos_err_x_m * pos_err_x_m + pos_err_y_m * pos_err_y_m)
}

// =============================================================================
// AttitudePidRs — Rust port of src/wnn/control/pid.py (AttitudePID).
//
// The PID is the imitation teacher in the DAGGER training loop. Porting it to
// Rust lets the whole rollout (sim + controller + EDRA + PID) run with ZERO
// per-step Python<->Rust crossings — the prerequisite for GA-scale controller
// training (project_drone_controller_paper1.md). pid.py stays as the spec; a
// parity test (tests/test_pid_parity.py) checks Rust == Python step-for-step.
//
// Internal math is f64 to match Python floats; inputs/outputs are f32 to match
// AttitudeSim. Gains/mixing default to pid.py's hand-tuned AttitudePIDConfig.
// =============================================================================

#[inline]
pub(crate) fn clamp_f64(v: f64, lo: f64, hi: f64) -> f64
{
	if v < lo
	{
		lo
	}
	else if v > hi
	{
		hi
	}
	else
	{
		v
	}
}

#[inline]
/// ABI 54/55: the anchored heading from a Mahony quaternion — its Euler yaw unwrapped onto
/// the running heading `h` (never jumps at ±π). ABI 61: f32 through the deterministic
/// atan2 (mahony_f32.rs), bit-identical to the Metal score kernel's mahony_heading()
/// (pinned: ctrl61_f32_estimator_tests.rs). Up to ABI 60 it was f64 (quat_to_euler_f64).
pub(crate) fn mahony_heading(h: f32, q: [f32; 4]) -> f32
{
	crate::mahony_f32::mahony_heading_f32(h, q)
}

pub(crate) fn wrap_angle_f64(a: f64) -> f64
{
	let mut x = a;
	while x > std::f64::consts::PI
	{
		x -= 2.0 * std::f64::consts::PI;
	}
	while x <= -std::f64::consts::PI
	{
		x += 2.0 * std::f64::consts::PI;
	}
	x
}

/// Per-motor offsets for a torque-space feedforward, in the '+' convention whose
/// inverse the d̂ observer uses (u_roll=(m3−m1)/2, u_pitch=(m2−m0)/2,
/// u_yaw=((m0+m2)−(m1+m3))/4). Same signs as mix_to_motors_f64 with hover=0.
#[inline]
pub(crate) fn mix_torque_offsets(u_roll: f32, u_pitch: f32, u_yaw: f32) -> [f32; 4]
{
	[
		-u_pitch + u_yaw,
		-u_roll - u_yaw,
		u_pitch + u_yaw,
		u_roll - u_yaw,
	]
}

/// '+' quad mixing (roll/pitch/yaw normalized controls → 4 motor PWMs), motors
/// clamped [0,1]. Bit-identical to AttitudePidRs::step_rs mixing and optimal.py::
/// mix_to_motors. Shared by the Rust LQR/MPC teachers (optimal.rs).
#[inline]
pub(crate) fn mix_to_motors_f64(hover: f64, u_roll: f64, u_pitch: f64, u_yaw: f64) -> [f64; 4]
{
	[
		clamp_f64(hover - u_pitch + u_yaw, 0.0, 1.0), // M0 front
		clamp_f64(hover - u_roll - u_yaw, 0.0, 1.0),  // M1 right
		clamp_f64(hover + u_pitch + u_yaw, 0.0, 1.0), // M2 rear
		clamp_f64(hover + u_roll - u_yaw, 0.0, 1.0),  // M3 left
	]
}

/// Calibrate normalized-control → angular-acceleration gains b=[b_roll,b_pitch,b_yaw]
/// by stepping a clean AttitudeSim once per axis from rest (mirrors optimal.py::
/// calibrate_control_gains). The Rust LQR/MPC teachers use this so their linear
/// plant model matches the EXACT sim they will control (sim params passed in).
pub(crate) fn calibrate_control_gains_rs(
	dt: f32,
	arm_length: f32,
	k_thrust: f32,
	k_drag: f32,
	inertia: [f32; 3],
	gravity: f32,
	hover: f64,
	u_probe: f64,
) -> [f64; 3]
{
	let mut b = [0.0f64; 3];
	for axis in 0..3
	{
		let mut sim = AttitudeSim::new(dt, arm_length, k_thrust, k_drag, inertia, gravity);
		sim.reset(Some([1.0, 0.0, 0.0, 0.0]), Some([0.0, 0.0, 0.0]));
		let mut u = [0.0f64; 3];
		u[axis] = u_probe;
		let m = mix_to_motors_f64(hover, u[0], u[1], u[2]);
		sim.step([m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32]);
		let omega = sim.omega; // [p,q,r] after one step from rest
		b[axis] = (omega[axis] as f64 / dt as f64) / u_probe; // ω̇ / u
	}
	b
}

/// PyO3 view of `calibrate_control_gains_rs` — the plant's control effectiveness
/// b=[b_roll,b_pitch,b_yaw]. Exposed for L1 (`obs_dhat`): the student's observer needs
/// the SAME b the mpcof teacher derives, and the alternative — re-deriving it in Python
/// — is exactly the duplicated-numerics failure the Rust-first rule exists to prevent.
/// Callers pass the airframe they will fly (EpisodeConfig.airframe), so a spec's stored
/// b is always the one this plant produces.
#[pyfunction]
#[pyo3(signature = (dt = 0.001, arm_length = 0.075, k_thrust = 2.4, k_drag = 0.05,
	inertia = [0.0023, 0.0023, 0.0046], gravity = 9.81, hover = 0.5, u_probe = 0.05))]
#[allow(clippy::too_many_arguments)]
pub fn calibrate_control_gains(
	dt: f32,
	arm_length: f32,
	k_thrust: f32,
	k_drag: f32,
	inertia: [f32; 3],
	gravity: f32,
	hover: f64,
	u_probe: f64,
) -> Vec<f64>
{
	calibrate_control_gains_rs(
		dt, arm_length, k_thrust, k_drag, inertia, gravity, hover, u_probe,
	)
	.to_vec()
}

/// Body-to-world unit quaternion (w, x, y, z) -> (roll, pitch, yaw) radians.
/// Matches pid.py::_quat_to_euler exactly (Z-Y-X Tait-Bryan).
pub(crate) fn quat_to_euler_f64(q: [f32; 4]) -> (f64, f64, f64)
{
	let w = q[0] as f64;
	let x = q[1] as f64;
	let y = q[2] as f64;
	let z = q[3] as f64;
	let sinr_cosp = 2.0 * (w * x + y * z);
	let cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
	let roll = sinr_cosp.atan2(cosr_cosp);
	let sinp = 2.0 * (w * y - z * x);
	let pitch = if sinp >= 1.0
	{
		std::f64::consts::FRAC_PI_2
	}
	else if sinp <= -1.0
	{
		-std::f64::consts::FRAC_PI_2
	}
	else
	{
		sinp.asin()
	};
	let siny_cosp = 2.0 * (w * z + x * y);
	let cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
	let yaw = siny_cosp.atan2(cosy_cosp);
	(roll, pitch, yaw)
}

/// 3-axis attitude PID teacher. See pid.py for the design rationale (D-term on
/// gyro for damping, anti-windup I-clamp, '+' quad mixing).
#[pyclass]
#[derive(Clone)]
pub struct AttitudePidRs
{
	// CTRL-173 (ABI 114): f32, the kernel pid_step's precision (its Params are f32; Metal has no f64).
	// The public API stays f64 (constructor args, step_rs's widened return).
	// Per-axis gains (roll/pitch share by symmetry; yaw weaker).
	kp_rp: f32,
	ki_rp: f32,
	kd_rp: f32,
	i_clamp_rp: f32,
	kp_yaw: f32,
	ki_yaw: f32,
	kd_yaw: f32,
	i_clamp_yaw: f32,
	hover_throttle: f32,
	max_axis_authority: f32,
	dt: f32,
	// Mutable I-term accumulators.
	integral_roll: f32,
	integral_pitch: f32,
	integral_yaw: f32,
}

impl AttitudePidRs
{
	/// The collective this PID was built at (D0: the label re-base point).
	pub(crate) fn hover_throttle(&self) -> f64
	{
		self.hover_throttle as f64
	}
}

#[pymethods]
impl AttitudePidRs
{
	#[new]
	#[pyo3(signature = (
		kp_rp = 1.2, ki_rp = 0.05, kd_rp = 0.30, i_clamp_rp = 0.5,
		kp_yaw = 0.6, ki_yaw = 0.02, kd_yaw = 0.20, i_clamp_yaw = 0.5,
		hover_throttle = 0.5, max_axis_authority = 0.4, dt = 0.001
	))]
	pub fn new(
		kp_rp: f64,
		ki_rp: f64,
		kd_rp: f64,
		i_clamp_rp: f64,
		kp_yaw: f64,
		ki_yaw: f64,
		kd_yaw: f64,
		i_clamp_yaw: f64,
		hover_throttle: f64,
		max_axis_authority: f64,
		dt: f64,
	) -> Self
	{
		AttitudePidRs {
			kp_rp: kp_rp as f32,
			ki_rp: ki_rp as f32,
			kd_rp: kd_rp as f32,
			i_clamp_rp: i_clamp_rp as f32,
			kp_yaw: kp_yaw as f32,
			ki_yaw: ki_yaw as f32,
			kd_yaw: kd_yaw as f32,
			i_clamp_yaw: i_clamp_yaw as f32,
			hover_throttle: hover_throttle as f32,
			max_axis_authority: max_axis_authority as f32,
			dt: dt as f32,
			integral_roll: 0.0,
			integral_pitch: 0.0,
			integral_yaw: 0.0,
		}
	}

	/// Zero the I-term accumulators (call between episodes).
	pub fn reset(&mut self)
	{
		self.integral_roll = 0.0;
		self.integral_pitch = 0.0;
		self.integral_yaw = 0.0;
	}

	/// One PID cycle. Returns 4 motor PWMs in [0, 1] for the '+' quad layout
	/// (M0 front, M1 right, M2 rear, M3 left) matching AttitudeSim.
	fn step(&mut self, q: [f32; 4], gyro: [f32; 3], target_rpy: [f32; 3]) -> [f32; 4]
	{
		let pwm = self.step_rs(q, gyro, target_rpy);
		[pwm[0] as f32, pwm[1] as f32, pwm[2] as f32, pwm[3] as f32]
	}
}

impl AttitudePidRs
{
	/// Defaults matching AttitudePIDConfig() on the Python side.
	pub(crate) fn new_default() -> Self
	{
		AttitudePidRs::new(1.2, 0.05, 0.30, 0.5, 0.6, 0.02, 0.20, 0.5, 0.5, 0.4, 0.001)
	}
	/// Rust-side step (the #[pymethods] twin is private to the pyclass).
	pub(crate) fn step_pub(&mut self, q: [f32; 4], gyro: [f32; 3], t: [f32; 3]) -> [f32; 4]
	{
		let p = self.step_rs(q, gyro, t);
		[p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]
	}
	/// The teacher's current I-term accumulators (roll, pitch, yaw), each in
	/// [-i_clamp, i_clamp]. Used by option A to give the recurrent STATE layer a
	/// DIRECT integral target during BPTT training (project_controller_stability_
	/// diagnosis): the state learns to encode the PID integral so the policy
	/// becomes history-aware instead of memoryless-proportional.
	pub fn integrals(&self) -> [f32; 3]
	{
		[
			self.integral_roll as f32,
			self.integral_pitch as f32,
			self.integral_yaw as f32,
		]
	}
	/// Clamp magnitudes for normalizing the integral to [-1, 1] (roll/pitch share,
	/// yaw separate). i_clamp_rp/yaw default 0.5.
	pub fn i_clamps(&self) -> [f32; 3]
	{
		[
			self.i_clamp_rp as f32,
			self.i_clamp_rp as f32,
			self.i_clamp_yaw as f32,
		]
	}

	/// Native f64 step used by the in-crate DAGGER loop (no PyO3 conversion).
	pub fn step_rs(&mut self, q: [f32; 4], gyro: [f32; 3], target_rpy: [f32; 3]) -> [f64; 4]
	{
		// CTRL-173 (ABI 114): STRICT f32, the kernel pid_step op for op (det euler, f32 wrap, Metal's
		// clamp = min(max(x, lo), hi)). Was f64 + libm on the CPU, so the E5 residual baseline and the
		// PID rival flew a different command on each device.
		let [roll, pitch, yaw] = crate::pid_firmware::quat_to_euler_f32(q);
		let wrap = crate::pid_firmware::wrap_pi;
		let cl = |x: f32, lo: f32, hi: f32| x.max(lo).min(hi);
		let err_roll = wrap(target_rpy[0] - roll);
		let err_pitch = wrap(target_rpy[1] - pitch);
		let err_yaw = wrap(target_rpy[2] - yaw);
		self.integral_roll = cl(self.integral_roll + err_roll * self.dt, -self.i_clamp_rp, self.i_clamp_rp);
		self.integral_pitch = cl(self.integral_pitch + err_pitch * self.dt, -self.i_clamp_rp, self.i_clamp_rp);
		self.integral_yaw = cl(self.integral_yaw + err_yaw * self.dt, -self.i_clamp_yaw, self.i_clamp_yaw);
		let a = self.max_axis_authority;
		let u_roll = cl(self.kp_rp * err_roll + self.ki_rp * self.integral_roll - self.kd_rp * gyro[0], -a, a);
		let u_pitch = cl(self.kp_rp * err_pitch + self.ki_rp * self.integral_pitch - self.kd_rp * gyro[1], -a, a);
		let u_yaw = cl(self.kp_yaw * err_yaw + self.ki_yaw * self.integral_yaw - self.kd_yaw * gyro[2], -a, a);
		let base = self.hover_throttle;
		[
			cl(base - u_pitch + u_yaw, 0.0, 1.0) as f64, // M0 front
			cl(base - u_roll - u_yaw, 0.0, 1.0) as f64,  // M1 right
			cl(base + u_pitch + u_yaw, 0.0, 1.0) as f64, // M2 rear
			cl(base + u_roll - u_yaw, 0.0, 1.0) as f64,  // M3 left
		]
	}
}

// =============================================================================
// W2 disturbance unit tests (cargo test -p ram_controller).
// =============================================================================

#[cfg(test)]
mod dist_tests
{
	use super::*;

	fn sim() -> AttitudeSim
	{
		AttitudeSim::new(0.001, 0.075, 2.4, 0.05, [0.0023, 0.0023, 0.0046], 9.81)
	}

	/// Run N steps under a fixed slightly-asymmetric PWM; return final state.
	fn run(s: &mut AttitudeSim, n: usize, pwm: [f32; 4]) -> ([f32; 4], [f32; 3])
	{
		for _ in 0..n
		{
			let _imu = s.read_imu(); // exercise the IMU path each step too
			s.step(pwm);
		}
		(s.quaternion(), s.omega)
	}

	const PWM: [f32; 4] = [0.52, 0.48, 0.50, 0.51];

	/// (a) OFF is deterministic AND set+clear_disturbance returns to the exact
	/// clean trajectory — the None branch adds nothing.
	#[test]
	fn off_matches_clean_golden()
	{
		// Golden: a sim that never touched the disturbance API.
		let mut a = sim();
		let (qa, oa) = run(&mut a, 500, PWM);
		// Determinism: a second clean sim reproduces it exactly.
		let mut b = sim();
		let (qb, ob) = run(&mut b, 500, PWM);
		assert_eq!(qa, qb);
		assert_eq!(oa, ob);
		// set_disturbance → clear_disturbance → reset ⇒ bit-identical to golden.
		let mut c = sim();
		c.set_disturbance(
			[0.01, 0.0, 0.0],
			0.05,
			0.1,
			[1.03, 0.97, 1.0, 1.0],
			0.02,
			0.001,
			0.1,
			42,
			0.0,
			0,
			0,
			0.0,
		);
		c.clear_disturbance();
		c.reset(None, None);
		let (qc, oc) = run(&mut c, 500, PWM);
		assert_eq!(qa, qc);
		assert_eq!(oa, oc);
	}

	/// (a') All-neutral disturbance fields (bias 0, sigmas 0, asym 1.0) also
	/// reproduce the clean trajectory value-for-value (×1.0 and +0.0 are exact).
	#[test]
	fn neutral_disturbance_matches_clean()
	{
		let mut a = sim();
		let (qa, oa) = run(&mut a, 500, PWM);
		let mut b = sim();
		b.set_disturbance(
			[0.0; 3], 0.0, 0.1, [1.0; 4], 0.0, 0.0, 0.0, 7, 0.0, 0, 0, 0.0,
		);
		let (qb, ob) = run(&mut b, 500, PWM);
		assert_eq!(qa, qb);
		assert_eq!(oa, ob);
	}

	/// (b) D1-only: a constant torque bias rotates a level, uncontrolled body
	/// (clean sim stays exactly level under symmetric zero torque).
	#[test]
	fn d1_bias_changes_steady_state()
	{
		let hover = [0.5, 0.5, 0.5, 0.5];
		let mut clean = sim();
		run(&mut clean, 1000, hover);
		let clean_err = clean.attitude_error(None);
		assert!(
			clean_err.abs() < 1e-6,
			"clean level sim drifted: {clean_err}"
		);

		let mut biased = sim();
		biased.set_disturbance(
			[0.002, 0.0, 0.0],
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
		);
		run(&mut biased, 1000, hover);
		let biased_err = biased.attitude_error(None);
		assert!(
			biased_err > 1e-3,
			"D1 bias produced no attitude change: {biased_err}"
		);
		// Positive roll bias ⇒ positive roll rate about +x.
		assert!(biased.omega[0] > 0.0);
	}

	/// (c) Same seed ⇒ identical trajectory; different seed ⇒ different.
	#[test]
	fn seed_reproducibility()
	{
		let dist = |s: &mut AttitudeSim, seed: u64| {
			s.set_disturbance(
				[0.001, 0.0, 0.0],
				0.02,
				0.1,
				[1.02, 0.98, 1.01, 0.99],
				0.01,
				0.0005,
				0.05,
				seed,
				0.0,
				0,
				0,
				0.0,
			);
		};
		let mut a = sim();
		dist(&mut a, 1234);
		let (qa, oa) = run(&mut a, 400, PWM);
		let mut b = sim();
		dist(&mut b, 1234);
		let (qb, ob) = run(&mut b, 400, PWM);
		assert_eq!(qa, qb);
		assert_eq!(oa, ob);
		let mut c = sim();
		dist(&mut c, 5678);
		let (qc, _oc) = run(&mut c, 400, PWM);
		assert_ne!(qa, qc, "different seeds produced identical trajectories");
	}

	/// (d) OU stationarity sanity: gust variance stays bounded near the
	/// stationary value sigma²·tau_c/2 (loose 3× band; 20k steps at 1 kHz).
	#[test]
	fn ou_gust_stationary_variance()
	{
		let sigma = 0.05_f32;
		let tau_c = 0.1_f32;
		let mut s = sim();
		s.set_disturbance(
			[0.0; 3], sigma, tau_c, [1.0; 4], 0.0, 0.0, 0.0, 99, 0.0, 0, 0, 0.0,
		);
		let mut sum = 0.0_f64;
		let mut sum_sq = 0.0_f64;
		let mut n = 0_usize;
		for i in 0..20_000
		{
			s.step([0.5; 4]);
			if i >= 2_000
			{
				// skip transient
				let g = s.gust[0] as f64;
				sum += g;
				sum_sq += g * g;
				n += 1;
			}
			// Keep the sim itself sane (gust torque swings it, that's fine).
			if s.is_unstable()
			{
				s.omega = [0.0; 3];
			}
		}
		let mean = sum / n as f64;
		let var = sum_sq / n as f64 - mean * mean;
		let theory = (sigma as f64) * (sigma as f64) * (tau_c as f64) / 2.0;
		assert!(
			var > theory / 3.0 && var < theory * 3.0,
			"OU variance {var:.3e} outside 3x band of theory {theory:.3e}"
		);
		assert!(
			mean.abs() < 10.0 * theory.sqrt(),
			"OU mean {mean:.3e} not near zero"
		);
	}

	/// D4: sensor noise perturbs read_imu but is idempotent at a fixed step,
	/// and the clean sim's IMU is untouched.
	#[test]
	fn d4_imu_noise_idempotent()
	{
		let mut s = sim();
		s.set_disturbance(
			[0.0; 3], 0.0, 0.1, [1.0; 4], 0.02, 0.0, 0.1, 3, 0.0, 0, 0, 0.0,
		);
		let (g1, a1) = s.read_imu();
		let (g2, a2) = s.read_imu();
		assert_eq!(g1, g2, "read_imu not idempotent at fixed step");
		assert_eq!(a1, a2);
		// Level, at rest: clean gyro would be exactly 0 — noise must move it.
		assert!(
			g1[0] != 0.0 || g1[1] != 0.0 || g1[2] != 0.0,
			"gyro noise absent"
		);
		s.step([0.5; 4]);
		let (g3, _a3) = s.read_imu();
		assert_ne!(g1, g3, "noise did not advance with step_idx");
	}

	/// Episode-seed derivation is stable (regression-pins the channel-15 hash
	/// the Metal kernel mirrors).
	#[test]
	fn episode_seed_derivation_stable()
	{
		let a = disturbance_episode_seed(42, 0);
		let b = disturbance_episode_seed(42, 1);
		let c = disturbance_episode_seed(43, 0);
		assert_ne!(a, b);
		assert_ne!(a, c);
		assert_eq!(a, disturbance_episode_seed(42, 0));
		assert_eq!(
			a,
			dist_hash_u32(dist_seed32(42), 0, 0, DIST_CH_EP_SEED, 0) as u64
		);
	}
}

// =============================================================================
// Overactuated Phase-1 sim tests (step_n / geometry; the legacy step() path
// must stay bit-identical — docs/OVERACTUATED_RESIDUAL_DESIGN.md).
// =============================================================================

#[cfg(test)]
mod overactuated_sim_tests
{
	use super::*;

	const ARM: f32 = 0.075;
	const KT: f32 = 2.4;
	const KD: f32 = 0.05;

	fn sim() -> AttitudeSim
	{
		AttitudeSim::new(0.001, ARM, KT, KD, [0.0023, 0.0023, 0.0046], 9.81)
	}

	const PWM4: [f32; 4] = [0.52, 0.48, 0.50, 0.51];

	/// Bit-identity gate: step_n with NO geometry is the legacy step().
	#[test]
	fn step_n_without_geometry_is_bitwise_legacy()
	{
		let mut a = sim();
		let mut b = sim();
		for _ in 0..500
		{
			a.step(PWM4);
			b.step_n_core(&PWM4).unwrap();
		}
		assert_eq!(a.quaternion(), b.quaternion());
		assert_eq!(a.omega, b.omega);
	}

	/// Golden gate: the quad expressed AS a geometry tracks the legacy mixer
	/// to float-accumulation tolerance over a long rollout.
	#[test]
	fn quad_geometry_tracks_legacy_step()
	{
		let mut a = sim();
		let mut b = sim();
		b.set_geometry_quad_plus(ARM, KT, KD);
		for _ in 0..1000
		{
			a.step(PWM4);
			b.step_n_core(&PWM4).unwrap();
		}
		let (qa, qb) = (a.quaternion(), b.quaternion());
		for i in 0..4
		{
			assert!(
				(qa[i] - qb[i]).abs() < 1e-4,
				"q[{i}]: {} vs {}",
				qa[i],
				qb[i]
			);
		}
		for i in 0..3
		{
			assert!((a.omega[i] - b.omega[i]).abs() < 1e-3, "omega[{i}]");
		}
	}

	/// D1/D2-composition parity: with disturbances armed, the no-geometry
	/// step_n still matches step() bit-for-bit (same torque + noise stream).
	#[test]
	fn step_n_disturbance_composition_matches_step()
	{
		let mut a = sim();
		let mut b = sim();
		for s in [&mut a, &mut b]
		{
			s.set_disturbance(
				[0.001, -0.002, 0.0005],
				0.02,
				0.1,
				[1.0, 1.0, 1.0, 1.0],
				0.0,
				0.0,
				0.0,
				1234,
				0.0,
				0,
				0,
				0.0,
			);
		}
		for _ in 0..300
		{
			a.step(PWM4);
			b.step_n_core(&PWM4).unwrap();
		}
		assert_eq!(a.quaternion(), b.quaternion());
		assert_eq!(a.omega, b.omega);
	}

	/// Octo hover balance: equal PWM on the symmetric octo-X leaves attitude
	/// level (near-zero torque), and wrong PWM count errors cleanly.
	#[test]
	fn octo_equal_pwm_stays_level()
	{
		let mut s = sim();
		s.set_geometry_octo_x(ARM, KT, KD);
		assert_eq!(s.num_rotors(), 8);
		assert!(
			s.step_n_core(&vec![0.5; 4]).is_err(),
			"wrong PWM count must error"
		);
		for _ in 0..500
		{
			s.step_n_core(&vec![0.5; 8]).unwrap();
		}
		let err = s.attitude_error(None);
		assert!(err < 1e-3, "octo hover drifted: {err} rad");
	}

	/// Perturbation: zero-perturb is a no-op; a real tilt error changes the
	/// trajectory (the mismatch signal the residual will learn) and a
	/// per-rotor asymmetry does too.
	#[test]
	fn perturbed_geometry_changes_dynamics()
	{
		let run = |tilt: Vec<f32>, asym: Option<Vec<f32>>| {
			let mut s = sim();
			s.set_geometry_octo_x(ARM, KT, KD);
			if !tilt.is_empty()
			{
				s.perturb_geometry_core(tilt, vec![]).unwrap();
			}
			s.set_rotor_asym_core(asym).unwrap();
			for _ in 0..500
			{
				s.step_n_core(&vec![0.5; 8]).unwrap();
			}
			s.attitude_error(None)
		};
		let clean = run(vec![], None);
		let zero_tilt = run(vec![0.0; 8], None);
		assert!(
			(clean - zero_tilt).abs() < 1e-7,
			"zero perturb must be a no-op"
		);
		let tilted = run(vec![3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], None);
		assert!(
			tilted > clean + 1e-3,
			"3-deg tilt error must disturb attitude: {tilted}"
		);
		let weak_motor = run(vec![], Some(vec![0.85, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
		assert!(
			weak_motor > clean + 1e-3,
			"weak rotor must disturb attitude: {weak_motor}"
		);
	}
}

#[cfg(test)]
mod sn0_tests
{
	//! Single-layer promotion (19/07/2026): sn=0 must be a first-class config —
	//! constructor, step, bptt_train_window (direct-write fast path, output-only
	//! writes), split_train_loop no-op. Mirrors metal_controller's test_controller
	//! builder but with an EMPTY state layer.
	use super::*;
	use rand::rngs::SmallRng;
	use rand::{Rng, SeedableRng};

	/// REPLAY-PARITY INVARIANT (12/08/2026) — the whole bug class in one test.
	///
	/// Any feature derived from the POLICY'S OWN internal state (obs_pwm reads
	/// the delta accumulator; obs_dhat's observer reads the applied action) is
	/// exposed to a train/deploy split, because training replays a RECORDED
	/// trajectory without re-running the policy. If the replay does not restore
	/// that state, the network trains on a feature stream deploy never produces
	/// and is then scored on the real one. That is exactly what shipped for
	/// obs_dhat (the 11-12/08 DOB arm measured it) and what still holds for
	/// obs_pwm (documented in controller_rollout.metal: "frozen in train,
	/// evolving in score").
	///
	/// The invariant: for a policy-state feature, the features the REPLAY sees
	/// must equal the features DEPLOY saw on the same trajectory.
	///
	/// obs_dhat: PASSES since Fix A (student_pwms restores the observer input).
	/// obs_pwm:  documented divergence — asserted here as a KNOWN GAP so the
	///           test states the truth rather than pretending it holds. Flip
	///           `OBS_PWM_FIXED` to true when the accumulator is restored in
	///           replay (same student_pwms plumbing), and this becomes a real
	///           parity assertion instead of a documented-gap assertion.
	#[test]
	fn replay_parity_for_policy_state_features()
	{
		const OBS_PWM_FIXED: bool = true;
		let b64 = [200.0f64, 200.0, 40.0];
		let n = 64usize;
		let (g, a, tg, pp) = synth_traj(n);

		// ---- DEPLOY: run the policy, record features + the applied action ----
		let mut deploy = dhat_feature_controller(Some(b64), false);
		deploy.reset(0.0);
		let mut deploy_feats: Vec<Vec<f32>> = Vec::with_capacity(n);
		for t in 0..n
		{
			deploy_feats.push(deploy.compute_features(g[t], a[t], tg[t]));
			// The policy's action for this step, fed back exactly as the live
			// loop does (step() would decode; here the recorded pid_pwms stand
			// in for "what flew", which is what the trajectory stores).
			deploy.observe_applied(pp[t]);
		}

		// ---- REPLAY: same trajectory, observer restored from the record ----
		let mut replay = dhat_feature_controller(Some(b64), false);
		replay.reset(0.0);
		let mut replay_feats: Vec<Vec<f32>> = Vec::with_capacity(n);
		for t in 0..n
		{
			replay_feats.push(replay.compute_features(g[t], a[t], tg[t]));
			replay.observe_applied(pp[t]); // Fix A's student_pwms contract
		}

		// ---- NEGATIVE CONTROL: the PRE-FIX replay (no observe_applied) -------
		// Without the contract the accumulator stays at its hover init, which is
		// precisely the shipped bug. This arm MUST diverge — otherwise the
		// positive assertion below is a tautology and would not have caught it.
		let mut broken = dhat_feature_controller(Some(b64), false);
		broken.reset(0.0);
		let mut broken_feats: Vec<Vec<f32>> = Vec::with_capacity(n);
		for t in 0..n
		{
			broken_feats.push(broken.compute_features(g[t], a[t], tg[t]));
			// (deliberately NOT calling observe_applied — the old replay path)
		}

		// d̂ occupies the LAST 3 feature slots (canonical order).
		let nf = deploy_feats[0].len();
		assert!(nf >= 3);
		let mut broken_diffs = 0usize;
		for t in 0..n
		{
			for f in (nf - 3)..nf
			{
				assert_eq!(
					deploy_feats[t][f].to_bits(),
					replay_feats[t][f].to_bits(),
					"obs_dhat replay parity broken at step {t}, feature {f}: \
					 deploy {} vs replay {} — the observer input diverged again",
					deploy_feats[t][f],
					replay_feats[t][f]
				);
				if broken_feats[t][f].to_bits() != deploy_feats[t][f].to_bits()
				{
					broken_diffs += 1;
				}
			}
		}
		assert!(
			broken_diffs > 0,
			"TEST HAS NO TEETH: the pre-fix replay (no observe_applied) produced \
			 identical d̂ features, so this test could not detect the bug it exists \
			 to guard. Check that the trajectory actually exercises the observer."
		);

		// ---- obs_pwm: FIXED 13/09/2026 (ReplayObs.pwm_dev) --------------------
		// Deploy evolves the accumulator through decode_outputs(); the replay
		// never calls it, so before the fix a replay's obs_pwm features sat at
		// the hover init (arm B `_bd` s2: 0.0%/57°, every address missed). The
		// rollout now records the accumulator each step (pwm_accumulator_obs)
		// and apply_replay_obs restores it. Same shape as the d̂ half above:
		// deploy vs restored replay must agree bit-for-bit; the un-restored
		// replay MUST differ or the assertion has no teeth.
		assert!(OBS_PWM_FIXED, "flip the constant with the fix");
		let m = 4usize;
		// DEPLOY: the accumulator moves as step() would decode it — the recorded
		// pid_pwms stand in for the decoded action, exactly like the d̂ half.
		let mut deploy = sn0_controller_obs_pwm();
		deploy.reset(0.0);
		let mut dep_feats: Vec<Vec<f32>> = Vec::with_capacity(n);
		let mut pwm_dev: Vec<[f32; 4]> = Vec::with_capacity(n);
		for t in 0..n
		{
			pwm_dev.push(deploy.pwm_feature_obs());
			dep_feats.push(deploy.compute_features(g[t], a[t], tg[t]));
			deploy.set_pwm_accumulator(pp[t]);
		}
		let ro = ReplayObs { vert: vec![[0.0; 3]; n], horiz: vec![[0.0; 4]; n], pwm_dev, att_up: vec![], cascade: vec![], dhat: vec![], att_bias: vec![], yaw_heading: vec![], rate_err: vec![], ref_obs: vec![], sp_prev: vec![] };
		// REPLAY with the stream restored.
		let mut replay = sn0_controller_obs_pwm();
		replay.reset(0.0);
		replay.replay_obs_guard(Some(&ro), n, "test");
		let mut rep_feats: Vec<Vec<f32>> = Vec::with_capacity(n);
		for t in 0..n
		{
			replay.apply_replay_obs(Some(&ro), t);
			rep_feats.push(replay.compute_features(g[t], a[t], tg[t]));
		}
		// NEGATIVE CONTROL: the pre-fix replay (no stream).
		let mut broken = sn0_controller_obs_pwm();
		broken.reset(0.0);
		let mut brk_feats: Vec<Vec<f32>> = Vec::with_capacity(n);
		for t in 0..n
		{
			brk_feats.push(broken.compute_features(g[t], a[t], tg[t]));
		}
		let k = dep_feats[0].len();
		let mut broken_diffs = 0usize;
		for t in 0..n
		{
			for i in 0..m
			{
				assert_eq!(
					dep_feats[t][k - m + i].to_bits(),
					rep_feats[t][k - m + i].to_bits(),
					"obs_pwm replay parity broken at step {t}, motor {i}: deploy {} vs replay {}",
					dep_feats[t][k - m + i],
					rep_feats[t][k - m + i]
				);
				if brk_feats[t][k - m + i].to_bits() != dep_feats[t][k - m + i].to_bits()
				{
					broken_diffs += 1;
				}
			}
		}
		assert!(
			broken_diffs > 0,
			"TEST HAS NO TEETH: the un-restored replay produced identical pwm features"
		);
		// The guard is the fail-LOUD half: an obs_pwm controller must refuse a
		// stream without the accumulator.
		let short = ReplayObs { vert: vec![[0.0; 3]; n], horiz: vec![[0.0; 4]; n], pwm_dev: vec![], att_up: vec![], cascade: vec![], dhat: vec![], att_bias: vec![], yaw_heading: vec![], rate_err: vec![], ref_obs: vec![], sp_prev: vec![] };
		let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			sn0_controller_obs_pwm().replay_obs_guard(Some(&short), n, "test")
		}));
		assert!(r.is_err(), "replay_obs_guard must refuse an obs_pwm replay without pwm_dev");
	}

	/// sn=0 controller with obs_pwm ON (the second policy-state feature).
	fn sn0_controller_obs_pwm() -> WnnController
	{
		let (levels, bpf, window, obpn) = (4usize, 3usize, 2usize, 8usize);
		let num_motors = 4usize;
		let num_features = 9usize + num_motors; // pidmix-ish + pwm slots
		let frame_bits = num_features * bpf;
		let mut rng = SmallRng::seed_from_u64(4242);
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|_| rng.gen_range(-5.0f32..5.0))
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
			true, // obs_pwm ON
			false,
			false,
			0.99,
			1.0,
			0.001,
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
			false, // stage-1 vertical channel OFF
			false,
			false, // stage-2 horizontal channel OFF
			false, // arm D output_full_window OFF (legacy)
			1,     // frame_stride = 1 (legacy every-step window)
		)
		.expect("obs_pwm controller must construct")
	}

	/// ABI 35 — the student's d̂ observer under motor lag. Drives a dhat-on
	/// controller with the DAgger/deploy protocol (compute_features(t), then the
	/// command that flew) through a LAGGED plant with no disturbance, returning
	/// (mean over steps of max-axis |d̂|, the observer's actuator twin per step,
	/// the plant-expression reference filter per step).
	fn lag_observer_run(observer_lag_s: f32, plant_lag_s: f32, steps: usize) -> (f64, Vec<[f32; 4]>, Vec<[f32; 4]>)
	{
		let b = calibrate_control_gains_rs(0.001, 0.075, 2.4, 0.05, [0.0023, 0.0023, 0.0046], 9.81, 0.5, 0.05);
		let mut c = dhat_feature_controller(Some([b[0], b[1], b[2]]), false);
		c.set_observer_motor_lag_core(observer_lag_s);
		let mut sim = AttitudeSim::new(0.001, 0.075, 2.4, 0.05, [0.0023, 0.0023, 0.0046], 9.81);
		sim.set_motor_lag(plant_lag_s);
		c.reset(0.0);
		sim.reset(Some([1.0, 0.0, 0.0, 0.0]), Some([0.0; 3]));
		let alpha = 4.0f32 * 0.001 / plant_lag_s.max(4.0 * 0.001);
		let (mut twin, mut reference) = (Vec::new(), Vec::new());
		let mut filt = [0.0f32; 4];
		let mut sum = 0.0f64;
		for t in 0..steps
		{
			let (gyro, accel) = sim.read_imu();
			let _ = c.compute_features(gyro, accel, [0.0; 3]);
			if t >= 1
			{
				twin.push([c.dhat_ua[0], c.dhat_ua[1], c.dhat_ua[2], c.dhat_ua[3]]);
				reference.push(filt);
			}
			sum += c.dhat_estimate().iter().fold(0.0f64, |m, v| m.max(v.abs() as f64));
			// A command that keeps changing (what a lag is visible on), near hover.
			let w = (t as f32) * 0.02;
			let cmd = [0.5 + 0.03 * w.sin(), 0.5 - 0.02 * w.cos(), 0.5 + 0.03 * w.sin(), 0.5 - 0.02 * w.cos()];
			for m in 0..4
			{
				filt[m] = if t == 0 { cmd[m] } else { filt[m] + alpha * (cmd[m] - filt[m]) };
			}
			c.observe_applied(cmd);
			sim.step(cmd);
		}
		(sum / steps as f64, twin, reference)
	}

	/// The observer's actuator twin IS the plant's filter: bit-equal, every step
	/// (same f32 expression, same seeding at the first command).
	#[test]
	fn abi35_observer_twin_equals_plant_filter()
	{
		for tt in [0.15f32, 0.30]
		{
			let (_, twin, reference) = lag_observer_run(tt, tt, 600);
			assert_eq!(twin.len(), 599);
			for (t, (a, r)) in twin.iter().zip(reference.iter()).enumerate()
			{
				assert_eq!(a, r, "T={tt} step {}: observer twin {a:?} vs plant filter {r:?}", t + 1);
			}
		}
	}

	/// With NO disturbance the lag-aware observer stays near 0, while the ABI-34
	/// command convention reads the actuator lag as a disturbance — the student
	/// twin of abi34_tests::mpcof_observer_does_not_read_lag_as_disturbance.
	#[test]
	fn abi35_observer_does_not_read_lag_as_disturbance()
	{
		for tt in [0.15f32, 0.30]
		{
			let (aware, ..) = lag_observer_run(tt, tt, 1500);
			let (blind, ..) = lag_observer_run(0.0, tt, 1500);
			eprintln!("[abi35] T={tt} student mean max|d̂|: aware {aware:.4} blind {blind:.4}");
			assert!(aware < 0.25 * blind, "T={tt}: lag-aware d̂ {aware} not well below command-convention {blind}");
		}
	}

	/// T = 0 (and an observer lag of 0 set explicitly) is the ABI-34 command
	/// convention bit-for-bit: the default controller and one with
	/// set_observer_motor_lag(0) produce identical feature streams on the
	/// unlagged plant.
	#[test]
	fn abi35_observer_lag_zero_is_the_command()
	{
		let b = calibrate_control_gains_rs(0.001, 0.075, 2.4, 0.05, [0.0023, 0.0023, 0.0046], 9.81, 0.5, 0.05);
		let mut a = dhat_feature_controller(Some([b[0], b[1], b[2]]), false);
		let mut z = dhat_feature_controller(Some([b[0], b[1], b[2]]), false);
		assert_eq!(a.observer_lag_alpha(), 0.0);
		z.set_observer_motor_lag_core(0.0);
		assert_eq!(z.observer_lag_alpha(), 0.0);
		let mut sim = AttitudeSim::new(0.001, 0.075, 2.4, 0.05, [0.0023, 0.0023, 0.0046], 9.81);
		a.reset(0.0);
		z.reset(0.0);
		sim.reset(Some([0.995, 0.06, -0.08, 0.0]), Some([0.2, -0.1, 0.05]));
		for _ in 0..400
		{
			let (gyro, accel) = sim.read_imu();
			let pa = a.step(gyro, accel, [0.0; 3]);
			let pz = z.step(gyro, accel, [0.0; 3]);
			assert_eq!(pa, pz);
			assert_eq!(a.dhat_estimate(), z.dhat_estimate());
			sim.step([pa[0], pa[1], pa[2], pa[3]]);
		}
	}

	/// sn=0 controller with the d̂ observer ON (feature path; ff optional).
	fn dhat_feature_controller(dhat_b: Option<[f64; 3]>, ff: bool) -> WnnController
	{
		let (levels, bpf, window, obpn) = (4usize, 3usize, 2usize, 8usize);
		let num_motors = 4usize;
		let num_features = 9usize + if dhat_b.is_some() { 3 } else { 0 };
		let frame_bits = num_features * bpf;
		let mut rng = SmallRng::seed_from_u64(99);
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|_| rng.gen_range(-1.0f32..1.0))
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
			0.001,
			false,
			1,
			ram_core::neuron_memory::BINARY,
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
		.expect("dhat feature controller must construct")
	}

	/// MOTOR LAG — OFF is BIT-IDENTICAL (the invariant every prior result rests on).
	///
	/// Default 0.0 must not perturb a single float, or every number flown before
	/// 12/08/2026 silently stops reproducing. Asserts on the raw bit patterns of
	/// the full state, not an epsilon.
	#[test]
	fn motor_lag_off_is_bit_identical()
	{
		let mk = || AttitudeSim::new(0.001, 0.06, 5.0, 0.02, [3.2e-3, 3.2e-3, 5.5e-3], 9.81);
		let (mut a, mut b) = (mk(), mk());
		b.set_motor_lag(0.0); // explicit OFF == default
		let cmds = [
			[0.5f32, 0.5, 0.5, 0.5],
			[0.7, 0.3, 0.6, 0.4],
			[0.1, 0.9, 0.2, 0.8],
		];
		for i in 0..300
		{
			let c = cmds[i % cmds.len()];
			a.step(c);
			b.step(c);
		}
		let (qa, qb) = (a.quaternion(), b.quaternion());
		for k in 0..4
		{
			assert_eq!(
				qa[k].to_bits(),
				qb[k].to_bits(),
				"lag=0.0 perturbed the quaternion at component {k} — every pre-12/08 \
				 result depends on this being bit-identical"
			);
		}
	}

	/// MOTOR LAG — the filter is Molchanov eq. (7) and T is the 2% SETTLING time.
	///
	/// Drives a step input and checks the response against the paper's OWN
	/// definition: after T seconds the filtered command must be within 2% of the
	/// target, and at τ = T/4 it must be at ~63.2% (the time-constant
	/// definition). A build that read T as τ would settle 4× too slowly and fail
	/// the first assertion — which is the whole point of pinning it here
	/// (docs/disturbance_param_sources.md S8/S8b).
	#[test]
	fn motor_lag_matches_molchanov_settling_time()
	{
		let dt = 0.001f32;
		let tt = 0.15f32; // Molchanov nominal T (2% settling)
		let mut sim = AttitudeSim::new(dt, 0.06, 5.0, 0.02, [3.2e-3, 3.2e-3, 5.5e-3], 9.81);
		sim.set_motor_lag(tt);
		assert_eq!(sim.motor_lag(), tt);

		// Analytic twin of eq. (7) on one channel: u' += (4dt/T)(u − u').
		let alpha = 4.0 * dt / tt;
		let (target, start) = (1.0f32, 0.5f32);
		let mut u = start;
		let n_tau = (tt / 4.0 / dt).round() as usize; // τ = T/4
		let n_set = (tt / dt).round() as usize; // T
		let (mut at_tau, mut at_set) = (0.0f32, 0.0f32);
		for i in 1..=n_set
		{
			u += alpha * (target - u);
			if i == n_tau
			{
				at_tau = u;
			}
			if i == n_set
			{
				at_set = u;
			}
		}
		let frac_tau = (at_tau - start) / (target - start);
		let frac_set = (at_set - start) / (target - start);
		assert!(
			(frac_tau - 0.632).abs() < 0.02,
			"at t=τ=T/4 the response should be ~63.2% of the step, got {:.1}% — \
			 the 4 in eq. (7) is the settling-time↔time-constant conversion",
			frac_tau * 100.0
		);
		assert!(
			frac_set > 0.98,
			"at t=T the response should be within 2% of the step (that IS the \
			 definition of T), got {:.1}% — a build that reads T as the time \
			 constant lands here at ~63%",
			frac_set * 100.0
		);

		// And the sim's own filter must equal that analytic twin step-for-step.
		let mut s2 = AttitudeSim::new(dt, 0.06, 5.0, 0.02, [3.2e-3, 3.2e-3, 5.5e-3], 9.81);
		s2.set_motor_lag(tt);
		let mut expect = [0.5f32; 4];
		let mut first = true;
		for _ in 0..500
		{
			let got = s2.apply_motor_lag(&[1.0, 1.0, 1.0, 1.0], 4);
			if first
			{
				expect = [1.0; 4];
				first = false;
			}
			// seeds at the command
			else
			{
				for m in 0..4
				{
					expect[m] += alpha * (1.0 - expect[m]);
				}
			}
			for m in 0..4
			{
				assert!(
					(got[m] - expect[m]).abs() < 1e-6,
					"filter diverged from eq. (7) on motor {m}: {} vs {}",
					got[m],
					expect[m]
				);
			}
		}
	}

	/// MOTOR LAG — a lagged plant must actually behave differently, or the knob
	/// is a no-op that would let a transfer test "pass" without modelling anything.
	#[test]
	fn motor_lag_on_changes_the_trajectory()
	{
		let mk = || AttitudeSim::new(0.001, 0.06, 5.0, 0.02, [3.2e-3, 3.2e-3, 5.5e-3], 9.81);
		let (mut a, mut b) = (mk(), mk());
		b.set_motor_lag(0.15);
		for i in 0..400
		{
			// An aggressive alternating differential — the case lag actually bites.
			let c = if i % 2 == 0
			{
				[0.9f32, 0.1, 0.9, 0.1]
			}
			else
			{
				[0.1f32, 0.9, 0.1, 0.9]
			};
			a.step(c);
			b.step(c);
		}
		let (qa, qb) = (a.quaternion(), b.quaternion());
		let diff: f32 = (0..4).map(|k| (qa[k] - qb[k]).abs()).sum();
		assert!(
			diff > 1e-4,
			"lag=0.15 produced a trajectory indistinguishable from lag=0 (Σ|Δq| = {diff:.2e}) \
			 — the knob is not reaching the plant"
		);
	}

	/// STAGE 1 TRANSLATION — OFF is BIT-IDENTICAL (the same invariant motor lag
	/// carries: default-off must not perturb a single float of any pre-13/08 run).
	#[test]
	fn translation_off_is_bit_identical()
	{
		let mk = || AttitudeSim::new(0.001, 0.06, 5.0, 0.02, [3.2e-3, 3.2e-3, 5.5e-3], 9.81);
		let (mut a, mut b) = (mk(), mk());
		b.set_translation_core(0.25).unwrap();
		b.clear_translation(); // enable-then-clear == never enabled
		let cmds = [
			[0.5f32, 0.5, 0.5, 0.5],
			[0.7, 0.3, 0.6, 0.4],
			[0.1, 0.9, 0.2, 0.8],
		];
		for i in 0..300
		{
			let c = cmds[i % cmds.len()];
			a.step(c);
			b.step(c);
		}
		let (qa, qb) = (a.quaternion(), b.quaternion());
		for k in 0..4
		{
			assert_eq!(
				qa[k].to_bits(),
				qb[k].to_bits(),
				"translation off perturbed the quaternion at component {k}"
			);
		}
	}

	/// STAGE 1 TRANSLATION — ON leaves the ATTITUDE trajectory bit-identical.
	///
	/// Stronger than the off-invariant: the coupling is one-way (attitude tilts
	/// thrust; z never feeds back into rotation), so even an ENABLED sim must
	/// reproduce every attitude float bit-for-bit. Any future edit that couples
	/// z into the attitude RK4 trips this. The z state itself must move, or the
	/// knob is not reaching the plant.
	#[test]
	fn translation_on_leaves_attitude_bit_identical()
	{
		let mk = || AttitudeSim::new(0.001, 0.06, 5.0, 0.02, [3.2e-3, 3.2e-3, 5.5e-3], 9.81);
		let (mut a, mut b) = (mk(), mk());
		b.set_translation_core(0.25).unwrap();
		let cmds = [
			[0.5f32, 0.5, 0.5, 0.5],
			[0.7, 0.3, 0.6, 0.4],
			[0.1, 0.9, 0.2, 0.8],
		];
		for i in 0..300
		{
			let c = cmds[i % cmds.len()];
			a.step(c);
			b.step(c);
		}
		let (qa, qb) = (a.quaternion(), b.quaternion());
		for k in 0..4
		{
			assert_eq!(
				qa[k].to_bits(),
				qb[k].to_bits(),
				"translation ON perturbed the attitude at component {k} — the coupling \
				 must be one-way (attitude → z, never z → attitude)"
			);
		}
		assert!(a.altitude().abs() < 1e-12, "disabled sim's z moved");
		assert!(
			b.altitude().abs() > 1e-3,
			"enabled sim's z did not move (z = {}) — the knob is not reaching the plant",
			b.altitude()
		);
	}

	/// STAGE 1 TRANSLATION — hover PWM holds altitude (spec pass criterion:
	/// "a classical full-state controller hovers"; the open-loop version is the
	/// plant-only slice of that). Also pins hover_pwm as the DERIVED constant
	/// replacing the magic 0.5: with cf21_brushless numbers it is ~0.694, not 0.5.
	#[test]
	fn translation_hover_holds_altitude()
	{
		// cf21_brushless-class plant: mass 0.0393 kg, k_thrust 0.2 N/pwm² per motor.
		let mut sim = AttitudeSim::new(
			0.001,
			0.0707,
			0.2,
			0.0057,
			[1.66e-5, 1.66e-5, 2.93e-5],
			9.81,
		);
		assert!(
			sim.hover_pwm_core().is_err(),
			"hover point must be undefined without a mass"
		);
		sim.set_translation_core(0.0393).unwrap();
		let hover = sim.hover_pwm_core().unwrap();
		assert!(
			(hover - 0.6942).abs() < 1e-3,
			"cf21 hover pwm should be ~0.694 (√(mg/4k)), got {hover}"
		);
		for _ in 0..2000
		{
			sim.step([hover, hover, hover, hover]);
		}
		assert!(
			sim.altitude().abs() < 1e-3 && sim.vertical_velocity().abs() < 1e-3,
			"hover pwm drifted: z = {} m, vz = {} m/s after 2 s",
			sim.altitude(),
			sim.vertical_velocity()
		);
	}

	/// STAGE 1 TRANSLATION — drop test falls at g (spec pass criterion, verbatim).
	#[test]
	fn translation_drop_test_falls_at_g()
	{
		let mut sim = AttitudeSim::new(
			0.001,
			0.0707,
			0.2,
			0.0057,
			[1.66e-5, 1.66e-5, 2.93e-5],
			9.81,
		);
		sim.set_translation_core(0.0393).unwrap();
		for _ in 0..1000
		{
			sim.step([0.0, 0.0, 0.0, 0.0]);
		}
		assert!(
			(sim.vertical_velocity() + 9.81).abs() < 0.02,
			"after 1 s of free fall vz should be −9.81 m/s, got {}",
			sim.vertical_velocity()
		);
		assert!(
			(sim.altitude() + 4.905).abs() < 0.02,
			"after 1 s of free fall z should be −g·t²/2 = −4.905 m, got {}",
			sim.altitude()
		);
	}

	/// STAGE 1 TRANSLATION — a tilted vehicle loses lift (the attitude→z coupling
	/// that makes collective interesting; scope C spec, stage 1 "the change" §1).
	/// 30° of roll at hover throttle ⇒ az = g·(cos 30° − 1) ≈ −1.31 m/s², sinking.
	#[test]
	fn translation_tilt_loses_lift()
	{
		let mut sim = AttitudeSim::new(
			0.001,
			0.0707,
			0.2,
			0.0057,
			[1.66e-5, 1.66e-5, 2.93e-5],
			9.81,
		);
		sim.set_translation_core(0.0393).unwrap();
		// roll 30°: q = (cos 15°, sin 15°, 0, 0). Symmetric pwm ⇒ zero torque ⇒
		// the tilt persists while z integrates under the reduced vertical thrust.
		sim.reset(Some([0.965_926, 0.258_819, 0.0, 0.0]), None);
		let hover = sim.hover_pwm_core().unwrap();
		for _ in 0..1000
		{
			sim.step([hover, hover, hover, hover]);
		}
		assert!(
			sim.vertical_velocity() < -1.0 && sim.altitude() < -0.5,
			"30° tilt at hover throttle should sink ~1.3 m/s²: vz = {} m/s, z = {} m",
			sim.vertical_velocity(),
			sim.altitude()
		);
	}

	/// STAGE 1 COLLECTIVE ANCHOR — the fix for the free-fall start (13/08/2026).
	///
	/// Default 0.5 must be bit-identical to the legacy neutral, and setting the
	/// anchor to the derived hover point must make an UNTRAINED controller hold
	/// altitude instead of falling ~9.5 m per 2 s episode. Without this the
	/// student's own throttle error corrupts its accelerometer — its only
	/// attitude sense — which is what collapsed the lambda=0 control arm.
	/// STAGE 2 CHUNK C: the horizontal features must cost exactly 4 slots and
	/// must be INERT while off. The address layout is what every banked result
	/// depends on, so "off ⇒ identical feature count" is the lineage guarantee.
	#[test]
	fn stage2_horizontal_features_cost_four_and_are_inert_when_off()
	{
		let build = |pos: bool, vel: bool| -> usize {
			let (bpf, window, obpn) = (3usize, 2usize, 8usize);
			// 9 base + the two stage-2 flags (2 features each).
			let nf = 9 + 2 * (pos as usize) + 2 * (vel as usize);
			let frame = nf * bpf;
			let th: Vec<f32> = (0..frame).map(|i| (i % bpf) as f32 - 1.0).collect();
			let oc: Vec<i64> = (0..4 * 4 * obpn).map(|i| (i % frame) as i64).collect();
			let c = WnnController::new_core(
				4,
				4,
				bpf,
				window,
				0,
				0,
				obpn,
				th,
				Vec::new(),
				oc,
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
				0.001,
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
				false, // stage-1 vertical OFF
				pos,
				vel,
				false, // arm D output_full_window OFF (legacy)
				1,     // frame_stride = 1 (legacy every-step window)
			)
			.expect("must construct");
			c.num_features()
		};
		assert_eq!(
			build(false, false),
			9,
			"both off must be the stage-1 base layout"
		);
		assert_eq!(
			build(true, false),
			11,
			"pos_err_xy must add BOTH axes (2), not 1"
		);
		assert_eq!(
			build(false, true),
			11,
			"vel_xy must add BOTH axes (2), not 1"
		);
		assert_eq!(build(true, true), 13, "18→22 in the real config = +4 here");
	}

	/// STAGE 2 CHUNK C: the reward's position term is RADIAL, so it must be
	/// blind to direction — equal displacement in any compass direction must
	/// score identically. Per-axis weights would let the GA learn a preferred
	/// heading that exists only in the reward.
	#[test]
	fn stage2_position_reward_is_radially_symmetric_and_gated()
	{
		let r = |ex: f32, ey: f32, lp: f32| {
			compute_reward_stage2(0.05, 0.0, 0, 0.2, 0.1, 0.0, 0.0, ex, ey, lp)
		};
		// Gated: lambda_pos = 0 is EXACTLY the stage-1 reward, whatever the error.
		let s1 = compute_reward_stage1(0.05, 0.0, 0, 0.2, 0.1, 0.0, 0.0);
		assert_eq!(
			r(3.0, -4.0, 0.0),
			s1,
			"lambda_pos=0 must be bit-identical to stage 1"
		);

		// Radial: every point on a circle of radius 1 scores the same.
		let base = r(1.0, 0.0, 2.0);
		for k in 0..8
		{
			let a = (k as f32) * std::f32::consts::FRAC_PI_4;
			let v = r(a.cos(), a.sin(), 2.0);
			assert!(
				(v - base).abs() < 1e-5,
				"radial symmetry broken at {:.0}°: {v} vs {base}",
				a.to_degrees()
			);
		}
		// Monotone in radius, and the magnitude is the stated formula.
		assert!(
			r(2.0, 0.0, 2.0) < r(1.0, 0.0, 2.0),
			"farther must score worse"
		);
		assert!(
			(r(3.0, 4.0, 1.0) - (s1 - 25.0)).abs() < 1e-4,
			"3-4-5 triangle: penalty must be lambda_pos*(9+16) = 25"
		);
	}

	/// STAGE 2 (13/08/2026). Two properties in one fixture, because they are the
	/// two halves of the same claim:
	///
	/// 1. INERT WITHOUT TILT — a level vehicle must not drift. R13/R23 are
	///    exactly 0 at zero roll/pitch, so every stage-1 result stays what it
	///    was; if this ever fails, adding x/y silently moved the vertical
	///    lineage.
	/// 2. REAL AUTHORITY WITH TILT — a pitched vehicle must accelerate along
	///    +x with magnitude ≈ g·θ, which is the linearization the stage-2
	///    position loop inverts to get its tilt reference. A sim that tilts but
	///    does not translate would let the teacher look correct while commanding
	///    nothing.
	#[test]
	fn stage2_horizontal_inert_without_tilt_and_authoritative_with_it()
	{
		let (mass, g, k) = (0.0393f32, 9.81f32, 0.2f32);
		let hover = (mass * g / (4.0 * k)).sqrt();
		let steps = 1000; // 1 s at dt = 1 ms

		let fly = |pitch: f32| -> ([f32; 2], [f32; 2]) {
			let mut sim = AttitudeSim::new(0.001, 0.0707, k, 0.0057, [1.66e-5, 1.66e-5, 2.93e-5], g);
			sim.set_translation_core(mass).expect("translation");
			// Pitch about body-y: q = (cos(θ/2), 0, sin(θ/2), 0).
			let h = (pitch / 2.0) as f64;
			let q0 = [h.cos() as f32, 0.0, h.sin() as f32, 0.0];
			sim.reset(Some(q0), Some([0.0; 3]));
			for _ in 0..steps
			{
				sim.step([hover; 4]);
			}
			(sim.position_xy_rs(), sim.velocity_xy_rs())
		};

		// 1. Level: no horizontal motion at all, exactly.
		let (p_level, v_level) = fly(0.0);
		assert_eq!(
			p_level,
			[0.0, 0.0],
			"a level vehicle must not drift — got {p_level:?}; stage-1 lineage broken"
		);
		assert_eq!(
			v_level,
			[0.0, 0.0],
			"level vehicle gained horizontal velocity: {v_level:?}"
		);

		// 2. Pitched 10°: ẍ ≈ g·sin θ, so after t seconds vx ≈ g·sin θ·t.
		//    Hover thrust with the vehicle tilted gives ΣT/m = g, so the
		//    horizontal component is exactly g·R13 = g·sin θ.
		let theta = 10.0f32.to_radians();
		let (p_tilt, v_tilt) = fly(theta);
		let t = steps as f32 * 0.001;
		let expect_vx = g * theta.sin() * t;
		assert!(
			(v_tilt[0] - expect_vx).abs() < 0.02 * expect_vx.abs().max(1e-3),
			"pitched hover must accelerate along +x at g·sinθ: expected vx ≈ {expect_vx:.4} m/s, \
			 got {:.4} (this linearization IS the stage-2 position loop's plant model)",
			v_tilt[0]
		);
		assert!(
			p_tilt[0] > 0.0,
			"pitch-forward must move +x, got {:.4} m",
			p_tilt[0]
		);
		assert!(
			v_tilt[1].abs() < 1e-6,
			"a pure pitch must not induce y-motion, got vy = {:.2e}",
			v_tilt[1]
		);
	}

	#[test]
	fn stage1_collective_anchor_stops_the_free_fall()
	{
		let (mass, g, k) = (0.0393f32, 9.81f32, 0.2f32);
		let hover = (mass * g / (4.0 * k)).sqrt();

		// Default anchor is the legacy neutral, untouched.
		let c0 = sn0_controller(ram_core::neuron_memory::BINARY);
		assert_eq!(
			c0.collective_anchor(),
			0.5,
			"the default anchor must stay the legacy 0.5 or every banked run shifts"
		);

		// Fly an UNTRAINED controller (delta mode) at each anchor and compare fall.
		let fly = |anchor: Option<f32>| -> f32 {
			let mut c = delta_controller_for_anchor();
			let mut sim = AttitudeSim::new(0.001, 0.0707, k, 0.0057, [1.66e-5, 1.66e-5, 2.93e-5], g);
			sim.set_translation_core(mass).expect("translation");
			sim.reset(None, None);
			c.reset(0.0);
			if let Some(a) = anchor
			{
				c.set_collective_anchor(a);
			}
			for _ in 0..2000
			{
				let (gyro, accel) = sim.read_imu();
				let pwm = c.step(gyro, accel, [0.0; 3]);
				sim.step([pwm[0], pwm[1], pwm[2], pwm[3]]);
			}
			sim.altitude()
		};
		let z_neutral = fly(None);
		let z_anchored = fly(Some(hover));
		assert!(z_neutral < -5.0,
			"the 0.5-neutral start should free-fall (got z = {z_neutral:.2} m) — if not, 			 this test no longer reproduces the bug it guards");
		assert!(z_anchored.abs() < 1.0,
			"anchoring at hover should hold altitude, got z = {z_anchored:.2} m 			 (neutral start fell to {z_neutral:.2} m)");
	}

	/// Untrained delta-mode controller for the anchor test (all cells EMPTY, so
	/// every decode is the neutral ⇒ zero delta ⇒ it sits at the anchor).
	fn delta_controller_for_anchor() -> WnnController
	{
		let (levels, bpf, window, obpn) = (16usize, 3usize, 2usize, 8usize);
		let mut rng = SmallRng::seed_from_u64(0xA5C0);
		let frame_bits = 9 * bpf;
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|_| rng.gen_range(-5.0f32..5.0))
			.collect();
		let out_conn: Vec<i64> = (0..4 * levels * obpn)
			.map(|_| rng.gen_range(0..frame_bits) as i64)
			.collect();
		WnnController::new_core(
			4,
			levels,
			bpf,
			window,
			0,
			0,
			obpn,
			thresholds,
			Vec::new(),
			out_conn,
			true,
			0.1,
			0.95,
			1.0, // delta_control ON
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
			0.001,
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
			false, // stage-2 horizontal channel OFF
			false, // arm D output_full_window OFF (legacy)
			1,     // frame_stride = 1 (legacy every-step window)
		)
		.expect("anchor fixture must construct")
	}

	/// STAGE 1 END-TO-END — the pieces COMPOSE: the derived altitude PD flying
	/// the translation-enabled sim holds, climbs, and recovers. This is the
	/// spec's own chunk-A pass criterion ("a classical full-state controller
	/// hovers and holds position in it") for the vertical slice, and it is what
	/// a stage-1 student's bar will be measured against.
	#[test]
	fn stage1_altitude_pd_closes_the_loop()
	{
		let (mass, g, k) = (0.0393f32, 9.81f32, 0.2f32);
		let pd =
			crate::altitude_pd::AltitudePd::from_plant(mass as f64, g as f64, k as f64, 2.0, 1.0, 0.25)
				.expect("cf21 plant");
		// name, z0, target
		let cases = [
			("hold", 0.0f32, 0.0f32),
			("climb", 0.0, 0.5),
			("recover", -0.4, 0.0),
		];
		for (name, z0, target) in cases
		{
			let mut sim = AttitudeSim::new(0.001, 0.0707, k, 0.0057, [1.66e-5, 1.66e-5, 2.93e-5], g);
			sim
				.set_translation_core(mass)
				.expect("translation must enable");
			let hover = sim.hover_pwm_core().expect("hover point");
			sim.reset(None, None);
			sim.set_vertical_state(z0, 0.0);
			for _ in 0..4000
			{
				// 4 s at 1 kHz
				let d = pd.delta(
					(target - sim.altitude()) as f64,
					sim.vertical_velocity() as f64,
				) as f32;
				sim.step([hover + d; 4]);
			}
			assert!(
				(sim.altitude() - target).abs() < 0.02,
				"{name}: settled at z = {} m, wanted {target} m",
				sim.altitude()
			);
			assert!(
				sim.vertical_velocity().abs() < 0.05,
				"{name}: still moving at {} m/s after 4 s",
				sim.vertical_velocity()
			);
		}
	}

	/// STAGE 1 REWARD — λ_alt = 0 is bit-identical to the attitude-only reward,
	/// and a non-zero λ_alt penalises altitude error quadratically.
	#[test]
	fn stage1_reward_altitude_term()
	{
		for &(err, jerk, mono) in &[(0.05f32, 0.02f32, 1u32), (0.3, 0.0, 0), (0.0, 0.1, 3)]
		{
			let base = compute_reward(err, jerk, mono, 0.2, 0.1);
			let off = compute_reward_stage1(err, jerk, mono, 0.2, 0.1, 7.5, 0.0);
			assert_eq!(
				base.to_bits(),
				off.to_bits(),
				"lambda_alt=0 must be bit-identical to the attitude-only reward, \
				 whatever the altitude error"
			);
		}
		// ON: quadratic in altitude error, and zero altitude error costs nothing.
		let at_target = compute_reward_stage1(0.05, 0.0, 0, 0.0, 0.0, 0.0, 3.0);
		assert_eq!(
			at_target.to_bits(),
			compute_reward(0.05, 0.0, 0, 0.0, 0.0).to_bits()
		);
		let near = compute_reward_stage1(0.05, 0.0, 0, 0.0, 0.0, 0.1, 3.0);
		let far = compute_reward_stage1(0.05, 0.0, 0, 0.0, 0.0, 0.2, 3.0);
		assert!(
			far < near && near < at_target,
			"altitude error must reduce reward"
		);
		let (d_near, d_far) = (at_target - near, at_target - far);
		assert!(
			(d_far / d_near - 4.0).abs() < 1e-4,
			"doubling the altitude error must quadruple the penalty (quadratic), \
			 got ratio {:.4}",
			d_far / d_near
		);
		// Sign symmetry: below and above target cost the same.
		assert_eq!(
			compute_reward_stage1(0.05, 0.0, 0, 0.0, 0.0, -0.15, 3.0).to_bits(),
			compute_reward_stage1(0.05, 0.0, 0, 0.0, 0.0, 0.15, 3.0).to_bits()
		);
	}

	/// STAGE 1 TEACHER CASCADE — the collective rides on the attitude command
	/// without disturbing it, and drives the vehicle the right way.
	#[test]
	fn stage1_teacher_collective_rides_on_attitude()
	{
		let pd = crate::altitude_pd::AltitudePd::from_plant(0.0393, 9.81, 0.2, 2.0, 1.0, 0.25)
			.expect("cf21 plant must derive");
		let mut t = crate::optimal::Teacher::from_id(
			1,
			0.001,
			0.0707,
			0.2,
			0.0057,
			[1.66e-5, 1.66e-5, 2.93e-5],
			9.81,
		);
		let (q, gyro, target) = (
			[0.999f32, 0.02, -0.01, 0.0],
			[0.1f32, -0.05, 0.02],
			[0.0f32; 3],
		);
		let mut t2 = crate::optimal::Teacher::from_id(
			1,
			0.001,
			0.0707,
			0.2,
			0.0057,
			[1.66e-5, 1.66e-5, 2.93e-5],
			9.81,
		);
		let plain = t2.step_rs(q, gyro, target);
		// Sinking below target ⇒ every motor gains the SAME positive delta.
		let with_c = t.step_with_collective(q, gyro, target, &pd, 0.10, -0.2);
		let deltas: Vec<f64> = (0..4).map(|m| with_c[m] - plain[m]).collect();
		assert!(
			deltas[0] > 0.0,
			"sinking below target must add thrust, got {:?}",
			deltas
		);
		// CTRL-173 (ABI 114): the collective is added in f32 (the cascade student's and the
		// Metal twin's spelling) — exactly f32(base) + f32(d) per motor, so measured against the
		// f64 base it is uniform up to one f32 rounding of that base.
		let d = pd.delta(0.10, -0.2) as f32;
		for m in 0..4
		{
			assert_eq!(with_c[m].to_bits(), ((plain[m] as f32 + d).clamp(0.0, 1.0) as f64).to_bits(), "motor {m}: not f32(base) + f32(d)");
			assert!(
				(deltas[m] - deltas[0]).abs() < 1e-7,
				"the collective must be uniform across motors: {deltas:?}"
			);
		}
	}

	/// STAGE 1 FEATURES — the vertical channel appends EXACTLY the enabled
	/// features, in canonical order, and OFF is the pre-13/08 layout.
	#[test]
	fn vertical_features_count_and_order()
	{
		let mk = |cc: bool, ae: bool, vz: bool| {
			let (levels, bpf, window, obpn) = (4usize, 3usize, 2usize, 8usize);
			let nf = 9 + (cc as usize) + (ae as usize) + (vz as usize);
			let mut rng = SmallRng::seed_from_u64(4242);
			let thresholds: Vec<f32> = (0..nf * bpf).map(|_| rng.gen_range(-5.0f32..5.0)).collect();
			let out_conn: Vec<i64> = (0..4 * levels * obpn)
				.map(|_| rng.gen_range(0..(nf * bpf)) as i64)
				.collect();
			WnnController::new_core(
				4,
				levels,
				bpf,
				window,
				0,
				0,
				obpn,
				thresholds,
				Vec::new(),
				out_conn,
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
				0.001,
				false,
				1,
				ram_core::neuron_memory::BINARY,
				None,
				None,
				0.05,
				false,
				0.30,
				cc,
				ae,
				vz,
				false,
				false, // stage-2 horizontal channel OFF
				false, // arm D output_full_window OFF (legacy)
				1,     // frame_stride = 1 (legacy every-step window)
			)
			.expect("stage-1 controller must construct")
		};
		// OFF ⇒ the 9-feature anchor.
		let mut off = mk(false, false, false);
		assert_eq!(off.obs_params().0, 9);
		assert_eq!(off.vert_params(), (false, false, false));
		off.set_vertical_obs(0.7, 1.5, -0.3); // ignored while the flags are off
		let f_off = off.compute_features([0.0; 3], [0.0, 0.0, 9.81], [0.0; 3]);
		assert_eq!(
			f_off.len(),
			9,
			"vertical values leaked into a flags-off controller"
		);

		// ALL ON ⇒ 12 features, appended LAST in (collective, alt_err, vz) order.
		let mut on = mk(true, true, true);
		assert_eq!(on.obs_params().0, 12);
		assert_eq!(on.vert_params(), (true, true, true));
		on.set_vertical_obs(0.7, 1.5, -0.3);
		let f_on = on.compute_features([0.0; 3], [0.0, 0.0, 9.81], [0.0; 3]);
		assert_eq!(f_on.len(), 12);
		assert_eq!(
			f_on[..9],
			f_off[..9],
			"the base 9 features must be untouched"
		);
		assert_eq!(
			(f_on[9], f_on[10], f_on[11]),
			(0.7, 1.5, -0.3),
			"vertical features must be raw pass-through in canonical order"
		);

		// Individually selectable: only alt_err ⇒ 10 features, the alt_err value.
		let mut only_alt = mk(false, true, false);
		assert_eq!(only_alt.obs_params().0, 10);
		only_alt.set_vertical_obs(0.7, 1.5, -0.3);
		let f = only_alt.compute_features([0.0; 3], [0.0, 0.0, 9.81], [0.0; 3]);
		assert_eq!(f.len(), 10);
		assert_eq!(f[9], 1.5, "the wrong vertical channel was appended");
	}

	/// STAGE 1 TRANSLATION — quad-only: the N-rotor geometry path refuses to
	/// step while translation is enabled (ΣT assumes 4 upward rotors; silently
	/// wrong physics is the L2 lesson).
	#[test]
	fn translation_refuses_geometry()
	{
		let mut sim = AttitudeSim::new(0.001, 0.06, 5.0, 0.02, [3.2e-3, 3.2e-3, 5.5e-3], 9.81);
		sim.set_geometry_quad_plus(0.06, 5.0, 0.02);
		assert!(
			sim.set_translation_core(0.25).is_err(),
			"set_translation must refuse while a geometry is set"
		);
		sim.clear_geometry();
		sim.set_translation_core(0.25).unwrap();
		sim.set_geometry_quad_plus(0.06, 5.0, 0.02);
		assert!(
			sim.step_n_core(&[0.5, 0.5, 0.5, 0.5]).is_err(),
			"step_n must refuse a geometry while translation is enabled"
		);
	}

	fn sn0_controller(memory_mode: u8) -> WnnController
	{
		let (levels, bpf, window, obpn) = (4usize, 3usize, 2usize, 8usize);
		let num_motors = 4usize;
		let num_features = 9usize;
		let frame_bits = num_features * bpf;
		let mut rng = SmallRng::seed_from_u64(31337);
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|_| rng.gen_range(-5.0f32..5.0))
			.collect();
		let num_out = num_motors * levels;
		let out_in = frame_bits; // + 0 state bits
		let output_connections: Vec<i64> = (0..num_out * obpn)
			.map(|_| rng.gen_range(0..out_in) as i64)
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
			0.001,
			false,
			1,
			memory_mode,
			None,
			None,
			0.05,
			false,
			0.30, // dhat_b/ff: observer OFF (bit-identical anchor)
			false,
			false,
			false, // stage-1 vertical channel OFF
			false,
			false, // stage-2 horizontal channel OFF
			false, // arm D output_full_window OFF (legacy)
			1,     // frame_stride = 1 (legacy every-step window)
		)
		.expect("sn=0 controller must construct")
	}

	fn synth_traj(n: usize) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 4]>)
	{
		let mut rng = SmallRng::seed_from_u64(7);
		let mut g = Vec::with_capacity(n);
		let mut a = Vec::with_capacity(n);
		let mut t = Vec::with_capacity(n);
		let mut p = Vec::with_capacity(n);
		for _ in 0..n
		{
			g.push([
				rng.gen_range(-1.0f32..1.0),
				rng.gen_range(-1.0f32..1.0),
				rng.gen_range(-1.0f32..1.0),
			]);
			a.push([
				rng.gen_range(-2.0f32..2.0),
				rng.gen_range(-2.0f32..2.0),
				9.81,
			]);
			t.push([0.0, 0.0, 0.0]);
			p.push([
				rng.gen_range(0.2f32..0.8),
				rng.gen_range(0.2f32..0.8),
				rng.gen_range(0.2f32..0.8),
				rng.gen_range(0.2f32..0.8),
			]);
		}
		(g, a, t, p)
	}

	/// sn=0 constructs, steps (empty prev_state), and bptt_train_window takes the
	/// direct-write fast path: ZERO state writes, >0 output writes, state memory
	/// untouched. All controller modes.
	// ------------------------------------------------------------------------
	// STALE-ALTITUDE-FEATURES BUG (found 11/09/2026, fixed 12/09/2026).
	// The replay trainers rebuilt every step's frame with the controller's LAST
	// live vert_obs/horiz_obs, so all records of a round were written at the
	// vertical address of the last rollout step while deploy read per-step values.
	// These pins make the mechanism visible: a controller whose OUTPUT neurons
	// observe ONLY the vertical feature bits writes exactly one address per neuron
	// under a constant stream and several under a varying one.
	// ------------------------------------------------------------------------

	/// 12 features (9 base + collective, alt_err, vz), bpf 4, window 1, output
	/// connectivity restricted to the three vertical feature rows, thresholds on
	/// those rows a fixed ladder so the stream below spans several codes.
	fn vertical_only_output_controller() -> WnnController
	{
		let (levels, bpf, window, obpn) = (4usize, 4usize, 1usize, 8usize);
		let nf = 12usize;
		let mut rng = SmallRng::seed_from_u64(0x5A1E);
		let mut thresholds: Vec<f32> = (0..nf * bpf).map(|_| rng.gen_range(-5.0f32..5.0)).collect();
		for f in 9..12
		{
			for b in 0..bpf
			{
				thresholds[f * bpf + b] = -3.0 + 2.0 * b as f32; // ladder −3, −1, 1, 3
			}
		}
		let out_conn: Vec<i64> = (0..4 * levels * obpn)
			.map(|_| rng.gen_range((9 * bpf)..(nf * bpf)) as i64)
			.collect();
		WnnController::new_core(
			4, levels, bpf, window, 0, 0, obpn, thresholds, Vec::new(), out_conn,
			false, 0.15, 0.98, 1.0,
			false, false, false, false, false, false, false, false,
			0.99, 1.0, 0.001, false, 1,
			ram_core::neuron_memory::QUAD_WEIGHTED, None, None, 0.05, false, 0.30,
			true, true, true, false, false, false, 1,
		)
		.expect("vertical-only controller must construct")
	}

	/// 16 steps; alt_err walks −4..3.5 across the ladder, vz mirrors it, the
	/// collective is constant — five distinct vertical codes over the window.
	fn vertical_stream(n: usize) -> ReplayObs
	{
		let vert: Vec<[f32; 3]> = (0..n).map(|t| [0.7, -4.0 + 0.5 * t as f32, 4.0 - 0.5 * t as f32]).collect();
		ReplayObs { vert, horiz: vec![[0.0; 4]; n], pwm_dev: vec![], att_up: vec![], cascade: vec![], dhat: vec![], att_bias: vec![], yaw_heading: vec![], rate_err: vec![], ref_obs: vec![], sp_prev: vec![] }
	}

	fn constant_stream(n: usize, v: [f32; 3]) -> ReplayObs
	{
		ReplayObs { vert: vec![v; n], horiz: vec![[0.0; 4]; n], pwm_dev: vec![], att_up: vec![], cascade: vec![], dhat: vec![], att_bias: vec![], yaw_heading: vec![], rate_err: vec![], ref_obs: vec![], sp_prev: vec![] }
	}

	fn distinct_output_addresses_per_neuron(c: &WnnController) -> Vec<usize>
	{
		let (_state, out) = c.export_cells();
		let n = c.num_motors * c.levels_per_motor; // output NEURONS (one per motor level)
		let mut per: Vec<std::collections::BTreeSet<u64>> = vec![Default::default(); n];
		for (neuron, addr, _v) in out
		{
			per[neuron].insert(addr);
		}
		per.iter().map(|s| s.len()).collect()
	}

	fn vertical_code(c: &WnnController, v: [f32; 3]) -> Vec<bool>
	{
		let bpf = c.bits_per_feature;
		(0..3 * bpf)
			.map(|i| v[i / bpf] >= c.thresholds[9 * bpf + i])
			.collect()
	}

	#[test]
	fn replay_addresses_follow_the_recorded_vertical_obs()
	{
		let n = 16;
		let (g, a, t, p) = synth_traj(n);
		// Varying stream ⇒ the output addresses spread over the vertical codes.
		let mut c_var = vertical_only_output_controller();
		c_var.set_vertical_obs(9.0, 9.0, 9.0); // a stale live value the replay MUST ignore
		let stream = vertical_stream(n);
		let codes: std::collections::BTreeSet<Vec<bool>> =
			stream.vert.iter().map(|&v| vertical_code(&c_var, v)).collect();
		assert!(codes.len() >= 4, "the stream must span several vertical codes, got {}", codes.len());
		let (_sw, ow) = c_var.bptt_train_window(
			g.clone(), a.clone(), t.clone(), p.clone(), 4, true, false, None, 0.0, None, false, 0.0,
			None, None, Some(stream),
		);
		assert!(ow > 0, "the replay wrote nothing");
		let spread = distinct_output_addresses_per_neuron(&c_var);
		let max_spread = spread.iter().copied().max().unwrap_or(0);
		assert!(
			max_spread >= 2,
			"with a varying recorded stream the replay must write several vertical addresses \
			 per neuron; got at most {max_spread} — the replay is still addressing on a stale value"
		);
		assert!(
			max_spread <= codes.len(),
			"more addresses ({max_spread}) than vertical codes ({}) — the stream is not what was applied",
			codes.len()
		);

		// Constant stream (what the stale bug effectively replayed) ⇒ ONE address per neuron.
		let mut c_const = vertical_only_output_controller();
		let _ = c_const.bptt_train_window(
			g, a, t, p, 4, true, false, None, 0.0, None, false, 0.0, None, None,
			Some(constant_stream(n, [0.7, 0.0, 0.0])),
		);
		let spread_const = distinct_output_addresses_per_neuron(&c_const);
		assert!(
			spread_const.iter().all(|&k| k <= 1),
			"a constant stream must collapse every neuron onto one address; got {spread_const:?}"
		);
	}

	#[test]
	#[should_panic(expected = "stale-altitude-features")]
	fn replay_refuses_without_the_obs_stream_when_vertical_features_are_on()
	{
		let (g, a, t, p) = synth_traj(8);
		let mut c = vertical_only_output_controller();
		let _ = c.bptt_train_window(
			g, a, t, p, 4, true, false, None, 0.0, None, false, 0.0, None, None, None,
		);
	}

	#[test]
	fn split_record_frames_follow_the_recorded_vertical_obs()
	{
		let n = 16;
		let (g, a, t, p) = synth_traj(n);
		let mut c = vertical_only_output_controller();
		c.set_vertical_obs(9.0, 9.0, 9.0);
		let stream = vertical_stream(n);
		let bpf = c.bits_per_feature;
		let (out_ins, _pwms, _sf, _sl) = c.split_record_pub(
			vec![g.clone()], vec![a.clone()], vec![t.clone()], vec![p.clone()],
			Some(&[stream.clone()]),
		);
		assert_eq!(out_ins.len(), n, "one record per step at N=1");
		for (step, row) in out_ins.iter().enumerate()
		{
			let got: Vec<bool> = row[9 * bpf..12 * bpf].to_vec();
			let want = vertical_code(&c, stream.vert[step]);
			assert_eq!(got, want, "step {step}: the recorded frame's vertical bits must be THIS step's observation");
		}
		// And the pre-fix behaviour is gone: a constant stream gives identical vertical slices.
		let mut c2 = vertical_only_output_controller();
		let (rows2, ..) = c2.split_record_pub(
			vec![g], vec![a], vec![t], vec![p], Some(&[constant_stream(n, [0.7, 0.0, 0.0])]),
		);
		let first: Vec<bool> = rows2[0][9 * bpf..12 * bpf].to_vec();
		assert!(rows2.iter().all(|r| r[9 * bpf..12 * bpf] == first[..]));
	}

	#[test]
	fn sn0_trains_output_only_all_modes()
	{
		for mode in [
			ram_core::neuron_memory::QUAD_WEIGHTED,
			ram_core::neuron_memory::TERNARY,
			ram_core::neuron_memory::BINARY,
		]
		{
			let mut c = sn0_controller(mode);
			c.reset(0.0);
			let out = c.step([0.1, -0.2, 0.05], [0.3, -0.1, 9.8], [0.0, 0.0, 0.0]);
			assert_eq!(out.len(), 4, "mode {mode}: step must return 4 pwms");
			let (g, a, t, p) = synth_traj(32);
			let (sw, ow) = c.bptt_train_window(
				g, a, t, p, 4, true, false, None, 0.0, None, false, 0.0, None, None, None
			);
			assert_eq!(sw, 0, "mode {mode}: sn=0 must never write state cells");
			assert!(ow > 0, "mode {mode}: sn=0 must direct-write output cells");
			let (state_cells, output_cells) = c.export_cells();
			assert!(
				state_cells.is_empty(),
				"mode {mode}: state memory must stay empty"
			);
			assert!(
				!output_cells.is_empty(),
				"mode {mode}: output memory must hold writes"
			);
		}
	}

	/// split_train_loop is a guaranteed no-op at sn=0 (zeroed stats), so
	/// WNN_STATE_SPLIT=1 recipes stay valid (dagger falls back to non-split).
	#[test]
	fn sn0_split_train_loop_noop()
	{
		let mut c = sn0_controller(ram_core::neuron_memory::BINARY);
		let (g, a, t, p) = synth_traj(64);
		let (r, cf, planted, per_round, saturation, wishes) = c.split_train_loop(
			vec![g],
			vec![a],
			vec![t],
			vec![p],
			0.1,
			0.999,
			0.9,
			5,
			1,
			32,
			true,
			vec![0.0],
			vec![ReplayObs::default()],
		);
		assert_eq!((r, cf, planted, saturation), (0, 0, 0, 0));
		assert!(per_round.is_empty() && wishes.is_empty());
	}

	/// Sorted output cells — order-independent comparison for the L4 tests.
	fn out_cells_sorted(c: &WnnController) -> Vec<(usize, u64, u8)>
	{
		let (_s, mut o) = c.export_cells();
		o.sort_unstable();
		o
	}

	/// L4 parity gate: att_errs supplied with flags OFF, or a flag ON without
	/// att_errs (guard path), must be BIT-IDENTICAL to the legacy walk.
	#[test]
	fn sn0_l4_flags_off_bit_identical()
	{
		let (g, a, t, p) = synth_traj(32);
		let ae: Vec<f32> = (0..32).map(|i| 0.01 + i as f32 * 0.01).collect();
		let mut c1 = sn0_controller(ram_core::neuron_memory::BINARY);
		c1.bptt_train_window(
			g.clone(),
			a.clone(),
			t.clone(),
			p.clone(),
			4,
			true,
			false,
			None,
			0.0,
			None,
			false,
			0.0,
			None, None, None
		);
		let mut c2 = sn0_controller(ram_core::neuron_memory::BINARY);
		c2.bptt_train_window(
			g.clone(),
			a.clone(),
			t.clone(),
			p.clone(),
			4,
			true,
			false,
			None,
			0.0,
			Some(ae.clone()),
			false,
			0.0,
			None, None, None
		);
		let mut c3 = sn0_controller(ram_core::neuron_memory::BINARY);
		c3.bptt_train_window(g, a, t, p, 4, true, false, None, 0.0, None, true, 1.0, None, None, None);
		assert_eq!(
			out_cells_sorted(&c1),
			out_cells_sorted(&c2),
			"att_errs with flags off must not change a single cell"
		);
		assert_eq!(
			out_cells_sorted(&c1),
			out_cells_sorted(&c3),
			"flags without att_errs must fall back to the legacy walk"
		);
	}

	/// L4 arm B: a floor above every record's |err| skips ALL output commits; a
	/// floor below every record's |err| is bit-identical to legacy (rev order
	/// preserved among survivors).
	#[test]
	fn sn0_l4_err_floor_gates_writes()
	{
		let (g, a, t, p) = synth_traj(32);
		let ae_low = vec![0.001f32; 32]; // ~0.057 deg — under any real floor
		let ae_high = vec![0.1f32; 32]; // ~5.7 deg — over a 1-deg floor
		let mut c_cut = sn0_controller(ram_core::neuron_memory::BINARY);
		let (_sw, ow) = c_cut.bptt_train_window(
			g.clone(),
			a.clone(),
			t.clone(),
			p.clone(),
			4,
			true,
			false,
			None,
			0.0,
			Some(ae_low),
			false,
			1.0,
			None, None, None
		);
		assert_eq!(ow, 0, "all records under the floor: zero output writes");
		assert!(
			out_cells_sorted(&c_cut).is_empty(),
			"no cells may be written"
		);
		let mut c_pass = sn0_controller(ram_core::neuron_memory::BINARY);
		c_pass.bptt_train_window(
			g.clone(),
			a.clone(),
			t.clone(),
			p.clone(),
			4,
			true,
			false,
			None,
			0.0,
			Some(ae_high),
			false,
			1.0,
			None, None, None
		);
		let mut c_legacy = sn0_controller(ram_core::neuron_memory::BINARY);
		c_legacy.bptt_train_window(
			g, a, t, p, 4, true, false, None, 0.0, None, false, 0.0, None, None, None
		);
		assert_eq!(
			out_cells_sorted(&c_pass),
			out_cells_sorted(&c_legacy),
			"floor below every record must be bit-identical to legacy"
		);
	}

	/// L4 arm A mechanism: identical sensor frames make records collide on the
	/// SAME output addresses; the record whose |err| is highest must own the
	/// contested cells (write last), flipping the winner vs the legacy walk
	/// (where the EARLIEST record writes last). Behavioral check: after
	/// training, the controller's response to that frame must track the
	/// high-err record's teacher PWM under priority, the earliest record's
	/// under legacy.
	#[test]
	fn sn0_l4_priority_highest_err_owns_contested_cells()
	{
		let n = 3usize;
		let s_g = [0.1f32, -0.2, 0.05];
		let s_a = [0.3f32, -0.1, 9.8];
		let g = vec![s_g; n];
		let a = vec![s_a; n];
		let t = vec![[0.0f32; 3]; n];
		// Earliest record teaches LOW pwm, latest teaches HIGH; latest has the
		// largest |err| so priority hands it the contested cells.
		let p = vec![[0.2f32; 4], [0.2f32; 4], [0.8f32; 4]];
		let ae = vec![0.01f32, 0.01, 1.0];
		let probe = |c: &mut WnnController| -> f32 {
			c.reset(0.0);
			let mut last = vec![0.5f32; 4];
			for _ in 0..n
			{
				last = c.step(s_g, s_a, [0.0, 0.0, 0.0]);
			}
			last.iter().sum::<f32>() / 4.0
		};
		let mut c_prio = sn0_controller(ram_core::neuron_memory::BINARY);
		c_prio.bptt_train_window(
			g.clone(),
			a.clone(),
			t.clone(),
			p.clone(),
			4,
			true,
			false,
			None,
			0.0,
			Some(ae),
			true,
			0.0,
			None, None, None
		);
		let mut c_legacy = sn0_controller(ram_core::neuron_memory::BINARY);
		c_legacy.bptt_train_window(
			g, a, t, p, 4, true, false, None, 0.0, None, false, 0.0, None, None, None
		);
		let (r_prio, r_legacy) = (probe(&mut c_prio), probe(&mut c_legacy));
		assert!(
			r_prio > r_legacy,
			"priority response {r_prio} must exceed legacy {r_legacy}: the \
			 high-err record (pwm 0.8) owns the cells under priority, the \
			 earliest (pwm 0.2) under legacy"
		);
	}

	/// Guard sanity for sn>0: the fast-path bound is num_motors (solve runs) and
	/// training still writes BOTH layers — behavior-neutral for the two-layer path.
	#[test]
	fn sn_positive_still_trains_both_layers()
	{
		let (levels, bpf, window, n_state, sbpn, obpn) =
			(4usize, 3usize, 2usize, 8usize, 8usize, 8usize);
		let num_features = 9usize;
		let frame_bits = num_features * bpf;
		let mut rng = SmallRng::seed_from_u64(99);
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|_| rng.gen_range(-5.0f32..5.0))
			.collect();
		let state_in = window * frame_bits + n_state;
		let state_connections: Vec<i64> = (0..n_state * sbpn)
			.map(|_| rng.gen_range(0..state_in) as i64)
			.collect();
		let num_out = 4 * levels;
		let out_in = frame_bits + n_state;
		let output_connections: Vec<i64> = (0..num_out * obpn)
			.map(|_| rng.gen_range(0..out_in) as i64)
			.collect();
		let mut c = WnnController::new_core(
			4,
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
			0.001,
			false,
			1,
			ram_core::neuron_memory::QUAD_WEIGHTED,
			None,
			None,
			0.05,
			false,
			0.30, // dhat_b/ff: observer OFF (bit-identical anchor)
			false,
			false,
			false, // stage-1 vertical channel OFF
			false,
			false, // stage-2 horizontal channel OFF
			false, // arm D output_full_window OFF (legacy)
			1,     // frame_stride = 1 (legacy every-step window)
		)
		.expect("sn=8 controller");
		let (g, a, t, p) = synth_traj(32);
		let (_sw, ow) = c.bptt_train_window(
			g, a, t, p, 4, true, false, None, 0.0, None, false, 0.0, None, None, None
		);
		assert!(ow > 0, "sn=8 output writes must still happen");
	}
}

#[cfg(test)]
mod gamma_alphabet_tests
{
	//! Non-uniform delta alphabet (09/08/2026): |t|^gamma shaping of the decode →
	//! delta map. The point is to concentrate the QUANTIZED alphabet near zero (the
	//! hold window) without raising `levels` — the alphabet probe showed uniform
	//! refinement to L64 costs 3x cells for a gain that did not survive its bar.
	use super::*;

	/// The reachable alphabet at `levels`: the decode arrives in steps of 2/levels
	/// about neutral, so these are the deltas the controller can actually emit.
	fn alphabet(levels: usize, gamma: f32) -> Vec<f32>
	{
		let n = 0.5f32;
		(0..=levels)
			.map(|i| {
				let decoded = i as f32 / levels as f32;
				decoded_to_delta(decoded, 0.1, n, gamma)
			})
			.collect()
	}

	fn finest_nonzero_step(a: &[f32]) -> f32
	{
		a.windows(2)
			.map(|w| (w[1] - w[0]).abs())
			.filter(|d| *d > 0.0)
			.fold(f32::INFINITY, f32::min)
	}

	#[test]
	fn gamma_one_is_bit_identical_to_the_linear_map()
	{
		// The default must not perturb a single flown result.
		let n = 0.5f32;
		for i in 0..=1000
		{
			let d = i as f32 / 1000.0;
			let linear = if d >= n
			{
				(d - n) / (1.0 - n) * 0.1
			}
			else
			{
				(d - n) / n * 0.1
			};
			assert_eq!(decoded_to_delta(d, 0.1, n, 1.0), linear, "decoded={d}");
		}
	}

	#[test]
	fn gamma_preserves_range_and_neutral()
	{
		for g in [1.0f32, 1.5, 2.0, 3.0]
		{
			let a = alphabet(16, g);
			assert!(
				(a[0] + 0.1).abs() < 1e-6,
				"gamma {g}: min must stay -delta_max"
			);
			assert!(
				(a[a.len() - 1] - 0.1).abs() < 1e-6,
				"gamma {g}: max must stay +delta_max"
			);
			assert!(
				a[8].abs() < 1e-6,
				"gamma {g}: neutral must still decode to delta 0"
			);
		}
	}

	#[test]
	fn gamma_concentrates_resolution_near_zero()
	{
		// THE CLAIM: same level count, same footprint, finer smallest correction.
		let lin = finest_nonzero_step(&alphabet(16, 1.0));
		let g2 = finest_nonzero_step(&alphabet(16, 2.0));
		assert!(
			g2 < lin / 4.0,
			"gamma=2 must be >4x finer near zero: linear {lin:.6} vs gamma {g2:.6}"
		);
		// ...and it must NOT be bought by raising the neuron count: L64 linear is the
		// alternative that costs 3x cells; gamma=2 at 16 levels should rival it.
		let l64 = finest_nonzero_step(&alphabet(64, 1.0));
		assert!(
			g2 < l64,
			"gamma=2 @16 levels {g2:.6} should beat linear @64 {l64:.6}"
		);
	}

	#[test]
	fn gamma_stays_monotone()
	{
		// A non-monotone alphabet would make "more decode = more correction" false
		// and break the antagonist decode's meaning.
		for g in [1.0f32, 1.5, 2.0, 3.0]
		{
			let a = alphabet(32, g);
			for w in a.windows(2)
			{
				assert!(w[1] >= w[0], "gamma {g}: alphabet must be non-decreasing");
			}
		}
	}

	#[test]
	fn delta_to_decoded_inverts_decoded_to_delta()
	{
		// DAgger encodes labels with the inverse; if it does not invert, the student
		// is taught a delta it can never emit.
		let n = 0.5f32;
		for g in [1.0f32, 1.5, 2.0, 3.0]
		{
			for i in 0..=200
			{
				let delta = -0.1 + 0.2 * (i as f32 / 200.0);
				let decoded = delta_to_decoded(delta, 0.1, n, g);
				let back = decoded_to_delta(decoded, 0.1, n, g);
				assert!(
					(back - delta).abs() < 2e-5,
					"gamma {g}: delta {delta} -> decoded {decoded} -> {back}"
				);
			}
		}
	}
}

#[cfg(test)]
mod dhat_feedforward_tests
{
	//! Output-side disturbance observer (10/08/2026). mpcof posts 0.00±0.00 steady
	//! because it computes u_cmd = u_policy − clamp(d̂/b) in f64 DOWNSTREAM of the
	//! policy. L1 handed the same d̂ to the student as an INPUT and lost 4/4 — a
	//! quantized LUT cannot learn to subtract a continuous bias. These tests pin the
	//! downstream trim: that it cancels in the right direction, respects its clamp,
	//! and is a strict no-op when disabled.
	use super::*;

	#[test]
	fn mixer_is_the_inverse_the_observer_assumes()
	{
		// The observer reads u_roll=(m3−m1)/2, u_pitch=(m2−m0)/2,
		// u_yaw=((m0+m2)−(m1+m3))/4. The feedforward MUST use the matching forward
		// map or the trim lands on the wrong axes — silently, since every axis still
		// gets *a* correction.
		let (r, p, y) = (0.3f32, -0.2, 0.05);
		let m = mix_torque_offsets(r, p, y);
		assert!(((m[3] - m[1]) * 0.5 - r).abs() < 1e-6, "roll: {m:?}");
		assert!(((m[2] - m[0]) * 0.5 - p).abs() < 1e-6, "pitch: {m:?}");
		assert!(
			(((m[0] + m[2]) - (m[1] + m[3])) * 0.25 - y).abs() < 1e-6,
			"yaw: {m:?}"
		);
	}

	#[test]
	fn offsets_are_thrust_neutral()
	{
		// A pure torque trim must not change total thrust, or the DOB would fight
		// altitude on a vehicle that has an altitude loop.
		let m = mix_torque_offsets(0.3, -0.2, 0.05);
		assert!(
			(m.iter().sum::<f32>()).abs() < 1e-6,
			"sum {:?}",
			m.iter().sum::<f32>()
		);
	}

	#[test]
	fn cancellation_opposes_the_estimated_disturbance()
	{
		// d̂>0 on roll means the plant is being pushed +roll, so the trim must push
		// −roll: m3 (left) DOWN and m1 (right) UP relative to the policy.
		let off = mix_torque_offsets(0.1, 0.0, 0.0);
		let policy = [0.5f32; 4];
		let trimmed: Vec<f32> = (0..4).map(|m| policy[m] - off[m]).collect();
		assert!(trimmed[3] < policy[3], "m3 must drop: {trimmed:?}");
		assert!(trimmed[1] > policy[1], "m1 must rise: {trimmed:?}");
		assert!(
			(trimmed[0] - policy[0]).abs() < 1e-6,
			"pitch axis untouched"
		);
	}

	#[test]
	fn clamp_bounds_the_trim()
	{
		// b can be small; d̂/b must not be able to saturate the actuator in one step.
		// Mirrors the teacher's ff_clamp (optimal.rs::step_rs).
		let (dhat, b, clamp) = (1.0f32, 0.01f32, 0.30f32);
		let raw = dhat / b; // 100.0 — would peg every motor
		let ff = raw.clamp(-clamp, clamp);
		assert_eq!(ff, clamp);
		let off = mix_torque_offsets(ff, 0.0, 0.0);
		assert!(
			off.iter().all(|o| o.abs() <= clamp + 1e-6),
			"offsets {off:?}"
		);
	}

	#[test]
	fn zero_estimate_is_a_no_op()
	{
		// Before the observer has converged (and whenever the disturbance is zero)
		// the trim must vanish exactly, so DOB-on cannot perturb a clean plant.
		let off = mix_torque_offsets(0.0, 0.0, 0.0);
		assert_eq!(off, [0.0, 0.0, 0.0, 0.0]);
	}
}

#[cfg(test)]
mod label_semantics_tests
{
	//! PINS for the two DAgger label facts established 08/09/2026.
	//!
	//! 1. The LIVE trainer (bptt_train_window) hands the teacher's ABSOLUTE pwm
	//!    to the output layer and the antagonist grid FLOORS it: below one grid
	//!    step from neutral the label is "do nothing". `delta_label_scale`
	//!    widens the deviation before flooring; paired with delta_max/s it keeps
	//!    the loop gain G = 2·delta_max/(1−leak) and shrinks the dead zone s×.
	//! 2. The per-step trainers' delta label must be measured from the BLED
	//!    accumulator (what step() adds the delta to), not from pwm_prev — the
	//!    24/05/2026 leak landed without updating them.
	use super::*;
	use rand::rngs::SmallRng;
	use rand::{Rng, SeedableRng};

	const OBS_G: [f32; 3] = [0.0, 0.0, 0.0];
	const OBS_A: [f32; 3] = [0.0, 0.0, 9.81];
	const TGT: [f32; 3] = [0.0, 0.0, 0.0];

	/// sn=0 BINARY delta controller, window 1 (so a constant observation reads
	/// the same addresses on every step), with the three knobs under test.
	fn fixture(leak: f32, dmax: f32, scale: f32) -> WnnController
	{
		let (levels, bpf, obpn) = (16usize, 3usize, 8usize);
		let mut rng = SmallRng::seed_from_u64(0x1ABE1);
		let frame_bits = 9 * bpf;
		let thresholds: Vec<f32> = (0..frame_bits).map(|_| rng.gen_range(-5.0f32..5.0)).collect();
		let out_conn: Vec<i64> = (0..4 * levels * obpn)
			.map(|_| rng.gen_range(0..frame_bits) as i64)
			.collect();
		let mut c = WnnController::new_core(
			4, levels, bpf, 1, 0, 0, obpn, thresholds, Vec::new(), out_conn,
			true, dmax, leak, 1.0,
			false, false, false, false, false, false, false, false,
			0.99, 1.0, 0.001, false, 1,
			ram_core::neuron_memory::BINARY, None, None, 0.05, false, 0.30,
			false, false, false, false, false, false, 1,
		)
		.expect("label fixture must construct");
		c.set_delta_label_scale_core(scale).expect("positive scale");
		c
	}

	/// Live-path training on a constant teacher target, then an open-loop
	/// flight from the anchor: (first-step increment, value after 300 steps).
	fn train_constant_and_fly(c: &mut WnnController, p: f32) -> (f32, f32)
	{
		let n = 20;
		let (_s, o) = c.bptt_train_window(
			vec![OBS_G; n], vec![OBS_A; n], vec![TGT; n], vec![[p; 4]; n],
			4, true, false, None, 0.0, None, false, 0.0, None, None, None
		);
		assert!(o > 0 || (p - 0.5).abs() < 1.0 / 16.0, "training on p={p} wrote nothing");
		c.reset(0.0);
		let first = c.step(OBS_G, OBS_A, TGT)[0] - 0.5;
		let mut last = 0.0;
		for _ in 0..299
		{
			last = c.step(OBS_G, OBS_A, TGT)[0];
		}
		(first, last)
	}

	#[test]
	fn live_label_is_absolute_pwm_floored_to_the_grid()
	{
		// The fact this whole module exists to pin: a teacher command 1/64
		// above neutral is INVISIBLE to the legacy label, and one exactly 1/16
		// above it is integrated to 0.5 + 0.0125·20 = 0.75, not imitated at 0.5625.
		let mut c = fixture(0.95, 0.1, 1.0);
		let (d, _) = train_constant_and_fly(&mut c, 0.5 + 1.0 / 64.0);
		assert_eq!(d, 0.0, "1/64 above neutral must fall in the legacy dead zone");
		let mut c = fixture(0.95, 0.1, 1.0);
		let (d, settle) = train_constant_and_fly(&mut c, 0.5625);
		assert!((d - 0.0125).abs() < 1e-5, "one grid step must emit one alphabet step, got {d}");
		assert!((settle - 0.75).abs() < 1e-3, "integrated, not imitated: expected 0.75, got {settle}");
	}

	#[test]
	fn label_scale_shrinks_the_dead_zone_and_keeps_the_loop_gain()
	{
		// s=4 with delta_max/4: the 1/64 command now fires one level (dead zone
		// 4x narrower) and lands where s=1 lands for a 1/16 command — same G.
		let mut b = fixture(0.95, 0.025, 4.0);
		let (d, settle) = train_constant_and_fly(&mut b, 0.5 + 1.0 / 64.0);
		assert!((d - 0.003125).abs() < 1e-5, "s=4 must resolve 1/64: got {d}");
		assert!((settle - 0.5625).abs() < 1e-3, "s=4, dmax/4: 1/64 → 0.5 + 0.003125·20, got {settle}");
		let mut b = fixture(0.95, 0.025, 4.0);
		let (d4, s4) = train_constant_and_fly(&mut b, 0.5625);
		let mut a = fixture(0.95, 0.1, 1.0);
		let (d1, s1) = train_constant_and_fly(&mut a, 0.5625);
		assert!((d4 - d1).abs() < 1e-5, "loop gain must be invariant: s=4 {d4} vs s=1 {d1}");
		assert!((s4 - s1).abs() < 1e-3, "same settle point under the same G: {s4} vs {s1}");
	}

	#[test]
	fn label_scale_one_is_bit_identical_and_rejects_nonsense()
	{
		let c = fixture(0.95, 0.1, 1.0);
		for p in [0.0f32, 0.3, 0.5, 0.7, 1.0, 1.4, -0.2]
		{
			assert_eq!(c.output_decode_target(0, p), p.clamp(0.0, 1.0));
		}
		let mut c = fixture(0.95, 0.1, 1.0);
		assert!(c.set_delta_label_scale_core(0.0).is_err());
		assert!(c.set_delta_label_scale_core(f32::NAN).is_err());
		assert!(c.set_delta_label_scale_core(-2.0).is_err());
	}

	#[test]
	fn delta_label_mode_labels_against_the_recorded_baseline()
	{
		// Live path, true-delta mode: baseline 0.68 recorded, target 0.65 ⇒
		// label −0.03 ⇒ two floored alphabet steps ⇒ lands at 0.655 from a
		// parked 0.7 (bled to 0.68). The legacy absolute label would have read
		// 0.65 as "one level above neutral" and integrated it upward instead.
		let mut c = fixture(0.9, 0.1, 1.0);
		c.set_dagger_label_delta(true);
		let n = 20;
		let (_s, o) = c.bptt_train_window(
			vec![OBS_G; n], vec![OBS_A; n], vec![TGT; n], vec![[0.65; 4]; n],
			4, true, false, None, 0.0, None, false, 0.0, None, Some(vec![[0.68; 4]; n]), None
		);
		assert!(o > 0);
		c.reset(0.0);
		c.set_pwm(vec![0.7; 4]);
		let reached = c.step(OBS_G, OBS_A, TGT)[0];
		assert!((reached - 0.655).abs() < 1e-4, "true-delta label must land at 0.655, got {reached}");
	}

	#[test]
	#[should_panic(expected = "label_base is missing")]
	fn delta_label_mode_refuses_a_missing_baseline()
	{
		let mut c = fixture(0.9, 0.1, 1.0);
		c.set_dagger_label_delta(true);
		let n = 4;
		let _ = c.bptt_train_window(
			vec![OBS_G; n], vec![OBS_A; n], vec![TGT; n], vec![[0.65; 4]; n],
			4, true, false, None, 0.0, None, false, 0.0, None, None, None
		);
	}

	#[test]
	fn per_step_delta_label_measures_from_the_bled_accumulator()
	{
		// leak 0.9, accumulator parked at 0.7 above a 0.5 anchor: step() bleeds it
		// to 0.68 before adding the delta, so reaching a 0.655 target needs
		// −0.025 (two alphabet steps), NOT −0.045 (three) as target − pwm_prev said.
		let mut c = fixture(0.9, 0.1, 1.0);
		c.reset(0.0);
		c.set_pwm(vec![0.7; 4]);
		let bled = c.step(OBS_G, OBS_A, TGT)[0];
		assert!((bled - 0.68).abs() < 1e-5, "untrained step must only bleed: {bled}");
		// Target 0.65 sits OFF the alphabet grid on purpose: from the bled 0.68
		// the label is −0.03, which floors to two steps (−0.025) and lands at
		// 0.655. Under the old target − pwm_prev rule the label would be −0.05
		// (four steps) and land at 0.63 — a whole 0.025 pwm short of the target.
		let writes = c.train_output_step([0.65; 4]);
		assert!(writes > 0);
		c.set_pwm(vec![0.7; 4]);
		let reached = c.step(OBS_G, OBS_A, TGT)[0];
		assert!(
			(reached - 0.655).abs() < 1e-4,
			"a perfect emit of the label must land within one floored alphabet step \
			 of the target, measured from the BLED accumulator: got {reached} \
			 (the old target − pwm_prev rule lands at 0.63)"
		);
	}
}

/// CTRL-110 Step 2: the first half of a controller cycle — a hold step's PWM (the cycle is
/// done), or a decision step's feature vector (step_decide finishes it).
pub(crate) enum StepBegin
{
	Hold(Vec<f32>),
	Decide(Vec<f32>),
}

impl WnnController
{
	/// The first half of step(): build this physical step's features (and the MLP head's
	/// extras), then either fly the held decision (action-repeat hold) or hand back the
	/// features for the decision. Call EXACTLY once per physical step, as step().
	pub(crate) fn step_begin(&mut self, gyro: [f32; 3], accel: [f32; 3], target_attitude: [f32; 3]) -> StepBegin
	{
		// 1. Build the observation feature vector (9 base + enabled H2 extras) and
		//    thermometer-encode it. compute_features runs EVERY physical step
		//    (integ[]/yaw_heading are physical-time accumulators) — even on
		//    action-repeat hold steps.
		let feats = self.compute_features(gyro, accel, target_attitude);
		// CTRL-110: the MLP head's non-feature observation for THIS step (no-op otherwise).
		self.mlp_obs_step();
		// Action-repeat hold: between decision steps return the held PWM. No
		// frame-encode, no ring push, no forward, no decode; prev_state and the
		// last_* caches stay the DECISION step's (intentional). Guarded behind
		// >1 so the N=1 hot path is untouched (step_counter stays 0).
		if self.action_repeat > 1
		{
			let hold = self.step_counter % self.action_repeat != 0;
			self.step_counter += 1;
			if hold
			{
				// Physical step still advances the coin counter even on hold steps
				// (mirrors the GPU's `t`-indexed decode), so decision steps land on
				// the same coin index CPU↔GPU regardless of the repeat cadence.
				self.decode_step = self.decode_step.wrapping_add(1);
				// CTBR: the HELD setpoint, flown through the inner rate loop on THIS
				// tick's gyro — the rate loop is not held, only the outer decision.
				if let Some(c) = self.ctbr.as_mut()
				{
					let pwm = c.fly(gyro).to_vec();
					self.pwm_applied.clone_from(&pwm);
					return StepBegin::Hold(pwm);
				}
				return StepBegin::Hold(self.last_pwm.clone());
			}
		}
		StepBegin::Decide(feats)
	}

	/// The second half of step() at a decision step: frame, ring, state / output layers (or the
	/// MLP head, or a PPO action override), decode, inner loop. `feats` = step_begin's.
	pub(crate) fn step_decide(&mut self, gyro: [f32; 3], feats: Vec<f32>) -> Vec<f32>
	{
		let bpf = self.bits_per_feature;
		let mut frame = vec![false; self.num_features * bpf];
		for f in 0..self.num_features
		{
			let v = feats[f];
			let row_start = f * bpf;
			for b in 0..bpf
			{
				let t = self.thresholds[row_start + b];
				frame[row_start + b] = v >= t;
			}
		}

		// 2. Push into the K-step ring buffer, honouring the frame stride. The
		//    newest slot ALWAYS carries the current frame (sample-and-hold); the
		//    ring only SHIFTS on a stride tick, so older slots step back in time
		//    by `stride` pushes each. stride=1 ⇒ shift every push = legacy.
		let shift = self.input_history.is_empty()
			|| self.frame_stride <= 1
			|| self.frame_pushes % (self.frame_stride as u64) == 0;
		self.frame_pushes = self.frame_pushes.wrapping_add(1);
		if shift
		{
			if self.input_history.len() == self.input_window_k
			{
				self.input_history.pop_front();
			}
			self.input_history.push_back(frame);
		}
		else if let Some(newest) = self.input_history.back_mut()
		{
			*newest = frame;
		}

		// 3. Assemble the full state-layer input: K frames (pad front with zeros
		//    if we don't have K yet) then 2 bits per recurrent-state neuron.
		let frame_bits = self.num_features * bpf;
		let sensor_total = self.input_window_k * frame_bits;
		let state_bits_in = self.state_neurons; // 1 bit (QSR MSB) per state neuron (was 2·)
		let total_input_bits = sensor_total + state_bits_in;
		let mut input_bits = vec![false; total_input_bits];

		// Frames: oldest first. If history has fewer than K, the missing oldest
		// slots stay zero (paddding with no past observation).
		let pad = self.input_window_k - self.input_history.len();
		for (i, frame) in self.input_history.iter().enumerate()
		{
			let slot = (pad + i) * frame_bits;
			input_bits[slot..slot + frame_bits].copy_from_slice(frame);
		}

		// Recurrent state = 1 bit/neuron = the QSR MSB ((v>>1)&1 = the SIDE,
		// fired/not). The LSB was training-confidence, semantically wrong to feed
		// back into the address (08/06/2026).
		for (n, &v) in self.prev_state.iter().enumerate()
		{
			input_bits[sensor_total + n] = CellMode::of(self.memory_mode).fire_bit(v);
		}

		// Cache the state-layer input AS-OF this step so train_state_step
		// can compute the same addresses step() read from.
		self.last_state_layer_input = input_bits.clone();

		// 4. State-layer forward: compute address per neuron, read its cell.
		let mut new_state = vec![0u8; self.state_neurons];
		for n in 0..self.state_neurons
		{
			let conn_start = n * self.state_bits_per_neuron;
			let conn_end = conn_start + self.state_bits_per_neuron;
			let address = compute_address_sparse(
				&input_bits,
				&self.state_connections[conn_start..conn_end],
				self.state_bits_per_neuron,
			);
			new_state[n] = self.state_memory.read_cell(n, address);
		}

		// 5. Output-layer (Mealy) input: [current sensor frame | new_state].
		//    The output neurons are FULLY connected to the state (every state
		//    bit) so each motor bank knows the GLOBAL state, plus they sample
		//    some current-input bits (Mealy: react to the current observation,
		//    not only the state). State bits occupy the high indices.
		// ARM D vs legacy layout lives in build_output_input() — one definition,
		// shared with the three trainers (bptt / split_record / split_retrain).
		let cur_frame: &[bool] = self.input_history.back().map_or(&[], |f| f.as_slice());
		let output_input = self.build_output_input(&input_bits, cur_frame, &new_state);
		// Cache for edra_train_step (it solves the state bits; frame is immutable).
		self.last_output_layer_input = output_input.clone();

		// 6. Output-layer forward — or, CTRL-84, the MLP head on the same step's features
		//    (the lookup is skipped: an MLP controller has no output cells).
		let num_out = if let Some(h) = self.mlp.as_ref()
		{
			// CTRL-110 Step 2: a PPO env flies its sampled action at this decision instead.
			if let Some(a) = self.mlp_action_override.take()
			{
				self.mlp_out.copy_from_slice(&a);
			}
			else if h.obs().is_features_only()
			{
				h.forward(&feats, &mut self.mlp_out);
			}
			else
			{
				h.obs().assemble_into(&feats, &self.mlp_extra, self.num_motors, &mut self.mlp_in);
				h.forward(&self.mlp_in, &mut self.mlp_out);
			}
			0
		}
		else
		{
			self.num_motors * self.levels_per_motor
		};
		for n in 0..num_out
		{
			let conn_start = n * self.output_bits_per_neuron;
			let conn_end = conn_start + self.output_bits_per_neuron;
			let address = compute_address_sparse(
				&output_input,
				&self.output_connections[conn_start..conn_end],
				self.output_bits_per_neuron,
			);
			self.last_output_cells[n] = self.output_memory.read_cell(n, address);
		}

		// 7. Strategy-5 decode → motor PWMs. delta-control applies the accumulator;
		//    decouple_outputs (H3) decodes 4 CONTROLS then mixes to motors. See
		//    decode_outputs() — the single source of truth (mirrored by the shader).
		// ABI 38 CTBR: decode the setpoint, hold it, fly it through the inner rate
		// loop (decode_ctbr / ctbr.rs). The motor path is the decode_outputs branch.
		let mut pwm = if self.ctbr.is_some()
		{
			let sp = self.decode_ctbr();
			let c = self.ctbr.as_mut().expect("checked");
			c.hold(sp);
			#[cfg(test)]
			if let Some(x) = self.ctbr_inject.take()
			{
				c.hold_exact(x);
			}
			c.fly(gyro).to_vec()
		}
		else
		{
			self.decode_outputs()
		};
		// OUTPUT-SIDE DOB: subtract the observer's feedforward from the POLICY's
		// motors, exactly as optimal.rs::step_rs does for mpcof
		// (u_cmd = u − clamp(d̂/b)), then re-mix through the same '+' convention the
		// observer inverts. Applied AFTER decode_outputs so `self.pwm` — the delta
		// accumulator the student learns against — stays the pure policy state; the
		// cancellation is a downstream trim, not something the LUT must re-learn
		// every step (that distinction is the whole point of L1's refutation).
		self.apply_dhat_feedforward(&mut pwm);

		// 8. Update recurrent state for next step.
		self.prev_state = new_state;

		// Action-repeat: remember this decision's PWM for the upcoming hold
		// steps (clone gated behind >1 to keep the N=1 hot path unchanged).
		if self.action_repeat > 1
		{
			self.last_pwm.clone_from(&pwm);
		}

		// Advance the physical-step coin counter for the NEXT step (decode_outputs
		// above consumed the CURRENT decode_step). One tick per physical step keeps
		// decode_step == the rollout's physical index t (matched by the GPU twin).
		self.decode_step = self.decode_step.wrapping_add(1);
		// DOB Fix A default: what we return is what flies, unless the loop owner
		// modifies it — in which case they MUST observe_applied() the real value
		// (rollout_and_label_rs does). Hold steps return last_pwm, which equals
		// the value stored here at the decision step, so no store there.
		self.pwm_applied.clone_from(&pwm);
		pwm
	}
}
