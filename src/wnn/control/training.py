"""Episode runner + GA orchestration for WNN attitude controllers.

Stays in Python (per `project_drone_controller_paper1.md`): outer-loop
orchestration is cheap and benefits from Python's ecosystem (numpy,
matplotlib for diagnostics, pytest for unit tests). The per-step hot
path (sim physics, controller forward, decoder, reward) is in Rust —
see `wnn.control.sim`, `.controller`, `.decoders`, and `compute_reward`
re-exported below.

The GA itself reuses the existing pipeline in
`src/wnn/ram/experiments/` (same one IDS flows use). Controller-specific
glue is the episode runner + fitness function that calls into Rust.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Callable, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # avoid a runtime import cycle
	from wnn.control.airframe import Airframe
	from wnn.control.pos_sensor_config import PosSensorConfig
	from wnn.control.track_config import TrackConfig

from wnn.control.airframe import require_inner_loop  # CTRL-86: refuse unflyable airframes
from wnn.control._accel import (
	AttitudeSim,
	WnnController,
	compute_reward,
	monotonicity_violations,
	strategy_5_qsr_weighted,
)


# Reward defaults: attitude-error² weight is implicit (compute_reward returns
# -attitude_error²). The other lambdas are zero by default and turned on by
# the training script that wants smoothness or thermometer regularization.
_DEFAULT_LAMBDA_SMOOTH = 0.0
_DEFAULT_LAMBDA_MONO = 0.0


def _euler_to_quat(roll: float, pitch: float, pitch_unused: float = 0.0) -> tuple[float, float, float, float]:
	"""Roll-pitch-yaw (XYZ extrinsic) → unit quaternion (w, x, y, z).

	Matches the convention in controller.rs / pid.py.
	"""
	cr = math.cos(roll * 0.5)
	sr = math.sin(roll * 0.5)
	cp = math.cos(pitch_unused * 0.5)  # actually pitch
	sp = math.sin(pitch_unused * 0.5)
	# Yaw passed via pitch_unused for clarity issue — fixed below
	# Use the explicit version with 3 args
	raise RuntimeError("use _euler_to_quat_xyz instead")


def _euler_to_quat_xyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
	"""(roll, pitch, yaw) radians → unit quaternion (w, x, y, z).

	Z-Y-X (intrinsic / Tait-Bryan) convention matching pid._quat_to_euler.
	"""
	cr = math.cos(roll * 0.5)
	sr = math.sin(roll * 0.5)
	cp = math.cos(pitch * 0.5)
	sp = math.sin(pitch * 0.5)
	cy = math.cos(yaw * 0.5)
	sy = math.sin(yaw * 0.5)
	w = cr * cp * cy + sr * sp * sy
	x = sr * cp * cy - cr * sp * sy
	y = cr * sp * cy + sr * cp * sy
	z = cr * cp * sy - sr * sp * cy
	# normalize defensively
	n = math.sqrt(w * w + x * x + y * y + z * z)
	if n > 0:
		return (w / n, x / n, y / n, z / n)
	return (1.0, 0.0, 0.0, 0.0)


@dataclass
class GeometryConfig:
	"""Overactuated N-rotor geometry for the sim (Phase 1; None = legacy quad).

	Threads through the Rust batch scorers (`score_controllers_metal` /
	`score_controllers_cpu` geometry=/rotor_asym= kwargs) — the sim then runs
	the generic r×F + spin-drag torque (AttitudeSim.step_n) instead of the
	quad mixer. Rows follow the AttitudeSim.set_geometry contract:
	[px,py,pz, ax,ay,az, spin, k_thrust, k_drag] per rotor (axis need not be
	pre-normalized). Pass the PERTURBED (true-vehicle) table to model
	tilt/position error vs the nominal allocator — build it with
	AttitudeSim.perturb_geometry or RotorGeometry::perturbed (Rust).
	"""

	# N rows of 9 floats (see contract above). len(rows) must equal the
	# controllers' num_motors — the Rust scorers refuse a mismatch loudly.
	rows: list = field(default_factory=list)
	# Per-rotor thrust multipliers (N-rotor D3 twin; baked into effective
	# k_thrust at upload). None = clean motors.
	rotor_asym: Optional[list] = None


@dataclass
class AllocResidualConfig:
	"""Overactuated Phase 2: allocator-LQR residual baseline for the Rust
	batch scorers. When set (with EpisodeConfig.geometry), the WNN output is
	scored as a SIGNED residual on the in-rollout allocator-LQR baseline:
	pwm = clamp(base + clamp((wnn−0.5)·scale, ±clamp)). `nominal_rows` is the
	ALLOCATOR's geometry model (None ⇒ reuse GeometryConfig.rows — i.e. no
	model mismatch; pass the unperturbed table when the sim side is perturbed).
	Gains/limits mirror AllocLqrRs so teacher ≡ baseline by construction.
	"""

	nominal_rows: Optional[list] = None
	q_att: float = 12.0
	q_rate: float = 1.0
	r_ctrl: float = 1.0
	tau_max: float = 0.144       # quad-equivalent physical authority (N·m)
	f_hover: Optional[float] = None  # None ⇒ Σ kᵢ·0.25 (hover PWM 0.5/rotor)
	pinv_lambda: float = 1e-6
	scale: float = 1.0           # residual gain on (wnn − 0.5)
	clamp: float = 0.15          # |Δu| bound — the safety argument


@dataclass
class DisturbanceConfig:
	"""W2 disturbance parameters (D1-D4) for the attitude sim.

	Mirrors the Rust `Disturbance` struct (controller.rs) field-for-field; the
	extra Python-side conveniences are `motor_asym_mag` (per-episode δ draw)
	and `episode_seed` (verbatim seed override for parity tests).

	Explicit fields ALWAYS win — the `preset()` levels are just initial-guess
	constructors over these fields (to be calibrated by W2.0).
	"""

	# D1: constant body-frame torque bias (N·m).
	tau_bias: tuple = (0.0, 0.0, 0.0)
	# D2: Ornstein-Uhlenbeck gust torque per axis (σ in N·m/√s, τ_c in s).
	gust_sigma: float = 0.0
	gust_tau_c: float = 0.1
	# D3: per-motor k_thrust multipliers (1.0 = clean motor). Fixed part.
	motor_asym: tuple = (1.0, 1.0, 1.0, 1.0)
	# D3 per-episode draw: each episode multiplies motor_asym[i] by
	# (1 + U(-mag, +mag)). TRAINING draws it per episode on every path —
	# run_episode/apply_disturbance (episode rng) and, since ABI 38 (Luiz
	# 06/11/2026), the batched Rust trainer (controller::train_motor_asym, the
	# counter RNG keyed on the training episode's weather seed). SCORING resolves
	# ONE draw per pass (evaluator.disturbance_stream — per-airframe wear, see
	# resolved_asym below).
	motor_asym_mag: float = 0.0
	# D4: sensor noise — gyro white σ (rad/s) + slow bias walk (rad/s/√s);
	# accel white σ (m/s²).
	gyro_sigma: float = 0.0
	gyro_bias_walk: float = 0.0
	accel_sigma: float = 0.0
	# D5: sensor dropout/freeze — per-step probability a freeze episode STARTS
	# + freeze duration (steps). While frozen read_imu returns the LAST
	# pre-freeze cached reading (frozen sensors, not zeros). 0 = off.
	dropout_prob: float = 0.0
	dropout_len_steps: int = 0
	# D6: observation latency — read_imu returns the NOISY reading from this
	# many steps ago (ring-buffered in the sim, max 8). 0 = off.
	obs_delay_steps: int = 0
	# D7: dynamics randomization — per-EPISODE per-axis torque scale drawn
	# uniform in [1-j, 1+j]; multiplies the TOTAL torque (base+bias+gust) —
	# emulates inertia/mass mismatch. 0 = off.
	torque_scale_jitter: float = 0.0
	# Base seed for the counter RNG. Per-episode seeds derive from it (batched
	# paths: ram_controller.disturbance_episode_seed; run_episode: episode rng).
	seed: int = 0
	# Parity-test hook: when set, run_episode uses THIS seed verbatim instead
	# of drawing one from the episode rng (single-episode use).
	episode_seed: Optional[int] = None
	# Verbatim motor-asymmetry override, same idiom as `episode_seed` above.
	# When set, apply_disturbance uses THIS vector for every episode instead of
	# redrawing the ±mag δ per episode.
	#
	# WHY (07/08/2026). The batched Rust/Metal scorers resolve ONE asym per
	# scoring call — "per-airframe wear, deterministic per fold"
	# (evaluator.disturbance_stream) — because a real airframe has FIXED wear
	# and is flown many times. The Python sim redrew it EVERY episode, so a
	# Python scoring pass averaged err over a distribution of airframes while
	# the kernel evaluated it at a single one. Since err is convex in
	# disturbance magnitude, that put the Python column systematically ABOVE
	# the Rust one (Jensen, not noise) — it is why the L2 table's two columns
	# could not be compared even after the seed was threaded.
	#
	# SCORING passes now bind this once per pass (see
	# dagger.eval_closed_loop_reset) so Python and the kernel fly the same
	# airframe. TRAINING paths deliberately keep the per-episode redraw: there
	# the variety IS the point (domain randomization over airframe wear). Until
	# ABI 37 that held for the Python trainer only; the batched Rust trainer
	# flew the fixed multipliers. ABI 38 draws per training episode there too.
	resolved_asym: Optional[tuple] = None

	# Intensity-ladder presets (plan w2_disturbances.md). Magnitudes are % of
	# max control torque L·k_thrust (default sim: 0.075 m × 2.4 N = 0.18 N·m),
	# bias on the ROLL axis.
	# W2.0 calibration v1 (06/07, logs/controller/W2Calibrate_20260706): the
	# original guesses ({2,5,10}% bias) moved steady-state error linearly
	# (PD 0.62/1.50/2.95° @2000) but destabilized NOTHING — offsets stayed
	# under the stability threshold; PID and PD both held 100% everywhere.
	# v2 scales ~3× so L2 pushes PD toward the threshold while a working
	# integrator can still trim it, and L3 threatens PID itself.
	# ------------------------------------------------------------------
	# L4 — the LITERATURE-GROUNDED ladder (05/08/2026). SI everywhere.
	#
	# Every value below cites a paper or a datasheet; see
	# docs/disturbance_param_sources.md for the full provenance table and for
	# what was DROPPED and why. L1/L2/L3/L2D/L3D are retained ONLY so old
	# markers remain re-readable — see _LEVELS' deprecation note.
	#
	# SENSOR NOISE IS NOT AN AXIS. It is fixed at the ADIS16448 datasheet
	# (RotorS `component_snippets.xacro`, the file Furrer/Molchanov delegate to)
	# because the two datasheets we read sit within ~2x of each other AND in the
	# opposite order to intuition: the hobby MPU-9250 is QUIETER on paper
	# (1.745e-4 rad/s/sqrt(Hz)) than the "research-grade" ADIS16448
	# (3.394e-4). There is no sourced sensor-quality span to build an axis from.
	#
	# Density -> per-sample sigma uses RotorS' OWN convention, read from
	# gazebo_imu_plugin.cpp so we match the source rather than guess:
	#     sigma_g_d = 1 / sqrt(dt) * gyroscope_noise_density
	# At dt = 1e-3 s (our 1 kHz sim): sqrt(1/dt) = 31.6228.
	#     gyro : 3.394e-4 * 31.6228 = 1.0733e-2 rad/s
	#     accel: 4.0e-3   * 31.6228 = 1.2649e-1 m/s^2
	# For scale, the OLD ladder ran gyro_sigma 0.030 (L2D) / 0.080 (L3D) — 2.8x
	# and 7.5x this, and 17x/46x the MPU-9250's filtered 0.1 deg/s-rms figure.
	#
	# `gyro_bias_walk` is S2's `gyroscope_random_walk` verbatim (our sim applies
	# walk * sqrt_dt, which IS the standard random-walk form, so no conversion).
	#
	# THE AXIS IS PLANT UNCERTAINTY, per Molchanov et al. 2019 (arXiv:1903.04628)
	# Table I + Table IV: randomization "works best if fairly small (20% in our
	# case)", and their 30% row MEASURABLY DEGRADES transfer. So 0.20 is a
	# sourced CEILING, not a midpoint — L4c sits ON it, nothing goes past it.
	#
	# Tuple: (torque_scale_jitter, motor_asym_mag)
	_L4_LEVELS = {
		"L4A": (0.00, 0.00),   # clean plant — the isolation/ablation baseline
		"L4B": (0.10, 0.10),   # Molchanov's measured-helpful band
		"L4C": (0.20, 0.20),   # Molchanov's measured ceiling; 0.30 is known-harmful
	}
	# ADIS16448 @ 1 kHz, RotorS convention. Shared by every L4 rung.
	_L4_GYRO_SIGMA = 3.394e-4 * 31.6228        # 1.0733e-2 rad/s
	_L4_ACCEL_SIGMA = 4.0e-3 * 31.6228         # 1.2649e-1 m/s^2
	_L4_GYRO_BIAS_WALK = 3.8785e-5             # rad/s/s/sqrt(Hz), S2 verbatim

	# DEPRECATED (05/08/2026). Kept ONLY so pre-L4 markers/winners stay loadable.
	# Do NOT start new work on these: the magnitudes are unsourced initial
	# guesses, and L2D/L3D additionally carry D5/D6/D7 fields that NO surveyed
	# simulator or DR paper models (sensor dropout, observation delay) plus a
	# constant tau_bias with no literature counterpart. Nothing measured on them
	# is submission-grade. Use L4A/L4B/L4C.
	_LEVELS = {
		"L1": (0.05, 0.05, 0.010),
		"L2": (0.15, 0.10, 0.030),
		"L3": (0.30, 0.15, 0.080),
	}

	# W2.4 D5-D7 extension presets: L2D/L3D = the L2/L3 ladder values PLUS
	# sensor dropout/freeze + observation latency + dynamics randomization.
	# Base levels keep the new fields at 0 (bit-identical to pre-W2.4).
	# Tuples: (base level, dropout_prob, dropout_len_steps, obs_delay_steps,
	# torque_scale_jitter).
	_D_LEVELS = {
		"L2D": ("L2", 0.002, 20, 2, 0.15),
		"L3D": ("L3", 0.005, 40, 4, 0.25),
	}

	@classmethod
	def preset(cls, level: str, seed: int = 0) -> Optional["DisturbanceConfig"]:
		"""Level → config. OFF → None. L1/L2/L3 → initial-guess ladder:
		τ_bias {2,5,10}% of L·k_thrust; OU σ matched so the stationary gust
		std equals τ_bias (σ = mag/√(τ_c/2)); δ_i ±{3,6,10}%;
		σ_g {0.005,0.02,0.05} rad/s; bias walk σ_g/10; σ_a = 10·σ_g m/s²
		(accel guess — the plan leaves it open)."""
		lv = (level or "OFF").strip().upper()
		if lv in ("OFF", "", "NONE"):
			return None
		if lv in cls._L4_LEVELS:
			# L4: sourced ladder. Sensor noise FIXED at ADIS16448; the rung
			# varies ONLY plant uncertainty (Molchanov's axis).
			#
			# tau_bias and gust_sigma are deliberately ZERO here. tau_bias had
			# no literature counterpart at all, and gust_sigma was slaved to it
			# (sigma = bias/sqrt(tau_c/2)) — that coupling is what made
			# "quality airframe in serious wind" inexpressible. The WEATHER axis
			# is Dryden MIL-F-8785C (W20 = 7.72 / 15.43 / 23.15 m/s for
			# light/moderate/severe, converted from 15/30/45 kt at 6.096 m) and
			# is NOT wired yet: Dryden yields a wind VELOCITY field, our sim
			# takes a gust TORQUE, and the velocity->torque coupling needs the
			# airframe's drag area / centre-of-pressure offset. Deriving that
			# without the airframe numbers would be exactly the invention this
			# ladder exists to remove, so weather lands as L4*-W* once the
			# coupling is written and reviewed.
			jitter, asym = cls._L4_LEVELS[lv]
			return cls(
				tau_bias=(0.0, 0.0, 0.0),
				gust_sigma=0.0,
				gust_tau_c=0.1,
				motor_asym=(1.0, 1.0, 1.0, 1.0),
				motor_asym_mag=asym,
				gyro_sigma=cls._L4_GYRO_SIGMA,
				gyro_bias_walk=cls._L4_GYRO_BIAS_WALK,
				accel_sigma=cls._L4_ACCEL_SIGMA,
				# D5/D6 stay OFF: sensor dropout and observation latency appear
				# in NO surveyed simulator. Molchanov models MOTOR LAG instead
				# (T = 0.15 s settling) and measured its impact as "very
				# small"; our sim lacks that field, so adding it is the sourced
				# follow-up, not a reason to keep the unsourced ones.
				dropout_prob=0.0,
				dropout_len_steps=0,
				obs_delay_steps=0,
				torque_scale_jitter=jitter,
				seed=seed,
			)
		if lv in cls._D_LEVELS:
			# W2.4: D-extended level = the base ladder level + D5/D6/D7 fields.
			base_lv, dp, dl, od, tj = cls._D_LEVELS[lv]
			cfg = cls.preset(base_lv, seed=seed)
			cfg.dropout_prob = dp
			cfg.dropout_len_steps = dl
			cfg.obs_delay_steps = od
			cfg.torque_scale_jitter = tj
			return cfg
		if lv not in cls._LEVELS:
			raise ValueError(
				f"unknown disturbance level {level!r}; known: OFF, "
				f"L4A, L4B, L4C (sourced — use these), "
				f"L1, L2, L3, L2D, L3D (DEPRECATED, pre-L4 compatibility only)")
		pct, asym_mag, gyro_sigma = cls._LEVELS[lv]
		max_torque = 0.075 * 2.4   # default-sim L · k_thrust (N·m)
		tau_c = 0.1
		bias = pct * max_torque
		return cls(
			tau_bias=(bias, 0.0, 0.0),
			gust_sigma=bias / math.sqrt(tau_c / 2.0),
			gust_tau_c=tau_c,
			motor_asym=(1.0, 1.0, 1.0, 1.0),
			motor_asym_mag=asym_mag,
			gyro_sigma=gyro_sigma,
			gyro_bias_walk=gyro_sigma / 10.0,
			accel_sigma=gyro_sigma * 10.0,
			seed=seed,
		)

	def resolved_motor_asym(self, rng: np.random.Generator) -> tuple:
		"""Fixed multipliers × the per-draw (1 + U(-mag, +mag)) factor."""
		if self.motor_asym_mag <= 0.0:
			return tuple(float(x) for x in self.motor_asym)
		return tuple(
			float(x) * (1.0 + float(rng.uniform(-self.motor_asym_mag, self.motor_asym_mag)))
			for x in self.motor_asym
		)


def apply_disturbance(sim: "AttitudeSim", dist: DisturbanceConfig, rng: np.random.Generator) -> None:
	"""Arm one episode's disturbance on the sim.

	Per-episode seed derivation (documented contract): `dist.episode_seed` if
	set (parity tests), else ONE uint32 drawn from the episode rng — AFTER the
	IC draw in run_episode, so the IC sequence of disturbance-off runs is
	unchanged. The per-episode motor-asym δ (if motor_asym_mag > 0) draws next
	(4 uniforms)."""
	if dist.episode_seed is not None:
		ep_seed = int(dist.episode_seed)
	else:
		ep_seed = int(rng.integers(0, 2**32 - 1))
	# The draw happens EITHER WAY, even when it is discarded, so that binding
	# `resolved_asym` changes ONLY the asymmetry and leaves the per-episode
	# ep_seed stream (and therefore the weather and the IC sequence) untouched.
	# Without this, switching to a fixed asym would silently shift every
	# subsequent episode's seed and confound the two changes.
	drawn = dist.resolved_motor_asym(rng)
	asym = tuple(dist.resolved_asym) if dist.resolved_asym is not None else drawn
	sim.set_disturbance(
		tau_bias=[float(x) for x in dist.tau_bias],
		gust_sigma=float(dist.gust_sigma),
		gust_tau_c=float(dist.gust_tau_c),
		motor_asym=[float(x) for x in asym],
		gyro_sigma=float(dist.gyro_sigma),
		gyro_bias_walk=float(dist.gyro_bias_walk),
		accel_sigma=float(dist.accel_sigma),
		seed=ep_seed,
		dropout_prob=float(dist.dropout_prob),
		dropout_len_steps=int(dist.dropout_len_steps),
		obs_delay_steps=int(dist.obs_delay_steps),
		torque_scale_jitter=float(dist.torque_scale_jitter),
	)


@dataclass
class EpisodeConfig:
	"""Configuration for a single training/eval episode."""

	# Sim
	dt: float = 0.001                       # 1 ms = 1 kHz update
	steps_per_episode: int = 2000           # 2 s of simulated flight
	max_initial_tilt_rad: float = math.radians(60.0)
	max_initial_yaw_rad: float = math.radians(45.0)  # bound on initial yaw (not full -π to π)
	max_initial_yaw_rate: float = 0.5       # rad/s; bound on initial omega_z
	max_initial_body_rate: float = 1.0      # rad/s; bound on initial omega_x/y

	# H4 axis curriculum: which attitude axes are perturbed in the IC
	# (roll, pitch, yaw). Inactive ⇒ that axis' tilt + body rate zeroed.
	active_axes: tuple = (True, True, True)

	# Reward weights
	lambda_smooth: float = _DEFAULT_LAMBDA_SMOOTH
	lambda_mono: float = _DEFAULT_LAMBDA_MONO

	# Early termination: stop episode if attitude error exceeds this (rad).
	# Default disabled. Useful during training to skip episodes that have
	# already diverged so we don't waste compute on hopeless rollouts.
	abort_attitude_error_rad: Optional[float] = None

	# Steady-state window: fraction of (full) steps at the END of the episode over
	# which the steady-state-offset metric is averaged. Must match the Metal kernel
	# constant (0.20 = last 20%). The I-pressure fitness term ranks on this.
	steady_window_frac: float = 0.20

	# W2 disturbances (None = clean sim, pre-W2 behavior). Threads through
	# run_episode (CPU), score_controllers_metal (GPU), and the packed
	# reward-gated training config (W2.3 train-under-weather).
	disturbance: Optional[DisturbanceConfig] = None

	# Overactuated N-rotor geometry (Phase 1; None = legacy quad, bit-identical).
	# Threads through the Rust batch scorers ONLY (score_controllers_metal /
	# score_controllers_cpu). The serial Python run_episode path is quad-only —
	# an N≠4 controller fails there loudly (sim.step takes 4 PWMs). Training
	# (DAGGER teachers / allocator) is Phase 2.
	geometry: Optional[GeometryConfig] = None

	# Overactuated Phase 2: allocator-LQR residual baseline (requires geometry;
	# None = pure-WNN scoring). See AllocResidualConfig.
	alloc_residual: Optional[AllocResidualConfig] = None

	# AIRFRAME (05/08/2026). None = the pre-airframe synthetic plant, so every
	# existing caller and parity anchor stays bit-identical. Set it to an entry
	# from wnn.control.airframe (which carries the citation) and BOTH the sim
	# and the model-based teachers read the same numbers — LQR/LQI/MPC/MPCOF
	# derive their gains from the plant and adapt automatically. PID does NOT:
	# its gains are fixed, so switching airframe requires the matching
	# Airframe.gains() to be applied too (see that module's unit_note).
	airframe: Optional["Airframe"] = None

	# --- SCOPE C STAGE 1 (13/08/2026): the vertical episode axes. All zero/None ⇒
	#     translation is inert and every attitude-only episode is unchanged.
	#     docs/scope_c_full_controller_spec.md §"Stage 1 — the change" items 1 & 4.
	# Integrate vertical dynamics at all. Mass comes from the airframe; it is a
	# randomized PLANT parameter, never a feature (Luiz, 12/08).
	translation: bool = False
	# Initial altitude offset bound (m): z0 ~ U(-x, +x). A controller that always
	# starts at its target has never been asked to CORRECT altitude.
	max_initial_alt_offset_m: float = 0.0
	# Initial vertical velocity bound (m/s): vz0 ~ U(-x, +x).
	max_initial_vz: float = 0.0
	# Commanded-collective variation as a FRACTION of hover thrust: the episode's
	# commanded collective is hover·(1 + U(-x, +x)). 0.0 ⇒ always hover, which is
	# the regime a fixed-collective controller has effectively been flying — and
	# "a controller that only ever sees hover has not learned to work at other
	# throttles" (the spec's own words).
	collective_cmd_jitter: float = 0.0
	# Per-episode mass randomization as a fraction: m = m_nominal·(1 + U(-x, +x)).
	# Molchanov randomizes thrust-to-weight U(1.8, 2.5) and never inputs it; this
	# is the same idea expressed against our airframe's nominal mass.
	mass_jitter: float = 0.0
	# The altitude every episode holds (m) and the reward weight on altitude
	# error. lambda_alt = 0.0 ⇒ the attitude-only reward, bit-identically; it
	# also carries the metres↔radians conversion, so it comes from a SWEEP.
	target_altitude: float = 0.0
	lambda_alt: float = 0.0
	# --- SCOPE C STAGE 2 (14/08/2026): the horizontal episode axes. Zero ⇒ the
	#     channel is unarmed and every stage-1 episode is unchanged (the draws
	#     come from their OWN salted stream, so arming it cannot shift a single
	#     vertical or attitude draw either).
	# Initial horizontal offset bound (m) per axis: x0,y0 ~ U(-x, +x); episodes
	# start displaced AT REST (the regime the teacher's own bar was measured in).
	max_initial_xy_offset_m: float = 0.0
	# Reward weight on the RADIAL horizontal error λ_pos·(e_x²+e_y²). 0.0 ⇒ the
	# stage-1 reward, bit-identically; carries metres²↔radians², so it comes
	# from its OWN sweep — NOT assumed equal to lambda_alt (gravity pushes on
	# the vertical channel continuously and on the horizontal one not at all).
	lambda_pos: float = 0.0
	# Fit the thermometer ladder on the AIRFRAME rather than the historical
	# synthetic plant, for attitude-only runs too (task #11 A/B). False = the
	# banked behaviour, bit-identical.
	calib_airframe: bool = False
	# --- AXIS F (19/09/2026, multi_axis_programme_spec §3-F): actuator lag.
	# Molchanov eq. (7) first-order motor lag, given as the 2% SETTLING TIME T in
	# seconds — NOT the time constant (τ = T/4). Nominal T = 0.15 s ⇒ τ = 37.5 ms;
	# the "2τ" stress arm is T = 0.30. 0.0 = OFF = the anchor plant, bit-identical
	# to every run flown before. ONE value, read by every place the plant is
	# stepped: the DAgger training rollout + per-round eval (RewardGatedConfigPacked),
	# both batch scorers, the serial run_episode, the classical baselines, the
	# MEMORY-phase address recorder and the thermometer calibration rollouts —
	# a scorer-only lag would train lag-free and score lagged (the stage-1
	# trainer-gap pattern). Reaches Rust through motor_lag_kwargs().
	motor_lag_s: float = 0.0

	def motor_lag_kwargs(self) -> dict:
		"""The `motor_lag_s=` kwarg every Rust plant-stepping entry point takes
		(same name on the trainer config, both batch scorers, the baselines and
		the address recorder — ONE spelling, unlike the airframe). Empty when the
		axis is off, so every existing call stays byte-identical."""
		lag = float(self.motor_lag_s)
		if lag < 0.0:
			raise ValueError(f"EpisodeConfig.motor_lag_s must be >= 0 s, got {lag}")
		return {"motor_lag_s": lag} if lag > 0.0 else {}

	# --- CTRL-83 (ABI 66): the out-of-distribution stress panel's SCORER-side options.
	# D1: the lag every controller's MODEL is built on (the rivals' lag-aware designs and
	# observer twins, the WNN's actuator twin). None = the plant's own lag (matched, ABI 65);
	# a stress cell holds it at the nominal 0.20 while the plant flies the stressed lag.
	model_motor_lag_s: float | None = None
	# D3: a mid-episode payload step — at payload_step_s the plant mass becomes the episode's
	# draw x payload_mass_scale (> 1 added, < 1 dropped). None = off. Inertia unchanged (a
	# point payload at the CoM). Every controller flies the identical event; none is told.
	payload_step_s: float | None = None
	payload_mass_scale: float = 1.0
	# D2: which mass the WNN's collective anchor (and its coll_cmd input) is computed at —
	# "true" = the episode's TRUE mass draw (every result up to ABI 65), "nominal" = the
	# airframe's nominal mass, the information a real outer loop and the rivals have. A
	# LINEAGE switch: trainer and scorers must agree (anchor_kwargs / _stage1_train_kwargs).
	anchor_mass: str = "true"
	# --- CTRL-87 (ABI 68, prereg docs/ctrl87_nominal_mass_wide_spread_prereg.md Amendment 1): the
	# TRAINING spread. TRAINING = every memory write and everything that shapes one — the DAgger
	# rollouts + per-round eval, the threshold-calibration sampler, the MEMORY recorder — AND the
	# GA SEARCH's scoring pools (the evaluators phased_ga builds with train_spread=True), so
	# selection optimises for the plant the memory is written on. REPORT = the TEST units, the
	# VAL stage-select draws and every held-out row (_holdout_report / _shell_holdout_compact):
	# they keep the disturbance preset's wear and the fixed motor_lag_s. None = off (the ABI-66
	# run, byte-identical).
	# The training wear magnitude ±mag in place of disturbance.motor_asym_mag (Python-only: the
	# Rust trainer already takes any dist_motor_asym_mag in [0, 1)).
	train_motor_asym_mag: float | None = None
	# The per-episode plant motor-lag range (lo, hi) s, T_e ~ U(lo, hi) from the episode's
	# weather seed (Rust train_lag_range.rs). The teachers and the WNN's actuator twin keep the
	# nominal motor_lag_s (the design lag); TEST / VAL / report fly motor_lag_s.
	train_motor_lag_range: tuple | None = None
	# --- CTRL-83 cell `all` (ABI 69, Luiz 28/11 — the single joint-OOD headline): a REPORT-time
	# per-episode plant-lag draw (lo, hi) s. The SAME Rust draw as train_motor_lag_range
	# (T_e from the episode's weather seed), but handed by stress_kwargs() to every SCORER —
	# both WNN scorers and score_classical_baseline — never to the trainer. Every controller's
	# model (the WNN twin, the rivals' designs) stays at motor_lag_s. None = off (byte-identical).
	stress_motor_lag_range: tuple | None = None
	# --- CTRL-89 (ABI 70): per-episode plant INERTIA scaling and CONTROL LATENCY (Rust
	# plant_jitter.rs). Inertia: ONE joint draw s_e ~ U(1 - j, 1 + j) scales the plant's whole
	# diagonal; every design model (teachers, MPCOF/LQI, the cascade d-hat constants) keeps the
	# nominal inertia. Latency: the plant receives the command issued n_e physics steps
	# earlier, n_e uniform over the integers in [round(lo/dt), round(hi/dt)] (lo, hi in ms,
	# <= 32 steps), after every controller's own record of its command — no controller is told.
	# Both are drawn from the episode's weather seed, so the WNN and rival scorers (and CPU /
	# Metal) fly identical draws. Need translation and a disturbance.
	# The STRESS plant (scorer-side, like model_motor_lag_s / payload_step_s): every scorer —
	# both WNN scorers and score_classical_baseline — flies it via stress_kwargs(); the trainer
	# never does. 0.0 / None = off (byte-identical calls). A stress cell sets these two:
	#   dataclasses.replace(ec, inertia_jitter=0.20, control_latency_ms=(8.0, 12.0))
	# (the proposed golden-cell values: Zhang 2022's test = train x0.8 / x1.2 rule on the nominal
	# inertia and on Zhang's own 10 ms latency). Score both sides from the SAME ec: the WNN via
	# ControllerEvaluator.score_genomes, the rivals via classical_baseline.teacher_metrics.
	inertia_jitter: float = 0.0
	control_latency_ms: tuple | None = None
	# The TRAINING spread (--train-inertia-jitter / --train-latency-range, the CTRL-87 pattern):
	# every training host (train_jitter_kwargs -> RewardGatedConfigPacked) and every GA-search
	# pool (search_jitter_kwargs, overriding the stress fields) fly it; TEST / VAL / held-out
	# keep the fields above. None = off.
	train_inertia_jitter: float | None = None
	train_latency_ms: tuple | None = None
	# --- Golden-cell training ranges (ABI 70, Python-only — the CTRL-87 pattern): the TRAINING
	# plant (DAgger + per-round eval, calibration sampler, MEMORY recorder) and every GA-search
	# pool fly these; TEST / VAL stage-select / held-out keep mass_jitter and the preset.
	#   train_mass_jitter     the per-episode mass spread ±M in place of mass_jitter
	#                         (--train-mass-jitter; --mass-jitter moves the report pools too).
	#   train_noise_scale     a multiplier on the preset's sensor noise (gyro_sigma,
	#                         gyro_bias_walk, accel_sigma — the stress cell's _noise(k)).
	#   train_motor_asym_range  (lo, hi): per-motor wear factor U(lo, hi) x the preset base,
	#                         spelled as base' = base * (lo + hi)/2, mag = (hi - lo)/(hi + lo)
	#                         (the Rust draw is base' * (1 + U(-mag, +mag))); excludes
	#                         train_motor_asym_mag.
	# None = off (byte-identical).
	train_mass_jitter: float | None = None
	train_noise_scale: float | None = None
	train_motor_asym_range: tuple | None = None
	# --- T/W-tail training (ABI 89, Luiz 10/12/2026; controller/tw_tail.rs): (p_lo, lo, p_hi, hi). A
	# TRAINING-only SAMPLER: per training episode (DAgger rollouts + per-round eval, calibration
	# sampler, MEMORY recorder) a coin sends it to the low T/W tail (share p_lo, T/W < lo), the high
	# tail (share p_hi, T/W > hi) or its ordinary draw; a tail plant (mass + per-motor wear) is
	# rejection-sampled from the TRAINING prior itself (mass_jitter / train_mass_jitter, the training
	# wear). TEST / VAL / every scorer, GA-search pools included, never read it. None = off
	# (byte-identical: tw_tail_kwargs() is empty and the trainer takes no extra draw).
	train_tw_tail: tuple | None = None
	# --- CTRL-152 (ABI 97, "stiff teacher"): the position-loop omega_n (rad/s) the TEACHER flies in
	# every training host (DAgger label cascade + tracking law, calibration sampler, MEMORY
	# recorder) and that the student's --obs-tilt-ref-err law carries (tilt_ref_shape). The G5
	# attitude-error REFERENCE every scorer reports against keeps the 1 rad/s law (pos_omega):
	# the err / steady columns stay comparable across rows. None = off (byte-identical:
	# teacher_pos_omega_kwargs() is empty, the trainer flies pos_omega).
	teacher_pos_omega: float | None = None
	# CTRL-152 D1 option B (ABI 97): the G5 attitude-error reference of the run's OWN training and selection —
	# the DAgger gate + per-round checkpoint (trainer `pos_omega`), the GA-search, VAL stage-select and in-run
	# scorers (`pos_omega`), the in-run classical rivals (`pos_omega_n`). "fixed" = the 1 rad/s law (every
	# call byte-identical); "teacher" = the teacher's law (teacher_omega(); needs --teacher-pos-omega). Rust
	# computes the reference attitude from that omega (att_err_ref.rs / position_loop.rs, CPU and Metal);
	# Python only passes the number. The READ (control_bench, stress_cells.apply) resets it to "fixed".
	train_err_ref: str = "fixed"
	# --- CTRL-92 (ABI 72): the PRIVILEGED DAgger teacher ("learning by cheating"). The mpcof
	# cascade teacher reads each TRAINING episode's true plant (per-motor wear, mass, lag,
	# inertia) and governs saturation by priority allocation (roll/pitch, collective, yaw);
	# every training host (DAgger, calibration sampler, MEMORY recorder) via
	# teacher_priv_kwargs(). The student, TEST / VAL / held-out scorers and the rivals are
	# unchanged. teacher_drop_infeasible: train on no episode whose yaw-sacrificing hover
	# T/W < 1. False = off (byte-identical).
	teacher_privileged: bool = False
	teacher_drop_infeasible: bool = False
	# --- CTRL-100 (ABI 75): the POSITION SENSOR (wnn.control.pos_sensor_config.PosSensorConfig):
	# noise / delay / zero-order hold / dead-reckoning drift / per-episode scale + altitude offset
	# / drops on (x, y, z, vx, vy, vz). EVERY controller that reads them flies it, from this one
	# field: the WNN student in every training host (pos_sensor_kwargs() -> _train_asym_kwargs),
	# TEST / VAL / GA-search scoring and the classical rivals (stress_kwargs()). The DAgger teachers
	# keep the truth. None (or all-off) = the truth, byte-identical calls.
	pos_sensor: "PosSensorConfig | None" = None
	# --- CTRL-101 Phase A (ABI 78): figure-8 TRACKING (wnn.control.track_config.TrackConfig).
	# None = the position-hold task, every call byte-identical. With it the training hosts draw
	# the TRAIN mix (track_train_kwargs), a GA-search pool flies a randomised fold and a report /
	# VAL pool a fixed figure or the zero table (track_scorer_kwargs).
	track: "TrackConfig | None" = None
	# The position loop's tilt clamp (rad) — the teacher, the rivals' derived loop, the student's
	# tilt-reference law and the G5 reference. 30° (the Rust default) unless tracking sets D5.
	pos_max_tilt_rad: float = 0.5236

	def validate_track(self) -> None:
		"""CTRL-101 refusals (RewardGatedConfigPacked::validate_track / Stage1Cfg refuse the same)."""
		if self.track is None:
			return
		self.track.validate()
		if not self.translation or float(self.max_initial_xy_offset_m) <= 0.0:
			raise ValueError("track needs translation and the horizontal channel (max_initial_xy_offset_m > 0)")
		if abs(float(self.pos_max_tilt_rad) - self.track.max_tilt_rad()) > 1e-9:
			raise ValueError(f"track: pos_max_tilt_rad {self.pos_max_tilt_rad} must be the track's clamp "
			                 f"{self.track.max_tilt_rad()} (D5: one clamp for teacher, rivals, student law and G5)")
		if self.track.att_ref != "led" and str(getattr(self, "att_err_ref", "level")) != "tilt":
			raise ValueError(f"track att_ref={self.track.att_ref} needs the G5 tilt attitude-error reference "
			                 "(att_err_ref='tilt'): it moves the TRACKING tilt reference, LEVEL has none")

	def track_train_kwargs(self) -> dict:
		"""CTRL-101: `track=` (7 floats) + the D5 clamp for RewardGatedConfigPacked, only when on."""
		if self.track is None:
			return {}
		self.validate_track()
		return {"track": self.track.kwarg(), "pos_max_tilt_rad": float(self.pos_max_tilt_rad),
		        **self.track.track_att_ref_kwargs()}   # CTRL-117 (ABI 85): absent under the default "led"

	def track_scorer_kwargs(self, search: bool, seed: int, episodes: int, steps: int) -> dict:
		"""CTRL-101: the scorers' `track=` + the D5 clamp, only when on — a randomised per-episode
		fold for a GA-SEARCH pool, the fixed eval figure (or the zero table) for a report pool."""
		if self.track is None:
			return {}
		self.validate_track()
		t = (self.track.fold(seed, episodes, steps, float(self.dt)) if search
		     else self.track.report(steps, float(self.dt), episodes))   # CTRL-146: = fixed(eval_period_s) unless a shape
		return {"track": t, "pos_max_tilt_rad": float(self.pos_max_tilt_rad),
		        **self.track.track_att_ref_kwargs()}   # CTRL-117 (ABI 85): absent under the default "led"

	def pos_sensor_kwargs(self) -> dict:
		"""CTRL-100: `pos_sensor=` (11 floats) for every Rust host, only when on (every existing
		call stays byte-identical). Validated against this config (translation, weather, ring)."""
		ps = self.pos_sensor
		if ps is None or ps.is_off():
			return {}
		ps.validate(float(self.dt), bool(self.translation), self.disturbance is not None)
		# ABI 80 (CTRL-103): alt_integral composes with the sensor — the trainer runs the
		# truth-fed teacher's and the sensor-fed student's integrators separately.
		return {"pos_sensor": ps.kwarg()}

	def teacher_priv_kwargs(self) -> dict:
		"""CTRL-92: `teacher_privileged=` / `teacher_drop_infeasible=` for RewardGatedConfigPacked,
		only when on (every existing config stays byte-identical)."""
		out = {}
		if self.teacher_privileged:
			out["teacher_privileged"] = True
		if self.teacher_drop_infeasible:
			out["teacher_drop_infeasible"] = True
		return out

	def validate_teacher_privileged(self) -> None:
		"""CTRL-92 refusals (RewardGatedConfigPacked refuses the same)."""
		if self.teacher_drop_infeasible and not self.teacher_privileged:
			raise ValueError("teacher_drop_infeasible needs teacher_privileged (the feasibility test reads the true plant)")
		if self.teacher_privileged and (not self.translation or self.disturbance is None):
			raise ValueError("teacher_privileged needs translation (the true mass) and a disturbance (the true wear)")

	def train_jitter_kwargs(self) -> dict:
		"""CTRL-89: `train_inertia_jitter=` / `train_latency_ms=` for RewardGatedConfigPacked, each
		only when set (every existing config stays byte-identical)."""
		out = {}
		if self.train_inertia_jitter is not None:
			out["train_inertia_jitter"] = float(self.train_inertia_jitter)
		if self.train_latency_ms is not None:
			out["train_latency_ms"] = (float(self.train_latency_ms[0]), float(self.train_latency_ms[1]))
		return out

	def search_jitter_kwargs(self) -> dict:
		"""CTRL-89: the training jitter spelled as the SCORER kwargs (`inertia_jitter=` /
		`control_latency_ms=`) for a GA-search pool; empty when off."""
		out = {}
		if self.train_inertia_jitter is not None:
			out["inertia_jitter"] = float(self.train_inertia_jitter)
		if self.train_latency_ms is not None:
			out["control_latency_ms"] = (float(self.train_latency_ms[0]), float(self.train_latency_ms[1]))
		return out

	def _validate_jitter(self, j, r, what: str) -> None:
		"""CTRL-89 refusals (the Rust hosts refuse the same: plant_jitter.rs)."""
		if j is not None and not (math.isfinite(float(j)) and 0.0 <= float(j) < 1.0):
			raise ValueError(f"{what} inertia jitter must be in [0, 1), got {j}")
		if r is not None:
			lo, hi = float(r[0]), float(r[1])
			if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo <= hi):
				raise ValueError(f"{what} latency range must be finite with 0 <= lo <= hi (ms), got ({lo}, {hi})")
			if round(hi * 1e-3 / float(self.dt)) > 32:
				raise ValueError(f"{what} latency {hi} ms exceeds the 32-step command ring at dt {self.dt} s")
		on = (j is not None and float(j) != 0.0) or r is not None
		if on and (not self.translation or self.disturbance is None):
			raise ValueError(f"{what} inertia jitter / latency need translation and a disturbance "
			                 "(their draws are keyed on the weather seed)")

	def train_asym_mag(self) -> float:
		"""The TRAINING plant's wear magnitude: --train-motor-asym-mag when set, the
		--train-motor-asym-range half-width ratio when that is, else the disturbance preset's
		(0 with no disturbance)."""
		if self.train_motor_asym_mag is not None:
			return float(self.train_motor_asym_mag)
		if self.train_motor_asym_range is not None:
			lo, hi = (float(x) for x in self.train_motor_asym_range)
			return (hi - lo) / (hi + lo)
		return float(self.disturbance.motor_asym_mag) if self.disturbance is not None else 0.0

	def train_mass_jitter_value(self) -> float:
		"""The TRAINING / search plant's mass spread: --train-mass-jitter, else mass_jitter."""
		return float(self.mass_jitter if self.train_mass_jitter is None else self.train_mass_jitter)

	def train_vertical_ec(self):
		"""The config the TRAINING / search vertical draws (sample_vertical_ics_flat, the
		trainer's mass_jitter) read: self when --train-mass-jitter is unset (byte-identical)."""
		if self.train_mass_jitter is None:
			return self
		return dataclasses.replace(self, mass_jitter=float(self.train_mass_jitter))

	def train_lag_kwargs(self) -> dict:
		"""`train_motor_lag_range=` for RewardGatedConfigPacked and the SEARCH scorers; empty
		when off, so every existing call stays byte-identical."""
		r = self.train_motor_lag_range
		return {} if r is None else {"train_motor_lag_range": (float(r[0]), float(r[1]))}

	def teacher_pos_omega_kwargs(self) -> dict:
		"""CTRL-152 (ABI 97): `teacher_pos_omega=` for RewardGatedConfigPacked, only when on."""
		w = self.teacher_pos_omega
		if w is None:
			return {}
		if not (math.isfinite(float(w)) and float(w) > 0.0):
			raise ValueError(f"teacher_pos_omega must be a finite omega_n > 0 rad/s, got {w}")
		if not self.translation or float(self.max_initial_xy_offset_m) <= 0.0:
			raise ValueError("teacher_pos_omega needs translation and the horizontal channel (max_initial_xy_offset_m > 0)")
		return {"teacher_pos_omega": float(w)}

	def err_ref_omega(self) -> float | None:
		"""CTRL-152 (option B): the omega_n of the run's G5 reference when it is not the fixed 1 rad/s law, else None."""
		mode = str(self.train_err_ref)
		if mode not in ("fixed", "teacher"):
			raise ValueError(f"EpisodeConfig.train_err_ref must be 'fixed' or 'teacher', got {mode!r}")
		if mode == "fixed":
			return None
		if self.teacher_pos_omega is None:
			raise ValueError("train_err_ref='teacher' needs teacher_pos_omega (--teacher-pos-omega): "
			                 "with the 1 rad/s teacher it would be inert")
		return self.teacher_omega()

	def teacher_omega(self) -> float:
		"""CTRL-152: the position-loop omega_n the teacher flies (and the student's tilt law carries)."""
		w = self.teacher_pos_omega
		return float(getattr(self, "pos_omega_n", 1.0)) if w is None else float(w)

	def tw_tail_kwargs(self) -> dict:
		"""ABI 89: `train_tw_tail=` (p_lo, lo, p_hi, hi) for RewardGatedConfigPacked, only when on."""
		t = self.train_tw_tail
		return {} if t is None else {"train_tw_tail": tuple(float(x) for x in t)}

	def validate_tw_tail(self) -> None:
		"""ABI 89 refusals the Python side can see (the Rust ctor adds the reach check: a tail the
		training prior never reaches is refused there)."""
		t = self.train_tw_tail
		if t is None:
			return
		if len(t) != 4 or not all(math.isfinite(float(x)) for x in t):
			raise ValueError(f"train_tw_tail must be 4 finite numbers (p_lo, lo, p_hi, hi), got {t}")
		p_lo, lo, p_hi, hi = (float(x) for x in t)
		if not (0.0 <= p_lo <= 1.0 and 0.0 <= p_hi <= 1.0 and 0.0 < p_lo + p_hi <= 1.0 and 0.0 < lo <= hi):
			raise ValueError(f"train_tw_tail ({p_lo}, {lo}, {p_hi}, {hi}) needs p_lo, p_hi in [0, 1], "
			                 "0 < p_lo + p_hi <= 1 and 0 < lo <= hi")
		if not self.translation or self.disturbance is None:
			raise ValueError("train_tw_tail needs translation (the mass draw) and a disturbance (the wear draw)")

	def train_spread_on(self) -> bool:
		return (self.train_motor_asym_mag is not None or self.train_motor_lag_range is not None
		        or self.train_inertia_jitter is not None or self.train_latency_ms is not None
		        or self.train_mass_jitter is not None or self.train_noise_scale is not None
		        or self.train_motor_asym_range is not None)

	def search_disturbance(self):
		"""The disturbance the TRAINING plant and a GA SEARCH pool fly: the preset with the
		training wear (magnitude or range) and the training noise scale (the same object when
		none of --train-motor-asym-mag / --train-motor-asym-range / --train-noise-scale is set)."""
		d = self.disturbance
		if d is None:
			return d
		ch = {}
		if self.train_motor_asym_mag is not None:
			ch["motor_asym_mag"] = float(self.train_motor_asym_mag)
		if self.train_motor_asym_range is not None:
			lo, hi = (float(x) for x in self.train_motor_asym_range)
			ch["motor_asym"] = tuple(float(b) * 0.5 * (lo + hi) for b in d.motor_asym)
			ch["motor_asym_mag"] = (hi - lo) / (hi + lo)
		if self.train_noise_scale is not None:
			k = float(self.train_noise_scale)
			ch.update(gyro_sigma=d.gyro_sigma * k, gyro_bias_walk=d.gyro_bias_walk * k, accel_sigma=d.accel_sigma * k)
		return dataclasses.replace(d, **ch) if ch else d

	def validate_train_spread(self) -> None:
		"""CTRL-87 refusals (the Rust hosts refuse the same lag-range hosts) + CTRL-89's."""
		self._validate_jitter(self.train_inertia_jitter, self.train_latency_ms, "train")
		mag = self.train_motor_asym_mag
		if mag is not None:
			if self.disturbance is None:
				raise ValueError("train_motor_asym_mag needs a disturbance (the wear rides on it)")
			if not (math.isfinite(float(mag)) and 0.0 <= float(mag) < 1.0):
				raise ValueError(f"train_motor_asym_mag must be in [0, 1), got {mag}")
		self._validate_train_ranges()
		r = self.train_motor_lag_range
		if r is None:
			return
		lo, hi = (float(r[0]), float(r[1]))
		if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
			raise ValueError(f"train_motor_lag_range must be finite with 0 < lo <= hi (s), got ({lo}, {hi})")
		if not float(self.motor_lag_s) > 0.0:
			raise ValueError("train_motor_lag_range needs motor_lag_s > 0 (the nominal design lag the twins keep)")
		if float(self.motor_lag_down_s) > 0.0 or float(self.pwm_min) > 0.0:
			raise ValueError("train_motor_lag_range needs a symmetric, floor-free actuator (motor_lag_down_s / pwm_min set)")
		if not self.translation or self.disturbance is None:
			raise ValueError("train_motor_lag_range needs translation and a disturbance (its draw is keyed on the weather seed)")

	def _validate_train_ranges(self) -> None:
		"""Refusals for --train-mass-jitter / --train-noise-scale / --train-motor-asym-range."""
		m = self.train_mass_jitter
		if m is not None:
			if not (math.isfinite(float(m)) and 0.0 <= float(m) < 1.0):
				raise ValueError(f"train_mass_jitter must be in [0, 1), got {m}")
			if not self.translation:
				raise ValueError("train_mass_jitter needs translation (mass is a stage-1 plant draw)")
		k = self.train_noise_scale
		if k is not None:
			if not (math.isfinite(float(k)) and float(k) >= 0.0):
				raise ValueError(f"train_noise_scale must be finite and >= 0, got {k}")
			if self.disturbance is None:
				raise ValueError("train_noise_scale needs a disturbance (the sensor noise rides on it)")
		r = self.train_motor_asym_range
		if r is not None:
			lo, hi = (float(x) for x in r)
			if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
				raise ValueError(f"train_motor_asym_range must be finite with 0 < lo <= hi, got ({lo}, {hi})")
			if self.train_motor_asym_mag is not None:
				raise ValueError("train_motor_asym_range and train_motor_asym_mag are exclusive (one wear spread)")
			if self.disturbance is None:
				raise ValueError("train_motor_asym_range needs a disturbance (the wear rides on it)")

	def stress_kwargs(self) -> dict:
		"""CTRL-83 D1 + D3 for the SCORERS (both WNN scorers and score_classical_baseline,
		one spelling): `model_motor_lag_s=`, `payload_step_s=`, `payload_mass_scale=`, each
		only when set, so every existing call stays byte-identical. Never the trainer: a
		stress panel scores published controllers."""
		out = {}
		if self.model_motor_lag_s is not None:
			out["model_motor_lag_s"] = float(self.model_motor_lag_s)
		if self.payload_step_s is not None:
			out["payload_step_s"] = float(self.payload_step_s)
			out["payload_mass_scale"] = float(self.payload_mass_scale)
		elif float(self.payload_mass_scale) != 1.0:
			raise ValueError("EpisodeConfig.payload_mass_scale needs payload_step_s (the time of the step)")
		r = self.stress_motor_lag_range
		if r is not None:
			lo, hi = float(r[0]), float(r[1])
			if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
				raise ValueError(f"EpisodeConfig.stress_motor_lag_range must be finite with 0 < lo <= hi (s), got ({lo}, {hi})")
			if not float(self.motor_lag_s) > 0.0 or float(self.motor_lag_down_s) > 0.0 or float(self.pwm_min) > 0.0:
				raise ValueError("EpisodeConfig.stress_motor_lag_range needs a symmetric, floor-free, lag-on actuator")
			if self.disturbance is None:
				raise ValueError("EpisodeConfig.stress_motor_lag_range needs a disturbance (its draw is keyed on the weather seed)")
			# ONE Rust kwarg for the per-episode lag on all three scorers (ABI 68 WNN, ABI 69 rivals).
			out["train_motor_lag_range"] = (lo, hi)
		if out and not self.translation:
			raise ValueError("EpisodeConfig.model_motor_lag_s / payload_step_s require translation=True")
		# CTRL-89 (ABI 70): the stress plant's inertia scale / control latency, each only when set.
		if float(self.inertia_jitter) != 0.0 or self.control_latency_ms is not None:
			self._validate_jitter(float(self.inertia_jitter), self.control_latency_ms, "EpisodeConfig")
			if float(self.inertia_jitter) != 0.0:
				out["inertia_jitter"] = float(self.inertia_jitter)
			if self.control_latency_ms is not None:
				out["control_latency_ms"] = (float(self.control_latency_ms[0]), float(self.control_latency_ms[1]))
		# CTRL-100 (ABI 75): the position sensor every SCORER flies (WNN CPU / Metal, the rivals,
		# the row-B fixture). Not a stress-only knob — the trainer gets the same value through
		# _train_asym_kwargs — but riding here reaches every scorer call from one place.
		out.update(self.pos_sensor_kwargs())
		return out

	def anchor_nominal(self) -> bool:
		if self.anchor_mass not in ("true", "nominal"):
			raise ValueError(f"EpisodeConfig.anchor_mass {self.anchor_mass!r} — one of 'true', 'nominal'")
		if self.anchor_mass == "nominal" and not self.translation:
			raise ValueError("EpisodeConfig.anchor_mass='nominal' needs translation (no collective anchor without it)")
		return self.anchor_mass == "nominal"

	def anchor_kwargs(self) -> dict:
		"""CTRL-83 D2 for the WNN SCORERS: `anchor_mass=` (the airframe's nominal mass) only
		under anchor_mass='nominal'. Empty otherwise — the byte-identical true-mass anchor."""
		if not self.anchor_nominal():
			return {}
		if self.airframe is None:
			raise ValueError("EpisodeConfig.anchor_mass='nominal' needs an airframe (its nominal mass)")
		return {"anchor_mass": float(self.airframe.mass)}

	# --- Block 10 L3 (ABI 51, docs/ctrl48_block10_levers_spec.md): the altitude
	# integrator in the collective law — "off" (the PD, bit-identical), "pi" or
	# "pole3". ONE setting for the trainer config, every classical rival and the WNN
	# scorers, so the label, the rivals and the student's alt_err input cannot differ.
	alt_integral: str = "off"

	_ALT_INTEGRAL_MODES = {"off": 0, "pi": 1, "pole3": 2}

	def alt_integral_mode(self) -> int:
		if self.alt_integral not in self._ALT_INTEGRAL_MODES:
			raise ValueError(f"EpisodeConfig.alt_integral {self.alt_integral!r} — one of "
			                 f"{sorted(self._ALT_INTEGRAL_MODES)}")
		mode = self._ALT_INTEGRAL_MODES[self.alt_integral]
		if mode and not self.translation:
			raise ValueError("EpisodeConfig.alt_integral needs translation (there is no altitude loop without it)")
		return mode

	def alt_integral_kwargs(self) -> dict:
		"""`alt_integral=` for the trainer config and the classical-rival scorers (which
		already carry the altitude PD's shape). Empty when off — byte-identical calls."""
		mode = self.alt_integral_mode()
		return {"alt_integral": mode} if mode else {}

	def alt_integral_scorer_kwargs(self) -> dict:
		"""The WNN scorers' form: they have no altitude law of their own, so with the
		integrator on they also need the PD it reshapes — built for the NOMINAL mass
		(the airframe's), as the trainer and the rivals build it. The PD shape itself
		(omega 2, zeta 1, max delta 0.25) is the Rust default on every path."""
		mode = self.alt_integral_mode()
		if not mode:
			return {}
		if self.airframe is None:
			raise ValueError("EpisodeConfig.alt_integral needs an airframe (the PD's nominal mass)")
		return {"alt_integral": mode, "alt_pd_mass": float(self.airframe.mass)}

	def tilt_ref_shape(self) -> tuple:
		"""Block 10 L1: the position loop's shape (gravity, omega_n, zeta, max tilt rad) the
		student's tilt-reference error is built with — the SAME values the trainer config's
		TEACHER loop uses (Rust refuses a mismatch). CTRL-152: omega_n is the teacher's
		(teacher_omega(): --teacher-pos-omega, else pos_omega_n); the scorers' G5 reference
		keeps pos_omega_n."""
		g = float(self.airframe.gravity) if self.airframe is not None else 9.81
		return (g, self.teacher_omega(), float(getattr(self, "pos_zeta", 1.0)),
		        float(getattr(self, "pos_max_tilt_rad", 0.5236)))

	# --- ABI 32 (31/10/2026, Luiz option A): the real-life plant. Both act on the
	# TRANSLATIONAL dynamics only, so both require `translation` (Rust refuses them
	# otherwise). Dataclass defaults stay OFF (= the ABI ≤ 31 plant, bit-identical
	# for every direct caller); the real-life DEFAULTS live in the phased_ga CLI
	# (translation ⇒ specific force + rotor drag ON unless --imu-inclinometer /
	# --no-rotor-drag).
	# The accelerometer reads SPECIFIC FORCE (thrust + drag over mass, body frame)
	# — what a free-flying IMU reads — instead of the ideal inclinometer −g_body.
	imu_specific_force: bool = False
	# Linear rotor-drag coefficient k_d (1/s) on the horizontal body velocity.
	rotor_drag: float = 0.0
	# CTRL-86 S1/S2 (ABI 65): the real-life plant's actuator extras, carried with the rest of
	# the ABI-32 plant (imu_kwargs) to the trainer config, both batch scorers and the classical
	# rivals. motor_lag_down_s = the motor lag's SPIN-DOWN 2% settling time (s; 0 = symmetric,
	# the ABI-64 lag — motor_lag_s is then both directions); pwm_min = the armed-idle floor of
	# every motor command (0 = none). Translation-only; resolved airframe-bound by phased_ga
	# (AIRFRAME_MOTOR_LAG_S / AIRFRAME_PWM_MIN), so cf21 keeps both at 0.
	motor_lag_down_s: float = 0.0
	pwm_min: float = 0.0
	# CTRL-17 G5: what the per-step attitude error (err/stable/steady, the DAgger
	# gate and checkpoint, the rivals) is measured against. "level" = identity
	# (ABI ≤ 31); "tilt" = the position loop's tilt reference (the teacher's own
	# loop), meaningful only with displaced horizontal starts.
	att_err_ref: str = "level"

	def imu_kwargs(self) -> dict:
		"""The ABI-32 plant kwargs (`imu_specific_force=`, `rotor_drag=`) — the SAME
		spelling on the trainer config, both batch scorers, the classical rivals
		and the position scorer. Empty when both are off, so every existing call
		stays byte-identical (the motor_lag_kwargs idiom)."""
		k_d = float(self.rotor_drag)
		if not math.isfinite(k_d) or k_d < 0.0:
			raise ValueError(f"EpisodeConfig.rotor_drag must be finite and >= 0 (1/s), got {k_d}")
		out = {}
		if self.imu_specific_force:
			out["imu_specific_force"] = True
		if k_d > 0.0:
			out["rotor_drag"] = k_d
		out.update(self._actuator_kwargs())
		if out and not self.translation:
			raise ValueError("EpisodeConfig.imu_specific_force / rotor_drag / motor_lag_down_s / pwm_min "
			                 "require translation=True (the real-life plant flies translation)")
		return out

	def _actuator_kwargs(self) -> dict:
		"""CTRL-86 S1/S2: `motor_lag_down_s=` / `pwm_min=`, each only when set (> 0), so every
		cf21 call stays byte-identical. Validated here like Rust's ActuatorSpec::new."""
		down, floor = float(self.motor_lag_down_s), float(self.pwm_min)
		if not math.isfinite(down) or down < 0.0:
			raise ValueError(f"EpisodeConfig.motor_lag_down_s must be finite and >= 0 s, got {down}")
		if down > 0.0 and not float(self.motor_lag_s) > 0.0:
			raise ValueError("EpisodeConfig.motor_lag_down_s needs motor_lag_s > 0 (a spin-down time on "
			                 "a lag-free plant would be silently inert)")
		if not math.isfinite(floor) or not 0.0 <= floor < 1.0:
			raise ValueError(f"EpisodeConfig.pwm_min must be an idle floor in [0, 1), got {floor}")
		out = {}
		if down > 0.0:
			out["motor_lag_down_s"] = down
		if floor > 0.0:
			out["pwm_min"] = floor
		return out

	def att_ref_kwargs(self) -> dict:
		"""CTRL-17 G5: `att_err_tilt_ref=True` when the tilt reference is armed, else
		empty (byte-identical calls). The position-loop shape rides the Rust
		defaults (omega 1.0, zeta 1.0, max tilt 30°) — the teacher's own loop."""
		ref = str(self.att_err_ref)
		if ref not in ("level", "tilt"):
			raise ValueError(f"EpisodeConfig.att_err_ref must be 'level' or 'tilt', got {ref!r}")
		if ref == "level":
			if self.err_ref_omega() is not None:
				raise ValueError("train_err_ref='teacher' needs att_err_ref='tilt' (LEVEL has no position-loop reference)")
			return {}
		if not self.translation or float(self.max_initial_xy_offset_m) <= 0.0:
			raise ValueError("att_err_ref='tilt' needs translation with max_initial_xy_offset_m > 0 "
			                 "(the stage-2 horizontal channel)")
		w = self.err_ref_omega()   # CTRL-152 option B: absent when fixed (byte-identical)
		out = {"att_err_tilt_ref": True} if w is None else {"att_err_tilt_ref": True, "pos_omega": w}
		if self.track is None and float(self.pos_max_tilt_rad) != 0.5236:   # CTRL-176: a tracking call carries it in track_scorer_kwargs
			out["pos_max_tilt_rad"] = float(self.pos_max_tilt_rad)
		return out

	def airframe_kwargs(self) -> dict:
		"""The af_* kwargs the Rust scorers/trainer take. Empty when no airframe
		is set, which leaves the Rust-side defaults (the synthetic plant) in
		force — that is what keeps untouched callers bit-identical."""
		af = self.airframe
		if af is None:
			return {}
		require_inner_loop(af)
		out = dict(
			af_arm_length=float(af.arm_length), af_k_thrust=float(af.k_thrust),
			af_k_drag=float(af.k_drag),
			af_inertia=[float(x) for x in af.inertia],
			af_gravity=float(af.gravity), af_dt=float(self.dt),
		)
		out.update(self._pid_cascade_kwargs(af))
		return out

	@staticmethod
	def _pid_cascade_kwargs(af: "Airframe") -> dict:
		"""The firmware-sourced PID cascade, converted to SI HERE and nowhere else.

		This is the boundary: `_SiGains.from_firmware` is the only code in the stack that
		sees degrees or actuator counts, and Rust receives rad / rad-per-second / newtons.
		Returns {} when the airframe registers no cascade gains, which makes the Rust side
		keep the legacy hand-tuned single loop — the fallback that holds the
		synthetic-plant parity anchors bit-identical.
		"""
		from wnn.control.pid_firmware import RATE_LPF_CUTOFF_HZ, _SiGains
		try:
			gains = af.gains()
		except KeyError:
			return {}
		if gains.rate is None:
			# HARD REFUSAL (multi-axis spec §5, 12/09/2026). An airframe that registers
			# gains WITHOUT a rate loop (cf2x_urdf's single-loop design) has no
			# firmware cascade to source; silently falling back to the legacy
			# hand-tuned loop would fly a plant/teacher pair nobody accepted (D1:
			# cf2x_urdf DEFERRED, no citable source). Register a cascade or do not
			# fly it — never by accident.
			raise ValueError(
				f"airframe '{af.name}' registers gains with rate=None (single-loop design): "
				"no firmware PID cascade to source, and the legacy hand-tuned loop must "
				"not be substituted silently. Register cascade gains for this airframe "
				"or choose one that has them (cf21_brushless, cf2x_firmware).")
		si = _SiGains.from_firmware(gains, af.k_thrust)
		flat = lambda axes: [
			float(v) for a in axes for v in (a.kp, a.ki, a.kd, a.i_limit)
		]
		return dict(
			af_pid_att=flat(si.attitude), af_pid_rate=flat(si.rate),
			af_pid_out_limit_n=float(si.rate_output_limit_n),
			af_pid_hover_n=float(af.mass * af.gravity / 4.0),
			af_pid_attitude_hz=500.0,   # stabilizer_types.h ATTITUDE_RATE
			af_pid_lpf_hz=float(RATE_LPF_CUTOFF_HZ),
		)

	def cascade_kwargs(self) -> dict:
		"""Just the af_pid_* cascade subset of airframe_kwargs, under the names the
		RESIDUAL scorers take (score_controllers_metal's af_pid_* params, L2 06/08/2026).

		Exists so a residual caller can hand the GPU the SAME cascade the CPU
		AttitudePidFirmware runs — the two-copies-of-one-number risk that the old
		dagger.py::_refuse_cascade_on_residual guard existed to prevent. Empty when the
		airframe registers no cascade, which leaves the kernel on the legacy single-loop
		pid_step (bit-identical to every pre-L2 residual run).
		"""
		af = self.airframe
		if af is None:
			return {}
		require_inner_loop(af)
		return {k: v for k, v in self._pid_cascade_kwargs(af).items()
		        if k.startswith("af_pid_")}

	def sim_kwargs(self) -> dict:
		"""Same plant, under the names the BATCH SCORERS take
		(score_controllers_cpu/metal use bare `arm_length`/`k_thrust`/... while
		the trainer and baseline take `af_*`). Two spellings of one source —
		which is exactly why the airframe lives in a struct instead of being
		typed out at each call site."""
		af = self.airframe
		if af is None:
			return {}
		require_inner_loop(af)
		return dict(
			arm_length=float(af.arm_length), k_thrust=float(af.k_thrust),
			k_drag=float(af.k_drag),
			inertia=[float(x) for x in af.inertia],
			gravity=float(af.gravity),
		)


def refuse_python_abi32_plant(config, site: str) -> None:
	"""ABI 32: the Python per-step loops fly an ATTITUDE-ONLY sim (no translation
	integrator), so the specific-force IMU / rotor drag cannot be honoured there.
	Refuse loudly instead of flying the legacy plant under a real-life recipe —
	the translating paths are all Rust (trainer, scorers, calibration, recorder)."""
	if config is None:
		return
	real_life = ("rotor_drag", "motor_lag_down_s", "pwm_min")  # CTRL-86: + the actuator extras
	# CTRL-87: the training spread lives only on the Rust hosts too.
	if any(getattr(config, k, None) is not None for k in (
			"train_motor_asym_mag", "train_motor_lag_range", "train_mass_jitter", "train_noise_scale",
			"train_motor_asym_range")):
		raise NotImplementedError(f"{site}: the CTRL-87 training spread (train_motor_asym_mag / "
		                          "train_motor_lag_range / train_mass_jitter / train_noise_scale / "
		                          "train_motor_asym_range) is flown by the Rust trainer and scorers only")
	# CTRL-92: the privileged teacher exists only in the Rust trainer.
	if getattr(config, "teacher_privileged", False) or getattr(config, "teacher_drop_infeasible", False):
		raise NotImplementedError(f"{site}: the CTRL-92 privileged teacher (teacher_privileged / "
		                          "teacher_drop_infeasible) is flown by the Rust trainer only")
	# CTRL-89: so is the plant jitter (inertia scale / control latency), stress or training.
	if (float(getattr(config, "inertia_jitter", 0.0) or 0.0) != 0.0 or getattr(config, "control_latency_ms", None) is not None
			or getattr(config, "train_inertia_jitter", None) is not None or getattr(config, "train_latency_ms", None) is not None):
		raise NotImplementedError(f"{site}: the CTRL-89 plant jitter (inertia_jitter / control_latency_ms / "
		                          "train_inertia_jitter / train_latency_ms) is flown by the Rust trainer and scorers only")
	if getattr(config, "imu_specific_force", False) or any(
			float(getattr(config, k, 0.0) or 0.0) > 0.0 for k in real_life):
		raise NotImplementedError(
			f"{site}: the Python per-step loop has no translation integrator, so the ABI-32 "
			"plant (imu_specific_force / rotor_drag / motor_lag_down_s / pwm_min) cannot be "
			"flown here — use the Rust path "
			"(WNN_RUST_DAGGER / the batch scorers), or --imu-inclinometer --no-rotor-drag.")


@dataclass
class EpisodeResult:
	"""Per-episode telemetry returned by run_episode for analysis."""
	cumulative_reward: float
	mean_attitude_error_rad: float
	max_attitude_error_rad: float
	max_omega_norm: float          # peak |omega| during the episode (rad/s)
	steps_completed: int           # < steps_per_episode if early aborted
	diverged: bool                 # True iff sim.is_unstable() fired
	mean_pwm_jerk: float           # mean |pwm[t] - pwm[t-1]| over the episode
	mean_steady_error_rad: float = 0.0  # mean attitude err over the last steady_window_frac of steps
	# --- Transient-speed metrics (how FAST it corrects, not just how well). All
	# times in seconds; diverged episodes get full-duration sentinels (worst case). ---
	rise_time_s: float = 0.0            # time for |err| to first fall to 10% of initial (90% correction)
	settle_time_abs2deg_s: float = 0.0 # first t after which |err| stays < 2° for the rest of the episode
	settle_time_rel5pct_s: float = 0.0 # same, band = 5% of the initial |err|
	itae: float = 0.0                  # Σ t·|err|·dt  (time-weighted abs error; primary transient metric)
	iae: float = 0.0                   # Σ |err|·dt   (integral of abs error)
	ise: float = 0.0                   # Σ err²·dt    (integral of squared error)


def sample_vertical_ics_flat(seed, num_eval: int, ec) -> tuple[list[float], list[float], list[float], list[float]]:
	"""SCOPE C STAGE 1 companion to sample_ics_flat: per-episode vertical initial
	conditions and plant draw — (z0, vz0, collective_cmd_frac, mass_scale).

	SINGLE source of truth for the vertical draw order, for the same reason
	sample_ics_flat is one for attitude: the CPU and Metal paths are only
	interchangeable if both draw in exactly this order.

	Uses its OWN rng stream (seed XOR a fixed salt) rather than extending
	sample_ics_flat's, so enabling the vertical axes cannot shift a single
	attitude initial condition — every banked attitude result stays reproducible
	under a stage-1 build.

	collective_cmd_frac is a FRACTION: the episode's commanded collective is
	hover·(1 + frac). mass_scale multiplies the airframe's nominal mass. Both are
	1.0-neutral at zero jitter. Returns all-neutral lists when translation is off.
	"""
	import numpy as _np
	z0: list[float] = []
	vz0: list[float] = []
	cmd: list[float] = []
	mass: list[float] = []
	if not getattr(ec, "translation", False):
		return ([0.0] * num_eval, [0.0] * num_eval, [0.0] * num_eval, [1.0] * num_eval)
	alt = float(getattr(ec, "max_initial_alt_offset_m", 0.0))
	vzb = float(getattr(ec, "max_initial_vz", 0.0))
	cjit = float(getattr(ec, "collective_cmd_jitter", 0.0))
	mjit = float(getattr(ec, "mass_jitter", 0.0))
	# 0x5AC0... = "vertical" salt; any fixed constant works, it just has to differ
	# from the attitude stream so the two never correlate.
	rng = _np.random.default_rng(int(seed) ^ 0x5AC01D)
	for _ in range(num_eval):
		ep_rng = _np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
		z0.append(float(ep_rng.uniform(-alt, alt)) if alt > 0.0 else 0.0)
		vz0.append(float(ep_rng.uniform(-vzb, vzb)) if vzb > 0.0 else 0.0)
		cmd.append(float(ep_rng.uniform(-cjit, cjit)) if cjit > 0.0 else 0.0)
		mass.append(1.0 + float(ep_rng.uniform(-mjit, mjit)) if mjit > 0.0 else 1.0)
	return (z0, vz0, cmd, mass)


def sample_horizontal_ics_flat(seed, num_eval: int, ec) -> tuple[list[float], list[float]]:
	"""SCOPE C STAGE 2 companion to sample_vertical_ics_flat: per-episode
	horizontal starts (x0, y0), displaced at rest, target = origin.

	Its OWN salted rng stream — distinct from both the attitude stream and the
	vertical one — so arming the horizontal channel cannot shift a single
	existing draw (the same isolation that let stage 1 keep every attitude
	result reproducible). Empty-equivalent (all zeros) when the axis is 0.
	"""
	import numpy as _np
	if not getattr(ec, "translation", False):
		return ([0.0] * num_eval, [0.0] * num_eval)
	xy = float(getattr(ec, "max_initial_xy_offset_m", 0.0))
	if xy <= 0.0:
		return ([0.0] * num_eval, [0.0] * num_eval)
	# 0x40812 = "horizontal" salt; only has to differ from the attitude and
	# vertical (0x5AC01D) streams.
	rng = _np.random.default_rng(int(seed) ^ 0x40812)
	x0: list[float] = []
	y0: list[float] = []
	for _ in range(num_eval):
		ep_rng = _np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
		x0.append(float(ep_rng.uniform(-xy, xy)))
		y0.append(float(ep_rng.uniform(-xy, xy)))
	return (x0, y0)


def sample_ics_flat(seed, num_eval: int, ec, active_axes=None) -> tuple[list[float], list[float]]:
	"""Sample num_eval initial conditions as FLAT (q0, omega0) lists for the
	GPU rollout kernel. SINGLE source of truth for the RNG draw order — the
	CPU path (_sample_initial_state per episode) and the Metal path
	(score_controllers_metal) are only interchangeable if every caller draws
	ICs in exactly this order. Was duplicated in control/evaluator.py and
	control/ga_memory.py (parity by convention only).

	active_axes (H4): override the per-episode axis mask (else ec.active_axes,
	else full 3-axis). The in-search curriculum eval passes the per-gen mask here."""
	import numpy as _np
	aa = active_axes if active_axes is not None else getattr(ec, "active_axes", (True, True, True))
	rng = _np.random.default_rng(seed)
	q0: list[float] = []
	omega0: list[float] = []
	for _ in range(num_eval):
		ep_rng = _np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
		q, om = _sample_initial_state(
			ep_rng, ec.max_initial_tilt_rad, ec.max_initial_yaw_rad,
			ec.max_initial_body_rate, ec.max_initial_yaw_rate, aa,
		)
		q0 += [float(x) for x in q]
		omega0 += [float(x) for x in om]
	return q0, omega0


def _sample_initial_state(
	rng: np.random.Generator,
	max_tilt: float,
	max_yaw: float,
	max_body_rate: float,
	max_yaw_rate: float,
	active_axes: tuple[bool, bool, bool] = (True, True, True),
) -> tuple[tuple[float, float, float, float], tuple[float, float, float]]:
	"""Sample (initial_q, initial_omega) within the per-config bounds.

	H4 axis curriculum: an inactive axis has its initial tilt AND body rate zeroed.
	We DRAW always (then zero) so all-axes-active stays RNG-identical to pre-H4."""
	# Tilt: sample uniform in roll/pitch up to max_tilt, and yaw in a
	# bounded range (NOT -π to π) because target attitude is also a small
	# range and we don't want yaw error to dominate the rollout.
	r = float(rng.uniform(-max_tilt, max_tilt))
	p = float(rng.uniform(-max_tilt, max_tilt))
	y = float(rng.uniform(-max_yaw, max_yaw))
	roll = r if active_axes[0] else 0.0
	pitch = p if active_axes[1] else 0.0
	yaw = y if active_axes[2] else 0.0
	q = _euler_to_quat_xyz(roll, pitch, yaw)
	ox = float(rng.uniform(-max_body_rate, max_body_rate))
	oy = float(rng.uniform(-max_body_rate, max_body_rate))
	oz = float(rng.uniform(-max_yaw_rate, max_yaw_rate))
	omega = (
		ox if active_axes[0] else 0.0,
		oy if active_axes[1] else 0.0,
		oz if active_axes[2] else 0.0,
	)
	return q, omega


# Type alias: action_fn takes (gyro, accel, target_rpy, q) → 4 motor PWMs.
# WnnController.step takes (gyro, accel, target_attitude) but doesn't see q.
# PID needs q for attitude error. We pass both to the action_fn so the runner
# is agnostic to which controller is being evaluated.
ActionFn = Callable[
	[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float]],
	tuple[float, float, float, float],
]


def run_episode(
	action_fn: ActionFn,
	sim: AttitudeSim,
	config: EpisodeConfig,
	target_attitude_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
	rng: np.random.Generator | None = None,
) -> EpisodeResult:
	"""Run one episode and return per-step + cumulative metrics.

	Args:
		action_fn:        callable that computes per-step motor PWMs. Signature:
		                  (gyro, accel, target_rpy, q) → (pwm0, pwm1, pwm2, pwm3).
		                  PID + WNN controllers wrap differently; the runner
		                  stays agnostic.
		sim:              AttitudeSim instance (will be reset).
		config:           EpisodeConfig.
		target_attitude_rpy: target (roll, pitch, yaw) in radians. Default is level.
		rng:              optional numpy RNG for reproducible initial conditions.

	Returns:
		EpisodeResult with cumulative_reward + per-episode telemetry.
	"""
	if rng is None:
		rng = np.random.default_rng()

	# Target quaternion for attitude_error comparisons.
	target_q = _euler_to_quat_xyz(*target_attitude_rpy)

	# Sample + apply initial conditions.
	init_q, init_omega = _sample_initial_state(
		rng,
		config.max_initial_tilt_rad,
		config.max_initial_yaw_rad,
		config.max_initial_body_rate,
		config.max_initial_yaw_rate,
		getattr(config, "active_axes", (True, True, True)),
	)
	sim.reset(q=list(init_q), omega=list(init_omega))
	refuse_python_abi32_plant(config, "run_episode")
	# AXIS F: arm (or clear) the motor lag from the config, every episode, so a
	# sim shared across configs cannot carry a stale lag — the disturbance idiom
	# below. set_motor_lag(0.0) on a fresh reset is a no-op (filter already clear).
	sim.set_motor_lag(float(getattr(config, "motor_lag_s", 0.0)))

	# W2: arm this episode's weather (per-episode seed drawn from the episode
	# rng AFTER the IC draw — see apply_disturbance). Clear when the config has
	# none so a sim shared across configs can't carry stale weather.
	dist = getattr(config, "disturbance", None)
	if dist is not None:
		apply_disturbance(sim, dist, rng)
	else:
		sim.clear_disturbance()

	cumulative = 0.0
	sum_err = 0.0
	max_err = 0.0
	max_omega = 0.0
	prev_pwm: Optional[tuple[float, float, float, float]] = None
	sum_jerk = 0.0
	jerk_count = 0
	diverged = False
	steps_done = 0
	# Steady-state window: last steady_window_frac of FULL steps (matches the Metal
	# kernel's `t >= ceil(steps * 0.80)`). Isolates the residual offset (I metric).
	tail_start = math.ceil(config.steps_per_episode * (1.0 - config.steady_window_frac))
	tail_sum_err = 0.0
	tail_cnt = 0

	# Transient-speed tracking. initial_err/band_rel are set on step 0; sentinels
	# default to the FULL intended duration so "never rose/settled" scores worst.
	full_duration_s = config.steps_per_episode * config.dt
	initial_err: Optional[float] = None
	band_rel = 0.0
	band_abs = math.radians(2.0)
	rise_time_s = full_duration_s
	rise_done = False
	last_exc_abs = 0.0                  # time+dt of last step with |err| ≥ 2° band
	last_exc_rel = 0.0                  # time+dt of last step with |err| ≥ 5%-of-initial band
	itae = 0.0
	iae = 0.0
	ise = 0.0

	for step_idx in range(config.steps_per_episode):
		if sim.is_unstable():
			diverged = True
			break

		gyro, accel = sim.read_imu()
		q = sim.quaternion

		pwm = action_fn(gyro, accel, target_attitude_rpy, q)

		# Apply action to sim.
		sim.step(list(pwm))

		# Compute reward components.
		attitude_err = sim.attitude_error(target_q)
		jerk = 0.0
		if prev_pwm is not None:
			dx = pwm[0] - prev_pwm[0]
			dy = pwm[1] - prev_pwm[1]
			dz = pwm[2] - prev_pwm[2]
			dw = pwm[3] - prev_pwm[3]
			jerk = dx * dx + dy * dy + dz * dz + dw * dw
			sum_jerk += math.sqrt(jerk)
			jerk_count += 1
		prev_pwm = pwm

		reward = compute_reward(
			attitude_err,
			motor_command_jerk=jerk,
			mono_violations=0,
			lambda_smooth=config.lambda_smooth,
			lambda_mono=config.lambda_mono,
		)
		cumulative += reward
		sum_err += attitude_err
		if step_idx >= tail_start:
			tail_sum_err += attitude_err
			tail_cnt += 1

		# --- Transient-speed metrics (single pass) ---
		t_s = step_idx * config.dt
		if initial_err is None:
			initial_err = attitude_err
			band_rel = 0.05 * initial_err
		# Integral-of-error family (rectangle rule); ITAE weights late error by time.
		iae += attitude_err * config.dt
		ise += attitude_err * attitude_err * config.dt
		itae += t_s * attitude_err * config.dt
		# Rise time: first moment the error is knocked down to 10% of its initial value.
		if (not rise_done) and attitude_err <= 0.10 * initial_err:
			rise_time_s = t_s
			rise_done = True
		# Settling: remember the last time we were OUTSIDE each band → settle = last excursion + dt.
		if attitude_err >= band_abs:
			last_exc_abs = t_s + config.dt
		if attitude_err >= band_rel:
			last_exc_rel = t_s + config.dt
		if attitude_err > max_err:
			max_err = attitude_err
		omega = sim.angular_velocity
		om_norm = math.sqrt(omega[0]**2 + omega[1]**2 + omega[2]**2)
		if om_norm > max_omega:
			max_omega = om_norm
		steps_done = step_idx + 1

		if config.abort_attitude_error_rad is not None and attitude_err > config.abort_attitude_error_rad:
			break

	mean_err = sum_err / max(steps_done, 1)
	mean_jerk = sum_jerk / max(jerk_count, 1) if jerk_count > 0 else 0.0
	# Diverged before the tail window → no settled samples; fall back to the
	# whole-episode mean (mirrors the kernel's fallback).
	mean_steady = (tail_sum_err / tail_cnt) if tail_cnt > 0 else mean_err
	# Transient times: a diverged episode never settles → force worst-case
	# sentinels so it can't score "faster" than a controller that simply never
	# tightened (its error blows up LATE, which would fool last-excursion).
	if diverged:
		rise_time_s = full_duration_s
		settle_abs = full_duration_s
		settle_rel = full_duration_s
	else:
		settle_abs = min(last_exc_abs, full_duration_s)
		settle_rel = min(last_exc_rel, full_duration_s)
	return EpisodeResult(
		cumulative_reward=cumulative,
		mean_attitude_error_rad=mean_err,
		max_attitude_error_rad=max_err,
		max_omega_norm=max_omega,
		steps_completed=steps_done,
		diverged=diverged,
		mean_pwm_jerk=mean_jerk,
		mean_steady_error_rad=mean_steady,
		rise_time_s=rise_time_s,
		settle_time_abs2deg_s=settle_abs,
		settle_time_rel5pct_s=settle_rel,
		itae=itae,
		iae=iae,
		ise=ise,
	)


def make_pid_action_fn(pid) -> ActionFn:
	"""Adapter from AttitudePID to ActionFn signature.

	AttitudePID.step takes (q, gyro, target_rpy). The runner provides q in the
	last positional arg.
	"""
	def fn(gyro, accel, target_rpy, q):
		return pid.step(q, gyro, target_rpy)
	return fn


def make_wnn_action_fn(controller: WnnController) -> ActionFn:
	"""Adapter from WnnController to ActionFn signature."""
	def fn(gyro, accel, target_rpy, q):
		return tuple(controller.step(list(gyro), list(accel), list(target_rpy)))
	return fn


def _clip01(x: float) -> float:
	return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _clamps_tuple(clamp_per_motor: "tuple[float, ...] | float", num_motors: int) -> tuple[float, ...]:
	return (tuple(clamp_per_motor) if isinstance(clamp_per_motor, (tuple, list))
	        else (float(clamp_per_motor),) * num_motors)


def _neutral_decode(memory_mode: "str | None" = None) -> float:
	"""Untrained-cell decode anchor from the wheel, derived from the cell
	semantics — QUAD empty→0.75, TERNARY→0.5 (PLN convention), BINARY→0.5
	(antagonist-pair effective neutral). None → the QUAD default (back-compat;
	callers with a ControllerSpec should pass spec.memory_mode). ABI 12."""
	if memory_mode is None:
		from wnn.control._accel import NEUTRAL_DECODE
		return float(NEUTRAL_DECODE)
	from wnn.control._accel import neutral_decode_for_mode
	from wnn.control.evaluator import ControllerSpec
	mode_int = ControllerSpec.MEMORY_MODES[memory_mode.upper()]
	return float(neutral_decode_for_mode(mode_int))


def compose_residual(
	base_pwm, wnn_out, residual_scale: float,
	clamp_per_motor: "tuple[float, ...] | float", num_motors: int = 4,
	neutral: "float | None" = None,
) -> tuple[float, ...]:
	"""E5 residual hybrid composition (the SINGLE source of truth, shared by the
	deployed action_fn AND residual-DAGGER so they can't diverge):

	`pwm[m] = clip01( base_pwm[m] + clamp( (wnn_out[m] − neutral)·scale ) )`.

	`neutral` defaults to the wheel's NEUTRAL_DECODE — what an UNTRAINED
	(EMPTY) cell actually decodes to (0.75 under QUAD; the pre-ABI-11
	hardcoded 0.5 was WRONG and composed a hidden +clamp offset), so the
	residual is exactly 0 before training — an untrained hybrid IS the
	analytic baseline."""
	n = _neutral_decode() if neutral is None else neutral
	clamps = _clamps_tuple(clamp_per_motor, num_motors)
	out = []
	for m in range(num_motors):
		r = (wnn_out[m] - n) * residual_scale
		c = clamps[m]
		r = c if r > c else (-c if r < -c else r)
		out.append(_clip01(base_pwm[m] + r))
	return tuple(out)


def residual_train_target(
	expert_pwm, base_pwm, residual_scale: float,
	clamp_per_motor: "tuple[float, ...] | float", num_motors: int = 4,
	neutral: "float | None" = None,
) -> list[float]:
	"""Inverse of `compose_residual`: the WNN-output-space target that makes the
	learned residual reproduce `clamp(expert_pwm − base_pwm)`. Train the WNN cells
	toward `neutral + r/scale` so that `(out − neutral)·scale == r` at deployment. The
	clamp is applied to the TARGET too, so the WNN never chases authority it can't
	express — the residual-DAGGER teacher for closing 84→99.8 (expert = PID+).
	`neutral` defaults to the QUAD wheel constant; mode-aware callers pass the
	controller's own `.neutral_decode` (ABI 12)."""
	clamps = _clamps_tuple(clamp_per_motor, num_motors)
	n = _neutral_decode() if neutral is None else neutral
	tgt = []
	for m in range(num_motors):
		r = expert_pwm[m] - base_pwm[m]
		c = clamps[m]
		r = c if r > c else (-c if r < -c else r)
		tgt.append(_clip01(n + r / residual_scale))
	return tgt


def make_residual_action_fn(
	baseline_fn: ActionFn,
	residual_controller: WnnController,
	residual_scale: float = 1.0,
	clamp_per_motor: "tuple[float, ...] | float" = 0.2,
	num_motors: int = 4,
) -> ActionFn:
	"""E5 residual hybrid deployed action (see .claude/plans/e5_residual_hybrid.md):
	`action = clip01(baseline(err) + clamp(scale·(wnn − 0.5)))` via
	`compose_residual`. The analytic `baseline_fn` (PD / stock-PID) carries the
	bulk action; the learned WNN adds only the clamped residual (the integral
	action PD lacks). `clamp_per_motor` = the learn-the-clamp authority knob."""
	# Mode-derived anchor from the controller itself (ABI 12; = the wheel's
	# NEUTRAL_DECODE under QUAD, 0.5 under TERNARY/BINARY).
	neutral = float(residual_controller.neutral_decode)
	def fn(gyro, accel, target_rpy, q):
		base = baseline_fn(gyro, accel, target_rpy, q)
		res_raw = residual_controller.step(list(gyro), list(accel), list(target_rpy))
		return compose_residual(base, res_raw, residual_scale, clamp_per_motor, num_motors,
		                        neutral=neutral)
	return fn


def fitness_function(
	action_fn: ActionFn,
	sim: AttitudeSim,
	config: EpisodeConfig,
	num_episodes: int = 30,
	seed: int = 0,
) -> tuple[float, dict]:
	"""Average cumulative reward across `num_episodes` random initial conditions.

	Used as the GA's fitness signal. Reuses the existing GA pipeline in
	`src/wnn/ram/experiments/` — this function plugs into wherever the
	IDS pipeline currently computes per-genome fitness from a dataset.

	Returns:
		(mean_reward, metrics_dict): metrics_dict has aggregate stats matching
		the controller-specific JSON schema we'll write into
		`test_summaries.threshold_metadata`.
	"""
	rng = np.random.default_rng(seed)
	results: list[EpisodeResult] = []
	for ep_idx in range(num_episodes):
		# Sub-RNG per episode so each is reproducible from (seed, ep_idx).
		ep_rng = np.random.default_rng(rng.integers(0, 2**32 - 1))
		res = run_episode(action_fn, sim, config, rng=ep_rng)
		results.append(res)

	rewards = np.array([r.cumulative_reward for r in results])
	mean_errs = np.array([r.mean_attitude_error_rad for r in results])
	steady_errs = np.array([r.mean_steady_error_rad for r in results])
	max_errs = np.array([r.max_attitude_error_rad for r in results])
	steps_done = np.array([r.steps_completed for r in results])
	diverged_count = sum(1 for r in results if r.diverged)
	steady_threshold_rad = math.radians(5.0)
	stable_count = sum(
		1 for r in results
		if (not r.diverged) and r.mean_attitude_error_rad <= steady_threshold_rad
	)

	metrics = {
		"num_episodes": num_episodes,
		"mean_reward": float(rewards.mean()),
		"std_reward": float(rewards.std()),
		"min_reward": float(rewards.min()),
		"max_reward": float(rewards.max()),
		"mean_attitude_error_rad": float(mean_errs.mean()),
		"mean_attitude_error_deg": float(math.degrees(mean_errs.mean())),
		"mean_steady_error_deg": float(math.degrees(steady_errs.mean())),
		"mean_max_attitude_error_rad": float(max_errs.mean()),
		"mean_steps_completed": float(steps_done.mean()),
		"diverged_rate": diverged_count / num_episodes,
		"stable_rate": stable_count / num_episodes,
	}
	return float(rewards.mean()), metrics


__all__ = [
	"DisturbanceConfig",
	"EpisodeConfig",
	"EpisodeResult",
	"ActionFn",
	"apply_disturbance",
	"run_episode",
	"make_pid_action_fn",
	"make_wnn_action_fn",
	"fitness_function",
]
