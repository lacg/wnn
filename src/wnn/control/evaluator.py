"""ControllerEvaluator — mirror of IDSEvaluator for the controller pipeline.

Same role: given a "genome" (architecture + connectivity + learned cells),
evaluate it on a held-out set of test episodes and return metrics. The
worker dispatches `architecture_type='controller'` flows here instead of
IDSEvaluator.

A "genome" for the controller is:
  - (state_neurons, state_bits_per_neuron, output_bits_per_neuron):
    shape parameters that come from the grid_search / ga_neurons phases.
  - state_connections, output_connections: which input bits each neuron
    addresses. Same role as IDS connections — evolved by the GA.
  - thresholds: per-feature thermometer thresholds (NUM_FEATURES *
    bits_per_feature floats). Either fitted from sim rollouts at
    evaluator init (preferred) or supplied externally.
  - state_cells, output_cells: trained cell values. The trainer
    (BPTT/EDRA) writes these. For an untrained genome the cells are
    empty (default WEAK_FALSE) and the controller emits its default
    PWM=0.75 from Strategy 5.

The evaluator is reproducible via a seed: every episode uses an RNG
derived deterministically from (seed, episode_idx).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from wnn.control._accel import AttitudeSim, WnnController
from wnn.ram.quantile_cuts import uniform_quantile_cuts

from .feature_layout import (ROLL_PITCH_RATE_FEATURES, TILT_ERROR_FEATURES, YAW_ERROR_FEATURES,
                             YAW_INTEGRAL_DENSE_FEATURES, YAW_INTEGRAL_FEATURES, YAW_LEAD_FEATURES,
                             YAW_PROPORTIONAL_FEATURES, YAW_RATE_FEATURES,
                             feature_layout, outer_twins_kw, pos_err_xy_i_kw, thrust_err_kw)
from .threshold_calibration import CalibrationFit, ThresholdCalibration
from .thrust_err import THRUST_ERR_ROW, thrust_err_cuts
from .pid import AttitudePID, AttitudePIDConfig
from .training import (
	EpisodeConfig,
	fitness_function,
	make_pid_action_fn,
	make_wnn_action_fn,
)


# Layout constants matching controller.rs NUM_FEATURES = 9
NUM_FEATURES = 9

# DAGGER teacher name → RewardGatedConfigPacked integer id (dagger_train.rs).
_TEACHER_IDS = {"pid": 0, "lqr": 1, "mpc": 2, "lqi": 3, "mpcof": 4}
# D0: RewardGatedConfig.teacher_hover_mode → RewardGatedConfigPacked.teacher_hover_mode
# (dagger_train.rs TEACHER_HOVER_LEGACY / TEACHER_HOVER_DERIVED).
_TEACHER_HOVER_MODES = {"legacy": 0, "derived": 1}


def _dist_packed_fields(rg) -> tuple:
	"""W2: the 12 disturbance args for RewardGatedConfigPacked, read from
	rg.episode_config.disturbance (a training.DisturbanceConfig). None →
	disabled defaults (the packed config's own defaults = pre-W2 behavior).

	Returns (enabled, tau_bias, gust_sigma, gust_tau_c, motor_asym,
	gyro_sigma, gyro_bias_walk, accel_sigma, dropout_prob, dropout_len_steps,
	obs_delay_steps, torque_scale_jitter) — the last 4 are the W2.4 D5/D6/D7
	levers (0 = exactly-off). The per-EPISODE motor-asymmetry magnitude
	(motor_asym_mag) travels separately — _train_asym_kwargs — and since ABI 38
	(Luiz 06/11/2026, "train the same way, asymmetric") the batched Rust trainer
	DRAWS it per training episode with the scorer's distribution
	(controller::train_motor_asym). Until ABI 37 the batched trainer flew the
	FIXED multipliers only — an effectively symmetric plant while every scorer
	pool flew a ±mag airframe (a W2 implementation shortcut, 59c824c6, never a
	design decision)."""
	return _dist_packed_fields_ec(getattr(rg, "episode_config", None))


def _train_asym_kwargs(ec, priv: bool = True) -> dict:
	"""ABI 38: the per-episode training motor-asymmetry magnitude for a
	RewardGatedConfigPacked — every training host (DAgger, per-round eval,
	calibration sampler, MEMORY recorder) draws base·(1 + U(−mag, +mag)) per
	episode from it. 0.0 (no disturbance, or motor_asym_mag 0) ⇒ the ABI-37
	trainer bit for bit.

	CTRL-87 (ABI 68): the TRAINING spread rides here too, so every training host
	gets it from one place — the wear magnitude is EpisodeConfig.train_asym_mag()
	(--train-motor-asym-mag, else the preset's) and the per-episode plant-lag range
	(--train-motor-lag-range) is `train_motor_lag_range=` (absent when off: the
	ABI-66 config, byte-identical)."""
	d = getattr(ec, "disturbance", None)
	if d is None:
		return {"dist_motor_asym_mag": 0.0}
	mag = ec.train_asym_mag() if hasattr(ec, "train_asym_mag") else float(d.motor_asym_mag)
	lag = ec.train_lag_kwargs() if hasattr(ec, "train_lag_kwargs") else {}
	# CTRL-89 (ABI 70): the training plant jitter (inertia / latency), absent when off.
	jit = ec.train_jitter_kwargs() if hasattr(ec, "train_jitter_kwargs") else {}
	# CTRL-92 (ABI 72): the privileged teacher (a TRAINING-host switch), absent when off.
	# priv=False: a reference rollout flown by a teacher with no privileged law (the PID-flown
	# calibration sampler) — the switch belongs to the mpcof DAgger teacher only.
	pk = ec.teacher_priv_kwargs() if (priv and hasattr(ec, "teacher_priv_kwargs")) else {}
	# CTRL-100 (ABI 75): the STUDENT's position sensor in every training host, absent when off.
	ps = ec.pos_sensor_kwargs() if hasattr(ec, "pos_sensor_kwargs") else {}
	# CTRL-101 (ABI 78): the TRAIN reference mix + the D5 tilt clamp, absent when off.
	trk = ec.track_train_kwargs() if hasattr(ec, "track_train_kwargs") else {}
	# ABI 89: the T/W-tail training mix (a TRAINING-host sampler; no scorer reads it), absent when off.
	twt = ec.tw_tail_kwargs() if hasattr(ec, "tw_tail_kwargs") else {}
	# CTRL-152 (ABI 97): the TEACHER's position-loop omega_n (every training host flies it; no scorer reads it).
	tpo = ec.teacher_pos_omega_kwargs() if hasattr(ec, "teacher_pos_omega_kwargs") else {}
	return {"dist_motor_asym_mag": float(mag), **lag, **jit, **pk, **ps, **trk, **twt, **tpo}


def train_asym_token(ec) -> str:
	"""Provenance token for the training plant's motor asymmetry: 'per_episode'
	(±mag drawn every training episode, ABI 38), 'fixed' (weather on, mag 0) or
	'off' (no disturbance). CTRL-87: the mag is the TRAINING one (--train-motor-asym-mag)."""
	d = getattr(ec, "disturbance", None)
	if d is None:
		return "off"
	mag = ec.train_asym_mag() if hasattr(ec, "train_asym_mag") else float(d.motor_asym_mag)
	return f"per_episode:{mag:g}" if mag > 0.0 else "fixed"


def train_jitter_token(ec) -> str:
	"""CTRL-89 provenance: 'inertia:<j>' and/or 'latency:<lo>,<hi>ms' under --train-inertia-jitter
	/ --train-latency-range, else '' (not printed: every pre-CTRL-89 line is unchanged)."""
	j = getattr(ec, "train_inertia_jitter", None)
	r = getattr(ec, "train_latency_ms", None)
	parts = ([f"inertia:{float(j):g}"] if j is not None else []) + (
		[f"latency:{float(r[0]):g},{float(r[1]):g}ms"] if r is not None else [])
	return "+".join(parts)


def train_plant_token(ec) -> str:
	"""Golden-cell training ranges (ABI 70) provenance: 'mass:<m>', 'noise:x<k>' and/or
	'asym:<lo>,<hi>' under --train-mass-jitter / --train-noise-scale / --train-motor-asym-range,
	else '' (not printed: every earlier line is unchanged)."""
	m = getattr(ec, "train_mass_jitter", None)
	k = getattr(ec, "train_noise_scale", None)
	r = getattr(ec, "train_motor_asym_range", None)
	parts = (([f"mass:{float(m):g}"] if m is not None else []) + ([f"noise:x{float(k):g}"] if k is not None else [])
	         + ([f"asym:{float(r[0]):g},{float(r[1]):g}"] if r is not None else []) + _tw_tail_part(ec))
	return "+".join(parts)


def teacher_omega_token(ec) -> str:
	"""CTRL-152 provenance: 'teacher_pos_omega:<w>' under --teacher-pos-omega, else '' (not printed)."""
	w = getattr(ec, "teacher_pos_omega", None)
	return "" if w is None else f"teacher_pos_omega:{float(w):g}"


def _tw_tail_part(ec) -> list:
	"""ABI 89 provenance: ['twtail:<p_lo>,<lo>,<p_hi>,<hi>'] under --train-tw-tail-mix, else []."""
	t = getattr(ec, "train_tw_tail", None)
	return [] if t is None else ["twtail:" + ",".join(f"{float(x):g}" for x in t)]


def teacher_priv_token(ec) -> str:
	"""CTRL-92 provenance: 'privileged' / 'privileged+drop_infeasible' under --teacher-privileged
	[--teacher-drop-infeasible], else '' (not printed: every earlier line is unchanged)."""
	if not getattr(ec, "teacher_privileged", False):
		return ""
	return "privileged" + ("+drop_infeasible" if getattr(ec, "teacher_drop_infeasible", False) else "")


def train_lag_token(ec) -> str:
	"""CTRL-87 provenance: 'uniform:<lo>,<hi>' under --train-motor-lag-range, else '' (the
	token is then not printed: every pre-CTRL-87 line is unchanged)."""
	r = getattr(ec, "train_motor_lag_range", None)
	return "" if r is None else f"uniform:{float(r[0]):g},{float(r[1]):g}"


def _dist_packed_fields_ec(ec) -> tuple:
	"""_dist_packed_fields for a bare EpisodeConfig (the reference rollouts —
	calibration sampler, MEMORY recorder — have no RewardGatedConfig).

	Every caller is a TRAINING host, so it reads the training disturbance
	(EpisodeConfig.search_disturbance(): --train-noise-scale / --train-motor-asym-range /
	--train-motor-asym-mag applied; the preset object itself when none is set)."""
	d = ec.search_disturbance() if hasattr(ec, "search_disturbance") else getattr(ec, "disturbance", None)
	if d is None:
		return (False, [0.0, 0.0, 0.0], 0.0, 0.1, [1.0, 1.0, 1.0, 1.0], 0.0, 0.0, 0.0,
		        0.0, 0, 0, 0.0)
	return (
		True,
		[float(x) for x in d.tau_bias],
		float(d.gust_sigma),
		float(d.gust_tau_c),
		[float(x) for x in d.motor_asym],
		float(d.gyro_sigma),
		float(d.gyro_bias_walk),
		float(d.accel_sigma),
		float(d.dropout_prob),
		int(d.dropout_len_steps),
		int(d.obs_delay_steps),
		float(d.torque_scale_jitter),
	)


def _rust_dagger_enabled() -> bool:
	"""Native Rust reward-gated DAGGER training is the DEFAULT (opt-OUT).

	It runs the whole rollout+train loop in Rust (Rayon-parallel across genomes,
	~3× faster with cores) AND computes the motor-jerk + monotonicity-violation
	fitness metrics that the Python reference path drops. The Python path
	(reward_gated_train) is a slow, single-genome reference/parity fallback — it
	is NOT what you want by default. Set WNN_RUST_DAGGER=0/off/false/no to force
	it for parity tests or debugging.

	Flipped from opt-in → opt-out 01/06/2026: the path was gated for validation
	when added (29/05), parity was confirmed (test_controller_gpu_parity /
	_solver_parity), but the default was never flipped — so every default run was
	slow and silently ignored weight_jerk/weight_mono."""
	import os
	return os.environ.get("WNN_RUST_DAGGER", "1").strip().lower() not in ("0", "false", "off", "no")


@dataclass
class ControllerSpec:
	"""Shape/architecture of a controller — the equivalent of IDS's
	(neurons, bits) genome but extended for the controller-specific
	layers + window."""
	num_motors: int = 4
	levels_per_motor: int = 256
	bits_per_feature: int = 8
	input_window_k: int = 4

	# State layer
	state_neurons: int = 200
	state_bits_per_neuron: int = 18

	# Output layer (one neuron per motor × level)
	output_bits_per_neuron: int = 18

	# Delta-control: output decodes to a per-step PWM delta (accumulated),
	# not an absolute throttle. Untrained → hold (stable bootstrap). See
	# project_controller_state. delta_max is the per-step clamp.
	delta_control: bool = False
	delta_max: float = 0.1
	# Leaky integrator (delta mode): accumulator deviation from hover decays by
	# delta_leak each step. 1.0 = pure integrator (can run away); <1.0 bounds the
	# steady-state offset to delta/(1-leak).
	delta_leak: float = 1.0
	# Non-uniform delta alphabet (09/08/2026): |t|^gamma before scaling. Same range,
	# neutral, level count and footprint — resolution CONCENTRATED near zero where
	# the hold/steady window lives, coarser near full authority where the transient
	# dominates and precision is worthless. 1.0 = the original piecewise-linear map
	# (bit-identical; Rust/Metal short-circuit gamma==1). The cheap alternative to
	# raising `levels`, which the alphabet probe showed costs 3x cells for an
	# unreliable gain.
	delta_gamma: float = 1.0
	# DAgger LABEL SCALE (08/09/2026). The live trainer labels the output layer
	# with the teacher's ABSOLUTE pwm, floored to the 1/levels antagonist grid,
	# so any teacher deviation under one grid step (0.0625 pwm at L=16) reads as
	# "neutral" — mpcof spends ~85% of an episode there, hold regime included.
	# s widens the deviation before flooring (decoded = neutral + s·(p − neutral));
	# pair with delta_max/s to keep the loop gain 2·delta_max/(1−leak) and the
	# dead zone shrinks s× at the same cells and alphabet. 1.0 = legacy, bit-identical.
	delta_label_scale: float = 1.0
	# TRUE-DELTA DAGGER LABEL (08/09/2026). The live trainer labels the DELTA the
	# teacher's target needs from the accumulator step() adds to (recorded per
	# step at rollout), encoded on the delta alphabet — no absolute-space dead
	# zone. The label then depends on the accumulator: pair with obs_pwm.
	# sn=0 only. False = legacy absolute label, bit-identical.
	dagger_label_delta: bool = False

	# H2 observation features (18/06/2026): append error/integral features to the
	# 9 raw sensors. num_features = 9 + tilt_p + tilt_i + 3·peraxis_p + 3·peraxis_i.
	# All-off (default) ⇒ 9 features ⇒ identical to pre-H2. "_p" = the error itself
	# (proportional perception), "_i" = its leaky integral (the steady-state killer).
	obs_tilt_p: bool = False      # tilt-to-vertical error (gravity ref, accel-only)
	obs_tilt_i: bool = False      # leaky integral of the tilt error
	obs_peraxis_p: bool = False   # roll/pitch/yaw error (3 features, or 2 if yaw dropped)
	obs_peraxis_i: bool = False   # leaky integrals of the 3-axis error (3 features, or 2 if yaw dropped)
	# When False, per-axis features push only roll+pitch (gravity-observable from accel)
	# and DROP yaw, whose dead-reckoned (gyro-z) estimate drifts and poisons control.
	# Default True = original 3-axis behaviour (parity anchor).
	obs_peraxis_yaw: bool = True
	# obs_pwm: expose the RAW throttle accumulator (current pwm, num_motors feats) —
	# the DIRECT fix for delta-mode's hidden state (∫error via obs_tilt_i is only a
	# proxy that decorrelates in the untrained regime; confirmed insufficient 18/06).
	obs_pwm: bool = False
	# Yaw-anchor (Phase A, 26/06): a CLEAN scalar yaw-error channel — NOT via obs_peraxis
	# (which degenerates on roll/pitch atan2 at large tilt). obs_yaw_err = proportional
	# (target_yaw − anchored heading); obs_yaw_err_i its leaky integral. When either is on,
	# the controller is yaw-anchored: yaw_heading seeds to the episode's true initial yaw
	# (from q0) and integrates with dt → an absolute yaw reference for the 4–6° SOFT band.
	obs_yaw_err: bool = False
	obs_yaw_err_i: bool = False
	# L1 (06/08): the mpcof teacher's disturbance observer, moved into the student.
	# dhat_b = the plant's control effectiveness [b_roll,b_pitch,b_yaw] from
	# ram_controller.calibrate_control_gains (NEVER re-derived in Python). None = OFF,
	# which is the parity anchor for every pre-L1 run. When set, +3 features carrying
	# the estimated external angular acceleration — the term the D2 decomposition
	# showed the student cannot otherwise observe (docs/hold_floor_levers_spec.md).
	dhat_b: "tuple[float, float, float] | None" = None
	dhat_l_gain: float = 0.05
	# OUTPUT-SIDE disturbance observer (10/08/2026). L1 fed d̂ to the student as an
	# INPUT and lost 4/4 — a quantized LUT cannot learn to subtract a continuous
	# bias. mpcof does not learn it either: it computes u = policy − clamp(d̂/b) in
	# f64 downstream of the policy, which is why it posts 0.00±0.00 steady. This
	# moves that line into the student's actuator path. Requires dhat_b (the plant
	# gains) to be set; the LUT itself is unchanged. ~6 flops/axis/step.
	dhat_ff: bool = False
	dhat_ff_clamp: float = 0.30     # observer gain (teacher default)
	# SCOPE C STAGE 1 (13/08): the vertical channel — canonical order LAST, so every
	# pre-stage-1 layout is unchanged when these are off (docs/scope_c_full_controller_spec.md).
	# obs_collective_cmd is what makes the controller COMPOSABLE: any outer loop
	# (including pybullet's DSLPID) can hand it a collective. Mass and gravity are
	# never features — they are randomized PLANT parameters (Luiz, 12/08).
	obs_collective_cmd: bool = False
	obs_alt_err: bool = False
	obs_vz: bool = False
	# SCOPE C STAGE 2 (14/08): the horizontal channel. Each flag carries BOTH
	# axes — x and y are the same physics rotated 90° on a symmetric quad, so a
	# one-axis controller would be an artifact (decision 5, chunk-B/C doc).
	obs_pos_err_xy: bool = False
	obs_vel_xy: bool = False
	# ABI 32 (31/10/2026): the attitude features (tilt / per-axis roll-pitch) read
	# a Mahony estimate (kp 2.0, ki 0.1 — the rivals' TeacherFeed defaults, warm-
	# started from the episode's initial attitude like them) instead of the raw
	# accelerometer. Needed under the specific-force IMU, where the accelerometer
	# carries no tilt. Changes feature VALUES, not the layout (num_features).
	obs_att_estimator: bool = False
	# CTRL-46 (ABI 46, --obs-att-bias-pred): +2 features at the layout tail — the
	# onboard predictor of THAT estimator's specific-force bias (att_bias_pred.rs),
	# driven only by the velocity estimate the student already reads (obs_vel_xy) and
	# the estimate's own quaternion/gains. Requires obs_att_estimator and obs_vel_xy.
	obs_att_bias_pred: bool = False
	integral_leak: float = 0.99   # leaky-integral decay for "_i" (≠ delta_leak)
	# ARM 3 (Luiz 12/11/2026, --yaw-integral-leak): the leak of the YAW integrals only
	# (yaw_err_i, yaw_i_pa); roll/pitch/tilt keep integral_leak. None = integral_leak
	# (bit-identical). docs/ctrl_steady_gap_block6.md §3-4.
	yaw_integral_leak: float | None = None
	# Block 10 L1 (--obs-tilt-ref-err, ABI 51): roll_err / pitch_err become the
	# bias-corrected error against the position loop's tilt reference. The value is
	# that loop's shape (gravity, omega_n, zeta, max tilt rad); None = off, bit-identical.
	obs_tilt_ref_err: tuple | None = None
	# Block 10 L2y (--obs-yaw-trim-err, ABI 51): the yaw error inputs are measured against
	# the yaw target shifted by the trim the cascade's yaw rate loop rides on
	# (target − κ·cresid_z, κ derived in Rust from the ctbr contract). False = off.
	obs_yaw_trim_err: bool = False
	# Block 10 L2y' (--obs-yaw-trim-err-p, ABI 52): ONLY the proportional yaw inputs carry
	# the trim shift; the yaw integrals keep the raw heading error. False = off.
	obs_yaw_trim_err_p: bool = False
	# Lever 1 (--obs-yaw-from-att-est, ABI 55): the anchored yaw heading the yaw inputs
	# read is the Euler yaw of the student's OWN Mahony estimate (obs_att_estimator)
	# instead of the body-rate sum gyro_z*dt. Layout unchanged. False = off.
	obs_yaw_from_att_est: bool = False
	# ABI 57 (--delta-max-yaw, Luiz 17/11/2026): the yaw bank's (m = 3) own delta_max under
	# the delta law (CTBR r / decouple τ_yaw); None = delta_max on every bank.
	delta_max_yaw: float | None = None
	# ABI 63 (--delta-leak-yaw, Luiz 25/11/2026, CTRL-74): the yaw bank's (m = 3) own output
	# leak under the delta law (CTBR r / decouple τ_yaw) — decode AND DAgger label baseline;
	# None = delta_leak on every bank.
	delta_leak_yaw: float | None = None
	# ABI 64 (--obs-yaw-lead, Luiz 26/11/2026, CTRL-80): tau (s) of the yaw LEAD input
	# yaw_lead = yaw_err - tau * gyro_z, ONE feature directly after the yaw-anchor pair
	# (feature_layout "yaw_lead"; controller/yaw_lead.rs). Needs obs_yaw_err. None = off.
	obs_yaw_lead: float | None = None
	# ABI 78 (CTRL-101, --obs-vel-err-xy / --obs-acc-ref-xy, Phase A): the tracking-reference
	# rows at the layout's VERY tail (after the att-bias block) — [ev_x, ev_y] = v_ref − v and
	# [ar_x, ar_y] = a_ref(t + 0.15 s) (controller/track_obs.rs; feature_layout "ev_*" / "ar_*").
	# Need obs_pos_err_xy + obs_vel_xy and a tracking run (--track). False = off.
	obs_vel_err_xy: bool = False
	obs_acc_ref_xy: bool = False
	# CTRL-131 (ABI 86, --obs-pos-err-xy-i LEAK): the student's leaky, normalised position-error
	# integral [e_x_i, e_y_i] (I <- leak*I + (1-leak)*e per physical step) after the tracking rows
	# (controller/tail_extra.rs; feature_layout "e_*_i"). Needs the tracking rows. None = off.
	obs_pos_err_xy_i: float | None = None
	# CTRL-132 (ABI 86, --obs-outer-twins SPEC): outer-range twins of attitude-loop rows (the
	# same raw value, a fixed ladder past the source's outer cut; outer_twins.py), after the
	# integral pair. The SPEC string carries the sources AND the ladders. None = off.
	obs_outer_twins: str | None = None
	# CTRL-144 arm A (--obs-accz-twin LO_B:LO_C:HI_C:HI_B, no ABI change): ONE more outer twin, acc_z_o,
	# with a FIXED g-centred asymmetric ladder (accz_twin.py), the last twin row. None = off.
	obs_accz_twin: str | None = None
	# CTRL-157/158 (--obs-mid-twins GROUP=C:B,..; ABI 101 for the MAX_TWINS room, Python ladder only): mid-range
	# twins (X_m) whose FIXED ladder sits strictly inside (C, B) (mid_twins.py), the last twin rows. None = off.
	obs_mid_twins: str | None = None
	# CTRL-144 arm B (--obs-thrust-err, ABI 88): the fz_err row (acc_z - the tracking law's specific-thrust
	# command, controller/tail_extra.rs), LAST in the extra block; its ladder is thrust_err.py. Needs
	# obs_tilt_ref_err and obs_vel_err_xy. False = off.
	obs_thrust_err: bool = False
	# CTRL-144 arm B(c) (--obs-thrust-err-cuts C1:C2:.., no ABI change): the fz_err ladder FIXED to these
	# cuts (thrust_err.parse_fixed_cuts) instead of the data-placed one. None = data-placed.
	obs_thrust_err_cuts: str | None = None
	# ABI 58 (--yaw-trim-ff, Luiz 17/11/2026): yaw-rate feed-forward cT·cresid_z on the CTBR yaw
	# setpoint (cT derived in Rust); bank 3 learns the remainder. False = off.
	yaw_trim_ff: bool = False
	integral_scale: float = 1.0   # pre-threshold scale for integral features
	dt: float = 0.001             # physics step (s); MUST match episode/plant dt (yaw integ.)
	# H3 (18/06): the 4 output banks are CONTROLS [T, τ_roll, τ_pitch, τ_yaw] mixed to
	# motors (orthogonal action space; per-control delta accumulator). Requires num_motors=4.
	decouple_outputs: bool = False
	# ABI 38 (CTRL-27, Luiz 06/11/2026): the CASCADE output contract — None ⇒ the
	# motor-level controller (output_mode "pwm", the ABI-37 lineage); a dict ⇒
	# output_mode "ctbr": the 4 banks are [collective deviation, p, q, r] decoded
	# absolutely and flown through the firmware RATE PID. The dict mirrors
	# ram_controller.CtbrSpec field-for-field (rate_gains, out_limit_n, hover_n,
	# k_thrust, main_loop_hz, attitude_hz, lpf_hz, range, gamma) and is built ONCE by
	# ctbr_spec_dict from the airframe's firmware cascade (EpisodeConfig.cascade_kwargs
	# — never re-derived). ONE field on purpose: every hand-written spec copy
	# (spec_from_arch, flow_adapter, checkpoints) carries all of it or none of it.
	ctbr: "dict | None" = None
	# CTRL-45 axis receptive fields (08/11/2026): "axis" keeps every OUTPUT neuron's
	# connections inside its bank's axis family (feature_layout.FAMILY, bank ->
	# BANK_FAMILIES) except a count budget of floor(rf_cross x width) cross-family
	# connections; "off" (default) is bit-identical and draws nothing. Derivable, never
	# stored in the genome: default_controller_arch_config builds the masks from here.
	receptive_fields: str = "off"
	rf_cross: float = 0.2
	# CTRL-150 (ABI 96, --rf-twin-share): per bank (T, R, P, Y) the share F_b of its output neurons (the first
	# ceil(F_b x n_bank) by rank) that may wire the outer-twin rows; () = off (bit-identical, every neuron may).
	rf_twin_share: tuple = ()
	# CTRL-48 (--drop-features / --drop-constant-features): layout NAMES no connection
	# may land on (the explicit list plus the features MEASURED constant at the grid's
	# calibration). Connection-space only: the frame layout, thresholds and kernels are
	# unchanged; default_controller_arch_config turns it into feature masks of 0.
	drop_features: tuple = ()
	# WNN-11 feature-specialised output neurons (ABI 87, fsn_settings.FsnSettings): None = off,
	# bit-identical (no draw, no pad). On: default_controller_arch_config builds the per-bank FSN
	# runtime from it; the genomes carry a padded output stride (variable per-neuron width).
	feature_specialisation: "object | None" = None
	# Feature-balance cap (26/06/2026): no input feature may capture more than this ratio ×
	# the least-wired feature's connection count (targets obs_yaw_err's 2.14x over-wiring →
	# coupling). 0/≤1 disables. Threaded → RecurrentArchConfig.feature_balance_ratio.
	feature_balance_ratio: float = 0.0
	# Connection-creation policy (14/08/2026 specialist programme): how fresh
	# OUTPUT-layer maps are drawn. "spread" = legacy uniform (bit-identical);
	# "min_per_cluster" = every touched feature gets >= conn_policy_min bits,
	# unaffordable features dropped, remainder donated. Threaded ->
	# RecurrentArchConfig like feature_balance_ratio.
	conn_policy: str = "spread"
	conn_policy_min: int = 2
	# GA-connectivity mutation scope (16/08/2026, Luiz's connectivity types):
	# where a CONNECTIONS-stage rewire may land — "free" (legacy, anywhere),
	# "window" (never crosses time), "feature" (only the threshold moves; the
	# feature map is frozen at what grid/init chose). Output maps only.
	conn_mutation_scope: str = "free"
	# ARM D (14/08/2026): output layer samples the FULL K-frame window instead of
	# frame t-0 only. Requires state_neurons == 0 (Rust refuses otherwise).
	output_full_window: bool = False
	# FRAME STRIDE (15/08/2026): the K-window shifts once every N pushes, so it
	# spans N*K steps. At dt=1ms, k=4/stride=1 is a 4 ms lookback where t-1 is
	# nearly a copy of t-0; stride=10 gives 40 ms. 1 = legacy every-step window.
	frame_stride: int = 1
	# TARGET-LEVELS redundancy (16/08/2026, arm R): N output neurons per motor
	# share T (<N) distinct thermometer thresholds; the sum decode is unchanged,
	# so the redundant group's errors average out while thresholds stay as
	# learnable as a T-level code. 0 = legacy (bit-identical).
	target_levels: int = 0
	# E3 threshold-density warp (01/07/2026, plan controller_break_90_v2): warp the
	# thermometer quantile positions toward the MEDIAN of each feature's PID-rollout
	# distribution. gamma=1.0 = uniform quantiles (parity anchor); gamma>1 densifies
	# thresholds near hover (where the ki=0 re-anchor located the precision gap —
	# soft-fail fixed points at ~5.6° = coarse decode near zero error).
	threshold_gamma: float = 1.0
	# Action-repeat (arm R, 02/07/2026 — Sajus frame-skip adapted): decide every
	# Nth physical step, HOLD the PWM in between. 1 = today's behavior
	# (bit-identical). The 4-frame window then spans 4N physical steps; jerk drops;
	# each decision's consequence is larger. Propagated by spec_from_arch (like
	# threshold_gamma) so it can't silently revert after the grid stage.
	action_repeat: int = 1
	# Memory mode of both layers' cells (ABI 12 granularity ablation, Luiz
	# 12/07/2026): "QUAD_WEIGHTED" (default, bit-identical to pre-12) /
	# "TERNARY" (FALSE/TRUE/EMPTY, empty decodes 0.5 — PLN convention) /
	# "BINARY" (classical WiSARD 1-bit; output decodes via antagonist-pair
	# E/I halves so the effective neutral is 0.5). split_train[_loop]
	# (WNN_STATE_SPLIT) is mode-aware since 12/07/2026 (plant_cell: QUAD
	# strong-on/soft-off, TERNARY/BINARY hard TRUE/FALSE).
	memory_mode: str = "QUAD_WEIGHTED"

	# Output decode TOPOLOGY, orthogonal to memory_mode (03/08/2026). None => the
	# mode's historical default, so every cohort measured before this reproduces:
	# BINARY -> antagonist, everything else -> cumulative.
	#
	# It is a separate axis because "antagonist E/I" was only ever welded to BINARY
	# out of necessity — a 1-bit cell reads 0 untrained, so one thermometer bank can
	# only push up from the floor. QUAD does not NEED it, but QUAD's neutral is
	# QUAD_WEIGHTS[EMPTY]=0.75, which is not the middle: a cell travels 0.75 down but
	# only 0.25 up, a 3:1 asymmetry around hover. Under the antagonist decode an
	# untrained QUAD bank cancels to exactly 0.5 with symmetric authority.
	output_decode: "str | None" = None

	OUTPUT_DECODES = {"CUMULATIVE": 0, "ANTAGONIST": 1}

	# Canonical name → Rust neuron_memory constant (single mapping site).
	# QSR (4) = stochastic QUAD read (per-timestep coin, E[fire]=QUAD weight);
	# PLN (5) = stochastic TERNARY read (shares TERNARY's 3-state cells). Both
	# decode stochastically in Rust (Part 5, controller ABI 12); the deterministic
	# weight IS the fire probability.
	MEMORY_MODES = {"TERNARY": 0, "QUAD_BINARY": 1, "QUAD_WEIGHTED": 2, "BINARY": 3,
	                "QSR": 4, "PLN": 5}

	def memory_mode_int(self) -> int:
		"""The Rust memory-mode constant for this spec (loud on typos)."""
		key = self.memory_mode.upper()
		if key not in self.MEMORY_MODES:
			raise ValueError(
				f"unknown memory_mode {self.memory_mode!r} — one of {sorted(self.MEMORY_MODES)}")
		return self.MEMORY_MODES[key]

	def output_decode_int(self) -> "int | None":
		"""The Rust topology constant, or None to let Rust pick the mode default.

		Returning None rather than resolving the default here keeps ONE source of
		truth for "what does this mode normally use" — bank_decode::default_output_decode
		— instead of a Python copy that could drift from it."""
		if self.output_decode is None:
			return None
		key = self.output_decode.upper()
		if key not in self.OUTPUT_DECODES:
			raise ValueError(
				f"unknown output_decode {self.output_decode!r} — one of {sorted(self.OUTPUT_DECODES)}")
		return self.OUTPUT_DECODES[key]

	def resolved_output_decode(self) -> str:
		"""The decode this spec WILL run under, with the mode default applied.

		output_decode_int() deliberately returns None for "let Rust pick", which is
		right for the forward path — but the ARCHITECTURE SEARCH has to know the
		answer in Python, because the decode constrains what shapes are legal
		(antagonist needs an even levels_per_motor). This is the one Python site
		allowed to mirror bank_decode::default_output_decode; every other caller must
		go through here rather than re-deriving it, so there is a single place to fix
		if the Rust default ever changes.

		Mirrors cell_mode.rs:83 default_output_decode — BINARY→antagonist (a 1-bit
		cell reads 0 untrained, so one bank could only push up from the floor),
		everything else→cumulative."""
		return resolve_output_decode(self.output_decode, self.memory_mode)

	@property
	def output_mode(self) -> str:
		"""ABI 38: "ctbr" (the cascade) or "pwm" (motor-level)."""
		return "ctbr" if self.ctbr is not None else "pwm"

	def num_features(self) -> int:
		"""9 base sensors + enabled extras — the length of the ONE feature table
		(feature_layout.py, held equal to Rust compute_features by
		tests/controller_feature_layout.py)."""
		return len(feature_layout(self))


@dataclass
class AdaptationStats:
	"""Per-genome stats surfaced by evaluate_for_adaptation to guide genesis.
	cell counts = distinct addresses written per neuron (the controller-side
	'fill' signal); reward/stable_rate are the closed-loop fitness components."""
	reward: float
	stable_rate: float
	state_cell_counts: list   # len = state_neurons
	output_cell_counts: list  # len = num_motors * levels_per_motor


@dataclass
class ControllerGenome:
	"""A specific instantiation of a controller — connectivity + thresholds
	+ trained cells. Built by the GA + trainer; consumed by the evaluator."""
	spec: ControllerSpec
	# Per-feature thermometer thresholds, flat: NUM_FEATURES * bits_per_feature.
	thresholds: list[float]
	# State layer connectivity, flat: state_neurons * state_bits_per_neuron.
	state_connections: list[int]
	# Output layer connectivity, flat: (num_motors * levels_per_motor) *
	# output_bits_per_neuron.
	output_connections: list[int]
	# Trained cell values per layer. Each is a list of (neuron_idx, address,
	# value) tuples. Defaults empty → all-EMPTY controller.
	state_cells: list[tuple[int, int, int]] = field(default_factory=list)
	output_cells: list[tuple[int, int, int]] = field(default_factory=list)
	# Stage B (ABI 20): the genome's cells as a Rust GenomeCells handle. When
	# set, build_controller bulk-loads it (load_cells_handle) instead of the
	# per-cell write loop — no triple materialisation. The triple lists above
	# remain for explicit-cell callers and stay authoritative when non-empty.
	cells_handle: object | None = None


# p/q: attitude kp 6 × 30° + ki × i_limit (design §1.3). r: set from the R6 label
# histogram (abi38_tests::diag_ctbr_label_histogram, 06/11/2026, stage-2 L4C): the
# PID teacher's |r| labels reach p95 1.76 / p99 1.89 rad/s (the provisional 1.6
# clipped ~10%), mpcof's p99 0.72 — 2.0 covers both; γ 2 keeps the finest step 0.002.
CTBR_DEFAULT_RATE_MAX = (4.2, 4.2, 2.0)
CTBR_DEFAULT_GAMMA = (1.0, 2.0, 2.0, 2.0)


def ctbr_spec_dict(ec, rate_max=CTBR_DEFAULT_RATE_MAX, coll_max=None,
                   gamma=CTBR_DEFAULT_GAMMA, obs_rate_i: bool = False,
                   obs_cascade_dhat: bool = False, obs_cascade_dhat_residual: bool = False,
                   obs_rate_i_axes: int = 7, obs_rate_err_tau: "float | None" = None,
                   obs_rate_err_axes: int = 7, absolute_banks: int = 0, obs_sp_prev: bool = False) -> dict:
	"""ABI 38: the ControllerSpec.ctbr dict for an episode config — the inner rate
	loop is the airframe's firmware cascade exactly as the trainer and the rivals
	receive it (EpisodeConfig.cascade_kwargs: SI, converted once in
	pid_firmware._SiGains), the plant's k_thrust and tick rate; the outer banks'
	ranges (collective = the altitude PD's own bound when coll_max is None) and γ
	(docs/ctrl_cascade_design.md §1.3). Refuses an airframe without cascade gains."""
	ck = ec.cascade_kwargs()
	if not ck or float(ck.get("af_pid_attitude_hz", 0.0)) <= 0.0:
		raise ValueError("output_mode=ctbr needs an airframe with a firmware PID cascade "
		                 "(the inner rate loop) — e.g. --airframe cf21_brushless")
	af = ec.airframe
	if coll_max is None:
		coll_max = float(getattr(ec, "alt_pd_max_delta", 0.25))
	rate_max = tuple(float(x) for x in rate_max)
	gamma = tuple(float(x) for x in gamma)
	if len(rate_max) != 3 or len(gamma) != 4:
		raise ValueError(f"ctbr: rate_max needs 3 values (p q r), gamma 4 (T p q r); got {rate_max}, {gamma}")
	d = dict(
		rate_gains=[float(v) for v in ck["af_pid_rate"]],
		out_limit_n=float(ck["af_pid_out_limit_n"]),
		hover_n=float(ck["af_pid_hover_n"]),
		k_thrust=float(af.k_thrust),
		main_loop_hz=int(round(1.0 / float(ec.dt))),
		attitude_hz=float(ck["af_pid_attitude_hz"]),
		lpf_hz=float(ck["af_pid_lpf_hz"]),
		range=[float(coll_max), *rate_max],
		gamma=list(gamma),
	)
	# CTRL-38 (ABI 41): the cascade input blocks. Keys present ONLY when on, so every
	# ABI-40 spec dict (checkpoints, provenance, spec equality) is unchanged.
	if obs_rate_i:
		d["obs_rate_i"] = True
	plant = [float(af.arm_length), float(af.k_drag), *(float(x) for x in af.inertia)]
	if obs_cascade_dhat:
		d["obs_dhat_plant"] = list(plant)
	# CTRL-48 (ABI 45): the unabsorbed-disturbance block — same observer constants,
	# key present only when on (ABI-44 dicts unchanged).
	if obs_cascade_dhat_residual:
		d["obs_dhat_residual_plant"] = list(plant)
	_rate_loop_obs_keys(d, obs_rate_i, obs_rate_i_axes, obs_rate_err_tau, obs_rate_err_axes)
	# CTRL-155 A1 (ABI 101): the absolute-decode bank mask, key present only when on (ABI-100 dicts unchanged).
	if int(absolute_banks):
		d["absolute_banks"] = int(absolute_banks)
	if obs_sp_prev:   # CTRL-155 A2 (ABI 101): key present only when on
		d["obs_sp_prev"] = True
	return d


def _rate_loop_obs_keys(d: dict, obs_rate_i: bool, obs_rate_i_axes: int,
                        obs_rate_err_tau: "float | None", obs_rate_err_axes: int) -> None:
	"""ABI 62 (CTRL-69): the rate-loop inputs' keys, present ONLY when not at their
	defaults, so every ABI-61 spec dict (checkpoints, provenance, spec equality) is
	unchanged: rate-I's axis subset (bitmask; 7 = all) and the model-free rate-error
	block (one-pole LPF time constant tau s, its axis subset). CtbrSpec validates."""
	if int(obs_rate_i_axes) != 7:
		if not obs_rate_i:
			raise ValueError("obs_rate_i_axes needs obs_rate_i (an axis subset of an absent block)")
		d["obs_rate_i_axes"] = int(obs_rate_i_axes)
	if obs_rate_err_tau is not None:
		d["obs_rate_err_tau"] = float(obs_rate_err_tau)
		if int(obs_rate_err_axes) != 7:
			d["obs_rate_err_axes"] = int(obs_rate_err_axes)
	elif int(obs_rate_err_axes) != 7:
		raise ValueError("obs_rate_err_axes needs obs_rate_err_tau (an axis subset of an absent block)")


def resolve_output_decode(output_decode: "str | None", memory_mode: str) -> str:
	"""The decode a run WILL use: the explicit topology, else the mode default
	(cell_mode.rs default_output_decode: BINARY -> antagonist, else cumulative). The
	one Python mirror — ControllerSpec.resolved_output_decode and the grid's
	output-quantum check both call it."""
	if output_decode is not None:
		return output_decode.lower()
	return "antagonist" if memory_mode.upper() == "BINARY" else "cumulative"


def ctbr_cascade_feature_count(ctbr: "dict | None") -> int:
	"""CTRL-38: input features the cascade blocks append (CtbrSpec::cascade_feature_count)."""
	if not ctbr:
		return 0
	from wnn.control.feature_layout import axes_in
	n_ri = len(axes_in(ctbr.get("obs_rate_i_axes", 7))) * int(bool(ctbr.get("obs_rate_i", False)))
	n_re = len(axes_in(ctbr.get("obs_rate_err_axes", 7))) * int(ctbr.get("obs_rate_err_tau") is not None)
	return (4 * int(bool(ctbr.get("obs_sp_prev", False))) + n_ri + n_re + 3 * int(ctbr.get("obs_dhat_plant") is not None)
	        + 3 * int(ctbr.get("obs_dhat_residual_plant") is not None))


def ctbr_arg(spec):
	"""The WnnController / dagger_train_batch_inplace `ctbr=` kwarg for a spec:
	a ram_controller.CtbrSpec, or None on the motor-level path."""
	d = getattr(spec, "ctbr", None)
	if d is None:
		return None
	from wnn.control import _accel as ra
	return ra.CtbrSpec(**d)


def fold_pool_seed(seed: int, fold_index: int) -> int:
	"""Episode-pool seed for one K-fold index — the seed the scorer ACTUALLY samples
	initial conditions from when K>1.

	Promoted to module level 29/07/2026 so anything that must reproduce a scoring run
	derives the pool seed from here instead of re-deriving the constants. Any second
	copy silently scores a DIFFERENT episode set: compute_baselines used the raw report
	seed and so flew the classical baselines on episodes no WNN cell ever saw, worth
	11pp of PID stability on the canonical seed.

	Note the asymmetry with K=1, where _advance_fold keeps the RAW seed instead
	(legacy single-pool behavior) — so a caller reproducing a run needs the fold COUNT
	as well as the index, not just this function.
	"""
	return (seed * 0x9E3779B97F4A7C15 + fold_index * 0xBF58476D1CE4E5B9) & 0xFFFFFFFF


# CTRL-58: the scorer row's metric slots before the opt-in tail export (ABI 51: 19;
# ABI 60: 20 — slot 19 = the mid-window mean err, rad).
_SCORER_ROW_METRICS = 20
_MID_ROW = 19


def with_episode_tail(scored: list) -> list:
	"""CTRL-58 (ABI 59): reduce each genome's pooled per-episode errors to the tail column
	(episode_err_p99_deg) with the wheel's own inverted_cdf p99 — ONE call per genome on the
	union of its evaluation episodes, never a mean of per-pool percentiles. A no-op when the
	export is off (no `episode_errs_deg` key)."""
	if not any("episode_errs_deg" in m for _, m in scored):
		return scored
	from wnn.control._accel import episode_tail_p99_deg
	out = []
	for r, m in scored:
		m = dict(m)
		errs = m.pop("episode_errs_deg", None)
		if errs is not None:
			m["episode_err_p99_deg"] = float(episode_tail_p99_deg(list(errs)))
		out.append((r, m))
	return out


def combine_pool_scores(per_pool: list) -> list:
	"""Fold K pools' scores into one per genome: `per_pool[k][gi] = (reward, m)`
	→ `[(reward, m)]` with reward and every numeric field of `m` averaged over
	the pools (a field missing / None in some pools averages the rest; None in
	all stays None). MEAN is the CRN default; a worst-pool combine ("no lucky
	pool" by construction) is the one-line alternative Luiz may want to own."""
	if not per_pool:
		return []
	n = len(per_pool[0])
	out = []
	for gi in range(n):
		rewards = [float(pool[gi][0]) for pool in per_pool]
		dicts = [pool[gi][1] for pool in per_pool]
		keys = []
		for d in dicts:
			for k in d:
				if k not in keys:
					keys.append(k)
		merged = {}
		for k in keys:
			if any(isinstance(d.get(k), list) for d in dicts):
				# CTRL-58: per-episode lists POOL (concatenate), never average.
				merged[k] = [x for d in dicts for x in (d.get(k) or [])]
				continue
			vals = [float(d[k]) for d in dicts if d.get(k) is not None]
			merged[k] = (sum(vals) / len(vals)) if vals else None
		out.append((sum(rewards) / len(rewards), merged))
	return out


def disturbance_stream(dist, score_seed: int) -> tuple:
	"""(stream_seed, resolved_motor_asym) for one scoring pass.

	Promoted alongside fold_pool_seed for the same reason: the asymmetry must be the
	RESOLVED per-airframe draw, and it must be resolved from the XOR'd stream seed.
	compute_baselines passed the raw dist.motor_asym — the fixed (1,1,1,1) multiplier —
	and so flew the classical baselines on a perfectly symmetric quadrotor while every
	WNN cell carried an ~8% weak motor. Worth 8pp of PID stability.

	score_seed is the ACTIVE score seed (the fold pool seed when K>1), not the report
	seed; see fold_pool_seed.
	"""
	dseed = (int(dist.seed) ^ int(score_seed)) & 0xFFFFFFFFFFFFFFFF
	return dseed, dist.resolved_motor_asym(np.random.default_rng(dseed))


def apply_motor_fault(dist, fault: str):
	"""Inject a fixed single-motor effectiveness fault: 'idx:factor' multiplies
	dist.motor_asym[idx] (the FIXED per-airframe multiplier) by factor.

	One source for BOTH phased_ga (training + scoring) and compute_baselines —
	the 29/07 lesson is that any condition applied to one side only silently
	unmatches the comparison. Multiplying the fixed multiplier composes with the
	per-airframe draw in resolved_motor_asym (multiplication commutes), and flows
	through _dist_packed_fields to the batched Rust trainer, so the student
	TRAINS on the faulted plant too — which is the point of the experiment.
	"""
	if not fault:
		return dist
	idx_s, fac_s = fault.split(":")
	ma = list(dist.motor_asym)
	ma[int(idx_s)] = float(ma[int(idx_s)]) * float(fac_s)
	dist.motor_asym = tuple(ma)
	return dist


def calib_episode_config(args, ec):
	"""The EpisodeConfig the THERMOMETER is calibrated on.

	Defaults to `ec` — calibrate on the regime we fly (the 09/08/2026 fix; the old
	hardcoded 30 deg wasted ~83% of the ladder on states a 5 deg episode never
	visits). `--threshold-calib-tilt` decouples the two: calibrating NARROWER than
	the flown tilt buys finer near-zero bins (where the hold metric lives) at the
	cost of saturating the transient, which is a cheap trade because a large error
	only needs "big, this sign", not its magnitude. Measured saturation against the
	flown 5 deg distribution: cal 30 deg 11.3% outside the ladder, 5 deg 31.0%,
	2.5 deg 39.6%, 1 deg 59.1% — 1 deg is over the cliff, 2.5 deg is the live
	candidate. Stability is the metric that catches this going wrong."""
	tilt = getattr(args, "threshold_calib_tilt", None)
	if tilt is None:
		return ec
	import dataclasses, math as _m
	return dataclasses.replace(ec, max_initial_tilt_rad=_m.radians(float(tilt)))


def _calib_plant_gate(episode_config) -> bool:
	"""Does a CALIBRATION rollout (thermometer fit, student refit) fly the
	airframe? Only when one is set AND the run flies translation or opted in via
	--calib-airframe. The attitude-only default stays the synthetic plant: flipping
	it moves ~85% of 30-bit addresses (lineage break), a decision for the
	calib-airframe A/B — not a side effect (see fit_thresholds_from_pid_rollouts)."""
	if episode_config is None or getattr(episode_config, "airframe", None) is None:
		return False
	return bool(getattr(episode_config, "translation", False)) \
		or bool(getattr(episode_config, "calib_airframe", False))


def _calib_plant_sim(episode_config) -> AttitudeSim:
	"""The calibration rollout's plant: the airframe when _calib_plant_gate says
	so, else the synthetic default. Shared by the teacher fit AND the student
	refit so the two ladders can never be fitted on different aircraft."""
	if not _calib_plant_gate(episode_config):
		return AttitudeSim()
	af = episode_config.airframe
	return AttitudeSim(dt=float(getattr(episode_config, "dt", 0.001)),
	                   arm_length=float(af.arm_length), k_thrust=float(af.k_thrust),
	                   k_drag=float(af.k_drag), inertia=[float(x) for x in af.inertia],
	                   gravity=float(af.gravity))


def _feature_controller(spec: ControllerSpec) -> WnnController:
	"""An UNTRAINED controller of `spec`'s feature layout, used only to evolve the
	integral state and expose compute_features to the threshold fitter. Dummy
	thresholds/connections: compute_features reads neither. It keeps the default
	action_repeat=1 — calibration samples features at EVERY physical step."""
	dummy_th = [0.0] * (spec.num_features() * spec.bits_per_feature)
	s_conns = [0] * (spec.state_neurons * spec.state_bits_per_neuron)
	o_conns = [0] * (spec.num_motors * spec.levels_per_motor * spec.output_bits_per_neuron)
	return WnnController(
		num_motors=spec.num_motors, levels_per_motor=spec.levels_per_motor,
		bits_per_feature=spec.bits_per_feature, input_window_k=spec.input_window_k,
		state_neurons=spec.state_neurons, state_bits_per_neuron=spec.state_bits_per_neuron,
		output_bits_per_neuron=spec.output_bits_per_neuron, thresholds=dummy_th,
		state_connections=s_conns, output_connections=o_conns,
		delta_control=spec.delta_control, delta_max=spec.delta_max, delta_leak=spec.delta_leak, delta_gamma=getattr(spec, 'delta_gamma', 1.0), delta_label_scale=getattr(spec, 'delta_label_scale', 1.0), dagger_label_delta=getattr(spec, 'dagger_label_delta', False),
		obs_tilt_p=spec.obs_tilt_p, obs_tilt_i=spec.obs_tilt_i,
		obs_peraxis_p=spec.obs_peraxis_p, obs_peraxis_i=spec.obs_peraxis_i, obs_peraxis_yaw=spec.obs_peraxis_yaw, obs_pwm=spec.obs_pwm, obs_yaw_err=spec.obs_yaw_err, obs_yaw_err_i=spec.obs_yaw_err_i,
		obs_collective_cmd=spec.obs_collective_cmd, obs_alt_err=spec.obs_alt_err, obs_vz=spec.obs_vz,
			obs_pos_err_xy=getattr(spec, 'obs_pos_err_xy', False), obs_vel_xy=getattr(spec, 'obs_vel_xy', False),
		obs_att_estimator=getattr(spec, 'obs_att_estimator', False), ctbr=ctbr_arg(spec),
		obs_att_bias_pred=getattr(spec, 'obs_att_bias_pred', False),  # CTRL-46 (ABI 46)
		yaw_integral_leak=getattr(spec, 'yaw_integral_leak', None),  # ARM 3 (ABI 50)
		obs_tilt_ref_err=tilt_ref_err_kw(spec),  # block 10 L1 (ABI 51)
		obs_yaw_trim_err=yaw_trim_err_kw(spec),  # block 10 L2y (ABI 51)
		obs_yaw_trim_err_p=yaw_trim_err_p_kw(spec),  # block 10 L2y' (ABI 52)
		obs_yaw_from_att_est=yaw_from_att_est_kw(spec),  # lever 1 (ABI 55)
		delta_max_yaw=delta_max_yaw_kw(spec),  # ABI 57
		delta_leak_yaw=delta_leak_yaw_kw(spec),  # ABI 63 (CTRL-74)
		obs_yaw_lead=yaw_lead_kw(spec),  # ABI 64 (CTRL-80)
		obs_vel_err_xy=getattr(spec, 'obs_vel_err_xy', False),  # ABI 78 (CTRL-101)
		obs_acc_ref_xy=getattr(spec, 'obs_acc_ref_xy', False),  # ABI 78 (CTRL-101)
		obs_pos_err_xy_i=pos_err_xy_i_kw(spec), obs_outer_twins=outer_twins_kw(spec), obs_thrust_err=thrust_err_kw(spec),  # CTRL-131/132 (ABI 86), CTRL-144 B (ABI 88)
		yaw_trim_ff=yaw_trim_ff_kw(spec),  # ABI 58
		output_full_window=getattr(spec, 'output_full_window', False),
		frame_stride=int(getattr(spec, 'frame_stride', 1)),
		dhat_b=(list(spec.dhat_b) if spec.dhat_b is not None else None), dhat_l_gain=spec.dhat_l_gain, dhat_ff=getattr(spec, 'dhat_ff', False), dhat_ff_clamp=getattr(spec, 'dhat_ff_clamp', 0.30), dt=spec.dt,
		integral_leak=spec.integral_leak, integral_scale=spec.integral_scale)


def yaw_trim_err_kw(spec) -> bool:
	"""Block 10 L2y: ControllerSpec.obs_yaw_trim_err as the bool the wheel takes."""
	return bool(getattr(spec, "obs_yaw_trim_err", False))


def yaw_trim_err_p_kw(spec) -> bool:
	"""Block 10 L2y': ControllerSpec.obs_yaw_trim_err_p as the bool the wheel takes."""
	return bool(getattr(spec, "obs_yaw_trim_err_p", False))


def eval_mode_from_env() -> str:
	"""The closed-loop scoring device from WNN_CONTROLLER_GPU_EVAL — the ONE parser
	(ControllerEvaluator and the provenance header both read it): 0/false/off/no → "cpu",
	2/hybrid/both → "hybrid", anything else (unset = 1) → "gpu"."""
	v = os.environ.get("WNN_CONTROLLER_GPU_EVAL", "1").strip().lower()
	if v in ("2", "hybrid", "both"):
		return "hybrid"
	if v in ("0", "false", "off", "no"):
		return "cpu"
	return "gpu"


def device_switch_allowed() -> bool:
	"""CTRL-54 follow-up (Luiz 22/11/2026): a run scores on ONE device. Switching mid-run
	(Metal failed -> CPU re-score, or -> the Python loop) changes scores by ~1e-3 and can
	fork the GA, so it is an error unless WNN_CONTROLLER_ALLOW_DEVICE_SWITCH=1 (exploratory
	work only, never a pre-registered A/B)."""
	return os.environ.get("WNN_CONTROLLER_ALLOW_DEVICE_SWITCH", "0").strip() == "1"


def yaw_trim_ff_kw(spec) -> bool:
	"""ABI 58: ControllerSpec.yaw_trim_ff as the bool the wheel takes."""
	return bool(getattr(spec, "yaw_trim_ff", False))


def yaw_lead_kw(spec) -> "float | None":
	"""ABI 64: ControllerSpec.obs_yaw_lead (tau, s) as the wheel's Option<f32> (None = off)."""
	v = getattr(spec, "obs_yaw_lead", None)
	return None if v is None else float(v)


def yaw_lead_tau_from_args(args) -> "float | None":
	"""CTRL-80: tau of the yaw LEAD input, or None when --obs-yaw-lead is off."""
	return float(getattr(args, "obs_yaw_lead_tau", 0.10)) if getattr(args, "obs_yaw_lead", False) else None


def delta_leak_yaw_kw(spec) -> "float | None":
	"""ABI 63: ControllerSpec.delta_leak_yaw as the wheel's Option<f32> (None = delta_leak)."""
	v = getattr(spec, "delta_leak_yaw", None)
	return None if v is None else float(v)


def delta_max_yaw_kw(spec) -> "float | None":
	"""ABI 57: ControllerSpec.delta_max_yaw as the wheel's Option<f32> (None = delta_max)."""
	v = getattr(spec, "delta_max_yaw", None)
	return None if v is None else float(v)


def yaw_from_att_est_kw(spec) -> bool:
	"""Lever 1: ControllerSpec.obs_yaw_from_att_est as the bool the wheel takes."""
	return bool(getattr(spec, "obs_yaw_from_att_est", False))


def tilt_ref_err_kw(spec) -> "tuple | None":
	"""Block 10 L1: ControllerSpec.obs_tilt_ref_err as the 4-float tuple the wheel takes
	(a spec reloaded from a checkpoint carries a list), or None when off."""
	shape = getattr(spec, "obs_tilt_ref_err", None)
	return None if not shape else tuple(float(x) for x in shape)


def _centred_thresholds(arr: np.ndarray, bpf: int, outer_quantile) -> np.ndarray:
	"""CTRL-48 centred ladder for a zero-referenced feature: symmetric thresholds at
	±Q_|x|(p_j), p_j = (j/h)^1.5 · p_max (h = bpf//2), so bins are finest near 0 and
	the outermost pair covers the same |x| mass (p_max = 1 − 2·q0) as the quantile
	ladder's outer quantiles q0. Odd bpf puts one threshold at 0."""
	q0 = float(outer_quantile) if outer_quantile is not None else 1.0 / (bpf + 1)
	h = bpf // 2
	p = (np.arange(1, h + 1) / h) ** 1.5 * (1.0 - 2.0 * q0)
	mags = np.quantile(np.abs(arr), p)
	mid = [0.0] if bpf % 2 else []
	return np.concatenate([-mags[::-1], mid, mags])


def _yaw_centred_thresholds(arr: np.ndarray, bpf: int, outer_quantile) -> np.ndarray:
	"""ARM 2 (--yaw-centred-ladder) for a yaw-error input: 0 is ALWAYS a bin edge, so
	every nonzero sample's sign is in its code; h = (bpf-1)//2 symmetric pairs at
	±Q_|x|(p_j), p_j = (j/h)^1.5 · p_max (the _centred_thresholds curve: finest near 0,
	outermost pair at the quantile ladder's outer mass). Even bpf has one slot left
	over; it is a SECOND threshold at 0 (exact symmetry; the sign carried by two bits)."""
	q0 = float(outer_quantile) if outer_quantile is not None else 1.0 / (bpf + 1)
	h = (bpf - 1) // 2
	p = (np.arange(1, h + 1) / h) ** 1.5 * (1.0 - 2.0 * q0) if h else np.array([])
	mags = np.quantile(np.abs(arr), p) if h else np.array([])
	zeros = [0.0] * (bpf - 2 * h)
	return np.concatenate([-mags[::-1], zeros, mags])


# Block 10 (docs/ctrl48_block10_levers_spec.md): the DENSE ladder's fixed inner cuts, in
# radians. Tilt (L1): the offsets to resolve are 0.1-0.5 deg. Yaw (L2): +-0.10, +-0.25 deg.
DENSE_TILT_INNER_RAD = tuple(float(np.radians(d)) for d in (0.08, 0.20, 0.45))
DENSE_YAW_INNER_RAD = tuple(float(np.radians(d)) for d in (0.10, 0.25))
# L2y (--obs-yaw-trim-err): the trim-referenced yaw error spans the trim-equivalent angle
# (|x| 97.5 % at 2.4-2.9 deg on the block-9 VAL flights), so its fixed cuts spread over
# that range instead of crowding 0: +-0.25, +-0.75, +-1.50 deg.
DENSE_YAW_TRIM_INNER_RAD = tuple(float(np.radians(d)) for d in (0.25, 0.75, 1.50))
# CTRL-71 (--gyro-z-ladder dense, docs/ctrl71_72_levers_prereg.md): the yaw-RATE input's
# fixed cuts, rad/s. The PID-calibration quantile fit spans +-0.03 rad/s, which the
# student's flown yaw rate exceeds on 62-91 % of ticks (CTRL-70 §5); these span the
# flown rates (hold p99 0.29, transient p90 0.60 rad/s), innermost ~1 sigma of gyro noise.
DENSE_GYRO_Z_INNER_RAD_S = (0.011, 0.05, 0.15, 0.45)
# CTRL-75 (L2, --gyro-xy-ladder dense): the roll/pitch RATE inputs' fixed cuts, rad/s, chosen
# on the CTRL-73 G+T s1 VAL traces (3 val units x 100 eps, never TEST). The inner two keep
# today's quantile-fit hold resolution (G+T s1: gyro_x -0.0049/+0.0031, -0.0136/+0.0118;
# gyro_y -0.0038/+0.0048, -0.0140/+0.0139); 0.05 ~ the hold p95 (0.055 / 0.048); 0.80 is
# the smallest round cut with <= 25 % of the 0-0.15 s ticks beyond it (|gyro_x| p75 0.75).
DENSE_GYRO_XY_INNER_RAD_S = (0.004, 0.013, 0.05, 0.80)
# CTRL-75 L2-b (--gyro-xy-ladder dense_hold): the same ladder keeping today's third hold cut
# (G+T s1 fit +-0.024-0.030 -> 0.026) instead of 0.05: hold resolution ~unchanged, the
# 0.026-0.80 rad/s transient band is one bin.
DENSE_GYRO_XY_HOLD_INNER_RAD_S = (0.004, 0.013, 0.026, 0.80)
GYRO_XY_LADDERS = {"dense": DENSE_GYRO_XY_INNER_RAD_S, "dense_hold": DENSE_GYRO_XY_HOLD_INNER_RAD_S}
# CTRL-79 (--yaw-integral-ladder dense): the anchored yaw INTEGRAL input's fixed cuts, in the
# feature's own units (the leaky sum compute_features builds — NOT scaled by the integral gain).
# All four pairs of the 8-bit ladder are fixed; they replace the dense yaw ladder's gain-scaled
# +-3.49 / +-8.73 and its two quantile pairs (+-20.6 / +-40.5 on G+T).
DENSE_YAW_INTEGRAL_CUTS = (1.5, 3.5, 6.5, 12.0)
# CTRL-80 (--obs-yaw-lead): the yaw LEAD input's OWN fully fixed, centred ladder, degrees —
# the 20/40/60/80 % quantiles of |yaw_lead| over the first 0.6 s of the G+T s1 VAL traces
# (0.39 / 0.81 / 1.35 / 2.23 deg, tau 0.10 s; logs/controller/ctrl80/data/ylead80.txt),
# rounded. No cut of any other feature moves; the dead band is +-0.40 deg (an even ladder
# spends no cut on 0).
DENSE_YAW_LEAD_CUTS_DEG = (0.40, 0.80, 1.35, 2.25)
DENSE_YAW_LEAD_CUTS_RAD = tuple(float(np.radians(c)) for c in DENSE_YAW_LEAD_CUTS_DEG)


def _dense_thresholds(arr: np.ndarray, bpf: int, inner, outer_quantile) -> np.ndarray:
	"""Block-10 DENSE ladder for a zero-referenced input: h = bpf//2 symmetric pairs and,
	on an odd ladder only, one cut at 0 (an even ladder spends no cut on 0 — the dead
	band is +-inner[0]). The first pairs are the FIXED `inner` magnitudes (hold-scale
	resolution, which a quantile fit on a transient-dominated distribution does not
	give); the remaining pairs are |x| quantiles of the samples beyond the last fixed
	cut, evenly spaced in mass up to the quantile ladder's outer mass 1 - 2*q0."""
	q0 = float(outer_quantile) if outer_quantile is not None else 1.0 / (bpf + 1)
	h = bpf // 2
	mags = [float(m) for m in inner[:h]]
	rest = h - len(mags)
	if rest > 0:
		tail = np.abs(arr)[np.abs(arr) > mags[-1]] if mags else np.abs(arr)
		ps = (np.arange(1, rest + 1) / rest) * (1.0 - 2.0 * q0)
		outer = np.quantile(tail, ps) if tail.size else np.array([])
		last = mags[-1] if mags else 0.0
		for j in range(rest):
			# Strictly increasing even on a degenerate tail (no samples / ties): double.
			cand = float(outer[j]) if j < len(outer) else 0.0
			last = cand if cand > last * (1.0 + 1e-9) and cand > 0.0 else (2.0 * last if last > 0.0 else 1.0)
			mags.append(last)
	mags = np.asarray(mags)
	mid = [0.0] if bpf % 2 else []
	return np.concatenate([-mags[::-1], mid, mags])


def _with_fixed_outer(ts: np.ndarray, outer: float, n_fixed_inner: int) -> np.ndarray:
	"""CTRL-76 (L3): replace a dense ladder's OUTERMOST pair (a quantile pair) with the
	fixed +-`outer`; every other cut is untouched. Refuses a ladder whose outermost pair
	is a fixed inner cut, or an `outer` that is not beyond the next pair in."""
	h = len(ts) // 2
	if h <= n_fixed_inner:
		raise ValueError(f"fixed outer cut: the {len(ts)}-cut ladder has no quantile pair to replace")
	if not outer > float(ts[-2]):
		raise ValueError(f"fixed outer cut {outer:g} must lie beyond the next pair in ({float(ts[-2]):g})")
	out = np.array(ts, dtype=float)
	out[0], out[-1] = -float(outer), float(outer)
	return out


def _yaw_integral_gain(spec) -> float:
	"""Steady-state value of a yaw-integral input per radian of held yaw error:
	integral_scale / (1 - leak) (the leaky sum compute_features builds)."""
	leak = getattr(spec, "yaw_integral_leak", None)
	leak = float(spec.integral_leak if leak is None else leak)
	return float(spec.integral_scale) / max(1.0 - leak, 1e-9)


def _dense_inner_for(name: str, spec, yaw_dense: bool, tilt_dense: bool, yaw_trim_dense: bool = False,
                     gyro_z_dense: bool = False, gyro_xy_ladder: str | None = None,
                     yaw_integral_dense: bool = False):
	"""The fixed inner cuts of feature `name` under the dense ladders, or None."""
	if name in YAW_LEAD_FEATURES:
		return DENSE_YAW_LEAD_CUTS_RAD
	if yaw_integral_dense and name in YAW_INTEGRAL_DENSE_FEATURES:
		return DENSE_YAW_INTEGRAL_CUTS
	if gyro_z_dense and name in YAW_RATE_FEATURES:
		return DENSE_GYRO_Z_INNER_RAD_S
	if gyro_xy_ladder is not None and name in ROLL_PITCH_RATE_FEATURES:
		return GYRO_XY_LADDERS[gyro_xy_ladder]
	if yaw_trim_dense and name in YAW_PROPORTIONAL_FEATURES:
		return DENSE_YAW_TRIM_INNER_RAD
	if yaw_dense and name in YAW_ERROR_FEATURES:
		gain = _yaw_integral_gain(spec) if name in YAW_INTEGRAL_FEATURES else 1.0
		return tuple(c * gain for c in DENSE_YAW_INNER_RAD)
	if tilt_dense and name in TILT_ERROR_FEATURES:
		return DENSE_TILT_INNER_RAD
	return None


def _yaw_outer_for(name: str, yaw_dense: bool, yaw_trim_dense: bool, yaw_err_outer_deg) -> float | None:
	"""CTRL-76 (L3): the fixed outer cut (rad) of a proportional yaw-error input on the
	dense yaw ladder, or None (flag off, another ladder, or not a proportional yaw input)."""
	if yaw_err_outer_deg is None or not yaw_dense or yaw_trim_dense:
		return None
	return float(np.radians(float(yaw_err_outer_deg))) if name in YAW_PROPORTIONAL_FEATURES else None


def _check_yaw_integral_dense(spec) -> None:
	"""CTRL-79: the fixed yaw-integral ladder is exactly 2 * len(cuts) thresholds on an input
	the layout has — refuse anything else (a wider ladder would grow quantile pairs, a
	narrower one would drop fixed cuts, an absent input would silently no-op)."""
	names = [d.name for d in feature_layout(spec)]
	if not any(n in YAW_INTEGRAL_DENSE_FEATURES for n in names):
		raise ValueError("yaw-integral dense ladder: the layout has no yaw_err_i input (--obs-yaw-err-i)")
	want = 2 * len(DENSE_YAW_INTEGRAL_CUTS)
	if int(spec.bits_per_feature) != want:
		raise ValueError(f"yaw-integral dense ladder: {want} fixed cuts need bits_per_feature == {want} "
		                 f"(got {spec.bits_per_feature})")


def _has_yaw_lead(spec) -> bool:
	"""CTRL-80: the layout carries the yaw LEAD input, whose ladder is exactly
	2 * len(cuts) fixed thresholds — refuse any other width (a wider ladder would grow
	quantile pairs, a narrower one would drop fixed cuts)."""
	if not any(d.name in YAW_LEAD_FEATURES for d in feature_layout(spec)):
		return False
	want = 2 * len(DENSE_YAW_LEAD_CUTS_RAD)
	if int(spec.bits_per_feature) != want:
		raise ValueError(f"yaw-lead ladder: {want} fixed cuts need bits_per_feature == {want} "
		                 f"(got {spec.bits_per_feature})")
	return True


def _track_range_cuts(spec, track_range) -> list:
	"""CTRL-107 (--track-input-range): per feature, the fixed physical-range cuts of a tracking
	row the TrackInputRange names, else None. Refuses a spec naming rows the layout lacks."""
	if track_range is None:
		return [None] * spec.num_features()
	names = [d.name for d in feature_layout(spec)]
	track_range.check_layout(names)
	out = []
	for n in names:
		g = track_range.group_of(n)
		out.append(None if g is None else track_range.cuts(g[0], g[1], int(spec.bits_per_feature)))
	return out


def _outer_twin_cuts(spec) -> list:
	"""CTRL-132 (--obs-outer-twins): per feature, the fixed outer-range ladder of an outer twin row
	(outer_twins.OuterTwins.cuts, from the spec's own SPEC string), else None. CTRL-144
	(--obs-accz-twin): acc_z_o takes the g-centred ladder (accz_twin.AccZTwin.cuts). Off = all None."""
	twins = getattr(spec, "obs_outer_twins", None)
	accz = getattr(spec, "obs_accz_twin", None)
	mids = getattr(spec, "obs_mid_twins", None)
	if not twins and not accz and not mids:
		return [None] * spec.num_features()
	from .accz_twin import ACCZ_TWIN, AccZTwin
	from .mid_twins import MidTwins
	from .outer_twins import OuterTwins
	ot = OuterTwins.parse(twins) if twins else None
	az = AccZTwin.parse(accz) if accz else None
	mt = MidTwins.parse(mids) if mids else None
	bpf = int(spec.bits_per_feature)
	return [_twin_row_cuts(d.name, ot, az, mt, bpf, ACCZ_TWIN) for d in feature_layout(spec)]


def _twin_row_cuts(name, ot, az, mt, bpf, accz_twin):
	"""One row's fixed twin ladder (outer / acc_z / CTRL-157 mid), or None for a non-twin row."""
	g = ot.group_of(name) if ot is not None else None
	if g is not None:
		return ot.cuts(g[0], g[1], bpf)
	if az is not None and name == accz_twin:
		return az.cuts(bpf)
	m = mt.group_of(name) if mt is not None else None
	return mt.cuts(m[0], m[1], bpf) if m is not None else None


def _check_accz_twin_past_source(spec, thresholds: list) -> None:
	"""CTRL-144: the acc_z twin's first cuts must lie past acc_z's FITTED outer cuts (AccZTwin.check_source,
	spec §1a) — checked on every fit, since the source ladder is per-run. No-op when the flag is off."""
	accz = getattr(spec, "obs_accz_twin", None)
	if not accz:
		return
	from .accz_twin import ACCZ_SOURCE, AccZTwin
	bpf = int(spec.bits_per_feature)
	f = [d.name for d in feature_layout(spec)].index(ACCZ_SOURCE)
	AccZTwin.parse(accz).check_source(thresholds[f * bpf:(f + 1) * bpf], bpf)


def _outer_range_reach(spec, outer_range) -> list:
	"""CTRL-128 (--input-outer-range): per feature, (K, B) of the row group the InputOuterRange names,
	else None. Refuses a spec naming rows the layout lacks, or a K the ladder width leaves nothing to move."""
	if outer_range is None:
		return [None] * spec.num_features()
	names = [d.name for d in feature_layout(spec)]
	outer_range.check_layout(names)
	outer_range.check_bpf(int(spec.bits_per_feature))
	return [outer_range.group_of(n) for n in names]


def _warped_quantile_thresholds(arr: np.ndarray, bpf: int, outer_quantile, gamma) -> np.ndarray:
	"""The non-uniform quantile ladders: outer_quantile spans [q, 1-q] (option C, 10/08/2026),
	and the E3 gamma warp pulls quantile POSITIONS toward 0.5 (the median) with |2q-1|^gamma,
	gamma>1 → threshold VALUES cluster near the feature's hover region → finer decode where the
	controller actually settles. Without either, the ladder is wnn.ram.quantile_cuts (CTRL-171)."""
	if outer_quantile is not None:
		lo_q = float(outer_quantile)
		qs = np.linspace(lo_q, 1.0 - lo_q, bpf)
	else:
		qs = np.linspace(1.0 / (bpf + 1), bpf / (bpf + 1), bpf)
	if gamma and gamma != 1.0:
		qs = 0.5 + np.sign(qs - 0.5) * 0.5 * np.abs(2.0 * qs - 1.0) ** gamma
	return np.quantile(arr, qs)


def _thresholds_from_samples(samples_per_feature, spec, method, outer_quantile, extra_samples,
                             ladder: str = "quantile", yaw_centred: bool = False,
                             yaw_dense: bool = False, tilt_dense: bool = False,
                             yaw_trim_dense: bool = False, gyro_z_dense: bool = False,
                             gyro_xy_ladder: str | None = None, yaw_err_outer_deg: float | None = None,
                             yaw_integral_dense: bool = False, track_range=None,
                             outer_range=None, inner_cuts=None) -> list[float]:
	"""Per-feature thermometer thresholds from the sampled operating distribution
	(base 9 + enabled H2 extras) — shared by the Python reference-rollout fitter and
	the Rust training-cascade sampler (CTRL-17 G1). ladder="centred" (CTRL-48) swaps
	the quantile rule for _centred_thresholds on feature_layout.ZERO_REFERENCED
	features; every other feature keeps the quantile ladder. track_range (CTRL-107,
	a TrackInputRange) gives the tracking rows it names their fixed physical-range
	ladder and touches no other row; None = byte-identical. outer_range (CTRL-128, an
	InputOuterRange) then moves the OUTER cuts of the rows it names out to their physical
	range, keeping each row's K innermost cut pairs; None = byte-identical. inner_cuts (CTRL-149, a
	DenseInnerCuts) re-values the fixed inner cuts of the dense ladders it names (same count); None = byte-identical."""
	nf = spec.num_features()
	bpf = spec.bits_per_feature
	track_cuts = _track_range_cuts(spec, track_range)
	twin_cuts = _outer_twin_cuts(spec)  # CTRL-132
	fz_row = [d.name == THRUST_ERR_ROW for d in feature_layout(spec)]  # CTRL-144 B
	outer_reach = _outer_range_reach(spec, outer_range)
	zero_ref = [d.zero_ref for d in feature_layout(spec)] if ladder == "centred" else [False] * nf
	yaw_c = [d.name in YAW_ERROR_FEATURES for d in feature_layout(spec)] if yaw_centred else [False] * nf
	if yaw_integral_dense:
		_check_yaw_integral_dense(spec)
	any_dense = (yaw_dense or tilt_dense or yaw_trim_dense or gyro_z_dense or gyro_xy_ladder is not None
	             or yaw_integral_dense or _has_yaw_lead(spec))
	dense_inner = [_dense_inner_for(d.name, spec, yaw_dense and yaw_centred, tilt_dense, yaw_trim_dense, gyro_z_dense,
	                                gyro_xy_ladder, yaw_integral_dense=yaw_integral_dense)
	               for d in feature_layout(spec)] if any_dense else [None] * nf
	if inner_cuts is not None:  # CTRL-149
		dense_inner = [inner_cuts.override(d.name, dense_inner[f]) for f, d in enumerate(feature_layout(spec))]
	fixed_outer = [_yaw_outer_for(d.name, yaw_dense and yaw_centred, yaw_trim_dense, yaw_err_outer_deg)
	               for d in feature_layout(spec)]
	thresholds = []
	for f in range(nf):
		# STUDENT STATES (option A, 10/08/2026). The fitter rolls out PID — a BETTER
		# controller than the student — so the ladder is fitted on a distribution the
		# student never visits: DAgger covariate shift, but in the INPUT
		# REPRESENTATION, where no amount of training can repair it. `extra_samples`
		# carries per-feature values collected from a real student rollout; they are
		# CONCATENATED with the teacher's rather than replacing them, so the ladder
		# covers both the recovery the teacher demonstrates and the excursions the
		# student actually makes.
		_samples = samples_per_feature[f]
		if extra_samples is not None and f < len(extra_samples) and extra_samples[f]:
			_samples = list(_samples) + list(extra_samples[f])
		arr = np.array(_samples, dtype=float)
		if arr.size == 0:
			# Feature never observed (constant target?). Fall back to [-1, 1] linear.
			arr = np.array([-1.0, 1.0])
		if twin_cuts[f] is not None:
			ts = twin_cuts[f]
		elif track_cuts[f] is not None:
			ts = track_cuts[f]
		elif method == "quantile" and fz_row[f]:
			ts = thrust_err_cuts(_centred_thresholds(arr, bpf, outer_quantile), getattr(spec, "obs_thrust_err_cuts", None))
		elif method == "quantile" and dense_inner[f] is not None:
			ts = _dense_thresholds(arr, bpf, dense_inner[f], outer_quantile)
			if fixed_outer[f] is not None:
				ts = _with_fixed_outer(ts, fixed_outer[f], len(dense_inner[f]))
		elif method == "quantile" and yaw_c[f]:
			ts = _yaw_centred_thresholds(arr, bpf, outer_quantile)
		elif method == "quantile" and zero_ref[f]:
			ts = _centred_thresholds(arr, bpf, outer_quantile)
		elif method == "quantile":
			# Uniform percentiles 1/(bpf+1)..bpf/(bpf+1)
			# COVERAGE MARGIN (option C, 10/08/2026). The default outer quantiles are
			# 1/(b+1) and b/(b+1) — with b=8 that is 0.111/0.889, so ~22% of the
			# operating distribution falls OUTSIDE the ladder by construction and
			# saturates to an all-0/all-1 code. That is survivable for the settled
			# window and expensive for the transient, where a saturated encoder is
			# blind exactly when the controller is furthest from target (measured:
			# calib=5deg lost stable as well as steady, 2/2 seeds). outer_quantile
			# reaches further into the tails: 0.02 spans [0.02, 0.98]. None keeps the
			# legacy positions.
			# The legacy ladder (no outer_quantile, gamma 1) IS the uniform quantile rule,
			# shared with the IDS encoder since CTRL-171 (controller ABI 106): one
			# implementation, wnn.ram.quantile_cuts. The outer_quantile / gamma variants
			# place their cuts at other positions and keep their own rule.
			gamma = getattr(spec, "threshold_gamma", 1.0)
			if outer_quantile is None and not (gamma and gamma != 1.0):
				ts = uniform_quantile_cuts(arr, bpf)
			else:
				ts = _warped_quantile_thresholds(arr, bpf, outer_quantile, gamma)
		elif method == "linear":
			lo, hi = float(arr.min()), float(arr.max())
			# If lo == hi (constant feature), spread by ±1 around it
			if hi - lo < 1e-9:
				lo, hi = lo - 1.0, hi + 1.0
			ts = np.linspace(lo, hi, bpf, endpoint=False)
		else:
			raise ValueError(f"unknown method: {method!r}")
		if outer_reach[f] is not None:
			ts = outer_range.reach(ts, outer_reach[f][0], outer_reach[f][1])
		thresholds.extend(float(t) for t in ts)
	_check_accz_twin_past_source(spec, thresholds)  # CTRL-144
	return thresholds


def fit_thresholds_from_pid_rollouts(
	spec: ControllerSpec,
	num_episodes: int = 20,
	seed: int = 0,
	method: str = "quantile",
	geometry=None,        # Optional[GeometryConfig] — N-rotor TRUE table (sim side)
	alloc=None,           # Optional[AllocResidualConfig] — baseline driver gains
	episode_config=None,  # Optional[EpisodeConfig] — the OPERATING regime (see below)
	extra_samples=None,   # Optional[list[list[float]]] — per-feature student states
	calibration: "ThresholdCalibration | None" = None,   # CTRL-48; None = num_episodes, flown, quantile
) -> list[float]:
	"""Per-feature thermometer thresholds — fit_calibration(...).thresholds (see there)."""
	return fit_calibration(spec, num_episodes, seed, method, geometry, alloc, episode_config,
	                       extra_samples, calibration).thresholds


def fit_calibration(
	spec: ControllerSpec,
	num_episodes: int = 20,
	seed: int = 0,
	method: str = "quantile",
	geometry=None,
	alloc=None,
	episode_config=None,
	extra_samples=None,
	calibration: "ThresholdCalibration | None" = None,
) -> CalibrationFit:
	"""Fit the ladder AND report the features whose calibration samples have ZERO
	spread (CTRL-48 B, --drop-constant-features: measured, never a name list).
	`calibration` (ThresholdCalibration) sets episodes / regime / ladder; None keeps
	the legacy call (num_episodes, flown, quantile), byte-identical."""
	cal = calibration or ThresholdCalibration(episodes=int(num_episodes))
	extra = _pooled_extra_samples(spec, cal, extra_samples)
	samples = _calibration_samples(spec, cal, seed, geometry, alloc, episode_config)
	thresholds = _thresholds_from_samples(samples, spec, method, cal.outer_quantile, extra,
	                                      ladder=cal.ladder, yaw_centred=cal.yaw_centred,
	                                      yaw_dense=cal.yaw_dense, tilt_dense=cal.tilt_dense,
	                                      yaw_trim_dense=cal.yaw_trim_dense, gyro_z_dense=cal.gyro_z_dense,
	                                      gyro_xy_ladder=cal.gyro_xy_ladder, yaw_err_outer_deg=cal.yaw_err_outer_deg,
	                                      yaw_integral_dense=cal.yaw_integral_dense, track_range=cal.track_range,
	                                      outer_range=cal.outer_range, inner_cuts=cal.inner_cuts)
	constant = _zero_spread_features(samples, extra)
	# CTRL-101 §2.1 item 8: a tracking row that calibrated constant is refused (whatever the
	# drop flag) — the run would train blind to the reference.
	from wnn.control.tracking import refuse_constant_track_rows
	refuse_constant_track_rows(spec, constant)
	return CalibrationFit(thresholds=thresholds, constant_features=constant)


def _pooled_extra_samples(spec, cal: "ThresholdCalibration", extra_samples):
	"""The student samples pooled with the teacher's: the run's refit (carried in the
	calibration, so every fit site gets it) or a caller's explicit `extra_samples` —
	never both (two sources for one pool is a plumbing error, not a union)."""
	if cal.student_samples is None:
		return extra_samples
	if extra_samples is not None:
		raise ValueError("fit_calibration: extra_samples AND calibration.student_samples — pass one")
	if len(cal.student_samples) != spec.num_features():
		raise ValueError(f"fit_calibration: the refit's student samples have {len(cal.student_samples)} "
		                 f"features, this spec has {spec.num_features()} — a different feature layout "
		                 "than the grid winner the samples were collected from")
	return cal.student_samples


def _zero_spread_features(samples_per_feature, extra_samples) -> tuple[int, ...]:
	"""Features whose pooled samples (teacher + student) never vary (max == min)."""
	out = []
	for f, col in enumerate(samples_per_feature):
		extra = list(extra_samples[f]) if extra_samples is not None and f < len(extra_samples) else []
		vals = list(col) + extra
		if vals and max(vals) == min(vals):
			out.append(f)
	return tuple(out)


def _calibration_segments(episode_config, cal: "ThresholdCalibration", seed: int) -> list:
	"""(episode config, episodes, seed) blocks the ladder is pooled over: the flown
	regime, plus under train_mix one episode per curriculum tilt (own seed stream)."""
	import dataclasses
	segs = [(episode_config, int(cal.episodes), int(seed))]
	for i, tilt in enumerate(cal.mix_tilts_deg()):
		ss = int(np.random.SeedSequence([int(seed), 0x48, i]).generate_state(1, np.uint64)[0]) & ((1 << 63) - 1)
		segs.append((dataclasses.replace(episode_config, max_initial_tilt_rad=math.radians(tilt)), 1, ss))
	return segs


def _training_cascade_samples(spec, episode_config, cal: "ThresholdCalibration", seed: int):
	"""Per-feature samples from the Rust training-cascade sampler, pooled over the
	calibration segments (one segment = the ABI-44 call exactly)."""
	from wnn.control import _accel as ra
	# CTRL-147 (ruling D2): regime "self" — the untrained student flies the same training draws itself
	# (teacher-free: the Rust sampler runs under TEACHER_NONE). Every other regime: the teacher cascade.
	sampler = ra.sample_self_flown_features if cal.regime == "self" else ra.sample_calibration_features
	pooled = None
	for ec_s, n, seed_s in _calibration_segments(episode_config, cal, seed):
		part = sampler(
			_feature_controller(spec), reference_packed_config(ec_s), int(n), int(seed_s))
		pooled = [list(c) for c in part] if pooled is None else [p + list(c) for p, c in zip(pooled, part)]
	return pooled


def _calibration_samples(spec, cal: "ThresholdCalibration", seed, geometry, alloc, episode_config):
	"""Per-feature calibration samples by running reference-driven rollouts.

	⚠️ CALIBRATE ON THE REGIME YOU FLY (09/08/2026). The rollout config used to be
	hardcoded at 30° initial tilt while every production recipe flies `--tilt 5.0`,
	so the thermometer was quantile-fitted on a state distribution ~6× wider than
	the controller ever visits. Quantile spacing puts bins where the data is, so a
	30° transient spends resolution on states that never occur in a 5° episode and
	coarsens the near-zero region — exactly where the hold floor lives (the steady
	metric is the mean error over the settled window). Pass the run's real
	`episode_config` and the thermometer calibrates on the operating regime.

	`None` keeps the legacy 30° config, so the ~60 scripts/tests that call this
	without an episode config are unchanged — but every production path in
	phased_ga / controller_grid_search passes `ec`.

	Quad (default): PID drives sim.step. Overactuated (geometry set): the
	allocator-LQR baseline drives step_n on the TRUE table, so the
	thermometer calibrates on the residual policy's actual operating region.

	Args:
		spec:         ControllerSpec for the controller architecture.
		num_episodes: reference rollouts used to gather sensor distribution data.
		seed:         RNG seed for reproducibility.
		method:       'quantile' (uniformly spaced quantiles → distributive
		              thermometer) or 'linear' (min/max linear spacing).

	Returns:
		samples_per_feature: one list of samples per feature.
	"""
	rng = np.random.default_rng(seed)
	num_episodes = int(cal.episodes)
	# SCOPE C STAGE 1 (13/08/2026): when the run flies TRANSLATION, the ladder
	# must be fit on that plant. Otherwise z/vz/collective are identically 0
	# during calibration and their thermometer thresholds all come out 0.0 —
	# measured: span 0.0000 on all three, so COLLECTIVE became a constant and
	# ALT_ERR/VZ carried one sign bit each instead of eight, while still costing
	# 24 address bits. Strictly worse than not having the features.
	#
	# Scoped deliberately to translation runs: switching the ATTITUDE-only
	# calibration to the airframe would shift every banked result, which is a
	# separate decision (see the note returned to Luiz 13/08).
	_ec_af = getattr(episode_config, "airframe", None) if episode_config is not None else None
	_ec_translation = bool(getattr(episode_config, "translation", False)) if episode_config is not None else False
	# CALIBRATION-PLANT A/B (13/08/2026, task #11): --calib-airframe fits the
	# ladder on the airframe we actually fly even for ATTITUDE-ONLY runs. Default
	# False = the historical synthetic-plant fit, so every banked run is
	# bit-identical until the A/B says otherwise. Adoption is a lineage break
	# (~85% of 30-bit addresses move), hence a flag and a paired experiment
	# rather than a silent flip.
	_stage1_cal = _calib_plant_gate(episode_config)
	# CTRL-17 G1 (26/09/2026): under TRANSLATION the ladder is fitted on the
	# TRAINING cascade, in Rust (ram_controller.sample_calibration_features): the
	# training episode's mass/vertical/horizontal draws, weather and motor lag, the
	# firmware PID inside the same altitude + position loops the DAgger labels come
	# from. The attitude-only PID below left all four xy features at 0.0 (every
	# threshold 0 — a sign-only code) and fitted alt_err/vz on an uncontrolled
	# drift. Attitude-only and overactuated runs keep the Python rollout below,
	# byte-identical.
	if _stage1_cal and _ec_translation and geometry is None:
		return _training_cascade_samples(spec, episode_config, cal, seed)
	# Block 10 L3: the Python rollout below feeds the student's alt_err RAW. With the
	# altitude integrator on, only the Rust training cascade produces the reshaped input.
	if getattr(episode_config, "alt_integral", "off") != "off":
		raise ValueError("alt_integral is on: the thermometer must be fitted on the Rust training cascade "
		                 "(translation, no overactuated geometry) — the Python calibration rollout has no integrator")
	# CTRL-48: the curriculum-tilt pool is built from the training cascade's sampler;
	# the legacy Python rollout below has no such sampler — refuse, never ignore.
	if cal.regime != "flown":
		raise ValueError(f"calibration regime {cal.regime!r} needs the training-cascade sampler "
		                 "(--translation with an --airframe); this run calibrates on the Python rollout.")
	sim = _calib_plant_sim(episode_config)
	_hover_pwm, _target_alt = 0.5, 0.0
	if _stage1_cal:
		_target_alt = float(getattr(episode_config, "target_altitude", 0.0))
	# Vertical dynamics only when the RUN has them; the calib-airframe arm on
	# an attitude-only run must stay attitude-only or it is not an A/B of the
	# ladder, it is an A/B of the plant.
	if _stage1_cal and _ec_translation:
		sim.set_translation(float(_ec_af.mass))
		_hover_pwm = sim.hover_pwm()
	# AXIS F: the ladder is fit on the CONDITION's PID rollouts (spec §1), so the
	# calibration plant carries the run's motor lag too — applied AFTER the plant
	# is chosen (airframe or synthetic). 0.0 = no call = the banked fit,
	# bit-identical.
	_ec_lag = float(getattr(episode_config, "motor_lag_s", 0.0)) if episode_config is not None else 0.0
	if _ec_lag > 0.0:
		sim.set_motor_lag(_ec_lag)
	if geometry is not None:
		from wnn.control._accel import AllocLqrRs
		sim.set_geometry([list(r) for r in geometry.rows])
		if geometry.rotor_asym is not None:
			sim.set_rotor_asym([float(x) for x in geometry.rotor_asym])
		nominal = (alloc.nominal_rows if alloc is not None and alloc.nominal_rows is not None
		           else geometry.rows)
		driver = AllocLqrRs(
			[list(r) for r in nominal],
			q_att=(alloc.q_att if alloc else 12.0), q_rate=(alloc.q_rate if alloc else 1.0),
			r_ctrl=(alloc.r_ctrl if alloc else 1.0), tau_max=(alloc.tau_max if alloc else 0.144),
			f_hover=(alloc.f_hover if alloc else None),
			pinv_lambda=(alloc.pinv_lambda if alloc else 1e-6))
	elif _stage1_cal:
		# The firmware cascade commands mass*g/4, so it actually hovers — the
		# legacy PID sits at 0.5 and would fall, corrupting the accel ladder.
		from wnn.control.pid_firmware import AttitudePidFirmware
		pid = AttitudePidFirmware(_ec_af, _ec_af.gains())
	else:
		pid = AttitudePID(AttitudePIDConfig())
	cfg = episode_config or EpisodeConfig(
		dt=0.001, steps_per_episode=2000,
		max_initial_tilt_rad=math.radians(30.0),
		max_initial_yaw_rad=math.radians(30.0),
		max_initial_body_rate=0.5, max_initial_yaw_rate=0.3,
	)

	# Collect per-feature samples across rollouts. The base 9 (gyro/accel/target)
	# are read directly; H2 extras (tilt/per-axis/integrals) come from the Rust
	# getter on a feature-extraction controller, so the thermometer calibrates on
	# the SAME values step() produces (single source of truth — no Python re-derive).
	nf = spec.num_features()
	needs_extras = nf > NUM_FEATURES
	samples_per_feature: list[list[float]] = [[] for _ in range(nf)]
	feat_ctl = _feature_controller(spec) if needs_extras else None

	for ep_idx in range(num_episodes):
		ep_seed = int(rng.integers(0, 2**32 - 1))
		ep_rng = np.random.default_rng(ep_seed)
		# Run one PID episode while recording sensor values at every step.
		# Re-do the inner loop directly (rather than via run_episode) so we
		# can capture every sample.
		from .training import (_sample_initial_state, _euler_to_quat_xyz,  # type: ignore
		                       apply_disturbance)
		init_q, init_omega = _sample_initial_state(
			ep_rng,
			cfg.max_initial_tilt_rad,
			cfg.max_initial_yaw_rad,
			cfg.max_initial_body_rate,
			cfg.max_initial_yaw_rate,
		)
		sim.reset(q=list(init_q), omega=list(init_omega))
		# CALIBRATE ON THE PLANT WE FLY (10/08/2026). The fitter used a CLEAN sim
		# while every run flies a disturbance, so the ladder never saw the sustained
		# bias the controller spends its whole settled window fighting — the very
		# regime the `steady` metric measures. Mirrors training.py's per-episode
		# arming (apply_disturbance after the IC draw, clear otherwise) so the
		# calibration distribution comes from the SAME weather as the rollouts.
		_dist = getattr(cfg, "disturbance", None)
		if _dist is not None:
			apply_disturbance(sim, _dist, ep_rng)
		else:
			sim.clear_disturbance()
		if geometry is None:
			pid.reset()
		_ep_coll = _hover_pwm
		if _stage1_cal and _ec_translation:
			sim.set_vertical_state(
				float(ep_rng.uniform(-1.0, 1.0) * getattr(cfg, "max_initial_alt_offset_m", 0.0)),
				float(ep_rng.uniform(-1.0, 1.0) * getattr(cfg, "max_initial_vz", 0.0)))
			# The commanded collective VARIES per episode in a real run, so it must
			# vary here too — a constant would leave its ladder degenerate (span 0)
			# and the feature would carry no information at all.
			_jit = float(getattr(cfg, "collective_cmd_jitter", 0.0))
			_ep_coll = float(_hover_pwm * (1.0 + ep_rng.uniform(-_jit, _jit))) if _jit > 0 else _hover_pwm
		if feat_ctl is not None:
			feat_ctl.reset()   # zero the integral accumulators per episode
			if _stage1_cal and _ec_translation:
				feat_ctl.set_collective_anchor(_ep_coll)
		# obs_pwm ladder fix (13/09/2026): feat_ctl is UNTRAINED, so its own
		# accumulator never leaves the anchor and the pwm features it samples were
		# CONSTANT — a quantile ladder of a constant is degenerate (every threshold
		# = anchor; the first deploy deviation flipped all 32 pwm bits and every
		# lookup missed: arm B `_bd` s2 flew 0.0%/57°). Deploy's accumulator holds
		# the student's PREVIOUS action, so the teacher's previous action is the
		# proxy — same substitution the fitter already makes for every feature.
		_pwm_obs = bool(getattr(spec, "obs_pwm", False)) and feat_ctl is not None
		_prev_pwm = [float(_ep_coll)] * 4
		target = (0.0, 0.0, 0.0)
		for _ in range(cfg.steps_per_episode):
			gyro, accel = sim.read_imu()
			q = sim.quaternion
			pwm = (driver.step(list(q), list(gyro), list(target)) if geometry is not None
			       else pid.step(q, gyro, target))
			# Record base-9 sensor samples (unchanged).
			samples_per_feature[0].append(float(gyro[0]))
			samples_per_feature[1].append(float(gyro[1]))
			samples_per_feature[2].append(float(gyro[2]))
			samples_per_feature[3].append(float(accel[0]))
			samples_per_feature[4].append(float(accel[1]))
			samples_per_feature[5].append(float(accel[2]))
			samples_per_feature[6].append(float(target[0]))
			samples_per_feature[7].append(float(target[1]))
			samples_per_feature[8].append(float(target[2]))
			# H2 extras: drive the feature controller (same gyro/accel/target, in
			# order, with per-episode reset) so its integral state matches a real
			# rollout, then read indices [9, nf) from the getter.
			if feat_ctl is not None:
				if _stage1_cal and _ec_translation:
					feat_ctl.set_vertical_obs(_ep_coll,
					                          _target_alt - sim.altitude,
					                          sim.vertical_velocity)
				if _pwm_obs:
					feat_ctl.set_pwm_accumulator(_prev_pwm)
				feat_ctl.step(list(gyro), list(accel), list(target))
				# CTRL-39: the PID flies, not feat_ctl — its d̂ observer and lagged
				# obs_pwm actuator twin must read what the plant received.
				feat_ctl.observe_applied([float(v) for v in pwm])
				feats = feat_ctl.get_last_feature_vector()
				if _pwm_obs and len(pwm) == 4:
					_prev_pwm = [float(v) for v in pwm]
				for k in range(NUM_FEATURES, nf):
					samples_per_feature[k].append(float(feats[k]))
			if geometry is not None:
				sim.step_n(list(pwm))
			else:
				sim.step(list(pwm))
			if sim.is_unstable():
				break

	_cascade_columns_from_training_cascade(samples_per_feature, spec, episode_config, cal, seed)
	return samples_per_feature


def _cascade_columns_from_training_cascade(samples_per_feature, spec, episode_config,
                                           cal: "ThresholdCalibration", seed: int) -> None:
	"""CTRL-38: refit the cascade blocks' columns (feature_layout.cascade_columns — by
	layout, NOT the tail: the CTRL-46 bias predictor sits after them when on) on rollouts
	that actually PRODUCE them. This Python rollout flies a PID
	the feature controller does not see: the controller's rate integrator would
	integrate its own zero setpoint and its d̂ observer would read its own untrained
	command. The Rust sampler flies the training cascade (teacher through the cascade's
	inner stage), lends the student the flown rate loop and feeds its observer the
	applied command (calib_sampler.rs). Only the new columns are replaced, so every
	other feature's ladder is byte-identical to the blocks-off control arm."""
	cols = _cascade_refit_columns(spec)
	if not cols:
		return
	if episode_config is None or getattr(episode_config, "airframe", None) is None:
		raise ValueError("--obs-rate-i / --obs-rate-err / --obs-cascade-dhat(-residual): the threshold fit needs the run's "
		                 "EpisodeConfig with its airframe (the cascade blocks are sampled on the "
		                 "training cascade) — got none.")
	rust = _training_cascade_samples(spec, episode_config, cal, seed)
	if len(rust) != len(samples_per_feature):
		raise ValueError(f"cascade refit: the training-cascade sampler returned {len(rust)} feature "
		                 f"columns, the layout has {len(samples_per_feature)}")
	for f in cols:
		samples_per_feature[f] = [float(v) for v in rust[f]]


def _cascade_refit_columns(spec) -> range:
	"""The cascade blocks' feature indices, from the layout table (the one Python mirror of
	compute_features' order). Tail arithmetic (range(nf - n, nf)) covered the bias
	predictor's two columns and missed the first two cascade ones whenever both were on."""
	from wnn.control.feature_layout import cascade_columns
	cols = cascade_columns(spec)
	n_cas = ctbr_cascade_feature_count(getattr(spec, "ctbr", None))
	if len(cols) != n_cas:
		raise ValueError(f"cascade refit: the layout has {len(cols)} cascade columns, "
		                 f"CtbrSpec counts {n_cas}")
	return cols


def random_connectivity(spec: ControllerSpec, seed: int = 0) -> tuple[list[int], list[int]]:
	"""Structured connectivity for a coherent recurrent FSM.

	For the network to behave as one automaton (not N disjoint mini-automata),
	every state neuron and every output neuron must observe the FULL state
	(see DFA argument: the next-state/output of any neuron depends on which
	GLOBAL state we are in). So we FORCE all state bits into each neuron's
	connections, and only the INPUT connections are sampled (the legitimate
	feature-selection / generalization knob the GA later optimizes).

	State layer input space:  [sensor window (K*F*b) | prev_state (2*n_state)].
	    Each neuron: all 2*n_state state bits + (state_bits_per_neuron - 2*n_state)
	    sampled sensor-window bits.
	Output layer input space (Mealy): [current frame (F*b) | new_state (2*n_state)].
	    Each neuron: all 2*n_state state bits + (output_bits_per_neuron - 2*n_state)
	    sampled current-frame bits.
	"""
	rng = np.random.default_rng(seed)
	n_state = spec.state_neurons
	state_bits = n_state  # forced prefix = 1 bit (MSB)/state neuron (08/06/2026; was 2·n_state)
	# 27/06 frame-misalignment fix: ACTUAL feature count (base 9 + obs extras), so the
	# forced state-prefix offsets match the Rust controller's sensor_total/frame_bits.
	nf = spec.num_features()
	sensor_window = spec.input_window_k * nf * spec.bits_per_feature
	sensor_frame = nf * spec.bits_per_feature

	n_state_sampled = spec.state_bits_per_neuron - state_bits
	n_out_sampled = spec.output_bits_per_neuron - state_bits
	if n_state_sampled < 0 or n_out_sampled < 0:
		raise ValueError(
			f"bits_per_neuron must be >= state_neurons ({state_bits}) for full-state "
			f"connectivity: state={spec.state_bits_per_neuron}, output={spec.output_bits_per_neuron}"
		)

	# State layer: state bits live at [sensor_window, sensor_window+state_bits).
	state_state_idx = list(range(sensor_window, sensor_window + state_bits))
	state_conn: list[int] = []
	for _ in range(n_state):
		sampled = (rng.choice(sensor_window, size=min(n_state_sampled, sensor_window), replace=False).tolist()
		           if n_state_sampled > 0 else [])
		state_conn.extend(state_state_idx + [int(x) for x in sampled])

	# Output layer (Mealy): state bits live at [sensor_frame, sensor_frame+state_bits).
	out_state_idx = list(range(sensor_frame, sensor_frame + state_bits))
	num_output_neurons = spec.num_motors * spec.levels_per_motor
	output_conn: list[int] = []
	for _ in range(num_output_neurons):
		sampled = (rng.choice(sensor_frame, size=min(n_out_sampled, sensor_frame), replace=False).tolist()
		           if n_out_sampled > 0 else [])
		output_conn.extend(out_state_idx + [int(x) for x in sampled])

	return [int(x) for x in state_conn], [int(x) for x in output_conn]


def collect_student_feature_samples(genome, episode_config, num_episodes: int,
                                    seed: int) -> list[list[float]]:
	"""Roll out a TRAINED STUDENT and harvest the feature values it actually visits —
	on the SAME plant the teacher ladder is fitted on (the pairing _calib_plant_sim
	guarantees for the Python path):

	  * training-cascade runs (translation + airframe, no geometry — the teacher fit
	    is `_training_cascade_samples`): the Rust sampler (ABI 49) flies the student
	    through the DAgger trainer's own rollout on the same reference config. This
	    is every real-life recipe (specific-force IMU, rotor drag, Mahony, cascade,
	    delta law), which the Python loop below cannot fly and refused;
	  * attitude-only runs: the Python loop below (_collect_student_python), byte-
	    identical to the 10/08 collector the E1 refit cells flew.

	Overactuated (geometry) runs are refused: the Python loop has no step_n."""
	if getattr(episode_config, "geometry", None) is not None:
		raise NotImplementedError("collect_student_feature_samples: overactuated (geometry) runs are not "
		                          "supported — the student rollout would fly the quad mixer.")
	if _calib_plant_gate(episode_config) and bool(getattr(episode_config, "translation", False)):
		return _collect_student_rust(genome, episode_config, num_episodes, seed)
	return _collect_student_python(genome, episode_config, num_episodes, seed)


def _collect_student_rust(genome, episode_config, num_episodes: int, seed: int) -> list[list[float]]:
	"""The training-cascade student sampler (ram_controller.sample_student_features)."""
	from wnn.control import _accel as ra
	cols = ra.sample_student_features(build_controller(genome), reference_packed_config(episode_config),
	                                  int(num_episodes), int(seed))
	return [[float(v) for v in col] for col in cols]


def _collect_student_python(genome, episode_config, num_episodes: int,
                            seed: int) -> list[list[float]]:
	"""Roll out a TRAINED STUDENT and harvest the feature values it actually visits
	(attitude-only plant).

	The point of option A (10/08/2026). `fit_thresholds_from_pid_rollouts` rolls out
	PID — a better controller than the student — so the ladder is fitted on states
	the student never occupies and saturates on the excursions it does make. This
	returns per-feature sample lists suitable for that function's `extra_samples`,
	closing the loop on the STUDENT's own distribution instead of the teacher's.

	SIZING MATTERS. A quantile fit over ~10 x steps teacher samples ignores a
	handful of outliers — measured, 2 extreme values per feature moved the total
	ladder span 1.00x. Call this with enough episodes that the student's samples are
	the same ORDER as the teacher's, or A is a placebo that looks implemented
	(pinned by tests/test_threshold_student_coverage.py).

	THE CALLER OWES A RETRAIN. Refitting shifts the thermometer, hence the ADDRESS
	function, hence every learned cell — the paper-critical THRESHOLD MISALIGNMENT
	finding. A refit is only valid if the memory is retrained under the new ladder;
	--threshold-refit-from-student re-runs the GRID stage for exactly that reason.

	Uses the SAME plant the student flies (episode_config carries the disturbance),
	and the controller's OWN feature extractor via get_last_feature_vector(), so the
	values are byte-for-byte the ones step() thermometer-encodes — no Python
	re-derivation that could drift from the Rust definition.
	"""
	import numpy as np
	from .training import _sample_initial_state, apply_disturbance

	from .training import refuse_python_abi32_plant
	refuse_python_abi32_plant(episode_config, "collect_student_feature_samples (attitude-only path)")
	ctl = build_controller(genome)
	# Same plant gate as the teacher fit (19/09/2026): a refit on the synthetic
	# plant under an airframe run would re-fit the ladder on the wrong aircraft.
	sim = _calib_plant_sim(episode_config)
	# AXIS F: same plant the student flies (the docstring's promise) — lag included.
	_lag = float(getattr(episode_config, "motor_lag_s", 0.0))
	if _lag > 0.0:
		sim.set_motor_lag(_lag)
	# ABI 35: the student's d̂ observer subtracts the plant's LAGGED actuator — same T.
	ctl.set_observer_motor_lag(_lag)
	rng = np.random.default_rng(seed)
	nf = genome.spec.num_features()
	samples: list[list[float]] = [[] for _ in range(nf)]
	target = [0.0, 0.0, 0.0]

	for _ in range(num_episodes):
		ep_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
		init_q, init_omega = _sample_initial_state(
			ep_rng,
			episode_config.max_initial_tilt_rad,
			episode_config.max_initial_yaw_rad,
			episode_config.max_initial_body_rate,
			episode_config.max_initial_yaw_rate,
		)
		sim.reset(q=list(init_q), omega=list(init_omega))
		dist = getattr(episode_config, "disturbance", None)
		if dist is not None:
			apply_disturbance(sim, dist, ep_rng)
		else:
			sim.clear_disturbance()
		ctl.reset()
		ctl.seed_att_estimator(list(init_q))  # ABI 32: no-op unless obs_att_estimator
		for _step in range(episode_config.steps_per_episode):
			gyro, accel = sim.read_imu()
			pwm = ctl.step(list(gyro), list(accel), target)
			feats = ctl.get_last_feature_vector()
			for f in range(min(nf, len(feats))):
				samples[f].append(float(feats[f]))
			sim.step(list(pwm))
	return samples


def _stage1_train_kwargs(ec) -> dict:
	"""SCOPE C STAGE 1: the vertical-channel fields RewardGatedConfigPacked needs
	so the TRAINING rollout flies the same plant the scorer does.

	Empty when translation is off, which is what keeps every pre-stage-1 run
	bit-identical (the Rust defaults are all inert). af_mass comes from the
	airframe: it is a PLANT parameter, randomized per episode by mass_jitter,
	and never a feature."""
	if not getattr(ec, "translation", False):
		return {}
	af = getattr(ec, "airframe", None)
	if af is None:
		raise ValueError("EpisodeConfig.translation requires an airframe — mass is a "
		                 "plant parameter and the synthetic default has none.")
	# CTRL-83 D2: the nominal-mass anchor is a LINEAGE switch — passed only when on, so a
	# true-mass run's trainer config is the byte-identical ABI-65 call.
	anchor = {"anchor_nominal_mass": True} if ec.anchor_nominal() else {}
	return dict(
		**anchor,
		translation=True,
		af_mass=float(af.mass),
		# --train-mass-jitter (TRAINING hosts only) else --mass-jitter.
		mass_jitter=(float(ec.train_mass_jitter_value()) if hasattr(ec, "train_mass_jitter_value")
		             else float(getattr(ec, "mass_jitter", 0.0))),
		alt_offset=float(getattr(ec, "max_initial_alt_offset_m", 0.0)),
		init_vz=float(getattr(ec, "max_initial_vz", 0.0)),
		collective_jitter=float(getattr(ec, "collective_cmd_jitter", 0.0)),
		target_altitude=float(getattr(ec, "target_altitude", 0.0)),
		# STAGE 2 (14/08): xy_offset doubles as the enable — 0.0 draws NOTHING
		# in the trainer, keeping every stage-1 run's rng sequence intact.
		xy_offset=float(getattr(ec, "max_initial_xy_offset_m", 0.0)),
		# λ_alt / λ_pos are NOT plant fields: _gate_lambda_kwargs owns them (G4).
	)


def _gate_lambda_kwargs(rg) -> dict:
	"""CTRL-17 G4: λ_alt / λ_pos for the Rust DAgger gate + per-round checkpoint.
	rg.gate_lambda_* when resolved (phased_ga: explicit flag, else derived from the
	rank weights — wnn.control.gate_lambdas), else the episode config's reward-
	shaping λ. Empty off translation: the Rust defaults (0) are the attitude-only
	gate, and step_reward never reads them there."""
	ec = getattr(rg, "episode_config", None)
	if not getattr(ec, "translation", False):
		return {}
	lam_alt = getattr(rg, "gate_lambda_alt", None)
	lam_pos = getattr(rg, "gate_lambda_pos", None)
	return dict(
		lambda_alt=float(getattr(ec, "lambda_alt", 0.0) if lam_alt is None else lam_alt),
		lambda_pos=float(getattr(ec, "lambda_pos", 0.0) if lam_pos is None else lam_pos),
	)


def _reference_asym_kwargs(ec, priv: bool) -> dict:
	"""_train_asym_kwargs for a REFERENCE rollout, minus `track_att_ref` (CTRL-123, 05/12/2026).

	track_att_ref only moves the G5 TRACKING attitude-error reference, and a reference rollout scores
	nothing: it gets no att_err_tilt_ref (see the G5 note below), so the ctor refused
	track_att_ref=now ('needs track and att_err_tilt_ref') and every --track-att-ref now run died in
	the calibration sampler. The key is absent under the default 'led', so flag-off is byte-identical."""
	kw = _train_asym_kwargs(ec, priv=priv)
	kw.pop("track_att_ref", None)
	return kw


def reference_packed_config(ec, teacher: str = "pid", teacher_hover_mode: str = "derived"):
	"""The RewardGatedConfigPacked a REFERENCE rollout flies (CTRL-17 G1/G2): the
	threshold-calibration sampler and the MEMORY recorder. Same plant, weather,
	motor lag, translation draws and teacher cascade as the training rollout —
	built from the same helpers (_plant_train_kwargs, _dist_packed_fields_ec) —
	with the teacher driving at the episode config's own tilt (no curriculum).
	`teacher` defaults to the airframe's firmware PID cascade ("pid"); the recorder
	passes the run's DAgger teacher when it has one."""
	from wnn.control import _accel as ra
	(dist_en, dist_tb, dist_gs, dist_gtc, dist_ma, dist_gys, dist_gbw, dist_acs,
	 dist_dp, dist_dls, dist_ods, dist_tsj) = _dist_packed_fields_ec(ec)
	return ra.RewardGatedConfigPacked(
		steps_per_episode=int(ec.steps_per_episode),
		teacher=_TEACHER_IDS[teacher],
		curriculum=False,
		full_tilt_deg=math.degrees(float(ec.max_initial_tilt_rad)),
		dt=float(ec.dt),
		max_initial_yaw_rad=float(ec.max_initial_yaw_rad),
		max_initial_body_rate=float(ec.max_initial_body_rate),
		max_initial_yaw_rate=float(ec.max_initial_yaw_rate),
		expert_drives=True,
		dist_enabled=dist_en, dist_tau_bias=dist_tb,
		dist_gust_sigma=dist_gs, dist_gust_tau_c=dist_gtc,
		dist_motor_asym=dist_ma, dist_gyro_sigma=dist_gys,
		dist_gyro_bias_walk=dist_gbw, dist_accel_sigma=dist_acs,
		dist_dropout_prob=dist_dp, dist_dropout_len_steps=dist_dls,
		dist_obs_delay_steps=dist_ods, dist_torque_scale_jitter=dist_tsj,
		# CTRL-92: the privileged teacher rides along only when THIS rollout's teacher is mpcof.
		**_reference_asym_kwargs(ec, priv=(teacher == "mpcof")),
		teacher_hover_mode=_TEACHER_HOVER_MODES[teacher_hover_mode],
		**_plant_train_kwargs(ec),
		**ec.motor_lag_kwargs(),
		**ec.alt_integral_kwargs(),  # block 10 L3 (ABI 51)
		# ABI 32: the calibration sampler + MEMORY recorder fly the real-life
		# plant too (AirframeRs::from_cfg arms it). Nothing is SCORED here, so
		# the G5 reference is not passed.
		**ec.imu_kwargs(),
	)


def _airframe_train_kwargs(ec) -> dict:
	"""The airframe PLANT + firmware PID cascade for RewardGatedConfigPacked —
	EXACTLY what the classical scorer hands score_classical_baseline
	(EpisodeConfig.airframe_kwargs), minus af_dt: the trainer takes `dt`, which
	every site already passes, and AirframeRs::from_cfg reads cfg.dt.

	PAPER-CRITICAL GAP closed 19/09/2026: before this the trainer received only
	af_mass, so every --airframe run TRAINED on the synthetic plant (k_thrust
	2.4, hover 0.20) and SCORED on the airframe (cf21: k_thrust 0.2, hover
	0.694), and its teachers derived synthetic-plant labels. af_pid_* ride
	along so the trainer's PID teacher (id 0) is the same firmware cascade the
	scorer's PID rival runs. Empty when no airframe is set — the Rust defaults
	ARE the synthetic plant, which keeps the parity anchors bit-identical."""
	if getattr(ec, "airframe", None) is None:
		return {}
	kw = dict(ec.airframe_kwargs())
	kw.pop("af_dt", None)
	return kw


def _plant_train_kwargs(ec) -> dict:
	"""Everything plant-side the trainer config takes: airframe + cascade
	(_airframe_train_kwargs) and the stage-1 vertical channel
	(_stage1_train_kwargs, the sole owner of af_mass). One owner per key —
	a duplicate kwarg would raise at the ctor, so assert disjointness here."""
	af, s1 = _airframe_train_kwargs(ec), _stage1_train_kwargs(ec)
	assert not (af.keys() & s1.keys()), af.keys() & s1.keys()
	return {**af, **s1}


def _trainer_plant_kwargs(rg) -> dict:
	"""_plant_train_kwargs for the DAgger TRAINER config only (09/11/2026, idea #4).

	--train-xy-offset / --train-init-vxy widen the trainer's horizontal starts (the
	--rg-*-tilt-deg pattern: the trainer's rollouts AND its per-round checkpoint eval
	fly them). reference_packed_config (calibration sampler, MEMORY recorder) and every
	scorer keep _plant_train_kwargs(ec) — the run's own --xy-offset, at rest. Unset ⇒
	the very same dict, so the trainer call is byte-identical; init_vxy is passed only
	when > 0, so an unset run never names the ABI-48 kwarg."""
	kw = _plant_train_kwargs(rg.episode_config)
	xy = getattr(rg, "train_xy_offset", None)
	vxy = float(getattr(rg, "train_init_vxy", 0.0) or 0.0)
	if (xy is not None or vxy > 0.0) and float(kw.get("xy_offset", 0.0)) <= 0.0:
		raise ValueError("train_xy_offset / train_init_vxy need the horizontal channel "
		                 "(translation with max_initial_xy_offset_m > 0) — they would be ignored.")
	if xy is not None:
		kw["xy_offset"] = float(xy)
	if vxy > 0.0:
		kw["init_vxy"] = vxy
	return kw


def _target_levels_kwarg(ra, spec) -> dict:
	"""TARGET-LEVELS (16/08/2026, arm R) forwarding — split-deploy safe.

	The known failure mode (dagger_train.rs, the obs_pos_err_xy incident): an
	unexpected kwarg raises TypeError, which the caller catches and silently
	degrades to the per-genome Python trainer — a run REQUESTING redundancy
	would train legacy targets with only a warning. So: when the flag is off,
	pass nothing (byte-identical call on any wheel); when it is on, require the
	installed wheel to support it and fail LOUDLY if not.
	"""
	tl = int(getattr(spec, 'target_levels', 0) or 0)
	if tl == 0:
		return {}
	sig = getattr(ra.dagger_train_batch_inplace, '__text_signature__', '') or ''
	if 'target_levels' not in sig:
		raise RuntimeError(
			f"target_levels={tl} requested but the installed ram_controller wheel "
			f"predates it — install the staged wheel before flying arm R "
			f"(a silent fallback here would train LEGACY targets and mislabel the run).")
	return {'target_levels': tl}


def _label_kwargs(spec) -> dict:
	"""DAgger label knobs for the batched trainer, FAIL-LOUD like target_levels:
	passed only when non-default, and refused when the installed wheel predates
	them — a silent fallback would train the LEGACY label and mislabel the run."""
	from wnn.control import _accel as ra
	out = {}
	s = float(getattr(spec, 'delta_label_scale', 1.0) or 1.0)
	if s != 1.0:
		out['delta_label_scale'] = s
	if bool(getattr(spec, 'dagger_label_delta', False)):
		out['dagger_label_delta'] = True
	if not out:
		return {}
	sig = getattr(ra.dagger_train_batch_inplace, '__text_signature__', '') or ''
	missing = [k for k in out if k not in sig]
	if missing:
		raise RuntimeError(
			f"{missing} requested but the installed ram_controller wheel predates "
			f"them — install the staged wheel before flying this arm.")
	return out


def _metrics_from_scored(scored: list) -> list:
	"""[(reward, metrics dict)] from the scorer → [ControllerMetrics] (score_genomes and the
	CTRL-84 score_mlp share it, so an MLP row carries exactly the WNN row's fields)."""
	from wnn.ram.metrics import ControllerMetrics as Metrics
	# jerk + mono from the SAME scoring dict the arch stages use → the MEMORY
	# stage now ranks on them identically (the orthogonality fix).
	return [Metrics(reward=float(r), stable_rate=float(m.get("stable_rate", 0.0)), fitness=float(r),
	                mean_attitude_error_deg=float(m.get("mean_attitude_error_deg", 0.0)),
	                motor_jerk_mean=(float(m["mean_pwm_jerk"]) if m.get("mean_pwm_jerk") is not None else None),
	                mono_violations_total=(float(m["mono_violations"]) if m.get("mono_violations") is not None else None),
	                mean_steady_error_deg=(float(m["mean_steady_error_deg"]) if m.get("mean_steady_error_deg") is not None else None),
	                mean_effort=(float(m["mean_effort"]) if m.get("mean_effort") is not None else None),
	                mean_position_error_m=(float(m["mean_position_error_m"])
	                                       if m.get("mean_position_error_m") is not None else None),
	                mean_altitude_error_m=(float(m["mean_altitude_error_m"])
	                                       if m.get("mean_altitude_error_m") is not None else None),
	                mean_dx_m=(float(m["mean_dx_m"]) if m.get("mean_dx_m") is not None else None),
	                mean_dy_m=(float(m["mean_dy_m"]) if m.get("mean_dy_m") is not None else None),
	                mean_position_hold_m=m.get("mean_position_hold_m"),
	                mean_dz_hold_m=m.get("mean_dz_hold_m"),
	                mean_mid_error_deg=m.get("mean_mid_error_deg"),  # ABI 60 (None unless armed)
	                episode_err_p99_deg=m.get("episode_err_p99_deg"))  # CTRL-58 (None unless armed)
	        for (r, m) in scored]


def build_controller(genome: ControllerGenome) -> WnnController:
	"""Instantiate a Rust WnnController from a ControllerGenome and apply
	all learned cells. The Rust controller takes connectivity at
	construction time and cell writes via the per-layer write methods."""
	spec = genome.spec
	c = WnnController(
		num_motors=spec.num_motors,
		levels_per_motor=spec.levels_per_motor,
		bits_per_feature=spec.bits_per_feature,
		input_window_k=spec.input_window_k,
		state_neurons=spec.state_neurons,
		state_bits_per_neuron=spec.state_bits_per_neuron,
		output_bits_per_neuron=spec.output_bits_per_neuron,
		thresholds=genome.thresholds,
		state_connections=genome.state_connections,
		output_connections=genome.output_connections,
		delta_control=spec.delta_control,
		delta_max=spec.delta_max,
		delta_leak=spec.delta_leak, delta_gamma=getattr(spec, 'delta_gamma', 1.0), delta_label_scale=getattr(spec, 'delta_label_scale', 1.0), dagger_label_delta=getattr(spec, 'dagger_label_delta', False),
		obs_tilt_p=spec.obs_tilt_p,
		obs_tilt_i=spec.obs_tilt_i,
		obs_peraxis_p=spec.obs_peraxis_p,
		obs_peraxis_i=spec.obs_peraxis_i, obs_peraxis_yaw=spec.obs_peraxis_yaw, obs_pwm=spec.obs_pwm, obs_yaw_err=spec.obs_yaw_err, obs_yaw_err_i=spec.obs_yaw_err_i,
		obs_collective_cmd=spec.obs_collective_cmd, obs_alt_err=spec.obs_alt_err, obs_vz=spec.obs_vz,
			obs_pos_err_xy=getattr(spec, 'obs_pos_err_xy', False), obs_vel_xy=getattr(spec, 'obs_vel_xy', False),
		obs_att_estimator=getattr(spec, 'obs_att_estimator', False), ctbr=ctbr_arg(spec),
		obs_att_bias_pred=getattr(spec, 'obs_att_bias_pred', False),  # CTRL-46 (ABI 46)
		yaw_integral_leak=getattr(spec, 'yaw_integral_leak', None),  # ARM 3 (ABI 50)
		obs_tilt_ref_err=tilt_ref_err_kw(spec),  # block 10 L1 (ABI 51)
		obs_yaw_trim_err=yaw_trim_err_kw(spec),  # block 10 L2y (ABI 51)
		obs_yaw_trim_err_p=yaw_trim_err_p_kw(spec),  # block 10 L2y' (ABI 52)
		obs_yaw_from_att_est=yaw_from_att_est_kw(spec),  # lever 1 (ABI 55)
		delta_max_yaw=delta_max_yaw_kw(spec),  # ABI 57
		delta_leak_yaw=delta_leak_yaw_kw(spec),  # ABI 63 (CTRL-74)
		obs_yaw_lead=yaw_lead_kw(spec),  # ABI 64 (CTRL-80)
		obs_vel_err_xy=getattr(spec, 'obs_vel_err_xy', False),  # ABI 78 (CTRL-101)
		obs_acc_ref_xy=getattr(spec, 'obs_acc_ref_xy', False),  # ABI 78 (CTRL-101)
		obs_pos_err_xy_i=pos_err_xy_i_kw(spec), obs_outer_twins=outer_twins_kw(spec), obs_thrust_err=thrust_err_kw(spec),  # CTRL-131/132 (ABI 86), CTRL-144 B (ABI 88)
		yaw_trim_ff=yaw_trim_ff_kw(spec),  # ABI 58
		output_full_window=getattr(spec, 'output_full_window', False),
		frame_stride=int(getattr(spec, 'frame_stride', 1)),
			dhat_b=(list(spec.dhat_b) if spec.dhat_b is not None else None), dhat_l_gain=spec.dhat_l_gain, dhat_ff=getattr(spec, 'dhat_ff', False), dhat_ff_clamp=getattr(spec, 'dhat_ff_clamp', 0.30), dt=spec.dt,
		integral_leak=spec.integral_leak,
		integral_scale=spec.integral_scale, decouple_outputs=spec.decouple_outputs,
		action_repeat=spec.action_repeat,
		memory_mode=spec.memory_mode_int(),
		output_decode=spec.output_decode_int(),
	)
	_tl = int(getattr(spec, 'target_levels', 0) or 0)
	if _tl:
		# Old-wheel guard: silently training legacy targets under an arm-R label
		# is worse than failing (see _target_levels_kwarg).
		if not hasattr(c, 'set_target_levels'):
			raise RuntimeError("target_levels set but the installed wheel predates it")
		c.set_target_levels(_tl)
	if genome.cells_handle is not None:
		# Bulk Rust ingress: same canonicalising write path as the loops below,
		# zero per-cell Python objects.
		c.load_cells_handle(genome.cells_handle)
	for (n, addr, v) in genome.state_cells:
		c.write_state_cell(n, addr, v)
	for (n, addr, v) in genome.output_cells:
		c.write_output_cell(n, addr, v)
	return c


# ---------------------------------------------------------------------------
# Drone adapter: the ONLY place where drone vocabulary (motors, levels, sensor
# window) meets the domain-free RecurrentArchGenome. Keeps the generic genome
# reusable by any two-layer recurrent RAM arch (see recurrent_genome.py).
# ---------------------------------------------------------------------------

def arch_shape_from_spec(spec: ControllerSpec) -> "RecurrentArchShape":
	"""Project the drone ControllerSpec onto the genome's fixed structural
	constants: motors/levels → output count granularity, K·F·b → input spaces."""
	from .recurrent_genome import RecurrentArchShape
	# CRITICAL (27/06/2026 frame-misalignment fix): the input spaces MUST use the
	# controller's ACTUAL feature count (spec.num_features() = 9 base + enabled H2
	# obs extras), NOT the base-9 NUM_FEATURES. The Rust controller places the
	# recurrent state at input index sensor_total = input_window_k·num_features·bpf
	# (state layer) and frame_bits = num_features·bpf (output layer). to_connections()
	# builds the forced full-state prefix as range(input_space, input_space+prefix),
	# so input_space must EQUAL those offsets or the prefix lands inside the sensor
	# region — the controller never observes its own memory ⇒ memoryless ⇒ brittle.
	# With NUM_FEATURES=9 hardcoded, every obs-feature run (yaw-anchor, tilt-i, …) was
	# mis-wired (e.g. 10 feat ⇒ state at 320 but prefix targeted 288). obs-OFF (9 feat)
	# happened to align, which is why S16 was robust. See project_controller_frame_misalignment.
	nf = spec.num_features()
	# Output-neurogenesis granularity: normally num_motors (one PWM level = num_motors
	# output neurons). BINARY decodes each motor's levels via antagonist E/I halves
	# (levels 0..L/2 excitatory | L/2..L inhibitory, decoded 0.5+(ΣE−ΣI)/L — cell_mode.rs),
	# which needs an EVEN levels_per_motor for a symmetric split (odd L drifts the neutral
	# off 0.5). Double the quantum under BINARY so neurogenesis only ever steps by whole
	# EVEN level counts → the Rust WnnController's even-levels invariant always holds.
	# 04/08/2026: keyed on the DECODE, not the memory mode. The even-levels
	# invariant belongs to the antagonist E/I split, and until 03/08 antagonist was
	# welded to BINARY so "mode == BINARY" was an accurate proxy. Making
	# --output-decode orthogonal (ABI 21) broke that proxy: QUAD+antagonist got q=4,
	# so neurogenesis stepped by 4, produced on=92 → levels=23 (odd), and the Rust
	# controller rejected the shape → every affected genome silently fell back to the
	# ~3× slower Python reference path mid-run (caught on P4a, 04/08).
	# BINARY→antagonist and QUAD-without-flag→cumulative both resolve exactly as
	# before, so every prior cohort reproduces.
	q = spec.num_motors * 2 if spec.resolved_output_decode() == "antagonist" else spec.num_motors
	return RecurrentArchShape(
		# 08/06/2026: recurrent state output is now 1 bit/neuron (the QSR MSB =
		# fired/not), NOT 2 (the LSB was training-confidence, semantically wrong to
		# feed back). Halves the forced prefix (sn, not 2·sn). Must match the Rust
		# controller's state_bits_in = state_neurons.
		prefix_factor=1,  # state output = 1 bit (MSB) per state neuron
		state_input_space=spec.input_window_k * nf * spec.bits_per_feature,
		# ARM D: with the flag on the output layer samples the SAME K-frame window
		# the state layer reads; legacy = one frame (the Mealy current-observation
		# design). This is the ONLY line that widens the genome's legal space —
		# the Rust controller and shader read whatever indices the genome carries.
		output_input_space=(spec.input_window_k if getattr(spec, "output_full_window", False) else 1)
		                   * nf * spec.bits_per_feature,
		output_quantum=q,
	)


def spec_from_arch(genome: "RecurrentArchGenome", base: ControllerSpec) -> ControllerSpec:
	"""Rebuild a concrete ControllerSpec from a genome's evolved shape, inheriting
	EVERY other field from `base`. `levels_per_motor` is DERIVED from
	output_neurons / num_motors.

	dataclasses.replace, not a hand-written field copy (08/11/2026): the copy had
	silently dropped feature_balance_ratio, conn_policy, conn_policy_min and
	conn_mutation_scope, so every stage AFTER the first GA stage built its
	RecurrentArchConfig from the defaults (spread / free / no cap) whatever the CLI
	said — and it would have dropped the CTRL-45 receptive-field fields too."""
	return replace(
		base,
		levels_per_motor=genome.output_neurons // base.num_motors,
		state_neurons=genome.state_neurons,
		state_bits_per_neuron=genome.state_bits_per_neuron,
		output_bits_per_neuron=genome.output_bits_per_neuron,
	)


def controller_genome_from_arch(
	genome: "RecurrentArchGenome", base: ControllerSpec, thresholds: list[float],
	state_cells: list | None = None, output_cells: list | None = None,
) -> ControllerGenome:
	"""Materialize a generic arch genome into a concrete, buildable ControllerGenome
	(connectivity + thresholds + optional cells). Explicit cell args win; otherwise
	the genome's own MemoryPayload (if any) is used — so a unified genome carrying
	evolved/Lamarckian cells builds directly."""
	sc, oc = genome.to_connections()
	cells_handle = None
	if state_cells is None and output_cells is None and genome.cells is not None:
		# Stage B: hand the Rust handle through — build_controller bulk-loads it.
		# The old path materialised to_triples() here, one 3-int tuple per cell
		# per genome per score call (HOT in the MEMORY stage, where phased_ga
		# routes every generation through score_genomes).
		cells_handle = genome.cells
	return ControllerGenome(
		spec=spec_from_arch(genome, base),
		thresholds=thresholds,
		state_connections=sc,
		output_connections=oc,
		state_cells=state_cells or [],
		output_cells=output_cells or [],
		cells_handle=cells_handle,
	)


class ControllerEvaluator:
	"""Evaluate a controller genome over a held-out episode set.

	Mirrors the IDSEvaluator interface used by the GA/grid-search phases:
	  - `__init__(spec, num_episodes, seed)`: prepare the evaluator with
	    the architecture spec and the held-out episode plan.
	  - `evaluate(genome)`: returns (fitness_scalar, metrics_dict).
	  - `validate(genome)`: same as evaluate but for the final validation
	    checkpoint — uses a larger episode count for tighter statistics.

	The fitness scalar is `mean_reward`, which is negative (since reward =
	-attitude_error² typically). The GA should maximize fitness, so the
	convention matches: higher = better.
	"""

	def __init__(
		self,
		spec: ControllerSpec,
		num_eval_episodes: int = 30,
		num_validate_episodes: int = 100,
		seed: int = 0,
		episode_config: Optional[EpisodeConfig] = None,
		thresholds: Optional[list[float]] = None,
		rg_config=None,
		max_train_workers: int = 1,
		max_eval_workers_gpu: bool = True,
		fitness_seeds: int = 1,
		num_eval_folds: int = 1,
		score_crn: bool = False,
		train_spread: bool = False,
	):
		self.spec = spec
		# CTRL-87 (ABI 68): True ONLY on the GA SEARCH evaluators (grid, arch stages, MEMORY):
		# their scoring pools fly the TRAINING spread (EpisodeConfig.search_disturbance() wear,
		# train_lag_kwargs() per-episode lag). False (default) = every report evaluator — TEST
		# units, VAL stage-select, held-out rows — at the preset wear and the fixed lag. The
		# TRAINING inside any evaluator always reads the spread (_train_asym_kwargs).
		self.train_spread = bool(train_spread)
		# CRN fitness (03/09/2026): score EVERY genome on ALL K pools EVERY generation
		# (no rotation) and train every genome on the SAME fold seeds. Common random
		# numbers make the during-search fitness a deterministic function of the
		# genome, so a cached elite score IS its re-score and offspring sit the same
		# exam. Off = the 30/05 rotation (one pool per generation), which handed each
		# elite an immortal lucky-pool number. Search-only: the held-out REPORT
		# evaluators keep the default so the report protocol is unchanged.
		self.score_crn = bool(score_crn)
		self._crn_logged = False
		self.num_eval = num_eval_episodes
		self.num_validate = num_validate_episodes
		self.seed = seed
		# K-fold scoring (added 30/05/2026 post-Plan-A-v1-overfit diagnosis).
		# num_eval_folds=1 reproduces legacy single-pool behavior. With K>1, the
		# evaluator pre-generates K deterministic episode-pool seeds (from `seed`)
		# and rotates through them per evaluate_batch call. _active_score_seed is
		# what the GPU/CPU scoring paths read for episode IC sampling — defaults
		# to self.seed, gets overwritten to fold_seeds[k] when a fold is active.
		self.num_eval_folds = max(1, num_eval_folds)
		self._fold_seeds = [fold_pool_seed(seed, k) for k in range(self.num_eval_folds)]
		self._fold_counter = 0
		self._active_score_seed = seed
		# Per-episode sink (14/09/2026, diagnostic only). None = the scorer's
		# per-genome means, exactly as before. A list ⇒ every GPU scoring call
		# also appends one dict {seed, q0, omega0, z0, vz0, mass, coll, x0, y0,
		# episodes} where `episodes` are the kernel's per-episode rows
		# (score_with_episodes contract). The aggregate the run sees is unchanged
		# — the sink only stops the per-episode buffer being discarded. GPU
		# scorer only; the CPU scorer does not take the kwarg.
		self.per_episode_sink = None
		# CTRL-58 (ABI 59): the GA tail column. None (default) = off, the scorer calls are
		# byte-for-byte the old ones; a float = the cap (deg, the run's --gate-err) a diverged
		# episode counts as. Armed by phased_ga._wire_refine when --refine-w-tail > 0.
		self.episode_tail_cap_deg = None
		# CTRL-58 A2 amendment (ABI 60): the mid-window column. False (default) = the metrics
		# carry no mean_mid_error_deg (None), so every flag-off run — its gen lines, digests
		# and reports — is unchanged. Armed by phased_ga when --refine-w-mid > 0.
		self.score_mid_window = False
		# CTRL-151 (ABI 98): the stage-select HOLD wobble sink (wnn.control.hold_select). None (default)
		# = off, every scorer call byte-for-byte the old one; a list ⇒ every scoring call also asks the
		# scorer (CPU or GPU) for `tilt_wobble_out` and appends genome 0's per-episode wobble (rad, NaN =
		# diverged). Armed only on the stage-select VAL hold read.
		self.tilt_wobble_sink = None
		# CTRL-159 A2 (the batched VAL hold read): None (default) = off; a dict ⇒ every scoring call also asks
		# for `tilt_wobble_out` and appends EVERY genome's per-episode wobble under its index in the
		# score_genomes batch (genome-major, the scorers' layout). The same scorer call as the per-candidate
		# read, so each member's values equal its solo read (pinned in ctrl159_batched_wobble_tests.rs).
		self.tilt_wobble_by_genome = None
		# CTRL-162 (the batched VAL tracking screen, --select-screen): None (default) = off; a dict ⇒ every Metal
		# scoring call also asks for the per-episode rows (per_episode=True, the per-candidate tail read's own
		# kwarg) and appends EVERY genome's rows under its index in the score_genomes batch. The rows carry the
		# in-call genome index in column 0; the split maps it back (ctrl159_batched_wobble_tests.rs pins a
		# member's batched rows == its solo rows). GPU scorer only, like per_episode_sink.
		self.episode_rows_by_genome = None
		self._wob_genome_index: dict = {}
		self.episode_config = episode_config or EpisodeConfig(
			dt=0.001, steps_per_episode=2000,
			max_initial_tilt_rad=math.radians(30.0),
			max_initial_yaw_rad=math.radians(30.0),
			max_initial_body_rate=0.5, max_initial_yaw_rate=0.3,
		)
		# Each evaluator owns its own AttitudeSim (cheap to construct;
		# stateless across episodes after reset).
		self._sim = AttitudeSim()
		# H4 axis curriculum: when set to a generation count, evaluate_batch ramps
		# the active axes roll → roll+pitch → all over those gens (training IC +
		# in-search eval IC). None ⇒ full 3-axis always. The HELD-OUT report builds
		# its OWN evaluator (curriculum None) so it always measures the full problem.
		self.axis_curriculum_gens: Optional[int] = None
		# H4 (7-phase): a FIXED active-axis mask for this evaluator, used by the
		# combinatorial curriculum (singles→pairs→triple). When set it overrides
		# the per-gen ramp entirely — every generation in the sub-phase trains +
		# scores on exactly these axes. None ⇒ ramp (legacy) or full 3-axis.
		self.fixed_axes: Optional[tuple] = None
		self._cur_axes: tuple = (True, True, True)
		# Generation counter for the curriculum — advanced once per GA batch-eval
		# (the Lamarckian path drops the framework's generation arg, so we count).
		self._generation: int = -1
		# GA-path config: shared (PID-fit) thresholds held across all genomes,
		# and the inner-loop trainer config (carries target_source = C1 "pid" /
		# C2 "student"). Lazily filled if not supplied.
		self.thresholds = thresholds
		self.rg_config = rg_config
		# CPU across-genome parallelism for the inner training step. Each genome
		# has its own WnnController (independent), so threads parallelise the
		# GIL-releasing Rust solver. Capped to coexist with the IDS worker.
		self.max_train_workers = max_train_workers
		# Use the GPU-batched Metal kernel for the closed-loop SCORING step
		# (training stays CPU). Falls back to CPU if Metal is unavailable.
		# TOGGLE (09/07/2026): WNN_CONTROLLER_GPU_EVAL=0 forces CPU scoring — needed
		# when the IDS worker owns the GPU (its non-preemptible 46M-row kernels starve
		# the controller's command buffer for tens of minutes). env=0 overrides the
		# constructor arg; default (unset/1) keeps GPU scoring.
		# 3-way: 0/false → CPU (rayon), 1/unset → GPU (default), 2/hybrid → run BOTH
		# concurrently over shape-groups (GPU worker + CPU rayon pull from a shared
		# queue; if the GPU stalls on its last group the CPU steals it). Hybrid uses
		# the GPU in the gaps between the worker's kernels and CPU the rest.
		# CTRL-54: the two scorers differ by ~1e-3 relative (not bit-identical), so
		# "cpu"/"hybrid" and any mid-run CPU fallback change scores vs "gpu" and can
		# fork a GA run — never mix devices inside one run you will compare.
		self.eval_mode = eval_mode_from_env()
		# Back-compat flag (score_population reads it): True for gpu OR hybrid.
		self.max_eval_workers_gpu = max_eval_workers_gpu and self.eval_mode != "cpu"
		# Multi-seed genome fitness (A): the inner loop is chaotic, so the SAME
		# connectivity yields different controllers per training seed. Averaging
		# the closed-loop score over K independent train+score seeds gives the GA
		# a stable estimate to climb (variance ÷√K) instead of selecting noise.
		self.fitness_seeds = fitness_seeds

	def advance_generation(self) -> None:
		"""Bump the curriculum generation (call once per GA generation's batch eval)."""
		self._generation += 1

	def _active_axes(self, generation) -> tuple:
		"""Per-gen axis mask for the curriculum: 1st third roll, 2nd +pitch, last all."""
		# 7-phase combinatorial curriculum: a fixed mask for the whole sub-phase
		# takes precedence over the per-gen ramp (and over full-3-axis).
		if self.fixed_axes is not None:
			return self.fixed_axes
		g = self.axis_curriculum_gens
		if not g or generation is None:
			return (True, True, True)
		third = max(1, g // 3)
		if generation < third:
			return (True, False, False)
		if generation < 2 * third:
			return (True, True, False)
		return (True, True, True)

	def evaluate(self, genome: ControllerGenome) -> tuple[float, dict]:
		"""Returns (fitness, metrics) over num_eval episodes."""
		controller = build_controller(genome)
		action_fn = make_wnn_action_fn(controller)
		mean_reward, metrics = fitness_function(
			action_fn, self._sim, self.episode_config,
			num_episodes=self.num_eval, seed=self.seed,
		)
		return mean_reward, metrics

	def validate(self, genome: ControllerGenome) -> tuple[float, dict]:
		"""Higher-episode-count validation pass for the final checkpoint."""
		controller = build_controller(genome)
		action_fn = make_wnn_action_fn(controller)
		mean_reward, metrics = fitness_function(
			action_fn, self._sim, self.episode_config,
			num_episodes=self.num_validate, seed=self.seed + 1_000_000,
		)
		return mean_reward, metrics

	def train_and_evaluate(
		self,
		thresholds: list[float],
		state_connections: list[int],
		output_connections: list[int],
		dagger_config=None,
	) -> tuple[float, dict]:
		"""DAGGER-train a controller with the given connectivity, then score it.

		The controller analog of training+evaluating an IDS genome: the GA
		supplies connectivity (+ PID-fit thresholds); DAGGER fills the QSR
		cells by rolling out the student and labelling with the PID teacher;
		we return the closed-loop fitness. This is what
		`architecture_type='controller'` grid_search/ga flows call per genome.

		The final score is recomputed with the evaluator's own seed so it is
		directly comparable to `evaluate()` / `evaluate_pid_baseline()` (same
		held-out episode set), independent of DAGGER's internal eval seed.
		"""
		from .dagger import DaggerConfig, train_dagger

		cfg = dagger_config or DaggerConfig(
			seed=self.seed,
			eval_episodes=self.num_eval,
			episode_config=self.episode_config,
		)
		controller, dagger_stats = train_dagger(
			self.spec, thresholds, state_connections, output_connections, cfg,
		)
		# Score the trained controller on the evaluator's episode set (fresh
		# recurrent state, matching build_controller's fresh-state convention).
		controller.reset()
		action_fn = make_wnn_action_fn(controller)
		fitness, metrics = fitness_function(
			action_fn, self._sim, self.episode_config,
			num_episodes=self.num_eval, seed=self.seed,
		)
		metrics["dagger"] = {
			k: dagger_stats[k] for k in (
				"iter_fitness", "iter_mean_err_deg", "iter_stable_rate",
				"iter_beta", "best_iter", "best_fitness", "final_fitness",
				"train_steps",
			)
		}
		return fitness, metrics

	def evaluate_pid_baseline(self) -> tuple[float, dict]:
		"""Run the PID baseline over the same episode set for direct comparison.
		Returns (mean_reward, metrics) — same shape as evaluate()."""
		pid = AttitudePID(AttitudePIDConfig())
		action_fn = make_pid_action_fn(pid)
		return fitness_function(
			action_fn, self._sim, self.episode_config,
			num_episodes=self.num_eval, seed=self.seed,
		)

	# ------------------------------------------------------------------
	# GA-facing batch interface (consumed by ControllerGAStrategy.optimize via
	# evaluate_fn / batch_evaluate_fn). A "genome" here is duck-typed: anything
	# with .state_connections / .output_connections (a FiniteStateGenome). The
	# shared self.thresholds + self.rg_config make the genome carry ONLY the
	# evolvable connectivity — cells are produced per-genome by the inner loop.
	# ------------------------------------------------------------------

	# ------------------------------------------------------------------
	# Compatibility shims so the shared Experiment orchestration (built around
	# the IDS ClusterGenome model) can construct + run a controller flow as a
	# first-class peer. These are only read by the orchestration's bookkeeping;
	# the controller's actual sizing comes from self.spec. vocab_size = the
	# output-neuron count (a benign positive int); there are no clusters/parts.
	# ------------------------------------------------------------------

	@property
	def vocab_size(self) -> int:
		return self.spec.num_motors * self.spec.levels_per_motor

	@property
	def num_clusters(self) -> int:
		return self.vocab_size

	@property
	def num_parts(self) -> int:
		return 1

	@property
	def total_input_bits(self) -> int:
		# State-layer input size: sensor window + recurrent-state bits. Benign for
		# the orchestration's bookkeeping; the controller's real wiring is in the genome.
		# Uses ACTUAL feature count (base 9 + obs extras) — 27/06 frame-misalignment fix.
		return (self.spec.input_window_k * self.spec.num_features() * self.spec.bits_per_feature
		        + self.spec.state_neurons)  # 1 bit (MSB)/state neuron (was 2·)

	def _ensure_ga_ready(self):
		from .reward_gated import RewardGatedConfig
		if self.thresholds is None:
			self.thresholds = fit_thresholds_from_pid_rollouts(self.spec, num_episodes=10, seed=self.seed)
		if self.rg_config is None:
			self.rg_config = RewardGatedConfig(seed=self.seed, episode_config=self.episode_config)

	def _materialize(self, genome) -> tuple:
		"""(spec, state_connections, output_connections) for either genome type.

		Fixed-shape FiniteStateGenome carries .state_connections + shares self.spec.
		Variable-shape RecurrentArchGenome rebuilds its own spec (via spec_from_arch)
		and connectivity (via to_connections) — so one evaluator drives both."""
		if hasattr(genome, "to_connections") and hasattr(genome, "shape"):
			sc, oc = genome.to_connections()
			return spec_from_arch(genome, self.spec), sc, oc
		return self.spec, genome.state_connections, genome.output_connections

	def _shape_key(self, genome) -> tuple:
		"""GPU-batch grouping key — the dims score_controllers_metal applies
		uniformly. Fixed-shape genomes all collapse to one key (= self.spec)."""
		spec, _sc, _oc = self._materialize(genome)
		return (spec.num_motors, spec.levels_per_motor, spec.state_neurons,
		        spec.state_bits_per_neuron, spec.output_bits_per_neuron)

	def _train_genome(self, genome, seed: int):
		"""Inner-train one genome's cells (C1 or C2 per rg_config.target_source)
		with the given training seed. Returns (WnnController, stats).

		Lamarckian warm-start: if the genome carries inherited cells (genome.cells),
		training starts FROM them (write_back stamps them; 4a remap keeps them valid
		across arch genesis). GA/TS genomes carry no cells → empty start, unchanged.

		Rust fast-path (29/05/2026): if `WNN_RUST_DAGGER=1` and the accelerator
		exposes `dagger_train_inplace`, run the full reward-gated training loop
		natively in Rust (one Python↔Rust crossing per genome, vs ~288K per-step
		crossings in the Python path). 30-100× speedup on the M4 Max for the GA
		pop-build hot path. Algorithmically equivalent to the Python reference;
		RNG values differ bit-for-bit from numpy (Rust uses SmallRng) but produce
		statistically equivalent training distributions. Falls through to Python
		on any error to preserve correctness."""
		spec, sc, oc = self._materialize(genome)
		init_s = init_o = None
		cells = getattr(genome, "cells", None)
		if cells is not None:
			init_s, init_o = cells.to_triples()
		return self._train_core(spec, sc, oc, init_s, init_o, seed)

	def _train_core(self, spec, sc, oc, init_s, init_o, seed):
		"""Train ONE controller from explicit init cells (the shared core of
		_train_genome and the K-fold accumulate loop). init_s/init_o are cell
		triples to warm-start from (None = empty memory). Rust fast-path with the
		Python reward_gated_train reference as fallback."""
		if _rust_dagger_enabled():
			try:
				return self._train_genome_rust(spec, sc, oc, init_s, init_o, seed)
			except Exception as e:
				# Loud (once-per-process): the Python fallback is ~3× slower AND
				# silently drops jerk/mono unless those are plumbed — so a silent
				# degrade here is exactly the trap we just fixed. Make it visible.
				if not getattr(self, "_rust_dagger_warned", False):
					import sys
					print(f"[ControllerEvaluator] ⚠️ Rust DAGGER FELL BACK to the slow Python "
					      f"reference path: {e}. (Set WNN_RUST_DAGGER=0 to silence if intentional.)",
					      file=sys.stderr, flush=True)
					self._rust_dagger_warned = True

		from .reward_gated import reward_gated_train
		import copy
		rg = copy.copy(self.rg_config)
		rg.seed = seed
		rg.progress = False
		return reward_gated_train(spec, self.thresholds, sc, oc, rg,
		                          init_state_cells=init_s, init_output_cells=init_o)

	def _train_genomes_rust_batched(self, genomes, tasks, init_override=None):
		"""B.5-var batched fast-path. ONE Rust call for the whole task list;
		per-genome shape vectors let Rayon parallelize across genomes regardless
		of whether their shapes match.

		Run-level dims (num_motors / levels_per_motor / bits_per_feature /
		input_window_k) are shared scalars — they don't change across genomes
		in any GA dimension. Per-genome shape (state_neurons,
		state_bits_per_neuron, output_bits_per_neuron) flows in as Vec<usize>;
		each Rayon task constructs its own WnnController with its own shape.

		Pre-29/05/2026 this method grouped by shape and called Rust once per
		group, which for variable-shape GAs (Neurons, Bits) produced many
		small calls (~30-50 groups of 4-7 candidates each), defeating the
		batching win. Now a single call handles the entire task list.

		Returns list[(controller, stats_dict)] in task-order.
		"""
		from wnn.control import _accel as ra

		# Materialize per-task: (spec, sc, oc, init_s, init_o, seed).
		mats = []
		for ti, (gi, seed_list) in enumerate(tasks):
			spec, sc, oc = self._materialize(genomes[gi])
			if init_override is not None:
				init_h = init_override[ti]
			else:
				cells = getattr(genomes[gi], "cells", None)
				init_h = cells if cells is not None else ra.GenomeCells()
			mats.append((spec, sc, oc, init_h, [int(s) for s in seed_list]))

		# Sanity: TRULY run-level dims (num_motors / bits_per_feature /
		# input_window_k) must agree. levels_per_motor IS per-genome because
		# spec_from_arch derives it from output_neurons // num_motors, and the
		# Neurons GA mutates output_neurons (29/05/2026 fix).
		first_spec = mats[0][0]
		for (s, *_) in mats[1:]:
			assert (s.num_motors, s.bits_per_feature, s.input_window_k) == (
				first_spec.num_motors, first_spec.bits_per_feature,
				first_spec.input_window_k), (
				"num_motors / bits_per_feature / input_window_k must be uniform "
				"across the batch; levels_per_motor / state_neurons / state_bits "
				"/ output_bits may vary (and are passed per-genome).")

		# Build packed config ONCE.
		rg = self.rg_config
		# W2 disturbances → the in-search training rollouts (train-under-weather).
		(dist_en, dist_tb, dist_gs, dist_gtc, dist_ma,
		 dist_gys, dist_gbw, dist_acs,
		 dist_dp, dist_dls, dist_ods, dist_tsj) = _dist_packed_fields(rg)
		cfg = ra.RewardGatedConfigPacked(
			num_rounds=rg.num_rounds, episodes_per_round=rg.episodes_per_round,
			steps_per_episode=rg.steps_per_episode, bptt_window=rg.bptt_window,
			topk_per_neuron=rg.topk_per_neuron, protect_learned=rg.protect_learned,
			gate_mode=0 if rg.gate_mode == "improvement" else 1,
			gate_use_best=rg.gate_use_best, gate_window=rg.gate_window,
			gate_quantile=rg.gate_quantile, gate_running=rg.gate_running,
			target_source=0 if rg.target_source == "pid" else 1,
			teacher=_TEACHER_IDS[getattr(rg, "teacher", "pid")],
			teacher_schedule=[_TEACHER_IDS[t] for t in getattr(rg, "teacher_schedule", [])],
			teacher_blend=[_TEACHER_IDS[t] for t in getattr(rg, "teacher_blend", [])],
			keep_best_checkpoint=rg.keep_best_checkpoint,
			explore_eps=rg.explore_eps, explore_scale=rg.explore_scale,
			curriculum=rg.curriculum, easy_tilt_deg=rg.easy_tilt_deg,
			full_tilt_deg=rg.full_tilt_deg,
			dt=rg.episode_config.dt,
			max_initial_yaw_rad=rg.episode_config.max_initial_yaw_rad,
			max_initial_body_rate=rg.episode_config.max_initial_body_rate,
			max_initial_yaw_rate=rg.episode_config.max_initial_yaw_rate,
			eval_episodes=rg.eval_episodes,
			split_tau=rg.split_tau, split_clean_gain=rg.split_clean_gain,
			split_accum_corr=rg.split_accum_corr, split_max_rounds=rg.split_max_rounds,
			split_k_start=rg.split_k_start, split_coarse_target=rg.split_coarse_target,
			split_selective_output=rg.split_selective_output,
			active_roll=self._cur_axes[0], active_pitch=self._cur_axes[1], active_yaw=self._cur_axes[2],
			dist_enabled=dist_en, dist_tau_bias=dist_tb,
			dist_gust_sigma=dist_gs, dist_gust_tau_c=dist_gtc,
			dist_motor_asym=dist_ma, dist_gyro_sigma=dist_gys,
			dist_gyro_bias_walk=dist_gbw, dist_accel_sigma=dist_acs,
			dist_dropout_prob=dist_dp, dist_dropout_len_steps=dist_dls,
			dist_obs_delay_steps=dist_ods, dist_torque_scale_jitter=dist_tsj,
			**_train_asym_kwargs(getattr(rg, "episode_config", None)),
			expert_drives=getattr(rg, "expert_drives", False),
			write_priority_err=getattr(rg, "write_priority_err", False),
			# CTRL-46 (ABI 46): write rule + label attitude (defaults = ABI 45).
			write_vote=bool(getattr(rg, "write_vote", False)),
			vote_share=getattr(rg, "vote_share", None),
			dagger_label_estimate=bool(getattr(rg, "dagger_label_estimate", False)),
			write_err_floor_deg=getattr(rg, "write_err_floor_deg", 0.0),
			teacher_hover_mode=_TEACHER_HOVER_MODES[getattr(rg, "teacher_hover_mode", "derived")],
			# The TRAINING rollout must fly the same plant the scorer does: the
			# airframe + firmware cascade (19/09/2026 gap — trainer got af_mass
			# only) and the stage-1 vertical channel (or the vertical features
			# are zeros here and real there — the DOB divergence; Rust asserts).
			**_trainer_plant_kwargs(rg),
			# CTRL-17 G4: the λ terms the gate + checkpoint rank on.
			**_gate_lambda_kwargs(rg),
			# AXIS F: the TRAINING rollout + per-round eval fly the same lagged
			# plant the scorers and baselines do (empty when the axis is off).
			**rg.episode_config.motor_lag_kwargs(),
			**rg.episode_config.alt_integral_kwargs(),  # block 10 L3 (ABI 51)
			# ABI 32: real-life plant (AirframeRs) + G5 gate/checkpoint reference.
			**rg.episode_config.imu_kwargs(), **rg.episode_config.att_ref_kwargs(),
		)
		target_rpy = list(rg.target_rpy) if rg.target_rpy is not None else [0.0, 0.0, 0.0]

		# ONE call — Rayon par_iter across the whole batch inside Rust.
		results = ra.dagger_train_batch_inplace(
			num_motors=first_spec.num_motors,
			bits_per_feature=first_spec.bits_per_feature,
			input_window_k=first_spec.input_window_k,
			levels_per_motor_per_genome=       [m[0].levels_per_motor for m in mats],
			state_neurons_per_genome=          [m[0].state_neurons for m in mats],
			state_bits_per_neuron_per_genome=  [m[0].state_bits_per_neuron for m in mats],
			output_bits_per_neuron_per_genome= [m[0].output_bits_per_neuron for m in mats],
			thresholds=self.thresholds,
			delta_control=first_spec.delta_control,
			delta_max=first_spec.delta_max,
			delta_leak=first_spec.delta_leak, delta_gamma=getattr(first_spec, 'delta_gamma', 1.0),
			**_label_kwargs(first_spec),
			obs_tilt_p=first_spec.obs_tilt_p,
			obs_tilt_i=first_spec.obs_tilt_i,
			obs_peraxis_p=first_spec.obs_peraxis_p,
			obs_peraxis_i=first_spec.obs_peraxis_i, obs_peraxis_yaw=first_spec.obs_peraxis_yaw, obs_pwm=first_spec.obs_pwm, obs_yaw_err=first_spec.obs_yaw_err, obs_yaw_err_i=first_spec.obs_yaw_err_i,
			dhat_b=(list(first_spec.dhat_b) if first_spec.dhat_b is not None else None), dhat_l_gain=first_spec.dhat_l_gain,
			dhat_ff=first_spec.dhat_ff, dhat_ff_clamp=first_spec.dhat_ff_clamp, dt=first_spec.dt,
			integral_leak=first_spec.integral_leak,
			integral_scale=first_spec.integral_scale, decouple_outputs=first_spec.decouple_outputs,
			state_connections_per_genome= [m[1] for m in mats],
			output_connections_per_genome=[m[2] for m in mats],
			# Stage B: warm-start cells as GenomeCells handles. The old form built
			# one 3-int tuple per cell per genome per generation AND re-filtered
			# the u64 range in Python — the handle's addresses are u64 by
			# construction, and Rust memcpys the columns under the GIL.
			init_cells_per_genome=[m[3] for m in mats],
			cfg=cfg, target_rpy=target_rpy,
			fold_seeds=[m[4] for m in mats],
			action_repeat=first_spec.action_repeat,
			memory_mode=first_spec.memory_mode_int(),
			output_decode=first_spec.output_decode_int(),
			# SCOPE C STAGE 1: the trainer builds its own WnnController, so the
			# vertical toggles must reach it too — without them it constructs a
			# 15-feature controller for an 18-feature ladder and the batched path
			# falls back to Python (caught by the 13/08 boundary smoke).
			obs_collective_cmd=first_spec.obs_collective_cmd,
			obs_alt_err=first_spec.obs_alt_err,
			obs_vz=first_spec.obs_vz,
			obs_pos_err_xy=getattr(first_spec, 'obs_pos_err_xy', False),
			obs_vel_xy=getattr(first_spec, 'obs_vel_xy', False),
			# ABI 32: same estimator as the scorer's controllers, or the trainer
			# would label on accel-only features while deploy flies estimated ones.
			obs_att_estimator=getattr(first_spec, 'obs_att_estimator', False), ctbr=ctbr_arg(first_spec),
			obs_att_bias_pred=getattr(first_spec, 'obs_att_bias_pred', False),  # CTRL-46 (ABI 46)
			yaw_integral_leak=getattr(first_spec, 'yaw_integral_leak', None),  # ARM 3 (ABI 50)
			obs_tilt_ref_err=tilt_ref_err_kw(first_spec),  # block 10 L1 (ABI 51)
			obs_yaw_trim_err=yaw_trim_err_kw(first_spec),  # block 10 L2y (ABI 51)
			obs_yaw_trim_err_p=yaw_trim_err_p_kw(first_spec),  # block 10 L2y' (ABI 52)
			obs_yaw_from_att_est=yaw_from_att_est_kw(first_spec),  # lever 1 (ABI 55)
			delta_max_yaw=delta_max_yaw_kw(first_spec),  # ABI 57
			delta_leak_yaw=delta_leak_yaw_kw(first_spec),  # ABI 63 (CTRL-74)
			obs_yaw_lead=yaw_lead_kw(first_spec),  # ABI 64 (CTRL-80)
			obs_vel_err_xy=getattr(first_spec, 'obs_vel_err_xy', False),  # ABI 78 (CTRL-101)
			obs_acc_ref_xy=getattr(first_spec, 'obs_acc_ref_xy', False),  # ABI 78 (CTRL-101)
			obs_pos_err_xy_i=pos_err_xy_i_kw(first_spec), obs_outer_twins=outer_twins_kw(first_spec), obs_thrust_err=thrust_err_kw(first_spec),  # CTRL-131/132 (ABI 86), CTRL-144 B (ABI 88)
			yaw_trim_ff=yaw_trim_ff_kw(first_spec),  # ABI 58
			output_full_window=getattr(first_spec, 'output_full_window', False),
			frame_stride=int(getattr(first_spec, 'frame_stride', 1)),
			**_target_levels_kwarg(ra, first_spec),
		)
		trained = []
		for (controller, ts) in results:
			stats = {
				"iter_fitness":             list(ts.iter_fitness),
				"iter_mean_err_deg":        list(ts.iter_mean_err_deg),
				"iter_stable_rate":         list(ts.iter_stable_rate),
				"iter_tilt_deg":            list(ts.iter_tilt_deg),
				"iter_n_trained":           list(ts.iter_n_trained),
				"iter_cells_written":       list(ts.iter_cells_written),
				"iter_mean_episode_reward": list(ts.iter_mean_episode_reward),
				"iter_motor_jerk_mean":      list(ts.iter_motor_jerk_mean),
				"iter_mono_violations":      list(ts.iter_mono_violations),
				"train_steps":              int(ts.train_steps),
				"split_saturation":         int(ts.split_saturation),
				"split_wish_bits":          list(ts.split_wish_bits),
			}
			trained.append((controller, stats))
		return trained

	def packed_train_config(self):
		"""The RewardGatedConfigPacked this evaluator's trainer runs with (rg_config mapped to the
		Rust packed form; string enums → integers, 0=improvement/pid, 1=quantile/student). ONE
		definition shared by the WNN's per-genome trainer and the CTRL-84 MLP DAgger
		(mlp_dagger.py), so both students train under the identical config."""
		from wnn.control import _accel as ra
		rg = self.rg_config
		# W2 disturbances → the in-search training rollouts (train-under-weather).
		(dist_en, dist_tb, dist_gs, dist_gtc, dist_ma,
		 dist_gys, dist_gbw, dist_acs,
		 dist_dp, dist_dls, dist_ods, dist_tsj) = _dist_packed_fields(rg)
		return ra.RewardGatedConfigPacked(
			num_rounds=rg.num_rounds,
			episodes_per_round=rg.episodes_per_round,
			steps_per_episode=rg.steps_per_episode,
			bptt_window=rg.bptt_window,
			topk_per_neuron=rg.topk_per_neuron,
			protect_learned=rg.protect_learned,
			gate_mode=0 if rg.gate_mode == "improvement" else 1,
			gate_use_best=rg.gate_use_best,
			gate_window=rg.gate_window,
			gate_quantile=rg.gate_quantile,
			gate_running=rg.gate_running,
			target_source=0 if rg.target_source == "pid" else 1,
			teacher=_TEACHER_IDS[getattr(rg, "teacher", "pid")],
			teacher_schedule=[_TEACHER_IDS[t] for t in getattr(rg, "teacher_schedule", [])],
			teacher_blend=[_TEACHER_IDS[t] for t in getattr(rg, "teacher_blend", [])],
			keep_best_checkpoint=rg.keep_best_checkpoint,
			explore_eps=rg.explore_eps,
			explore_scale=rg.explore_scale,
			curriculum=rg.curriculum,
			easy_tilt_deg=rg.easy_tilt_deg,
			full_tilt_deg=rg.full_tilt_deg,
			dt=rg.episode_config.dt,
			max_initial_yaw_rad=rg.episode_config.max_initial_yaw_rad,
			max_initial_body_rate=rg.episode_config.max_initial_body_rate,
			max_initial_yaw_rate=rg.episode_config.max_initial_yaw_rate,
			eval_episodes=rg.eval_episodes,
			split_tau=rg.split_tau, split_clean_gain=rg.split_clean_gain,
			split_accum_corr=rg.split_accum_corr, split_max_rounds=rg.split_max_rounds,
			split_k_start=rg.split_k_start, split_coarse_target=rg.split_coarse_target,
			split_selective_output=rg.split_selective_output,
			active_roll=self._cur_axes[0], active_pitch=self._cur_axes[1], active_yaw=self._cur_axes[2],
			dist_enabled=dist_en, dist_tau_bias=dist_tb,
			dist_gust_sigma=dist_gs, dist_gust_tau_c=dist_gtc,
			dist_motor_asym=dist_ma, dist_gyro_sigma=dist_gys,
			dist_gyro_bias_walk=dist_gbw, dist_accel_sigma=dist_acs,
			dist_dropout_prob=dist_dp, dist_dropout_len_steps=dist_dls,
			dist_obs_delay_steps=dist_ods, dist_torque_scale_jitter=dist_tsj,
			**_train_asym_kwargs(getattr(rg, "episode_config", None)),
			expert_drives=getattr(rg, "expert_drives", False),
			write_priority_err=getattr(rg, "write_priority_err", False),
			# CTRL-46 (ABI 46): write rule + label attitude (defaults = ABI 45).
			write_vote=bool(getattr(rg, "write_vote", False)),
			vote_share=getattr(rg, "vote_share", None),
			dagger_label_estimate=bool(getattr(rg, "dagger_label_estimate", False)),
			write_err_floor_deg=getattr(rg, "write_err_floor_deg", 0.0),
			teacher_hover_mode=_TEACHER_HOVER_MODES[getattr(rg, "teacher_hover_mode", "derived")],
			# The TRAINING rollout must fly the same plant the scorer does: the
			# airframe + firmware cascade (19/09/2026 gap — trainer got af_mass
			# only) and the stage-1 vertical channel (or the vertical features
			# are zeros here and real there — the DOB divergence; Rust asserts).
			**_trainer_plant_kwargs(rg),
			# CTRL-17 G4: the λ terms the gate + checkpoint rank on.
			**_gate_lambda_kwargs(rg),
			# AXIS F: the TRAINING rollout + per-round eval fly the same lagged
			# plant the scorers and baselines do (empty when the axis is off).
			**rg.episode_config.motor_lag_kwargs(),
			**rg.episode_config.alt_integral_kwargs(),  # block 10 L3 (ABI 51)
			# ABI 32: real-life plant (AirframeRs) + G5 gate/checkpoint reference.
			**rg.episode_config.imu_kwargs(), **rg.episode_config.att_ref_kwargs(),
		)

	def new_train_controller(self, spec, state_conns, output_conns):
		"""An empty-memory WnnController for `spec` exactly as the per-genome trainer builds it
		(this evaluator's thresholds; target_levels applied). Shared with the CTRL-84 MLP DAgger."""
		from wnn.control import _accel as ra
		controller = ra.WnnController(
			num_motors=spec.num_motors, levels_per_motor=spec.levels_per_motor,
			bits_per_feature=spec.bits_per_feature, input_window_k=spec.input_window_k,
			state_neurons=spec.state_neurons,
			state_bits_per_neuron=spec.state_bits_per_neuron,
			output_bits_per_neuron=spec.output_bits_per_neuron,
			thresholds=self.thresholds,
			state_connections=state_conns, output_connections=output_conns,
			delta_control=spec.delta_control, delta_max=spec.delta_max,
			delta_leak=spec.delta_leak, delta_gamma=getattr(spec, 'delta_gamma', 1.0), delta_label_scale=getattr(spec, 'delta_label_scale', 1.0), dagger_label_delta=getattr(spec, 'dagger_label_delta', False),
			obs_tilt_p=spec.obs_tilt_p, obs_tilt_i=spec.obs_tilt_i,
			obs_peraxis_p=spec.obs_peraxis_p, obs_peraxis_i=spec.obs_peraxis_i, obs_peraxis_yaw=spec.obs_peraxis_yaw, obs_pwm=spec.obs_pwm, obs_yaw_err=spec.obs_yaw_err, obs_yaw_err_i=spec.obs_yaw_err_i,
			obs_collective_cmd=spec.obs_collective_cmd, obs_alt_err=spec.obs_alt_err, obs_vz=spec.obs_vz,
			obs_pos_err_xy=getattr(spec, 'obs_pos_err_xy', False), obs_vel_xy=getattr(spec, 'obs_vel_xy', False),
		obs_att_estimator=getattr(spec, 'obs_att_estimator', False), ctbr=ctbr_arg(spec),
		obs_att_bias_pred=getattr(spec, 'obs_att_bias_pred', False),  # CTRL-46 (ABI 46)
		yaw_integral_leak=getattr(spec, 'yaw_integral_leak', None),  # ARM 3 (ABI 50)
		obs_tilt_ref_err=tilt_ref_err_kw(spec),  # block 10 L1 (ABI 51)
		obs_yaw_trim_err=yaw_trim_err_kw(spec),  # block 10 L2y (ABI 51)
		obs_yaw_trim_err_p=yaw_trim_err_p_kw(spec),  # block 10 L2y' (ABI 52)
		obs_yaw_from_att_est=yaw_from_att_est_kw(spec),  # lever 1 (ABI 55)
		delta_max_yaw=delta_max_yaw_kw(spec),  # ABI 57
		delta_leak_yaw=delta_leak_yaw_kw(spec),  # ABI 63 (CTRL-74)
		obs_yaw_lead=yaw_lead_kw(spec),  # ABI 64 (CTRL-80)
		obs_vel_err_xy=getattr(spec, 'obs_vel_err_xy', False),  # ABI 78 (CTRL-101)
		obs_acc_ref_xy=getattr(spec, 'obs_acc_ref_xy', False),  # ABI 78 (CTRL-101)
		obs_pos_err_xy_i=pos_err_xy_i_kw(spec), obs_outer_twins=outer_twins_kw(spec), obs_thrust_err=thrust_err_kw(spec),  # CTRL-131/132 (ABI 86), CTRL-144 B (ABI 88)
		yaw_trim_ff=yaw_trim_ff_kw(spec),  # ABI 58
		output_full_window=getattr(spec, 'output_full_window', False),
		frame_stride=int(getattr(spec, 'frame_stride', 1)),
			dhat_b=(list(spec.dhat_b) if spec.dhat_b is not None else None), dhat_l_gain=spec.dhat_l_gain, dhat_ff=getattr(spec, 'dhat_ff', False), dhat_ff_clamp=getattr(spec, 'dhat_ff_clamp', 0.30), dt=spec.dt,
			integral_leak=spec.integral_leak, integral_scale=spec.integral_scale, decouple_outputs=spec.decouple_outputs,
			action_repeat=spec.action_repeat,
			memory_mode=spec.memory_mode_int(),
			output_decode=spec.output_decode_int(),
		)
		_tl = int(getattr(spec, 'target_levels', 0) or 0)
		if _tl:
			# Old-wheel guard: silently training legacy targets under an arm-R
			# label is worse than failing (see _target_levels_kwarg).
			if not hasattr(controller, 'set_target_levels'):
				raise RuntimeError("target_levels set but the installed wheel predates it")
			controller.set_target_levels(_tl)
		return controller

	def _train_genome_rust(self, spec, state_conns, output_conns, init_s, init_o, seed):
		"""Rust dagger_train_inplace fast-path. Returns (WnnController, stats_dict)
		matching the Python reward_gated_train return shape."""
		from wnn.control import _accel as ra
		# Map the Python RewardGatedConfig → RewardGatedConfigPacked. String
		# enums become integers (0=improvement/pid, 1=quantile/student).
		rg = self.rg_config
		cfg = self.packed_train_config()
		controller = self.new_train_controller(spec, state_conns, output_conns)
		# ONE FFI call for the whole warm-start (was one per cell, ~500k/genome).
		# load_cells reproduces write_*_cell semantics exactly — canonicalising
		# write, 2-bit mask, bounds check — unlike restore_cells, which uses the
		# raw import and would store default-valued cells the write path drops.
		controller.load_cells(init_s or [], init_o or [])
		target_rpy = list(rg.target_rpy) if rg.target_rpy is not None else [0.0, 0.0, 0.0]
		ts = ra.dagger_train_inplace(controller, cfg, target_rpy, int(seed))
		# Re-pack stats to match Python reward_gated_train's dict shape (the
		# fields ControllerEvaluator + downstream actually read).
		stats = {
			"iter_fitness":             list(ts.iter_fitness),
			"iter_mean_err_deg":        list(ts.iter_mean_err_deg),
			"iter_stable_rate":         list(ts.iter_stable_rate),
			"iter_tilt_deg":            list(ts.iter_tilt_deg),
			"iter_n_trained":           list(ts.iter_n_trained),
			"iter_cells_written":       list(ts.iter_cells_written),
			"iter_mean_episode_reward": list(ts.iter_mean_episode_reward),
				"iter_motor_jerk_mean":      list(ts.iter_motor_jerk_mean),
				"iter_mono_violations":      list(ts.iter_mono_violations),
			"train_steps":              int(ts.train_steps),
			"split_saturation":         int(ts.split_saturation),
			"split_wish_bits":          list(ts.split_wish_bits),
		}
		return controller, stats

	def _retry_on_rust_cpu(self, controllers: list, cpu_scorer):
		"""Metal failed: re-score on the rayon-CPU Rust scorer (flies every plant the GPU
		does, same metrics to ~1e-3 relative but NOT bit-identical — CTRL-54, see
		score_population) and say why, instead of dropping to the Python loop."""
		import sys
		print(f"[ControllerEvaluator] ⚠️ Metal scorer failed ({getattr(self, '_rust_score_error', None)!r}) "
		      "— re-scoring this batch on the Rust CPU scorer", file=sys.stderr, flush=True)
		return self._score_population_rust(controllers, cpu_scorer)

	def _refuse_device_switch(self, target: str):
		"""Raise instead of silently re-scoring on another device (see device_switch_allowed)."""
		if device_switch_allowed():
			return
		cause = getattr(self, "_rust_score_error", None)
		raise RuntimeError(
			f"Controller scorer failed on {self.eval_mode!r} ({cause!r}); refusing to re-score on {target} mid-run "
			"(CTRL-54: devices differ ~1e-3 and can fork the run). Re-fly this seed, or set "
			"WNN_CONTROLLER_ALLOW_DEVICE_SWITCH=1 for exploratory work.") from cause

	def _refuse_python_fallback(self):
		"""The Python per-step loop cannot fly the ABI-32 plant: raise the Rust scorer's own
		error (the real cause) rather than the loop's generic refusal."""
		from .training import refuse_python_abi32_plant
		try:
			refuse_python_abi32_plant(self.episode_config, "score_population")
		except NotImplementedError as refusal:
			cause = getattr(self, "_rust_score_error", None)
			raise RuntimeError(f"Rust scorer failed and the Python loop cannot fly this plant: {cause!r}") \
				from (cause or refusal)

	def score_population(self, controllers: list) -> list[tuple[float, dict]]:
		"""Closed-loop score each trained controller on the evaluator's fixed
		episode set (fresh recurrent state per episode, comparable to PID).

		Every controller has IDENTICAL shape (same state_neurons/bits/levels —
		they differ only in connectivity + cells), so the GPU path steps all
		(controllers × episodes) rollouts in ONE uniform Metal kernel. The
		closed-loop eval (forward rollout, no solver) is GPU-friendly; the inner
		training (branchy QSR beam-search) stays on CPU. Falls back to CPU if Metal
		is unavailable.

		GPU↔CPU are NOT bit-identical (CTRL-54, measured 22/11/2026): same metric
		semantics, but different f32 operations (f64 CPU Mahony vs f32 kernel,
		libm vs Metal transcendentals, fast-math, f32 kernel sums). Per episode
		they agree to ~1e-6 relative until an ulp lands on a threshold and that
		episode forks (~1e-3); at production scale a batch's err/steady/reward
		differ by ~1e-3 relative (17/11: err −0.0010..−0.0014°, steady
		−0.0013..−0.0019°). Enough to reorder near-tied genomes, so a CPU
		fallback, WNN_CONTROLLER_GPU_EVAL=0 or the hybrid (=2) steal mid-run can
		fork a GA run. Each device is deterministic on its own; the tolerance is
		enforced in Rust (ctrl54_e2e_parity_tests.rs).
		"""
		if controllers:
			# Pick the Rust scorer: GPU (score_controllers_metal) when enabled, else the
			# fast rayon-CPU batch (score_controllers_cpu) — NOT the slow serial Python
			# per-step loop below. WNN_CONTROLLER_GPU_EVAL=0 selects CPU (worker owns GPU).
			try:
				from wnn.control._accel import score_controllers_metal, score_controllers_cpu
				_scorer = score_controllers_metal if self.max_eval_workers_gpu else score_controllers_cpu
			except Exception:
				_scorer = None
			res = self._score_population_rust(controllers, _scorer) if _scorer is not None else None
			if res is None and _scorer is not None and _scorer is score_controllers_metal:
				self._refuse_device_switch("the Rust CPU scorer")
				res = self._retry_on_rust_cpu(controllers, score_controllers_cpu)
			if res is not None:
				return res
			self._refuse_device_switch("the Python per-step loop")
			self._refuse_python_fallback()
			# CTRL-87: the per-step loop cannot fly a search pool's training spread.
			if self.train_spread and self.episode_config.train_spread_on():
				raise RuntimeError("score_population: the CTRL-87 training spread is flown by the Rust "
				                   f"scorers only ({getattr(self, '_rust_score_error', None)!r})")
			# The Rust scorer failing → the slow Python per-step loop (10-50x). Warn once.
			if not getattr(self, "_gpu_score_fallback_warned", False):
				import sys
				print("[ControllerEvaluator] ⚠️ Metal scorer unavailable/failed — falling back to "
				      f"the per-step CPU eval loop (10-50x slower): {getattr(self, '_rust_score_error', None)!r}",
				      file=sys.stderr, flush=True)
				self._gpu_score_fallback_warned = True
		from .dagger import eval_closed_loop_reset
		out = []
		for c in controllers:
			c.reset()
			fit, m = eval_closed_loop_reset(
				make_wnn_action_fn(c), c.reset,
				self.episode_config, self.num_eval, self._active_score_seed,
			)
			# CPU-path parity with the GPU scorer: surface mono from the last
			# emitted output thermometer (jerk already in m as mean_pwm_jerk).
			try:
				from wnn.control._accel import monotonicity_violations
				m["mono_violations"] = float(monotonicity_violations(
					c.get_last_output_cells(), self.spec.levels_per_motor, self.spec.num_motors))
			except Exception:
				m["mono_violations"] = 0.0
			out.append((fit, m))
		return out

	def _sink_wobble_by_genome(self, controllers: list, wob_out: list) -> None:
		"""CTRL-159 A2: split one scorer call's genome-major wobble export over the batch's genomes."""
		n = self.num_eval
		if len(wob_out) != n * len(controllers):
			raise RuntimeError(f"batched hold read: {len(wob_out)} wobble values for {len(controllers)} controllers "
			                   f"x {n} episodes")
		for gi, c in enumerate(controllers):
			idx = self._wob_genome_index[id(c)]
			self.tilt_wobble_by_genome.setdefault(idx, []).extend(float(v) for v in wob_out[gi * n:(gi + 1) * n])

	def _sink_rows_by_genome(self, controllers: list, rows: list) -> None:
		"""CTRL-162: split one Metal call's per-episode rows (column 0 = the in-call genome index) over the
		score_genomes batch."""
		for r in rows:
			idx = self._wob_genome_index[id(controllers[int(r[0])])]
			self.episode_rows_by_genome.setdefault(idx, []).append(list(r))

	def _batch_exports_armed(self) -> bool:
		"""A per-genome export (CTRL-159 wobble, CTRL-162 episode rows) is armed on this evaluator."""
		return self.tilt_wobble_by_genome is not None or self.episode_rows_by_genome is not None

	def _score_population_rust(self, controllers: list, scorer):
		"""Batched closed-loop scoring via a Rust scorer (`scorer` = score_controllers_metal
		for GPU or score_controllers_cpu for rayon-CPU — same signature + 12-metric row
		contract). Samples the SAME per-episode ICs as the CPU eval_closed_loop_reset plan,
		so results are comparable — within the CTRL-54 tolerance (~1e-3 relative at
		production scale), not bit-identical (see score_population). Returns list[(mean_reward, metrics)] or None on
		failure. The CPU scorer is a rayon batch (5.6× faster than the GPU under contention,
		no waitUntilCompleted); it fills the 5 GA-fitness metrics (reward/err/stable/jerk/mono
		— jerk formula matched to the GPU kernel), leaving the transient/display metrics 0
		(the held-out report uses the GPU scorer for those).
		"""
		if scorer is None:
			return None
		ec = self.episode_config
		from .training import sample_ics_flat
		q0, omega0 = sample_ics_flat(self._active_score_seed, self.num_eval, ec, active_axes=self._cur_axes)
		# SCOPE C STAGE 1: the vertical draws come from the SAME active score seed
		# as the attitude ICs, via the canonical sampler — so a fold's episodes are
		# one coherent set. Empty/False when translation is off ⇒ both scorers take
		# their bit-identical attitude-only path.
		from .training import sample_vertical_ics_flat
		s1_on = bool(getattr(ec, "translation", False))
		z0 = vz0 = coll = mass = x0 = y0 = None
		if s1_on:
			# A SEARCH pool flies the training mass spread (--train-mass-jitter); a report pool
			# mass_jitter. Unset: ec itself (byte-identical draws).
			v_ec = ec.train_vertical_ec() if (self.train_spread and hasattr(ec, "train_vertical_ec")) else ec
			z0, vz0, coll, mass = sample_vertical_ics_flat(
				self._active_score_seed, self.num_eval, v_ec)
			af_mass = float(ec.airframe.mass) if ec.airframe is not None else 1.0
			# STAGE 2: horizontal starts from their OWN salted stream (all-zero
			# when max_initial_xy_offset_m is 0, which the scorers treat as
			# origin starts — the stage-1 behaviour exactly).
			from .training import sample_horizontal_ics_flat
			x0, y0 = sample_horizontal_ics_flat(
				self._active_score_seed, self.num_eval, ec)
			stage1_kwargs = dict(
				translation=True,
				target_altitude=float(getattr(ec, "target_altitude", 0.0)),
				lambda_alt=float(getattr(ec, "lambda_alt", 0.0)),
				init_z=[float(v) for v in z0],
				init_vz=[float(v) for v in vz0],
				# mass_scale × the airframe's nominal mass: the PLANT draw.
				ep_mass=[af_mass * float(m) for m in mass],
				ep_collective_frac=[float(c) for c in coll],
				lambda_pos=float(getattr(ec, "lambda_pos", 0.0)),
				init_x=[float(v) for v in x0],
				init_y=[float(v) for v in y0],
				# CTRL-101 (ABI 78): the reference — a randomised fold on a SEARCH pool, the
				# fixed eval figure (or the zero table) on a report pool. Absent when off.
				**(ec.track_scorer_kwargs(bool(self.train_spread), int(self._active_score_seed), self.num_eval,
				                          int(ec.steps_per_episode)) if hasattr(ec, "track_scorer_kwargs") else {}),
			)
		else:
			stage1_kwargs = {}
		dist = getattr(ec, "disturbance", None)
		# CTRL-87: a SEARCH pool flies the training spread (wear + per-episode lag); a report
		# pool the preset. Off (no flag) both are the preset: the call is byte-identical.
		spread_kw = {}
		if self.train_spread and hasattr(ec, "search_disturbance"):
			dist = ec.search_disturbance()
			spread_kw = ec.train_lag_kwargs()
			if spread_kw and dist is None:
				raise ValueError("train_motor_lag_range needs a disturbance (its draw is keyed on the weather seed)")
			# CTRL-89 (ABI 70): the training plant jitter replaces the stress one on a SEARCH pool.
			jit_kw = ec.search_jitter_kwargs() if hasattr(ec, "search_jitter_kwargs") else {}
			if jit_kw and dist is None:
				raise ValueError("train_inertia_jitter / train_latency_ms need a disturbance (their draws are keyed on the weather seed)")
			spread_kw = {**spread_kw, **jit_kw}
		# CTRL-83 cell `all`: a stress lag draw rides stress_kwargs(); a SEARCH pool's training
		# draw rides spread_kw — the same Rust kwarg, so never both on one call (the merge below
		# would otherwise let the training draw silently replace the report stress).
		if "train_motor_lag_range" in spread_kw and getattr(ec, "stress_motor_lag_range", None) is not None:
			raise ValueError("stress_motor_lag_range (report stress) and a search pool's train_motor_lag_range "
			                 "cannot ride one scorer call")
		# The scorer-side stress (CTRL-83 D1/D3, CTRL-89 inertia/latency), a search pool's training
		# spread overriding it key by key. Off: exactly ec.stress_kwargs() (byte-identical call).
		stress_kw = {**ec.stress_kwargs(), **spread_kw}
		# Overactuated Phase 1: N-rotor geometry passthrough (None = legacy quad).
		# Both Rust scorers take the same geometry=/rotor_asym= kwargs and refuse
		# a rows-vs-num_motors mismatch loudly.
		geo = getattr(ec, "geometry", None)
		geo_rows = None if geo is None else [[float(x) for x in row] for row in geo.rows]
		geo_asym = (None if geo is None or geo.rotor_asym is None
		            else [float(x) for x in geo.rotor_asym])
		# Phase 2: allocator-LQR residual baseline. nominal_rows=None ⇒ reuse the
		# sim geometry rows (no allocator-model mismatch). Both scorers take the
		# same alloc_* kwargs; the Metal one additionally needs residual_enabled
		# (its scale/clamp ride the E5 residual fields, pid gains unused).
		ar = getattr(ec, "alloc_residual", None)
		if ar is not None and geo_rows is None:
			raise ValueError("alloc_residual requires EpisodeConfig.geometry")
		alloc_kwargs = {}
		if ar is not None:
			nominal = ar.nominal_rows if ar.nominal_rows is not None else geo.rows
			alloc_kwargs = dict(
				alloc_rows=[[float(x) for x in row] for row in nominal],
				alloc_q_att=float(ar.q_att), alloc_q_rate=float(ar.q_rate),
				alloc_r_ctrl=float(ar.r_ctrl), alloc_tau_max=float(ar.tau_max),
				alloc_f_hover=None if ar.f_hover is None else float(ar.f_hover),
				alloc_lambda=float(ar.pinv_lambda),
			)
			from wnn.control._accel import score_controllers_metal as _metal
			if scorer is _metal:
				alloc_kwargs.update(residual_enabled=True,
				                    residual_scale=float(ar.scale),
				                    residual_clamp=float(ar.clamp))
			else:
				alloc_kwargs.update(residual_scale=float(ar.scale),
				                    residual_clamp=float(ar.clamp))
		# Per-episode export: only the GPU scorer takes the kwarg, and only when
		# a sink is armed — every other call is byte-for-byte the old call.
		sink = self.per_episode_sink
		rows_all = self.episode_rows_by_genome
		from wnn.control._accel import score_controllers_metal as _metal
		if (sink is not None or rows_all is not None) and scorer is _metal:
			stage1_kwargs = dict(stage1_kwargs, per_episode=True)
		# CTRL-58 (ABI 59): the per-episode tail export (both scorers), only when armed.
		tail_cap = self.episode_tail_cap_deg
		if tail_cap is not None:
			stage1_kwargs = dict(stage1_kwargs, episode_errs=True, tail_diverged_err_deg=float(tail_cap))
		# CTRL-151 (ABI 98): the hold wobble export (both scorers), only when armed.
		wob_sink = self.tilt_wobble_sink
		wob_all = self.tilt_wobble_by_genome
		wob_out = [] if (wob_sink is not None or wob_all is not None) else None
		if wob_out is not None:
			stage1_kwargs = dict(stage1_kwargs, tilt_wobble_out=wob_out)
		try:
			if dist is None:
				agg = scorer(
					controllers, q0, omega0, self.num_eval, ec.steps_per_episode,
					geometry=geo_rows, rotor_asym=geo_asym,
					**ec.sim_kwargs(), **ec.motor_lag_kwargs(), **ec.alt_integral_scorer_kwargs(),
					**ec.imu_kwargs(), **ec.att_ref_kwargs(), **stress_kw, **ec.anchor_kwargs(),
					**alloc_kwargs, **stage1_kwargs)
			else:
				# W2: weather-on scoring. Base seed = dist.seed XOR the active
				# fold seed, so each K-fold episode pool gets its own weather
				# stream (per-episode variation comes from the in-kernel
				# channel-15 derivation on the episode index). Motor asym: one
				# per-call resolve of the ±mag draw, seeded on the same pair —
				# per-airframe wear, deterministic per fold.
				dseed, asym = disturbance_stream(dist, self._active_score_seed)
				agg = scorer(
					controllers, q0, omega0, self.num_eval, ec.steps_per_episode,
					dist_enabled=True,
					dist_tau_bias=[float(x) for x in dist.tau_bias],
					dist_gust_sigma=float(dist.gust_sigma),
					dist_gust_tau_c=float(dist.gust_tau_c),
					dist_motor_asym=[float(x) for x in asym],
					dist_gyro_sigma=float(dist.gyro_sigma),
					dist_gyro_bias_walk=float(dist.gyro_bias_walk),
					dist_accel_sigma=float(dist.accel_sigma),
					dist_seed=dseed,
					dist_dropout_prob=float(dist.dropout_prob),
					dist_dropout_len_steps=int(dist.dropout_len_steps),
					dist_obs_delay_steps=int(dist.obs_delay_steps),
					dist_torque_scale_jitter=float(dist.torque_scale_jitter),
					geometry=geo_rows, rotor_asym=geo_asym,
					**ec.sim_kwargs(), **ec.motor_lag_kwargs(), **ec.alt_integral_scorer_kwargs(),
					**ec.imu_kwargs(), **ec.att_ref_kwargs(), **stress_kw, **ec.anchor_kwargs(),
					**alloc_kwargs, **stage1_kwargs)
		except Exception as e:
			# Kept for score_population: a swallowed scorer error made dropconst s3's headline
			# held-out die in the Python loop with the real cause lost (10/11/2026).
			self._rust_score_error = e
			return None
		if wob_sink is not None:
			# genome-major per (genome, episode): genome 0 = the stage-select candidate.
			wob_sink.extend(float(v) for v in wob_out[:self.num_eval])
		if wob_all is not None:
			self._sink_wobble_by_genome(controllers, wob_out)
		if rows_all is not None and scorer is _metal:
			self._sink_rows_by_genome(controllers, agg[len(controllers):])
		if sink is not None and scorer is _metal:
			n_g = len(controllers)
			sink.append(dict(
				seed=int(self._active_score_seed), q0=list(q0), omega0=list(omega0),
				z0=z0, vz0=vz0, mass=mass, coll=coll, x0=x0, y0=y0,
				episodes=[list(r) for r in agg[n_g:]]))
		if (sink is not None or rows_all is not None) and scorer is _metal:
			agg = agg[:len(controllers)]     # the per-episode rows ride after the per-genome rows
		out = []
		# Each row is 15 metrics (Vec<Vec<f64>> from score_controllers_metal):
		# [reward, err_rad, stable, jerk, mono, steady_rad, rise_s, settle_abs_s,
		#  settle_rel_s, itae, iae, ise, effort, pos_err_m, alt_err_m]. Transient-speed metrics
		# (rise/settle/ITAE) are computed in the SAME Rust rollout — see
		# controller_rollout.metal. `effort` = mean per-step Σ pwm² (Σu², Phase 3).
		for row in agg:
			# CTRL-58 (ABI 59): the tail export rides AFTER the 19 metric slots as [n, e_1..e_n].
			ep_errs = None
			if tail_cap is not None:
				n_ep = int(row[_SCORER_ROW_METRICS])
				ep_errs = [float(x) for x in row[_SCORER_ROW_METRICS + 1:]]
				if len(ep_errs) != n_ep:
					raise ValueError(f"tail export: row carries {len(ep_errs)} episode errors, header says {n_ep}")
				row = row[:_SCORER_ROW_METRICS]
			(mean_reward, mean_err_rad, stable_rate, jerk, mono, steady_rad,
			 rise_s, settle_abs_s, settle_rel_s, itae, iae, ise) = row[:12]
			# 13th metric (effort, ABI 9) — tolerate an older 12-row wheel so a
			# mid-cohort process mix can't crash the unpack.
			effort = row[12] if len(row) > 12 else None
			# 14th metric (14/08/2026): mean 3D Euclidean position error in
			# METRES — |alt err| on a vertical-only stage-1 run, 0.0 with
			# translation off. Tolerate a 13-row wheel the same way as effort.
			pos_err_m = row[13] if len(row) > 13 else None
			# 15th metric (15/08/2026): mean |altitude error| in METRES — the
			# VERTICAL component of pos_err_m on its own. Without it a run that
			# drifts horizontally and one that falls out of the sky produce the
			# same pos= number. Tolerate a 14-row wheel exactly as above, so the
			# Python can land before the wheel does.
			alt_err_m = row[14] if len(row) > 14 else None
			# 16th/17th (ABI 32, Luiz 31/10): mean |dx|, |dy| in METRES — the
			# horizontal components. None (not 0.0) unless the run translates, so
			# attitude-only report lines stay exactly as they were.
			dx_m = row[15] if (s1_on and len(row) > 16) else None
			dy_m = row[16] if (s1_on and len(row) > 16) else None
			# 18th/19th (ABI 51, block 10): the HOLD-window (last 20% of steps) mean 3-D
			# position error and mean |dz| in METRES — the transient split off. None unless
			# the run translates or on an older wheel.
			pos_hold_m = row[17] if (s1_on and len(row) > 18) else None
			dz_hold_m = row[18] if (s1_on and len(row) > 18) else None
			# 20th (ABI 60): the MID-window mean attitude err (rad), 15%..80% of the steps
			# (0.3-1.6 s at 2000 steps of 1 ms). Read only when armed (--refine-w-mid > 0).
			mid_rad = row[_MID_ROW] if (self.score_mid_window and len(row) > _MID_ROW) else None
			out.append((float(mean_reward), {
				"mean_reward": float(mean_reward),
				"mean_attitude_error_rad": float(mean_err_rad),
				"mean_attitude_error_deg": math.degrees(mean_err_rad),
				"stable_rate": float(stable_rate),
				# Jerk + mono are now produced by the Rust scorer (single source for
				# ALL stages — see controller_rollout.metal), so every stage that
				# scores via score_population ranks on them identically.
				"mean_pwm_jerk": float(jerk),
				"mono_violations": float(mono),
				# Steady-state-window err (last 20% of steps) — the I-pressure metric.
				"mean_steady_error_deg": math.degrees(steady_rad),
				# Transient-speed metrics (seconds / natural units) — how FAST it corrects.
				"mean_rise_time_s": float(rise_s),
				"mean_settle_time_abs2deg_s": float(settle_abs_s),
				"mean_settle_time_rel5pct_s": float(settle_rel_s),
				"mean_itae": float(itae),
				"mean_iae": float(iae),
				# STAGE 1+2: metres ALONGSIDE the degrees triple, never replacing
				# it (decision 7 — a controller that buys position accuracy by
				# thrashing attitude must stay visible).
				"mean_position_error_m": (float(pos_err_m) if pos_err_m is not None else None),
				"mean_altitude_error_m": (float(alt_err_m) if alt_err_m is not None else None),
				"mean_dx_m": (float(dx_m) if dx_m is not None else None),
				"mean_dy_m": (float(dy_m) if dy_m is not None else None),
				"mean_position_hold_m": (float(pos_hold_m) if pos_hold_m is not None else None),
				"mean_dz_hold_m": (float(dz_hold_m) if dz_hold_m is not None else None),
				"mean_mid_error_deg": (math.degrees(mid_rad) if mid_rad is not None else None),
				"mean_ise": float(ise),
				# Allocation-effort proxy (Σu², Phase 3): the Σu² fitness input.
				"mean_effort": (float(effort) if effort is not None else None),
				# CTRL-58: the per-episode errors (deg) — pooled across CRN pools, then reduced
				# to episode_err_p99_deg by the Rust tail (_with_tail). Absent unless armed.
				**({"episode_errs_deg": ep_errs} if ep_errs is not None else {}),
			}))
		return out

	def _advance_fold(self) -> int:
		"""Rotate to the next fold's episode-pool seed for K-fold scoring.

		Called at the start of every evaluate_batch / score_genomes invocation.
		With K=1 (default) this no-ops: _active_score_seed stays at self.seed,
		legacy behavior preserved. With K>1, _active_score_seed cycles through
		_fold_seeds — all genomes in this batch share the SAME pool (fair
		within-gen ranking); next batch rotates to the next pool (prevents
		single-pool overfit across gens).

		Returns the active fold index (0..K-1) for logging.
		"""
		if self.num_eval_folds <= 1:
			self._active_score_seed = self.seed
			return 0
		if self.score_crn:
			# No rotation under CRN — _score_fitness visits every pool itself.
			self._active_score_seed = self._fold_seeds[0]
			return 0
		fold_idx = self._fold_counter % self.num_eval_folds
		self._active_score_seed = self._fold_seeds[fold_idx]
		self._fold_counter += 1
		return fold_idx

	def _train_base_seeds(self, n: int, seed_offset: int,
	                      global_idx: Optional[list[int]] = None) -> list[int]:
		"""Per-genome training base seed (fold k trains on base + k).

		Legacy: genome gi in the batch trains on seed*100 + offset + gi*K, so a
		genome's episodes depend on its POSITION. CRN: everyone trains on the same
		K fold seeds (seed*100 + k) — the held-out report's re-train of pop[0]
		(gi=0, offset=0) lands on exactly these, so the report stays comparable.
		`global_idx` (sorted sub-batch packing, 27/09/2026): the genome's index in
		the WHOLE population, so a genome packed into any sub-batch trains on the
		seed it would have had unbatched. None = positions 0..n-1."""
		K = self.num_eval_folds
		if self.score_crn:
			return [self.seed * 100] * n
		idx = range(n) if global_idx is None else global_idx
		return [self.seed * 100 + seed_offset + gi * K for gi in idx]

	def _score_fitness(self, controllers: list, shape_keys: list) -> list:
		"""During-search scoring: one pool (legacy rotation) or ALL K pools combined
		(CRN). Returns [(reward, metrics_dict)] in input order either way."""
		if not self.score_crn or self.num_eval_folds <= 1:
			return with_episode_tail(self._score_grouped(controllers, shape_keys))
		if not self._crn_logged:
			print(f"[ControllerEvaluator] CRN fitness: every genome scored on all "
			      f"{self.num_eval_folds} pools {self._fold_seeds} every generation "
			      f"({self.num_eval} episodes each, combined by {combine_pool_scores.__name__}); "
			      f"shared training seeds {self.seed * 100}+k.", flush=True)
			self._crn_logged = True
		per_pool = []
		for pool_seed in self._fold_seeds:
			self._active_score_seed = pool_seed
			per_pool.append(self._score_grouped(controllers, shape_keys))
		self._active_score_seed = self._fold_seeds[0]
		return with_episode_tail(combine_pool_scores(per_pool))

	def _split_cell_floor(self, genomes: list) -> int:
		"""Cell-count floor for the state-splitting trainer (WNN_STATE_SPLIT=1).

		`measured` only sees cells a PRIOR generation wrote back, so at pop-build
		(gen 0, cells=None) the estimator falls to the mode floor — 200k for
		BINARY — and hands back "whole population in one batch". Under split that
		is ~15x too optimistic: split_retrain_output commits an output cell per
		RECORD per neuron, so a genome accumulates ~(episodes_per_round·steps)
		addresses per neuron, not 200k in total. That blind spot is what let the
		20/07 phase-2 arms clone 50 genomes at once and thrash swap.

		Returns the address ceiling scaled by SPLIT_FILL. 0 when split is off or no
		genome has a state layer, so the non-split paths keep full-population
		parallelism."""
		import os
		if os.environ.get("WNN_STATE_SPLIT") != "1":
			return 0
		if not any(getattr(g, "state_neurons", self.spec.state_neurons) > 0 for g in genomes):
			return 0
		rg = self.rg_config
		records = rg.episodes_per_round * rg.steps_per_episode
		per_neuron = min(records, 1 << min(self.spec.output_bits_per_neuron, 62))
		out_neurons = max(
			(getattr(g, "output_neurons", 0) or 0) for g in genomes
		) or (self.spec.num_motors * self.spec.levels_per_motor)
		return int(per_neuron * out_neurons * self.SPLIT_FILL)

	# Fraction of the (records x neurons) ADDRESS ceiling a split-trained genome
	# actually writes. Trajectories revisit attitude regions, so distinct addresses
	# are far below the ceiling: measured 23,985 cells against a 153,600 ceiling
	# (6 eps x 400 steps, 64 output neurons, K=5, BINARY) = 15.6%. Rounded up to
	# 0.2 for headroom. Using the raw ceiling collapsed the chunk to 1 genome and
	# serialised the rayon fan-out; using it unscaled is the safe-but-useless end.
	# Overridable end-to-end by WNN_CTRL_EVAL_BATCH if a run disagrees.
	SPLIT_FILL = 0.2

	# 6GB, not 10: the mem-watchdog SIGTERMs a controller on sustained swap
	# thrash, and every 20/07 phase-2 kill fired with the controller at
	# 9.5-10.6GB RSS. A budget set AT the kill threshold is not a budget.
	EVAL_BUDGET_BYTES = 6 * 1024 * 1024 * 1024
	# PEAK bytes per cell for one ADDITIONAL live genome — retained cells PLUS
	# that genome's share of the training working set. NOT the same quantity as
	# cpu_score.rs's BYTES_PER_CELL (160), which is clone-only: the DashMap
	# entries a read-only rollout copy costs. Two different questions; neither
	# used to say which, which is how they came to disagree 4x.
	#
	# PATH-AWARE (01/11/2026): the two trainers have different working sets.
	#
	# State-splitting trainer (WNN_STATE_SPLIT=1 with a state layer) — measured
	# 20/07/2026, marginal batch=1 -> batch=8:
	#   1269 B/cell  original
	#    985 B/cell  + pre-sized split_record buffers
	#    758 B/cell  + state_ins_flat bit-packed to the Metal word layout
	# 800 tracks that build with ~5% headroom.
	EVAL_BYTES_PER_CELL_SPLIT = 800
	# Single-layer / non-split trainer (sn=0, every run since the split was
	# retired) — measured 01/11/2026 the same way, marginal batch=1 -> batch=6
	# (WNN_CTRL_EVAL_BATCH), /usr/bin/time -l, at the CTRL-8 recipe shape (b24,
	# 256 output neurons, BINARY, mpcof, cf21_brushless L4C, translation,
	# xy 0.5 + pos/vel obs, rotor drag 0.78; pop 6, 1 NEURONS gen, rg 2x12 eps
	# x 2000 steps), cells identical in both arms [1.46M-2.03M, mu 1.702M]:
	#   peak RSS        971.9 MB -> 1642.2 MB  => +670.3 MB / (5 x 1.702M) = 78.8 B/cell
	#   peak footprint 1074.5 MB -> 1594.0 MB  => 61 B/cell
	# 95 = the RSS figure + 20% headroom. ~8x below the split charge: 800 had
	# pinned the live pop-50 sweep (4.77M cells/genome) to widths 4-9 = ~4 of
	# 16 cores at 4.7 GB RSS.
	EVAL_BYTES_PER_CELL = 95

	def _eval_bytes_per_cell(self, genomes: list) -> int:
		"""The per-cell peak charge for THIS population's trainer: the split
		figure only when the state-splitting trainer actually runs (the env switch
		AND a state layer — the same test as _split_cell_floor), else the
		single-layer figure."""
		import os
		if os.environ.get("WNN_STATE_SPLIT") == "1" and any(
			getattr(g, "state_neurons", self.spec.state_neurons) > 0 for g in genomes
		):
			return self.EVAL_BYTES_PER_CELL_SPLIT
		return self.EVAL_BYTES_PER_CELL

	def _eval_batch_bounds(self, genomes: list) -> list[tuple[int, int]]:
		"""Contiguous [start, end) train+score sub-batches whose SUMMED peak cells fit
		the budget (fix 3), so peak memory stays near a budget instead of scaling with
		the whole population.

		Summed, not N x largest (25/09/2026): the old width was budget / (800 B x the
		LARGEST genome), so one BITS-stage outlier (3.26M cells, mean 870k) pinned the
		whole population to width 2 = 2 of 16 cores (199% CPU, RSS 2.45 GB). Each
		genome is now charged its OWN cells; the same per-genome model, aggregated
		honestly. A genome bigger than the whole budget still runs alone.

		CONTIGUOUS on purpose: each sub-batch re-enters _evaluate_core with
		seed_offset = start*K, so legacy position seeds, CRN shared seeds, the
		cancel-guard and write-back stay bit-identical to the unbatched path —
		packing moves only the boundaries. Override with WNN_CTRL_EVAL_BATCH."""
		N = len(genomes)
		fixed = self._eval_batch_override(N)
		if fixed:
			return [(s, min(s + fixed, N)) for s in range(0, N, fixed)]
		cap = self._eval_budget_bytes() // self._eval_bytes_per_cell(genomes)
		bounds, start, acc = [], 0, 0
		for i, cells in enumerate(self._genome_cell_estimates(genomes)):
			if i > start and acc + cells > cap:
				bounds.append((start, i))
				start, acc = i, 0
			acc += cells
		bounds.append((start, N))
		return bounds

	# Sub-batch packing order (27/09/2026). "ffd" = first-fit-decreasing by summed
	# peak cells (largest genome first into the first sub-batch it fits), which
	# removes the singleton sub-batches contiguous packing leaves in growing BITS
	# stages (live: 49 genomes -> 18 sub-batches, 11 singletons). "contiguous" =
	# the 25/09 packing, kept for A/B and the parity test. Either way every genome
	# trains on its GLOBAL-index seed, so results are bit-identical; only the
	# grouping (hence peak memory and parallel width) moves.
	EVAL_PACKING = "ffd"

	def _eval_batch_groups(self, genomes: list) -> list[list[int]]:
		"""Sub-batches as lists of GLOBAL genome indices (each list ascending).
		WNN_CTRL_EVAL_BATCH keeps its fixed-width contiguous behaviour."""
		N = len(genomes)
		if self._eval_batch_override(N) or self.EVAL_PACKING == "contiguous":
			return [list(range(s, e)) for s, e in self._eval_batch_bounds(genomes)]
		return self._eval_batch_ffd(genomes)

	def _eval_batch_ffd(self, genomes: list) -> list[list[int]]:
		"""First-fit-decreasing into the same summed-cells budget. A genome bigger
		than the whole budget still runs alone. Deterministic: ties keep index order."""
		cap = self._eval_budget_bytes() // self._eval_bytes_per_cell(genomes)
		est = self._genome_cell_estimates(genomes)
		order = sorted(range(len(genomes)), key=lambda i: (-est[i], i))
		bins: list[list[int]] = []
		loads: list[int] = []
		for i in order:
			slot = next((b for b, load in enumerate(loads)
			             if load + est[i] <= cap), None)
			if slot is None:
				bins.append([i])
				loads.append(est[i])
			else:
				bins[slot].append(i)
				loads[slot] += est[i]
		return [sorted(b) for b in bins]

	# Memory-aware budget (01/11/2026, Luiz: "make it configurable — if some IDS
	# dataset uses more memory we decrease, or increase if there is room").
	# WNN_CTRL_EVAL_BUDGET (set by phased_ga --eval-mem-budget): unset = the fixed
	# EVAL_BUDGET_BYTES (legacy); "<GB>" = that fixed budget; "auto" = a FRACTION of
	# the memory available RIGHT NOW, re-read at every packing (every generation),
	# so the controller shrinks its batches when the IDS worker grows and widens
	# them when the box is idle. Packing never changes results (global-index
	# seeds), only peak memory and parallel width.
	AUTO_BUDGET_FRACTION = 0.5
	AUTO_BUDGET_MIN_BYTES = 2 * 1024 ** 3
	AUTO_BUDGET_MAX_BYTES = 32 * 1024 ** 3

	def _eval_budget_bytes(self) -> int:
		import os
		mode = (os.environ.get("WNN_CTRL_EVAL_BUDGET") or "").strip().lower()
		if not mode:
			return self.EVAL_BUDGET_BYTES
		if mode != "auto":
			gb = float(mode)
			if not gb > 0:
				raise ValueError(f"WNN_CTRL_EVAL_BUDGET must be 'auto' or a positive GB value, got {mode!r}")
			return int(gb * 1024 ** 3)
		import psutil
		avail = psutil.virtual_memory().available
		budget = int(min(self.AUTO_BUDGET_MAX_BYTES,
		                 max(self.AUTO_BUDGET_MIN_BYTES, avail * self.AUTO_BUDGET_FRACTION)))
		print(f"[ControllerEvaluator] eval memory budget auto: {budget / 1024 ** 3:.1f} GB "
		      f"({self.AUTO_BUDGET_FRACTION:.0%} of {avail / 1024 ** 3:.1f} GB available)", flush=True)
		return budget

	@staticmethod
	def _eval_batch_override(N: int) -> int:
		"""Fixed sub-batch width from WNN_CTRL_EVAL_BATCH, or 0 when unset/invalid."""
		import os
		ov = os.environ.get("WNN_CTRL_EVAL_BATCH")
		if not ov:
			return 0
		try:
			return max(1, min(N, int(ov)))
		except ValueError:
			return 0

	def _genome_cell_estimates(self, genomes: list) -> list[int]:
		"""Per-genome peak-cell estimate. Measured from warm-start cells where present;
		a genome with none (fresh, or cells dropped) will train from scratch to an
		unknown size, so it is charged the largest MEASURED genome — the old
		whole-population stance, kept only where nothing is known. Light modes
		(QUAD/QSR/BINARY) floor at 200k; heavy (TERNARY/PLN accumulate ~30x QUAD's
		cells during DAGGER) at 7M; the split trainer adds its own floor."""
		heavy = self.spec.memory_mode_int() in (0, 5)
		floor = max(7_000_000 if heavy else 200_000, self._split_cell_floor(genomes))
		counts = [self._measured_cells(g) for g in genomes]
		unknown = max((c for c in counts if c), default=0)
		return [max(floor, c if c else unknown) for c in counts]

	@staticmethod
	def _measured_cells(genome) -> int:
		"""O(1) cell count off the Rust handle; 0 when the genome carries none.
		(History: this once called to_triples() to read two lengths, ~1 GB of
		tuples per genome, BEFORE the sub-batching it feeds.)"""
		c = getattr(genome, "cells", None)
		if c is None:
			return 0
		try:
			return int(c.cell_count())
		except Exception:
			return 0

	def _evaluate_core(self, genomes: list, *, write_back: bool = False,
	                   return_stats: bool = False, seed_offset: int = 0,
	                   generation=None, _skip_advance: bool = False,
	                   _global_idx: Optional[list[int]] = None) -> list:
		"""Unified train+score core behind BOTH controller eval entry points.

		Each genome trains by ACCUMULATING across K=num_eval_folds folds into ONE
		canonical controller — fold k+1 warm-starts from fold k's exported cells, so
		writes compound (RAM evidence accumulation, no weight-averaging problem) — then
		the final controller is closed-loop scored once. The "two arms" differ only by
		two booleans; the train/score/cancel-guard machinery is shared (no duplicate
		path):
		  * evaluate_batch          → write_back=False, return_stats=False
		  * evaluate_for_adaptation → write_back=?,     return_stats=True

		Per-fold training uses the Rust-batched trainer (ONE call across all genomes,
		~5x over per-genome), so the Lamarckian path gets the same speedup as the GA
		path; falls back to the per-genome Python core on Rust error. K=num_eval_folds
		is the project-wide "kfold always 5" for controllers (folds are random
		episode-pool seeds → accumulating is "more rollouts", NOT a CV leak;
		generalization is judged by the held-out --test-seed). Subsumes the old
		`fitness_seeds` averaging knob.

		Returns list[Metrics] (return_stats=False) or list[(Metrics, AdaptationStats)]
		(return_stats=True). ONE cancel-guard: PROPER cancel → sentinels and SKIP
		write-back (stamping untrained cells overflows the next warm-start); SPURIOUS →
		reset + retry up to _CANCEL_RETRIES, then raise loudly."""
		from wnn.ram.metrics import ControllerMetrics as Metrics
		from .recurrent_genome import MemoryPayload
		from wnn.control import cancel_state
		# H4: resolve this generation's active-axis mask (full 3-axis unless this
		# evaluator has axis_curriculum_gens set — only the NEURONS evaluator does).
		# Use the explicit generation if the framework passes one, else our counter.
		gen = generation if generation is not None else self._generation
		self._cur_axes = self._active_axes(gen)
		self._ensure_ga_ready()
		if not _skip_advance:
			self._advance_fold()  # advance the fold counter ONCE per eval, not per sub-batch
		# The CONTROLLER wheel's cancel flag — the one the SIGTERM handler sets and
		# the Rust controller kernels poll. This read wnn.accel (the WORKER wheel)
		# until 15/10/2026: since the 19/06 crate split the two are separate statics,
		# so the guard never saw a SIGTERM and cancelled no-op scores (all zeros)
		# went into selection, the held-out and stage-select (_tw515 s3).
		# require_accel() raises if the wheel is missing — never "never cancelled".
		from wnn.control._accel import require_accel
		ram_accelerator = require_accel()

		N = len(genomes)
		K = self.num_eval_folds
		shape_keys = [self._shape_key(g) for g in genomes]
		base_seeds = self._train_base_seeds(N, seed_offset, _global_idx)

		# Fix 3 (15/07): bound peak memory instead of letting it scale with the whole
		# population. The train+score below holds EVERY genome's controller cells at once
		# (pop=50 TERNARY ≈ 150GB — it accumulates ~30x QUAD's cells). So process the
		# population in memory-sized sub-batches: each RE-ENTERS this same core with fewer
		# genomes, so K-fold accumulate, per-genome seeds (base_seeds use the GLOBAL index,
		# passed as _global_idx), the cancel-guard and write-back are all bit-identical to
		# the unbatched path. `_skip_advance` keeps the fold counter advancing exactly ONCE.
		if _global_idx is None:
			groups = self._eval_batch_groups(genomes)
			if len(groups) > 1:
				return self._evaluate_groups(genomes, groups, write_back, return_stats,
				                             seed_offset, generation)

		_CANCEL_RETRIES = 3
		_cancel_attempt = 0
		while True:
			# Fold 0 inits from genome.cells (Lamarckian warm-start) or empty.
			from wnn.control import _accel as _ra
			cur_inits = []
			for g in genomes:
				cells = getattr(g, "cells", None)
				# Handles, not triples: an empty GenomeCells == "no warm-start".
				cur_inits.append(cells if cells is not None else _ra.GenomeCells())
			controllers = None
			last_stats = [None] * N
			trained = None
			if _rust_dagger_enabled() and N >= 1:
				# ONE call for the WHOLE fold chain: Rust accumulates fold k+1 onto
				# fold k's memory in place, so the cells never cross the FFI boundary
				# between folds. The old loop exported them to Python triples each
				# fold (~95 B/cell × N ≈ 2.4 GB at pop=50) purely to feed them back.
				all_fold_tasks = [(gi, [base_seeds[gi] + k for k in range(K)]) for gi in range(N)]
				try:
					trained = self._train_genomes_rust_batched(
						genomes, all_fold_tasks, init_override=cur_inits)
				except Exception as e:
					if not getattr(self, "_rust_dagger_batch_warned", False):
						import sys
						print(f"[ControllerEvaluator] ⚠️ batched Rust DAGGER FELL BACK to the "
						      f"per-genome Python path (accumulate): {e}",
						      file=sys.stderr, flush=True)
						self._rust_dagger_batch_warned = True
					trained = None
			if trained is None:
				# Fallback keeps the per-fold Python chain (cells DO round-trip here,
				# but this path only runs when the Rust batch trainer is unavailable).
				# cur_inits are handles now — materialise to triples on this legacy
				# path only (an empty handle yields ([], []) == no warm-start).
				fold_inits = [h.to_triples() for h in cur_inits]
				for k in range(K):
					trained = [
						self._train_core(*self._materialize(genomes[gi]),
						                 *fold_inits[gi], base_seeds[gi] + k)
						for gi in range(N)
					]
					if k < K - 1:
						fold_inits = [c.export_cells() for (c, _s) in trained]
			controllers = [c for (c, _s) in trained]
			last_stats = [s for (_c, s) in trained]

			scored = self._score_fitness(controllers, shape_keys)

			try:
				_cancelled = bool(ram_accelerator.is_cancelled()) if ram_accelerator else False
			except Exception:
				_cancelled = False
			if not _cancelled:
				break
			proper = cancel_state.sigterm_received()
			gp = f"gen {generation}" if generation is not None else "gen ?"
			print(f"[ControllerEvaluator] {gp} _evaluate_core [CANCEL-GUARD] cancel flag SET "
			      f"during eval of {N} genomes — "
			      f"{'PROPER (signum=' + str(cancel_state.last_signum()) + ')' if proper else 'SPURIOUS'}. "
			      f"write_back={write_back} → skipping write-back; "
			      f"{'returning sentinels' if proper else 'reset+retry'}.", flush=True)
			if proper:
				sentinel = Metrics(reward=float('-inf'), stable_rate=0.0,
				                   fitness=float('-inf'), mean_attitude_error_deg=180.0)
				if return_stats:
					return [(sentinel, AdaptationStats(reward=float('-inf'), stable_rate=0.0,
					         state_cell_counts=[], output_cell_counts=[])) for _ in genomes]
				return [sentinel for _ in genomes]
			_cancel_attempt += 1
			try:
				if ram_accelerator:
					ram_accelerator.reset_cancel_flag()
			except Exception as _e:
				print(f"[ControllerEvaluator] [CANCEL-GUARD] reset_cancel_flag failed: {_e}", flush=True)
			if _cancel_attempt >= _CANCEL_RETRIES:
				raise RuntimeError(
					f"[ControllerEvaluator] _evaluate_core cancelled {_CANCEL_RETRIES}x consecutively "
					f"(SPURIOUS — flag re-set each time) — refusing to return UNTRAINED controllers.")

		# Build per-genome results from the FINAL accumulated controller.
		out = []
		for gi, g in enumerate(genomes):
			reward, m = scored[gi]
			stable = float(m.get("stable_rate", 0.0))
			err = float(m.get("mean_attitude_error_deg", 0.0))
			st = last_stats[gi]
			# Phase 5c: stamp the splitting trainer's GA-handshake pressure onto the
			# genome so its offspring's mutation consumes it (grow state on
			# saturation, route connections to wished bits). Eval metadata; only the
			# arch genomes carry a `pressure` field.
			if isinstance(st, dict) and hasattr(g, "pressure"):
				g.pressure = (int(st.get("split_saturation", 0)),
				              tuple(st.get("split_wish_bits", ()) or ()))
			# Jerk + mono come from the SCORING dict `m` (the Rust scorer's single
			# source for ALL stages), NOT the training stats — so the fitness is
			# orthogonal to which stage produced the controller.
			_jerk = m.get("mean_pwm_jerk")
			_mono = m.get("mono_violations")
			_steady = m.get("mean_steady_error_deg")
			_effort = m.get("mean_effort")
			_pem = m.get("mean_position_error_m")
			_aem = m.get("mean_altitude_error_m")
			_dx, _dy = m.get("mean_dx_m"), m.get("mean_dy_m")
			metrics = Metrics(
				reward=float(reward), stable_rate=stable, fitness=float(reward),
				mean_attitude_error_deg=err,
				motor_jerk_mean=(float(_jerk) if _jerk is not None else None),
				mono_violations_total=(float(_mono) if _mono is not None else None),
				mean_steady_error_deg=(float(_steady) if _steady is not None else None),
				mean_effort=(float(_effort) if _effort is not None else None),
				mean_position_error_m=(float(_pem) if _pem is not None else None),
				mean_altitude_error_m=(float(_aem) if _aem is not None else None),
				mean_dx_m=(float(_dx) if _dx is not None else None),
				mean_dy_m=(float(_dy) if _dy is not None else None),
				mean_position_hold_m=m.get("mean_position_hold_m"),
				mean_dz_hold_m=m.get("mean_dz_hold_m"),
				mean_mid_error_deg=m.get("mean_mid_error_deg"),  # ABI 60 (None unless armed)
				episode_err_p99_deg=m.get("episode_err_p99_deg"),  # CTRL-58 (None unless armed)
			)
			if write_back or return_stats:
				# Fill counts straight from Rust; the old _cell_stats ALSO called
				# export_cells() unconditionally, materialising every cell as a
				# Python triple even when write_back was False.
				s_counts, o_counts = controllers[gi].cell_fill_counts()
				if write_back and hasattr(g, "cells"):
					# Stage B write-back: cells go controller → GenomeCells handle
					# → MemoryPayload wrapper, never through Python triples. This
					# was the single biggest allocation site in the evaluator.
					g.cells = controllers[gi].export_cells_handle()
				if return_stats:
					out.append((metrics, AdaptationStats(
						reward=float(reward), stable_rate=stable,
						state_cell_counts=s_counts, output_cell_counts=o_counts)))
					continue
			out.append(metrics)
		return out

	def _evaluate_groups(self, genomes: list, groups: list[list[int]], write_back: bool,
	                     return_stats: bool, seed_offset: int, generation) -> list:
		"""Run each sub-batch through _evaluate_core with the genomes' GLOBAL indices;
		return results in the ORIGINAL genome order."""
		order = "contiguous" if (self._eval_batch_override(len(genomes))
		                         or self.EVAL_PACKING == "contiguous") else "FFD"
		widths = [len(g) for g in groups]
		print(f"[ControllerEvaluator] {len(genomes)} genomes -> {len(groups)} sub-batches "
		      f"(packing {order}; widths {widths}; singletons {widths.count(1)})", flush=True)
		out: list = [None] * len(genomes)
		for idx in groups:
			res = self._evaluate_core(
				[genomes[i] for i in idx], write_back=write_back,
				return_stats=return_stats, seed_offset=seed_offset,
				generation=generation, _skip_advance=True, _global_idx=idx)
			for i, r in zip(idx, res):
				out[i] = r
		return out

	def evaluate_batch(self, genomes: list, *, generation: Optional[int] = None,
	                   total_generations: Optional[int] = None,
	                   min_accuracy: Optional[float] = None) -> list:
		"""Train + closed-loop-score a batch → list[Metrics]. Thin wrapper over
		_evaluate_core (write_back=False, return_stats=False): each genome trains by
		accumulating K=num_eval_folds folds into one controller, then is scored.
		(total_generations / min_accuracy are accepted for interface compatibility —
		the GA viability check applies min_accuracy itself.)"""
		return self._evaluate_core(genomes, write_back=False, return_stats=False,
		                           generation=generation)

	def score_genomes(self, genomes: list, **_kw) -> list:
		"""Paradigm-B / MEMORY-dimension scorer: build each controller directly
		from the genome's OWN cells (NO training) and closed-loop score it. The
		cells ARE the genome here, so there's nothing to train — this is the
		batch_evaluate_fn a MEMORY-dimension strategy passes to optimize().

		Memory stage K-fold: same fold rotation as evaluate_batch. Genomes are
		cell-values overfit-prone in their own right (no arch search space to
		distract the GA), so K>1 here matters too."""
		from wnn.ram.metrics import ControllerMetrics as Metrics
		from wnn.control import cancel_state
		import os
		self._ensure_ga_ready()
		self._advance_fold()
		# The CONTROLLER wheel's cancel flag — the one the SIGTERM handler sets and
		# the Rust controller kernels poll. This read wnn.accel (the WORKER wheel)
		# until 15/10/2026: since the 19/06 crate split the two are separate statics,
		# so the guard never saw a SIGTERM and cancelled no-op scores (all zeros)
		# went into selection, the held-out and stage-select (_tw515 s3).
		# require_accel() raises if the wheel is missing — never "never cancelled".
		from wnn.control._accel import require_accel
		ram_accelerator = require_accel()
		# CANCEL GUARD (01/06/2026 — same proper-vs-spurious logic as
		# evaluate_batch). No training here (cells ARE the genome), but the GPU
		# score still polls the cancel flag, so a cancel mid-score yields a
		# degenerate batch. Proper cancel → sentinels (GA unwinds + dump/resume);
		# spurious → reset + retry up to 3×, then raise loudly.
		_CANCEL_RETRIES = 3
		_cancel_attempt = 0
		while True:
			controllers = [build_controller(controller_genome_from_arch(g, self.spec, self.thresholds))
			               for g in genomes]
			if self._batch_exports_armed():
				# CTRL-159 A2 / CTRL-162: a retried score starts the per-genome pools afresh (no double count).
				for pools in (self.tilt_wobble_by_genome, self.episode_rows_by_genome):
					if pools is not None:
						pools.clear()
				self._wob_genome_index = {id(c): i for i, c in enumerate(controllers)}
			scored = self._score_fitness(controllers, [self._shape_key(g) for g in genomes])
			try:
				_cancelled = bool(ram_accelerator.is_cancelled()) if ram_accelerator else False
			except Exception:
				_cancelled = False
			if not _cancelled:
				break
			proper = cancel_state.sigterm_received()
			print(
				f"[ControllerEvaluator] score_genomes [CANCEL-GUARD] cancel flag SET during "
				f"score of {len(genomes)} genomes — "
				f"{'PROPER (signum=' + str(cancel_state.last_signum()) + ')' if proper else 'SPURIOUS'}.",
				flush=True,
			)
			if proper:
				return [
					Metrics(reward=float("-inf"), stable_rate=0.0, fitness=float("-inf"),
					        mean_attitude_error_deg=180.0)
					for _ in genomes
				]
			_cancel_attempt += 1
			try:
				if ram_accelerator:
					ram_accelerator.reset_cancel_flag()
			except Exception as _e:
				print(f"[ControllerEvaluator] [CANCEL-GUARD] reset_cancel_flag failed: {_e}", flush=True)
			if _cancel_attempt >= _CANCEL_RETRIES:
				raise RuntimeError(
					f"[ControllerEvaluator] score_genomes cancelled {_CANCEL_RETRIES}x consecutively "
					f"(SPURIOUS — no SIGTERM to this process) — refusing to return a degenerate batch."
				)
		return _metrics_from_scored(scored)

	def score_mlp(self, payloads: list) -> list:
		"""CTRL-84 (ABI 71): the MLP baseline's scorer hook — score_genomes for MLP controllers.
		Each payload (mlp_payload.MlpPayload) is installed on an empty-memory controller of this
		evaluator's spec (same features, CTBR decode, delta law, inner rate loop, plant) and
		scored through the SAME path (fold rotation, _score_fitness → score_population → the
		Rust score_controllers_cpu / score_controllers_metal). No training. Returns
		[ControllerMetrics] in input order. A cancel mid-score raises (report-only caller)."""
		from wnn.control._accel import require_accel
		ram_accelerator = require_accel()
		# CTRL-110: a head that reads a reference PREVIEW needs tables with that tail
		# (mlp_payload.with_preview_tail); without it the far points would read the frozen last row.
		tr = getattr(self.episode_config, "track", None)
		need = max((p.preview_tail_s() for p in payloads), default=0.0)
		if tr is not None and need > float(tr.preview_tail_s) + 1e-12:
			raise ValueError(f"[ControllerEvaluator] score_mlp: a head reads a {need:g} s reference preview but the track "
			                 f"config carries a {tr.preview_tail_s:g} s tail — build the evaluator on "
			                 f"mlp_payload.with_preview_tail(episode_config, payload)")
		self._ensure_ga_ready()
		self._advance_fold()
		sc, oc = random_connectivity(self.spec, seed=0)  # never read: the head replaces the lookup
		controllers = []
		for p in payloads:
			c = build_controller(ControllerGenome(spec=self.spec, thresholds=self.thresholds,
			                                      state_connections=sc, output_connections=oc))
			p.attach(c)
			controllers.append(c)
		scored = self._score_fitness(controllers, [("mlp", p.shape_key()) for p in payloads])
		if bool(ram_accelerator.is_cancelled()):
			raise RuntimeError("[ControllerEvaluator] score_mlp: cancel flag set during the score")
		return _metrics_from_scored(scored)

	def _score_grouped(self, controllers: list, shape_keys: list) -> list:
		"""Score controllers in shape-uniform groups, reassembled in input order.
		Each group goes through score_population (GPU-batched, uniform shape).
		In hybrid mode (WNN_CONTROLLER_GPU_EVAL=2) groups are dispatched concurrently
		across a GPU worker + CPU rayon with straggler-stealing (_score_grouped_hybrid)."""
		from collections import defaultdict
		groups: dict = defaultdict(list)
		for i, key in enumerate(shape_keys):
			groups[key].append(i)
		group_list = list(groups.items())
		# CTRL-159 A2 / CTRL-162: a batched read never steals a group across devices (the per-candidate read it
		# replaces scores one shape group on ONE device; a steal would move a member's wobble by ~1e-3).
		if (getattr(self, "eval_mode", "gpu") == "hybrid" and len(group_list) > 1
		        and not self._batch_exports_armed()):
			return self._score_grouped_hybrid(controllers, group_list)
		scored: list = [None] * len(controllers)
		for key, idxs in group_list:
			sub = self.score_population([controllers[i] for i in idxs])
			for j, i in enumerate(idxs):
				scored[i] = sub[j]
		return scored

	def _score_grouped_hybrid(self, controllers: list, group_list: list) -> list:
		"""Concurrent GPU+CPU group dispatch with straggler-stealing (Luiz 09/07):
		a GPU worker thread and the CPU (rayon, main thread) both pull shape-groups
		from a shared queue — whoever's free grabs the next. If the GPU is stalled on
		its last group (starved behind the IDS worker's kernels), the CPU steals it
		(re-scores on CPU); whichever finishes first wins, the loser's result is dropped.
		So the GPU is used only in the gaps it's actually available, CPU covers the rest,
		and no group blocks on a starved GPU. The abandoned GPU thread is a daemon and
		finishes on its own (its late result is discarded via the `done` guard)."""
		import threading
		from queue import Queue, Empty
		try:
			from wnn.control._accel import score_controllers_metal, score_controllers_cpu
		except Exception:
			# No accel → fall back to the serial GPU/CPU path.
			scored = [None] * len(controllers)
			for key, idxs in group_list:
				sub = self.score_population([controllers[i] for i in idxs])
				for j, i in enumerate(idxs):
					scored[i] = sub[j]
			return scored
		scored: list = [None] * len(controllers)
		done = [False] * len(group_list)
		lock = threading.Lock()
		pending: Queue = Queue()
		for gi in range(len(group_list)):
			pending.put(gi)

		def _store(gi: int, sub: list) -> None:
			_, idxs = group_list[gi]
			for j, i in enumerate(idxs):
				scored[i] = sub[j]
			done[gi] = True

		def _score(gi: int, scorer):
			_, idxs = group_list[gi]
			return self._score_population_rust([controllers[i] for i in idxs], scorer)

		def _gpu_worker():
			while True:
				try:
					gi = pending.get_nowait()
				except Empty:
					break
				with lock:
					if done[gi]:
						continue
				sub = _score(gi, score_controllers_metal)  # blocks on GPU (may be starved)
				with lock:
					if sub is None:
						pending.put(gi)      # GPU failed → hand back to the CPU
					elif not done[gi]:
						_store(gi, sub)

		gpu_t = threading.Thread(target=_gpu_worker, daemon=True)
		gpu_t.start()
		# CPU (main thread): drain the queue with the rayon scorer.
		while True:
			try:
				gi = pending.get_nowait()
			except Empty:
				break
			with lock:
				if done[gi]:
					continue
			sub = _score(gi, score_controllers_cpu)
			with lock:
				if sub is not None and not done[gi]:
					_store(gi, sub)
		# Straggler steal: any group still in-flight on a stalled GPU → CPU re-scores.
		gpu_t.join(timeout=0.2)
		for gi in range(len(group_list)):
			with lock:
				if done[gi]:
					continue
			sub = _score(gi, score_controllers_cpu)
			with lock:
				if not done[gi]:
					_store(gi, sub)
		return scored

	def evaluate_single(self, genome) -> float:
		"""Single-genome lower-is-better scalar (-reward). Fallback path."""
		return -self.evaluate_batch([genome])[0].reward

	# ------------------------------------------------------------------
	# Lamarckian / adaptive-eval interface (Phase B step 4b). Trains + scores
	# AND surfaces per-neuron fill stats from the trained controller (export_cells)
	# so ControllerAdaptationStrategy can drive stats-guided genesis. Optionally
	# stamps the trained cells back into genome.cells (Lamarckian write-back) —
	# the acquired memory is then inherited (and remapped by 4a under arch genesis).
	# ------------------------------------------------------------------

	def evaluate_for_adaptation(self, genomes: list, *, write_back: bool = False,
	                            seed_offset: int = 0) -> list:
		"""Train (Lamarckian warm-start) + score + optionally write the accumulated
		cells back, returning per genome (Metrics, AdaptationStats). Thin wrapper over
		_evaluate_core (return_stats=True). See _evaluate_core for the K-fold accumulate
		semantics; with write_back the final accumulated state is stamped into
		genome.cells so offspring inherit it."""
		return self._evaluate_core(genomes, write_back=write_back, return_stats=True,
		                           seed_offset=seed_offset)

__all__ = [
	"ControllerSpec",
	"ControllerGenome",
	"AdaptationStats",
	"ControllerEvaluator",
	"fit_thresholds_from_pid_rollouts",
	"collect_student_feature_samples",
	"calib_episode_config",
	"random_connectivity",
	"build_controller",
	"NUM_FEATURES",
]
