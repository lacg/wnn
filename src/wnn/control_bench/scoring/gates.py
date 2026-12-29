"""The scorer gates shared by every TEST scorer (moved from ctrl83/score_cell.py, WNN-7). Exit 2 on failure.

G2 PLANT IDENTITY: per unit, every plant/episode kwarg the WNN call receives equals the one the rival call receives
on the same stressed config (ICs, weather seed, motor wear, mass draws, lag, noise, drag, IMU, airframe and, joint
cells, the per-episode lag-draw range + the ABI-70 inertia / latency levels). G3: the cell's stress reached the call.
"""
import inspect
import sys

import numpy as np

from wnn.control_bench.scoring import stress_cells as C

# WNN kwarg -> rival kwarg, for the plant identity gate (G2).
PLANT_MAP = {
	"q0": "init_qs", "omega0": "init_omegas", "steps": "steps", "dt": "af_dt",
	"arm_length": "af_arm_length", "k_thrust": "af_k_thrust", "k_drag": "af_k_drag",
	"inertia": "af_inertia", "gravity": "af_gravity", "motor_lag_s": "motor_lag_s",
	"motor_lag_down_s": "motor_lag_down_s", "pwm_min": "pwm_min",
	**{k: k for k in ("dist_enabled", "dist_tau_bias", "dist_gust_sigma", "dist_gust_tau_c", "dist_motor_asym",
	                  "dist_gyro_sigma", "dist_gyro_bias_walk", "dist_accel_sigma", "dist_seed", "dist_dropout_prob",
	                  "dist_dropout_len_steps", "dist_obs_delay_steps", "dist_torque_scale_jitter",
	                  "translation", "imu_specific_force", "rotor_drag", "att_err_tilt_ref", "pos_zeta",
	                  "pos_max_tilt_rad", "alt_integral",
	                  # ABI 66 (CTRL-83 D1/D3): the design lag and the payload step reach both sides.
	                  "model_motor_lag_s", "payload_step_s", "payload_mass_scale",
	                  # ABI 69 (cell `all`): the per-episode plant-lag range. Same range + same dist_seed +
	                  # same episode count (init_qs) on both calls => the identical T_e per episode (one Rust
	                  # draw function; pinned by ctrl83_all_cell_tests point-range == fixed-plant identities).
	                  "train_motor_lag_range",
	                  # ABI 70 (CTRL-89): the per-episode joint inertia scale + control latency (cells `all`,
	                  # `allz90`). Both sides draw them from dist_seed per episode, so equal kwargs = equal draws.
	                  "inertia_jitter", "control_latency_ms",
	                  # CTRL-219: the ordinary day, drawn from dist_seed per episode on both sides.
	                  "ordinary_day")},
	"target_altitude": "s1_target_altitude", "init_z": "s1_init_z", "init_vz": "s1_init_vz",
	"ep_mass": "s1_mass", "ep_collective_frac": "s1_collective_frac", "init_x": "s2_init_x",
	"init_y": "s2_init_y", "pos_omega": "pos_omega_n",
}
# Which WNN kwarg each axis must move (G3).
AXIS_KW = {"wear": ("dist_motor_asym",), "mass": ("ep_mass",), "lag": ("motor_lag_s",), "noise": ("dist_gyro_sigma",),
           "inertia": ("inertia_jitter",), "latency": ("control_latency_ms",),  # CTRL-89 (ABI 70)
           "payload": ("payload_step_s",),
           # joint cells: every stressed parameter must reach the call at once (+ the CTRL-89 ones,
           # per cell from stress_cells.jitter_levels — gate_jitter below).
           "joint": ("dist_motor_asym", "ep_mass", "dist_gyro_sigma", "train_motor_lag_range")}


def die(msg):
	print(f"CTRL83 GATE FAIL: {msg}", file=sys.stderr)
	sys.exit(2)


def bound(fn, args, kwargs):
	"""Every argument of a captured call by name, scorer defaults filled in."""
	b = inspect.signature(fn).bind(*args, **kwargs)
	b.apply_defaults()
	return dict(b.arguments)


def as_arr(v):
	if v is None:
		return None
	if isinstance(v, str):
		return v
	return np.asarray(v, dtype=float).ravel()


def plant_identity(wnn_kw, riv_kw, unit):
	bad = []
	for wk, rk in PLANT_MAP.items():
		a, b = as_arr(wnn_kw.get(wk)), as_arr(riv_kw.get(rk))
		if a is None and b is None:
			continue
		if a is None or b is None or a.shape != b.shape or not np.allclose(a, b, rtol=1e-6, atol=1e-9):
			bad.append(f"{wk}/{rk}: wnn {None if a is None else a[:6]} vs rival {None if b is None else b[:6]}")
	if bad:
		die(f"unit {unit}: WNN and rival do NOT fly the same plant: " + "; ".join(bad))


def gate_jitter(cell, wkw):
	"""CTRL-89 (ABI 70): the inertia / latency a joint cell carries (stress_cells.jitter_levels — the SAME LEVELS dict
	its transform reads) reached the WNN call, and a cell carrying none sent none. G2 holds the rival to the same."""
	want = C.jitter_levels(cell)
	for kw in ("inertia_jitter", "control_latency_ms"):
		got = as_arr(wkw.get(kw))
		if kw not in want:
			if got is not None and np.any(got != 0.0):
				die(f"{cell}: {kw} {wkw.get(kw)} reached the call but the cell carries none")
			continue
		w = as_arr(want[kw])
		if got is None or got.shape != w.shape or not np.allclose(got, w):
			die(f"{cell}: {kw} {wkw.get(kw)} != the cell's level {want[kw]}")
