"""CTRL-97 MLP fairness (docs/ctrl97_mlp_fairness_prereg.md): shared helpers. REPORT-ONLY, no src edits.

Registers the latency-curve cells in ctrl83/cells.py IN-PROCESS (cells.py itself is untouched, so no flying driver sees
a new cell): allat<L> = THE all-in cell (Amendment 5 levels, T/W floor 1.44 + pool resampling) with the control latency
FIXED at L ms instead of U(8, 12); allat0 = all-in with the latency key removed (no added delay). Everything else is
the all-in level, drawn per episode exactly as `all`.
"""
import dataclasses as dc, os, sys
os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"  # CPU scorer (the GPU belongs to the IDS worker)
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
CURVE = os.path.join(DATA, "curve")
sys.path.insert(0, "/Users/lacg/wnn/scripts")
for d in ("ctrl83", "ctrl84", "ctrl93"):
	sys.path.insert(0, os.path.join(LOGS, d))
import numpy as np
import cells as C
import mlp_ids as M

LATENCIES = (0, 2, 4, 6, 8, 10, 12)   # ms, fixed per cell
A = C.ALL_LEVELS


def lat_cell(ms: int) -> str:
	return f"allat{int(ms)}"


def _register():
	for ms in LATENCIES:
		cid = lat_cell(ms)
		if ms == 0:
			lv = {k: v for k, v in A.items() if k != "latency_ms"}
		else:
			lv = {**A, "latency_ms": (float(ms), float(ms))}
		C.CELL[cid] = (cid, "joint", f"all-in with the control latency FIXED at {ms} ms", False, C._zhang_joint(cid, lv))
		C.CELL_LEVELS[cid] = lv
		C.CELL_LAG_RANGE[cid] = lv["lag_range"]


_register()


def dr_ec(ec0):
	"""The DR training config: ec0 + EXACTLY the EpisodeConfig fields phased_ga sets from the ABI-70 training-only
	flags --train-motor-asym-range 0.64 1.00 --train-mass-jitter 0.38 --train-noise-scale 1.2
	--train-motor-lag-range 0.16 0.24 --train-inertia-jitter 0.20 --train-latency-range 8 12
	(episode_config_from_args). mlp_dr.py gates this against the WNN DR arm's parsed argv."""
	return dc.replace(ec0, train_motor_asym_range=tuple(A["wear_range"]), train_mass_jitter=float(A["mass"]),
	                  train_noise_scale=float(A["noise"]), train_motor_lag_range=tuple(A["lag_range"]),
	                  train_inertia_jitter=float(A["inertia"]), train_latency_ms=tuple(A["latency_ms"]))


DR_FLAGS = "--train-motor-asym-range 0.64 1.00 --train-mass-jitter 0.38 --train-noise-scale 1.2 " \
           "--train-motor-lag-range 0.16 0.24 --train-inertia-jitter 0.20 --train-latency-range 8 12"
DR_FIELDS = ("train_motor_asym_range", "train_mass_jitter", "train_noise_scale", "train_motor_lag_range",
             "train_inertia_jitter", "train_latency_ms", "train_motor_asym_mag")
