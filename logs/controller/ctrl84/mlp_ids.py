"""CTRL-84: the MLP baseline as a SCORABLE CONTROLLER KIND for the CTRL-83 / all-in tooling.

id = "mlp<arm>_s<N>"  (arm a = 2x64, b = matched to the WNN loose 4 B/key size 2x574, c = matched to the WNN
      compact pef64 size 2x366 = EQUAL MEMORY; N = the seed paired with l2bnm sN)
  payload : <DATA>/mlp<arm>_s<N>.npz  (the VAL-selected head, mlp_baseline.py)
  plant   : the l2bnm sN run (argv, episodes, the thresholds' train seed) — the MLP trains under that run's
            training conditions (l2b + nominal-mass anchor, NO training spread) and flies exactly the plant
            and the episodes its paired WNN is scored on.
Hooks (the same Rust scorer call the WNN row is captured from, ControllerEvaluator.score_mlp):
  ctrl83/allin.py score mlp<arm>_sN        -> THE primary read: all-in at 10 s (THE standard since 28/11 ~22:00 EST) (cell `all`, 35 units x 100 eps)
                                              via ctrl93/long_score.py (G1, G2 plant identity, G5 floor, steps gate)
  ctrl83/score_cell.py mlp<arm>_sN <cell>  -> the 2 s caches (nom = in-range reference)
  scripts/ctrl_seed_table.py --experiment all-in prints the MLP (a) / (b) / (c) rows from the all-in caches.
DATA (CTRL84_DATA overrides) is ABSOLUTE in the shared tree, like every other ctrl8x cache, so a campaign run
from any checkout lands its payloads where the shared-tree readout finds them.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED_LOGS = "/Users/lacg/wnn/logs/controller"
DATA = os.environ.get("CTRL84_DATA", os.path.join(SHARED_LOGS, "ctrl84", "data"))
# (b) = fp32 weight count ~ the l2bnm winners' TRUE keys: 296,260 / 386,398 / 356,077 (s1-s3,
# experiments/h743_keys.json = runs.log "cells M (tb)", mean 346,245) -> 2 x 574 = 346,700 params (+0.13 %;
# 2 x 573 = 345,523 is -0.21 %) (prereg §Arms).
# (c) = fp32 bytes ~ the l2bnm winners' COMPACT pef64 encoding (what export_controller_c.py --key-format pef64 ships):
# bytes_pef64 511,760 / 632,932 / 593,096 (s1-s3, experiments/h743_keys.json, mean 579,262.7 B) / 4 B = 144,815.7 params
# -> 2 x 366 = 144,940 params = 579,760 B (+0.09 %; 2 x 365 = 144,179 is -0.44 %) (prereg §Arms). (b) is ~2.4x (c).
# params(h) = 24*h + h + h*h + h + 4*h + 4 = h^2 + 30 h + 4 (24 features, 4 motors; mlp_payload.param_count).
ARMS = {"a": (64, 64), "b": (574, 574), "c": (366, 366)}
SEEDS = (1, 2, 3, 4, 5)
BASE_ARM = "l2bnm"  # the paired WNN arm (ctrl83/cells.py EXTRA_WNN) — the base, reverted by Luiz 28/11
# l2bnm's TRAINING conditions on top of l2b: --anchor-mass nominal and NO training spread (wear / lag / mass /
# noise / inertia / latency ranges all off). mlp_baseline.py refuses a paired argv that does not parse to them.
BASE_TRAIN = dict(anchor_mass="nominal")
TRAIN_RANGE_FIELDS = ("train_motor_asym_mag", "train_motor_lag_range", "train_inertia_jitter", "train_latency_ms",
                      "train_mass_jitter", "train_noise_scale", "train_motor_asym_range")
# CTRL-97 (docs/ctrl97_mlp_fairness_prereg.md): two VARIANTS of each head, scorable under their own ids
# mlp<arm><variant>_s<N>, payloads in ctrl97/data (never in DATA):
#   cap = the SAME weights with every hidden activation capped at its in-range p99.5 (TRAIN-seed features; the exact
#         doubled 2-layer ReLU net, ctrl97/mlp_cap.py); dr = retrained with domain randomisation over the all-in ranges
#         (the ABI-70 training-only flags, HP grid selected on VAL, ctrl97/mlp_dr.py).
VARIANT_DATA = {"": DATA, "cap": os.path.join(SHARED_LOGS, "ctrl97", "data"), "dr": os.path.join(SHARED_LOGS, "ctrl97", "data")}
MLP_IDS = tuple(f"mlp{a}{v}_s{s}" for v in VARIANT_DATA for a in ARMS for s in SEEDS)


def is_mlp(k: str) -> bool:
	return k in MLP_IDS


def arm_seed(k: str) -> tuple:
	arm, s = k[3:].split("_s")
	return arm, int(s)


def variant(k: str) -> str:
	"""'' (the VAL-selected original) | 'cap' | 'dr' (CTRL-97)."""
	return arm_seed(k)[0][1:]


def payload_path(k: str) -> str:
	return os.path.join(VARIANT_DATA[variant(k)], f"{k}.npz")


def base_id(k: str) -> str:
	"""The ctrl83/cells.py controller id of the paired WNN (its run supplies argv / plant / episodes)."""
	return f"{BASE_ARM}_s{arm_seed(k)[1]}"


def check_base_train(ec) -> dict:
	"""The paired run's training conditions as parsed (raises unless they are l2bnm's: nominal anchor, no spread)."""
	anchor = getattr(ec, "anchor_mass", None)
	if anchor != BASE_TRAIN["anchor_mass"]:
		raise SystemExit(f"[ctrl84] paired run's anchor_mass {anchor!r} != {BASE_ARM}'s {BASE_TRAIN['anchor_mass']!r}")
	spread = {k: getattr(ec, k, None) for k in TRAIN_RANGE_FIELDS}
	if any(v is not None for v in spread.values()) or ec.train_spread_on():
		raise SystemExit(f"[ctrl84] paired run sets a training spread {BASE_ARM} does not: {spread}")
	return dict(anchor_mass=anchor, spread="none")
