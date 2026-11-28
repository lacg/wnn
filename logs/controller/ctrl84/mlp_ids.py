"""CTRL-84: the MLP baseline as a SCORABLE CONTROLLER KIND for the CTRL-83 stress tooling.

id = "mlp<arm>_s<N>"  (arm a = 2x64, b = WNN-footprint-matched 2x615; N = the seed paired with l2bnmw sN)
  payload : logs/controller/ctrl84/data/mlp<arm>_s<N>.npz  (the VAL-selected head, mlp_baseline.py)
  plant   : the l2bnmw sN run (argv, episodes, the thresholds' train seed) — the MLP trains under that
            run's training spread and flies exactly the plant and the episodes its paired WNN is scored on.
Hook: ctrl83/score_cell.py accepts these ids (score_wnn(..., mlp=<payload>) -> ControllerEvaluator.score_mlp,
the same Rust scorer call the WNN row is captured from, with the same G1-G3 gates incl. the G2 plant
identity and, on the joint cell `all`, the lag-range / inertia / latency gates; G4 is n/a — no logged
END); stress_table.py reads them with an arm argument, e.g.
  stress_table.py "WNN l2bnmw=l2bnmw" "MLP a=mlpa" "MLP b=mlpb"
The PRIMARY read is the joint-OOD cell `all` (Luiz 28/11); `nom` (in-range TEST) is a reference row.
CTRL84_DATA overrides the payload directory (the smoke run writes outside the cohort's data/).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CTRL84_DATA", os.path.join(HERE, "data"))
# (b) = fp32 weight bytes ~ the l2bnmw winners' TRUE-key bytes: 0.393 / 0.408 / 0.390 M keys (s1-s3,
# runs.log "cells M (tb)", mean 0.397 M) -> 2 x 615 = 396,679 params (prereg §Arms).
ARMS = {"a": (64, 64), "b": (615, 615)}
SEEDS = (1, 2, 3, 4, 5)
BASE_ARM = "l2bnmw"  # the paired WNN arm (ctrl83/cells.py EXTRA_WNN) — the adopted base (Luiz 28/11)
# l2bnmw's TRAINING conditions on top of l2b (--anchor-mass nominal --train-motor-asym-mag 0.30
# --train-motor-lag-range 0.15 0.30). mlp_baseline.py refuses a paired argv that does not parse to them.
BASE_TRAIN = dict(anchor_mass="nominal", train_motor_asym_mag=0.30, train_motor_lag_range=(0.15, 0.30))
MLP_IDS = tuple(f"mlp{a}_s{s}" for a in ARMS for s in SEEDS)


def is_mlp(k: str) -> bool:
	return k in MLP_IDS


def arm_seed(k: str) -> tuple:
	arm, s = k[3:].split("_s")
	return arm, int(s)


def payload_path(k: str) -> str:
	return os.path.join(DATA, f"{k}.npz")


def base_id(k: str) -> str:
	"""The ctrl83/cells.py controller id of the paired WNN (its run supplies argv / plant / episodes)."""
	return f"{BASE_ARM}_s{arm_seed(k)[1]}"


def check_base_train(ec) -> dict:
	"""The paired run's training spread as parsed (raises if it is not l2bnmw's BASE_TRAIN)."""
	got = dict(anchor_mass=getattr(ec, "anchor_mass", None), train_motor_asym_mag=getattr(ec, "train_motor_asym_mag", None),
	           train_motor_lag_range=getattr(ec, "train_motor_lag_range", None))
	ok = (got["anchor_mass"] == BASE_TRAIN["anchor_mass"]
	      and got["train_motor_asym_mag"] is not None
	      and abs(float(got["train_motor_asym_mag"]) - BASE_TRAIN["train_motor_asym_mag"]) < 1e-9
	      and got["train_motor_lag_range"] is not None
	      and all(abs(float(x) - y) < 1e-9 for x, y in zip(got["train_motor_lag_range"], BASE_TRAIN["train_motor_lag_range"])))
	if not ok:
		raise SystemExit(f"[ctrl84] paired run's training spread {got} != {BASE_ARM}'s {BASE_TRAIN}")
	# Everything else of the CTRL-89 training ranges must be OFF (l2bnmw predates them).
	extra = {k: getattr(ec, k, None) for k in ("train_inertia_jitter", "train_latency_ms", "train_mass_jitter",
	                                         "train_noise_scale", "train_motor_asym_range")}
	if any(v is not None for v in extra.values()):
		raise SystemExit(f"[ctrl84] paired run sets training ranges {BASE_ARM} does not: {extra}")
	return got
