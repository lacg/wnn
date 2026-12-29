"""CTRL-84: the MLP baseline as a SCORABLE CONTROLLER KIND for the all-in / track scorers.
WNN-7: moved from logs/controller/ctrl84/mlp_ids.py (scoring/allin.py, scoring/cell_score.py, scoring/track.py read it).

id = "mlp<arm>_s<N>"  (arm a = 2x64, b = matched to the WNN loose 4 B/key size 2x574, c = matched to the WNN
      compact pef64 size 2x366 = EQUAL MEMORY; N = the seed paired with l2bnm sN)
  payload : <DATA>/mlp<arm>_s<N>.npz  (the VAL-selected head, mlp_baseline.py)
  plant   : the l2bnm sN run (argv, episodes, the thresholds' train seed) — the MLP trains under that run's
            training conditions (l2b + nominal-mass anchor, NO training spread) and flies exactly the plant
            and the episodes its paired WNN is scored on.
Hooks (the same Rust scorer call the WNN row is captured from, ControllerEvaluator.score_mlp):
  scoring/allin.py score mlp<arm>_sN       -> THE primary read: all-in at 10 s (THE standard since 28/11 ~22:00 EST) (cell `all`, 35 units x 100 eps)
                                              via scoring/long_score.py (G1, G2 plant identity, G5 floor, steps gate)
  scoring/cell_score.py mlp<arm>_sN <cell> -> the 2 s caches (nom = in-range reference)
  scripts/ctrl_seed_table.py --experiment all-in prints the MLP (a) / (b) / (c) rows from the all-in caches.
DATA (CTRL84_DATA overrides) is ABSOLUTE in the shared tree, like every other ctrl8x cache, so a campaign run
from any checkout lands its payloads where the shared-tree readout finds them.
"""
import os

from wnn.control_bench.paths import BenchPaths

SHARED_LOGS = str(BenchPaths.from_env().logs)
DATA = os.environ.get("CTRL84_DATA", os.path.join(SHARED_LOGS, "ctrl84", "data"))
# (b) = fp32 weight count ~ the l2bnm winners' TRUE keys: 296,260 / 386,398 / 356,077 (s1-s3,
# experiments/h743_keys.yaml = runs.log "cells M (tb)", mean 346,245) -> 2 x 574 = 346,700 params (+0.13 %;
# 2 x 573 = 345,523 is -0.21 %) (prereg §Arms).
# (c) = fp32 bytes ~ the l2bnm winners' COMPACT pef64 encoding (what export_controller_c.py --key-format pef64 ships):
# bytes_pef64 511,760 / 632,932 / 593,096 (s1-s3, experiments/h743_keys.yaml, mean 579,262.7 B) / 4 B = 144,815.7 params
# -> 2 x 366 = 144,940 params = 579,760 B (+0.09 %; 2 x 365 = 144,179 is -0.44 %) (prereg §Arms). (b) is ~2.4x (c).
# params(h) = 24*h + h + h*h + h + 4*h + 4 = h^2 + 30 h + 4 (24 features, 4 motors; mlp_payload.param_count).
ARMS = {"a": (64, 64), "b": (574, 574), "c": (366, 366)}
SEEDS = (1, 2, 3, 4, 5)
BASE_ARM = "l2bnm"  # the paired WNN arm (a run registry arm) — the base, reverted by Luiz 28/11
# l2bnm's TRAINING conditions on top of l2b: --anchor-mass nominal and NO training spread (wear / lag / mass /
# noise / inertia / latency ranges all off). mlp_baseline.py refuses a paired argv that does not parse to them.
BASE_TRAIN = dict(anchor_mass="nominal")
TRAIN_RANGE_FIELDS = ("train_motor_asym_mag", "train_motor_lag_range", "train_inertia_jitter", "train_latency_ms",
                      "train_mass_jitter", "train_noise_scale", "train_motor_asym_range", "train_tw_tail")
# CTRL-97 (docs/ctrl97_mlp_fairness_prereg.md): two VARIANTS of each head, scorable under their own ids
# mlp<arm><variant>_s<N>, payloads in ctrl97/data (never in DATA):
#   cap = the SAME weights with every hidden activation capped at its in-range p99.5 (TRAIN-seed features; the exact
#         doubled 2-layer ReLU net, ctrl97/mlp_cap.py); dr = retrained with domain randomisation over the all-in ranges
#         (the ABI-70 training-only flags, HP grid selected on VAL, ctrl97/mlp_dr.py).
VARIANT_DATA = {"": DATA, "cap": os.path.join(SHARED_LOGS, "ctrl97", "data"), "dr": os.path.join(SHARED_LOGS, "ctrl97", "data")}
MLP_IDS = tuple(f"mlp{a}{v}_s{s}" for v in VARIANT_DATA for a in ARMS for s in SEEDS)
# CTRL-108 (Luiz 03/12: the MLP is a classical rival in the CURRENT tables, not "later"): the same DAgger baseline PAIRED
# WITH ANOTHER BASE ARM, under that arm's own run argv (EpisodeConfig verbatim: sensor, tracking reference + rows, its
# training conditions; no range added or removed). id = "mlp<pair><arm>_s<N>", payload <PAIRS[pair]['data']>/<id>.npz.
#   tr = the mocap TRACKING base l2bnmp_mocap_tr (CTRL-101 TR: --track fig8 + ev/ar rows, lab-mocap position sensor), read
#        on all-in 10 s + pos sensor mocap (scoring/allin.py) and on the figure-8 track read (scoring/track.py).
#        (c) = EQUAL MEMORY to the TR winners' COMPACT pef64 encoding, s1-s3 (the seeds this campaign pairs first, as
#        CTRL-84 sized (c) on its s1-s3): bytes_pef64 1,271,552 / 1,123,856 / 1,139,440 (experiments/h743_keys.yaml),
#        mean 1,178,282.7 B / 4 B = 294,570.7 fp32 params. 28 features (24 + ev_x ev_y ar_x ar_y), 4 motors:
#        params(h) = 28 h + h + h^2 + h + 4 h + 4 = h^2 + 34 h + 4 -> 2 x 526 = 294,564 params (-0.002 %; 2 x 527 = 295,651
#        is +0.37 %). (s1-s5 mean 1,306,400.8 B would give 2 x 555.)
#        (c5) = the SAME rule over all five TR seeds (Luiz 03/12 ~21:30 EST: "re-size to 2x555 ... let's do this"):
#        s1-s5 mean 1,306,400.8 B / 4 B = 326,600.2 params -> 2 x 555 = 326,899 params (+0.09 %; 2 x 554 is -0.26 %).
#        (c5) SUPERSEDES (c) as the table row; (c) s1 (2 x 526, all-in 23.31 % stable) stays on disk as history.
# Existing ids (above) are untouched: every function below answers exactly as before for them.
CTRL108_DATA = os.environ.get("CTRL108_DATA", os.path.join(SHARED_LOGS, "ctrl108", "data"))
# CTRL-110 (controller ABI 84, Luiz 04/12 "SimpleFlight first"): the SimpleFlight-faithful rival (Chen et al. 2025 RA-L,
# docs/ctrl108_literature_mlp_and_trl2_improvement_plan.md §3.2 R1), PAIRED with the same TR base and trained by OUR
# DAgger (MPCOF teacher) — "SimpleFlight inputs/architecture, imitation-trained". An arm is a dict:
#   hidden  3 hidden layers (SimpleFlight: "three-layer MLPs ... output dimension 256");
#   kind    "elu+ln" = Linear -> ELU -> LayerNorm per hidden layer (paper: ELU + LayerNorm; order = OmniDrones make_mlp);
#   obs     controller/mlp_obs.rs: "sf" = 10-point 0.5 s world-frame preview + v + R (+ uprev + anchor, the delta-law
#           interface state: see mlp_obs.rs), "sfpure" = the paper's actor input verbatim, "sf28" = our 28 features +
#           the same preview (R1-sf28: does the preview or the representation carry the gain);
#   smooth  the action-change penalty weight in the imitation loss (SimpleFlight lambda = 0.4, mlp_fitter.py).
#   a   = SF 3x256, obs sf                         146,436 params
#   c5  = SF obs sf, EQUAL MEMORY to TR compact s1-s5 (326,600 params): 2h^2 + 60h + 4 -> h = 389 = 325,986 (-0.19 %;
#         390 = 327,604 is +0.31 %)
#   f28 = 3x256 on sf28 (58 inputs)                149,252 params
#   p   = 3x256 on sfpure (42 inputs, no interface state; the u_{t-1} ablation)   143,876 params
# Payloads in ctrl110/data; every head is CPU-scored (the Metal kernel refuses ELU / LayerNorm / non-feature inputs).
CTRL110_DATA = os.environ.get("CTRL110_DATA", os.path.join(SHARED_LOGS, "ctrl110", "data"))
_SF = dict(kind="elu+ln", smooth=0.4)
PAIRS = {"tr": dict(base_arm="l2bnmp_mocap_tr", arms={"c": (526, 526), "c5": (555, 555)}, data=CTRL108_DATA, seeds=SEEDS,
                    pos_sensor="mocap", label="MLP (c) 2×555 (= TR compact size, s1-s5)"),
         "trsf": dict(base_arm="l2bnmp_mocap_tr", data=CTRL110_DATA, seeds=SEEDS, pos_sensor="mocap",
                      label="SimpleFlight MLP 3×256 ELU+LN, preview (DAgger)",
                      arms={"a": dict(hidden=(256, 256, 256), obs="sf", **_SF),
                            "c5": dict(hidden=(389, 389, 389), obs="sf", **_SF),
                            "f28": dict(hidden=(256, 256, 256), obs="sf28", **_SF),
                            "p": dict(hidden=(256, 256, 256), obs="sfpure", **_SF),
                            # r = SimpleFlight's OWN learner: PPO on the Rust env (rivals/ppo_trainer.py; the action-change
                            # term is then in the REWARD — SimpleFlight's code reward, controller/ppo_env.rs — not in a
                            # loss), obs sf, 3x256 ELU+LN. Deploys the FINAL checkpoint at `iterations`, the budget
                            # DECLARED here before the seeds launch (ruling docs/ctrl110_ppo_selection_ruling.md §3.1;
                            # SimpleFlight's 15,000 epochs). The only arm that can beat its teacher (plan §3.1 R2).
                            "r": dict(hidden=(256, 256, 256), obs="sf", kind="elu+ln", smooth=0.0, method="ppo",
                                      iterations=15000)})}
# CTRL-168 (Luiz 20/12, D1): the Differentiable Weightless Controller rival (Kresse & Lampert ICML 2026), PAIRED WITH THE
# PAPER SET (CTRL-167 fresh-seed set), not a single development base. Arms carry kind "dwc" (payload
# rivals/dwc/dwc_payload.DwcPayload, controller ABI 108 set_dwc_head; ABI 109 adds the Metal twin, so CPU or GPU scorer):
#   b1 = DAgger against the paired run's own teacher and budget (rivals/dwc_trainer.py dagger; D3: the 4-config grid on
#        s1-s3, pooled VAL pick, then FIXED for s4-s30 — docs/ctrl168_dwc_baseline_design.md §3);
#   b1x = b1 on the DWC paper's largest circuit with the MLP rival's robust input scaling (CTRL-181; one declared config);
#   b2 = SAC + EFD with float critics, the paper's learner and its 1M-step budget (rivals/dwc_trainer.py sac; D2: n = 10).
# CTRL-167 (Luiz 21/12/2026 ~09:20 EST, the paper arms confirmed): the DWC pairs with the paper set's BASE arm, TWTMMG
# BINARY + vote as flown, on the FRESH seed set (experiments/controller/ctrl167_paper.toml: --base-seed 167000000 + N,
# token 'ps167' heading every paper-set registry arm, so mlpdwc*_sN can only ever pair with a fresh-seed run sN).
CTRL168_DATA = os.environ.get("CTRL168_DATA", os.path.join(SHARED_LOGS, "ctrl168", "data"))
PAPER_SET_SEED_TOKEN = "ps167"
PAPER_SET_ARM = f"{PAPER_SET_SEED_TOKEN}_twtmmg_bin"
DWC_B1_SEEDS = tuple(range(1, 6))    # n = 5 for every DWC row (Luiz 23/12/2026; D2 had B1 at 30, B2 at 10)
DWC_B2_SEEDS = DWC_B1_SEEDS          # on MPS
PAPER_SET_SEEDS = DWC_B1_SEEDS
PAIRS["dwc"] = dict(base_arm=PAPER_SET_ARM, data=CTRL168_DATA, seeds=PAPER_SET_SEEDS, pos_sensor="mocap",
                    label="DWC 2×1024 LUT-6",
                    arms={"b1": dict(hidden=(1024, 1024), kind="dwc", obs="feat", method="dagger"),
                          "b1x": dict(hidden=(16384, 16384), kind="dwc", obs="feat", method="dagger"),
                          "b2": dict(hidden=(1024, 1024), kind="dwc", obs="feat", method="sac", steps=1_000_000,
                                     seeds=DWC_B2_SEEDS)})
# CTRL-172 amendment A3 (Luiz 22/12/2026): the SAME two DWC recipes on the PILOT's seeds, paired with TWTMMG s1-s5 (the
# paper set's fresh runs do not exist yet). Development seeds: never pooled with, nor a source for, the paper-set DWC.
PAIRS["dwcp"] = {**PAIRS["dwc"], "base_arm": "l2bnmp_mocap_trpl2h5otb10twtmmg", "data": os.path.join(CTRL168_DATA, "pilot"),
                 "seeds": SEEDS, "label": "DWC 2×1024 LUT-6 (pilot)",
                 "arms": {a: {k: v for k, v in d.items() if k != "seeds"} for a, d in PAIRS["dwc"]["arms"].items()}}
# CTRL-167 (Luiz 21/12 ~10:05 EST): the MLP and SF-PPO rows RETRAINED on the paper set's fresh seeds, paired with the same
# base run sN as the DWC (every comparison paired), to n = 30. The recipes their s1-s5 TR rows flew, unchanged:
#   ps   c5 = MLP (c) 2x555 relu on the feature vector, DAgger, the HP grid + VAL rule (mlp_trainer --pair ps --arm c5)
#   pssf r  = SF-PPO 3x256 ELU+LN on obs sf, SimpleFlight code reward, FINAL checkpoint at the declared 15,000 it
#             (ppo_trainer --pair pssf --arm r --iterations 15000)
# 2x555 stays the TR-compact equal-memory size of the CTRL-108 row (not re-sized to the paper-set winners).
CTRL167_DATA = os.environ.get("CTRL167_DATA", os.path.join(SHARED_LOGS, "ctrl167", "data"))
PAPER_SET_RIVAL_SEEDS = tuple(range(1, 31))
PAIRS["ps"] = dict(base_arm=PAPER_SET_ARM, arms={"c5": PAIRS["tr"]["arms"]["c5"]}, data=CTRL167_DATA,
                   seeds=PAPER_SET_RIVAL_SEEDS, pos_sensor="mocap", label="MLP (c) 2×555 (paper set)")
PAIRS["pssf"] = dict(base_arm=PAPER_SET_ARM, arms={"r": PAIRS["trsf"]["arms"]["r"]}, data=CTRL167_DATA,
                     seeds=PAPER_SET_RIVAL_SEEDS, pos_sensor="mocap", label="SF-PPO 3×256 (paper set)")
# CTRL-219 (docs/ctrl219_ordinary_day_prereg.md): the same recipes trained, tuned on VAL and read on the ordinary day. The paired run gives its argv, seeds and VAL
# drones; the flight conditions are ordinary_day/condition.py's (rivals/day_plant.py). Nothing else of a recipe moves.
CTRL219_DATA = os.environ.get("CTRL219_DATA", os.path.join(SHARED_LOGS, "ctrl219", "data"))
PAIRS["day"] = dict(base_arm=PAPER_SET_ARM, data=CTRL219_DATA, seeds=PAPER_SET_SEEDS, pos_sensor="mocap", label="on the ordinary day", ordinary_day="day",
                    arms={"c5": PAIRS["ps"]["arms"]["c5"], "r": PAIRS["pssf"]["arms"]["r"], **PAIRS["dwc"]["arms"]})
TRACKING_PAIRS = ("tr", "trsf", "ps", "pssf", "day")   # pairs whose base is a tracking run (pair_train_conditions checks --track)


def arm_seeds(P: dict, arm: str) -> tuple:
	"""The seeds of one paired arm: its own `seeds` (CTRL-167: DWC B2 at n = 10) or the pair's."""
	a = P["arms"][arm]
	return tuple(a.get("seeds", P["seeds"])) if isinstance(a, dict) else tuple(P["seeds"])


PAIR_IDS = tuple(f"mlp{p}{a}_s{s}" for p, P in PAIRS.items() if P["base_arm"] is not None for a in P["arms"]
                 for s in arm_seeds(P, a))
MLP_IDS = MLP_IDS + PAIR_IDS


def arm_spec(arms: dict, arm: str) -> dict:
	"""CTRL-110: an arm as dict(hidden, kind, obs, smooth, method, iterations) — a CTRL-84 / CTRL-108 arm is a bare
	hidden tuple (relu, the feature vector, no smoothness term, DAgger). method "ppo" = trained by rivals/ppo_trainer.py for
	`iterations` (the declared budget; its final checkpoint is deployed)."""
	a = arms[arm]
	if isinstance(a, dict):
		return dict(hidden=tuple(a["hidden"]), kind=a.get("kind", "relu"), obs=a.get("obs", "feat"), smooth=float(a.get("smooth", 0.0)),
		            method=a.get("method", "dagger"), iterations=a.get("iterations"))
	return dict(hidden=tuple(a), kind="relu", obs="feat", smooth=0.0, method="dagger", iterations=None)


def all_seeds() -> tuple:
	"""Every seed any MLP id may carry (CTRL-84 SEEDS and every pair's arms): the trainers' --seed choices."""
	return tuple(sorted(set(SEEDS) | {s for P in PAIRS.values() for a in P["arms"] for s in arm_seeds(P, a)}))


def pair_of(k: str):
	"""The PAIRS key of a CTRL-108 paired id (mlp<pair><arm>_s<N>), None for a CTRL-84 / CTRL-97 id."""
	if k not in PAIR_IDS:
		return None
	return next(p for p in PAIRS if k.startswith(f"mlp{p}") and k[3 + len(p):].split("_s")[0] in PAIRS[p]["arms"])


def pair_arm_seed(k: str) -> tuple:
	"""(pair, arm, seed) of a CTRL-108 paired id."""
	p = pair_of(k)
	arm, s = k[3 + len(p):].split("_s")
	return p, arm, int(s)


def is_dwc(k: str) -> bool:
	"""CTRL-168: a DWC rival id (kind "dwc")."""
	p = pair_of(k)
	return p is not None and arm_spec(PAIRS[p]["arms"], pair_arm_seed(k)[1])["kind"] == "dwc"


def load_head(k: str):
	"""The scorable head of rival id k: an MlpPayload, or (CTRL-168) a DwcPayload — both install with .attach() and
	score through ControllerEvaluator.score_mlp."""
	if is_dwc(k):
		from wnn.control_bench.rivals.dwc.dwc_payload import DwcPayload
		return DwcPayload.load(payload_path(k))
	from wnn.control.mlp_payload import MlpPayload
	return MlpPayload.load(payload_path(k))


def is_mlp(k: str) -> bool:
	return k in MLP_IDS


def arm_seed(k: str) -> tuple:
	arm, s = k[3:].split("_s")
	return arm, int(s)


def variant(k: str) -> str:
	"""'' (the VAL-selected original; every CTRL-108 paired id) | 'cap' | 'dr' (CTRL-97)."""
	if pair_of(k) is not None:
		return ""
	return arm_seed(k)[0][1:]


def payload_path(k: str) -> str:
	p = pair_of(k)
	if p is not None:
		return os.path.join(PAIRS[p]["data"], f"{k}.npz")
	return os.path.join(VARIANT_DATA[variant(k)], f"{k}.npz")


def base_id(k: str) -> str:
	"""The registry controller id of the paired WNN (its run supplies argv / plant / episodes)."""
	p = pair_of(k)
	if p is not None:
		_, _, s = pair_arm_seed(k)
		return f"{PAIRS[p]['base_arm']}_s{s}"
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


def pair_train_conditions(pair: str, ec) -> dict:
	"""CTRL-108: the paired run's training conditions AS PARSED from its own argv (recorded, never edited). The run's
	EpisodeConfig is flown verbatim, so this only reports it — and checks the parse really carries the recipe the pair
	names (a position sensor and the tracking reference for 'tr'), so a mis-resolved tag cannot train a hold MLP."""
	spread = {k: getattr(ec, k, None) for k in TRAIN_RANGE_FIELDS}
	out = dict(anchor_mass=getattr(ec, "anchor_mass", None), spread={k: v for k, v in spread.items() if v is not None} or "none",
	           pos_sensor=getattr(ec, "pos_sensor", None), track=getattr(ec, "track", None))
	if PAIRS[pair].get("pos_sensor") and out["pos_sensor"] is None:
		raise SystemExit(f"[ctrl108] {pair}: the paired run's argv parses with NO position sensor (expected {PAIRS[pair]['pos_sensor']})")
	if pair in TRACKING_PAIRS and out["track"] is None:
		raise SystemExit(f"[ctrl108] {pair}: the paired run's argv parses with NO tracking reference (--track)")
	return out
