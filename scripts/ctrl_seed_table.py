#!/usr/bin/env python3
"""Per-seed controller comparison table from runs.log END lines (Luiz 19/11/2026) — ONE implementation for every
tick / report table: the M | Y | D box table and the B | F pair table.

TEST over the 35 CF2.1 units. stable % is FLOORED from the fails count (Luiz: 1 fail can never print 100%):
per seed floor to 0.1, means floor to 0.01. A cell is "f" (flying) when its run has a START and no END yet, "–" otherwise.

Usage:
  ctrl_seed_table.py --arm 'B=_dmD_full_s{s}$|_n10D_full_s{s}$' --arm 'F=_a59_.*_ffD_F_full_s{s}$' --seeds 1-10 --style pair
  ctrl_seed_table.py --arm 'M=...' --arm 'Y=...' --arm 'D=...' --seeds 1-10 --style box \
      --ref 'MPCOF eq-info=100.00,0.691,0.165,0.357,0'
Arm patterns are regexes on the run TAG with {s} = the seed number; the LAST matching END wins.
--style pair adds Δ columns (last arm − first arm) for err / steady / pos. --delta 'X:Y' (repeatable) instead adds one
column per pair, "ΔX−Y err/steady/pos", for any two arms (e.g. --delta 'D+F:D' --delta 'Y+F:Y'); works with either style.
Label arms by their recipe (D, D+F, Y, Y+F), never a bare "B" that means different bases in different tables.

EXPERIMENT SOURCE (Luiz 28/11 evening: ONE experiment, ONE table) — THE standard controller table:
  ctrl_seed_table.py --experiment all-in                 (= --horizon 10, THE standard since 28/11 ~22:00 EST)
  ctrl_seed_table.py --experiment all-in --horizon 50    ENDURANCE check (RAPTOR 2025, 50 s) — FINAL WINNERS ONLY
  ctrl_seed_table.py --experiment all-in --horizon 120   history (the 28/11 120 s caches; not shown by default)
  ctrl_seed_table.py --experiment all-in --pos-sensor mocap   CTRL-100: "all-in + pos sensor mocap" (retrained arms,
                                                         paired with their perfect-sensing runs; rivals re-scored)
  ctrl_seed_table.py --experiment track [--cell all|nom] [--track-T 15,5.5,3.5]   CTRL-101: the figure-8 TRACKING read
                                                         (wnn.control_bench.scoring.track caches), one table per T + literature
The standard horizon is 10 s (Molchanov 2019, Crazyflie, 10 s hover; the literature spans 5-50 s: Zhang 2022 5 s,
L1Quad 2023 5 s, RAPTOR 2025 50 s). Any other horizon prints as "all-in + <H> s".
Per-seed WNN rows then come from the all-in scores (logs/controller/ctrl83/data/<k>__all__<H>s.yaml, written by
wnn.control_bench.scoring.allin), NOT the runs.log TEST END lines; cells / min still come from runs.log. Rows: the MPCOF
eq-info reference on top, the WNN arms (default l2bnmp (base), l2bnmi, l2bnmpi, l2bnm, l2bnmr, l2bnmri; legacy l2b only with --legacy-l2b; --arm
overrides), then the rivals as single rows (est-fed MPCOF, PID, LQI) and the MLP slot. A finished run whose all-in
score is not cached yet prints "p" (run python -m wnn.control_bench.scoring.allin after-end <tag>).

TIE-BREAKER columns (Luiz 23/11): `cells M (tb)` = TRUE keys of the published winner (experiments/h743_keys.yaml, a
missing finished winner is counted once via scripts/count_true_keys.py) and `min (tb)` = START→END wall minutes from
runs.log. They help decide between arms that TIE on the main metrics; they never outvote stable/err/steady/pos/fails.
"""
import argparse
import math
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

VENV_PY = Path("/Users/lacg/wnn/wnn/bin/python")


def _bootstrap() -> None:
	"""WNN-12: the caches are YAML (wnn.io, libyaml). The tick runs this with the system python3, which has neither:
	re-run under the wnn venv, with this checkout's src first on sys.path."""
	sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
	try:
		import yaml  # noqa: F401
	except ImportError:
		os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])


_bootstrap()
from wnn.io import research_yaml as ry  # noqa: E402

# WNN_REPO_ROOT (WNN-12): point the table at a scratch copy of the repo + logs; unset = the live tree.
REPO = Path(os.environ.get("WNN_REPO_ROOT", "/Users/lacg/wnn"))
RUNS_LOG = REPO / "logs/controller/ctrl48/runs.log"
UNITS_EPS = 3500
END_RE = re.compile(r"END (\S+) rc=0 .*?stable=[\d.]+±.*?err=([\d.]+).*?steady=([\d.]+).*? pos=([\d.]+).*stable_fail=(\d+)")
# CTRL-121: a headline re-picked from a flown run's checkpoints (phased_ga --recalc-headline --save-winner) ends with
# 'RECALC-END <tag> rc=0: [recalc] PICK ... report(35 units): stable=..% err=..°  steady=..° ... pos=..m ... fails=N/3500'
# instead of a queue END line; it is the run's finished TEST read, so the tables count it as an END.
RECALC_END_RE = re.compile(r"RECALC-END (\S+) rc=0: .*?report\(\d+ units\): stable=[\d.]+%.*?err=([\d.]+).*?steady=([\d.]+)"
	r".*? pos=([\d.]+).*?fails=(\d+)/")
START_RE = re.compile(r"START (\S+) ")
TS_RE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) ")
KEYS_CACHE = REPO / "experiments/h743_keys.yaml"
METRICS = ("stable", "err", "steady", "pos", "fails")
TIEBREAK = ("cells", "min")
UNIT = {"stable": "%", "err": "°", "steady": "°", "pos": "m", "fails": f"/{UNITS_EPS}", "cells": "M (tb)", "min": "(tb)"}
# Experiment tables (Luiz 29/11): pos both ways — over ALL episodes and over the NON-FAILED ones (failed episodes
# drift metres away and inflate the all-episodes mean).
# CTRL-114: OURS (att-fail .. fails) then LITERATURE (track-fail, pos succ, tilt succ); pos_ok (29/11, conditioned on the
# 5° rule) is retired from the printed tables (still in the caches).
EXP_COLUMNS = ("att_fail", "err", "steady", "pos", "fails", "track_fail", "pos_succ", "tilt") + TIEBREAK
EXP_HEAD = {"att_fail": "OURS att-fail %", "pos": "pos m (all eps)", "track_fail": "LIT track-fail %",
	"pos_succ": "LIT pos m (succ)", "tilt": "LIT tilt ° (succ)"}
ALLIN_DATA = REPO / "logs/controller/ctrl83/data"
ENDURANCE_H = 50.0  # all-in at 50 s (RAPTOR 2025): the endurance check, FINAL WINNERS ONLY, never a normal arm
# Human-facing experiment names (Luiz 28/11): the internal cell id stays `all` (cells.py, the flying driver uses it);
# every label says "all-in", a variant "all-in + <what differs>". The default horizon is the experiment's own: 10 s
# (Luiz 28/11 ~22:00 EST; Molchanov 2019 10 s hover). 50 s = the endurance check (RAPTOR 2025), final winners only.
EXPERIMENTS = {"all-in": dict(cell="all", horizon=10.0, units=35, eps=100,
	desc="every perturbation drawn per episode: loss-only wear U(0.64,1.00) · mass ±38% · lag U(0.16,0.24) s · "
	"noise ×1.2 · inertia ±20% · latency 8–12 ms · T/W ≥ 1.44 (resampled)"),
	# CTRL-101 Phase A: the figure-8 TRACKING read (wnn.control_bench.scoring.track), one table per period T.
	"track": dict(cell="all", horizon=None, units=35, eps=100,
	desc="figure-8 2 m × 1 m, TEST reference (phase 0, +1, no rotation, 1 s ramp + 4 laps), per T; window (t_r, t_r + 4T]")}
TRACK_DATA = REPO / "logs/controller/ctrl101/data"
TRACK_RIVALS = (("mpcofA", "row A: MPCOF est-fed"), ("pid", "PID (derived-outer DIAGNOSTIC; firmware position PID = Phase B)"),
	("lqi", "LQI est-fed"))
# CTRL-140 (Luiz 08/12): no tilt° on the track read (the literature tracking metrics are succ % / RMSExy / MEDxy; the
# all-in read keeps tilt, the attitude comparison across rivals); OURS err° / steady° carry attitude on the figure-8.
# Luiz 11/12/2026 (bar frozen ~16:20 EST, CTRL-114): + OURS trk-stbl % per T = 100 − the episodes that diverged OR whose
# whole-episode mean err° > bar(T) = 5° + the perfect tracker's led-reference cost (track.py TRK_BAR_DEG), floored; ADDED
# before err °; '?' = a cache scored before it (track.py backfill). Never mixed with the hold's 5° stable %.
# Luiz 12/12/2026 (ABI 94): + MEDxyz m (mean 3-D distance, success-conditioned like MEDxy) BESIDE MEDxy; '?' = a cache
# scored before the sink carried Σe3 (never back-filled from other floats).
TRACK_COLS = ("succ %", "RMSE3 m", "RMSExy m", "MEDxy m", "MEDxyz m", "max m", "trk-stbl %", "err °", "steady °", "fails", "track-fail %")
TRK_STBL_NOTE = ("trk-stbl % = not diverged and mean err ≤ 5° + perfect-tracker cost: 5.25 / 8.63 / 17.14° at T = 15 / 5.5 / "
	"3.5 s (frozen 11/12, CTRL-114); the all-in hold stable % uses 5°")
TRACK_FAILS_I = TRACK_COLS.index("fails")
# CTRL-110 (experiment-design ruling 04/12/2026, docs/ctrl110_ppo_selection_ruling.md §3.4): ONE extra column for EVERY
# row (WNN, MLP, PPO, rivals): track-fail % = episodes that lost the track (> 1 m from the reference / hold setpoint at
# any step, the D7 rule) or whose sim diverged (controller/track_fail.rs). It sits beside stable / fails, which stay the
# house criterion (teacher-referenced attitude). "?" = a cache scored before the column existed.
TRACK_FAIL_NOTE = ("track-fail % = lost track (> 1 m from the reference, D7) or sim diverged — the same verdict for every "
	"row; pos keeps charging those episodes for EVERY arm, which is stricter than SimpleFlight's success-only error "
	"(crashed trials dropped); stable / fails = the house criterion (attitude vs the teacher's reference, heading incl.)")


def track_fail_pct(lost, episodes) -> str:
	"""CTRL-110: the column's cell ('?' when the cache predates it)."""
	return "?" if lost is None or not episodes else "%.2f" % (100.0 * lost / episodes)


# CTRL-114 (Luiz 04/12/2026, docs/ctrl114_failure_definitions_vs_literature.md §3.1, "two column blocks side by side for
# every row"): OURS (strict, house) | LITERATURE (SimpleFlight / Eschmann conventions). One caption line per block.
OURS_NOTE = ("OURS (strict): att-fail % = sim diverged OR mean attitude err > 5° vs the teacher-law reference (heading 0°) "
	"[= the old stable / fails]; err° / steady° = geodesic incl. heading (whole episode / hold window); pos m = EVERY "
	"episode, drifted ones fully charged. No paper we compare with is this strict.")
LIT_NOTE = ("LITERATURE (SimpleFlight / Eschmann 2024 conventions): track-fail % = lost the setpoint by > 1 m at any step "
	"or sim diverged (SimpleFlight's 1.0 m reset; no ground plane, so a crash trips the same rule); pos m and tilt° over "
	"the episodes that did NOT track-fail; tilt° = roll/pitch only (thrust-axis angle, heading ignored). Same rule for "
	"every row; '?' = a cache scored before the column (CTRL-114 re-score).")
# The CTRL-114 re-score writes the literature columns to a SEPARATE cache dir (allin.py ALLIN_DATA) and never touches the
# standard caches; load_experiment overlays them only where every existing column matches exactly.
LIT_DATA = Path(os.environ.get("CTRL114_LIT_DATA", "/Volumes/20260401-WDBlack-SN850X-2TB/ctrl114-rescore/data"))
LIT_FIELDS = ("track_fail", "n_succ", "tilt", "tilt_succ", "pos_succ", "err_roll", "err_pitch")
CORE_FIELDS = ("stable", "err", "steady", "pos", "fails", "episodes")


def att_fail_pct(fails, episodes, digits=2) -> float:
	"""CTRL-114: the old stable % as a FAIL rate, CEILED (the mirror of stable's floor: one fail never prints 0)."""
	f = 10 ** digits
	return math.ceil(100.0 * fails / episodes * f - 1e-9) / f


def opt(v, fmt) -> str:
	return "?" if v is None else fmt % v


def raw_of(d) -> tuple:
	"""The per-row raw tuple: (err, steady, pos, fails, pos_ok, track_fail, n_succ, tilt_succ, pos_succ)."""
	return (d["err"], d["steady"], d["pos"], d["fails"], d.get("pos_ok"), d.get("track_fail"), d.get("n_succ"),
		d.get("tilt_succ"), d.get("pos_succ"))


def pooled_succ(raws, i):
	"""A success-only mean over several seeds, weighted by each seed's n_succ (None if any seed lacks it)."""
	if not raws or any(len(r) <= i or r[i] is None or r[6] is None for r in raws):
		return None
	n = sum(r[6] for r in raws)
	return sum(r[i] * r[6] for r in raws) / n if n else None
# Context only, unpaired (real flight, different hardware / sensing — never a comparison): T = 15 / 5.5 / 3.5.
TRACK_LITERATURE = (
	("Eschmann Table III RMSE e (m): RL", "0.08 / 0.17 / 0.24"),
	("Eschmann Table III RMSE e (m): PID", "0.23 / 0.72 / 0.88"),
	("Eschmann Table III RMSE e (m): geometric", "0.06 / 0.16 / 0.36"),
	("SimpleFlight MED (m, 100 Hz)", "0.016 / 0.028 / 0.051"),
	("RAPTOR RMSE (m)", "0.12 @ T=10, 0.19 @ T=5.5"))
# l2bnmi / l2bnmr: s1-s2 (i) / s1 (r) flown on ABI 70, the rest re-flown on ABI 73 (CTRL-94; v73 is flag-off
# identical), so both tag patterns pair as one arm.
# Order (Luiz 30/11, after CTRL-99 n=10): l2bnmp = THE BASE (l2bnm + privileged allocation teacher) first, then the
# previous base l2bnmi (29/11-30/11), l2bnmpi, the base before that l2bnm, and the not-adopted l2bnmr / l2bnmri.
DEFAULT_ARMS = (("l2bnmp (base)", r"_a7[34]_.*_gt_l2bnmp_full_s{s}$"), ("l2bnmi", r"_a7[034]_.*_gt_l2bnmi_full_s{s}$"),
	("l2bnmpi", r"_a73_.*_gt_l2bnmpi_full_s{s}$"), ("l2bnm", r"_a66_.*_gt_l2bnm_full_s{s}$"),
	("l2bnmr", r"_a7[03]_.*_gt_l2bnmr_full_s{s}$"), ("l2bnmri", r"_a73_.*_gt_l2bnmri_full_s{s}$"),
	("l2bnmiz (DR)", r"_a7[34]_.*_gt_l2bnmiz_full_s{s}$"), ("l2bnmpiz (DR+priv)", r"_a73_.*_gt_l2bnmpiz_full_s{s}$"))
# CTRL-100 (docs/ctrl100_mocap_retrain_prereg.md): the MOCAP read (--pos-sensor mocap). Each candidate twice, paired by
# seed: retrained AND scored under the lab-mocap sensor (cache <k>__all+pos-mocap-<hash>__<H>s.yaml), then the same
# arm's perfect-sensing run from the standard all-in cache (<k>__all__<H>s.yaml). Rivals / row B: the mocap cache only.
POS_ARMS = (("l2bnmp mocap", r"_a75_.*_gt_l2bnmp_mocap_full_s{s}$"), ("l2bnmp perfect", r"_a7[34]_.*_gt_l2bnmp_full_s{s}$"),
	("l2bnmiz mocap", r"_a75_.*_gt_l2bnmiz_mocap_full_s{s}$"), ("l2bnmiz perfect", r"_a7[34]_.*_gt_l2bnmiz_full_s{s}$"),
	# CTRL-116 / CTRL-121: the tracking base TRPL2H5 (ABI 84) and its T=3.5-aware re-pick TRPL2H5V (ABI 85, RECALC-END),
	# both trained and scored under mocap (no perfect-sensing twin).
	("TRPL2H5 mocap", r"_a8[0-9]_.*_gt_l2bnmp_mocap_trpl2h5_full_s{s}$"),
	("TRPL2H5V mocap", r"_a8[0-9]_.*_gt_l2bnmp_mocap_trpl2h5v_full_s{s}$"))
LEGACY_ARM = ("l2b (legacy)", r"_a63_.*_L1_yld_gt_l2b_full_s{s}$")
REF_ROW = ("mpcofB", "MPCOF eq-info (ref)")
# CTRL-88 (Luiz 01/12, D1 = yes): the TUNED MPCOF row B is THE comparator wherever it was scored (all-in 10 s mocap,
# cache mpcofBt__...); the untuned row stays as a history row. Perfect-sensing tables keep the untuned row (no tuned score).
TUNED_REF_ROW = ("mpcofBt", "MPCOF eq-info TUNED (ref)")
UNTUNED_HISTORY = "MPCOF untuned (history)"
# CTRL-148 (Luiz 12/12): the classical rows re-flown with the L3 altitude integrator (pi = the law the TWTM teacher
# flies, altitude_integrator.rs; nothing tuned): caches <k>+ai-pi__... (allin.py --alt-integral pi).
# Luiz 13/12 07:00 EST: "we just need one, the new one" — wherever the pi score exists it is THE row, under the plain
# label (no '(ref)' / '+ alt-I'); the no-integral rows (TUNED, untuned history) leave the table. A read with no pi score
# yet keeps the no-integral cache under the SAME label + NO_ALTI, never silently.
ALTI = "+ai-pi"
NO_ALTI = " (no alt-I)"
TUNED_LABEL = "MPCOF eq-info TUNED"
ALTI_LEGEND = ("MPCOF / est-fed / PID / LQI rows fly the L3 altitude integral (pi: k_i = ω³/4 over the unchanged altitude PD, "
               "the TWTM teacher's --alt-integral pi law; CTRL-148, Luiz 13/12); '(no alt-I)' = a read not yet re-scored with it")


def classical(by_k, k):
	"""(cache, label suffix) of a classical row: the pi re-score when it exists, else the no-integral cache + NO_ALTI."""
	if by_k.get(k + ALTI) is not None:
		return by_k[k + ALTI], ""
	return by_k.get(k), ("" if by_k.get(k) is None else NO_ALTI)


def ref_summaries(by_k):
	"""The ONE MPCOF reference row on top: the tuned row B88 (pi when scored), else the untuned row (perfect sensing)."""
	if by_k.get(TUNED_REF_ROW[0]) is not None or by_k.get(TUNED_REF_ROW[0] + ALTI) is not None:
		d, sfx = classical(by_k, TUNED_REF_ROW[0])
		return [single_summary(TUNED_LABEL + sfx, d)]
	d, sfx = classical(by_k, REF_ROW[0])
	return [single_summary(REF_ROW[1].replace(" (ref)", "") + sfx, d)]


def rival_summaries(by_k):
	"""est-fed / PID / LQI, one row each (pi when scored, see classical)."""
	out = []
	for k, lab in RIVAL_ROWS:
		d, sfx = classical(by_k, k)
		out.append(single_summary(lab + sfx, d))
	return out
RIVAL_ROWS = (("mpcofA", "est-fed"), ("pid", "PID"), ("lqi", "LQI"))
# CTRL-84 MLP baseline (wnn.control_bench.registry.mlp_ids ARMS): controller ids mlp<arm>_s<N>, seed N paired with
# l2bnm sN; scored on all-in by scoring/allin.py score mlp<arm>_sN (summary tag None, so it never shadows a WNN row).
MLP_ARMS = (("a", "MLP (a) 2×64"), ("b", "MLP (b) 2×574 (= WNN 4 B/key size)"),
	("c", "MLP (c) 2×366 (= WNN compact size)"),
	# CTRL-97 (docs/ctrl97_mlp_fairness_prereg.md): the same heads with hidden activations capped at their in-range
	# p99.5 (TRAIN features; same weights, exact doubled net), and retrained with domain randomisation over the
	# all-in ranges (HP grid selected on VAL). Ids mlp<arm>cap_sN / mlp<arm>dr_sN (registry/mlp_ids.py).
	("acap", "MLP (a) capped"), ("bcap", "MLP (b) capped"), ("ccap", "MLP (c) capped"),
	("adr", "MLP (a) DR"), ("bdr", "MLP (b) DR"), ("cdr", "MLP (c) DR"))
# CTRL-108 (Luiz 03/12: the MLP is a classical rival in the current tables, not "later"): the MLP baseline PAIRED with a
# sensor-trained base (registry/mlp_ids.py PAIRS), DAgger-trained under that run's own argv (sensor, tracking reference +
# rows, training conditions verbatim). Ids mlp<pair><arm>_s<N>. Shown in the --pos-sensor all-in read (rivals block) and
# in the track read (replacing the 'MLP (later)' slot). (c) = equal memory to the paired TR winners' compact pef64 size.
POS_MLP_ARMS = (("trc5", "MLP (c) 2×555 (= TR compact size)"),  # CTRL-108 c5 supersedes c (2×526, s1 only) — Luiz 03/12
                # CTRL-110: the SimpleFlight rival (3×256 ELU+LN, 0.5 s preview, DAgger), same pairing — CPU-scored
                ("trsfa", "SF-MLP 3×256 (preview, DAgger)"), ("trsff28", "SF-MLP 3×256 (28 feat + preview)"),
                ("trsfr", "SF-PPO 3×256 (SimpleFlight reward, final ckpt)"))
TRACK_MLP_ARMS = (("mlptrc5", "MLP (c) 2×555 (paired TR)"),
                  ("mlptrsfa", "SF-MLP 3×256 (preview, DAgger)"), ("mlptrsff28", "SF-MLP 3×256 (28 feat + preview)"),
                  ("mlptrsfr", "SF-PPO 3×256 (SimpleFlight reward, final ckpt)"))


def floor_to(x: float, digits: int) -> float:
	f = 10 ** digits
	return math.floor(x * f + 1e-9) / f


def stable_pct(fails: int, episodes: int, digits: int) -> float:
	return floor_to(100.0 * (1 - fails / episodes), digits)


def stamp(line: str):
	m = TS_RE.match(line)
	return datetime.fromisoformat(m.group(1).replace("Z", "+00:00")) if m else None


def parse_log(lines):
	"""{tag: (err, steady, pos, fails)} for finished runs, {tag: start time} for started runs, {tag: wall minutes}."""
	ends, starts, minutes = {}, {}, {}
	for line in lines:
		m = END_RE.search(line) or RECALC_END_RE.search(line)
		if m:
			tag = m.group(1)
			ends[tag] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)))
			t0, t1 = starts.get(tag), stamp(line)
			if t0 and t1:
				minutes[tag] = (t1 - t0).total_seconds() / 60
			continue
		m = START_RE.search(line)
		if m:
			starts[m.group(1)] = stamp(line)
	return ends, starts, minutes


def count_missing(tags, cache: dict) -> None:
	"""Count TRUE keys once for finished winners not yet in the cache (count_true_keys.py appends to it)."""
	for tag in tags:
		if tag in cache:
			continue
		winners = sorted(REPO.glob(f"logs/controller/*/{tag}_winner.yaml.gz"))
		if winners:
			subprocess.run([str(VENV_PY), str(REPO / "scripts/count_true_keys.py"), "--winner", str(winners[-1])],
				cwd=REPO, env={"PYTHONPATH": str(REPO / "src/wnn"), "PATH": "/usr/bin:/bin"}, capture_output=True, timeout=900)


def load_cells(tags) -> dict:
	"""{tag: TRUE keys} for the published winners of the given finished runs."""
	read = lambda: ry.load_or(KEYS_CACHE, {})  # noqa: E731
	cache = read()
	if any(t not in cache for t in tags):
		count_missing(tags, cache)
		cache = read()
	return {t: cache[t]["true_keys"] for t in tags if t in cache}


def experiment_label(name: str, horizon: float, pos: str = None) -> str:
	e = EXPERIMENTS[name]
	lab = name if horizon == e["horizon"] else "%s + %g s" % (name, horizon)
	return lab + (" + pos sensor %s" % pos if pos else "")


def load_experiment(name: str, horizon: float, pos: str = None):
	"""({run tag: summary}, {controller id: summary}) of the cached experiment scores at this horizon. pos (CTRL-100) =
	the 'all-in + pos sensor <pos>' caches (<k>__<cell>+pos-<pos>-<hash>__<H>s.yaml, stress_cells.pos_sensor_tag)."""
	cell = EXPERIMENTS[name]["cell"]
	by_tag, by_k = {}, {}
	glob = "*__%s+pos-%s-*__%gs.yaml" % (cell, pos, horizon) if pos else "*__%s__%gs.yaml" % (cell, horizon)
	# CTRL-152 F-check (13/12): '+ref-<mode>' = a rival flown on ANOTHER reference (e.g. its own omega-2 position loop),
	# a different experiment from the standard read: never mixed in, and not a second sensor hash.
	paths = [p for p in ry.glob(ALLIN_DATA, glob) if "+ref-" not in p.name.split("__")[1]]
	hashes = {p.name.split("__")[1] for p in paths}
	if len(hashes) > 1:
		raise SystemExit("ctrl_seed_table: %d different '%s' sensor caches %s (an edited preset?) — keep one" % (len(hashes), pos, sorted(hashes)))
	for p in paths:
		d = lit_overlay(ry.load(p), LIT_DATA / p.name)
		by_k[d["controller"]] = d
		if d.get("tag"):
			by_tag[d["tag"]] = d
	return by_tag, by_k


def lit_overlay(d: dict, p: Path) -> dict:
	"""CTRL-114: merge the literature columns of the re-scored cache p into d — only when every existing column of d is
	reproduced exactly (the re-score's own identity gate, re-checked here); a mismatch is printed and ignored."""
	if not ry.exists(p) or all(d.get(k) is not None for k in ("n_succ", "tilt_succ", "pos_succ")):
		return d
	r = ry.load(p)
	bad = [k for k in CORE_FIELDS if k in d and r.get(k) != d[k]]
	if bad:
		print("!! ctrl_seed_table: %s does not reproduce %s (%s) — literature columns NOT merged" % (p, d["controller"], bad))
		return d
	return {**d, **{k: r[k] for k in LIT_FIELDS if r.get(k) is not None}}


def lookup(pattern: str, seed: int, ends: dict, starts: dict):
	"""(tag or None, state) for one arm at one seed."""
	rx = re.compile(pattern.replace("{s}", str(seed)))
	done = [t for t in ends if rx.search(t)]
	if done:
		return done[-1], "done"
	started = [t for t in starts if rx.search(t)]
	if not started:
		return None, "–"
	t = started[-1]
	void = not (RUNS_LOG.parent / f"{t}.out").exists() and any((RUNS_LOG.parent / "void").glob(f"{t}.out.*"))
	return None, "v" if void else "f"


def fmt_tb(cells, mins) -> dict:
	"""Formatted tie-breaker cells: '?' when the value is unknown."""
	return {"tb": (cells, mins), "cells": "?" if cells is None else "%.3f" % (cells / 1e6),
		"min": "?" if mins is None else "%.0f" % mins}


def seed_values(arms, seed, log):
	"""Per arm: dict of formatted metric strings + the raw row (or the state word)."""
	ends, starts, minutes, cells, exp = log
	out = []
	for _, pat in arms:
		tag, state = lookup(pat, seed, ends, starts)
		if tag is None:
			out.append({"state": state})
			continue
		if exp is not None:
			if tag not in exp:
				out.append({"state": "p", **fmt_tb(cells.get(tag), minutes.get(tag))})
				continue
			row = raw_of(exp[tag])
		else:
			row = ends[tag]
		out.append({**fmt_cell(row), **fmt_tb(cells.get(tag), minutes.get(tag))})
	return out


def fmt_cell(row) -> dict:
	"""One seed's formatted cells from its raw tuple (raw_of; a runs.log END row has only the first 4)."""
	err, steady, pos, fails = row[:4]
	at = lambda i: row[i] if len(row) > i else None  # noqa: E731
	return {"raw": row, "pos_ok": opt(at(4), "%.3f"), "track_fail": track_fail_pct(at(5), UNITS_EPS),
		"stable": "%.1f" % stable_pct(fails, UNITS_EPS, 1), "att_fail": "%.1f" % att_fail_pct(fails, UNITS_EPS, 1),
		"err": "%.2f" % err, "steady": "%.2f" % steady, "pos": "%.3f" % pos, "fails": "%d" % fails,
		"pos_succ": opt(at(8), "%.3f"), "tilt": opt(at(7), "%.2f")}


def mean_tb(cols) -> dict:
	"""Mean tie-breakers over the given finished cells; '?' if any is unknown."""
	vals = list(zip(*(c["tb"] for c in cols)))
	avg = lambda v: None if any(x is None for x in v) else statistics.mean(v)  # noqa: E731
	return fmt_tb(avg(vals[0]), avg(vals[1]))


def mean_values(per_seed):
	"""PAIRED means over the seeds where every arm WITH RESULTS finished (arms with none show '–');
	stable floored from pooled fails."""
	cols = list(zip(*per_seed.values()))
	active = [a for a, col in enumerate(cols) if any("raw" in c for c in col)]
	common = [cells for cells in per_seed.values() if all("raw" in cells[a] for a in active)]
	if not common:
		return None, 0
	n = len(common)
	out = []
	for a in range(len(cols)):
		if a not in active:
			out.append({"state": "–"})
			continue
		rows = [cells[a]["raw"] for cells in common]
		tb = mean_tb([cells[a] for cells in common])
		fails = sum(r[3] for r in rows)
		out.append({"raw": tuple(statistics.mean(r[i] for r in rows) for i in range(3)) + (fails,),
			"stable": "%.2f" % stable_pct(fails, UNITS_EPS * n, 2), "err": "%.3f" % statistics.mean(r[0] for r in rows),
			"steady": "%.3f" % statistics.mean(r[1] for r in rows), "pos": "%.3f" % statistics.mean(r[2] for r in rows),
			"fails": "%d" % fails, **tb})
	return out, n


def total_values(per_seed):
	"""UNPAIRED totals: each arm over ALL its own finished seeds (Luiz 19/11: the paired mean hid fails on seeds
	another arm has not reached yet). fails = count per arm (denominator = n_arm x 3500, n in the row label); err/steady/pos = that arm's own mean."""
	out = []
	for col in zip(*per_seed.values()):
		done = [c for c in col if "raw" in c]
		rows = [c["raw"] for c in done]
		if not rows:
			out.append({"state": "–"})
			continue
		n, fails = len(rows), sum(r[3] for r in rows)
		out.append({"stable": "%.2f" % stable_pct(fails, UNITS_EPS * n, 2), "err": "%.3f" % statistics.mean(r[0] for r in rows),
			"steady": "%.3f" % statistics.mean(r[1] for r in rows), "pos": "%.3f" % statistics.mean(r[2] for r in rows),
			"fails": "%d" % fails, "n": n, **mean_tb(done)})
	return out


def joined(cells, key):
	return "|".join(c.get(key, c.get("state", "–")) for c in cells)


def deltas(cells):
	"""Δ last − first for err / steady / pos (pair style)."""
	a, b = cells[0], cells[-1]
	if "raw" not in a or "raw" not in b:
		return ["", "", ""]
	return ["%+.3f" % (b["raw"][i] - a["raw"][i]) for i in range(3)]


def pair_deltas(cells, pairs):
	"""One "err/steady/pos" Δ cell per (x, y) arm-index pair; blank until both arms finished."""
	out = []
	for x, y in pairs:
		a, b = cells[y], cells[x]
		out.append("/".join("%+.3f" % (b["raw"][i] - a["raw"][i]) for i in range(3)) if "raw" in a and "raw" in b else "")
	return out


def extra(cells, style, pairs):
	if pairs:
		return pair_deltas(cells, pairs)
	return deltas(cells) if style == "pair" else []


COLUMNS = METRICS + TIEBREAK


def build_rows(arms, seeds, log, style, pairs=()):
	per_seed = {s: seed_values(arms, s, log) for s in seeds}
	rows = []
	for s, cells in per_seed.items():
		rows.append(["s%d" % s] + [joined(cells, k) for k in COLUMNS] + extra(cells, style, pairs))
	mean, n = mean_values(per_seed)
	if mean:
		row = ["mean (n=%d)" % n] + [joined(mean, k) for k in COLUMNS]
		rows.append(row + extra(mean, style, pairs))
	total = total_values(per_seed)
	if any("n" in t for t in total) and any("n" in t and t["n"] != n for t in total):
		nn = "/".join(str(t.get("n", 0)) for t in total)
		rows.append(["all (n=%s)" % nn] + [joined(total, k) for k in COLUMNS] + [""] * len(extra(total, style, pairs)))
	return rows


def arm_summary(cells, key):
	"""One arm's per-seed values for `key`, then its own mean (fails: total) over its finished seeds."""
	vals = "|".join(c.get(key, c.get("state", "–")) for c in cells)
	done = [c for c in cells if "raw" in c]
	if len(done) < 2 or key in TIEBREAK:
		return vals
	if key == "fails":
		return "%s  Σ%d/%d" % (vals, sum(c["raw"][3] for c in done), UNITS_EPS * len(done))
	if key == "stable":
		return "%s  μ%.2f" % (vals, stable_pct(sum(c["raw"][3] for c in done), UNITS_EPS * len(done), 2))
	if key == "track_fail":
		tf = [c["raw"][5] if len(c["raw"]) > 5 else None for c in done]
		return vals if None in tf else "%s  μ%s" % (vals, track_fail_pct(sum(tf), UNITS_EPS * len(done)))
	if key == "att_fail":
		return "%s  μ%.2f" % (vals, att_fail_pct(sum(c["raw"][3] for c in done), UNITS_EPS * len(done)))
	if key in ("pos_succ", "tilt"):
		v = pooled_succ([c["raw"] for c in done], 8 if key == "pos_succ" else 7)
		return vals if v is None else "%s  μ%.3f" % (vals, v)
	i = {"err": 0, "steady": 1, "pos": 2, "pos_ok": 4}[key]
	if any(len(c["raw"]) <= i or c["raw"][i] is None for c in done):
		return vals
	return "%s  μ%.3f" % (vals, statistics.mean(c["raw"][i] for c in done))


def mlp_cell(d):
	"""One MLP seed's all-in summary as a seed_values cell (tie-breakers n/a: no TRUE keys, no runs.log wall time)."""
	if d is None:
		return {"state": "–", "tb": (None, None), "cells": "–", "min": "–"}
	return {**fmt_cell(raw_of(d)), "tb": (None, None), "cells": "–", "min": "–"}


def mlp_rows(seeds, by_k, columns=EXP_COLUMNS):
	"""CTRL-84: one row per MLP arm in the arms layout (seeds in order, then the arm's own μ / Σ)."""
	return [[lab] + [arm_summary([mlp_cell(by_k.get("mlp%s_s%d" % (arm, s))) for s in seeds], k) for k in columns]
		for arm, lab in MLP_ARMS]


def build_rows_arms(arms, seeds, log, columns=COLUMNS):
	"""TRANSPOSED (style 'arms', Luiz 25/11: 12-arm factorial): one ROW per arm, each cell = the seeds in order
	(s1|s2|...) then that arm's own mean over its finished seeds (μ; fails = Σ)."""
	per_seed = [seed_values(arms, s, log) for s in seeds]
	return [[lab] + [arm_summary([ps[a] for ps in per_seed], k) for k in columns] for a, (lab, _) in enumerate(arms)]


def header(labels, style, pairs=()):
	h = ["arm" if style == "arms" else "seed"] + [f"{k} {UNIT[k]}" for k in COLUMNS]  # arm order printed ONCE in the legend line (Luiz 20/11: width)
	if pairs:
		h += [f"Δ{labels[x]}−{labels[y]} err/steady/pos" for x, y in pairs]
	elif style == "pair":
		h += [f"Δ{labels[-1]}−{labels[0]} err", "steady", "pos"]
	return h


def render_pair(h, rows, refs):
	allr = [h] + refs + rows
	w = [max(len(r[i]) for r in allr) for i in range(len(h))]
	fmt = lambda r: " | ".join(r[i].ljust(w[i]) for i in range(len(h))).rstrip()  # noqa: E731
	return "\n".join([fmt(h)] + [fmt(r) for r in refs] + [fmt(r) for r in rows])


def render_box(h, rows, refs, tail=()):
	allr = [h] + refs + rows + list(tail)
	w = [max(len(r[i]) for r in allr) + 2 for i in range(len(h))]
	rule = lambda l, m, r, ch="─": l + m.join(ch * x for x in w) + r  # noqa: E731
	line = lambda r: "│" + "│".join((" " + r[i]).ljust(w[i]) if i == 0 else r[i].center(w[i]) for i in range(len(h))) + "│"  # noqa: E731
	out = [rule("┌", "┬", "┐"), line(h), rule("├", "┼", "┤")]
	if refs:
		out += [line(r) for r in refs] + [rule("╞", "╪", "╡", "═")]
	foot = [r for r in rows if r[0].startswith(("mean", "all ("))]
	body = [r for r in rows if r not in foot]
	out += [line(r) for r in body]
	if foot:
		out += [rule("├", "┼", "┤")] + [line(r) for r in foot]
	if tail:
		out += [rule("├", "┼", "┤")] + [line(r) for r in tail]
	out.append(rule("└", "┴", "┘"))
	return "\n".join(out)


def parse_seeds(text: str) -> list[int]:
	out = []
	for part in text.split(","):
		lo, _, hi = part.partition("-")
		out += list(range(int(lo), int(hi or lo) + 1))
	return out


def single_row(label, d, ncols):
	"""One controller scored once on the experiment (reference / rival): plain values, fails with its denominator."""
	if d is None:
		return [label, "pending"] + ["–"] * (ncols - 2)
	return [label] + single_vals(d)[:-4] + [""] * (ncols - 1 - len(single_vals(d)[:-4]))


def single_vals(d) -> list:
	"""One single-score row (reference / rival) in SUMMARY_KEYS order: OURS block (stable % beside att-fail %, Luiz 11/12),
	LITERATURE block, then the blank size / cost block (cells, KB, params, min)."""
	return ["%.2f" % stable_pct(d["fails"], d["episodes"], 2), "%.2f" % att_fail_pct(d["fails"], d["episodes"]), "%.3f" % d["err"], "%.3f" % d["steady"], "%.3f" % d["pos"],
		"%d/%d" % (d["fails"], d["episodes"]), track_fail_pct(d.get("track_fail"), d["episodes"]),
		opt(d.get("pos_succ"), "%.3f"), opt(d.get("tilt_succ"), "%.3f"), "", "", "", ""]


def experiment_header(name, horizon, pos=None):
	e = EXPERIMENTS[name]
	role = {e["horizon"]: "THE standard", ENDURANCE_H: "ENDURANCE check, final winners only",
		120.0: "history: the 28/11 120 s caches"}.get(horizon, "variant")
	if pos:
		role += "; '<arm> mocap' rows + reference + rivals scored under the %s position sensor, '<arm> perfect' rows = the" \
			" same arm's perfect-sensing run from the standard cache, paired by seed" % pos
	return "experiment: %s, %g s (%s), %d units × %d eps = %d eps per controller (TEST, CF2.1); %s" % (
		experiment_label(name, horizon, pos), horizon, role, e["units"], e["eps"], e["units"] * e["eps"], e["desc"])


# COMPACT experiment view (Luiz 30/11: the 10-seed arms table wrapped and was unreadable). Two narrow tables:
#   1. SUMMARY  — one row per arm, each cell = the arm's mean over its finished seeds (fails = total / denominator);
#   2. PER SEED — only for the arms in the current read (--focus, default: the arms flying or with the most seeds),
#      one row per arm x metric (err, steady, pos, fails), columns = seeds. The wide table stays under --wide.
# CTRL-114: two blocks side by side (OURS | LITERATURE), then the tie-breakers; "│" columns separate the blocks.
SUMMARY_KEYS = ("stable", "att_fail", "err", "steady", "pos", "fails", "track_fail", "pos_succ", "tilt", "cells", "kb", "params", "min")
SUMMARY_HEAD = {"stable": "stable %", "att_fail": "att-fail %", "err": "err °", "steady": "steady °", "pos": "pos m", "fails": "fails",
	"track_fail": "track-fail %", "pos_succ": "pos m", "tilt": "tilt °", "cells": "cells M", "kb": "KB", "params": "params",
	"min": "min"}
SUMMARY_BLOCKS = (("OURS (strict) — every episode", "stable", "fails"), ("LITERATURE — succ eps", "track_fail", "tilt"),
	("size / cost (tie-break)", "cells", "min"))
# 12/12 (CTRL-145 ruling, Luiz): sizes side by side. WNN KB = TRUE cells x 2 bits (the QUAD cell) / 8 / 1024; MLP KB =
# params x 4 B (fp32) / 1024, params = the payload's parameter count; min = wall training minutes (WNN: runs.log
# START..END; MLP: the trainer's 'TRAIN done (N min)' / 'train <id> END rc=0 (N min)' line) — '–' where unknown.
CELL_BITS = 2
MLP_MIN_RE = re.compile(r"(?:MLP (mlp\S+) TRAIN done|train (mlp\S+) END rc=0) \((\d+) min\)")


def kb_of_cells(cells) -> float:
	return cells * CELL_BITS / 8 / 1024


def mlp_train_minutes(log_path) -> dict:
	"""{MLP controller id: wall training minutes} from the runs.log trainer lines (the last line of an id wins)."""
	out = {}
	try:
		text = Path(log_path).read_text(errors="replace")
	except OSError:
		return out
	for m in MLP_MIN_RE.finditer(text):
		out[m.group(1) or m.group(2)] = float(m.group(3))
	return out


def mlp_params(k: str):
	"""The parameter count of an MLP's deployed payload (registry mlp_ids.payload_path), None when it is not on disk."""
	from wnn.control_bench.registry import mlp_ids as M
	try:
		import numpy as np
		with np.load(M.payload_path(k), allow_pickle=False) as z:
			return int(z["params"].size)
	except (OSError, KeyError, ValueError, StopIteration):
		return None


def mlp_size_cells(ids, minutes: dict) -> list:
	"""The size / cost block of one MLP row (cells M, KB, params, min): cells n/a, the seeds' mean params / KB / minutes."""
	ps = [p for p in (mlp_params(k) for k in ids) if p is not None]
	mins = [minutes[k] for k in ids if k in minutes]
	return ["–", mean_or_dash([p * 4 / 1024 for p in ps], "%.0f"), mean_or_dash(ps, "%.0f"), mean_or_dash(mins, "%.0f")]
SEED_KEYS = (("fails", "OURS att-fails", "%d"), ("err", "OURS err °", "%.2f"), ("steady", "OURS steady °", "%.2f"),
	("pos", "OURS pos m (all)", "%.3f"), ("track_fail", "LIT track-fails", "%d"), ("pos_succ", "LIT pos m (succ)", "%.3f"),
	("tilt", "LIT tilt ° (succ)", "%.2f"))
RAW_I = {"err": 0, "steady": 1, "pos": 2, "fails": 3, "pos_ok": 4, "track_fail": 5, "tilt": 7, "pos_succ": 8}


def mean_or_dash(vals, fmt):
	vals = [v for v in vals if v is not None]
	return fmt % statistics.mean(vals) if vals else "–"


def summary_cells(cells):
	"""One arm's compact summary: n, then the mean of each metric over its finished seeds."""
	done = [c for c in cells if "raw" in c]
	fly = sum(1 for c in cells if c.get("state") == "f")
	n = "%d%s" % (len(done), "+f" if fly else "")
	if not done:
		return [n] + ["–"] * len(SUMMARY_KEYS)
	fails = sum(c["raw"][3] for c in done)
	raw = lambda i: [c["raw"][i] if len(c["raw"]) > i else None for c in done]  # noqa: E731
	tb = lambda j: [c["tb"][j] for c in done if c.get("tb") and c["tb"][j] is not None]  # noqa: E731
	tf = raw(5)
	eps = UNITS_EPS * len(done)
	return [n, "%.2f" % stable_pct(fails, eps, 2), "%.2f" % att_fail_pct(fails, eps), mean_or_dash(raw(0), "%.3f"), mean_or_dash(raw(1), "%.3f"),
		mean_or_dash(raw(2), "%.3f"), "%d/%d" % (fails, eps),
		track_fail_pct(None if None in tf else sum(tf), eps), opt(pooled_succ([c["raw"] for c in done], 8), "%.3f"),
		opt(pooled_succ([c["raw"] for c in done], 7), "%.3f"),
		mean_or_dash([x / 1e6 for x in tb(0)], "%.3f"), mean_or_dash([kb_of_cells(x) for x in tb(0)], "%.0f"), "–",
		mean_or_dash(tb(1), "%.0f")]


def single_summary(label, d):
	if d is None:
		return [label, "–", "pending"] + ["–"] * (len(SUMMARY_KEYS) - 1)
	return [label, "1"] + single_vals(d)


def focus_arms(arms, per_arm, focus):
	"""Arms in the current read: --focus labels, else the base + every arm flying or with the most finished seeds."""
	if focus:
		return [i for i, (lab, _) in enumerate(arms) if lab in focus or lab.split(" (")[0] in focus]   # full or short label
	done = [sum(1 for c in cells if "raw" in c) for cells in per_arm]
	top = max(done) if done else 0
	pick = {i for i, cells in enumerate(per_arm) if done[i] == top or any(c.get("state") == "f" for c in cells)}
	return sorted(pick | {0})


def per_seed_rows(arms, per_arm, idx, seeds):
	rows = []
	for i in idx:
		cells = per_arm[i]
		for key, lab, fmt in SEED_KEYS:
			at = lambda c: c["raw"][RAW_I[key]] if len(c["raw"]) > RAW_I[key] else None  # noqa: E731
			vals = [("?" if at(c) is None else fmt % at(c)) if "raw" in c else c.get("state", "–") for c in cells]
			done = [at(c) for c in cells if "raw" in c and at(c) is not None]
			if key in ("fails", "track_fail"):
				tot = "Σ%d" % sum(done)
			elif key in ("pos_succ", "tilt"):
				tot = opt(pooled_succ([c["raw"] for c in cells if "raw" in c], RAW_I[key]), "μ" + fmt)
			else:
				tot = mean_or_dash(done, "μ" + fmt)
			rows.append([arms[i][0] if key == SEED_KEYS[0][0] else "", lab] + vals + [tot if done else "–"])
	return rows


def with_blocks(h, rows, keys, blocks, lead=2):
	"""CTRL-114: insert a '│' column before every block but the first (keys = the data columns after `lead` label
	columns) and return (header, rows, group line) — the group line names each block above its columns."""
	starts = {keys.index(b[1]): b[0] for b in blocks}
	cut = sorted(i for i in starts if i > 0)
	ins = lambda r: [x for j, v in enumerate(r) for x in ((["│"] if j - lead in cut else []) + [v])]  # noqa: E731
	h2, rows2 = ins(h), [ins(r) for r in rows]
	w = [max(len(str(r[i])) for r in [h2] + rows2) for i in range(len(h2))]
	col = lambda k: k + lead + sum(1 for c in cut if c <= k)  # noqa: E731
	pos = [sum(w[:i]) + 2 * i for i in range(len(w))]
	group = ""
	for k, name in sorted(starts.items()):
		group = group.ljust(pos[col(k)]) + name
	return h2, rows2, group.rstrip()


def render_plain(h, rows, seps=()):
	w = [max(len(str(r[i])) for r in [h] + rows) for i in range(len(h))]
	line = lambda r: "  ".join(str(r[i]).ljust(w[i]) if i < 2 else str(r[i]).rjust(w[i]) for i in range(len(h))).rstrip()  # noqa: E731
	out = [line(h), "─" * len(line(h))]
	for k, r in enumerate(rows):
		if k in seps:
			out.append("─" * len(line(h)))
		out.append(line(r))
	return "\n".join(out)


def main_experiment_compact(a, arms, seeds, log, by_k, horizon):
	per_seed = [seed_values(arms, s, log) for s in seeds]
	per_arm = [[ps[i] for ps in per_seed] for i in range(len(arms))]
	h = ["arm", "n"] + [SUMMARY_HEAD[k] for k in SUMMARY_KEYS]
	rows = ref_summaries(by_k)
	nref = len(rows)
	rows += [[lab] + summary_cells(per_arm[i]) for i, (lab, _) in enumerate(arms)]
	rows += rival_summaries(by_k)
	# the CTRL-84/97 MLPs were trained and scored on the truth; under a position sensor the rows are the CTRL-108 MLPs
	# trained under that sensor (paired with a sensor-trained base)
	mlp_arms = POS_MLP_ARMS if a.pos_sensor else MLP_ARMS
	# CTRL-141 (Luiz 08/12): a rival MLP row with no scored cache yet is hidden (it reappears once scored)
	mins = mlp_train_minutes(a.log)
	for arm, lab in mlp_arms:
		ids = ["mlp%s_s%d" % (arm, s) for s in seeds]
		if any(by_k.get(k) is not None for k in ids):
			r = [lab] + summary_cells([mlp_cell(by_k.get(k)) for k in ids])
			scored = [k for k in ids if by_k.get(k) is not None]
			r[-4:] = mlp_size_cells(scored, mins)
			rows.append(r)
	print(experiment_header(a.experiment, horizon, a.pos_sensor))
	print("SUMMARY — mean over each arm's finished seeds (n; +f = one flying); fails = total / episodes; LITERATURE succ "
		"means pooled over the seeds' successful episodes; cells, min = tie-breakers; KB = WNN TRUE cells x 2 bits, "
		"MLP params x 4 B (fp32); params = MLP parameter count; min = wall training minutes")
	print(OURS_NOTE)
	print(LIT_NOTE)
	print(ALTI_LEGEND)
	h2, rows2, group = with_blocks(h, rows, SUMMARY_KEYS, SUMMARY_BLOCKS)
	print(group)
	print(render_plain(h2, rows2, seps=(nref, nref + len(arms))))
	idx = focus_arms(arms, per_arm, set(a.focus.split(",")) if a.focus else None)
	shown = [s for s in seeds if any("raw" in per_arm[i][seeds.index(s)] or per_arm[i][seeds.index(s)].get("state") == "f" for i in idx)]
	cols = [seeds.index(s) for s in shown]
	prow = per_seed_rows(arms, [[per_arm[i][c] for c in cols] for i in range(len(arms))], idx, shown)
	print()
	print("PER SEED — arms in the current read (--focus to change); f = flying, p = score pending, – = not flown")
	print(render_plain(["arm", "metric"] + ["s%d" % s for s in shown] + ["μ / Σ"], prow, seps=tuple(range(len(SEED_KEYS), len(prow), len(SEED_KEYS)))))


def main_experiment(a):
	default = list(POS_ARMS) if a.pos_sensor else list(DEFAULT_ARMS) + ([LEGACY_ARM] if a.legacy_l2b else [])
	arms = [tuple(x.split("=", 1)) for x in a.arm] if a.arm else default
	ends, starts, minutes = parse_log(Path(a.log).read_text(errors="replace").splitlines())
	seeds = parse_seeds(a.seeds or ("1-5" if a.pos_sensor else "1-10"))  # CTRL-99 (was 1-5, CTRL-98: l2bnmi / l2bnmp / l2bnmpi to n=5 (Luiz 29/11)
	horizon = a.horizon if a.horizon is not None else EXPERIMENTS[a.experiment]["horizon"]
	by_tag, by_k = load_experiment(a.experiment, horizon, a.pos_sensor)
	if a.pos_sensor:  # the '<arm> perfect' rows: WNN tags of the standard cache (rivals / row B stay the sensor's)
		by_tag = {**load_experiment(a.experiment, horizon)[0], **by_tag}
	shown = {lookup(p, s, ends, starts)[0] for _, p in arms for s in seeds} - {None}
	log = (ends, starts, minutes, load_cells(shown), by_tag)
	if not a.wide:
		return main_experiment_compact(a, arms, seeds, log, by_k, horizon)
	if a.pos_sensor:
		raise SystemExit("--pos-sensor: compact view only (no --wide)")
	h = ["arm"] + [EXP_HEAD[k] if k in EXP_HEAD else f"{k} {UNIT[k]}" for k in EXP_COLUMNS]
	rows = build_rows_arms(arms, seeds, log, EXP_COLUMNS)
	refs = [single_row(REF_ROW[1], by_k.get(REF_ROW[0]), len(h))]
	tail = [single_row(lab, by_k.get(k), len(h)) for k, lab in RIVAL_ROWS] + mlp_rows(seeds, by_k)
	print(experiment_header(a.experiment, horizon))
	print("seeds: " + " | ".join("s%d" % x for x in seeds) + "   (WNN cells list the seeds in this order, then the arm's own"
		" mean μ / total Σ with its denominator; fails /3500 per seed; reference and rival rows = one score each;"
		" (tb) = tie-breakers only, from runs.log: cells = TRUE keys of the published winner, min = wall minutes)")
	print(render_box(h, rows, refs, tail))
	print(OURS_NOTE)
	print(LIT_NOTE)
	print("f = flying (START logged, no END yet) · v = voided (stopped, .out moved to ctrl48/void) · p = END logged, %s score pending (python -m "
		"wnn.control_bench.scoring.allin after-end <tag>) · – = not flown" % experiment_label(a.experiment, horizon))


def _track_sfx(cell: str, pos: str = None) -> str:
	"""'<cell>' or '<cell>+pos-<pos>-<hash>' of the track.py caches (stress_cells.pos_sensor_tag); one hash only."""
	if not pos:
		return cell
	# CTRL-103: a rival re-scored with the altitude integrator carries '+ai-<mode>' after the sensor tag (same sensor);
	# CTRL-117: a rival read on the unled G5 reference carries '+att-now' (same sensor); CTRL-152: '+ref-<mode>' (a rival on
	# another reference; same sensor; its caches never match '<sfx>_fig8_' so the standard read skips them).
	hs = {p.name.split("__track_")[1].split("_fig8_")[0].split("+ai-")[0].split("+att-")[0].split("+ref-")[0]
	      for p in ry.glob(TRACK_DATA, f"*__track_{cell}+pos-{pos}-*_fig8_T*.yaml")} if TRACK_DATA.exists() else set()
	if len(hs) > 1:
		raise SystemExit("ctrl_seed_table: %d different '%s' track caches %s (an edited preset?) — keep one" % (len(hs), pos, sorted(hs)))
	return hs.pop() if hs else f"{cell}+pos-{pos}-none"


def _track_cache(k: str, sfx: str, t: float):
	"""CTRL-114 §3.2: on the figure-8 read fails == track-fail exactly (a non-crashed episode always reaches the window),
	so a pre-CTRL-110 cache displays track_fail_pct from fails — a display fallback, not a re-score."""
	p = TRACK_DATA / f"{k}__track_{sfx}_fig8_T{t:g}.yaml"
	return _track_load(p) if ry.exists(p) else None


def _track_load(p: Path) -> dict:
	"""One track cache, with the §3.2 track-fail display fallback (see _track_cache)."""
	d = ry.load(p)
	if d.get("track_fail_pct") is None and d.get("fails") is not None and d.get("episodes"):
		d["track_fail_pct"] = 100.0 * d["fails"] / d["episodes"]
	return d


def _track_cells(s, md: int = 3) -> list:
	"""md = decimals of the metre columns (3 = mm, the compact table; Luiz 03/12)."""
	if s is None:
		return ["–"] * len(TRACK_COLS)
	f = lambda v, d: "–" if v is None or v != v else f"{v:.{d}f}"   # Luiz 09/12: no "nan" — a success-conditioned mean with 0 succ eps is "–"
	tfp = s.get("track_fail_pct")
	return [f(s.get("success_pct"), 1), f(s.get("rmse3"), md), f(s.get("rmse_xy"), md), f(s.get("med_xy"), md),
	        _med3_cell(s, md), f(s.get("max3"), md), _track_trk_stable(s), f(s.get("err"), 3), f(s.get("steady"), 3),
	        f"{s.get('fails', '–')}/{s.get('episodes', '–')}", "?" if tfp is None else f(tfp, 2)]


def _med3_cell(s, md: int = 3) -> str:
	"""MEDxyz m (ABI 94): '?' = a cache without the key (scored before Σe3 existed), '–' = no successful episode."""
	if "med3" not in s:
		return "?"
	v = s["med3"]
	return "–" if v is None or v != v else f"{v:.{md}f}"


def _track_trk_stable(s) -> str:
	"""OURS trk-stbl % from the trk_fail count (floored: one fail never prints 100.00); '?' = a pre-column cache. A mean
	row's trk_fail is the per-seed mean, so this is the seeds' pooled rate."""
	af, n = s.get("trk_fail"), s.get("episodes")
	return "?" if af is None or not isinstance(n, int) else "%.2f" % stable_pct(af, n, 2)


# Luiz 03/12: compact tracking table — one row per controller, seeds inline ("s1 | s2 | s3"), short labels.
TRACK_ARM_LABEL = (("l2bnmp_mocap_tri", "TRI (TR+pole3)"), ("l2bnmp_mocap_trp", "TRP (TR+pi)"), ("l2bnmp_mocap_trna", "TR-a (no ff)"),
	("l2bnmp_mocap_tr", "TR (tracking)"), ("l2bnmp_mocap", "T0 hold (clamp 40°)"),
	# CTRL-107 lever 1 (--track-input-range): TRL = TR + the physical-range tracking ladder, TRPL = TRP + the same.
	("l2bnmp_mocap_trl", "TRL (TR+range)"), ("l2bnmp_mocap_trpl", "TRPL (TRP+range)"),
	# CTRL-107 TRL2 amendment: TRL + --track-T-dist fastmix:0.3:3.5:4.5 (lever 2, ABI 83).
	("l2bnmp_mocap_trl2", "TRL2 (TRL+Tdist)"),
	# CTRL-109 (docs/ctrl109_trl2_levers_prereg.md): TRL2R = TRL2 with --track-input-range ar=0.1:17,ev=0.01:2;
	# TRPL2 = TRL2 + --alt-integral pi. Both paired by seed with TRL2.
	("l2bnmp_mocap_trl2r", "TRL2R (TRL2+ar17)"), ("l2bnmp_mocap_trpl2", "TRPL2 (TRL2+pi)"),
	# CTRL-116 (docs/ctrl116_trpl2h5_prereg.md): TRPL2H5 = TRPL2 (the adopted base, Luiz 04/12) with --steps 5000.
	("l2bnmp_mocap_trpl2h5", "TRPL2H5 (TRPL2+5s)"),
	# CTRL-121 (docs/ctrl121_t35_select_prereg.md): TRPL2H5V = TRPL2H5 + --track-val-T 3.5,5.5 (T=3.5-aware stage-select).
	("l2bnmp_mocap_trpl2h5v", "TRPL2H5V (H5+T3.5 sel)"),
	# CTRL-127 (06/12): L1 = CTRL-128 TRPL2H5O = TRPL2H5 + --input-outer-range (ADOPTED as the tracking base, Luiz 06/12 n=3);
	# L2 = CTRL-129 TRPL2H5B10 = TRPL2H5 + --bits-per-feature 10.
	("l2bnmp_mocap_trpl2h5o", "TRPL2H5O (H5+outer)"), ("l2bnmp_mocap_trpl2h5b10", "TRPL2H5B10 (H5+b10)"),
	# CTRL-130 TRPL2H5OF = O + --track-T-dist fastmix; CTRL-131 OI = O + --obs-pos-err-xy-i; CTRL-132 OT = O + --obs-outer-twins.
	("l2bnmp_mocap_trpl2h5of", "TRPL2H5OF (O+fastmix)"), ("l2bnmp_mocap_trpl2h5oi", "TRPL2H5OI (O+xy-i)"),
	("l2bnmp_mocap_trpl2h5ot", "TRPL2H5OT (O+twins)"),
	# CTRL-135 OTB28 = OT + --grid-bits 28; CTRL-136 OTB10 = OT + --bits-per-feature 10 (Luiz 07/12 21:20).
	("l2bnmp_mocap_trpl2h5otb28", "TRPL2H5OTB28 (OT+gb28)"), ("l2bnmp_mocap_trpl2h5otb10", "TRPL2H5OTB10 (prev base)"),
	# 08/12 (Luiz): OTB10 ADOPTED (tracking base). CTRL-137 N384 = OTB10 + --grid-output-neurons 384; CTRL-138 B26 = OTB10 + --grid-bits 26.
	("l2bnmp_mocap_trpl2h5otb10n384", "OTB10N384 (b10+384n)"), ("l2bnmp_mocap_trpl2h5otb10b26", "OTB10B26 (b10+gb26)"),
	# 08/12 17:10 (Luiz): CTRL-142 N512 = OTB10 + 512 neurons; CTRL-143 N384B26 = OTB10 + 384 neurons + grid-bits 26 (C142Q).
	("l2bnmp_mocap_trpl2h5otb10n512", "OTB10N512 (b10+512n)"), ("l2bnmp_mocap_trpl2h5otb10n384b26", "OTB10N384B26 (384n+gb26)"),
	# 09/12 (Luiz): CTRL-144 arm A OTB10AZ = OTB10 + --obs-accz-twin 6.91:9.56:10.81:14.71 + vz twin reach 1.2 (C144Q).
	("l2bnmp_mocap_trpl2h5otb10az", "OTB10AZ (b10+accz twin)"),
	# 09/12 17:40 (Luiz): C144B arm B OTB10AZF = A + --obs-thrust-err; W11Q FSN arms (feature-specialised neurons, ABI 88).
	("l2bnmp_mocap_trpl2h5otb10azfc", "OTB10AZFC (B fixed cuts)"),
	("l2bnmp_mocap_trpl2h5otb10azf", "OTB10AZF (A+thrust err)"), ("l2bnmp_mocap_trpl2h5otb10fsm12", "OTB10FSM12 (FSN floor 12)"),
	("l2bnmp_mocap_trpl2h5otb10fsdf", "OTB10FSDF (FSN deepen)"), ("l2bnmp_mocap_trpl2h5otb10fs", "OTB10FS (FSN spill)"),
	# 11/12 (Luiz): CTRL-145 2a OTB10TWT = OTB10 + --train-tw-tail-mix 0:1.7:0.3:2.5; 2b OTB10TWTM = 2a + --train-mass-jitter 0.38.
	# 12/12 (CTRL-145 ruling): OTB10TWTM ADOPTED = THE base; TRPL2H5OTB10 = the previous base.
	("l2bnmp_mocap_trpl2h5otb10twtm", "OTB10TWTM (base)"), ("l2bnmp_mocap_trpl2h5otb10twt", "OTB10TWT (2a, T/W tail)"),
	# 13/12 (Luiz): CTRL-148 A1 / A2 (ABI 94) and CTRL-149 TWTMC in the standard tables.
	("l2bnmp_mocap_trpl2h5otb10twtmd", "TWTMD (CTRL-148 A1 deadband)"), ("l2bnmp_mocap_trpl2h5otb10twtmi", "TWTMI (CTRL-148 A2 xy-I)"),
	("l2bnmp_mocap_trpl2h5otb10twtmc", "TWTMC (CTRL-149 A1 inner cuts)"),
	# 13/12 (Luiz): CTRL-151 A3 TWTMH (hold wobble in stage-select, ABI 98) under its short name.
	("l2bnmp_mocap_trpl2h5otb10twtmh", "TWTMH (CTRL-151 A3 hold select)"))
# CTRL-148 (Luiz 13/12 07:00): every classical track row is the pi re-score ('+ai-pi' cache) under its plain label;
# a read without one shows the no-integral cache + NO_ALTI (see classical).
TRACK_SHORT = {"mpcofB": "B88 MPCOF tuned", "mpcofA": "A MPCOF est-fed", "pid": "PID (diag)", "lqi": "LQI est-fed"}


def _track_arm(name: str):
	"""cache controller id -> (arm label, seed) ; e.g. l2bnmp_mocap_tr_s2 -> ('TR (tracking)', 2)."""
	import re
	m = re.match(r"^(.*)_s(\d+)$", name)
	base, seed = (m.group(1), int(m.group(2))) if m else (name, 0)
	for pre, lab in TRACK_ARM_LABEL:
		if base == pre:
			return lab, seed
	return base, seed


TRACK_MEAN_KEYS = ("success_pct", "rmse3", "rmse_xy", "med_xy", "med3", "max3", "trk_fail", "err", "steady", "fails", "track_fail_pct")


def _track_mean_row(label: str, per_seed: dict, seeds: list) -> list:
	"""Luiz 03/12: the per-seed cells wrapped the terminal at n=5 — WNN rows show the MEAN over the arm's scored seeds
	(label gets 'μn=N'); fails = mean per seed (out of 3500, comparable to the single-run rival rows). nan seeds skipped."""
	have = [per_seed[s] for s in seeds if per_seed.get(s) is not None]
	if not have:
		return [label] + ["–"] * len(TRACK_COLS)
	mean = {}
	for k in TRACK_MEAN_KEYS:
		v = [d.get(k) for d in have if d.get(k) is not None and d.get(k) == d.get(k)]
		mean[k] = sum(v) / len(v) if v else None
	mean["episodes"] = have[0].get("episodes", "–")
	for k in ("track_fail_pct", "trk_fail"):
		if any(d.get(k) is None for d in have):
			mean[k] = None   # one seed cache without the column: the mean is unknown, not partial
	if any("med3" not in d for d in have):
		del mean["med3"]   # one seed cache from before Σe3: '?' (unknown), never a partial mean
	cells = _track_cells(mean)
	cells[TRACK_FAILS_I] = "–" if mean["fails"] is None else f"{mean['fails']:.0f}"
	return [f"{label} μn={len(have)}"] + cells


def _track_seed_row(label: str, per_seed: dict, seeds: list) -> list:
	"""per_seed: seed -> cache dict. Each metric cell = the seeds' values joined by ' | ' ('–' if missing)."""
	cols = [_track_cells(per_seed.get(s)) for s in seeds]
	for c in cols:   # fails as a count (episodes in the header)
		c[TRACK_FAILS_I] = c[TRACK_FAILS_I].split("/")[0]
	return [label] + [" | ".join(c[i] for c in cols) for i in range(len(TRACK_COLS))]


def _track_all_seeds(sfx: str, rivals: set) -> list:
	"""Every WNN seed with a track cache of this sfx at any T (n=5 extension, 03/12); [1, 2, 3] when none."""
	import re
	seeds = set()
	if TRACK_DATA.exists():
		for p in ry.glob(TRACK_DATA, f"*__track_{sfx}_fig8_T*.yaml"):
			k = p.name.split("__")[0]
			m = re.match(r"^.*_s(\d+)$", k)
			if k not in rivals and not _is_track_mlp(k) and m:
				seeds.add(int(m.group(1)))
	return sorted(seeds) or [1, 2, 3]


# Display order of the WNN arms (base first, then each lever after its parent); unknown arms sort last by name.
TRACK_ARM_ORDER = ("T0 hold (clamp 40°)", "TR (tracking)", "TR-a (no ff)", "TRP (TR+pi)", "TRI (TR+pole3)",
	"TRL (TR+range)", "TRPL (TRP+range)", "TRL2 (TRL+Tdist)", "TRL2R (TRL2+ar17)", "TRPL2 (TRL2+pi)", "TRPL2H5 (TRPL2+5s)",
	"TRPL2H5V (H5+T3.5 sel)", "TRPL2H5O (H5+outer)", "TRPL2H5B10 (H5+b10)", "TRPL2H5OF (O+fastmix)",
	"TRPL2H5OI (O+xy-i)", "TRPL2H5OT (O+twins)", "TRPL2H5OTB28 (OT+gb28)")
# 12/12 (CTRL-145 ruling): the base first, the previous base next, then the history above, then the rest.
TRACK_ARM_ORDER = ("OTB10TWTM (base)", "TRPL2H5OTB10 (prev base)", "OTB10TWT (2a, T/W tail)",
	"TWTMD (CTRL-148 A1 deadband)", "TWTMI (CTRL-148 A2 xy-I)", "TWTMC (CTRL-149 A1 inner cuts)",
	"TWTMH (CTRL-151 A3 hold select)") + TRACK_ARM_ORDER


def _is_track_mlp(k: str) -> bool:
	"""A CTRL-108 MLP track cache (its own row at the bottom, never a WNN arm)."""
	return any(k.startswith(pre + "_s") for pre, _ in TRACK_MLP_ARMS)


def _track_mlp_rows(a, sfx: str, t: float, seeds: list) -> list:
	"""CTRL-108: one row per paired MLP arm, the same mean / per-seed layout as a WNN arm (seeds = the WNN arms' pool)."""
	rows = []
	for pre, lab in TRACK_MLP_ARMS:
		per_seed = {s: _track_cache(f"{pre}_s{s}", sfx, t) for s in seeds}
		if all(v is None for v in per_seed.values()):
			continue   # CTRL-141 (Luiz 08/12): hidden until scored
		rows.append((_track_seed_row if a.track_seeds else _track_mean_row)(lab, per_seed, seeds))
	return rows


def _track_wnn_arms(sfx: str, t: float, rivals: set) -> tuple[dict, list]:
	"""label -> {seed: cache} for every WNN arm scored at this T, plus the labels in display order."""
	wnn = sorted(p for p in ry.glob(TRACK_DATA, f"*__track_{sfx}_fig8_T{t:g}.yaml") + ry.glob(TRACK_DATA, f"*__track_{sfx}_fig8_T{t:g}__clamp*.yaml")
	             if p.name.split("__")[0] not in rivals and not _is_track_mlp(p.name.split("__")[0])) if TRACK_DATA.exists() else []
	arms = {}
	for p in wnn:
		lab, seed = _track_arm(p.name.split("__")[0])
		arms.setdefault(lab, {})[seed] = _track_load(p)
	rank = {lab: i for i, lab in enumerate(TRACK_ARM_ORDER)}
	return arms, sorted(arms, key=lambda lab: (rank.get(lab, 99), lab))


def _track_rows(a, sfx: str, t: float, rivals: set) -> tuple[list, list]:
	"""The rows of one T (reference, WNN arms, rivals, [alt-integral] rival rows, MLP slot) and the seeds pooled."""
	arms, order = _track_wnn_arms(sfx, t, rivals)
	seeds = sorted({s for d in arms.values() for s in d}) or [1]
	one = lambda k, sx, lab: [lab] + [_track_cells(_track_cache(k, sx, t))[i] if i != TRACK_FAILS_I
	                                  else _track_cells(_track_cache(k, sx, t))[i].split("/")[0] for i in range(len(TRACK_COLS))]
	# CTRL-148 (Luiz 13/12 07:00): ONE row per classical controller, the pi re-score (the TWTM teacher's altitude law);
	# the no-integral and +pole3 variants left the standard table.
	classical_row = lambda k, lab: one(k, f"{sfx}{ALTI}", lab) if _track_cache(k, f"{sfx}{ALTI}", t) is not None \
		else one(k, sfx, lab + NO_ALTI)  # noqa: E731
	rows = [classical_row("mpcofB", TRACK_SHORT["mpcofB"])]
	rows += [(_track_seed_row if a.track_seeds else _track_mean_row)(lab, arms[lab], seeds) for lab in order]
	rows += [classical_row(k, TRACK_SHORT.get(k, lab)) for k, lab in TRACK_RIVALS]
	# CTRL-117: the rivals read on the unled G5 reference (track.py --track-att-ref now) — the err / steady a `now`
	# arm is compared against (its position columns equal the led row's: only the metric reference moves).
	rows += [one(k, f"{sfx}+att-now", f"{TRACK_SHORT.get(k, lab)} att-now") for k, lab in TRACK_RIVALS
	         if _track_cache(k, f"{sfx}+att-now", t) is not None]
	# CTRL-123: WNN arms read under the OTHER G5 yardstick (track.py --track-att-ref on a WNN: a led parent under now,
	# a now arm under led) — same flight, so only err / steady differ from the arm's own row.
	for ref in ("now", "led"):
		xarms, xorder = _track_wnn_arms(f"{sfx}+att-{ref}", t, rivals)
		rows += [(_track_seed_row if a.track_seeds else _track_mean_row)(f"{lab} att-{ref}", xarms[lab], seeds)
		         for lab in xorder]
	rows += _track_mlp_rows(a, sfx, t, seeds)
	return rows, seeds


# Luiz 03/12: ONE tracking table; each metric is ONE column holding the periods in order ("99.9 | 99.8 | 99.3" for
# T = 15 | 5.5 | 3.5), the four metrics the reads use. --track-split prints the old one-table-per-T view with all eight
# columns (err/steady/RMSE3/max included).
# CTRL-114 (two blocks): LITERATURE = track-fail % (= 100 − succ %), RMSExy / MEDxy over the successful episodes, tilt °
# (succ); OURS = err° / steady° (geodesic incl. heading vs the teacher's tracking law, every episode). succ % and the fails
# count were the same number as track-fail % (§1d); --track-split keeps every column.
# Luiz 04/12: succ % (the original column, MPCOF ~100) is back, first; track-fail % = 100 - succ % sits beside it.
TRACK_MERGED_COLS = tuple((lab, TRACK_COLS.index(col)) for lab, col in (("LIT succ %", "succ %"),
	("LIT track-fail %", "track-fail %"), ("LIT RMSExy m", "RMSExy m"), ("LIT RMSExyz m", "RMSE3 m"), ("LIT MEDxy m", "MEDxy m"),
	("LIT MEDxyz m", "MEDxyz m"),
	("OURS trk-stbl %", "trk-stbl %"), ("OURS err °", "err °"), ("OURS steady °", "steady °")))


def _track_key(label: str) -> str:
	return label.split(" μn=")[0]


def _track_join_on_label(per_t: list[list]) -> tuple[list, dict, dict]:
	"""label key -> [per-T cell list] (missing T = '–'), the display names (μn from the first T that has it), the order."""
	order, cells, names = [], {}, {}
	for i, rows in enumerate(per_t):
		for r in rows:
			k = _track_key(r[0])
			if k not in cells:
				order.append(k)
				cells[k] = [["–"] * len(TRACK_MERGED_COLS) for _ in per_t]
			if k not in names or (" μn=" in r[0] and " μn=" not in names[k]):
				names[k] = r[0]
			cells[k][i] = [r[1 + j] for _, j in TRACK_MERGED_COLS]
	return order, cells, names


def _track_merged_rows(per_t: list[list]) -> list:
	"""One row per controller; metric m's cell = its per-T values joined by ' | ', right-aligned per period."""
	order, cells, names = _track_join_on_label(per_t)
	nt = len(per_t)
	w = [[max(len(cells[k][t][m]) for k in order) for t in range(nt)] for m in range(len(TRACK_MERGED_COLS))]
	return [[names[k]] + [" | ".join(cells[k][t][m].rjust(w[m][t]) for t in range(nt)) for m in range(len(TRACK_MERGED_COLS))]
	        for k in order]


def main_track(a):
	"""CTRL-101: the MPCOF row-B reference (B88 = CTRL-88 tuned) on top, then one row per WNN arm (mean over seeds, or
	the seeds inline with --track-seeds), the rivals, the [alt-integral] rival rows, the MLP slot; then the LITERATURE
	block (context only). Default: ONE table with the periods side by side; --track-split / --track-seeds: one per T."""
	cell = a.cell or EXPERIMENTS["track"]["cell"]
	periods = [float(x) for x in (a.track_T or "15,5.5,3.5").split(",")]
	rivals = {"mpcofB"} | {k for k, _ in TRACK_RIVALS}
	sfx = _track_sfx(cell, a.pos_sensor)
	split = a.track_split or a.track_seeds
	print(f"experiment: track ({sfx}), {EXPERIMENTS['track']['desc']}; success-conditioned means, fails = lost track (D7 1.0 m) or sim diverged, "
	      "out of 3500 episodes per seed; " + ("WNN rows list seeds as " + " | ".join(f"s{s}" for s in _track_all_seeds(sfx, rivals)) if a.track_seeds
	      else "WNN rows = MEAN over the arm's scored seeds (μn=N; fails = mean per seed; --track-seeds for the per-seed view)")
	      + ("" if split else "; metres for RMSExy / RMSExyz / MEDxy / MEDxyz (RMSExyz = the 3-D RMSE, RMSE3 of --track-split; MEDxyz = "
	        "the mean 3-D distance, '?' = a cache scored before it); "
	        "--track-split for one table per T with all columns (RMSE3, max, err, steady)"))
	per_t = [_track_rows(a, sfx, t, rivals) for t in periods]
	if split:
		for t, (rows, seeds) in zip(periods, per_t):
			print(f"\nT = {t:g} s ({sfx}) — WNN seeds pooled: " + " | ".join(f"s{s}" for s in seeds))
			print(render_box(["controller", *TRACK_COLS], rows, []))
	else:
		seeds = sorted({s for _, ss in per_t for s in ss})
		print(f"\nevery cell = T " + " | ".join(f"{t:g} s" for t in periods) + f" ({sfx}) — WNN seeds pooled: " + " | ".join(f"s{s}" for s in seeds))
		merged = _track_merged_rows([r for r, _ in per_t])
		nlit = sum(1 for c, _ in TRACK_MERGED_COLS if c.startswith("LIT"))
		# CTRL-114: the two blocks as two stacked tables (one table was ~190 columns wide)
		print("LITERATURE block")
		print(render_box(["controller"] + [c[4:] for c, _ in TRACK_MERGED_COLS[:nlit]], [r[:1 + nlit] for r in merged], []))
		print("OURS (strict) block")
		print(render_box(["controller"] + [c[5:] for c, _ in TRACK_MERGED_COLS[nlit:]], [r[:1] + r[1 + nlit:] for r in merged], []))
	print(ALTI_LEGEND)
	print("succ % = the share of episodes that flew the whole figure-8 without ever drifting more than 1 m off the line "
		"(higher = better, MPCOF ~100). track-fail % = the rest, the episodes that did drift > 1 m or crashed "
		"(lower = better). They always add up to 100.")
	print("LIT (SimpleFlight / Eschmann 2024 conventions): track-fail % = lost the track (> 1 m from the reference at any "
		"step, D7) or sim diverged — on this read it equals the old fails count (a pre-CTRL-110 cache shows fails); RMSExy / "
		"MEDxy / MEDxyz over the episodes that did NOT track-fail (– = no successful episode at that T, e.g. succ 0.0 %)")
	print("OURS (strict): err° / steady° = geodesic attitude error incl. heading vs the teacher's tracking law, EVERY episode "
		"(whole episode / hold window). No paper we compare with reports this.")
	print(TRK_STBL_NOTE + "; ? = cached before the column (track.py backfill)")
	print("\nLITERATURE (real flight, different hardware / sensing — context, not a comparison; T = 15 / 5.5 / 3.5):")
	for lab, v in TRACK_LITERATURE:
		print(f"  {lab}: {v}")


# CTRL-146 (docs/ctrl146_path_tasks_prereg.md): the PATH-TASK block — an OPTIONAL block after the figure tables
# (--track-shapes), never a change to them. One table per shape read (track.py --shape caches, grouped by their own
# 'shape' key: no tag is re-derived here). Every column is a SUCCESS % (higher = better; Luiz 11/12/2026): succ % (no D7
# loss), succ @d = no D7 loss AND max 3-D error over the scored window <= d m; the waypoint mission adds mission succ @r
# (every waypoint settled within r for the dwell) and the mean time-to-settle at the primary radius.
SHAPE_THRESH = ("0.15", "0.3", "0.5", "1")


def _shape_caches(sfx: str) -> dict:
	"""shape name -> {controller id: cache} of every track.py --shape cache of this cell / sensor."""
	out = {}
	for q in (ry.glob(TRACK_DATA, f"*__track_{sfx}_*.yaml") if TRACK_DATA.exists() else []):
		if "_fig8_T" in q.name or "+att-" in q.name or ("+ai-" in q.name and f"{sfx}{ALTI}_" not in q.name):
			continue
		d = ry.load(q)
		if d.get("shape"):   # CTRL-148: a pi re-score keys as '<k>+ai-pi' (classical() prefers it)
			out.setdefault(d["shape"], {})[q.name.split("__")[0] + (ALTI if f"{sfx}{ALTI}_" in q.name else "")] = d
	return out


def _shape_cells(d: dict, mission: bool) -> list:
	f = lambda v, fmt: "–" if v is None or v != v else fmt % v  # noqa: E731
	sa = d.get("succ_at_m", {})
	cells = [f(d.get("success_pct"), "%.1f")] + [f(sa.get(t), "%.1f") for t in SHAPE_THRESH]
	cells += [f(d.get("rmse_xy"), "%.3f"), f(d.get("med_xy"), "%.3f"), _med3_cell(d), f(d.get("err"), "%.2f")]
	if mission:
		m = d.get("mission", {}).get("per_radius", {})
		cells += [f(m.get(t, {}).get("mission_success_pct"), "%.1f") for t in SHAPE_THRESH]
		ts = m.get(SHAPE_THRESH[0], {}).get("t_settle_s", [])
		ok = [x for x in ts if x == x]
		cells.append(f(sum(ok) / len(ok) if ok else None, "%.2f"))
	return cells


def _shape_mean(per_seed: list) -> dict:
	"""The arm's mean over its scored seeds (each metric over the seeds that have it)."""
	def mean(get):
		v = [x for x in (get(d) for d in per_seed) if x is not None and x == x]
		return sum(v) / len(v) if v else None
	out = {k: mean(lambda d, k=k: d.get(k)) for k in ("success_pct", "rmse_xy", "med_xy", "err")}
	if all("med3" in d for d in per_seed):   # ABI 94: one seed cache from before Σe3 -> '?'
		out["med3"] = mean(lambda d: d.get("med3"))
	out["succ_at_m"] = {t: mean(lambda d, t=t: d.get("succ_at_m", {}).get(t)) for t in SHAPE_THRESH}
	pr = {}
	for t in SHAPE_THRESH:
		ms = mean(lambda d, t=t: d.get("mission", {}).get("per_radius", {}).get(t, {}).get("mission_success_pct"))
		st = mean(lambda d, t=t: (lambda v: sum(v) / len(v) if v else None)(
			[x for x in d.get("mission", {}).get("per_radius", {}).get(t, {}).get("t_settle_s", []) if x == x]))
		pr[t] = {"mission_success_pct": ms, "t_settle_s": [st] if st is not None else []}
	out["mission"] = {"per_radius": pr}
	return out


def main_track_shapes(a):
	"""CTRL-146: the path-task block (see SHAPE_THRESH's comment)."""
	cell = a.cell or EXPERIMENTS["track"]["cell"]
	sfx = _track_sfx(cell, a.pos_sensor)
	caches = _shape_caches(sfx)
	want = [x.strip() for x in a.track_shapes.split(",") if x.strip()]
	print(f"\nPATH TASKS (CTRL-146, {sfx}) — every column a SUCCESS % (higher = better) except RMSExy / MEDxy / MEDxyz m (succ eps), "
	      "err ° (every episode) and settle s; WNN rows = MEAN over the arm's scored seeds (μn=N)")
	for shape in want:
		by_k = caches.get(shape, {})
		mission = shape.startswith("waypoints")
		h = ["controller", "succ %"] + [f"succ@{t}m %" for t in SHAPE_THRESH] + ["RMSExy m", "MEDxy m", "MEDxyz m", "err °"]
		h += [f"mission@{t}m %" for t in SHAPE_THRESH] + ["settle@0.15 s"] if mission else []
		rows = []
		if "mpcofB" in by_k or "mpcofB" + ALTI in by_k:
			d, nsfx = classical(by_k, "mpcofB")
			rows.append([TRACK_SHORT["mpcofB"] + nsfx] + _shape_cells(d, mission))
		arms = {}
		for k, d in by_k.items():
			if k.endswith(ALTI) or k in ("mpcofB",) or k in dict(TRACK_RIVALS) or _is_track_mlp(k):
				continue
			lab, _ = _track_arm(k)
			arms.setdefault(lab, []).append(d)
		rank = {lab: i for i, lab in enumerate(TRACK_ARM_ORDER)}
		for lab in sorted(arms, key=lambda x: (rank.get(x, 99), x)):
			rows.append([f"{lab} μn={len(arms[lab])}"] + _shape_cells(_shape_mean(arms[lab]), mission))
		for k, lab in TRACK_RIVALS:
			d, nsfx = classical(by_k, k)
			if d is not None:
				rows.append([TRACK_SHORT.get(k, lab) + nsfx] + _shape_cells(d, mission))
		for pre, lab in TRACK_MLP_ARMS:
			ds = [d for k, d in by_k.items() if k.startswith(pre + "_s")]
			if ds:
				rows.append([f"{lab} μn={len(ds)}"] + _shape_cells(_shape_mean(ds), mission))
		print(f"\nshape {shape}" + ("" if rows else " — not scored yet"))
		if rows:
			print(render_box(h, rows, []))
	print("succ % = no D7 loss (> 1 m off the reference) and no divergence; succ@d = succ AND the episode's max 3-D error over "
	      "the scored window <= d (the per-episode max is in the cache: ep_max3). mission@r = no D7 loss AND every waypoint "
	      "settled (within r m for the dwell, inside its slot); settle = mean time from the slot start (settled waypoints).")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", action="append", help="LABEL=regex-on-tag with {s} (required without --experiment)")
	ap.add_argument("--seeds", help="e.g. 1-10 or 1,3,5 (default 1-3 with --experiment)")
	ap.add_argument("--experiment", choices=tuple(EXPERIMENTS), help="score source: the cached experiment, not END lines")
	ap.add_argument("--horizon", type=float, help="episode seconds of the experiment (default: the experiment's own, 10 = THE standard; 50 = endurance, final winners only; 120 = the 28/11 history caches)")
	ap.add_argument("--legacy-l2b", action="store_true", help="with --experiment: add the legacy l2b arm")
	ap.add_argument("--style", choices=("box", "pair", "arms"), default="box")
	ap.add_argument("--ref", action="append", default=[], help="LABEL=stable,err,steady,pos,fails (one value, all arms)")
	ap.add_argument("--delta", action="append", default=[], help="X:Y arm labels -> a ΔX−Y err/steady/pos column")
	ap.add_argument("--log", default=str(RUNS_LOG))
	ap.add_argument("--wide", action="store_true", help="with --experiment: the old wide arms x seeds table (default: compact summary + per-seed table)")
	ap.add_argument("--pos-sensor", metavar="SPEC", help="with --experiment (CTRL-100): the 'all-in + pos sensor SPEC' read "
		"(e.g. mocap): the sensor caches for the reference + rivals + '<arm> mocap' rows, paired with the same arms' "
		"perfect-sensing rows (default seeds 1-5)")
	ap.add_argument("--focus", help="with --experiment: comma list of arm labels for the per-seed table (default: base + flying / most-seeded arms)")
	ap.add_argument("--cell", choices=("nom", "all"), help="with --experiment track: nom (literature table) | all (THE read, default)")
	ap.add_argument("--track-T", help="with --experiment track: comma list of periods (default 15,5.5,3.5)")
	ap.add_argument("--track-split", action="store_true", help="with --experiment track: one table per T with all eight columns (default: ONE table, periods side by side; Luiz 03/12)")
	ap.add_argument("--track-seeds", action="store_true", help="with --experiment track: per-seed cells (s1 | s2 | ...) instead of the mean (Luiz 03/12: mean by default)")
	ap.add_argument("--track-shapes", metavar="S1,S2,..", help="with --experiment track (CTRL-146): ADD the path-task block "
		"after the figure tables, one table per shape read (e.g. pentagram:0.5,pentagram:1,zigzag,poly,waypoints)")
	a = ap.parse_args()
	if a.experiment == "track":
		main_track(a)
		if a.track_shapes:
			main_track_shapes(a)
		return
	if a.experiment:
		return main_experiment(a)
	if not a.arm or not a.seeds:
		ap.error("--arm and --seeds are required without --experiment")
	arms = [tuple(x.split("=", 1)) for x in a.arm]
	ends, starts, minutes = parse_log(Path(a.log).read_text(errors="replace").splitlines())
	seeds = parse_seeds(a.seeds)
	shown = {lookup(p, s, ends, starts)[0] for _, p in arms for s in seeds} - {None}
	log = (ends, starts, minutes, load_cells(shown), None)
	labels = [lab for lab, _ in arms]
	pairs = [tuple(labels.index(x) for x in d.split(":")) for d in a.delta]
	h = header(labels, a.style, pairs)
	rows = build_rows_arms(arms, seeds, log) if a.style == "arms" else build_rows(arms, seeds, log, a.style, pairs)
	pad = len(h) - 6
	refs = [[lab] + v.split(",") + [""] * pad for lab, v in (r.split("=", 1) for r in a.ref)]
	order = ("seeds: " + " | ".join("s%d" % x for x in seeds) + "   (every cell lists the seeds in this order, then the arm's own mean μ / total Σ;") if a.style == "arms" else ("arms: " + " | ".join(labels) + "   (every cell lists the arms in this order;")
	print(order + " fails = count, /3500 per seed;"
		" (tb) = tie-breakers only: cells = TRUE keys of the published winner, min = wall minutes)")
	print((render_pair if a.style == "pair" else render_box)(h, rows, refs))
	print("f = flying (START logged, no END yet) · v = voided (stopped, .out moved to ctrl48/void) · – = not flown")


if __name__ == "__main__":
	main()
