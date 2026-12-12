"""Generate the Rule-7 5-table report for SP-* / SP100-* cohorts.

WHY THIS EXISTS: scripts/build_oi_vs_old_report.py auto-detects ONLY cohorts
carrying the `-FIXED-OLD-` rename marker (today: WSWEEP-T20-96b-C35-250n100b),
and scripts/build_xds_5tables.py matches ONLY the `XDS-<cohort>-<w>b-W<x>-C35-
<n>n<b>b-OI-r<seed>` name shape. Neither covers the SP-2027 paper cohorts
(SP100-* live cohort, SP-* memory-mode ablations), so those were previously
hand-assembled. This script is the tooling for them.

Cohort cell = flow-name family (everything before the trailing `-r<seed>`).
Every number comes from test_summaries.threshold_metadata at the
'final' checkpoint = HELD-OUT report partition. Never from iterations.best_f1
(that is the during-search k-fold metric = train-on-eval leak).

Usage:
  python3 scripts/build_sp_5tables.py --prefix 'SP100-%'
  python3 scripts/build_sp_5tables.py --prefix 'SP-%' --exclude 'SP100-%'
  python3 scripts/build_sp_5tables.py --prefix 'SP100-%' --leaderboard-only
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"

GENOMES = ["best_f1", "best_fpr", "best_acc", "best_ce", "best_fitness"]
MODES = ["train_cal", "fixed_05", "platt", "beta", "empirical", "empirical_cumulative", "val_cal"]
# Multi-cluster (ids_single_cluster=False, e.g. IDS-40 "-2m") flows are scored with the
# margin/argmax decode modes instead of the 7 binary threshold modes; margin_val_cal is the
# val-calibrated one (the analogue of val_cal), so it closes the table the same way.
MODES_MULTI = ["argmax", "margin_fixed0", "margin_train_cal", "margin_train_f1", "argmax_platt",
               "argmax_beta", "argmax_classnorm", "margin_classnorm", "margin_val_f1", "margin_val_cal"]


def modes_of(tm):
	return MODES_MULTI if "margin_val_cal" in tm else MODES
METRIC_TO_GENOME = {"fitness": "best_fitness", "f1_macro": "best_f1",
                    "fpr": "best_fpr", "accuracy": "best_acc", "ce": "best_ce"}
# The seed is `-r<digits>`, either last or followed by a `-rate<x>` suffix (IDS-38+ names,
# e.g. `IDS40-unswt-QUAD-2m-16bWb-r98954-rate0.25`). 22/10/2026: this anchored on `$` only,
# so every `-rate` flow became its own one-seed family. The suffix stays in the family name.
SEED_RE = re.compile(r"-r(\d+)(-rate[\d.]+)?$")


def fam_of(name):
	m = SEED_RE.search(name)
	return (name[: m.start()] + (m.group(2) or ""), int(m.group(1))) if m else (name, 0)


def fmt_pair(values):
	if not values:
		return "    —    "
	if len(values) == 1:
		return f"  {values[0]:5.2f}  "
	return f"{statistics.mean(values):>5.2f}±{statistics.stdev(values):.2f}"


def utc(ts):
	return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def stamp(dt):
	et = dt.astimezone(timezone(timedelta(hours=-4)))
	return f"{dt.strftime('%d/%m/%Y %H:%M')} UTC ({et.strftime('%d/%m/%Y %H:%M')} ET)"


def cfg_line(p):
	"""One-line experiment fingerprint from flows.config_json params."""
	mm = p.get("memory_mode") or "QUAD_WEIGHTED (worker default; param absent)"
	w = (p.get("fitness_weight_ce"), p.get("fitness_weight_acc"),
	     p.get("fitness_weight_f1"), p.get("fitness_weight_fpr"))
	return (f"dataset={p.get('ids_dataset')} split={p.get('ids_split')} "
	        f"bits={p.get('ids_n_bits')} feats={p.get('ids_feature_selection')} "
	        f"class={p.get('ids_classification')} | mem={mm} | "
	        f"caps {p.get('max_neurons')}n/{p.get('max_bits')}b | "
	        f"w(ce/acc/f1/fpr)={w[0]}/{w[1]}/{w[2]}/{w[3]} | "
	        f"kfold={p.get('ids_k_folds')}x{p.get('ids_kfold_per_gen')} gens={p.get('ga_generations')}")


def load(cur, like, exclude):
	"""Pull every completed flow in the prefix + its final held-out metrics."""
	ex = " AND f.name NOT LIKE ? " if exclude else ""
	params = (like, exclude) if exclude else (like,)

	cur.execute(f"SELECT id, name, status, started_at, completed_at, config_json "
	            f"FROM flows f WHERE f.name LIKE ? {ex}", params)
	flows = {r["id"]: dict(r) for r in cur.fetchall()}

	cur.execute(
		f"""SELECT f.id AS fid, f.name, vs.genome_type, e.phase_type, vs.threshold_metadata
		FROM test_summaries vs
		JOIN flows f ON f.id = vs.flow_id
		JOIN experiments e ON e.id = vs.experiment_id
		WHERE f.name LIKE ? {ex} AND f.status='completed' AND vs.test_point='final'""",
		params)

	data = defaultdict(lambda: defaultdict(lambda: defaultdict(
		lambda: defaultdict(lambda: {"f1": [], "fpr": [], "acc": []}))))
	pts = defaultdict(list)
	seeds = defaultdict(set)
	for r in cur.fetchall():
		fam, seed = fam_of(r["name"])
		gt = r["genome_type"]
		if gt not in GENOMES or not r["threshold_metadata"]:
			continue
		phase = phase_of(r["phase_type"])
		seeds[(fam, phase, gt)].add(seed)
		tm = json.loads(r["threshold_metadata"])  # WNN-12 phase 2
		for mode in modes_of(tm):
			md = tm.get(mode, {})
			if not isinstance(md, dict):
				continue
			f1 = md.get("f1", md.get("f1_macro"))
			if f1 is None or md.get("fpr") is None or md.get("acc") is None:
				continue
			f1, fpr, acc = f1 * 100, md["fpr"] * 100, md["acc"] * 100
			d = data[fam][phase][gt][mode]
			d["f1"].append(f1)
			d["fpr"].append(fpr)
			d["acc"].append(acc)
			pts[fam].append((f1, fpr, acc, phase, gt, mode, seed))

	arch = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: {"n": [], "b": []})))
	cur.execute(
		f"""SELECT f.name, bg.metric, e.phase_type, g.total_neurons, g.tiers_json
		FROM best_genomes bg
		JOIN genomes g ON g.id = bg.genome_id
		JOIN flows f ON f.id = bg.flow_id
		JOIN experiments e ON e.id = bg.experiment_id
		WHERE f.name LIKE ? {ex} AND f.status='completed' AND bg.threshold_mode='val_cal'""",
		params)
	for r in cur.fetchall():
		fam, _ = fam_of(r["name"])
		gt = METRIC_TO_GENOME.get(r["metric"])
		if not gt:
			continue
		phase = phase_of(r["phase_type"])
		arch[fam][phase][gt]["n"].append(r["total_neurons"])
		try:
			bpn = json.loads(r["tiers_json"]).get("bits_per_neuron", [])  # WNN-12 phase 2
			if bpn:
				arch[fam][phase][gt]["b"].append(statistics.mean(bpn))
		except Exception:
			pass
	return flows, data, pts, seeds, arch


def phase_of(phase_type):
	"""GS | GR (IDS-86 after-graft rows, never pooled into GA) | GA."""
	return {"grid_search": "GS", "graft": "GR"}.get(phase_type, "GA")


def graft_table(out, fam, gt, data, seeds, arch, modes):
	"""Grid | GA | Graft side by side (only for families that have after-graft rows)."""
	out.append(f"### {gt}  (runs: GS {len(seeds[(fam, 'GS', gt)])} | GA {len(seeds[(fam, 'GA', gt)])} | GR {len(seeds[(fam, 'GR', gt)])})")
	for label, ph in (("Grid Search", "GS"), ("GA Neurons ", "GA"), ("Graft      ", "GR")):
		out.append(f"    {label} : {arch_str(arch[fam][ph][gt]['n'], arch[fam][ph][gt]['b'])}")
	out.append("")
	out.append("    Threshold            | F1 Grid    F1 GA    F1 Graft | FPR Grid   FPR GA   FPR Graft | Acc Grid   Acc GA   Acc Graft")
	out.append("    ---------------------+------------------------------+-------------------------------+------------------------------")
	for mode in modes:
		g, a, r = (data[fam][ph][gt][mode] for ph in ("GS", "GA", "GR"))
		out.append(
			f"    {mode:<20} |{fmt_pair(g['f1'])} {fmt_pair(a['f1'])} {fmt_pair(r['f1'])} "
			f"|{fmt_pair(g['fpr']):>10} {fmt_pair(a['fpr']):>9} {fmt_pair(r['fpr']):>9} "
			f"|{fmt_pair(g['acc']):>10} {fmt_pair(a['acc']):>9} {fmt_pair(r['acc']):>9}")
	out.append("")


def arch_str(nl, bl):
	def f(v):
		if not v:
			return "—"
		s = statistics.stdev(v) if len(v) > 1 else 0
		return f"{int(round(statistics.mean(v)))}±{int(round(s))}"
	return f"{f(nl)} neurons | {f(bl)} bits"


def header_block(out, title, flows):
	done = [f for f in flows.values() if f["status"] == "completed"]
	run = [f for f in flows.values() if f["status"] == "running"]
	q = [f for f in flows.values() if f["status"] == "queued"]
	paused = [f for f in flows.values() if f["status"] == "paused"]
	durs = [(utc(f["completed_at"]) - utc(f["started_at"])).total_seconds() / 60
	        for f in done if f["started_at"] and f["completed_at"]]
	avg = statistics.mean(durs) if durs else 0
	total = len(done) + len(run) + len(q)
	latest = max((utc(f["completed_at"]) for f in done if f["completed_at"]), default=None)
	out.append(f"# {title}")
	out.append("")
	out.append(f"    Flows : {len(done)}/{total} completed | running: {len(run)} | "
	           f"queued: {len(q)} | paused (not counted in target): {len(paused)}")
	out.append(f"    Total wall (completed) : {sum(durs)/60:.1f}h  |  Avg/run: {avg:.0f}m")
	out.append(f"    Latest done : {stamp(latest) if latest else '—'}")
	remaining = len(run) + len(q)
	if latest and avg and remaining:
		out.append(f"    ETA remaining {remaining} runs : {stamp(latest + timedelta(minutes=avg*remaining))}")
	out.append("")


def best_rows(cfg_pts):
	def pick(fn, key=lambda x: x[0]):
		f = [p for p in cfg_pts if fn(p)]
		return max(f, key=key) if f else None
	return [
		("Best F1 (any FPR)", max(cfg_pts, key=lambda x: x[0]) if cfg_pts else None),
		("Best F1 (FPR<10%)", pick(lambda p: p[1] < 10)),
		("Best F1 (FPR<6%)", pick(lambda p: p[1] < 6)),
		("Best F1 (FPR<5%)", pick(lambda p: p[1] < 5)),
		("Best F1 (FPR<4%)", pick(lambda p: p[1] < 4)),
		("Best F1 (FPR<2%)", pick(lambda p: p[1] < 2)),
		("Best FPR (any F1)", min(cfg_pts, key=lambda x: x[1]) if cfg_pts else None),
		("Best FPR (F1>80%)", pick(lambda p: p[0] > 80, key=lambda x: -x[1])),
		("Best FPR (F1>90%)", pick(lambda p: p[0] > 90, key=lambda x: -x[1])),
		("Best Acc (any FPR)", max(cfg_pts, key=lambda x: x[2]) if cfg_pts else None),
	]


def fmt_best_row(label, p):
	if p is None:
		return f"    {label:<20}|       — |       — |       — | —"
	return (f"    {label:<20}| {p[0]:6.2f}% | {p[1]:6.2f}% | {p[2]:6.2f}% | "
	        f"r{p[6]} {p[3]} {p[4]:<12} {p[5]}")


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--prefix", required=True, help="SQL LIKE pattern, e.g. 'SP100-%%'")
	ap.add_argument("--exclude", default=None, help="SQL LIKE pattern to exclude")
	ap.add_argument("--title", default=None)
	ap.add_argument("--leaderboard-only", action="store_true")
	args = ap.parse_args()

	con = sqlite3.connect(DB_URI, uri=True)
	con.row_factory = sqlite3.Row
	cur = con.cursor()
	flows, data, pts, seeds, arch = load(cur, args.prefix, args.exclude)

	out = []
	header_block(out, args.title or f"Cohort {args.prefix}", flows)

	# family -> representative params (config fingerprint)
	fam_params = {}
	fam_status = defaultdict(lambda: defaultdict(int))
	for f in flows.values():
		fam, _ = fam_of(f["name"])
		fam_status[fam][f["status"]] += 1
		if fam not in fam_params:
			fam_params[fam] = json.loads(f["config_json"]).get("params", {})  # WNN-12 phase 2

	for fam in sorted(data.keys()):
		cfg_pts = pts[fam]
		st = fam_status[fam]
		n_done = st.get("completed", 0)
		n_tot = n_done + st.get("running", 0) + st.get("queued", 0)
		out.append("")
		out.append(f"## {fam}  ({n_done}/{n_tot} completed)")
		out.append("")
		out.append(f"    {cfg_line(fam_params.get(fam, {}))}")
		out.append("")
		out.append("### Best individual genomes (all phases x genome types x 7 modes)")
		out.append("")
		out.append("    Metric              |      F1 |     FPR |     Acc | Source (seed phase genome_type mode)")
		out.append("    --------------------+---------+---------+---------+--------------------------------------")
		for label, p in best_rows(cfg_pts):
			out.append(fmt_best_row(label, p))
		out.append("")
		for gt in GENOMES:
			modes = MODES_MULTI if any(m in data[fam]["GA"][gt] for m in MODES_MULTI) else MODES
			if data[fam].get("GR"):
				graft_table(out, fam, gt, data, seeds, arch, modes)
				continue
			gs_n = len(seeds[(fam, "GS", gt)])
			ga_n = len(seeds[(fam, "GA", gt)])
			out.append(f"### {gt}  (runs: GS {gs_n} | GA {ga_n})")
			out.append(f"    Grid Search : {arch_str(arch[fam]['GS'][gt]['n'], arch[fam]['GS'][gt]['b'])}")
			out.append(f"    GA Neurons  : {arch_str(arch[fam]['GA'][gt]['n'], arch[fam]['GA'][gt]['b'])}")
			out.append("")
			out.append("    Threshold            | F1 Grid    F1 GA    | FPR Grid   FPR GA   | Acc Grid   Acc GA")
			out.append("    ---------------------+---------------------+---------------------+--------------------")
			for mode in (MODES_MULTI if any(m in data[fam]["GA"][gt] for m in MODES_MULTI) else MODES):
				g = data[fam]["GS"][gt][mode]
				a = data[fam]["GA"][gt][mode]
				out.append(
					f"    {mode:<20} |{fmt_pair(g['f1'])} {fmt_pair(a['f1'])} "
					f"|{fmt_pair(g['fpr']):>10} {fmt_pair(a['fpr']):>9} "
					f"|{fmt_pair(g['acc']):>10} {fmt_pair(a['acc']):>9}")
			out.append("")

	con.close()
	return "\n".join(out)


if __name__ == "__main__":
	print(main())
