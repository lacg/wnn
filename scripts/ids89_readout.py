#!/usr/bin/env python3
"""IDS-89 n=5 readout (prereg docs/ids89_t_graft_prereg.md §5 checks 1, 2, 5 and §6). READ-ONLY DB.

	python scripts/ids89_readout.py checks   > logs/ids/ids89/pool_hash_check.txt
	python scripts/ids89_readout.py readout  > logs/ids/ids89/readout_n5.txt

checks : check 1 = each flow's stored full-TRAIN refit pool hashes (experiments.extra_metrics_json.graft.pools_all)
         equal the GW pins; check 2 = each source's GA-winner genome hash equals its paired GW flow's; check 5
         (information, free) = A/AB CV rows for GW's coarse candidates equal GW's at float equality.
readout: §6 primary cell (TEST, graft best_f1 · margin_val_cal) at full precision, the guard, per-seed picks, all
         decode modes of the 2-cluster flows, cells, quota availability, the one_se CV movement and E's GA row.
"""
import json
import re
import sqlite3
import statistics
import sys
from pathlib import Path

from wnn.io.canonical_key import canonical_key_text

DB = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
LOGDIR = Path("/Volumes/20260401-WDBlack-SN850X-2TB/wnn/logs/2026/12")
PINS = {"S": "f28c719bf1e21277", "T": "efd86e1d1f59903b"}
SEEDS = (20421, 20422, 20423, 20424, 20425)
FRESH = (20424, 20425)
SOURCE = {20421: 7591, 20422: 7592, 20423: 7593, 20424: 7654, 20425: 7655}
GW = {20421: 7669, 20422: 7670, 20423: 7671, 20424: 7672, 20425: 7673}
A = {20421: 7674, 20422: 7676, 20423: 7678, 20424: 7680, 20425: 7682}
AB = {20421: 7675, 20422: 7677, 20423: 7679, 20424: 7681, 20425: 7683}
ARMS = {"GW": GW, "A": A, "AB": AB}
F3_CAP = 0.3241682525100072
MODES = ("argmax", "margin_fixed0", "margin_train_cal", "margin_train_f1", "argmax_platt", "argmax_beta",
	"argmax_classnorm", "margin_classnorm", "margin_val_f1", "margin_val_cal")
SOURCES = ("best_ce", "best_acc", "best_f1", "best_fitness", "best_fpr")


def connect():
	return sqlite3.connect(DB, uri=True)


def graft(db, flow: int) -> dict:
	row = db.execute("select extra_metrics_json from experiments where flow_id=? and phase_type='graft'", (flow,)).fetchone()
	return json.loads(row[0])["graft"]  # WNN-12 phase 2


def test_row(db, flow: int, phases=("graft",)) -> dict:
	row = db.execute("select t.threshold_metadata, t.logical_cells, t.genome_hash from test_summaries t join experiments e "
		"on e.id=t.experiment_id where t.flow_id=? and e.phase_type in (%s) and t.test_point='final' and t.genome_type='best_f1' "
		"order by e.id desc limit 1" % ",".join("?" * len(phases)), (flow, *phases)).fetchone()
	return {"tm": json.loads(row[0]), "cells": row[1], "hash": row[2]}  # WNN-12 phase 2


def label(src: dict) -> str:
	c = src["chosen"]
	return "baseline" if not any(c["qs"]) else src["label"]


def cand_key(row: dict) -> str:
	return canonical_key_text(row["candidate"])  # WNN-14: was json.dumps(row["candidate"], sort_keys=True)


def winner_cv(src: dict) -> float:
	return next(r["metrics"]["f1"] for r in src["table"] if r["winner"])


def cv_of(src: dict, candidate: dict) -> float | None:
	key = canonical_key_text(candidate)  # WNN-14: was json.dumps(candidate, sort_keys=True)
	return next((r["metrics"]["f1"] for r in src["table"] if cand_key(r) == key), None)


def checks(db) -> int:
	fails = []
	print("IDS-89 pre-TEST checks 1, 2 (+ 5 information), read-only DB, %s\n" % DB)
	print("CHECK 1: stored full-TRAIN refit pool hashes (graft provenance pools_all.hash_with_anchors) vs pins S %s T %s" % (PINS["S"], PINS["T"]))
	for arm in ("GW", "A", "AB"):
		for s in SEEDS:
			f = ARMS[arm][s]
			p = {n: v["hash_with_anchors"] for n, v in graft(db, f)["pools_all"].items()}
			ok = p == PINS
			print("  %-2s %d r%d  S %s  T %s  %s" % (arm, f, s, p.get("S"), p.get("T"), "MATCH" if ok else "MISMATCH"))
			if not ok and arm != "GW":
				fails.append("check1 %d" % f)
	print("\nCHECK 2: source GA-winner genome hashes loaded via ids_graft_source_flow == paired GW's")
	for arm in ("A", "AB"):
		for s in SEEDS:
			f, g = ARMS[arm][s], GW[s]
			pa, pg = graft(db, f), graft(db, g)
			src_ok = pa["settings"]["source_flow"] == pg["settings"]["source_flow"] == SOURCE[s]
			bad = [t for t in SOURCES if pa["sources"][t]["genome_hash"] != pg["sources"][t]["genome_hash"]]
			hashes = " ".join("%s=%s" % (t[5:], pa["sources"][t]["genome_hash"]) for t in SOURCES)
			ok = src_ok and not bad
			print("  %-2s %d vs GW %d (src %d)  %s  %s" % (arm, f, g, pa["settings"]["source_flow"], hashes, "MATCH" if ok else "MISMATCH " + str(bad)))
			if not ok:
				fails.append("check2 %d" % f)
	print("\nCHECK 5 (information, in-flow): CV rows of GW's candidates found in the arm's table, float-equal")
	for arm in ("A", "AB"):
		for s in SEEDS:
			pa, pg = graft(db, ARMS[arm][s]), graft(db, GW[s])
			n_eq = n_cmp = n_miss = 0
			for t in SOURCES:
				if pa["sources"][t]["genome_hash"] != pg["sources"][t]["genome_hash"]:
					continue
				rows = {cand_key(r): r for r in pa["sources"][t]["table"]}
				for r in pg["sources"][t]["table"]:
					c = r["candidate"]
					if arm == "AB" and c["qs"][1] != 0:
						continue  # AB's quota changes every q_T > 0 draw by design
					o = rows.get(cand_key(r))
					if o is None:
						n_miss += 1
						continue
					n_cmp += 1
					n_eq += o["metrics"] == r["metrics"] and o["per_fold"] == r["per_fold"]
			print("  %-2s %d r%d  %d/%d GW rows identical (%d GW rows not searched by the arm: fine-pass rows)" % (arm, ARMS[arm][s], s, n_eq, n_cmp, n_miss))
	print("\nCHECKS 1+2: " + ("PASS" if not fails else "FAIL " + "; ".join(fails)))
	return 1 if fails else 0


def quota_lines() -> dict:
	out = {}
	for p in sorted(LOGDIR.glob("0[23]/ids89-ab-*.log")):
		m = re.search(r"-r(\d{5})-src", p.name)
		for line in p.read_text().splitlines():
			if "quota bits available" in line:
				out[int(m.group(1))] = line.split("full TRAIN): ", 1)[1]
	return out


def fmt(x: float, d: int = 4) -> str:
	return ("%+." + str(d) + "f") % x


def readout(db) -> None:
	cell = {arm: {s: test_row(db, ARMS[arm][s]) for s in SEEDS} for arm in ARMS}
	prov = {arm: {s: graft(db, ARMS[arm][s]) for s in SEEDS} for arm in ARMS}
	m = lambda arm, s, k: cell[arm][s]["tm"]["margin_val_cal"][k] * 100
	print("IDS-89 n=5 readout: TEST, graft best_f1 · margin_val_cal (macro F1), %, full precision\n")
	for arm in ("A", "AB"):
		print("%s vs GW" % arm)
		print("  seed          GW F1 / FPR / acc               %-2s F1 / FPR / acc               dF1        dFPR       dAcc      pos" % arm)
		d = {"f1": [], "fpr": [], "acc": []}
		for s in SEEDS:
			for k in d:
				d[k].append(m(arm, s, k) - m("GW", s, k))
			print("  r%d %-5s  %.6f / %.6f / %.6f   %.6f / %.6f / %.6f   %s  %s  %s  %s" % (s, "fresh" if s in FRESH else "tune",
				m("GW", s, "f1"), m("GW", s, "fpr"), m("GW", s, "acc"), m(arm, s, "f1"), m(arm, s, "fpr"), m(arm, s, "acc"),
				fmt(d["f1"][-1], 6), fmt(d["fpr"][-1], 6), fmt(d["acc"][-1], 6), "yes" if d["f1"][-1] > 0 else "no"))
		fprs = [m(arm, s, "fpr") for s in SEEDS]
		npos = sum(x > 0 for x in d["f1"])
		fresh_pos = all(d["f1"][SEEDS.index(s)] > 0 for s in FRESH)
		for grp, ss in (("tuning", SEEDS[:3]), ("fresh", FRESH), ("pooled", SEEDS)):
			ix = [SEEDS.index(s) for s in ss]
			print("  %-7s mean dF1 %s  dFPR %s  dAcc %s  pos %d/%d  mean F1 %.4f FPR %.4f" % (grp,
				fmt(statistics.mean(d["f1"][i] for i in ix)), fmt(statistics.mean(d["fpr"][i] for i in ix)),
				fmt(statistics.mean(d["acc"][i] for i in ix)), sum(d["f1"][i] > 0 for i in ix), len(ix),
				statistics.mean(m(arm, SEEDS[i], "f1") for i in ix), statistics.mean(fprs[i] for i in ix)))
		f1g = statistics.mean(fprs) <= 0.288 and sum(x > 0.288 for x in fprs) <= 1
		f2g = statistics.mean(d["fpr"]) <= 0.033
		f3g = all(x <= F3_CAP for x in fprs)
		print("  guard F1 mean FPR %.4f, seeds>0.288: %d -> %s | F2 mean dFPR %s -> %s | F3 max %.6f vs %.6f -> %s" % (
			statistics.mean(fprs), sum(x > 0.288 for x in fprs), "PASS" if f1g else "FAIL", fmt(statistics.mean(d["fpr"])),
			"PASS" if f2g else "FAIL", max(fprs), F3_CAP, "PASS" if f3g else "BREACH"))
		print("  sign: %d/5 positive, both fresh positive: %s, mean dF1 > 0: %s, mean dAcc >= 0: %s\n" % (
			npos, fresh_pos, statistics.mean(d["f1"]) > 0, statistics.mean(d["acc"]) >= 0))
	print("AB - A (paired, step 1/4 information)")
	dd = [m("AB", s, "f1") - m("A", s, "f1") for s in SEEDS]
	df = [m("AB", s, "fpr") - m("A", s, "fpr") for s in SEEDS]
	print("  dF1 " + "  ".join(fmt(x, 6) for x in dd) + "  mean %s  pos %d/5 | dFPR mean %s\n" % (fmt(statistics.mean(dd)), sum(x > 0 for x in dd), fmt(statistics.mean(df))))
	print("Picks per source (W_S q_S / W_T q_T or baseline); CV F1 % of the pick; GW's pick's CV in the same arm table")
	for s in SEEDS:
		print("  r%d (%s)" % (s, "fresh" if s in FRESH else "tune"))
		for t in SOURCES:
			g = prov["GW"][s]["sources"][t]
			parts = ["GW %-16s CV %.4f" % (label(g), winner_cv(g) * 100)]
			for arm in ("A", "AB"):
				a = prov[arm][s]["sources"][t]
				gcv = cv_of(a, g["chosen"])
				parts.append("%s %-16s CV %.4f (GW pick here %s)" % (arm, label(a), winner_cv(a) * 100, "%.4f" % (gcv * 100) if gcv is not None else "n/a"))
			print("    %-12s %s" % (t, " | ".join(parts)))
	print("\nAll decode modes (2-cluster flows: margin/argmax modes; margin_val_cal = val_cal analogue), best_f1 graft, TEST %: F1 / FPR / acc")
	for s in SEEDS:
		print("  r%d (%s)" % (s, "fresh" if s in FRESH else "tune"))
		for mode in MODES:
			print("    %-17s " % mode + " | ".join("%s %.4f / %.4f / %.4f" % (arm, cell[arm][s]["tm"][mode]["f1"] * 100,
				cell[arm][s]["tm"][mode]["fpr"] * 100, cell[arm][s]["tm"][mode]["acc"] * 100) for arm in ("GW", "A", "AB")))
	print("\nMode means (tuning / fresh / pooled), F1 / FPR %")
	for mode in MODES:
		row = []
		for arm in ("GW", "A", "AB"):
			for ss in (SEEDS[:3], FRESH, SEEDS):
				row.append("%.3f/%.3f" % (statistics.mean(cell[arm][x]["tm"][mode]["f1"] * 100 for x in ss),
					statistics.mean(cell[arm][x]["tm"][mode]["fpr"] * 100 for x in ss)))
		print("  %-17s GW %s | A %s | AB %s" % (mode, " ".join(row[0:3]), " ".join(row[3:6]), " ".join(row[6:9])))
	print("\nCells (logical, best_f1 graft refit) and genome hash")
	for s in SEEDS:
		print("  r%d  " % s + " | ".join("%s %.3fM %s" % (arm, cell[arm][s]["cells"] / 1e6, cell[arm][s]["hash"]) for arm in ("GW", "A", "AB")))
	print("\nAB quota availability per group (5 folds..., full TRAIN), from the per-flow worker logs")
	for s, line in sorted(quota_lines().items()):
		print("  r%d %s" % (s, line))
	print("\nE's GA row (source GA phase, best_f1 · margin_val_cal, TEST %)")
	for s in SEEDS:
		e = test_row(db, SOURCE[s], ("ga_neurons", "ga_connections"))["tm"]["margin_val_cal"]
		print("  r%d src %d  F1 %.4f  FPR %.4f  acc %.4f" % (s, SOURCE[s], e["f1"] * 100, e["fpr"] * 100, e["acc"] * 100))


if __name__ == "__main__":
	db = connect()
	if sys.argv[1] == "checks":
		sys.exit(checks(db))
	readout(db)
