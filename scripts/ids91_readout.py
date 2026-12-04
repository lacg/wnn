#!/usr/bin/env python3
"""IDS-91 n=3 readout (prereg docs/ids91_e500_gw_graft_prereg.md §5 checks 1, 2 and §6). READ-ONLY DB.

	python scripts/ids91_readout.py checks   > logs/ids/ids91/pool_hash_check.txt
	python scripts/ids91_readout.py readout  > logs/ids/ids91/readout_n3.txt

checks : check 1 = each flow's stored full-TRAIN refit pool hashes equal the strata_v2wide pins; check 2 = the 5
         GA-winner genome hashes the graft loaded equal the E500 source's stored GA test-row hashes.
readout: §6 primary cell (TEST, graft best_f1 · margin_val_cal) for AB500 vs AB on E (the decision) and GW500 vs
         GW on E (information), the guard, the n=3 verdict, picks, all decode modes, cells and the E500 GA row.
Helpers (DB access, provenance, formatting) come from ids89_readout so the two reads cannot drift.
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids89_readout import (F3_CAP, MODES, PINS, SOURCES, connect, cv_of, fmt, graft, label, test_row,  # noqa: E402
	winner_cv)

SEEDS = (20421, 20422, 20423)
SOURCE = {20421: 7639, 20422: 7640, 20423: 7641}
AB500 = {20421: 7685, 20422: 7687, 20423: 7689}
GW500 = {20421: 7686, 20422: 7688, 20423: 7690}
AB = {20421: 7675, 20422: 7677, 20423: 7679}
GW = {20421: 7669, 20422: 7670, 20423: 7671}
PAIRS = (("AB500", AB500, "AB", AB), ("GW500", GW500, "GW", GW))
ARMS = {"AB500": AB500, "GW500": GW500, "AB": AB, "GW": GW}
GA_PHASES = ("ga_neurons", "ga_connections")


def source_hashes(db, flow: int) -> dict:
	rows = db.execute("select t.genome_type, t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id "
		"where t.flow_id=? and e.phase_type in (?,?) and t.test_point='final' order by e.id", (flow, *GA_PHASES)).fetchall()
	return {g: h for g, h in rows}


def check_pools(db) -> list:
	fails = []
	print("CHECK 1: stored full-TRAIN refit pool hashes vs pins S %s T %s" % (PINS["S"], PINS["T"]))
	for arm, flows in (("AB500", AB500), ("GW500", GW500)):
		for s in SEEDS:
			p = {n: v["hash_with_anchors"] for n, v in graft(db, flows[s])["pools_all"].items()}
			ok = p == PINS
			print("  %-5s %d r%d  S %s  T %s  %s" % (arm, flows[s], s, p.get("S"), p.get("T"), "MATCH" if ok else "MISMATCH"))
			if not ok:
				fails.append("check1 %d" % flows[s])
	return fails


def check_sources(db) -> list:
	fails = []
	print("\nCHECK 2: GA-winner hashes loaded via ids_graft_source_flow == the E500 source's stored GA test-row hashes")
	for arm, flows in (("AB500", AB500), ("GW500", GW500)):
		for s in SEEDS:
			g = graft(db, flows[s])
			stored = source_hashes(db, SOURCE[s])
			bad = [t for t in SOURCES if g["sources"][t]["genome_hash"] != stored.get(t)]
			ok = g["settings"]["source_flow"] == SOURCE[s] and not bad
			print("  %-5s %d (src %d)  %s  %s" % (arm, flows[s], g["settings"]["source_flow"],
				" ".join("%s=%s" % (t[5:], g["sources"][t]["genome_hash"]) for t in SOURCES), "MATCH" if ok else "MISMATCH " + str(bad)))
			if not ok:
				fails.append("check2 %d" % flows[s])
	return fails


def checks(db) -> int:
	print("IDS-91 pre-TEST checks 1, 2, read-only DB\n")
	fails = check_pools(db) + check_sources(db)
	print("\nCHECKS 1+2: " + ("PASS" if not fails else "FAIL " + "; ".join(fails)))
	return 1 if fails else 0


def verdict(d: dict, fprs: list) -> str:
	f1g = statistics.mean(fprs) <= 0.288 and sum(x > 0.288 for x in fprs) <= 1
	f2g = statistics.mean(d["fpr"]) <= 0.033
	f3g = all(x <= F3_CAP for x in fprs)
	allpos = all(x > 0 for x in d["f1"]) and statistics.mean(d["f1"]) > 0
	if not allpos or not f1g or not f2g:
		return "NOT ADOPT"
	if statistics.mean(d["acc"]) >= 0 and f3g:
		return "EXTEND-eligible"
	return "Luiz decides"


def pair_table(cell, arm: str, ctl: str) -> None:
	m = lambda a, s, k: cell[a][s]["tm"]["margin_val_cal"][k] * 100
	print("%s vs %s on E" % (arm, ctl))
	print("  seed     %-3s F1 / FPR / acc               %-5s F1 / FPR / acc            dF1        dFPR       dAcc      pos" % (ctl, arm))
	d = {"f1": [], "fpr": [], "acc": []}
	for s in SEEDS:
		for k in d:
			d[k].append(m(arm, s, k) - m(ctl, s, k))
		print("  r%d  %.6f / %.6f / %.6f   %.6f / %.6f / %.6f   %s  %s  %s  %s" % (s,
			m(ctl, s, "f1"), m(ctl, s, "fpr"), m(ctl, s, "acc"), m(arm, s, "f1"), m(arm, s, "fpr"), m(arm, s, "acc"),
			fmt(d["f1"][-1], 6), fmt(d["fpr"][-1], 6), fmt(d["acc"][-1], 6), "yes" if d["f1"][-1] > 0 else "no"))
	fprs = [m(arm, s, "fpr") for s in SEEDS]
	print("  mean     %-3s F1 %.4f FPR %.4f | %-5s F1 %.4f FPR %.4f | dF1 %s  dFPR %s  dAcc %s  pos %d/3" % (ctl,
		statistics.mean(m(ctl, s, "f1") for s in SEEDS), statistics.mean(m(ctl, s, "fpr") for s in SEEDS), arm,
		statistics.mean(m(arm, s, "f1") for s in SEEDS), statistics.mean(fprs), fmt(statistics.mean(d["f1"])),
		fmt(statistics.mean(d["fpr"])), fmt(statistics.mean(d["acc"])), sum(x > 0 for x in d["f1"])))
	print("  guard F1 mean FPR %.4f, seeds>0.288: %d -> %s | F2 mean dFPR %s -> %s | F3 max %.6f vs %.6f -> %s" % (
		statistics.mean(fprs), sum(x > 0.288 for x in fprs),
		"PASS" if statistics.mean(fprs) <= 0.288 and sum(x > 0.288 for x in fprs) <= 1 else "FAIL",
		fmt(statistics.mean(d["fpr"])), "PASS" if statistics.mean(d["fpr"]) <= 0.033 else "FAIL", max(fprs), F3_CAP,
		"PASS" if all(x <= F3_CAP for x in fprs) else "BREACH"))
	print("  n=3 verdict (§6%s): %s\n" % ("" if arm == "AB500" else ", information only", verdict(d, fprs)))


def picks(prov) -> None:
	print("Picks per source (W_S q_S / W_T q_T or baseline); CV F1 % of the pick; the E-host pick's CV in the E500 table")
	for s in SEEDS:
		print("  r%d" % s)
		for t in SOURCES:
			parts = []
			for arm, _, ctl, _ in PAIRS:
				a, c = prov[arm][s]["sources"][t], prov[ctl][s]["sources"][t]
				ccv = cv_of(a, c["chosen"])
				parts.append("%s %-16s CV %.4f | %s %-16s CV %.4f (here %s)" % (arm, label(a), winner_cv(a) * 100, ctl, label(c),
					winner_cv(c) * 100, "%.4f" % (ccv * 100) if ccv is not None else "n/a"))
			print("    %-12s %s" % (t, " || ".join(parts)))


def modes(cell) -> None:
	print("\nAll decode modes, best_f1 graft, TEST %: F1 / FPR / acc")
	for s in SEEDS:
		print("  r%d" % s)
		for mode in MODES:
			print("    %-17s " % mode + " | ".join("%s %.4f / %.4f / %.4f" % (a, cell[a][s]["tm"][mode]["f1"] * 100,
				cell[a][s]["tm"][mode]["fpr"] * 100, cell[a][s]["tm"][mode]["acc"] * 100) for a in ARMS))


def cells_and_source(db, cell) -> None:
	print("\nCells (logical, best_f1 graft refit) and genome hash")
	for s in SEEDS:
		print("  r%d  " % s + " | ".join("%s %.3fM %s" % (a, cell[a][s]["cells"] / 1e6, cell[a][s]["hash"]) for a in ARMS))
	print("\nE500's GA row (source GA phase, best_f1 · margin_val_cal, TEST %)")
	for s in SEEDS:
		e = test_row(db, SOURCE[s], GA_PHASES)
		tm = e["tm"]["margin_val_cal"]
		print("  r%d src %d  F1 %.4f  FPR %.4f  acc %.4f  cells %.3fM" % (s, SOURCE[s], tm["f1"] * 100, tm["fpr"] * 100,
			tm["acc"] * 100, e["cells"] / 1e6))


def readout(db) -> None:
	cell = {a: {s: test_row(db, f[s]) for s in SEEDS} for a, f in ARMS.items()}
	prov = {a: {s: graft(db, f[s]) for s in SEEDS} for a, f in ARMS.items()}
	print("IDS-91 n=3 readout: TEST, graft best_f1 · margin_val_cal (macro F1), %, full precision. All 3 seeds are tuning seeds.\n")
	for arm, _, ctl, _ in PAIRS:
		pair_table(cell, arm, ctl)
	picks(prov)
	modes(cell)
	cells_and_source(db, cell)


if __name__ == "__main__":
	db = connect()
	if sys.argv[1] == "checks":
		sys.exit(checks(db))
	readout(db)
