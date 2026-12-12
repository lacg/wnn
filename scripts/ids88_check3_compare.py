"""IDS-88 check 3 readout (READ-ONLY, no TEST): compares each `--arm G` dry run with the in-flow IDS-86 G
graft provenance stored in the DB (experiments.extra_metrics_json.graft of 7645 / 7648 / 7651), and prints the
GW pick table next to G's.

PASS = for every source of every flow: the same source genome, the same chosen candidate, the whole candidate
table's CV metrics bit-identical (float equality), and the same refit pool hashes. The GW rows are information
(TRAIN CV of the pick = a selection number, never a result).

	python scripts/ids88_check3_compare.py
"""

import json
import sqlite3
import sys
from pathlib import Path
from wnn.io import research_yaml as ry

DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
OUT = Path("/Users/lacg/wnn/logs/ids/ids88")
PAIRS = {7591: 7645, 7592: 7648, 7593: 7651}
PINS_V2 = {"S": "f28c719bf1e21277", "T": "efd86e1d1f59903b"}


def stored(flow: int) -> dict:
	con = sqlite3.connect(DB_URI, uri=True)
	rows = con.execute("select extra_metrics_json from experiments where flow_id=? and phase_type='graft'", (flow,)).fetchall()
	if len(rows) != 1:
		raise SystemExit(f"flow {flow}: {len(rows)} graft experiments")
	return ry.loads(rows[0][0])["graft"]


def winner(entry: dict) -> dict:
	return next(r for r in entry["table"] if r["winner"])["metrics"]


def same_table(a: list, b: list) -> bool:
	key = lambda t: {r["label"]: (r["winner"], r["metrics"], r["per_fold"]) for r in t}
	return key(a) == key(b)


def compare_g(src: int, fails: list) -> dict:
	flow = PAIRS[src]
	db = stored(flow)
	dry = json.loads((OUT / f"check3_G_{src}.json").read_text())
	pools = {n: v["hash_with_anchors"] for n, v in db["pools_all"].items()}
	if pools != {n: v["hash_with_anchors"] for n, v in dry["pools_all"].items()}:
		fails.append(f"{flow}: refit pool hashes differ")
	for t, e in db["sources"].items():
		d = dry["sources"].get(t)
		ok = d is not None and d["genome_hash"] == e["genome_hash"] and d["chosen"] == e["chosen"] and same_table(d["table"], e["table"])
		w = winner(e)
		print(f"G  {flow} {t:<12} src {e['genome_hash']} pick {e['label']:<16} CV F1 {w['f1'] * 100:.6f} FPR {w['fpr'] * 100:.6f}  "
			f"dry: {d['label'] if d else '-':<16} {'IDENTICAL' if ok else 'MISMATCH'}")
		if not ok:
			fails.append(f"{flow} {t}")
	return db


def gw_rows(src: int, db: dict, fails: list) -> None:
	path = OUT / f"check3_GW_{src}.json"
	if not path.exists():
		print(f"GW {src}: not run yet")
		fails.append(f"GW {src} missing")
		return
	gw = json.loads(path.read_text())
	pools = {n: v["hash_with_anchors"] for n, v in gw["pools_all"].items()}
	if pools != PINS_V2:
		fails.append(f"GW {src}: refit pools {pools} != pins")
	for t, e in gw["sources"].items():
		w, g = winner(e), winner(db["sources"][t])
		print(f"GW {src} {t:<12} src {e['genome_hash']} pick {e['label']:<16} CV F1 {w['f1'] * 100:.3f} FPR {w['fpr'] * 100:.4f} | "
			f"G pick {db['sources'][t]['label']:<16} CV F1 {g['f1'] * 100:.3f} FPR {g['fpr'] * 100:.4f} | "
			f"dCV F1 {(w['f1'] - g['f1']) * 100:+.3f} dCV FPR {(w['fpr'] - g['fpr']) * 100:+.4f} pp")
		if e["genome_hash"] != db["sources"][t]["genome_hash"]:
			fails.append(f"GW {src} {t}: source genome differs from G's")
	print(f"GW {src} refit pools {pools} {'= pins' if pools == PINS_V2 else '!= PINS'}")


def main() -> None:
	fails: list = []
	dbs = {src: compare_g(src, fails) for src in PAIRS}
	print()
	for src in PAIRS:
		gw_rows(src, dbs[src], fails)
	print("\nCHECK 3: " + ("PASS" if not fails else "FAIL " + "; ".join(fails)))
	sys.exit(0 if not fails else 1)


if __name__ == "__main__":
	main()
