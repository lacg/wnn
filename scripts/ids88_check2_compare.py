"""IDS-88 pre-TEST check 2, fresh seeds (prereg §5): on an E + in-flow G flow (7654 / 7655), the graft-only path
with strata_v1 (`scripts/ids88_graft_dry_run.py --arm G --flow <flow>`, TRAIN only) must reproduce the in-flow G's
pick (W_S, q_S, q_T) per source and its refit pool hashes, stored in that flow's own graft experiment
(experiments.extra_metrics_json.graft). PASS = same source genome + same chosen candidate on every source, and the
same refit pool hashes. Whole-table CV identity is printed as information. READ-ONLY, no VAL/TEST.

	python scripts/ids88_check2_compare.py --flow 7654
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids88_check3_compare import OUT, same_table, stored, winner  # noqa: E402

import json  # noqa: E402


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--flow", type=int, required=True, choices=[7654, 7655])
	a = ap.parse_args()
	db = stored(a.flow)
	dry = json.loads((OUT / f"check3_G_{a.flow}.json").read_text())
	fails = []
	pools_db = {n: v["hash_with_anchors"] for n, v in db["pools_all"].items()}
	pools_dry = {n: v["hash_with_anchors"] for n, v in dry["pools_all"].items()}
	print(f"refit pools in-flow {pools_db} | graft-only {pools_dry} -> {'MATCH' if pools_db == pools_dry else 'MISMATCH'}")
	if pools_db != pools_dry:
		fails.append("refit pool hashes")
	for t, e in db["sources"].items():
		d = dry["sources"].get(t)
		pick_ok = d is not None and d["genome_hash"] == e["genome_hash"] and d["chosen"] == e["chosen"]
		table_ok = d is not None and same_table(d["table"], e["table"])
		w = winner(e)
		print(f"{a.flow} {t:<12} src {e['genome_hash']} in-flow {e['label']:<16} CV F1 {w['f1'] * 100:.6f} FPR {w['fpr'] * 100:.6f} | "
			f"graft-only {d['label'] if d else '-':<16} pick {'PASS' if pick_ok else 'FAIL'}; table {'IDENTICAL' if table_ok else 'DIFFERS'}")
		if not pick_ok:
			fails.append(f"{t} pick")
	print(f"\nCHECK 2 ({a.flow}): " + ("PASS" if not fails else "FAIL " + "; ".join(fails)))
	sys.exit(0 if not fails else 1)


if __name__ == "__main__":
	main()
