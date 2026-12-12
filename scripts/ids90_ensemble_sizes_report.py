#!/usr/bin/env python3
"""IDS-90 ensemble size table: per size m (members per subset), mean ± SD over ALL its subsets.

Reads one ensemble flow's subset rows (test_summaries genome_type 'ens_m<m>_<flows>', DB read-only).
TEST cell = margin_val_cal (macro F1 / benign FPR / acc, in %); VAL = the same decode on the VAL
partition (tuning only, never a report number); cells = logical cells (the size cost). No subset is
singled out: every subset of a size counts equally (SD = sample SD over the subsets; one subset -> '—').

  python scripts/ids90_ensemble_sizes_report.py <ensemble flow id>
"""

from __future__ import annotations

import sqlite3
import statistics
import sys
from wnn.io import research_yaml as ry

DB = "file:/Users/lacg/wnn/db/wnn.db?mode=ro"
METRICS = (("F1", "macro_f1"), ("FPR", "benign_fpr"), ("acc", "acc"))


def subset_rows(db, flow_id: int) -> list[dict]:
	rows = db.execute("select threshold_metadata, logical_cells from test_summaries where flow_id=? "
		"and test_point='final' and genome_type like 'ens\\_m%' escape '\\'", (flow_id,)).fetchall()
	out = []
	for meta_json, cells in rows:
		meta = ry.loads(meta_json)
		out.append({"m": meta["ensemble"]["size_m"], "cells": cells, "test": meta["margin_val_cal"],
			"val": meta["val_partition"]["margin_val_cal"]})
	return out


def mean_sd(values: list[float], scale: float = 100.0, digits: int = 3) -> str:
	mean = statistics.fmean(values) * scale
	sd = f"{statistics.stdev(values) * scale:.{digits}f}" if len(values) > 1 else "—"
	return f"{mean:.{digits}f}±{sd}"


def size_line(m: int, rows: list[dict]) -> str:
	test = [mean_sd([r["test"][key] for r in rows]) for _, key in METRICS]
	val = [mean_sd([r["val"][key] for r in rows]) for _, key in METRICS]
	cells = mean_sd([float(r["cells"]) for r in rows], scale=1e-6, digits=2)
	return f" {m} | {len(rows):7d} | " + " | ".join(test) + " || " + " | ".join(val) + f" | {cells}"


def main(flow_id: int) -> None:
	rows = subset_rows(sqlite3.connect(DB, uri=True), flow_id)
	if not rows:
		raise SystemExit(f"flow {flow_id}: no ensemble subset rows (genome_type 'ens_m...')")
	names = " | ".join(f"TEST {n:<11}" for n, _ in METRICS) + " || " + " | ".join(f"VAL {n:<12}" for n, _ in METRICS)
	print(f"IDS-90 ensemble flow {flow_id}: mean±SD over all subsets of each size m (TEST = margin_val_cal; "
		f"VAL = tuning only, not a result)")
	print(f" m | subsets | {names} | cells (M)")
	print("-" * (len(names) + 32))
	for m in sorted({r["m"] for r in rows}):
		print(size_line(m, [r for r in rows if r["m"] == m]))


if __name__ == "__main__":
	main(int(sys.argv[1]))
