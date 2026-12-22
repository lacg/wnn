"""CTRL-172 results tables from the crossflow run records (prereg docs/ctrl172_prereg.md §4, §5, §8).

  PYTHONPATH=src <python> -m wnn.control_bench.crossflow.table <spec.yaml> [--cells H1,X1] [--seed-set pilot|confirmatory]
      [--yaml out.yaml]

Prints, in the standard tables' layout (control_bench.tables: Report / TableBlock / render_text): the arms table of
every cell (primary H1 / X1 first, the report-only cells labelled), P1 (§5.1), the T/W subset (§5.2) with its
reading, P2 (§5.3), P3 (§5.4), the T/W strata (§6.2) and alt_steady per controller (§4). The pilot seed set labels
every table EXPLORATORY and every verdict PROVISIONAL (prereg §3.2). --yaml writes the numbers + the rendered
document (YAML only). P1, P2 and P3 are read once per WNN arm: two recipes are never pooled into one verdict.
"""
import argparse
import os

import numpy as np

from wnn.control_bench.crossflow import p1 as P1
from wnn.control_bench.crossflow import p2 as P2
from wnn.control_bench.crossflow import p3 as P3
from wnn.control_bench.crossflow import readout_tables as RT
from wnn.control_bench.crossflow import roster as R
from wnn.control_bench.crossflow.arms_table import block
from wnn.control_bench.crossflow.crazyflow_plant import TW_FLOOR
from wnn.control_bench.crossflow.record_store import RecordStore
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.text_renderer import render_text
from wnn.control_bench.tables.yaml_renderer import report_doc
from wnn.io import research_yaml as ry

PRIMARY = ("H1", "X1")


def discovered(store: RecordStore, cell: str) -> list:
	"""Controller ids with a record file in `cell` (e.g. the Mellinger rows of the XM cells)."""
	names = [os.path.basename(str(p)) for p in ry.glob(store.out, f"{cell}__*.yaml")]
	return [n.split("__")[1] for n in names if n.count("__") == 2]


def cell_controllers(spec: dict, store: RecordStore, cell: str) -> list:
	ks = list(spec["controllers"])
	return ks + [k for k in dict.fromkeys(discovered(store, cell)) if k not in ks]


def summaries(store, cell: str, ks: list, tasks: list) -> dict:
	out = {}
	for k in ks:
		out[k] = {}
		for t in tasks:
			r = store.load(cell, k, t)
			out[k][t] = None if r is None else r.summary()
	return out


def tw_strata(store, roster: dict, tasks: list) -> dict:
	"""Per task, the X1 episodes below the floor, and whether every controller's draws agree (prereg §6.2)."""
	ks = [k for by in roster.values() for seeds in by.values() for _, k in seeds]
	out = {}
	for t in tasks:
		reads = [r for r in (store.load("X1", k, t) for k in ks) if r is not None]
		if not reads:
			continue
		try:
			P1.task_masks(reads, TW_FLOOR)
			same = "yes (%d controllers)" % len(reads)
		except ValueError as e:
			same = f"NO: {e}"
		tw = np.concatenate([u.tw for u in reads[0].units])
		out[t] = {"below": int((tw < TW_FLOOR).sum()), "episodes": int(tw.size), "min_tw": float(tw.min()),
			"units_with_any": sum(1 for u in reads[0].units if (u.tw < TW_FLOOR).any()), "units": len(reads[0].units),
			"identical": same}
	return out


def alt_read(sums: dict, roster: dict, tasks: list) -> dict:
	"""arm -> task -> {H1, X1}: alt_steady (m), the arm's mean over its flown seeds."""
	out = {}
	for by in roster.values():
		for arm, seeds in by.items():
			out[arm] = {}
			for t in tasks:
				out[arm][t] = {}
				for c in PRIMARY:
					v = [sums[c][k][t]["alt_steady"] for _, k in seeds if sums[c][k][t] and sums[c][k][t]["alt_steady"] is not None]
					out[arm][t][c] = float(np.mean(v)) if v else None
	return out


def tags(seed_set: str) -> tuple:
	"""(table tag, verdict tag) of a seed set (prereg §3.2)."""
	return ("EXPLORATORY (pilot s1-s5)", "PROVISIONAL") if seed_set == "pilot" else ("CONFIRMATORY", "THE verdict")


def build(spec: dict, cells: list, seed_set: str) -> tuple:
	store = RecordStore(spec)
	tasks = list(spec["tasks"])
	hold = [t for t in tasks if store.kind(t) == "hold"]
	fig8 = [t for t in tasks if store.kind(t) == "fig8"]
	tag, vtag = tags(seed_set)
	rep, doc = Report("ctrl172"), {"story": spec.get("story"), "seed_set": seed_set, "label": tag, "cells": {}}
	rep.text(f"CTRL-172 cross-simulator read — {tag}; '–' = not flown yet")
	sums, ids = {}, {cell: cell_controllers(spec, store, cell) for cell in cells}
	store.preload([(cell, k, t) for cell in cells for k in ids[cell] for t in tasks])
	for cell in cells:
		ks = ids[cell]
		sums[cell] = summaries(store, cell, ks, tasks)
		role = "PRIMARY" if cell in PRIMARY else "REPORT-ONLY, never in P1-P3"
		rep.table(block(cell, role, R.arms(ks), sums[cell], hold, fig8, spec, tag))
		rep.text("")
		doc["cells"][cell] = sums[cell]
	if all(c in sums for c in PRIMARY):
		roster = R.arms(list(spec["controllers"]))
		doc["readouts"] = {arm: readouts(rep, store, {**roster, "wnn": {arm: seeds}}, tasks, (tag, vtag)) for arm, seeds in roster["wnn"].items()}
		strata(rep, doc, store, roster, sums, tasks)
	return rep, doc


def readouts(rep, store, roster: dict, tasks: list, tg: tuple) -> dict:
	"""P1-P3 of the roster's one WNN arm."""
	((arm, wnn),) = roster["wnn"].items()
	tag, vtag = tg[0], f"{tg[1]} — {R.label(arm)}"
	prim, sub = P1.read(store, wnn, tasks), P1.read(store, wnn, tasks, floor=TW_FLOOR)
	note = (f"δ = {prim['delta']:g} pp; bootstrap: {10000} unit resamples, percentile 95 %, PCG64 seed (172, seed, task, subset)",)
	rep.table(RT.p1_block(prim, tasks, f"P1 (§5.1) — {tag} — {vtag}: P1 = {prim['p1']}", note))
	rep.text("")
	rep.table(RT.p1_block(sub, tasks, f"P1 secondary (§5.2), foreign T/W ≥ {TW_FLOOR} — {tag} — {vtag}: {sub['p1']}", note))
	rep.text(f"§5.2 reading: {P1.reading(prim['p1'], sub['p1'])}")
	rep.text("")
	p2, p3 = P2.read(store, roster, tasks), P3.read(store, roster, tasks)
	rep.table(RT.p2_block(p2, f"P2 (§5.3) ranking preserved — {tag} — {R.label(arm)}"))
	rep.text("")
	for t, v in p3["tasks"].items():
		rep.table(RT.p3_block(t, v, f"P3 (§5.4) crash classes — {tag} — {R.label(arm)} — P3 = {p3['p3']}"))
		rep.text("")
	return {"p1": prim, "p1_subset": sub, "p1_reading": P1.reading(prim["p1"], sub["p1"]), "p2": p2, "p3": p3}


def strata(rep, doc, store, roster: dict, sums: dict, tasks: list) -> None:
	"""The reads that carry no verdict: T/W strata and the steady altitude error, every controller."""
	tw, alt = tw_strata(store, roster, tasks), alt_read(sums, roster, tasks)
	rep.table(RT.tw_block(tw, f"T/W strata (§6.2): X1 episodes below {TW_FLOOR} on Crazyflow's plant"))
	rep.text("")
	rep.table(RT.alt_block(alt, tasks, "alt_steady (§4): signed steady altitude error z − z_target, m"))
	doc.update({"tw": tw, "alt_steady": alt})


def main():
	ap = argparse.ArgumentParser(prog="crossflow.table")
	ap.add_argument("spec")
	ap.add_argument("--cells", default=None, help="comma list (default: every cell of the spec)")
	ap.add_argument("--seed-set", choices=("pilot", "confirmatory"), default="pilot")
	ap.add_argument("--yaml", default=None)
	o = ap.parse_args()
	spec = ry.load(o.spec)
	cells = list(spec["cells"]) if o.cells is None else o.cells.split(",")
	rep, doc = build(spec, cells, o.seed_set)
	print(render_text(rep), end="")
	if o.yaml:
		ry.dump({**doc, "report": report_doc(rep)}, o.yaml)


if __name__ == "__main__":
	main()
