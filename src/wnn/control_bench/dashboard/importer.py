"""CTRL-124 P1: mirror the controller experiment history into the dashboard (read-only; D6).

One flow per runs.log log tag from Q94 on (Q94 .. C121Q), through POST /api/flows/import (never direct SQL): status
terminal, params.imported = true, every END metric as the run row's extra_metrics; gen-line iterations + the stage
table from the .out files for Q99 onward; the runs.log feed and the standard tables per flow; the catalog as a global
report. Idempotent (keyed on the log tag; run rows on their queue position): re-running it changes nothing unless
runs.log / the caches moved. runs.log, the registry and the caches stay the source of truth; this never writes them.

  python -m wnn.control_bench.dashboard.importer [--url https://127.0.0.1:3000] [--tags C116Q,C121Q] [--dry-run]
"""
import argparse
import json
import os
import sys

from wnn.control_bench.dashboard.catalog import build_catalog
from wnn.control_bench.dashboard.flow_payload import build_payload, load_specs
from wnn.control_bench.dashboard.run_history import parse_history
from wnn.control_bench.dashboard.sink import DEFAULT_URL, DashboardSink
from wnn.control_bench.paths import BenchPaths

FIRST_TAG = "Q94"          # D6: every log tag from Q94 on
FIRST_GENS_TAG = "Q99"     # D6: gen-line iterations from Q99 on
TICK_LIT_DATA = "/Volumes/20260401-WDBlack-SN850X-2TB/ctrl114-rescore/data2"   # = scripts/ctrl_tick_table.sh's default


def payloads(tags: set, tables: bool, paths: BenchPaths) -> list:
	history = parse_history(paths.runs_log.read_text(errors="replace").splitlines(), FIRST_TAG)
	order = list(history)
	specs = load_specs(paths)
	gens_from = order.index(FIRST_GENS_TAG) if FIRST_GENS_TAG in order else len(order)
	return [build_payload(history[t], specs.get(t), i >= gens_from, tables, paths)
		for i, t in enumerate(order) if not tags or t in tags]


def summary(p: dict) -> str:
	runs = p["experiments"]
	return "%-14s %-9s runs %2d (END rc=0 %2d)  gens %5d  reports %d" % (p["name"], p["status"], len(runs),
		sum(1 for r in runs if r["status"] == "completed"), sum(len(r["iterations"]) for r in runs),
		len(p["reports"]) + sum(len(r["reports"]) for r in runs))


def main(argv=None) -> None:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--url", default=DEFAULT_URL)
	ap.add_argument("--tags", default="", help="comma list of log tags (default: all from Q94)")
	ap.add_argument("--dry-run", action="store_true", help="build and summarise the payloads, post nothing")
	ap.add_argument("--no-tables", action="store_true", help="skip the standard tables (all-in / track) per flow")
	ap.add_argument("--dump", metavar="DIR", help="also write each payload as <DIR>/<log tag>.json")
	a = ap.parse_args(argv)
	# the literature columns of the hold all-in come from the CTRL-114 re-score overlay the tick reads (ctrl_tick_table.sh)
	os.environ.setdefault("CTRL114_LIT_DATA", TICK_LIT_DATA)
	paths = BenchPaths.from_env()
	todo = payloads({t for t in a.tags.split(",") if t}, not a.no_tables, paths)
	sink = None if a.dry_run else DashboardSink.connect(a.url)
	for p in todo:
		if a.dump:
			with open("%s/%s.json" % (a.dump, p["config"]["params"]["log_tag"]), "w") as f:
				json.dump(p, f, ensure_ascii=False, indent=1)
		print(summary(p) + ("" if sink is None else "  -> %s" % json.dumps(sink.import_flow(p))), flush=True)
	if sink is not None and not a.tags:
		r = sink.global_report("catalog", build_catalog(paths))
		print("catalog -> report %s" % r.get("id"))


if __name__ == "__main__":
	main(sys.argv[1:])
