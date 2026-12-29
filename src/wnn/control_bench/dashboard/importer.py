"""CTRL-124 P1: mirror the controller experiment history into the dashboard (read-only; D6).

One flow per runs.log log tag from Q94 on (Q94 .. C121Q), through POST /api/flows/import (never direct SQL): status
terminal, params.imported = true, every END metric as the run row's extra_metrics; gen-line iterations + the stage
table from the .out files for Q99 onward; the runs.log feed and the standard tables per flow; the catalog as a global
report. Idempotent (keyed on the log tag; run rows on their queue position): re-running it changes nothing unless
runs.log / the caches moved. runs.log, the registry and the caches stay the source of truth; this never writes them.

C172P (the CTRL-172 Crazyflow pilot) has no runs.log lines: its flow comes from crossflow_payload (progress + the rendered readout).
--live = the refresh of the hourly tick (scripts/dashboard_ctrl_refresh.sh): the runs.log tags with a line in the last
LIVE_HOURS, a teacher-free TEST read written in them, or a run still flying, plus C172P; no catalog.

  python -m wnn.control_bench.dashboard.importer [--url https://127.0.0.1:3000] [--tags C116Q,C121Q | --live] [--dry-run]
"""
import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

from wnn.control_bench.dashboard import crossflow_payload
from wnn.control_bench.dashboard.catalog import build_catalog
from wnn.control_bench.dashboard.flow_payload import build_payload, load_specs, run_status, story_of
from wnn.control_bench.dashboard.planned import build_planned
from wnn.control_bench.dashboard.out_tail import TS_FMT
from wnn.control_bench.dashboard.run_history import TagHistory, parse_history
from wnn.control_bench.dashboard.sink import DEFAULT_URL, DashboardSink
from wnn.control_bench.dashboard.teacher_free_reads import TeacherFreeReads, newest_read
from wnn.control_bench.paths import BenchPaths, live_root
from wnn.io import research_yaml as ry

FIRST_TAG = "Q94"          # D6: every log tag from Q94 on
FIRST_GENS_TAG = "Q99"     # D6: gen-line iterations from Q99 on
TICK_LIT_DATA = "/Volumes/20260401-WDBlack-SN850X-2TB/ctrl114-rescore/data2"   # = scripts/ctrl_tick_table.sh's default
LIVE_HOURS = 24            # --live: a tag whose newest runs.log line is younger; an unchanged re-import changes nothing


def read_history(paths: BenchPaths) -> dict:
	return parse_history(paths.runs_log.read_text(errors="replace").splitlines(), FIRST_TAG)


def is_live(h: TagHistory, paths: BenchPaths, now: datetime) -> bool:
	"""A runs.log line or a TEST read of its arms in the last LIVE_HOURS (a read may come days after the last line), or its latest run still flying."""
	last = datetime.strptime(h.lines[-1][0], TS_FMT).replace(tzinfo=timezone.utc)
	last = max(last, datetime.fromtimestamp(newest_read(h, paths), timezone.utc))
	return now - last < timedelta(hours=LIVE_HOURS) or bool(h.runs) and run_status(h.runs[-1], True, paths)[0] == "running"


def live_tags(paths: BenchPaths) -> set:
	now = datetime.now(timezone.utc)
	return {t for t, h in read_history(paths).items() if is_live(h, paths, now)} | {crossflow_payload.TAG}


def payloads(tags: set, tables: bool, paths: BenchPaths) -> list:
	"""The runs.log tags' payloads, then the Crazyflow pilot's (tags empty = all)."""
	pilot = crossflow_payload.pilot_payloads(paths) if not tags or crossflow_payload.TAG in tags else []
	return runs_log_payloads(tags, tables, paths) + pilot


def runs_log_payloads(tags: set, tables: bool, paths: BenchPaths) -> list:
	history = read_history(paths)
	order = list(history)
	specs = load_specs(paths)
	gens_from = order.index(FIRST_GENS_TAG) if FIRST_GENS_TAG in order else len(order)
	seeds = {}
	for t, h in history.items():
		seeds.setdefault(story_of(h, specs.get(t)), set()).update(r.seed for r in h.runs)
	reads = TeacherFreeReads(paths)
	return [build_payload(history[t], specs.get(t), i >= gens_from, tables, paths, seeds[story_of(history[t], specs.get(t))], reads)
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
	ap.add_argument("--live", action="store_true", help="only the current runs.log tag(s) + C172P (the hourly refresh)")
	ap.add_argument("--dry-run", action="store_true", help="build and summarise the payloads, post nothing")
	ap.add_argument("--no-tables", action="store_true", help="skip the standard tables (all-in / track) per flow")
	ap.add_argument("--dump", metavar="DIR", help="also write each payload as <DIR>/<log tag>.yaml")
	a = ap.parse_args(argv)
	# the literature columns of the hold all-in come from the CTRL-114 re-score overlay the tick reads (ctrl_tick_table.sh)
	os.environ.setdefault("CTRL114_LIT_DATA", TICK_LIT_DATA)
	paths = BenchPaths.from_env()
	tags = live_tags(paths) if a.live else {t for t in a.tags.split(",") if t}
	todo = payloads(tags, not a.no_tables, paths)
	sink = None if a.dry_run else DashboardSink.connect(a.url)
	for p in todo:
		if a.dump:
			ry.dump(p, "%s/%s.yaml" % (a.dump, p["config"]["params"]["log_tag"]))
		print(summary(p) + ("" if sink is None else "  -> %s" % ry.dumps_line(sink.import_flow(p))), flush=True)
	if a.live or not tags:
		plan = build_planned(set(read_history(paths)), live_root())
		print("planned: %s" % ", ".join("%s %s (%d)" % (e["story"], e["title"], sum(p["total"] for p in e["progress"])) for e in plan["experiments"]))
		if sink is not None:
			sink.global_report("planned", plan)
	if sink is not None and not tags:
		r = sink.global_report("catalog", build_catalog(paths))
		print("catalog -> report %s" % r.get("id"))


if __name__ == "__main__":
	main(sys.argv[1:])
