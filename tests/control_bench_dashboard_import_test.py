"""CTRL-124 acceptance (importer): CTRL-116 and CTRL-121 appear with every END metric equal to runs.log, every END line
from Q94 on is attributed to exactly one run row, and a re-import changes nothing.

  1. parse: each END of the C116Q / C121Q run tags equals the independent reader (registry.run_log.logged_end);
  2. coverage: every END line after the first Q94 line belongs to one imported run attempt (none lost, none doubled);
  3. API (only when WNN_DASH_TEST_URL points at a SCRATCH dashboard, never the live :3000): import, read the run rows
     back, compare extra_metrics with runs.log; a second import reports changed_rows == 0 for every flow.
Run: python tests/control_bench_dashboard_import_test.py   (or pytest)
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.control_bench.dashboard.run_history import parse_history  # noqa: E402
from wnn.control_bench.paths import BenchPaths  # noqa: E402
from wnn.control_bench.registry.run_log import logged_end  # noqa: E402

TAGS = ("C116Q", "C121Q")
KEYS = ("stable", "err", "steady", "pos")


def _history():
	return parse_history(BenchPaths.from_env().runs_log.read_text(errors="replace").splitlines(), "Q94")


def _same_end(run) -> bool:
	want = logged_end(run.tag)
	m = run.metrics
	return all(m[k] == want[k] for k in KEYS) and (m["stable_fail"], m["n_eps"]) == (want["fails"], want["n_eps"])


def test_end_metrics_equal_runs_log():
	h = _history()
	assert set(TAGS) <= set(h), sorted(h)
	ended = [r for t in TAGS for r in h[t].runs if r.rc == 0]
	assert ended and all(_same_end(r) for r in ended), [r.tag for r in ended if not _same_end(r)]
	print("END metrics: %d C116Q/C121Q ENDs equal runs.log" % len(ended))


def test_every_end_from_q94_is_one_run():
	lines = BenchPaths.from_env().runs_log.read_text(errors="replace").splitlines()
	first = next(i for i, l in enumerate(lines) if " Q94 " in l)
	ends = [l for l in lines[first:] if l[21:25] == "END "]
	runs = [r for t in _history().values() for r in t.runs if r.rc is not None]
	assert len(runs) == len(ends), (len(runs), len(ends))
	assert sorted(r.end_line.rstrip() for r in runs) == sorted(l[21:].rstrip() for l in ends)
	print("coverage: %d END lines from Q94 = %d imported run attempts with an END" % (len(ends), len(runs)))


def _get(url: str):
	with urllib.request.urlopen(url, timeout=30) as r:
		return json.loads(r.read())


def test_api_round_trip():
	url = os.environ.get("WNN_DASH_TEST_URL")
	if not url:
		print("API round trip: skipped (set WNN_DASH_TEST_URL to a scratch dashboard)")
		return
	assert ":3000" not in url, "never the live dashboard"
	from wnn.control_bench.dashboard.importer import payloads
	from wnn.control_bench.dashboard.sink import DashboardSink
	sink = DashboardSink.connect(url)
	todo = payloads(set(), True, BenchPaths.from_env())
	first = [sink.import_flow(p) for p in todo]
	again = [sink.import_flow(p) for p in todo]
	assert all(o["changed_rows"] == 0 and not o["created"] for o in again), again
	by_tag = {p["config"]["params"]["log_tag"]: o["flow_id"] for p, o in zip(todo, first)}
	h = _history()
	for tag in TAGS:
		rows = _get("%s/api/flows/%d/experiments" % (url, by_tag[tag]))
		assert len(rows) == len(h[tag].runs)
		for row, run in zip(rows, h[tag].runs):
			assert row["params"]["tag"] == run.tag
			if run.rc == 0:
				want = logged_end(run.tag)
				got = row["extra_metrics"]
				assert all(got[k] == want[k] for k in KEYS) and got["stable_fail"] == want["fails"], (run.tag, got, want)
	print("API: %d flows imported, re-import changed 0 rows; C116Q/C121Q run rows equal runs.log" % len(todo))


if __name__ == "__main__":
	test_end_metrics_equal_runs_log()
	test_every_end_from_q94_is_one_run()
	test_api_round_trip()
