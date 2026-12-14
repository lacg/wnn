"""CTRL-124 acceptance (importer): CTRL-116 and CTRL-121 appear with every END metric equal to runs.log, every END line
from Q94 on is attributed to exactly one run row, and a re-import changes nothing.

  1. parse: each END of the C116Q / C121Q run tags equals the independent reader (registry.run_log.logged_end);
  2. coverage: every END line after the first Q94 line belongs to one imported run attempt (none lost, none doubled);
  3. API (only when WNN_DASH_TEST_URL points at a SCRATCH dashboard, never the live :3000): import, read the run rows
     back, compare extra_metrics with runs.log; a second import reports changed_rows == 0 for every flow.
  4. (05/12 deploy bugs) re-picks: C121Q's 3 RECALC runs are completed with the END numbers the tables read
     (tables.run_index.parse_log) and their scoring lines; a VOID line voids C123Q's first 3 attempts, which then never
     decide the flow; a synthetic runs.log pins both rules and the stored-terminal / log_status split.
Run: python tests/control_bench_dashboard_import_test.py   (or pytest)
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.control_bench.dashboard.flow_payload import build_payload  # noqa: E402
from wnn.control_bench.dashboard.run_history import parse_history  # noqa: E402
from wnn.control_bench.paths import BenchPaths  # noqa: E402
from wnn.control_bench.registry.run_log import logged_end  # noqa: E402
from wnn.control_bench.tables.run_index import parse_log  # noqa: E402
from wnn.dashboard_api.dashboard_yaml import DashboardYaml  # noqa: E402

TAGS = ("C116Q", "C121Q")
KEYS = ("stable", "err", "steady", "pos")
TABLE_KEYS = ("err", "steady", "pos", "stable_fail")    # parse_log's (err, steady, pos, fails) per finished tag


def _lines():
	return BenchPaths.from_env().runs_log.read_text(errors="replace").splitlines()


def _history():
	return parse_history(_lines(), "Q94")


def _same_end(run) -> bool:
	want = logged_end(run.tag)
	m = run.metrics
	return all(m[k] == want[k] for k in KEYS) and (m["stable_fail"], m["n_eps"]) == (want["fails"], want["n_eps"])


def test_end_metrics_equal_runs_log():
	h = _history()
	assert set(TAGS) <= set(h), sorted(h)
	ended = [r for t in TAGS for r in h[t].runs if r.rc == 0 and r.kind == "run"]
	assert ended and all(_same_end(r) for r in ended), [r.tag for r in ended if not _same_end(r)]
	print("END metrics: %d C116Q/C121Q ENDs equal runs.log" % len(ended))


def _is_end(line: str) -> bool:
	return line[21:25] == "END " or " RECALC-END " in line[21:]


def test_every_end_from_q94_is_one_run():
	lines = _lines()
	first = next(i for i, l in enumerate(lines) if " Q94 " in l)
	ends = [l for l in lines[first:] if _is_end(l)]
	runs = [r for t in _history().values() for r in t.runs if r.rc is not None]
	assert len(runs) == len(ends), (len(runs), len(ends))
	assert sorted(r.end_line.rstrip() for r in runs) == sorted(l[21:].rstrip() for l in ends)
	print("coverage: %d END + RECALC-END lines from Q94 = %d imported run attempts with an END" % (len(ends), len(runs)))


def test_c121q_repicks_completed_with_table_numbers():
	h = _history()["C121Q"]
	ends, _, _ = parse_log(_lines())
	picks = [r for r in h.runs if r.kind == "recalc"]
	assert sorted(r.seed for r in picks) == [1, 2, 3] and all(r.rc == 0 for r in picks), [(r.tag, r.rc) for r in picks]
	for r in picks:
		assert tuple(r.metrics[k] for k in TABLE_KEYS) == ends[r.tag], (r.tag, r.metrics, ends[r.tag])
		kinds = {t.split(" ", 2)[1] for _, t in r.scoring}
		assert {"TRACK", "ALLIN", "PROBE", "SCORE-RUN-END"} <= kinds, (r.tag, kinds)
	assert not h.stopped()
	p = build_payload(h, None, True, False, BenchPaths.from_env())
	assert p["config"]["params"]["log_status"] == "completed" and p["status"] == "completed", p["status_message"]
	print("C121Q: 3 re-picks completed, END numbers = tables.run_index, scoring lines attached")


def test_c123q_voids_do_not_decide():
	h = _history()["C123Q"]
	void = [r for r in h.runs if r.void]
	assert [(r.seed, r.attempt, r.rc) for r in void] == [(1, 1, 1), (2, 1, 1), (3, 1, 1)], void
	p = build_payload(h, None, True, False, BenchPaths.from_env())
	rows = p["experiments"]
	assert all(e["status"] == "cancelled" and e["params"]["void"] for e in rows[:3]), [e["status"] for e in rows]
	live = [e["status"] for e in rows if not e["params"]["void"]]
	want = "running" if "running" in live else "completed" if "completed" in live else "failed"
	assert p["config"]["params"]["log_status"] == want and p["status"] in ("completed", "failed"), p["status_message"]
	print("C123Q: 3 voided attempts cancelled + void; flow log_status %s from the relaunch only" % want)


TAG = "C-S2-d_wposx2_a85_x_gt_l2bnmp_mocap_%s_full_s%d"
SYNTH = [
	"2026-12-05T10:00:00Z ZQ armed (pid 1, ctrl999.toml): CTRL-999, queue [v:1 v:2]",
	"2026-12-05T10:00:01Z START %s [ZQ V = probe] (ABI 85, seed 31337001, ~1 h)" % (TAG % ("v", 1)),
	"2026-12-05T10:05:00Z ZQ STOPPED by hand: re-pick instead",
	"2026-12-05T10:06:00Z ZQ RECALC-START %s [re-pick of %s with --x, ABI 85]" % (TAG % ("v", 1), TAG % ("p", 1)),
	"2026-12-05T11:00:00Z ZQ RECALC-END %s rc=0: [recalc] PICK x headline=GRID#0 stage=GRID report(35 units): "
	"stable=99.00%% err=4.000°  steady=3.00°  alt=0.090m  pos=0.250m  pos_hold=0.130m  dz_hold=0.040m  fails=7/3500"
	% (TAG % ("v", 1)),
	"2026-12-05T11:00:01Z ZQ RECALC-START %s [re-pick of %s with --x, ABI 85]" % (TAG % ("v", 2), TAG % ("p", 2)),
	"2026-12-05T11:30:00Z ZQ RECALC-END %s rc=2: [recalc] died" % (TAG % ("v", 2)),
	"2026-12-05T12:00:00Z ZQ ALLIN %s (hold all-in 10 s): rc=0: [allin] v_s1 10s stable 100.00" % (TAG % ("v", 1)),
	"2026-12-05T12:00:01Z ZQ SCORE-RUN-END v:1 rc=0",
	"2026-12-05T12:10:00Z START %s [ZQ A = other] (ABI 85, seed 31337001, ~1 h)" % (TAG % ("a", 1)),
	"2026-12-05T12:10:01Z END %s rc=1 maxrss=0.2GB wall= [x] genome= " % (TAG % ("a", 1)),
	"2026-12-05T12:20:00Z ZQ VOID a s1-s1 rc=1 at calibration; relaunch",
	"2026-12-05T12:20:05Z START %s [ZQ A = other] (ABI 85, seed 31337001, ~1 h)" % (TAG % ("a", 1)),
]


def test_synthetic_repick_void_and_flying():
	with tempfile.TemporaryDirectory() as d:
		paths = BenchPaths(logs=Path(d), repo=ROOT, python=sys.executable)
		paths.runs.mkdir(parents=True)
		(paths.runs / ("%s.out.void" % (TAG % ("a", 1)))).write_text("voided attempt")
		(paths.runs / ("%s.out" % (TAG % ("a", 1)))).write_text("relaunch, flying")
		h = parse_history(SYNTH, "ZQ")["ZQ"]
		p = build_payload(h, None, False, False, paths)
	got = [(e["name"], e["status"], e["params"]["kind"], e["params"]["void"]) for e in p["experiments"]]
	assert got == [("l2bnmp_mocap_v s1", "cancelled", "run", False), ("l2bnmp_mocap_v s1 #2", "completed", "recalc", False),
		("l2bnmp_mocap_v s2", "failed", "recalc", False), ("l2bnmp_mocap_a s1", "cancelled", "run", True),
		("l2bnmp_mocap_a s1 #2", "running", "run", False)], got
	m = p["experiments"][1]["extra_metrics"]
	assert (m["stable"], m["err"], m["stable_fail"], m["n_eps"], m["genome"]) == (99.0, 4.0, 7, 3500, "GRID#0"), m
	assert "stable_sd" not in m and p["experiments"][1]["reports"][-1]["kind"] == "scoring"
	assert p["config"]["params"]["log_status"] == "running" and p["status"] == "completed"
	assert p["config"]["params"]["end_note"] == "re-pick: the TEST read, report(35 units)"
	print("synthetic: re-pick resumes a STOPPED chain, RECALC-END rc!=0 fails, VOID beats rc=1, flying relaunch -> running")


def _get(url: str):
	"""GET from the dashboard: a YAML response (WNN-13), self-signed cert accepted."""
	return DashboardYaml.call("GET", url)


def test_api_round_trip():
	url = os.environ.get("WNN_DASH_TEST_URL")
	if not url:
		print("API round trip: skipped (set WNN_DASH_TEST_URL to a scratch dashboard)")
		return
	assert ":3000" not in url, "never the live dashboard"
	from wnn.control_bench.dashboard.importer import TICK_LIT_DATA, payloads
	from wnn.control_bench.dashboard.sink import DashboardSink
	os.environ.setdefault("CTRL114_LIT_DATA", TICK_LIT_DATA)   # as importer.main: the test imports what the CLI imports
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
			if run.rc == 0 and run.kind == "run":
				want = logged_end(run.tag)
				got = row["extra_metrics"]
				assert all(got[k] == want[k] for k in KEYS) and got["stable_fail"] == want["fails"], (run.tag, got, want)
	print("API: %d flows imported, re-import changed 0 rows; C116Q/C121Q run rows equal runs.log" % len(todo))


if __name__ == "__main__":
	test_end_metrics_equal_runs_log()
	test_every_end_from_q94_is_one_run()
	test_c121q_repicks_completed_with_table_numbers()
	test_c123q_voids_do_not_decide()
	test_synthetic_repick_void_and_flying()
	test_api_round_trip()
