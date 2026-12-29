"""CTRL-174: the dashboard importer records the teacher-free runs (CTRL-147 / CTRL-170, experiment.teacher_free_driver).

Their START carries no 'seed N' and their END carries the gate's verdict line, not the house END fields, so before the
fix they were dropped (no START match -> no run attempt -> the END attributed to nothing). Pinned on a synthetic runs.log
(the C170T lines of 21/12, a SMOKE and a CTRL-147 'd4' verdict) and, when present, on the real runs.log's C170T.
Run: python tests/control_bench_ctrl174_teacher_free_import_test.py   (or pytest)
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.control_bench.dashboard.flow_payload import build_payload  # noqa: E402
from wnn.control_bench.dashboard.run_history import parse_history  # noqa: E402
from wnn.control_bench.paths import BenchPaths  # noqa: E402

RUN = "(ABI 107, ~0.7 h, avail 27 GB; run = wnn.control_bench.teacher_free.val_gate --arm %s --seed 1 --threads 2)"
HOLD = ("(a) sf_return %s > EMPTY 840.44 + 3 SD 14.81 = 884.87: %s | (b) succ %s%% >= 80%%: %s | (c) pos median %s m "
	"<= 0.5 m: %s | reported, NOT gated (teacher-referenced): err %s deg, stable %s%%")
SYNTH = [
	"2026-12-21T12:18:03Z C170T armed (pid 32928, ctrl170.toml): CTRL-170, queue [ref_base:1 r3q:1 r3b:1]",
	"2026-12-21T12:19:05Z START ctrl170ref_base_s1 [C170T REFERENCE (not a gate): the DAgger base (teacher-trained) on "
	"the HOLD VAL cell] (ABI 107, ~0.7 h, avail 28 GB; run = wnn.control_bench.teacher_free.ref_score --ref base --seed 1)",
	"2026-12-21T12:20:15Z END ctrl170ref_base_s1 rc=0 [VAL only, s1 feasibility probe] REFERENCE (not a gate)  DAgger base "
	"C-S2-d_x_full_s1  " + HOLD % ("4950.53", True, "100.0", True, "0.233", True, "1.31", "100.0"),
	"2026-12-21T12:20:16Z START ctrl170r3q_s1 [C170T P2 R3-Q: bank coins (HOLD gate)] " + RUN % "r3q",
	"2026-12-21T12:26:15Z END ctrl170r3q_s1 rc=0 [VAL only, s1 feasibility probe] FAIL  ctrl170r3q_s1  HOLD gate  "
	+ HOLD % ("1285.25", True, "5.7", False, "4.120", False, "44.05", "1.4"),
	"2026-12-21T12:26:15Z START ctrl170r3b_s1 [C170T P2 R3-B: the paired BINARY arm] " + RUN % "r3b",
	"2026-12-21T12:44:26Z END ctrl170r3b_s1 rc=0 [VAL only, s1 feasibility probe] PASS  ctrl170r3b_s1  HOLD gate  "
	+ HOLD % ("4996.79", True, "94.7", True, "0.228", True, "25.87", "10.0"),
	"2026-12-21T12:44:27Z START ctrl170r3b_s2 [C170T P2 R3-B: the paired BINARY arm] " + RUN % "r3b",
	"2026-12-21T12:45:00Z END ctrl170r3b_s2 rc=0 [smoke] SMOKE PASS  ctrl170r3b_s2  HOLD gate  "
	+ HOLD % ("900.00", True, "81.0", True, "0.400", True, "30.00", "2.0"),
	"2026-12-21T12:46:00Z START ctrl147r2lq_s1 [C170T CTRL-147 R2L-Q under the d4 gate] " + RUN % "r2lq",
	"2026-12-21T12:50:00Z END ctrl147r2lq_s1 rc=0 [VAL only] PASS  ctrl147r2lq_s1  (a) sf_return 5258.24 > EMPTY 840.44 + "
	"3 SD 14.81 = 884.87: True | (b) track-fail 0.1% <= 50%: True | (c) stable 9.7% >= 20% (teacher-referenced): False",
	"2026-12-21T12:53:33Z C170T DONE queue [ref_base:1 r3q:1 r3b:1]",
]


def _payload():
	with tempfile.TemporaryDirectory() as d:
		paths = BenchPaths(logs=Path(d), repo=ROOT, python=sys.executable)
		paths.runs.mkdir(parents=True)
		h = parse_history(SYNTH, "C170T")["C170T"]
		return h, build_payload(h, None, False, False, paths)


def test_teacher_free_runs_are_imported():
	h, p = _payload()
	got = [(e["name"], e["status"], e["params"]["arm"], e["params"]["seed"], e["params"]["abi"]) for e in p["experiments"]]
	assert got == [("ctrl170ref_base s1", "completed", "ctrl170ref_base", 1, 107),
		("ctrl170r3q s1", "completed", "ctrl170r3q", 1, 107), ("ctrl170r3b s1", "completed", "ctrl170r3b", 1, 107),
		("ctrl170r3b s2", "completed", "ctrl170r3b", 2, 107), ("ctrl147r2lq s1", "completed", "ctrl147r2lq", 1, 107)], got
	assert h.story == "CTRL-170" and p["config"]["params"]["log_status"] == "completed"
	assert [a["registry_arm"] for a in p["config"]["params"]["arms"]] == ["ctrl170ref_base", "ctrl170r3q", "ctrl170r3b",
		"ctrl147r2lq"]


def test_hold_verdict_and_gated_numbers():
	m = _payload()[0].runs[2].metrics
	want = dict(gate="hold", gate_verdict="PASS", smoke=False, sf_return=4996.79, sf_empty_mean=840.44, sf_empty_sd=14.81,
		sf_bar=884.87, gate_a=True, succ=94.7, succ_min=80.0, gate_b=True, pos_median=0.228, pos_median_max=0.5, gate_c=True,
		err_ref=25.87, stable_ref=10.0, end_note="VAL only, s1 feasibility probe")
	assert m == want, m
	fail = _payload()[0].runs[1].metrics
	assert (fail["gate_verdict"], fail["gate_b"], fail["gate_c"], fail["succ"]) == ("FAIL", False, False, 5.7), fail


def test_reference_smoke_and_d4_lines():
	h, p = _payload()
	rows = p["experiments"]
	ref, smoke, d4 = (h.runs[i].metrics for i in (0, 3, 4))
	assert (ref["gate_verdict"], ref["gate"], ref["err_ref"]) == ("REFERENCE", "hold", 1.31), ref
	assert (smoke["gate_verdict"], smoke["smoke"]) == ("PASS", True), smoke
	assert (d4["gate"], d4["track_fail"], d4["gate_b"], d4["stable_ref"], d4["gate_c"]) == ("d4", 0.1, True, 9.7, False), d4
	assert all("stable" not in r["extra_metrics"] and r["best_accuracy"] is None for r in rows), "no house END field invented"


def test_no_gate_number_reaches_the_page():
	"""The gate is read on VAL, and no VAL number is shown (Luiz 28/12/2026)."""
	p = _payload()[1]
	assert all(set(e["extra_metrics"]) == {"rc"} for e in p["experiments"]), p["experiments"]
	log = str(p["reports"][0]["json"])
	assert "sf_return" not in log and "median" not in log and "VAL only" not in log and "s1 feasibility probe" in log


def test_real_runs_log_c170t():
	log = BenchPaths.from_env().runs_log
	if not log.exists() or " C170T " not in log.read_text(errors="replace"):
		print("real runs.log C170T: skipped (not on this host)")
		return
	h = parse_history(log.read_text(errors="replace").splitlines(), "Q94")["C170T"]
	verdicts = {r.tag: r.metrics.get("gate_verdict") for r in h.runs if r.tag.endswith("_s1")}
	assert verdicts.get("ctrl170r3b_s1") == "PASS" and verdicts.get("ctrl170r3q_s1") == "FAIL", verdicts
	print("real runs.log C170T: %d runs imported, verdicts %s" % (len(h.runs), verdicts))


if __name__ == "__main__":
	test_teacher_free_runs_are_imported()
	test_hold_verdict_and_gated_numbers()
	test_reference_smoke_and_d4_lines()
	test_no_gate_number_reaches_the_page()
	test_real_runs_log_c170t()
	print("CTRL-174 teacher-free import: OK")
