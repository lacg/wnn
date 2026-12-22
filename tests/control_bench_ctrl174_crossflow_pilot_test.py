"""CTRL-174: the CTRL-172 Crazyflow pilot (C172P) on the dashboard, from synthetic markers and a synthetic pilot.log.

Pinned: the gate pool's queued / running / PASS / FAIL, stale markers of another commit, the 4 steps, the matrix progress
from score.py's log lines alone (one log per lane), terminal stored status vs log_status, groups flown on different commits;
no record file is ever opened, no unlisted log line is posted, and the rendered readout shows as soon as it exists.
Run: python tests/control_bench_ctrl174_crossflow_pilot_test.py   (or pytest)
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.control_bench.dashboard.crossflow_payload import build_pilot_payload  # noqa: E402
from wnn.control_bench.dashboard.crossflow_pilot import CrossflowPilot  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

COMMIT = "a" * 40
HEAD = "[ctrl172 gpu] flown commit %s (HEAD aaaaaaaaa) 21/12/2026 15:10:00 EST\n" % COMMIT
GATES = [(k, t) for k in ("mlptrc5_s1", "pid") for t in ("hold10", "fig8_T5.5")]
ARM_B = ".....                                                                    [100%]\n5 passed in 12.34s\n"
FLY = "[ctrl172 score] %s %s %s: %d/%d units to fly -> /x/%s.yaml\n"
LANE = "[ctrl172 gpu] lane %s rc=%d 21/12/2026 20:52:47 EST\n"
POISON = "STRAY-VALUE-31.4159"


def _tree(d: Path) -> tuple:
	"""A 2-controller, 2-task spec (+ Mellinger) with one home, one foreign and one Mellinger-only cell; 2 gate jobs."""
	spec = {"out": str(d), "controllers": ["mlptrc5_s1", "pid", "mellinger"],
		"tasks": {"hold10": {"kind": "hold", "seconds": 10.0}, "fig8_T5.5": {"kind": "fig8", "T": 5.5, "laps": 4}},
		"cells": {"X1": {"cell": "all", "plant": "crazyflow"}, "H1": {"cell": "all", "plant": "home", "units": 10},
			"XM0": {"cell": "nom", "plant": "crazyflow_mellinger", "controllers": ["mellinger"], "units": 10}}}
	ry.dump(spec, str(d / "spec.yaml"))
	(d / "pilot.sh").write_text("$V -c 'c.ABI_VERSION == 113'\n$V -m wnn.control_bench.crossflow.gh1 \"$SPEC\" --jobs 2\n")
	for sub in ("gates", "lanes"):
		(d / sub).mkdir()
	return d / "spec.yaml", d / "pilot.sh"


def _gate(d: Path, name: str, ok: bool = True, commit: str = COMMIT) -> None:
	ry.dump({"ok": ok, "why": None if ok else POISON, "commit": commit}, str(d / "gates" / (name + ".yaml")))


def _lane(d: Path, name: str, *cells: tuple) -> None:
	"""One lane's log: a process that flies its cells one after the other."""
	(d / "lanes" / (name + ".log")).write_text("".join(FLY % c for c in cells))


def _payload(d: Path, files: tuple, log: str, alive: bool = True) -> dict:
	(d / "pilot.log").write_text(HEAD + log)
	return build_pilot_payload(CrossflowPilot(*files, alive))


def _states(p: dict, prefix: str) -> dict:
	return {e["name"]: e["status"] for e in p["experiments"] if e["name"].startswith(prefix)}


def _all_gates(d: Path) -> None:
	for c in GATES:
		_gate(d, "GH1a__%s__%s" % c)


def test_gate_cells():
	with tempfile.TemporaryDirectory() as t:
		d = Path(t)
		files = _tree(d)
		_gate(d, "GH1a__mlptrc5_s1__hold10")
		_gate(d, "GH1a__pid__fig8_T5.5", commit="b" * 40)    # another flight's marker: not this one's
		p = _payload(d, files, "[ctrl172 G-H1a] mlptrc5_s1 hold10: PASS\n")
		assert _states(p, "gate") == {"gate MLP hold10 s1": "completed", "gate MLP fig8_T5.5 s1": "running",
			"gate PID hold10 s1": "running", "gate PID fig8_T5.5 s1": "pending"}, _states(p, "gate")
		assert list(_states(p, "step").values()) == ["running"] + ["pending"] * 3
		assert (p["status"], p["config"]["params"]["log_status"], p["started_at"]) == ("completed", "running", "2026-12-21T20:10:00Z")
		_gate(d, "GH1a__pid__hold10", ok=False)
		p = _payload(d, files, "[ctrl172 G-H1a] pid hold10: FAIL %s\n" % POISON, alive=False)
		assert _states(p, "gate")["gate PID hold10 s1"] == "failed" and "running" not in _states(p, "").values()
		assert p["status"] == p["config"]["params"]["log_status"] == "failed" and POISON not in ry.dumps(p)


def test_steps_and_matrix_progress():
	with tempfile.TemporaryDirectory() as t:
		d = Path(t)
		files = _tree(d)
		_all_gates(d)
		assert list(_states(_payload(d, files, ""), "step").values()) == ["completed", "running", "pending", "pending"]
		p = _payload(d, files, "1 failed, 4 passed in 9.00s\n", alive=False)
		assert _states(p, "step")["step 2: arm-B"] == "failed" and p["status"] == "failed"
		_gate(d, "determinism")
		_lane(d, "mlp", ("H1", "mlptrc5_s1", "hold10", 10, 10, "a"), ("X1", "mlptrc5_s1", "hold10", 30, 35, "b"))
		p = _payload(d, files, ARM_B)
		row = next(e for e in p["experiments"] if e["name"] == "matrix MLP hold10 s1")
		assert row["status"] == "running" and row["status_message"] == "1 of 2 cells flown, 15 of 45 units; now X1", row
		assert _states(p, "matrix")["matrix Mellinger hold10 s1"] == "pending" and _states(p, "step")["step 4: matrix"] == "running"
		assert _states(_payload(d, files, ARM_B, alive=False), "matrix")["matrix MLP hold10 s1"] == "cancelled"


def test_lanes_matrix_progress():
	"""scripts/ctrl172_pilot_gpu.sh flies several lanes at once: another lane's line never ends a cell, rc=0 alone ends a lane."""
	with tempfile.TemporaryDirectory() as t:
		d = Path(t)
		files = _tree(d)
		_all_gates(d)
		_gate(d, "determinism")
		_lane(d, "mlp", ("H1", "mlptrc5_s1", "hold10", 0, 10, "a"), ("X1", "mlptrc5_s1", "hold10", 30, 35, "b"))
		_lane(d, "pid", ("H1", "pid", "hold10", 10, 10, "c"))
		_lane(d, "pid_fig8", ("H1", "pid", "fig8_T5.5", 10, 10, "d"))
		s = {e["name"]: (e["status"], e["status_message"]) for e in _payload(d, files, ARM_B)["experiments"]}
		assert s["matrix MLP hold10 s1"] == ("running", "1 of 2 cells flown, 15 of 45 units; now X1"), s
		assert s["matrix PID hold10 s1"] == ("running", "0 of 2 cells flown, 0 of 45 units; now H1"), s
		s = _states(_payload(d, files, ARM_B + LANE % ("mlp", 0) + LANE % ("pid", 1)), "matrix")
		assert s["matrix MLP hold10 s1"] == "completed" and s["matrix PID hold10 s1"] == "running", s


def test_records_stay_closed_and_the_readout_shows():
	"""Records are opened by nobody, a stray value in the log is not posted, and the rendered readout shows while flying."""
	with tempfile.TemporaryDirectory() as t:
		d = Path(t)
		files = _tree(d)
		_all_gates(d)
		_gate(d, "determinism")
		(d / "X1__pid__hold10.yaml").write_text(POISON)
		(d / "X1__pid__hold10.yaml").chmod(0)
		log = ARM_B + "succ %s\n" % POISON
		_lane(d, "pid", ("H1", "pid", "hold10", 10, 10, POISON))
		p = _payload(d, files, log)
		assert POISON not in ry.dumps(p) and [r["kind"] for r in p["reports"]] == ["runs_log"]
		ry.dump({"report": {"kind": "ctrl172", "blocks": [{"type": "text", "text": POISON}]}}, str(d / "readout_pilot.yaml"))
		p = _payload(d, files, log)
		assert [r["kind"] for r in p["reports"]] == ["runs_log", "allin"] and POISON in ry.dumps(p["reports"][1])


def test_a_later_group_on_another_commit():
	"""Group 2's flown commit keeps group 1's gates and flown cells; the flow is done only when the newest group is."""
	with tempfile.TemporaryDirectory() as t:
		d = Path(t)
		files, done = _tree(d), "[ctrl172 gpu] done 22/12/2026 03:00:00 EST\n"
		for c in GATES[:2]:
			_gate(d, "GH1a__%s__%s" % c)
		_gate(d, "determinism")
		_lane(d, "mlp", ("H1", "mlptrc5_s1", "hold10", 10, 10, "a"), ("X1", "mlptrc5_s1", "hold10", 35, 35, "b"))
		log = ARM_B + LANE % ("mlp", 0) + done + HEAD.replace(COMMIT, "b" * 40)
		p = _payload(d, files, log)
		assert _states(p, "matrix")["matrix MLP hold10 s1"] == "completed" and p["config"]["params"]["log_status"] == "running"
		assert _states(p, "gate")["gate MLP hold10 s1"] == "completed" and _states(p, "gate")["gate PID hold10 s1"] == "running"
		assert _states(p, "step")["step 4: matrix"] == "running", _states(p, "step")
		for c in GATES[2:]:
			_gate(d, "GH1a__%s__%s" % c, commit="b" * 40)
		p = _payload(d, files, log + done, alive=False)
		assert set(_states(p, "gate").values()) == {"completed"} and p["config"]["params"]["log_status"] == "completed"


if __name__ == "__main__":
	test_gate_cells()
	test_steps_and_matrix_progress()
	test_lanes_matrix_progress()
	test_records_stay_closed_and_the_readout_shows()
	test_a_later_group_on_another_commit()
	print("CTRL-174 Crazyflow pilot on the dashboard: OK")
