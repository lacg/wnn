"""A controller queue mirrored into the dashboard has a completed time only once it ended (C196A / C196B, 28/12/2026: the
page showed 'Completed' = the start time while they flew). The stored flow status stays terminal in every case: the IDS
worker, the stale-flow reapers and the idle checks read flows.status.
Run: python tests/control_bench_dashboard_completed_time_test.py   (or pytest)
"""
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.control_bench.dashboard import crossflow_payload  # noqa: E402
from wnn.control_bench.dashboard.flow_payload import build_payload  # noqa: E402
from wnn.control_bench.dashboard.run_history import parse_history  # noqa: E402
from wnn.control_bench.paths import BenchPaths  # noqa: E402

SPEC = "zq_synthetic.toml"
DEAD = 2 ** 30   # above macOS's and Linux's largest pid
T0, T1, T2, T3 = ("2026-12-28T%s:00Z" % t for t in ("17:35", "20:06", "20:07", "22:40"))
START = "%s START ctrl999x_s%d [ZQ probe] (ABI 118, ~2.6 h)"
END = "%s END ctrl999x_s%d rc=0 [probe]"


def armed(pid: int) -> str:
	return "%s ZQ armed (pid %d, %s): CTRL-999, queue [x:1 x:2], ABI 118" % (T0, pid, SPEC)


def payload(lines: list, flying: tuple = ()) -> dict:
	"""flying = the seeds whose .out is being written now."""
	with tempfile.TemporaryDirectory() as d:
		paths = BenchPaths(logs=Path(d), repo=ROOT, python=sys.executable)
		for seed in flying:
			out = paths.story_dir("CTRL-999") / ("ctrl999x_s%d.out" % seed)
			out.parent.mkdir(parents=True, exist_ok=True)
			out.write_text("[rw] it 100: flying")
		return build_payload(parse_history(lines, "ZQ")["ZQ"], None, False, False, paths)


def state(p: dict) -> tuple:
	return p["status"], p["config"]["params"]["log_status"], p["completed_at"]


class Driver:
	"""A live process whose command line names the spec, as the real driver's does."""

	def __enter__(self) -> int:
		self.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "experiments/controller/" + SPEC])
		return self.process.pid

	def __exit__(self, *exc) -> None:
		self.process.kill()
		self.process.wait()


def test_first_run_flying_has_no_completed_time():
	p = payload([armed(DEAD), START % (T0, 1)], flying=(1,))
	assert state(p) == ("completed", "running", None) and p["started_at"] == T0, state(p)


def test_between_two_runs_the_queue_is_still_open():
	with Driver() as pid:
		p = payload([armed(pid), START % (T0, 1), END % (T1, 1)])
	assert state(p) == ("completed", "running", None), state(p)


def test_stopped_queue_still_finishing_has_no_completed_time():
	with Driver() as pid:
		p = payload([armed(pid), START % (T0, 1), "%s ZQ STOPPED before ctrl999x_s2 (stop)" % T1], flying=(1,))
	assert state(p) == ("cancelled", "cancelled", None), state(p)


def test_ended_queue_shows_its_real_end():
	runs = [START % (T0, 1), END % (T1, 1), START % (T2, 2), END % (T3, 2)]
	p = payload([armed(DEAD), *runs, "%s ZQ DONE queue [x:1 x:2]" % T3])
	assert state(p) == ("completed", "completed", T3), state(p)


def test_dead_driver_without_done_ends_at_its_last_line():
	assert state(payload([armed(DEAD), START % (T0, 1), END % (T1, 1)])) == ("completed", "completed", T1)


def test_reused_pid_is_not_the_driver():
	other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "other_" + SPEC])
	try:
		assert state(payload([armed(other.pid), START % (T0, 1), END % (T1, 1)])) == ("completed", "completed", T1)
	finally:
		other.kill()
		other.wait()


def test_crossflow_pilot_completed_time():
	def pilot(status: str, finished):
		return SimpleNamespace(log_status=lambda: status, finished=finished, last_event=lambda: T1)
	got = [crossflow_payload.completed_at(pilot(*x)) for x in (("running", None), ("completed", T3), ("cancelled", None))]
	assert got == [None, T3, T1], got


if __name__ == "__main__":
	for name, test in list(globals().items()):
		if name.startswith("test_"):
			test()
			print("ok", name)
