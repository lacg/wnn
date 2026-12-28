"""Is the process that flies a log tag's queue still there? Between two runs, and while the last one is scored, no run is
flying but the queue is not over: runs.log's 'armed (pid N, <spec or script>)' line names the process."""
import re
import subprocess

from wnn.control_bench.dashboard.run_history import TagHistory

ARMED = re.compile(r"^\S+ armed \(pid (\d+), ([^)\s]+)\)")


def armed_driver(h: TagHistory):
	"""(pid, spec or script name) of the tag's newest armed line that names both, else None."""
	found = [m for _, t in h.lines for m in [ARMED.match(t)] if m]
	return (int(found[-1].group(1)), found[-1].group(2)) if found else None


def driver_alive(h: TagHistory) -> bool:
	"""The armed pid exists and still runs that spec or script (a reused pid runs something else)."""
	driver = armed_driver(h)
	if driver is None:
		return False
	ps = subprocess.run(["ps", "-ww", "-p", str(driver[0]), "-o", "command="], capture_output=True, text=True)
	return any(word == driver[1] or word.endswith("/" + driver[1]) for word in ps.stdout.split())
