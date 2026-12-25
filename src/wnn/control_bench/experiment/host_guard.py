"""Host facts and guards the driver checks before and around every run (WNN-7: once, not per story).

  avail_gb()            available memory (the controller yields to the IDS worker)
  phased_ga_alive()     another phased_ga run is flying
  controller_run_alive() a phased_ga OR a teacher-free run is flying (one controller run at a time; CTRL-170)
  heavy_runners()       CTRL-167: how many heavy runners fly (phased_ga + teacher-free + IDS flow_runner processes), the
                        count a slots > 1 queue fills up to (the box's 2-heavy-runner ceiling)
  abi_now(env)          (ram_controller.ABI_VERSION, facade EXPECTED_ABI) as the child env imports them
  so_sha(env)           sha256[:16] of the ram_controller .so the child env imports
  control_tree(repo)    HEAD:src/wnn/control and whether the working tree differs from it
  scoring_slot(path)    an flock the scorers share: limits concurrent heavy scorers; the kernel releases it if the
                        holder dies (the old mkdir locks went stale). It NEVER waits for an unrelated job to EXIT.
"""
import contextlib
import fcntl
import subprocess

FACADE = "import ram_controller as c, wnn.control._accel as f; print(c.ABI_VERSION, f.EXPECTED_ABI)"
# The maturin wheel is a PACKAGE: ram_controller.__file__ is its 139-byte __init__.py, so hashing it never saw a rebuilt
# .so (found 05/12/2026 at the WNN-10 rebuild: the gate verdict file kept the old sha). Hash the extension module itself;
# a flat module (the combined-wheel fallback) has no submodule and hashes its own file.
SO_SHA = ("import ram_controller as c, hashlib, sys; m = sys.modules.get('ram_controller.ram_controller', c); "
	"print(hashlib.sha256(open(m.__file__, 'rb').read()).hexdigest()[:16])")


def avail_gb() -> float:
	import psutil
	return psutil.virtual_memory().available / 1024 ** 3


def _count(pattern: str) -> int:
	"""Processes whose command line matches (bracketed patterns: pgrep never matches itself, WNN-17)."""
	out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout
	return len(out.split())


PHASED_GA = "MacOS/Python -u -m wnn.control.phased_g[a]"
TEACHER_FREE = "MacOS/Python -u -m wnn.control_bench.teacher_fre[e]"
IDS_FLOW = "[-]m wnn.ram.experiments.flow_runne[r] "   # one per RUNNING IDS flow (the worker's per-flow child); "[-]": a leading "-" is a pgrep option


def phased_ga_alive() -> bool:
	return _count(PHASED_GA) > 0


def teacher_free_alive() -> bool:
	"""A CTRL-147 / CTRL-170 teacher-free run (any control_bench.teacher_free module run with -u, as the driver runs it)."""
	return _count(TEACHER_FREE) > 0


def heavy_runners() -> int:
	"""CTRL-167: phased_ga runs + teacher-free runs + running IDS flows on the box right now."""
	return _count(PHASED_GA) + _count(TEACHER_FREE) + _count(IDS_FLOW)


def controller_run_alive() -> bool:
	"""One controller run at a time: a phased_ga run or a teacher-free run is flying."""
	return phased_ga_alive() or teacher_free_alive()


def _child(python: str, code: str, env: dict) -> str:
	p = subprocess.run([python, "-c", code], cwd="/tmp", env=env, capture_output=True, text=True)
	return p.stdout.strip() if p.returncode == 0 else f"ERROR {p.stderr.strip()[-200:]}"


def abi_now(python: str, env: dict) -> str:
	return _child(python, FACADE, env)


def so_sha(python: str, env: dict) -> str:
	return _child(python, SO_SHA, env)


def control_tree(repo: str) -> tuple:
	"""(HEAD:src/wnn/control, clean?) of the checkout the driver runs from."""
	tree = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD:src/wnn/control"], capture_output=True, text=True).stdout.strip()
	clean = subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", "src/wnn/control"]).returncode == 0
	return tree, clean


def committed_clean(repo: str, path: str) -> bool:
	tracked = subprocess.run(["git", "-C", repo, "ls-files", "--error-unmatch", path], capture_output=True).returncode == 0
	return tracked and subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", path]).returncode == 0


@contextlib.contextmanager
def scoring_slot(path):
	path.parent.mkdir(parents=True, exist_ok=True)
	with open(path, "a") as f:
		fcntl.flock(f, fcntl.LOCK_EX)
		try:
			yield
		finally:
			fcntl.flock(f, fcntl.LOCK_UN)


def _runs_waiting(path):
	return path.with_name(path.name + ".runs_waiting")


@contextlib.contextmanager
def run_slot(path):
	"""CTRL-183: the scoring slot for a finished RUN. While it waits it holds a shared lock rivals look at (rival_slot)."""
	path.parent.mkdir(parents=True, exist_ok=True)
	with open(_runs_waiting(path), "a") as w:
		fcntl.flock(w, fcntl.LOCK_SH)
		with scoring_slot(path):
			fcntl.flock(w, fcntl.LOCK_UN)
			yield


@contextlib.contextmanager
def rival_slot(path):
	"""CTRL-183: the scoring slot for ONE rival stage: every run already waiting goes first."""
	path.parent.mkdir(parents=True, exist_ok=True)
	with open(_runs_waiting(path), "a") as w:
		fcntl.flock(w, fcntl.LOCK_EX)
		fcntl.flock(w, fcntl.LOCK_UN)
	with scoring_slot(path):
		yield
