"""CrossflowPilot (CTRL-174): how far the CTRL-172 cross-simulator pilot (scripts/ctrl172_pilot_gpu.sh) is, for the dashboard.

PROGRESS ONLY: this never opens a run record (they are large; the results come from the rendered readout). It reads the spec, the pilot script (--jobs, ABI), pilot.log, and the gate
markers' ok / commit fields; the matrix progress comes from score.py's 'N/M units to fly' lines alone: each lane log
(<out>/lanes/*.log) is one process flying its cells one after the other, so a cell is flown once a later line of the same
lane exists or the lane ended with rc=0. Controllers may fly group by group (prereg amendment A3): each group logs its own
flown commit, and a gate marker counts when any flown commit wrote it.

States are the dashboard's row statuses: pending | running | completed | failed | cancelled (= the pilot stopped there).
"""
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from wnn.control_bench.crossflow import gh1
from wnn.control_bench.crossflow import roster as R
from wnn.control_bench.crossflow import score as S
from wnn.io import research_yaml as ry

TS_FMT = "%Y-%m-%dT%H:%M:%SZ"
STEPS = ("gates", "arm-B", "determinism", "matrix")   # scripts/ctrl172_pilot_gpu.sh, in order
HEAD = re.compile(r"^\[ctrl172 gpu\] flown commit (\w+) .*?(\d\d/\d\d/\d{4} \d\d:\d\d):\d\d E[SD]T", re.M)
DONE = re.compile(r"^\[ctrl172 gpu\] done (\d\d/\d\d/\d{4} \d\d:\d\d):\d\d E[SD]T", re.M)
LANE_DONE = re.compile(r"^\[ctrl172 gpu\] lane (\S+) rc=0 ", re.M)
PYTEST = re.compile(r"^(?:=+ )?(\d+ (?:passed|failed|error)[^=\n]*? in [\d.]+s)", re.M)
FLY = re.compile(r"^\[ctrl172 score\] (\S+) (\S+) (\S+): (\d+)/(\d+) units to fly", re.M)
JOBS = re.compile(r"crossflow\.gh1 .*--jobs (\d+)")
ABI = re.compile(r"ABI_VERSION == (\d+)")
# the processes the launcher starts for a group; when none is alive it only waits for the next group's training
WORK = re.compile(r"-m wnn\.control_bench\.crossflow\.(?:gh1|score|table)\b|ctrl176_rescore\.sh|test_ctrl172_arm_b")
GH1 = re.compile(r"-m wnn\.control_bench\.crossflow\.gh1\b(?:.*? --controllers (\S+))?")


def eastern_to_utc(text: str) -> str:
	return datetime.strptime(text, "%d/%m/%Y %H:%M").replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc).strftime(TS_FMT)


def mtime_utc(path: Path) -> str:
	return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime(TS_FMT)


class CrossflowPilot:
	def __init__(self, spec_path: Path, script: Path, alive: bool, commands: list):
		"""commands = the command lines of the launcher's child processes: what it is really doing now."""
		self.spec = ry.load(str(spec_path))
		self.alive = alive                        # the pilot process exists
		self.busy = alive and any(WORK.search(c) for c in commands)
		gh1_runs = [m for c in commands for m in [GH1.search(c)] if m] if alive else []
		self.checking = {k for m in gh1_runs for k in (m.group(1).split(",") if m.group(1) else self.spec["controllers"])}
		self.out = Path(self.spec["out"])
		self.log_path = self.out / "pilot.log"
		self.log = self.log_path.read_text(errors="replace") if self.log_path.exists() else ""
		text = script.read_text()
		self.jobs = int(m.group(1)) if (m := JOBS.search(text)) else 1
		self.abi = int(m.group(1)) if (m := ABI.search(text)) else None
		heads = list(HEAD.finditer(self.log))
		self.commits = {h.group(1) for h in heads}
		self.commit = heads[-1].group(1) if heads else ""
		self.started = eastern_to_utc(heads[0].group(2)) if heads else None
		self.one_flight = len(heads) == 1
		self.gate_order = gh1.cells(self.spec["controllers"], list(self.spec["tasks"]), self.jobs)
		self.gates = {c: self._marker("GH1a__%s__%s" % c) for c in self.gate_order}
		self.determinism = self._marker("determinism")
		self.flights = self._lane_flights()
		done = DONE.search(self.log, heads[-1].end()) if heads else None   # of the newest flight
		self.finished = eastern_to_utc(done.group(1)) if done else None

	def _marker(self, name: str):
		"""(ok, written at) of a gate marker of THIS flight, else None (absent, half-written or another commit's)."""
		p = self.out / "gates" / f"{name}.yaml"
		if not p.exists():
			return None
		d = ry.load(str(p))
		if not isinstance(d, dict) or d.get("commit") not in self.commits:
			return None
		return bool(d.get("ok")), mtime_utc(p)

	def _lane_flights(self) -> dict:
		"""{(cell, controller, task): (units to fly, units, ended)} from every lane log's newest line of each cell."""
		done, out = set(LANE_DONE.findall(self.log)), {}
		for p in sorted((self.out / "lanes").glob("*.log")):
			lines = FLY.findall(p.read_text(errors="replace"))
			for i, (cell, controller, task, todo, units) in enumerate(lines):
				out[(cell, controller, task)] = (int(todo), int(units), p.stem in done or i + 1 < len(lines))
		return out

	# --- steps ---

	def step_verdict(self, step: str):
		"""True = done, False = failed, None = not decided yet; from that step's own evidence."""
		if step == "gates":
			got = list(self.gates.values())
			return None if any(g is None for g in got) else all(g[0] for g in got)
		if step == "arm-B":
			m = PYTEST.search(self.log)
			return None if m is None else not re.search(r"failed|error", m.group(1))
		if step == "determinism":
			return None if self.determinism is None else self.determinism[0]
		return True if self.finished else None

	def step_states(self) -> dict:
		"""{step: status}: the first undecided step is where the pilot is, and so is the matrix once a cell has flown (a later
		group's gates run while earlier groups are on record); other undecided steps wait."""
		out, open_step, here = {}, True, "running" if self.alive else "cancelled"
		for s in STEPS:
			v = self.step_verdict(s)
			at = here if open_step or (s == "matrix" and self.flights) else "pending"
			out[s] = {True: "completed", False: "failed"}.get(v, at)
			open_step = open_step and v is True
		return out

	# --- gate cells ---

	def gate_states(self) -> dict:
		"""{(controller, task): status}; the pool is first-in first-out, so the first `jobs` undecided cells of the controllers
		being checked right now are running; without a check process none is (CTRL-179)."""
		todo = [c for c, g in self.gates.items() if g is None and c[0] in self.checking]
		live = set(todo[: self.jobs])
		return {c: ("completed" if g[0] else "failed") if g else "running" if c in live else "pending" for c, g in self.gates.items()}

	def waits_for(self):
		"""The arm whose training the launcher waits for: the first one with no check on record, while nothing works; else None."""
		if not self.alive or self.busy or self.finished:
			return None
		checked = {c for (c, _), g in self.gates.items() if g}
		return next((R.arm_seed(c)[0] for c in self.spec["controllers"] if c not in checked and any(k == c for k, _ in self.gates)), None)

	# --- matrix ---

	def matrix_cells(self) -> list:
		"""[(cell, controller, task, units)] in flying order (score.run: home cells first, then the foreign ones)."""
		cells = self.spec["cells"]
		order = sorted(cells, key=lambda c: S.is_foreign(cells[c]))
		return [(c, k, t, min(int(cells[c].get("units", len(S.UNITS))), len(S.UNITS)))
			for k in self.spec["controllers"] for t in self.spec["tasks"] for c in order if S.flies(self.spec, c, k)]

	def matrix_started(self):
		"""When the matrix began: the determinism marker (the step before it), once a cell has started; else None. None too
		when groups flew separately: their waits for training would make any pace estimate wrong."""
		return self.determinism[1] if self.determinism and self.flights and self.one_flight else None

	def matrix_progress(self) -> dict:
		"""{(cell, controller, task): (status, units known done, units)}."""
		return {tuple(key): self._cell_progress(self.flights.get(tuple(key)), units) for *key, units in self.matrix_cells()}

	def _cell_progress(self, flight, units: int) -> tuple:
		"""One cell from its lane's newest line: (status, units known done, units)."""
		if flight is None:
			return "pending", 0, units
		todo, logged_units, ended = flight
		if todo == 0 or ended:
			return "completed", units, units
		return "running" if self.alive else "cancelled", logged_units - todo, units

	# --- the flow ---

	def log_status(self) -> str:
		if self.finished:
			return "completed"
		if self.alive:
			return "running"
		return "failed" if "failed" in [*self.step_states().values(), *self.gate_states().values()] else "cancelled"

	def last_event(self) -> str:
		"""The newest evidence's time (log or marker), so an unchanged pilot re-imports as unchanged."""
		times = [g[1] for g in [*self.gates.values(), self.determinism] if g]
		return max(times + [mtime_utc(p) for p in [self.log_path, *(self.out / "lanes").glob("*.log")]])
