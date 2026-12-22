"""CrossflowPilot (CTRL-174): how far the CTRL-172 cross-simulator pilot (scripts/ctrl172_pilot.sh) is, for the dashboard.

PROGRESS ONLY. The cross-sim results are SEALED until the pilot's unseal step, so this never opens a run record: not
<out>/sealed/, not the home cells in <out>. It reads the spec, the pilot script (--jobs, ABI), pilot.log, and the gate
markers' ok / commit fields; the matrix progress comes from score.py's 'N/M units to fly' lines alone (the pilot flies the
cells one after the other, so a cell is flown once a later line exists).

States are the dashboard's row statuses: pending | running | completed | failed | cancelled (= the pilot stopped there).
"""
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from wnn.control_bench.crossflow import gh1
from wnn.control_bench.crossflow import score as S
from wnn.io import research_yaml as ry

TS_FMT = "%Y-%m-%dT%H:%M:%SZ"
STEPS = ("gates", "arm-B", "determinism", "matrix", "unseal")   # scripts/ctrl172_pilot.sh, in order
HEAD = re.compile(r"^\[ctrl172 pilot\] flown commit (\w+) .*?(\d\d/\d\d/\d{4} \d\d:\d\d) E[SD]T", re.M)
DONE = re.compile(r"^\[ctrl172 pilot\] done (\d\d/\d\d/\d{4} \d\d:\d\d) E[SD]T", re.M)
PYTEST = re.compile(r"^(?:=+ )?(\d+ (?:passed|failed|error)[^=\n]*? in [\d.]+s)", re.M)
FLY = re.compile(r"^\[ctrl172 score\] (\S+) (\S+) (\S+): (\d+)/(\d+) units to fly", re.M)
SPLIT = "[ctrl172 split] start:"   # scripts/ctrl172_pilot_split.sh: from this line on, several (controller, task) jobs fly at once
JOB_DONE = re.compile(r"^\[ctrl172 split\] job (\S+) (\S+) done ", re.M)
UNSEALED = re.compile(r"^\[ctrl172 unseal\] the matrix is complete; foreign records unsealed", re.M)
JOBS = re.compile(r"crossflow\.gh1 .*--jobs (\d+)")
ABI = re.compile(r"ABI_VERSION == (\d+)")


def eastern_to_utc(text: str) -> str:
	return datetime.strptime(text, "%d/%m/%Y %H:%M").replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc).strftime(TS_FMT)


def mtime_utc(path: Path) -> str:
	return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime(TS_FMT)


class CrossflowPilot:
	def __init__(self, spec_path: Path, script: Path, alive: bool):
		self.spec = ry.load(str(spec_path))
		self.alive = alive                        # the pilot process exists
		self.out = Path(self.spec["out"])
		self.log_path = self.out / "pilot.log"
		self.log = self.log_path.read_text(errors="replace") if self.log_path.exists() else ""
		text = script.read_text()
		self.jobs = int(m.group(1)) if (m := JOBS.search(text)) else 1
		self.abi = int(m.group(1)) if (m := ABI.search(text)) else None
		head = HEAD.search(self.log)
		self.commit = head.group(1) if head else ""
		self.started = eastern_to_utc(head.group(2)) if head else None
		self.gate_order = gh1.cells(self.spec["controllers"], list(self.spec["tasks"]), self.jobs)
		self.gates = {c: self._marker("GH1a__%s__%s" % c) for c in self.gate_order}
		self.determinism = self._marker("determinism")
		self.fly_lines = [(m.group(1), m.group(2), m.group(3), int(m.group(4)), int(m.group(5))) for m in FLY.finditer(self.log)]
		at = self.log.find(SPLIT)
		self.serial_lines = len(self.fly_lines) if at < 0 else len(FLY.findall(self.log[:at]))   # fly lines before the split
		self.jobs_done = {m.groups() for m in JOB_DONE.finditer(self.log)}
		self.unseal_logged = bool(UNSEALED.search(self.log))
		self.finished = eastern_to_utc(m.group(1)) if (m := DONE.search(self.log)) else None

	def _marker(self, name: str):
		"""(ok, written at) of a gate marker of THIS flight, else None (absent, half-written or another commit's)."""
		p = self.out / "gates" / f"{name}.yaml"
		if not p.exists():
			return None
		d = ry.load(str(p))
		if not isinstance(d, dict) or not self.commit or d.get("commit") != self.commit:
			return None
		return bool(d.get("ok")), mtime_utc(p)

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
		if step == "matrix":
			return True if self.unseal_logged or self.finished else None
		return True if self.unseal_logged else None

	def step_states(self) -> dict:
		"""{step: status}: the first undecided step is where the pilot is; everything after it waits."""
		out, open_step = {}, True
		for s in STEPS:
			v = self.step_verdict(s) if open_step else None
			out[s] = "pending" if not open_step else {True: "completed", False: "failed"}.get(v, "running" if self.alive else "cancelled")
			open_step = open_step and v is True
		return out

	# --- gate cells ---

	def gate_states(self) -> dict:
		"""{(controller, task): status}; the pool is first-in first-out, so the first `jobs` undecided cells are running."""
		todo = [c for c, g in self.gates.items() if g is None]
		live = set(todo[: self.jobs]) if self.alive and self.commit else set()
		return {c: ("completed" if g[0] else "failed") if g else "running" if c in live else "pending" for c, g in self.gates.items()}

	# --- matrix ---

	def matrix_cells(self) -> list:
		"""[(cell, controller, task, units)] in flying order (score.run: home cells first, then the sealed foreign ones)."""
		cells = self.spec["cells"]
		order = sorted(cells, key=lambda c: S.is_foreign(cells[c]))
		return [(c, k, t, min(int(cells[c].get("units", len(S.UNITS))), len(S.UNITS)))
			for k in self.spec["controllers"] for t in self.spec["tasks"] for c in order if S.flies(self.spec, c, k)]

	def matrix_started(self):
		"""When the matrix began: the determinism marker (the step before it), once a cell has started; else None."""
		return self.determinism[1] if self.determinism and self.fly_lines else None

	def matrix_progress(self) -> dict:
		"""{(cell, controller, task): (status, units known done, units)}."""
		if self.unseal_logged:   # score.unseal refuses unless every record of the matrix is present
			return {tuple(key): ("completed", units, units) for *key, units in self.matrix_cells()}
		logged = {f[:3]: i for i, f in enumerate(self.fly_lines)}
		return {tuple(key): self._cell_progress(logged.get(tuple(key)), units) for *key, units in self.matrix_cells()}

	def _flown(self, i: int) -> bool:
		"""The cell of fly line i has ended: its (controller, task) job is done or moved on to its next cell; before the
		split one process flew everything, so any later line of that process ends it too."""
		job = self.fly_lines[i][1:3]
		return job in self.jobs_done or i + 1 < self.serial_lines or any(f[1:3] == job for f in self.fly_lines[i + 1:])

	def _cell_progress(self, i, units: int) -> tuple:
		"""One cell from its newest fly line's index i: (cell, controller, task, to fly, units)."""
		if i is None:
			return "pending", 0, units
		f = self.fly_lines[i]
		if f[3] == 0 or self._flown(i):
			return "completed", units, units
		return "running" if self.alive else "cancelled", f[4] - f[3], units

	# --- the flow ---

	def unsealed(self) -> bool:
		"""The unseal step ran AND nothing is left under sealed/: only then may a result be shown."""
		sealed = self.out / "sealed"
		return self.unseal_logged and not (sealed.is_dir() and any(n.endswith(".yaml") for n in os.listdir(sealed)))

	def log_status(self) -> str:
		if self.finished:
			return "completed"
		if self.alive:
			return "running"
		return "failed" if "failed" in [*self.step_states().values(), *self.gate_states().values()] else "cancelled"

	def last_event(self) -> str:
		"""The newest evidence's time (log or marker), so an unchanged pilot re-imports as unchanged."""
		times = [g[1] for g in [*self.gates.values(), self.determinism] if g]
		return max(times + [mtime_utc(self.log_path)])
