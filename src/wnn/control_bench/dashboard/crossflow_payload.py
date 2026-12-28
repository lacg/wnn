"""The CTRL-172 Crazyflow pilot (C172P) as a POST /api/flows/import payload (CTRL-174): it has no runs.log lines, so its
flow is built from CrossflowPilot. Rows, in this fixed order (the import keys a row on its position):

  the 4 pilot steps  |  one row per G-H1a gate cell (controller x task)  |  one matrix row per controller x task

A row's arm is '<step> <controller> <task>' and its seed the controller's, so the dashboard's queue grid shows one line
per arm x task and one column per seed (an untrained rival sits in s1, the round it flies in; so do the steps).

Results: the rendered readout (crossflow.table --yaml <out>/readout_pilot.yaml), rebuilt by the pilot script after every
seed, as soon as it exists (Luiz 22/12/2026: no sealing). pilot.log lines are rebuilt from an allowlist, never copied whole.
"""
import re
import subprocess

from wnn.control_bench.crossflow import roster as R
from wnn.control_bench.dashboard.crossflow_pilot import PYTEST, STEPS, CrossflowPilot
from wnn.control_bench.dashboard.flow_payload import flow_status
from wnn.control_bench.dashboard.progress import part, short_label
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.yaml_renderer import report_doc
from wnn.io import research_yaml as ry

TAG = "C172P"
STORY = "CTRL-172"
SPEC = "experiments/controller/ctrl172_crossflow.yaml"
SCRIPT = "scripts/ctrl172_pilot_gpu.sh"
READOUT = "readout_pilot.yaml"
STEP_LABEL = {"arm-B": "PID / LQI check", "determinism": "repeat check"}   # plain names for the progress bars
SHOW = {"pending": "queued", "running": "running", "completed": "done", "failed": "FAIL", "cancelled": "stopped"}
STEP_WHAT = {
	"gates": "G-H1a: the production scorer reproduces the standard caches bit for bit, per controller x task",
	"arm-B": "the arm-B gate (amendment A1): PID / LQI through the body-rate path",
	"determinism": "M10: one X1 unit flown twice, every field identical",
	"matrix": "the (cell x controller x task) matrix, 35 TEST units x 100 episodes",
}
FEED = (   # (allowlisted log line, what the feed shows): nothing else of pilot.log is posted
	(re.compile(r"^(\[ctrl172 gpu\] (?:flown commit|done|gates PASS|lane \S+ rc=\d+) .*)$"), r"\1"),
	(re.compile(r"^(\[ctrl172 G-H1a\] \S+ \S+: (?:PASS|FAIL)).*$"), r"\1"),
	(PYTEST, r"[arm-B gate] \1"),
	(re.compile(r"^(\[ctrl172 determinism\] .*?: (?:IDENTICAL|DIFFERS)).*$"), r"\1"),
	(re.compile(r"^(\[ctrl172 score\] \S+ \S+ \S+: \d+/\d+ units to fly).*$"), r"\1"),
)


def pilot_alive() -> bool:
	return subprocess.run(["pgrep", "-f", r"[c]trl172_pilot_gpu\.sh"], capture_output=True).returncode == 0


LAUNCHER = re.compile(r"^\S*bash (?:\S*/)?scripts/ctrl172_pilot_gpu\.sh\b")


def commands() -> list:
	"""The command lines of the launcher's descendants (never another shell that only mentions the same words)."""
	ps = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout.splitlines()
	return descendants([(int(pid), int(ppid), cmd) for pid, ppid, cmd in (line.split(None, 2) for line in ps if len(line.split(None, 2)) == 3)])


def descendants(procs: list) -> list:
	"""procs = [(pid, ppid, command)]"""
	seen, out = {pid for pid, _, cmd in procs if LAUNCHER.match(cmd)}, []
	while new := [(pid, cmd) for pid, ppid, cmd in procs if ppid in seen and pid not in seen]:
		seen |= {pid for pid, _ in new}
		out += [cmd for _, cmd in new]
	return out


def arm_name(arm: str) -> str:
	"""short_label, plus the method where two arms share it ('DWC 2×1024 LUT-6 DAgger' | '... SAC')."""
	method = re.search(r"\((DAgger|SAC)\b", R.label(arm)) if "dwc" in arm else None
	return short_label(arm) + (" " + method.group(1) if method else "")


def row(kind: str, name: str, tag: str, arm: str, seed: int, status: str, message: str, pilot: CrossflowPilot) -> dict:
	"""kind = 'step' | 'gate' (a pre-check, not a flight) | 'matrix': the dashboard words the state from it."""
	return {"name": name, "experiment_type": "controller_run", "status": status, "started_at": None, "ended_at": None,
		"status_message": message, "best_accuracy": None, "extra_metrics": None, "iterations": [], "reports": [],
		"params": {"tag": tag, "arm": arm, "seed": seed, "log_tag": TAG, "abi": pilot.abi, "attempt": 1, "kind": kind, "void": False}}


def cell_row(step: str, controller: str, task: str, status: str, message: str, pilot: CrossflowPilot) -> dict:
	"""One controller x task row; its tag '<controller> <task>' is what the pilot's log lines name."""
	arm, seed = "%s %s %s" % (step, arm_name(R.arm_seed(controller)[0]), task), R.arm_seed(controller)[1] or 1
	return row(step, "%s s%d" % (arm, seed), "%s %s" % (controller, task), arm, seed, status, message, pilot)


def step_message(step: str, pilot: CrossflowPilot) -> str:
	if step == "gates":
		got = [g for g in pilot.gates.values() if g]
		return "%d of %d gate cells decided, %d PASS, %d FAIL" % (len(got), len(pilot.gates), sum(g[0] for g in got), sum(not g[0] for g in got))
	if step == "matrix":
		p = list(pilot.matrix_progress().values())
		return "%d of %d cells flown, %d of %d units" % (
			sum(s == "completed" for s, _, _ in p), len(p), sum(d for _, d, _ in p), sum(u for _, _, u in p))
	return STEP_WHAT[step]


def step_part(step: str, status: str, pilot: CrossflowPilot) -> dict:
	"""The step as a progress part: gates in checks, the matrix in units flown, the others as one step."""
	if step == "gates":
		got = list(pilot.gate_states().values())
		p = part("pre-checks", "checks", got.count("completed"), got.count("running"), got.count("failed"), len(got),
			pilot.started if pilot.one_flight else None)   # separate groups wait for training in between: no pace estimate
		return {**p, "longest_first": pilot.jobs > 1}   # the pool takes the costliest cells first: a pace estimate is an upper bound
	if step == "matrix":
		p = list(pilot.matrix_progress().values())
		return part("flights", "units", sum(d for _, d, _ in p), 0, 0, sum(u for _, _, u in p), pilot.matrix_started())
	return part(STEP_LABEL[step], "step", int(status == "completed"), int(status == "running"), int(status == "failed"), 1)


def step_rows(pilot: CrossflowPilot) -> list:
	states = pilot.step_states()
	rows = [row("step", "step %d: %s" % (i, s), "step %s" % s, "step %d: %s" % (i, s), 1, states[s], step_message(s, pilot), pilot)
		for i, s in enumerate(STEPS, start=1)]
	rows[0]["started_at"] = pilot.started
	rows[0]["reports"] = [{"kind": "scoring", "json": report_doc(gate_table(pilot))}]
	rows[3]["reports"] = [{"kind": "scoring", "json": report_doc(matrix_table(pilot))}]
	return rows


def gate_rows(pilot: CrossflowPilot) -> list:
	states, rows = pilot.gate_states(), []
	for k, t in ordered(pilot, pilot.gates):
		got = pilot.gates[(k, t)]
		r = cell_row("gate", k, t, states[(k, t)], "G-H1a %s" % gate_word(states[(k, t)]), pilot)
		if got:
			r["ended_at"], r["extra_metrics"] = got[1], {"gate": "G-H1a", "gate_verdict": "PASS" if got[0] else "FAIL"}
		rows.append(r)
	return rows


def ordered(pilot: CrossflowPilot, keys) -> list:
	"""(controller, task) keys in the spec's order, arms together: independent of the gate pool's order."""
	ks, ts = list(pilot.spec["controllers"]), list(pilot.spec["tasks"])
	first = {}
	for i, k in enumerate(ks):
		first.setdefault(R.arm_seed(k)[0], i)
	return sorted(keys, key=lambda c: (first[R.arm_seed(c[0])[0]], ts.index(c[1]), ks.index(c[0])))


def gate_word(status: str) -> str:
	return "PASS" if status == "completed" else SHOW[status]


def matrix_rows(pilot: CrossflowPilot) -> list:
	by = {}
	for (cell, k, t), p in pilot.matrix_progress().items():
		by.setdefault((k, t), []).append((cell, *p))
	return [matrix_row(k, t, by[(k, t)], pilot) for k, t in ordered(pilot, by)]


def matrix_row(k: str, t: str, cells: list, pilot: CrossflowPilot) -> dict:
	flown = [c for c, s, _, _ in cells if s == "completed"]
	now = [(c, s) for c, s, _, _ in cells if s in ("running", "cancelled")]
	begun = "running" if pilot.alive else "cancelled"
	status = "completed" if len(flown) == len(cells) else now[0][1] if now else begun if flown else "pending"
	msg = "%d of %d cells flown, %d of %d units%s" % (len(flown), len(cells), sum(c[2] for c in cells),
		sum(c[3] for c in cells), "; now %s" % now[0][0] if now and pilot.alive else "")
	r = cell_row("matrix", k, t, status, msg, pilot)
	r["extra_metrics"] = {"units_done": sum(c[2] for c in cells), "units": sum(c[3] for c in cells)}
	return r


def gate_table(pilot: CrossflowPilot) -> Report:
	"""Controllers on rows, tasks on columns: PASS / FAIL / running / queued."""
	states, tasks = pilot.gate_states(), list(pilot.spec["tasks"])
	ks = list(dict.fromkeys(k for k, _ in ordered(pilot, states)))
	rows = tuple((arm_name(R.arm_seed(k)[0]), str(R.arm_seed(k)[1] or "–"), *(gate_word(states[(k, t)]) for t in tasks)) for k in ks)
	rep = Report("scoring")
	rep.table(TableBlock(style="plain", header=("controller", "seed", *tasks), rows=rows, title="G-H1a gates — " + step_message("gates", pilot)))
	return rep


def matrix_table(pilot: CrossflowPilot) -> Report:
	"""One row per spec cell: progress only."""
	progress, rows = pilot.matrix_progress(), []
	for cell, c in pilot.spec["cells"].items():
		p = [v for key, v in progress.items() if key[0] == cell]
		rows.append((cell, str(c["plant"]), "%d / %d" % (sum(s == "completed" for s, _, _ in p), len(p)),
			"%d / %d" % (sum(d for _, d, _ in p), sum(u for _, _, u in p))))
	rep = Report("scoring")
	rep.table(TableBlock(style="plain", header=("cell", "plant", "controller x task flown", "units flown"), rows=tuple(rows),
		title="Matrix progress", notes=("the cell flying now counts when it ends",)))
	return rep


def feed(pilot: CrossflowPilot) -> list:
	"""pilot.log through the allowlist; the start / done lines carry their time, a gate line its marker's."""
	at = {"[ctrl172 G-H1a] %s %s" % c: g[1] for c, g in pilot.gates.items() if g}
	out = []
	for line in pilot.log.splitlines():
		m, shown = next(((m, s) for rx, s in FEED for m in [rx.match(line)] if m), (None, ""))
		if m:
			text = m.expand(shown)
			ts = pilot.started if " flown commit " in text else pilot.finished if text.startswith("[ctrl172 pilot] done") else None
			out.append({"ts": ts or at.get(text.rsplit(":", 1)[0], ""), "text": text})
	return out


def result_reports(pilot: CrossflowPilot) -> list:
	"""The rendered readout; nothing is computed here."""
	path = pilot.out / READOUT
	if not path.exists():
		return []
	return [{"kind": "allin", "json": ry.load(str(path))["report"]}]


NOTE = "One unit = 100 episodes on one drone. The results are updated after every seed."


def note(pilot: CrossflowPilot) -> str:
	waits = pilot.waits_for()
	return NOTE if waits is None else "Nothing is flying now: waiting for %s to finish training. %s" % (arm_name(waits), NOTE)


def params(pilot: CrossflowPilot) -> dict:
	"""The header lists the 4 steps as arms; the grid adds the gate / matrix arms from the rows."""
	seeds = sorted({R.arm_seed(k)[1] or 1 for k in pilot.spec["controllers"]})
	arms = [{"id": "step %d: %s" % (i, s), "registry_arm": "step %d: %s" % (i, s), "what": STEP_WHAT[s]} for i, s in enumerate(STEPS, start=1)]
	states = pilot.step_states()
	waiting = pilot.waits_for() is not None
	return {"progress": [{**step_part(s, states[s], pilot), "waiting": waiting} for s in STEPS], "results": [], "note": note(pilot), "import_key": TAG, "log_tag": TAG, "story": STORY, "prereg": "docs/ctrl172_prereg.md", "parent_arm": "", "abi": pilot.abi,
		"seeds": seeds, "end_note": "", "arms": arms, "spec_path": SPEC, "flown_commit": pilot.commit, "log_status": pilot.log_status()}


def flow_message(pilot: CrossflowPilot) -> str:
	states = pilot.step_states()
	now = next((s for s in STEPS if states[s] != "completed"), None)
	if now is None:
		return "Crazyflow pilot: all %d steps done" % len(STEPS)
	doing = "waiting for %s to finish training" % arm_name(w) if (w := pilot.waits_for()) else SHOW[states[now]]
	return "Crazyflow pilot (EXPLORATORY, s1-s5): step %d of %d (%s) %s — %s" % (STEPS.index(now) + 1, len(STEPS), now, doing, step_message(now, pilot))


def completed_at(pilot: CrossflowPilot):
	"""None while the pilot runs; else its done line's time, or its newest evidence when it stopped without one."""
	return None if pilot.log_status() == "running" else pilot.finished or pilot.last_event()


def build_pilot_payload(pilot: CrossflowPilot) -> dict:
	p = params(pilot)
	return {"name": "%s %s" % (STORY, TAG), "description": "Crazyflow pilot: our trained controllers flown in another simulator (a rehearsal; the paper's numbers come later, on fresh seeds)",
		"config": {"template": "controller-import", "params": p}, "status": flow_status(p["log_status"]),
		"created_at": pilot.started or pilot.last_event(), "started_at": pilot.started, "completed_at": completed_at(pilot),
		"status_message": flow_message(pilot), "experiments": step_rows(pilot) + gate_rows(pilot) + matrix_rows(pilot),
		"reports": [{"kind": "runs_log", "json": {"lines": feed(pilot)}}] + result_reports(pilot)}


def pilot_payloads(paths: BenchPaths) -> list:
	"""[the C172P payload], or [] on a checkout / host without the pilot. Spec and script = the LIVE checkout's (what flies)."""
	spec, script = paths.live_repo / SPEC, paths.live_repo / SCRIPT
	if not spec.exists() or not script.exists():
		return []
	pilot = CrossflowPilot(spec, script, pilot_alive(), commands())
	return [build_pilot_payload(pilot)] if pilot.log else []
