"""The experiments decided but not launched (planned.yaml) as the global 'planned' report (CTRL-174): each one's progress
parts at 0, counted from its own spec. An experiment whose log tag already has runs.log lines is a flow, not planned."""
import tomllib
from pathlib import Path

from wnn.control_bench.dashboard import progress
from wnn.io import research_yaml as ry

PLANNED = Path(__file__).with_name("planned.yaml")


def rival_jobs(spec: dict) -> int:
	"""Every [[rival]] row flies at its own seeds, else at the experiment's."""
	seeds = spec.get("experiment", {}).get("seeds", [])
	return sum(len(r.get("seeds", seeds)) for r in spec.get("rival", []))


def planned_entry(entry: dict, spec: dict) -> dict:
	parts, n = progress.run_parts([], [], spec, True), rival_jobs(spec)
	if n:
		parts.append(progress.part("rivals (training and picks)", "jobs", 0, 0, 0, n))
	exp = spec["experiment"]
	return {"story": exp["story"], "log_tag": exp["log_tag"], "title": entry["title"], "waits_for": entry["waits_for"], "progress": parts}


def build_planned(started: set, repo: Path, listing: Path = PLANNED) -> dict:
	"""started = the log tags runs.log knows. A listed spec that is nowhere on disk is an error, never a silent gap."""
	out = []
	for e in ry.load(str(listing)):
		path = next((repo / s for s in e["spec"] if (repo / s).exists()), None)
		if path is None:
			raise FileNotFoundError("planned experiment '%s': none of its specs exist: %s" % (e["title"], e["spec"]))
		spec = tomllib.loads(path.read_text())
		if spec["experiment"]["log_tag"] not in started:
			out.append(planned_entry(e, spec))
	return {"kind": "planned", "blocks": [], "experiments": out}
