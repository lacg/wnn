"""One log tag's history -> the POST /api/flows/import payload (CTRL-124 P1): the flow (story, spec, arms, seeds), one
run row per START attempt with its END metrics, the gen-line iterations and stage table from the .out (Q99 on, D6),
the runs.log feed and the standard tables (all-in, + track under mocap) for this flow's arms plus the spec's parent.

Imported flows are TERMINAL (completed / failed / cancelled): a run still flying shows as a 'running' run row inside
a terminal flow, with the snapshot time in the status message; re-run the importer to refresh (idempotent).
"""
import re
import time
import tomllib

from wnn.control_bench.dashboard import out_tail
from wnn.control_bench.dashboard.run_history import RunAttempt, TagHistory
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.allin_read import build_allin
from wnn.control_bench.tables.json_renderer import render_json
from wnn.control_bench.tables.table_options import TableOptions
from wnn.control_bench.tables.track_read import build_track

FLYING_FRESH_S = 1800        # a run with no END is flying only if its .out was written in the last 30 min
PREREG = re.compile(r"\b(docs/\S+?_prereg\.md)")


def load_specs(paths: BenchPaths) -> dict:
	"""{log tag: (spec path, spec as a dict)} of experiments/controller/*.toml (the spec era, CTRL-108+)."""
	out = {}
	for p in sorted((paths.repo / "experiments" / "controller").glob("*.toml")):
		d = tomllib.loads(p.read_text())
		tag = d.get("experiment", {}).get("log_tag")
		if tag:
			out[tag] = (str(p.relative_to(paths.repo)), d)
	return out


def _void_out(paths: BenchPaths, tag: str) -> bool:
	return (paths.runs / f"{tag}.out.void").exists() or any((paths.runs / "void").glob(f"{tag}.out.*"))


def run_status(run: RunAttempt, last: bool, paths: BenchPaths) -> tuple:
	"""(experiment status, status message) of one attempt."""
	if run.rc == 0:
		return "completed", "END rc=0"
	if run.rc is not None:
		return "failed", "END rc=%d" % run.rc
	if not last:
		return "cancelled", "voided: the run tag was started again later"
	out = paths.run_out(run.tag)
	if _void_out(paths, run.tag) or not out.exists():
		return "cancelled", "no END: voided / stopped"
	if time.time() - out.stat().st_mtime < FLYING_FRESH_S:
		return "running", "flying (no END yet; .out written in the last 30 min)"
	return "cancelled", "no END and a stale .out: stopped"


def run_row(run: RunAttempt, last: bool, gens: bool, paths: BenchPaths) -> dict:
	status, msg = run_status(run, last, paths)
	text = paths.run_out(run.tag).read_text(errors="replace") if last and gens and paths.run_out(run.tag).exists() else ""
	stage = out_tail.stage_table_doc(text) if text else None
	return {"name": "%s s%d%s" % (run.arm, run.seed, " #%d" % run.attempt if run.attempt > 1 else ""),
		"experiment_type": "controller_run", "status": status, "started_at": run.started, "ended_at": run.ended or None,
		"status_message": msg, "best_accuracy": run.metrics.get("stable"),
		"params": {"tag": run.tag, "arm": run.arm, "seed": run.seed, "log_tag": run.log_tag, "abi": run.abi, "what": run.what,
			"attempt": run.attempt, "base_seed": run.base_seed},
		"extra_metrics": {**run.metrics, "rc": run.rc} if run.rc is not None else None,
		"iterations": out_tail.iterations(text, run.started) if text else [],
		"reports": [{"kind": "stage_table", "json": stage}] if stage else []}


def arms_of(h: TagHistory, spec: dict) -> list:
	"""[{id, registry_arm, what}] in first-START order (spec arms carry their spec id)."""
	ids = {a["registry_arm"]: a["id"] for a in (spec or {}).get("arm", [])}
	out = {}
	for r in h.runs:
		out.setdefault(r.arm, {"id": ids.get(r.arm, r.arm), "registry_arm": r.arm, "what": r.what})
	return list(out.values())


def arm_pattern(arm: str) -> str:
	return r"_a[0-9]+_.*_gt_%s_full_s{s}$" % re.escape(arm)


def table_reports(h: TagHistory, arms: list, parent: str, paths: BenchPaths) -> list:
	"""The standard reads for this flow's arms (+ the parent): hold all-in at 10 s (mocap when the arms flew it), and
	the figure-8 track read under mocap. ONE compute path (wnn.control_bench.tables)."""
	mocap = any("_mocap" in r.tag for r in h.runs)
	seeds = sorted({r.seed for r in h.runs})
	labels = [(a["registry_arm"], arm_pattern(a["registry_arm"])) for a in arms]
	if parent and parent not in [a["registry_arm"] for a in arms]:
		labels.append((parent + " (parent)", arm_pattern(parent)))
	o = TableOptions(log=str(paths.runs_log), experiment="all-in", pos_sensor="mocap" if mocap else "",
		arm=tuple("%s=%s" % x for x in labels), seeds=",".join(map(str, seeds)))
	out = [{"kind": "allin", "json": render_json(build_allin(o))}]
	if mocap:
		out.append({"kind": "track", "json": render_json(build_track(TableOptions(log=str(paths.runs_log), experiment="track",
			pos_sensor="mocap")))})
	return out


def flow_status(h: TagHistory, rows: list) -> str:
	if h.stopped():
		return "cancelled"
	done = [r for r in rows if r["status"] in ("completed", "running")]
	return "completed" if done or not rows else "failed"


def status_message(rows: list) -> str:
	n = {s: sum(1 for r in rows if r["status"] == s) for s in ("completed", "failed", "cancelled", "running")}
	# no wall-clock time in it: a re-import of an unchanged runs.log must change nothing
	return "imported from runs.log: %d runs — %d END rc=0, %d failed, %d void/stopped, %d flying" % (
		len(rows), n["completed"], n["failed"], n["cancelled"], n["running"])


def flow_params(h: TagHistory, spec_entry, arms: list) -> dict:
	spec_path, spec = spec_entry or ("", None)
	exp = (spec or {}).get("experiment", {})
	prereg = exp.get("prereg") or next((m.group(1) for _, t in h.lines for m in [PREREG.search(t)] if m), "")
	abis = [r.abi for r in h.runs]
	notes = [r.metrics.get("end_note") for r in h.runs if r.metrics.get("end_note")]
	return {"import_key": h.log_tag, "log_tag": h.log_tag, "story": exp.get("story") or h.story, "prereg": prereg,
		"parent_arm": (spec or {}).get("parent", {}).get("arm", ""), "abi": exp.get("abi") or max(set(abis), key=abis.count),
		"seeds": sorted({r.seed for r in h.runs}), "end_note": exp.get("end_note") or (notes[0] if notes else ""),
		"arms": arms, "spec_path": spec_path, **({"controller_spec": spec} if spec else {})}


def build_payload(h: TagHistory, spec_entry, gens: bool, tables: bool, paths: BenchPaths) -> dict:
	"""gens = parse the .out gen lines of each run tag's final attempt (Q99 on, D6); tables = the standard reads."""
	spec = spec_entry[1] if spec_entry else None
	arms = arms_of(h, spec)
	final = {r.tag: r for r in h.runs}
	rows = [run_row(r, final[r.tag] is r, gens, paths) for r in h.runs]
	params = flow_params(h, spec_entry, arms)
	reports = [{"kind": "runs_log", "json": {"lines": [{"ts": ts, "text": t} for ts, t in h.lines]}}]
	reports += table_reports(h, arms, params["parent_arm"], paths) if tables else []
	name = "%s %s" % (params["story"], h.log_tag) if params["story"] else h.log_tag
	return {"name": name, "description": "controller experiment imported from ctrl48/runs.log (log tag %s)" % h.log_tag,
		"config": {"template": "controller-import", "params": params}, "status": flow_status(h, rows),
		"created_at": h.lines[0][0], "started_at": h.runs[0].started if h.runs else None, "completed_at": h.lines[-1][0],
		"status_message": status_message(rows), "experiments": rows, "reports": reports}
