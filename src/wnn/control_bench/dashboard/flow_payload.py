"""One log tag's history -> the POST /api/flows/import payload (CTRL-124 P1): the flow (story, spec, arms, seeds), one
run row per START attempt with its END metrics, the gen-line iterations and stage table from the .out (Q99 on, D6),
the runs.log feed and the standard tables (all-in, + track under mocap) for this flow's arms plus the spec's parent.

Imported flows are TERMINAL (completed / failed / cancelled): a run still flying shows as a 'running' run row inside
a terminal flow, and the flow has no completed time until its queue ends; re-run the importer to refresh (idempotent).
"""
import os
import re
import time
import tomllib
from contextlib import contextmanager

from wnn.control_bench.crossflow import roster as R
from wnn.control_bench.dashboard import out_tail, progress
from wnn.control_bench.dashboard.queue_driver import driver_alive
from wnn.control_bench.dashboard.run_history import RunAttempt, TagHistory
from wnn.control_bench.dashboard.teacher_free_reads import TeacherFreeReads, without_val
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.allin_read import build_allin
from wnn.control_bench.tables.yaml_renderer import report_doc
from wnn.control_bench.tables.table_options import TableOptions
from wnn.control_bench.tables.track_read import build_track

FLYING_FRESH_S = 1800        # a run with no END is flying only if its .out was written in the last 30 min
RESCORE_ABI = 117             # CTRL-176: from this ABI on every read (WNN, references, rivals) lives in the re-score caches the tick reads
TEACHER_FREE_TAG = re.compile(r"^ctrl(\d{3})[a-z]")
RW_ITERATION = re.compile(r"\[rw\] it (\d+):")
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


def run_out(tag: str, paths: BenchPaths):
	"""A run's .out: ctrl48/ for the phased_ga runs, the story's own dir for the teacher-free ones ('ctrl170r3q_s1')."""
	m = TEACHER_FREE_TAG.match(tag)
	return paths.story_dir("CTRL-" + m.group(1)) / f"{tag}.out" if m else paths.run_out(tag)


def _void_out(paths: BenchPaths, tag: str) -> bool:
	return (paths.runs / f"{tag}.out.void").exists() or any((paths.runs / "void").glob(f"{tag}.out.*"))


def run_status(run: RunAttempt, last: bool, paths: BenchPaths) -> tuple:
	"""(experiment status, status message) of one attempt. A VOID line wins over its rc (a voided attempt is void,
	not failed); the run rows show 'cancelled' as void."""
	end = "RECALC-END" if run.kind == "recalc" else "END"
	if run.void:
		return "cancelled", run.void
	if run.rc == 0:
		return "completed", "%s rc=0" % end
	if run.rc is not None:
		return "failed", "%s rc=%d" % (end, run.rc)
	if not last:
		return "cancelled", "voided: the run tag was started again later"
	return _open_status(run, paths)


def _open_status(run: RunAttempt, paths: BenchPaths) -> tuple:
	"""The latest attempt without an END: flying while its .out is fresh (the .out.void of an EARLIER attempt of the same
	tag says nothing about this one), else voided / stopped."""
	out = run_out(run.tag, paths)
	if out.exists() and time.time() - out.stat().st_mtime < FLYING_FRESH_S:
		return "running", "flying (no END yet; .out written in the last 30 min)"
	if _void_out(paths, run.tag) or not out.exists():
		return "cancelled", "no END: voided / stopped"
	return "cancelled", "no END and a stale .out: stopped"


def scoring_doc(run: RunAttempt):
	"""The run's --score-run lines (TRACK / ALLIN / PROBE / SAT .. SCORE-RUN-END) as a text document, else None."""
	if not run.scoring:
		return None
	return {"kind": "scoring", "blocks": [{"type": "text", "text": "%s  %s" % (ts, t.split(" ", 1)[1])} for ts, t in run.scoring]}


def is_teacher_free(h: TagHistory) -> bool:
	return bool(h.runs) and all(TEACHER_FREE_TAG.match(r.tag) for r in h.runs)


def run_metrics(run: RunAttempt, paths: BenchPaths, reads: TeacherFreeReads) -> dict:
	"""The run row's END numbers: a house run's END line, a teacher-free run's TEST read (its END line holds VAL gate numbers)."""
	return reads.run_metrics(run, run_out(run.tag, paths)) if TEACHER_FREE_TAG.match(run.tag) else run.metrics


def run_row(run: RunAttempt, last: bool, gens: bool, paths: BenchPaths, reads: TeacherFreeReads) -> dict:
	status, msg = run_status(run, last, paths)
	text = paths.run_out(run.tag).read_text(errors="replace") if last and gens and paths.run_out(run.tag).exists() else ""
	stage = out_tail.stage_table_doc(text) if text else None
	scoring = reads.run_report(run) if TEACHER_FREE_TAG.match(run.tag) else scoring_doc(run)
	metrics = run_metrics(run, paths, reads) if run.rc is not None else {}
	reports = [{"kind": "stage_table", "json": stage}] if stage else []
	reports += [{"kind": "scoring", "json": scoring}] if scoring else []
	return {"name": "%s s%d%s" % (run.arm, run.seed, " #%d" % run.attempt if run.attempt > 1 else ""),
		"experiment_type": "controller_run", "status": status, "started_at": run.started, "ended_at": run.ended or None,
		"status_message": msg, "best_accuracy": metrics.get("stable"),
		"params": {"tag": run.tag, "arm": run.arm, "seed": run.seed, "log_tag": run.log_tag, "abi": run.abi, "what": run.what,
			"attempt": run.attempt, "base_seed": run.base_seed, "kind": run.kind, "void": bool(run.void)},
		"extra_metrics": {**metrics, "rc": run.rc} if run.rc is not None else None,
		"iterations": out_tail.iterations(text, run.started) if text else [],
		"reports": reports}


def arms_of(h: TagHistory, spec: dict) -> list:
	"""[{id, registry_arm, what}] in first-START order (spec arms carry their spec id)."""
	ids = {a["registry_arm"]: a["id"] for a in (spec or {}).get("arm", [])}
	out = {}
	for r in h.runs:
		out.setdefault(r.arm, {"id": ids.get(r.arm, r.arm), "registry_arm": r.arm, "what": r.what})
	return list(out.values())


PARENT = " (parent)"


def arm_pattern(arm: str) -> str:
	return r"_a[0-9]+_.*_gt_%s_full_s{s}$" % re.escape(arm)


def pos_sensor_of(h: TagHistory, spec: dict) -> str:
	"""The position sensor of the standard reads: the spec's own [scoring] pos_sensor, else mocap when a run tag says so."""
	return (spec or {}).get("scoring", {}).get("pos_sensor", "") or ("mocap" if any("_mocap" in r.tag for r in h.runs) else "")


@contextmanager
def score_caches(abi: int, paths: BenchPaths):
	"""The score caches of this flow's ABI while its tables are built (scripts/ctrl_tick_table.sh reads the same ones); a caller's
	own ALLIN_DATA / TRACK_DATA wins."""
	new = {} if (abi or 0) < RESCORE_ABI else {k: str(paths.logs / "ctrl176" / d) for k, d in (("ALLIN_DATA", "allin"), ("TRACK_DATA", "track"))
		if not os.environ.get(k)}
	os.environ.update(new)
	try:
		yield
	finally:
		for k in new:
			del os.environ[k]


def without_unread_parent(doc: dict) -> dict:
	"""The hold read without the parent's row when that arm has no score in these caches (the paper set's recipe parent)."""
	for b in doc["blocks"]:
		if b["type"] == "table" and b["title"].startswith("SUMMARY"):
			gone = [i for i, r in enumerate(b["rows"]) if r[0].endswith(PARENT) and r[1] == "0"]
			b["rows"] = [r for i, r in enumerate(b["rows"]) if i not in gone]
			b["row_kinds"] = [k for i, k in enumerate(b["row_kinds"]) if i not in gone]
			b["rules"] = [s - sum(1 for i in gone if i < s) for s in b["rules"]]
	return doc


def named_like_the_hold_table(doc: dict, arms: list) -> dict:
	"""The track read with this flow's own arms under the hold table's labels ('PAPER TWTMMG QUAD (CTRL-167) μn=4' -> 'TWTMMG QUAD μn=4')."""
	short = {R.label(a["registry_arm"]): progress.short_label(a["registry_arm"]) for a in arms if progress.PAPER_ARM.match(a["registry_arm"])}
	for b in doc["blocks"]:
		for r in b.get("rows", ()):
			lab, mu, n = r[0].partition(" μn=")
			r[0] = short.get(lab, lab) + mu + n
	return doc


def table_reports(h: TagHistory, arms: list, parent: str, story_seeds: set, paths: BenchPaths, spec: dict = None) -> list:
	"""The standard reads for this flow's arms (+ the parent) over every seed the STORY flew (s1-s3 and their s4, s5 extension
	are two log tags of one experiment; the read is the mean over all of them): hold all-in at 10 s (mocap when the arms flew it), and
	the figure-8 track read under mocap. ONE compute path (wnn.control_bench.tables)."""
	sensor = pos_sensor_of(h, spec)
	seeds = sorted(story_seeds | {r.seed for r in h.runs})
	labels = [(progress.short_label(a["registry_arm"]), arm_pattern(a["registry_arm"])) for a in arms]
	if parent and parent not in [a["registry_arm"] for a in arms]:
		labels.append((progress.short_label(parent) + PARENT, arm_pattern(parent)))
	o = TableOptions(log=str(paths.runs_log), experiment="all-in", pos_sensor=sensor,
		arm=tuple("%s=%s" % x for x in labels), seeds=",".join(map(str, seeds)))
	out = [{"kind": "allin", "json": without_unread_parent(report_doc(build_allin(o)))}]
	if sensor:
		out.append({"kind": "track", "json": named_like_the_hold_table(report_doc(build_track(TableOptions(log=str(paths.runs_log),
			experiment="track", pos_sensor=sensor))), arms)})
	return out


def teacher_free_reports(h: TagHistory, arms: list, params: dict, reads: TeacherFreeReads) -> list:
	"""A teacher-free flow's one report: its arms in the one controller table's layout, and its runs."""
	return [{"kind": "allin", "json": reads.flow_report(h, arms, params["parent_arm"], params["log_status"] == "running")}]


def log_status(h: TagHistory, rows: list, alive: bool) -> str:
	"""The experiment's status as runs.log reads it: running while a run flies or its driver is alive (between two runs, or
	scoring the last one); voided attempts never decide it."""
	live = [r for r in rows if not r["params"]["void"]]
	if h.stopped():
		return "cancelled"
	if alive or any(r["status"] == "running" for r in live):
		return "running"
	if rows and not live:
		return "cancelled"
	return "completed" if not live or any(r["status"] == "completed" for r in live) else "failed"


def flow_status(log: str) -> str:
	"""The STORED flow status is terminal (POST /api/flows/import refuses others): a flows row reading 'running' would be
	re-queued by the stale-flow reapers and block worker_swap.py's idle check. A flying experiment is stored 'completed'
	and the dashboard shows params.log_status."""
	return "completed" if log == "running" else log


def completed_at(h: TagHistory, log: str, alive: bool):
	"""The queue's last runs.log line once it ended; None while it is open (a stopped queue's driver may still be finishing a run)."""
	return None if alive or log == "running" else h.lines[-1][0]


def status_message(rows: list) -> str:
	n = {s: sum(1 for r in rows if r["status"] == s) for s in ("completed", "failed", "cancelled", "running")}
	# no wall-clock time in it: a re-import of an unchanged runs.log must change nothing
	return "imported from runs.log: %d runs — %d END rc=0, %d failed, %d void/stopped, %d flying" % (
		len(rows), n["completed"], n["failed"], n["cancelled"], n["running"])


def end_note(h: TagHistory, exp: dict) -> str:
	"""The label of the flow's END numbers: a re-pick's when every END is a re-pick's TEST read (C121Q), else the
	spec's, else the first run's."""
	done = [r for r in h.runs if r.rc == 0]
	if done and all(r.kind == "recalc" for r in done):
		return done[0].metrics["end_note"]
	notes = [r.metrics.get("end_note") for r in h.runs if r.metrics.get("end_note")]
	return exp.get("end_note") or (notes[0] if notes else "")


def flow_params(h: TagHistory, spec_entry, arms: list) -> dict:
	spec_path, spec = spec_entry or ("", None)
	exp = (spec or {}).get("experiment", {})
	prereg = exp.get("prereg") or next((m.group(1) for _, t in h.lines for m in [PREREG.search(t)] if m), "")
	abis = [r.abi for r in h.runs]
	return {"import_key": h.log_tag, "log_tag": h.log_tag, "story": story_of(h, spec_entry), "prereg": prereg,
		"parent_arm": (spec or {}).get("parent", {}).get("arm", ""), "abi": exp.get("abi") or max(set(abis), key=abis.count),
		"seeds": sorted({r.seed for r in h.runs}), "end_note": end_note(h, exp),
		"arms": arms, "spec_path": spec_path, **({"controller_spec": spec} if spec else {})}


def story_of(h: TagHistory, spec_entry) -> str:
	return (spec_entry[1] if spec_entry else {}).get("experiment", {}).get("story") or h.story


def flying_note(rows: list, paths: BenchPaths) -> str:
	"""How far the runs flying now are ('TWTMMG BINARY s1: generation 9 of 15 done'): the bars count whole seeds only (CTRL-179)."""
	return " · ".join("%s s%d: %s" % (progress.short_label(r["params"]["arm"]), r["params"]["seed"], generation(r["params"]["tag"], paths))
		for r in rows if r["status"] == "running")


def generation(tag: str, paths: BenchPaths) -> str:
	out = run_out(tag, paths)
	text = out.read_text(errors="replace") if out.exists() else ""
	if TEACHER_FREE_TAG.match(tag):
		its = RW_ITERATION.findall(text)
		return "iteration %s done" % its[-1] if its else "no iteration done yet"
	gens = out_tail.gen_rows(text)
	return "generation %d of %d done" % (gens[-1]["gen"], gens[-1]["gens"]) if gens else "no generation done yet"


def build_payload(h: TagHistory, spec_entry, gens: bool, tables: bool, paths: BenchPaths, story_seeds: set = frozenset(),
		reads: TeacherFreeReads = None) -> dict:
	"""story_seeds = every seed flown under this story (all its log tags). gens = parse the .out gen lines of each run tag's final attempt (Q99 on, D6); tables = the standard reads;
	reads = the teacher-free TEST reads, shared by the flows of one importer pass."""
	reads = reads or TeacherFreeReads(paths)
	spec = spec_entry[1] if spec_entry else None
	arms = arms_of(h, spec)
	final = {r.tag: r for r in h.runs}
	rows = [run_row(r, final[r.tag] is r, gens, paths, reads) for r in h.runs]
	alive = driver_alive(h)
	params = {**flow_params(h, spec_entry, arms), "log_status": log_status(h, rows, alive)}
	reports = [{"kind": "runs_log", "json": {"lines": [{"ts": ts, "text": without_val(t)} for ts, t in h.lines]}}]
	free = is_teacher_free(h)
	if free:
		params["end_note"] = reads.missing(h, arms, params["log_status"] == "running") or reads.end_note(h.runs)
	with score_caches(RESCORE_ABI if free else params["abi"], paths):
		docs = [] if not tables else teacher_free_reports(h, arms, params, reads) if free else table_reports(h, arms, params["parent_arm"], story_seeds, paths, spec)
	params["progress"] = progress.run_parts(rows, arms, spec, params["log_status"] == "running")
	flying = flying_note(rows, paths)
	if flying:
		params["note"] = "Flying now: %s. A seed counts as done when its run ends." % flying
	params["results"] = [] if not docs else reads.headline(arms, progress.short_label) if free else progress.headline(docs[0]["json"], arms)
	reports += docs
	name = "%s %s" % (params["story"], h.log_tag) if params["story"] else h.log_tag
	return {"name": name, "description": "controller experiment imported from ctrl48/runs.log (log tag %s)" % h.log_tag,
		"config": {"template": "controller-import", "params": params}, "status": flow_status(params["log_status"]),
		"created_at": h.lines[0][0], "started_at": h.runs[0].started if h.runs else None, "completed_at": completed_at(h, params["log_status"], alive),
		"status_message": status_message(rows), "experiments": rows, "reports": reports}
