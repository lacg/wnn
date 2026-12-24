"""How far an experiment is, aggregated over its seeds (CTRL-174, Luiz 21/12): the `progress` and `results` blocks of a flow's
params, which the dashboard draws as 'x of y' bars and one line per arm. Everything is read from what the payload already
holds (run rows, the spec, the rendered all-in table); no metric is computed here.

A part = {label, unit, done, running, failed, total, started_at}: one arm over its seeds, or one step of a pilot.
Labels are the standard tables' row labels ('TWTMMG'), without the bracketed remark.
"""
import re

from wnn.control_bench.crossflow import roster as R

HEADLINE = {"n": "n", "stable %": "stable", "err °": "err", "pos m": "pos", "succ %": "succ"}   # all-in column -> field


def part(label: str, unit: str, done: int, running: int, failed: int, total: int, started_at=None) -> dict:
	return {"label": label, "unit": unit, "done": done, "running": running, "failed": failed, "total": total, "started_at": started_at}


PAPER_ARM = re.compile(r"^ps167_(\w+)_(bin|quad)$")   # the paper set's pairs: one arm in both memory modes


def short_label(arm: str) -> str:
	if m := PAPER_ARM.match(arm):
		return "%s %s" % (m.group(1).upper(), {"bin": "BINARY", "quad": "QUAD"}[m.group(2)])
	return R.label(arm).split(" (")[0]


def planned_pairs(spec: dict) -> set:
	"""{(registry arm, seed)} the spec queues: its explicit queue ('<arm id>:<seed>'), else every arm at every seed."""
	exp, arms = spec.get("experiment", {}), {a["id"]: a["registry_arm"] for a in spec.get("arm", []) if "registry_arm" in a}
	if exp.get("queue"):
		pairs = [q.rsplit(":", 1) for q in exp["queue"]]
		return {(arms[a], int(s)) for a, s in pairs if a in arms and s.isdigit()}
	return {(a, s) for a in arms.values() for s in exp.get("seeds", [])}


def run_states(rows: list) -> dict:
	"""{(arm, seed): status} of each pair's latest attempt that was not voided; a pair with only voided attempts is absent."""
	return {(r["params"]["arm"], r["params"]["seed"]): r["status"] for r in rows if not r["params"]["void"]}


def run_parts(rows: list, arms: list, spec: dict, live: bool) -> list:
	"""One part per arm, counted in seeds. While the experiment flies (live), planned seeds that have not started count in
	the total; once it ended, an arm the spec named but nobody flew (dropped by a ruling) is not shown as missing."""
	states = run_states(rows)
	pairs = set(states) | (planned_pairs(spec or {}) if live else set())
	order = list(dict.fromkeys([a["registry_arm"] for a in arms] + [a["registry_arm"] for a in (spec or {}).get("arm", []) if "registry_arm" in a]))
	return [arm_part(a, pairs, states, rows) for a in order if any(p[0] == a for p in pairs)]


def arm_part(arm: str, pairs: set, states: dict, rows: list) -> dict:
	mine = [states.get(p) for p in pairs if p[0] == arm]
	started = min((r["started_at"] for r in rows if r["params"]["arm"] == arm and r["started_at"]), default=None)
	out = part(short_label(arm), "seeds", mine.count("completed"), mine.count("running"), mine.count("failed"), len(mine), started)
	# per seed, so the dashboard can join the log tags of one story and count a re-flown seed once
	return {**out, "seed_states": {str(s): states.get((a, s), "pending") for a, s in sorted(pairs) if a == arm}}


def headline(doc: dict, arms: list) -> list:
	"""[{arm, n, stable, err, pos, succ}] of this experiment's arms: the all-in SUMMARY table's own cells, verbatim (the first
	'pos m' column = OURS, every episode)."""
	table = next((b for b in doc["blocks"] if b["type"] == "table" and b["title"].startswith("SUMMARY")), None)
	if table is None:
		return []
	at = {f: table["header"].index(c) for c, f in HEADLINE.items() if c in table["header"]}
	mine = {short_label(a["registry_arm"]) for a in arms}   # the table's own row labels
	rows = [r for r in table["rows"] if r[0] in mine and r[at["n"]] != "0"]   # n 0 = no all-in read (VAL probes)
	return [{"arm": r[0], **{f: r[i] for f, i in at.items()}} for r in rows]
