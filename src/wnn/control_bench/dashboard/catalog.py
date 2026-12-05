"""The controller catalog (CTRL-124): every registry arm with its seeds, each seed's resolved tag, its runs.log state and
wall, from the ONE registry resolver (RunRegistry) + runs.log. Stored as the global flow_report kind 'catalog' (the P2
planning form picks a parent from it). A table document plus the raw `arms` list."""
import re

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.registry.run_registry import RunRegistry
from wnn.control_bench.tables.json_renderer import render_json
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.run_index import parse_log
from wnn.control_bench.tables.table_block import TableBlock

HEAD = ("arm", "ABI", "seeds done", "seeds registered", "mean wall min", "tag pattern")


def _abi(tag: str):
	m = re.search(r"_a(\d+)_", tag or "")
	return int(m.group(1)) if m else None


def arm_entry(arm: str, a: dict, reg: RunRegistry, log: tuple) -> dict:
	ends, starts, minutes = log
	seeds = []
	for s in a["seeds"]:
		tag = reg.tag(arm, s)
		state = "done" if tag in ends else ("started" if tag in starts else "–")
		seeds.append({"seed": s, "tag": tag, "state": state, "wall_min": minutes.get(tag), "abi": _abi(tag)})
	walls = [x["wall_min"] for x in seeds if x["wall_min"] is not None]
	return {"arm": arm, "tag_pattern": a["tag"], "abi": _abi(a["tag"]), "seeds": seeds,
		"seeds_done": [x["seed"] for x in seeds if x["state"] == "done"], "mean_wall_min": sum(walls) / len(walls) if walls else None}


def build_catalog(paths: BenchPaths = None) -> dict:
	P = paths or BenchPaths.from_env()
	reg = RunRegistry(P.registry)
	log = parse_log(P.runs_log.read_text(errors="replace").splitlines())
	arms = [arm_entry(arm, a, reg, log) for arm, a in reg.arms().items() if a["tag"]]
	rows = tuple((e["arm"], str(e["abi"] or "?"), ",".join(map(str, e["seeds_done"])) or "–",
		",".join(str(x["seed"]) for x in e["seeds"]), "–" if e["mean_wall_min"] is None else "%.0f" % e["mean_wall_min"],
		e["tag_pattern"]) for e in arms)
	report = Report("catalog")
	report.table(TableBlock(style="plain", header=HEAD, rows=rows, title="Controller catalog — registry arms (runs.jsonl) x runs.log",
		notes=("seeds done = END rc=0 in runs.log; wall = START→END minutes",)))
	return {**render_json(report), "arms": arms}
