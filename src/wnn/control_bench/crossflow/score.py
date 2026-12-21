"""CTRL-172 scoring runner: fly a spec's (cell × controller × task × TEST unit) matrix through FlightStackBatch on the
spec's plant, one resumable YAML record per (cell, controller, task, unit). REPORT-ONLY; the pass criteria and their
reduction are pre-registered (docs/ctrl172_prereg.md, DRAFT until experiment-design signs it).

  PYTHONPATH=src <venv-crazyflow>/bin/python -m wnn.control_bench.crossflow.score experiments/controller/ctrl172_crossflow.yaml \\
      [--cells X1,H1] [--controllers k1,k2] [--units N] [--dry-run]

A record holds the stack's raw per-episode outputs (Rust reductions only): episode_scores (trace_score.rs, 8 floats per
episode), track_sinks (ref_table TRACK_SINK per tracking episode), fail_flat ([lost, episodes], track_fail.rs) and
lit_flat (the CTRL-114 literature sink). The standard columns are built from them by the existing summarisers
(wnn.control.tracking.summarize_sink, scoring/lit.py) — never re-derived here. Records go to
<out>/<cell>__<controller>__<task>.yaml (multi-document, one `---` per unit; a unit already present is skipped).
"""
import argparse
import os
import time

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
import numpy as np  # noqa: E402

from wnn.control_bench.crossflow.home_loop import HomePlant, batches, fly  # noqa: E402
from wnn.control_bench.crossflow.stack_call import Task, unit_call  # noqa: E402
from wnn.control_bench.scoring.published import UNITS  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402


def task_of(t: dict) -> Task:
	return Task("hold", seconds=float(t["seconds"])) if t["kind"] == "hold" else Task("fig8", T=float(t["T"]), laps=float(t["laps"]))


def plant_of(kind: str, stack, call):
	if kind == "home":
		return HomePlant(stack)
	if kind == "crazyflow":
		from wnn.control_bench.crossflow.crazyflow_plant import CrazyflowPlant
		from wnn.control_bench.crossflow.smoke import plant_constants
		p = CrazyflowPlant(stack, *plant_constants(call))
		p.arm()
		return p
	raise SystemExit(f"ctrl172 score: unknown plant {kind!r} (home | crazyflow)")


def fly_unit(call, plant_kind: str, n_eps: int, width: int) -> dict:
	"""Every episode of one unit's call, in lockstep batches of `width` worlds; the stack's raw outputs."""
	(stack,) = call.stacks()
	scores, sinks = [], []
	for eps in batches(n_eps, width):
		stack.reset(eps)
		plant = plant_of(plant_kind, stack, call)
		_, s = fly(stack, plant)
		scores.append(s)
		sinks.append(np.asarray(stack.track_sinks(), dtype=np.float64))
	return {"episode_scores": np.concatenate(scores).round(12).tolist(), "track_sinks": np.concatenate(sinks).round(12).tolist(),
	        "fail_flat": [float(v) for v in stack.fail_flat()], "lit_flat": [float(v) for v in stack.lit_flat()]}


def done_units(path: str) -> set:
	return {int(r["unit"]) for r in ry.load_records(path)} if ry.exists(path) else set()


def run_one(spec, cell, k, tn, units, dry):
	c, t = spec["cells"][cell], spec["tasks"][tn]
	units = units[: int(c.get("units", len(units)))]   # a cell may fly fewer units (X0s: 10 x 100 = 1000 episodes)
	path = os.path.join(spec["out"], f"{cell}__{k}__{tn}.yaml")
	todo = [u for u in units if u not in done_units(path)]
	print(f"[ctrl172 score] {cell} {k} {tn}: {len(todo)}/{len(units)} units to fly -> {path}", flush=True)
	if dry:
		return
	alt_i = spec.get("alt_integral", {}).get(k, "off")
	for u in todo:
		t0 = time.time()
		call = unit_call(k, c["cell"], task_of(t), u, alt_i)
		rec = {"cell": cell, "stress_cell": c["cell"], "plant": c["plant"], "controller": k, "task": tn, "unit": u,
		       "alt_integral": alt_i, **fly_unit(call, c["plant"], int(spec["episodes"]), int(spec["width"]))}
		rec["wall_s"] = round(time.time() - t0, 1)
		ry.append_record(path, rec, lock=True)


def main():
	ap = argparse.ArgumentParser(prog="crossflow.score")
	ap.add_argument("spec")
	ap.add_argument("--cells", default=None)
	ap.add_argument("--controllers", default=None)
	ap.add_argument("--tasks", default=None)
	ap.add_argument("--units", type=int, default=None, help="first N TEST units only (a pilot); default all 35")
	ap.add_argument("--dry-run", action="store_true")
	o = ap.parse_args()
	spec = ry.load(o.spec)
	if int(spec["episodes"]) % int(spec["width"]):
		raise SystemExit("ctrl172 score: width must divide episodes (a smaller last batch rebuilds the worlds and drops "
		                 "the cumulative fail / lit sinks)")
	os.makedirs(spec["out"], exist_ok=True)
	pick = lambda arg, all_: list(all_) if arg is None else arg.split(",")
	units = UNITS[: o.units] if o.units else UNITS
	for cell in pick(o.cells, spec["cells"]):
		for k in pick(o.controllers, spec["controllers"]):
			for tn in pick(o.tasks, spec["tasks"]):
				run_one(spec, cell, k, tn, units, o.dry_run)


if __name__ == "__main__":
	main()
