"""CTRL-172 scoring runner: fly a spec's (cell × controller × task × TEST unit) matrix through FlightStackBatch, one
resumable YAML record per (cell, controller, task, unit). REPORT-ONLY; the rules are docs/ctrl172_prereg.md (DRAFT v2).

  PYTHONPATH=src <venv-crazyflow>/bin/python -m wnn.control_bench.crossflow.score <spec> [--controllers k1,k2]
      [--tasks t1,t2] [--units N] [--dry-run]                  fly the matrix (home cells first, then the sealed foreign)
  ... score <spec> --determinism CELL CONTROLLER TASK UNIT [--episodes N]   M10: fly one unit twice, require identity
  ... score <spec> --unseal                                     move the sealed foreign records out, ONLY when complete

Run order (prereg §7, review M7):
  for each (controller, task): every HOME cell (H1, H0s, H0) first; on H1 each unit must pass G-H1b (the stack's
  per-episode outputs == the production scorer's own, re-issued on the same commit); then the FOREIGN cells (X1, X0s,
  X0), which refuse to start unless <out>/gates holds the G-H1a pass for that (controller, task) (gh1.py: the frozen-
  commit production re-score == the standard caches) and the M10 determinism pass. Foreign records are written under
  <out>/sealed/ and only --unseal (every record of the matrix present) moves them where readers look.

A record holds the stack's raw per-episode outputs (Rust reductions) plus measurement-only fields: episode_scores
(trace_score.rs), track_sinks, fail_flat, lit_flat, foreign_tw (the episode's T/W on THEIR plant, controller-independent),
crash (crash_classes.py), alt_steady (signed tail altitude error, m), terminal (truth at the ending act).
"""
import argparse
import glob
import os
import shutil
import time

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
import numpy as np  # noqa: E402

from wnn.control_bench.crossflow import crash_classes as CC  # noqa: E402
from wnn.control_bench.crossflow.home_loop import HomePlant, batches, fly  # noqa: E402
from wnn.control_bench.crossflow.stack_call import Task, set_pos_sensor, unit_call  # noqa: E402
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


def fly_unit(call, plant_kind: str, n_eps: int, width: int, verify: bool = False) -> dict:
	"""Every episode of one unit's call, in lockstep batches of `width` worlds; the stack's raw outputs.
	verify (H1 only): every batch must pass G-H1b, else SystemExit before anything is recorded."""
	from wnn.control_bench.crossflow.crazyflow_plant import foreign_tw
	from wnn.control_bench.crossflow.smoke import plant_constants
	(stack,) = call.stacks()
	m_nom = plant_constants(call)[3]
	acc = {k: [] for k in ("scores", "sinks", "tw", "crash", "alt", "terminal")}
	for eps in batches(n_eps, width):
		stack.reset(eps, keep_rows=verify)
		tw = foreign_tw(stack.episode_plant(), m_nom)
		f = fly(stack, plant_of(plant_kind, stack, call), keep_rows=verify)
		bad = gh1b(call, stack, f, eps, plant_kind) if verify else ""
		if bad:
			raise SystemExit(f"ctrl172 score: G-H1b FAILED ({bad}) — no foreign cell may fly")
		acc["scores"].append(f.scores)
		acc["sinks"].append(np.asarray(stack.track_sinks(), dtype=np.float64))
		acc["tw"].append(tw)
		acc["crash"] += CC.classify(f.scores, f.terminal, float(stack.target_altitude), int(stack.steps))
		acc["alt"].append(f.alt_steady)
		acc["terminal"].append(f.terminal)
	cat = lambda k: np.concatenate(acc[k])
	return {"episode_scores": cat("scores").tolist(), "track_sinks": cat("sinks").tolist(),
	        "fail_flat": [float(v) for v in stack.fail_flat()], "lit_flat": [float(v) for v in stack.lit_flat()],
	        "foreign_tw": cat("tw").tolist(), "crash": acc["crash"], "alt_steady": cat("alt").tolist(),
	        "terminal": cat("terminal").tolist()}


def gh1b(call, stack, f, eps, k: str) -> str:
	"""G-H1b: the stack's H1 per-step trace == the production scorer's own trace of the same episodes (track_trace_out,
	re-issued on the same call), bit for bit — the Python home gate's identity, on every H1 episode. '' = pass."""
	want = np.asarray(call.trace(eps), dtype=np.float64)
	if f.rows.size != want.size or f.rows.size == 0:
		return f"{k}: stack trace {f.rows.size} floats vs scorer {want.size}"
	diff = np.flatnonzero(f.rows.view(np.uint64) != want.view(np.uint64))
	tr = int(stack.TRACE_ROW)
	return "" if diff.size == 0 else f"{k}: episodes {eps[0]}..{eps[-1]} first diff row {diff[0] // tr} col {diff[0] % tr}"


def paths(spec, cell, k, tn, foreign):
	d = os.path.join(spec["out"], "sealed") if foreign else spec["out"]
	return os.path.join(d, f"{cell}__{k}__{tn}.yaml")


def done_units(path: str) -> set:
	return {int(r["unit"]) for r in ry.load_records(path)} if ry.exists(path) else set()


def gate_ok(spec, name: str) -> bool:
	p = os.path.join(spec["out"], "gates", f"{name}.yaml")
	return ry.exists(p) and bool(ry.load(p).get("ok"))


def fly_cell(spec, cell, k, tn, units, dry):
	c, t = spec["cells"][cell], spec["tasks"][tn]
	foreign = c["plant"] != "home"
	units = units[: int(c.get("units", len(units)))]
	path = paths(spec, cell, k, tn, foreign)
	todo = [u for u in units if u not in done_units(path)]
	print(f"[ctrl172 score] {cell} {k} {tn}: {len(todo)}/{len(units)} units to fly -> {path}", flush=True)
	if dry or not todo:
		return
	if foreign and not (gate_ok(spec, f"GH1a__{k}__{tn}") and gate_ok(spec, "determinism")):
		raise SystemExit(f"ctrl172 score: {cell} {k} {tn} refused — the G-H1a pass for ({k}, {tn}) and the M10 "
		                 f"determinism pass must be in {spec['out']}/gates first (prereg §7)")
	os.makedirs(os.path.dirname(path), exist_ok=True)
	alt_i = spec.get("alt_integral", {}).get(k, "off")
	for u in todo:
		t0 = time.time()
		call = unit_call(k, c["cell"], task_of(t), u, alt_i, bool(c.get("clean", False)))
		rec = {"cell": cell, "stress_cell": c["cell"], "clean": bool(c.get("clean", False)), "plant": c["plant"],
		       "controller": k, "task": tn, "unit": u, "alt_integral": alt_i,
		       **fly_unit(call, c["plant"], int(spec["episodes"]), int(spec["width"]), verify=(cell == "H1"))}
		if cell == "H1":
			rec["gh1b"] = "pass"
		rec["wall_s"] = round(time.time() - t0, 1)
		ry.append_record(path, rec, lock=True)


def run(spec, o):
	pick = lambda arg, all_: list(all_) if arg is None else arg.split(",")
	units = UNITS[: o.units] if o.units else UNITS
	home = [c for c, v in spec["cells"].items() if v["plant"] == "home"]
	foreign = [c for c, v in spec["cells"].items() if v["plant"] != "home"]
	for k in pick(o.controllers, spec["controllers"]):
		for tn in pick(o.tasks, spec["tasks"]):
			for cell in home + foreign:   # H first, then the sealed X (review M7)
				fly_cell(spec, cell, k, tn, units, o.dry_run)


def determinism(spec, cell, k, tn, unit, n_eps):
	"""M10: fly one unit's episodes twice through fresh stacks and plants; every record field must be identical."""
	if int(unit) not in UNITS:
		raise SystemExit(f"ctrl172 determinism: unit {unit} is not a TEST unit (UNITS[0] = {UNITS[0]})")
	c, t = spec["cells"][cell], spec["tasks"][tn]
	alt_i = spec.get("alt_integral", {}).get(k, "off")
	recs = []
	for _ in range(2):
		call = unit_call(k, c["cell"], task_of(t), int(unit), alt_i, bool(c.get("clean", False)))
		recs.append(fly_unit(call, c["plant"], n_eps, n_eps))
	diff = [key for key in recs[0] if ry.dumps(recs[0][key]) != ry.dumps(recs[1][key])]
	verdict = {"ok": not diff, "cell": cell, "controller": k, "task": tn, "unit": int(unit), "episodes": n_eps,
	           "differs": diff}
	print(f"[ctrl172 determinism] {cell} {k} {tn} u{unit} x{n_eps}: {'IDENTICAL' if not diff else 'DIFFERS ' + str(diff)}", flush=True)
	return verdict


def unseal(spec):
	"""Move <out>/sealed/* to <out> only when every (cell, controller, task, unit) record of the matrix is present."""
	missing = []
	for cell, c in spec["cells"].items():
		units = UNITS[: int(c.get("units", len(UNITS)))]
		for k in spec["controllers"]:
			for tn in spec["tasks"]:
				have = done_units(paths(spec, cell, k, tn, c["plant"] != "home"))
				missing += [(cell, k, tn, u) for u in units if u not in have]
	if missing:
		raise SystemExit(f"ctrl172 unseal refused: {len(missing)} records missing (first {missing[:3]})")
	for p in glob.glob(os.path.join(spec["out"], "sealed", "*.yaml")):
		shutil.move(p, os.path.join(spec["out"], os.path.basename(p)))
	print("[ctrl172 unseal] the matrix is complete; foreign records unsealed", flush=True)


def main():
	ap = argparse.ArgumentParser(prog="crossflow.score")
	ap.add_argument("spec")
	ap.add_argument("--controllers", default=None)
	ap.add_argument("--tasks", default=None)
	ap.add_argument("--units", type=int, default=None, help="first N TEST units only (a pilot, still sealed)")
	ap.add_argument("--dry-run", action="store_true")
	ap.add_argument("--determinism", nargs=4, metavar=("CELL", "CONTROLLER", "TASK", "UNIT"), default=None)
	ap.add_argument("--episodes", type=int, default=None, help="--determinism: episodes (default: the spec's)")
	ap.add_argument("--unseal", action="store_true")
	o = ap.parse_args()
	spec = ry.load(o.spec)
	if int(spec["episodes"]) % int(spec["width"]):
		raise SystemExit("ctrl172 score: width must divide episodes (a smaller last batch rebuilds the worlds and drops "
		                 "the cumulative fail / lit sinks)")
	set_pos_sensor(str(spec.get("pos_sensor", "")))
	os.makedirs(os.path.join(spec["out"], "gates"), exist_ok=True)
	if o.unseal:
		return unseal(spec)
	if o.determinism:
		v = determinism(spec, *o.determinism, o.episodes or int(spec["episodes"]))
		if (o.episodes or int(spec["episodes"])) == int(spec["episodes"]):   # only the full-unit check is THE gate
			ry.dump(v, os.path.join(spec["out"], "gates", "determinism.yaml"))
		raise SystemExit(0 if v["ok"] else 2)
	run(spec, o)


if __name__ == "__main__":
	main()
