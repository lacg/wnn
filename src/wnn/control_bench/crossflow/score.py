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
crash (crash_classes.py), alt_steady (signed tail altitude error, m), terminal (truth at the ending act), backend (what
flew it: python | metal | cpu).
"""
import argparse
import glob
import os
import shutil
import time

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
import numpy as np  # noqa: E402

from wnn.control_bench.crossflow import crash_classes as CC  # noqa: E402
from wnn.control_bench.crossflow.fast_cell import GATE_EPS, FastCell, gate_diffs  # noqa: E402
from wnn.control_bench.crossflow.home_loop import HomePlant, batches, fly  # noqa: E402
from wnn.control_bench.crossflow.stack_call import PROBE_ROWS, Task, ids, set_pos_sensor, unit_call  # noqa: E402
from wnn.control_bench.scoring.published import UNITS  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402



def task_of(t: dict) -> Task:
	return Task("hold", seconds=float(t["seconds"])) if t["kind"] == "hold" else Task("fig8", T=float(t["T"]), laps=float(t["laps"]))


HOME_PLANTS = ("home", "home_h2")
FOREIGN_PLANTS = ("crazyflow", "crazyflow_rate", "crazyflow_rate_shipped", "crazyflow_mellinger")


def plant_of(kind: str, stack, call):
	"""The stepping plant of a cell's `plant` kind (home_loop.py protocol), armed on the stack's current batch."""
	from wnn.control_bench.crossflow.smoke import plant_constants
	if kind == "home":
		return HomePlant(stack)
	if kind == "home_h2":
		from wnn.control_bench.crossflow.h2_plant import H2Plant
		return H2Plant(stack, plant_constants(call)[4], call_rotor_drag(call))
	if kind not in FOREIGN_PLANTS:
		raise SystemExit(f"ctrl172 score: unknown plant {kind!r} ({' | '.join(HOME_PLANTS + FOREIGN_PLANTS)})")
	p = foreign_class(kind)(stack, *plant_constants(call))
	p.arm()
	return p


def foreign_class(kind: str):
	"""arm A (crazyflow), arm B (crazyflow_rate: their Mellinger rate loop with kR = ki_m = 0, amendment A1;
	crazyflow_rate_shipped: the same loop as shipped, XB1s), their Mellinger (crazyflow_mellinger)."""
	if kind == "crazyflow_rate_shipped":
		from wnn.control_bench.crossflow.crazyflow_rate_shipped_plant import CrazyflowRateShippedPlant
		return CrazyflowRateShippedPlant
	if kind == "crazyflow":
		from wnn.control_bench.crossflow.crazyflow_plant import CrazyflowPlant
		return CrazyflowPlant
	if kind == "crazyflow_rate":
		from wnn.control_bench.crossflow.crazyflow_rate_plant import CrazyflowRatePlant
		return CrazyflowRatePlant
	from wnn.control_bench.crossflow.crazyflow_mellinger_plant import CrazyflowMellingerPlant
	return CrazyflowMellingerPlant


def call_rotor_drag(call) -> float:
	"""The rotor drag k_d (1/s) the call's plant flies (both scorers' `rotor_drag` kwarg)."""
	from wnn.control_bench.scoring.gates import bound
	return float(bound(call.real, call.args, call.kwargs)["rotor_drag"])


def sensing_of(c: dict) -> str:
	"""A spec cell's sensing: `sensing:` (ours | perfect | clean); the v2 spelling `clean: true` = clean."""
	if "sensing" in c and "clean" in c:
		raise SystemExit("ctrl172 score: a cell sets both `sensing` and `clean`")
	return str(c.get("sensing", "clean" if c.get("clean") else "ours"))


def is_foreign(c: dict) -> bool:
	return c["plant"] not in HOME_PLANTS


def fly_unit(call, plant_kind: str, n_eps: int, width: int, verify: bool = False) -> dict:
	"""Every episode of one unit's call, in lockstep batches of `width` worlds; the stack's raw outputs.
	verify (H1 only): every batch must pass G-H1b, else SystemExit before anything is recorded."""
	from wnn.control_bench.crossflow.crazyflow_plant import foreign_tw
	from wnn.control_bench.crossflow.smoke import plant_constants
	(stack,) = call.stacks()
	m_nom = plant_constants(call)[3]
	acc = {k: [] for k in ("scores", "sinks", "tw", "crash", "alt", "terminal", "fail_ep", "lit_ep")}
	for eps in batches(n_eps, width):
		f0, l0 = per_world_sums(stack)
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
		f1, l1 = per_world_sums(stack)
		acc["fail_ep"].append(f1 - (f0 if f0.shape == f1.shape else 0.0))
		acc["lit_ep"].append(l1 - (l0 if l0.shape == l1.shape else 0.0))
	cat = lambda k: np.concatenate(acc[k])
	return {"episode_scores": cat("scores").tolist(), "track_sinks": cat("sinks").tolist(),
	        "fail_flat": [float(v) for v in stack.fail_flat()], "lit_flat": [float(v) for v in stack.lit_flat()],
	        "foreign_tw": cat("tw").tolist(), "crash": acc["crash"], "alt_steady": cat("alt").tolist(),
	        "terminal": cat("terminal").tolist(), "fail_episodes": cat("fail_ep").tolist(),
	        "lit_episodes": cat("lit_ep").tolist()}


def per_world_sums(stack):
	"""(fail [n, 2], lit [n, LIT_FLOATS]) per world, cumulative (FlightStackBatch.fail_per_world / lit_per_world); a batch's
	per-episode values are the difference across it (one world flies one episode per batch). Empty before the first reset."""
	n = int(stack.num_worlds)
	f = np.asarray(stack.fail_per_world(), dtype=np.float64).reshape(n, 2)
	lit = np.asarray(stack.lit_per_world(), dtype=np.float64).reshape(n, int(stack.LIT_FLOATS))
	return f, lit


def gh1b(call, stack, f, eps, k: str) -> str:
	"""G-H1b: the stack's H1 per-step trace == the production scorer's own trace of the same episodes (track_trace_out,
	re-issued on the same call), bit for bit — the Python home gate's identity, on every H1 episode. '' = pass."""
	want = np.asarray(call.trace(eps), dtype=np.float64)
	if f.rows.size != want.size or f.rows.size == 0:
		return f"{k}: stack trace {f.rows.size} floats vs scorer {want.size}"
	diff = np.flatnonzero(f.rows.view(np.uint64) != want.view(np.uint64))
	tr = int(stack.TRACE_ROW)
	return "" if diff.size == 0 else f"{k}: episodes {eps[0]}..{eps[-1]} first diff row {diff[0] // tr} col {diff[0] % tr}"


ARM_B_PLANTS = ("crazyflow_rate", "crazyflow_rate_shipped")


def is_arm_b(c: dict) -> bool:
	"""Arm B hands the stack's rate setpoint to THEIR rate loop (the motor-level rivals fly their CTBR cascade)."""
	return c["plant"] in ARM_B_PLANTS


def rival_law(call):
	"""[law, ctbr hold] a rival stack flew (e.g. ['lqi lag12', 1]: which LQI design flew arm B); None for WNN / MLP."""
	(stack,) = call.stacks()
	r = stack.rival_law()
	return None if r is None else [str(r[0]), int(r[1])]


def gh1b_applies(c: dict) -> bool:
	"""G-H1b (stack == the scorer's own trace) runs on every cell the production scorer itself can fly: OUR plant, unscaled
	(H1, H1p, H0s, H0). H2's rescaled plant has no scorer twin."""
	return c["plant"] == "home"


def paths(spec, cell, k, tn, foreign):
	d = os.path.join(spec["out"], "sealed") if foreign else spec["out"]
	return os.path.join(d, f"{cell}__{k}__{tn}.yaml")


def done_units(path: str) -> set:
	return {int(r["unit"]) for r in ry.load_records(path)} if ry.exists(path) else set()


def gate_ok(spec, name: str) -> bool:
	p = os.path.join(spec["out"], "gates", f"{name}.yaml")
	return ry.exists(p) and bool(ry.load(p).get("ok"))


def fly_cell(spec, cell, k, tn, units, dry, fast=None):
	c, t = spec["cells"][cell], spec["tasks"][tn]
	foreign = is_foreign(c)
	units = units[: int(c.get("units", len(units)))]
	path = paths(spec, cell, k, tn, foreign)
	todo = [u for u in units if u not in done_units(path)]
	print(f"[ctrl172 score] {cell} {k} {tn}: {len(todo)}/{len(units)} units to fly -> {path}", flush=True)
	if dry or not todo:
		return
	ck = MELLINGER_PASSENGER if k == MELLINGER else k
	if foreign and not (gate_ok(spec, f"GH1a__{ck}__{tn}") and gate_ok(spec, "determinism")):
		raise SystemExit(f"ctrl172 score: {cell} {k} {tn} refused — the G-H1a pass for ({k}, {tn}) and the M10 "
		                 f"determinism pass must be in {spec['out']}/gates first (prereg §7)")
	os.makedirs(os.path.dirname(path), exist_ok=True)
	alt_i = spec.get("alt_integral", {}).get(k, "off")
	if fast is not None and fast.flies(c["plant"]):
		return fly_cell_fast(cell, c, k, ck, tn, task_of(t), todo, alt_i, path, fast)
	for u in todo:
		t0 = time.time()
		call = unit_call(ck, c["cell"], task_of(t), u, alt_i, sensing_of(c), arm_b=is_arm_b(c))
		rec = {**record_head(call, cell, c, k, tn, u, alt_i), "backend": "python",
		       **fly_unit(call, c["plant"], int(spec["episodes"]), int(spec["width"]), verify=gh1b_applies(c))}
		if gh1b_applies(c):
			rec["gh1b"] = "pass"
		rec["wall_s"] = round(time.time() - t0, 1)
		ry.append_record(path, rec, lock=True)


def record_head(call, cell: str, c: dict, k: str, tn: str, u: int, alt_i: str) -> dict:
	"""What identifies one unit's record."""
	return {"rival_law": rival_law(call), "cell": cell, "stress_cell": c["cell"], "sensing": sensing_of(c), "plant": c["plant"],
	        "airframe": "cf21B_crazyflow" if c["plant"] == "home_h2" else None, "commit": commit(),
	        "controller": k, "task": tn, "unit": u, "alt_integral": alt_i}


def fly_cell_fast(cell, c, k, ck, tn, task, todo, alt_i, path, fast):
	"""fly_cell through fast_cell.py (CTRL-175): all the units in one go, the home gate on the first, the same records."""
	t0 = time.time()
	calls = [unit_call(ck, c["cell"], task, u, alt_i, sensing_of(c), arm_b=is_arm_b(c), published=fast.published) for u in todo]
	flown = fast.fly(ck, c["plant"], calls, call_rotor_drag)
	if not is_foreign(c):
		home_gate(calls[0], c, flown[0], f"{cell} {k} {tn} u{todo[0]}")
	wall = round((time.time() - t0) / len(todo), 1)
	for u, call, f in zip(todo, calls, flown):
		gate = {"gh1b": f"cell gate: u{todo[0]}, first {GATE_EPS} episodes == the per-step loop"} if gh1b_applies(c) else {}
		ry.append_record(path, {**record_head(call, cell, c, k, tn, u, alt_i), **f, **gate, "wall_s": wall}, lock=True)


def home_gate(call, c, fast: dict, what: str):
	"""The fast record's first GATE_EPS episodes == the per-step loop's (itself under G-H1b where it applies), or stop."""
	loop = fly_unit(call, c["plant"], GATE_EPS, GATE_EPS, verify=gh1b_applies(c))
	bad = gate_diffs(fast, loop)
	if bad:
		raise SystemExit(f"ctrl172 score: {what}: the fast path differs from the per-step loop in {bad}; nothing recorded")


def run(spec, o):
	pick = lambda arg, all_: list(all_) if arg is None else arg.split(",")
	units = UNITS[: o.units] if o.units else UNITS
	home = [c for c, v in spec["cells"].items() if not is_foreign(v)]
	foreign = [c for c, v in spec["cells"].items() if is_foreign(v)]
	fast = None if o.backend == "python" else FastCell(o.backend, (*ids.RIVAL_IDS, *PROBE_ROWS))
	pick_cells = None if o.cells is None else set(o.cells.split(","))
	for k in pick(o.controllers, spec["controllers"]):
		for tn in pick(o.tasks, spec["tasks"]):
			for cell in home + foreign:   # H first, then the sealed X (review M7)
				if (pick_cells is None or cell in pick_cells) and flies(spec, cell, k):
					fly_cell(spec, cell, k, tn, units, o.dry_run, fast)


def flies(spec, cell: str, k: str) -> bool:
	"""A cell flies every spec controller unless it lists its own (`controllers:`, e.g. XM0 / XM1p = mellinger only)."""
	c = spec["cells"][cell]
	if c.get("hold"):   # a HELD cell (e.g. XB1 pending a prereg amendment) flies nothing until the hold is lifted
		return False
	own = c.get("controllers")
	return k in own if own else k != MELLINGER


# Their Mellinger (XM0 / XM1p) is measured through a passenger stack of this rival's call (crazyflow_mellinger_plant.py).
MELLINGER = "mellinger"
MELLINGER_PASSENGER = "pid"


FLOWN_PATHS = (":/src", ":/experiments/controller", ":/scripts/ctrl172_pilot_gpu.sh")


def commit() -> str:
	"""The code commit flying (prereg §2: the flown commit is written into every gate marker and record)."""
	import subprocess
	here = os.path.dirname(os.path.abspath(__file__))
	# the last commit that touched the FLOWN paths, not HEAD: a docs-only commit on main during the pilot (tick STATE,
	# Plane notes) must not change the commit the records carry
	r = subprocess.run(["git", "-C", here, "log", "-1", "--format=%H", "--", *FLOWN_PATHS], capture_output=True, text=True,
		check=True)
	# dirty = the FLOWN paths only (src, the specs, the runbook): an unrelated local edit elsewhere in the checkout does
	# not change what flies (the same scope as scripts/ctrl172_pilot_gpu.sh's clean-tree check)
	dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--untracked-files=no", "--", *FLOWN_PATHS],
		capture_output=True, text=True, check=True)
	return r.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


def determinism(spec, cell, k, tn, unit, n_eps):
	"""M10: fly one unit's episodes twice through fresh stacks and plants; every record field must be identical."""
	if int(unit) not in UNITS:
		raise SystemExit(f"ctrl172 determinism: unit {unit} is not a TEST unit (UNITS[0] = {UNITS[0]})")
	c, t = spec["cells"][cell], spec["tasks"][tn]
	alt_i = spec.get("alt_integral", {}).get(k, "off")
	recs = []
	for _ in range(2):
		call = unit_call(k, c["cell"], task_of(t), int(unit), alt_i, sensing_of(c))
		recs.append(fly_unit(call, c["plant"], n_eps, n_eps))
	diff = [key for key in recs[0] if ry.dumps(recs[0][key]) != ry.dumps(recs[1][key])]
	verdict = {"ok": not diff, "cell": cell, "controller": k, "task": tn, "unit": int(unit), "episodes": n_eps,
	           "differs": diff, "commit": commit()}
	print(f"[ctrl172 determinism] {cell} {k} {tn} u{unit} x{n_eps}: {'IDENTICAL' if not diff else 'DIFFERS ' + str(diff)}", flush=True)
	return verdict


def unseal(spec):
	"""Move <out>/sealed/* to <out> only when every (cell, controller, task, unit) record of the matrix is present."""
	missing = []
	for cell, c in spec["cells"].items():
		units = UNITS[: int(c.get("units", len(UNITS)))]
		for k in spec["controllers"]:
			for tn in spec["tasks"]:
				if not flies(spec, cell, k):
					continue
				have = done_units(paths(spec, cell, k, tn, is_foreign(c)))
				missing += [(cell, k, tn, u) for u in units if u not in have]
	held = [cell for cell, c in spec["cells"].items() if c.get("hold")]
	if held:   # a held cell's records (none fly while held) stay sealed; it unseals in its own pass once it flies
		print(f"[ctrl172 unseal] held cells excluded from the completeness check: {held}", flush=True)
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
	ap.add_argument("--cells", default=None, help="only these spec cells (comma list)")
	ap.add_argument("--units", type=int, default=None, help="first N TEST units only (a pilot, still sealed)")
	ap.add_argument("--backend", choices=("python", "metal", "cpu"), default="python",
		help="python: the per-step loop (JAX plant). metal | cpu: whole units inside Rust (CTRL-175, fast_cell.py)")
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
