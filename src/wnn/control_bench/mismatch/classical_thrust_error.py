"""CTRL-215 (docs/ctrl215_classical_thrust_error.md): the classical rows on the standard TEST with the random hover thrust error R3-B carries: the hover
command a row assumes is multiplied by the same (1 + c) in the same flight (controller/hover_error.rs; needs the wheel in site215_hover_error). REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.classical_thrust_error factors          gate (b): c == R3-B's, per drone and flight
  ... motors                          gate (c): the first command moves by c h sqrt(n/g)
  ... one  --row pidabp --task 3.5    gate (a): the error armed with c = 0 repeats the published flights; written as <row>__one__<task>
  ... read --row pidabp --task 3.5    the read, once; refused until every gate has passed

The scorer calls are the production ones (crossflow/stack_call.py), the columns the standard attitude readers' own functions. Exit 2 = a gate failed.
"""
import argparse
import dataclasses as dc
import functools
import inspect
import os
import time
from pathlib import Path

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

from wnn.control_bench.mismatch import plan  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

TASKS = ("hold", "15", "5.5", "3.5")
CONDITIONS = ("one", "error")
COMMAND_ULP = 1.2e-7   # the motor command is an f32 below 1


@dc.dataclass(frozen=True)
class Row:
	id: str         # the scorer call (stack_call.unit_call)
	label: str      # the one table's row
	hold: str       # its published hold read and figure-8 reads, below the controller logs
	fig8: str


ROWS = (Row("mpcofB88", "MPCOF tuned", "ctrl176/allin/mpcofBt", "ctrl176/track/mpcofB"), Row("pidabp", "PID + tilt correction", "ctrl204/test/allin/pidabp", "ctrl204/test/track/pidabp"),
	Row("fgeo", "Geometric tuned", "ctrl204/test/allin/fgeo", "ctrl204/test/track/fgeo"))


def row_of(k: str) -> Row:
	return {r.id: r for r in ROWS}[k]


def logs() -> Path:
	return Path(plan.BenchPaths.from_env().logs)


def out_dir() -> Path:
	return Path(os.environ.get("CTRL215_DATA") or logs() / "ctrl215")


def read_path(k: str, condition: str, task: str) -> Path:
	return out_dir() / "reads" / f"{k}__{condition}__{task}.yaml"


def published_path(row: Row, task: str) -> Path:
	if task == "hold":
		return logs() / f"{row.hold}+ai-pi__all{plan.SENSOR}__10s.yaml"
	return logs() / f"{row.fig8}__track_all{plan.SENSOR}+ai-pi_fig8_T{task}.yaml"


def task_of(task: str):
	from wnn.control_bench.crossflow import stack_call as SC
	return SC.Task("hold", seconds=10.0) if task == "hold" else SC.Task("fig8", T=float(task), laps=4.0)


def named(call) -> dict:
	return dict(inspect.signature(call.real).bind(*call.args, **call.kwargs).arguments)


def erred(call, condition: str):
	"""The published call with the error armed; `one` = every c is 0."""
	extra = {"hover_thrust_error": True}
	if condition == "one":
		extra["s1_collective_frac"] = [0.0] * len(named(call)["s1_collective_frac"])
	return dc.replace(call, kwargs={**call.kwargs, **extra})


def row_call(k: str, task: str, unit: int):
	from wnn.control_bench.crossflow import stack_call as SC
	return SC.unit_call(k, "all", task_of(task), unit, alt_integral="pi")


def fly_hold(call) -> dict:
	"""One drone's hold: the position numbers of long_score.score_rival and the level columns of level_attitude."""
	from wnn.control_bench.scoring import level_attitude as LA
	steps = int(named(call)["steps"])
	lost, lit = [], []
	row = call.reissue({"fail_out": lost, "lit_out": lit})
	w = LA.window(LA.fly(call, True, steps), LA.fly(call, True, LA.window_start(steps)), steps, LA.window_start(steps))
	return dict(lost=int(lost[0]), pos=float(row[4]), alt=float(row[3]), **w)


def fly_fig8(call) -> tuple:
	"""(one drone's figure-8 numbers, its flight-by-flight sink)."""
	from wnn.control.tracking import summarize_sink
	from wnn.control_bench.scoring import path_attitude as PA
	sink, tilt, heading = PA.fly_unit(call, True)
	s = summarize_sink(sink)
	return dict(lost=int(s["fails"]), rmse3=float(s["rmse3"]), tilt=tilt, heading=heading), sink


def pooled_hold(units: list) -> dict:
	n, diverged = sum(u["episodes"] for u in units), sum(u["diverged"] for u in units)
	mean = {k: sum(u[k] for u in units) / len(units) for k in ("pos", "alt", "tilt", "heading")}
	return dict(episodes=n, lost=sum(u["lost"] for u in units), fails=sum(u["fails"] for u in units), err=sum(u["err_sum"] for u in units) / (n - diverged), **mean)


def pooled_fig8(units: list, sinks: list) -> dict:
	from wnn.control.tracking import summarize_sink
	s = summarize_sink([x for k in sinks for x in k])
	return dict(episodes=s["episodes"], lost=s["fails"], **{k: s[k] for k in ("rmse3", "rmse_xy", "med3", "max3")}, tilt=sum(u["tilt"] for u in units) / len(units),
		heading=sum(u["heading"] for u in units) / len(units))


def fly(k: str, condition: str, task: str) -> dict:
	from wnn.control_bench.scoring.published import UNITS
	import numpy as np
	import ram_controller
	t0, units, sinks, fracs = time.time(), [], [], []
	for unit in UNITS:
		call = erred(row_call(k, task, unit), condition)
		fracs.append(list(named(call)["s1_collective_frac"]))
		if task == "hold":
			units.append(fly_hold(call))
		else:
			u, sink = fly_fig8(call)
			units.append(u)
			sinks.append(sink)
	path = read_path(k, condition, task)
	path.parent.mkdir(parents=True, exist_ok=True)
	np.savez(str(path)[:-5] + ".npz", frac=np.array(fracs), sink=np.array(sinks))
	total = pooled_hold(units) if task == "hold" else pooled_fig8(units, sinks)
	out = dict(controller=k, condition=condition, task=task, split="TEST", unit_seeds=list(UNITS), **total, per_unit=units, wall_s=round(time.time() - t0, 1), abi=int(ram_controller.ABI_VERSION))
	ry.dump(out, path)
	return out


def differs_hold(row: Row, got: dict) -> list:
	"""What gate (a) did not repeat of the published hold: the level columns to the last bit, and the per-drone file where there is one."""
	import numpy as np
	from wnn.control_bench.scoring.level_attitude import moved
	path = published_path(row, "hold")
	stored, level = ry.load(path), ry.load(path.parent / "level_attitude" / path.name)
	bad = [k for k in ("episodes", "fails", "err", "tilt", "heading") if got[k] != level[k]]
	bad += [] if got["lost"] == stored["track_fail"] else ["lost"]
	n_succ, pos_succ = sum(u["n_succ"] for u in got["per_unit"]), sum(u["pos_succ"] for u in got["per_unit"])
	bad += moved(stored, n_succ, pos_succ)
	npz = str(path)[:-5] + ".npz"
	if os.path.exists(npz):
		old = np.load(npz)["units"]
		bad += [name for name, column in (("lost", 9), ("pos", 8)) if [u[name] for u in got["per_unit"]] != old[:, column].tolist()]
	elif row.id != "mpcofB88":
		bad.append("no per-drone file")
	return bad


def differs_fig8(row: Row, task: str, got: dict) -> list:
	import numpy as np
	path = published_path(row, task)
	stored, att = ry.load(path), ry.load(path.parent / "path_attitude" / path.name)
	bad = [] if [[u["tilt"], u["heading"]] for u in got["per_unit"]] == att["per_unit"] else ["attitude per drone"]
	bad += [k for k in ("fails", "episodes") if stored[k] != got["lost" if k == "fails" else k]]
	if row.id != "mpcofB88":
		return bad + [k for k in ("rmse3", "rmse_xy", "med3", "max3") if stored[k] != got[k]]
	flights = np.fromfile(str(path.parent / "fixtures" / f"all_fig8_T{task}_ai-pi" / "sink_rowB88.f64"))
	mine = np.load(str(read_path(row.id, "one", task))[:-5] + ".npz")["sink"].ravel()
	return bad + ([] if np.array_equal(flights, mine, equal_nan=True) else ["flight by flight"])


def passed(gate: str) -> Path:
	return out_dir() / "gates" / gate


def settle(gate: str, bad: list, text: str) -> None:
	print(f"[ctrl215] GATE {gate}: {'IDENTICAL' if not bad else 'FAILED ' + str(bad)} | {text}", flush=True)
	if bad:
		raise SystemExit(2)
	passed(gate).parent.mkdir(parents=True, exist_ok=True)
	passed(gate).touch()


def gate_one(k: str, task: str) -> None:
	got, row = fly(k, "one", task), row_of(k)
	settle(f"one_{k}_{task}", differs_hold(row, got) if task == "hold" else differs_fig8(row, task, got), f"factor 1 against the published TEST read: {got['lost']} of {got['episodes']} lost, {got['wall_s']} s")


def r3_call(task: str, unit: int):
	"""R3-B's own production call (CTRL-196 arm A s1); nothing is flown."""
	from wnn.control_bench.crossflow import stack_call as SC
	return SC.wnn_call("r3b", "all", task_of(task), unit, published=r3_loader())


@functools.lru_cache(maxsize=1)
def r3_loader():
	from wnn.control_bench.scoring.path_attitude import teacher_free_loader
	return teacher_free_loader({"artifact": plan.artifact(plan.arm_of("ctrl196"), 1)})


def gate_factors() -> None:
	from wnn.control_bench.scoring.published import UNITS
	bad, seen = [], []
	for task in TASKS:
		for unit in UNITS:
			r3 = [float(x) for x in named(r3_call(task, unit))["ep_collective_frac"]]
			for row in ROWS:
				mine = [float(x) for x in named(erred(row_call(row.id, task, unit), "error"))["s1_collective_frac"]]
				bad += [] if mine == r3 and len(r3) == 100 else [(row.id, task, unit)]
			seen += r3
			if task in ("hold", "3.5") and unit in UNITS[:2]:
				print(f"[ctrl215] {task} drone {unit} flights 0 to 4: R3-B {[round(1 + x, 6) for x in r3[:5]]} | {ROWS[-1].id} {[round(1 + x, 6) for x in mine[:5]]}", flush=True)
	settle("factors", bad, f"{len(seen)} flights x {len(ROWS)} rows, 1 + c from {1 + min(seen):.4f} to {1 + max(seen):.4f}")


def first_commands(call) -> list:
	"""The four commands of the first physical step of flights 0 to 3 (track_trace.rs columns 20 to 23)."""
	from ram_controller import TRACK_TRACE_ROW
	rows = []
	call.real(**{**named(call), "steps": 20, "track": None, "track_trace_out": rows, "track_trace_eps": [0, 1, 2, 3]})
	return [rows[i * 20 * TRACK_TRACE_ROW + 20:i * 20 * TRACK_TRACE_ROW + 24] + [rows[i * 20 * TRACK_TRACE_ROW + 30]] for i in range(4)]


def lean(old: list, new: list, c: float) -> tuple:
	"""(sqrt(n/g) = shift / (c h), its rounding error) from the motors that reached no limit; None when they did not all move by the same amount."""
	moved = [b - a for a, b in zip(old[:4], new[:4]) if 0.0 < a < 1.0 and 0.0 < b < 1.0]
	if not moved or max(moved) - min(moved) > 2 * COMMAND_ULP:
		return None, None
	return sum(moved) / len(moved) / (c * old[4]), 2 * COMMAND_ULP / abs(c * old[4])


def gate_motors() -> None:
	"""The shift is c h sqrt(n/g): the same on every free motor, sqrt(n/g) the same number under another c (-c/2), and exactly 1 for MPCOF's level hold."""
	from wnn.control_bench.scoring.published import UNITS
	bad = []
	for row in ROWS:
		call = row_call(row.id, "hold", UNITS[0])
		c = named(call)["s1_collective_frac"]
		half = dc.replace(call, kwargs={**call.kwargs, "s1_collective_frac": [-x / 2 for x in c]})
		for ep, (old, new, other) in enumerate(zip(first_commands(call), first_commands(erred(call, "error")), first_commands(erred(half, "error")))):
			(a, ea), (b, eb) = lean(old, new, c[ep]), lean(old, other, -c[ep] / 2)
			ok = a is not None and b is not None and abs(a - b) <= ea + eb and (abs(a - 1) <= ea if row.id == "mpcofB88" else 0.0 < a)
			bad += [] if ok else [(row.id, ep, a, b)]
			print(f"[ctrl215] {row.id} drone {UNITS[0]} flight {ep}: 1 + c = {1 + c[ep]:.6f}, motors {[round(x, 6) for x in old[:4]]} -> {[round(x, 6) for x in new[:4]]}, shift / (c h) = {a:.5f}, under -c/2 {b:.5f}", flush=True)
	settle("motors", bad, "the same shift on every motor below its limit, c h sqrt(n/g)")


def read(k: str, task: str) -> None:
	missing = [g for g in ["factors", "motors", *(f"one_{r.id}_{t}" for r in ROWS for t in TASKS)] if not passed(g).exists()]
	if missing:
		raise SystemExit(f"classical_thrust_error: gates not passed: {missing}")
	if read_path(k, "error", task).exists():
		raise SystemExit(f"classical_thrust_error: {read_path(k, 'error', task)} exists: each row is read once")
	s = fly(k, "error", task)
	print(f"[ctrl215] {k} {task}: succ {100 * (1 - s['lost'] / s['episodes']):.2f} % | {s['wall_s']} s", flush=True)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("what", choices=("factors", "motors", "one", "read"))
	ap.add_argument("--row", choices=[r.id for r in ROWS])
	ap.add_argument("--task", choices=TASKS)
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("classical_thrust_error: set ALLIN_POS_SENSOR=mocap (the standard read)")
	if o.what in ("one", "read") and not (o.row and o.task):
		ap.error("--row and --task")
	{"factors": gate_factors, "motors": gate_motors, "one": lambda: gate_one(o.row, o.task), "read": lambda: read(o.row, o.task)}[o.what]()


if __name__ == "__main__":
	main()
