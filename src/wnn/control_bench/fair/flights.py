"""The four TEST tasks on a list of drones, flown by one gain set (CTRL-204). The scorer calls are the PID row's own (crossflow/stack_call.py, all
perturbations, mocap, altitude integral pi), captured once per process and re-issued with the recipe's options, so nothing about the task is copied."""
import functools

import numpy as np

from wnn.control_bench.fair.mpcof_recipe import MpcofRecipe
from wnn.control_bench.fair.recipe import FairRecipe

TASKS = ("hold", "15", "5.5", "3.5")
LOST_M = 1.0   # what a lost flight counts for, in metres of position error


@functools.lru_cache(maxsize=None)
def unit_call(task: str, unit: int, cell: str = "all", row: str = "pid"):
	"""`cell`: the flight conditions tuned on (CTRL-219: `day`); `row`: whose call carries the recipe."""
	from wnn.control_bench.crossflow import stack_call as SC
	t = SC.Task("hold", seconds=10.0) if task == "hold" else SC.Task("fig8", T=float(task), laps=4.0)
	return SC.unit_call(row, cell, t, unit, alt_integral="pi")


def row_of(recipe) -> str:
	"""The classical row whose call carries the recipe."""
	return "mpcofA" if isinstance(recipe, MpcofRecipe) else "pid"


def fly(recipe: "FairRecipe | MpcofRecipe", task: str, unit: int, cell: str = "all") -> tuple:
	"""(episodes, kept, summed position error of the kept ones in m) on one drone: the table's succ % and pos / RMSExyz."""
	from wnn.control.tracking import summarize_sink
	lit, sink = [], []
	extra = {"lit_out": lit} if task == "hold" else {"track_out": sink}
	row = unit_call(task, unit, cell, row_of(recipe)).reissue({**recipe.scorer_kwargs(), **extra})
	if task == "hold":
		return 100, int(lit[0]), float(lit[3])
	del row
	s = summarize_sink(sink)
	return s["episodes"], s["successes"], s["rmse3"] * s["successes"] if s["successes"] else 0.0


def job(args) -> tuple:
	return fly(*args)


def score(parts: list) -> dict:
	"""{task: [(episodes, kept, error sum) per drone]} as rows -> succ %, pos (m) per task and the tuning score."""
	n, ok, err = np.array(parts, float).sum(0)
	pos = err / ok if ok else float("nan")
	succ = ok / n
	return dict(succ=100.0 * succ, pos=pos, cost=(succ * pos if ok else 0.0) + (1.0 - succ) * LOST_M)


def evaluate(pool, recipes: list, units: list, cell: str = "all") -> list:
	"""[(tuning score, {task: score})] of each recipe over `units`, all flights through one pool."""
	jobs = [(r, t, u, cell) for u in units for t in TASKS for r in recipes]
	flown = dict(zip(((id(r), t, u) for r, t, u, _ in jobs), pool.map(job, jobs, chunksize=1)))
	out = []
	for r in recipes:
		by_task = {t: score([flown[id(r), t, u] for u in units]) for t in TASKS}
		out.append((sum(s["cost"] for s in by_task.values()) / len(TASKS), by_task))
	return out
