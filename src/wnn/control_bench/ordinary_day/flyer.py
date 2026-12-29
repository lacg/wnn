"""CTRL-219: one drone's flights of any controller under the ordinary day, with the one table's columns: the hold's position and level attitude, the figure-8's
distances and its attitude against the path. One way to fly for every row: the production scorer call (crossflow/stack_call.py) and the standard attitude readers'
own functions (scoring/level_attitude.py, path_attitude.py)."""
import dataclasses as dc
import functools

from wnn.control_bench.crossflow import stack_call as SC
from wnn.control_bench.fair import flights as F

TASKS = ("hold", "15", "5.5", "3.5")
RIVAL_POS, WNN_POS = 4, 13   # where the two scorers' rows hold the mean 3-D position error, m


def task_of(task: str):
	return SC.Task("hold", seconds=10.0) if task == "hold" else SC.Task("fig8", T=float(task), laps=4.0)


@dc.dataclass(frozen=True)
class Flyer:
	"""`controller`: a registry id, a classical row's id, or any name with `arm`, `seed` and `artifact` = a teacher-free memory's file, or
	with `tuned` = the outcome of fair/tune.py, a classical row whose gains it chose (`with_sum`: CTRL-220's choice with / without the sideways integral, None = the lower score)."""
	controller: str
	arm: str = "r3b"
	seed: int = 0
	artifact: str | None = None
	tuned: str | None = None
	with_sum: bool | None = None

	def is_classical(self) -> bool:
		from wnn.control_bench.registry import controller_ids as ids
		return self.tuned is not None or self.artifact is None and self.controller in ids.RIVAL_IDS + ids.FAIR_IDS + SC.PROBE_ROWS

	def call(self, cell: str, task: str, unit: int):
		"""The scorer call of one drone; nothing is flown."""
		if self.artifact is not None:
			return SC.wnn_call(self.controller, cell, task_of(task), unit, published=lambda _: _memory(self.arm, self.seed, self.artifact))
		if self.tuned is not None:
			recipe = chosen(self.tuned, self.with_sum)
			base = F.unit_call(task, unit, cell, F.row_of(recipe))
			return dc.replace(base, kwargs={**base.kwargs, **recipe.scorer_kwargs()})
		return SC.unit_call(self.controller, cell, task_of(task), unit, alt_integral="pi" if self.is_classical() else "off")

	def fly(self, cell: str, task: str, unit: int) -> tuple:
		"""(this drone's numbers, its flight-by-flight sink; [] on the hold)."""
		call = self.call(cell, task, unit)
		return (self._hold(call), []) if task == "hold" else self._fig8(call)

	def _hold(self, call) -> dict:
		import inspect
		from wnn.control_bench.scoring import level_attitude as LA
		steps, lost = int(inspect.signature(call.real).bind(*call.args, **call.kwargs).arguments["steps"]), []
		row = call.reissue({"fail_out": lost})
		pos = row[RIVAL_POS] if self.is_classical() else row[0][WNN_POS]
		start = LA.window_start(steps)
		long, short = (LA.fly(call, self.is_classical(), n, tilts=True) for n in (steps, start))
		return dict(lost=int(lost[0]), pos=float(pos), **LA.window(long, short, steps, start), tilt_stable=LA.tilt_stable(long, short, steps, start))

	def _fig8(self, call) -> tuple:
		from wnn.control.tracking import summarize_sink
		from wnn.control_bench.scoring import path_attitude as PA
		sink, tilt, heading = PA.fly_unit(call, self.is_classical())
		s = summarize_sink(sink)
		return dict(episodes=int(s["episodes"]), lost=int(s["fails"]), rmse3=float(s["rmse3"]), tilt=tilt, heading=heading), list(sink)


@functools.lru_cache(maxsize=2)
def _memory(arm: str, seed: int, artifact: str):
	import argparse
	from wnn.control_bench.teacher_free.test_read import teacher_free
	return teacher_free(argparse.Namespace(arm=arm, seed=seed, artifact=artifact))


@functools.lru_cache(maxsize=2)
def chosen(path: str, with_sum: "bool | None" = None):
	"""The recipe a finished tuning chose (fair/tune.py best_of)."""
	from wnn.control_bench.fair import search_space as S, tune
	from wnn.io import research_yaml as ry
	log = ry.load(path)["candidates"]
	forms = {c["form"] for c in log}
	last = "final" if forms <= set(S.GRID) else "without"
	if not any(c["stage"] == last for c in log):
		raise SystemExit(f"ordinary day: the tuning {path} has not finished")
	best = tune.best_of(log, with_sum)
	return S.recipe(best["form"], best["values"])


def pooled(task: str, units: list, sinks: list) -> dict:
	"""The row over its drones, as the one table pools it."""
	mean = {k: sum(u[k] for u in units) / len(units) for k in ("tilt", "heading")}
	n, lost = sum(u["episodes"] for u in units), sum(u["lost"] for u in units)
	out = dict(episodes=n, lost=lost, success_pct=100.0 * (n - lost) / n)
	if task == "hold":
		fails, flown = sum(u["fails"] for u in units), n - sum(u["diverged"] for u in units)
		kept = sum(u["n_succ"] for u in units)
		return dict(out, stable_pct=100.0 * (n - fails) / n, tilt_stable_pct=100.0 * sum(u["tilt_stable"] for u in units) / n, pos_kept=sum(u["pos_succ"] for u in units) / kept if kept else None, fails=fails, diverged=n - flown, n_succ=kept, err=sum(u["err_sum"] for u in units) / flown if flown else None, pos=sum(u["pos"] for u in units) / len(units), **mean)
	from wnn.control.tracking import summarize_sink
	s = summarize_sink([x for k in sinks for x in k])
	return dict(out, **{k: v for k, v in s.items() if k not in out}, **mean)


__all__ = ["TASKS", "Flyer", "pooled"]
