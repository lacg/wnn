"""CTRL-205: the tables. Rows = controllers, columns = levels, a cell = succ % (R3-B: mean ± SD over its seeds). TEST only.

  python -m wnn.control_bench.mismatch.report            every direction and task, where each controller falls below 95 %, drone by drone against MPCOF
"""
import sys

from wnn.control_bench.mismatch import curves as K
from wnn.control_bench.mismatch import mpcof_read, plan
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.text_renderer import render_text

TASK_NAMES = {"hold": "hold 10 s", "5.5": "figure-8, T = 5.5 s", "3.5": "figure-8, T = 3.5 s"}


def classical_rows() -> list:
	"""(row name, result name) of MPCOF and of every classical controller already flown (CTRL-204's come in here)."""
	flown = [k for k in ids.RIVAL_IDS if all(K.classical_read(k, x, t) is not None for x in K.main_levels() for t in plan.TASKS)]
	return [(K.MPCOF, mpcof_read.NAME)] + [(k, k) for k in flown]


def r3_rows() -> list:
	"""(row name, arm, seeds) of every R3 arm with at least one finished memory."""
	rows = [(a, K.seeds_read(a, K.main_levels(), plan.TASKS)) for a in plan.R3_ARMS]
	return [(f"{a.name}, n={len(s)}", a, s) for a, s in rows if s]


def values(levels: list, task: str) -> list:
	"""[(row name, [per level: list of succ % over the row's seeds])]."""
	out = [(n, [[K.succ(r)] if (r := K.classical_read(k, x, task)) else [] for x in levels]) for n, k in classical_rows()]
	return out + [(n, [[K.succ(K.r3_read(a, s, x, task)) for s in seeds] for x in levels]) for n, a, seeds in r3_rows()]


def cell(v: list) -> str:
	if not v:
		return "–"
	m, sd = K.mean_sd(v)
	return f"{m:.1f}" + (f" ±{sd:.1f}" if len(v) > 1 else "")


def level_table(direction, task: str) -> TableBlock:
	levels = K.direction_levels(direction)
	head = ["exact"] + [f"{x.value:g}" + ("" if K.trained(direction, x) else " *") for x in levels[1:]]
	return TableBlock(style="plain", title=f"{direction[3]} | {TASK_NAMES[task]}", header=("controller", "", *head),
		rows=tuple((n, "", *(cell(v) for v in row)) for n, row in values(levels, task)), notes=("",))


def fall_text(row: list, levels: list) -> str:
	if not all(row):
		return "–"
	held, lost = K.fall([K.mean_sd(v)[0] for v in row], levels)
	return f"> {held:g}" if lost is None else f"{lost:g}"


def fall_table(task: str) -> TableBlock:
	per = [(d, K.direction_levels(d)) for d in K.DIRECTIONS]
	names = [n for n, _ in values(per[0][1], task)]
	columns = [dict((n, fall_text(row, levels)) for n, row in values(levels, task)) for _, levels in per]
	return TableBlock(style="plain", title=f"FIRST LEVEL BELOW {K.LIMIT:g} % | {TASK_NAMES[task]} ('> x' = still above at the last level x)",
		header=("controller", "", *(d[0] for d, _ in per)), rows=tuple((n, "", *(c[n] for c in columns)) for n in names), notes=("",))


def drones(arm, seeds: list, level, task: str) -> str:
	"""Of the 35 drones: on how many the arm's mean over its seeds is better / worse than MPCOF; and how many of its seeds are better overall."""
	ref = K.classical_read(mpcof_read.NAME, level, task)
	if ref is None:
		return "–"
	mine = [K.r3_read(arm, s, level, task) for s in seeds]
	rate = lambda r, i: r["lost"][i] / r["episodes_per_unit"]  # noqa: E731
	diff = [rate(ref, i) - sum(rate(r, i) for r in mine) / len(mine) for i in range(len(ref["lost"]))]
	return f"{sum(d > 1e-12 for d in diff)}/{sum(d < -1e-12 for d in diff)} s{sum(K.succ(r) > K.succ(ref) for r in mine)}"


def drone_table(direction, task: str) -> TableBlock:
	levels = K.direction_levels(direction)
	return TableBlock(style="plain", title=f"{direction[3]} | {TASK_NAMES[task]}: drones better/worse than MPCOF, s = seeds better",
		header=("controller", "", "exact", *(f"{x.value:g}" for x in levels[1:])),
		rows=tuple((n, "", *(drones(a, s, x, task) for x in levels)) for n, a, s in r3_rows()), notes=("",))


def steady_table(task: str) -> TableBlock:
	"""The secondary read: the mass axis for R3-B without the thrust offset only it receives."""
	light, heavy = K.DIRECTIONS[0], K.DIRECTIONS[1]
	levels = K.direction_levels(light, True) + K.direction_levels(heavy, True)[1:]
	rows = []
	for arm in plan.R3_ARMS:
		seeds = K.seeds_read(arm, levels, plan.TASKS)
		if seeds:
			rows.append((f"{arm.name}, n={len(seeds)}, offset off", "", *(cell([K.succ(K.r3_read(arm, s, x, task)) for s in seeds]) for x in levels)))
	return TableBlock(style="plain", title=f"MASS WITHOUT THE ±10 % THRUST OFFSET (secondary) | {TASK_NAMES[task]}", header=("controller", "", "exact", *(f"{x.value:g}" for x in levels[1:])),
		rows=tuple(rows), notes=("",))


def trained_text(direction) -> str:
	lo, hi = direction[4]
	if direction[0] == "all":
		return "the mass and torque spread of x1 and about half its motor loss, never its lag spread, delay or extra noise"
	return "no such change" if lo == hi else f"{lo:g} to {hi:g}"


def build() -> Report:
	report = Report("mismatch")
	report.text("CTRL-205: succ % (never more than 1 m off) on drones that differ from the model. TEST, 35 drones x 20 flights per level and seed; x1 of 'everything at once' = the standard")
	report.text("all-in read, 100 flights per drone. ± = SD over the seeds. * = outside what R3-B trained on. 'exact' = the drone every model describes.")
	for d in K.DIRECTIONS:
		report.text(f"  {d[0]}: R3-B trained on {trained_text(d)}; MPCOF's design value {d[5]}")
	report.text("")
	for task in plan.TASKS:
		report.table(fall_table(task))
	for table in (level_table, drone_table):
		for d in K.DIRECTIONS:
			for task in plan.TASKS:
				report.table(table(d, task))
	for task in plan.TASKS:
		report.table(steady_table(task))
	return report


if __name__ == "__main__":
	sys.stdout.write(render_text(build()))
