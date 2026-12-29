"""CTRL-205: succ % against the size of the mismatch, one panel per direction (columns) and task (rows). Shaded = what R3-B trained on, dashed line = MPCOF's design value.

  python -m wnn.control_bench.mismatch.chart OUT.png"""
import sys

from wnn.control_bench.mismatch import curves as K
from wnn.control_bench.mismatch import plan
from wnn.control_bench.mismatch.report import TASK_NAMES, values

COLOURS = ("#222222", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd1", "#c2457e", "#7a7a7a")   # one per row; zip would drop a row without one
NOMINAL = {"mass": 1.0, "lag": 0.2, "noise": 1.0}
DESIGN = {"mass": 1.0, "lag": 0.25}


def panel(ax, direction, task: str) -> None:
	levels = K.direction_levels(direction)
	x = [NOMINAL.get(direction[1], 0.0)] + [level.value for level in levels[1:]]
	inside = [v for v, level in zip(x, levels) if K.trained(direction, level)]
	if len(inside) > 1:
		ax.axvspan(min(inside), max(inside), color="#e4ecf5", lw=0)
	ax.axvline(DESIGN.get(direction[1], NOMINAL.get(direction[1], 0.0)), color="#222222", ls="--", lw=0.8)
	ax.axhline(K.LIMIT, color="#999999", lw=0.6)
	for (name, row), colour in zip(values(levels, task), COLOURS):
		points = [(a, *K.mean_sd(v)) for a, v in zip(x, row) if v]
		ax.errorbar([p[0] for p in points], [p[1] for p in points], yerr=[p[2] for p in points], color=colour, marker="o", ms=3, lw=1.4, capsize=2, label=name)
	ax.set_ylim(-3, 103)


def main(out: str) -> None:
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	fig, axs = plt.subplots(len(plan.TASKS), len(K.DIRECTIONS), figsize=(3.1 * len(K.DIRECTIONS), 9), sharey=True)
	for i, task in enumerate(plan.TASKS):
		for j, d in enumerate(K.DIRECTIONS):
			panel(axs[i][j], d, task)
			if i == 0:
				axs[i][j].set_title(d[3].replace(", ", ",\n"), fontsize=9)
		axs[i][0].set_ylabel(f"{TASK_NAMES[task]}\nsucc %")
	axs[0][0].invert_xaxis(); axs[1][0].invert_xaxis(); axs[2][0].invert_xaxis()
	handles, labels = axs[0][0].get_legend_handles_labels()
	fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
	fig.tight_layout(rect=(0, 0.04, 1, 1))
	fig.savefig(out, dpi=140)


if __name__ == "__main__":
	main(sys.argv[1])
