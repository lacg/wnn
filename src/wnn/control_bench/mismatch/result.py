"""One CTRL-205 read on disk: a controller at one level and task, the flights lost per unit (lost = ever more than 1 m from the reference)."""
import os

from wnn.control_bench.mismatch import plan
from wnn.control_bench.mismatch.level import MismatchLevel
from wnn.control_bench.scoring.published import UNITS
from wnn.io import research_yaml as ry


def save(controller: str, level: MismatchLevel, task: str, lost: list, err: float, wall_s: float) -> None:
	import ram_controller
	if len(lost) != len(UNITS):
		raise SystemExit(f"ctrl205: {controller} {level.cell()} {task}: {len(lost)} units")
	os.makedirs(plan.data_dir(), exist_ok=True)
	n = level.episodes * len(lost)
	ry.dump(dict(controller=controller, cell=level.cell(), axis=level.axis, value=level.value, task=task, split="TEST", episodes_per_unit=level.episodes,
		lost=[int(x) for x in lost], success_pct=100.0 * (1.0 - sum(lost) / n), err=float(err), abi=int(ram_controller.ABI_VERSION), wall_s=round(wall_s, 1)),
		plan.result_path(controller, level, task))


def load(controller: str, level: MismatchLevel, task: str):
	"""The read, or None when it has not been flown."""
	path = plan.result_path(controller, level, task)
	return ry.load(path) if ry.exists(path) else None


def published(stem: str, task: str):
	"""A memory's standard TEST read (the all-in cell, 100 flights per unit) in the same shape, or None."""
	import numpy as np
	if task == "hold":
		path = stem + "__all+pos-mocap__10s.npz"
		if not os.path.exists(path):
			return None
		return dict(episodes_per_unit=100, lost=[int(x) for x in np.load(path)["units"][:, 9]])
	path = f"{stem}__track_all+pos-mocap_fig8_T{task}.yaml"
	if not ry.exists(path):
		return None
	return dict(episodes_per_unit=100, lost=[int(round(100 - s)) for s, _ in ry.load(path)["per_unit"]])
