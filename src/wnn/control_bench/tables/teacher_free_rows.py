"""The teacher-free arms' rows of the all-in SUMMARY (CTRL-170; Luiz 25/12/2026: R3-Q and R3-B beside the paper arms). The
scores are the arms' ONE TEST read (teacher_free/test_read.py, docs/ctrl170_prereg.md sections 13 and 17), the standard
all-in cell under the mocap sensor; nothing is scored here. An arm without a read has no row."""
from pathlib import Path

import numpy as np

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.constants import TEACHER_FREE_ARMS, TEACHER_FREE_HORIZON, TEACHER_FREE_SENSOR
from wnn.control_bench.tables.formatting import fmt_cell, fmt_tb, raw_of
from wnn.control_bench.tables.seed_rows import summary_cells
from wnn.io import research_yaml as ry


def _artifact_size(path: Path) -> tuple:
	"""(stored cells, training minutes) of a teacher-free memory; the file lists its written cells only."""
	with np.load(path, allow_pickle=False) as z:
		return len(z["output_cells"]), ry.loads(str(z["meta"]))["train_s"] / 60


def _seed_cell(paths: BenchPaths, name: str) -> "dict | None":
	"""One seed's TEST read as a seed_values cell; None when it was not read."""
	p = paths.teacher_free_test / f"{name}__all+pos-{TEACHER_FREE_SENSOR}__{TEACHER_FREE_HORIZON:g}s.yaml"
	if not ry.exists(p):
		return None
	d = ry.load(p)
	return {**fmt_cell(raw_of(d)), **fmt_tb(*_artifact_size(paths.live_repo / d["artifact"]))}


def teacher_free_summaries(seeds, sensor: "str | None", horizon: float) -> list:
	"""One summary row per teacher-free arm read on this experiment (its own sensor and horizon only)."""
	if sensor != TEACHER_FREE_SENSOR or horizon != TEACHER_FREE_HORIZON:
		return []
	paths, rows = BenchPaths.from_env(), []
	for arm, label in TEACHER_FREE_ARMS:
		cells = [c for c in (_seed_cell(paths, f"{arm}_s{s}") for s in seeds) if c is not None]
		if cells:
			rows.append([label] + summary_cells(cells))
	return rows
