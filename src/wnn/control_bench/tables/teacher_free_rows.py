"""The teacher-free arms' rows of the all-in SUMMARY (CTRL-170; Luiz 25/12/2026: R3-Q and R3-B beside the paper arms). The
scores are the arms' ONE TEST read (teacher_free/test_read.py, docs/ctrl170_prereg.md sections 13 and 17), the standard
all-in cell under the mocap sensor; nothing is scored here. An arm without a read has no row."""
from pathlib import Path

import numpy as np

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.constants import TEACHER_FREE_HORIZON, TEACHER_FREE_SENSOR
from wnn.control_bench.tables.formatting import fmt_cell, fmt_tb, raw_of, with_level
from wnn.control_bench.tables.full_memory import artifact_bytes
from wnn.control_bench.tables.seed_rows import summary_cells
from wnn.control_bench.tables.teacher_free_source import TeacherFreeSource
from wnn.io import research_yaml as ry


def _artifact_size(path: Path) -> tuple:
	"""(stored cells, training minutes) of a teacher-free memory; the file lists its written cells only."""
	with np.load(path, allow_pickle=False) as z:
		return len(z["output_cells"]), ry.loads_scalar(str(z["meta"]), "train_s") / 60


def artifact_path(live_repo: Path, recorded: str) -> Path:
	"""Where a read's memory is now. Every checkout's logs/ is the same folder (WD drive), so the path is taken from logs/ on:
	the checkout that flew the run may be gone (CTRL-186's frozen copy)."""
	parts = Path(recorded).parts
	return live_repo.joinpath(*parts[parts.index("logs"):]) if "logs" in parts else live_repo / recorded


def _seed_cell(source: TeacherFreeSource, name: str, full_kb: bool) -> "dict | None":
	"""One seed's read as a seed_values cell; None when it was not read."""
	p = source.hold_file(name)
	if not ry.exists(p):
		return None
	d = with_level(ry.load(p), p)
	memory = artifact_path(BenchPaths.from_env().live_repo, d["artifact"])
	return {**fmt_cell(raw_of(d)), **fmt_tb(*_artifact_size(memory)), "full_bytes": artifact_bytes(memory) if full_kb else None}


def teacher_free_summaries(seeds, sensor: "str | None", horizon: float, source: TeacherFreeSource = TeacherFreeSource(), full_kb: bool = False) -> list:
	"""One summary row per teacher-free arm read on this experiment (its own sensor and horizon only)."""
	if sensor != TEACHER_FREE_SENSOR or horizon != TEACHER_FREE_HORIZON:
		return []
	rows = []
	for arm, label in source.arms():
		cells = [c for c in (_seed_cell(source, arm.format(s=s), full_kb) for s in source.row_seeds(label, seeds)) if c is not None]
		if cells:
			rows.append([label] + summary_cells(cells, source.seed_episodes, full_kb))
	return rows
