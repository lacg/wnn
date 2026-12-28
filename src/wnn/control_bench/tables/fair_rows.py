"""CTRL-204: the classical rows of THE one table (one_table.py). The old PID row (no tilt correction, untuned) is not a rival, so here the tuned PID, the
tuned geometric controller and the stock firmware PID stand in its place; every other view keeps the old rows. The TEST reads lie in
<logs>/ctrl204/test, away from the standard caches, whose folder other tables scan for controllers they know."""
from pathlib import Path

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.constants import ONE_FAIR_ROWS, RIVAL_ROWS, TRACK_RIVALS, TRACK_SHORT
from wnn.control_bench.tables.experiment_cache import with_level
from wnn.control_bench.tables.seed_rows import rival_summaries, single_summary
from wnn.io import research_yaml as ry

OLD_PID = "pid"


def fair_test() -> Path:
	return BenchPaths.from_env().logs / "ctrl204" / "test"


def fair_file(kind: str, k: str, read: str):
	"""The one TEST read of a fair rival, or None: kind = allin | track."""
	files = ry.glob(fair_test() / kind, f"{k}{read}")
	if len(files) > 1:
		raise SystemExit(f"fair_rows: {len(files)} TEST reads of {k} ({read}): keep one")
	return files[0] if files else None


def in_place(rows: list, keys: tuple, fair: list) -> list:
	"""`rows` (one per key) with the fair rows where the old PID row was."""
	at = keys.index(OLD_PID)
	return rows[:at] + fair + rows[at + 1:]


def hold_rows(by_k: dict, horizon: float) -> list:
	def one(k, lab):
		p = fair_file("allin", k, f"+ai-pi__all+pos-mocap-*__{horizon:g}s.yaml")
		return single_summary(lab, None if p is None else with_level(ry.load(p), p))
	return in_place(rival_summaries(by_k), tuple(k for k, _ in RIVAL_ROWS), [one(k, lab) for k, lab in ONE_FAIR_ROWS])


def track_rows(t: float, classical_row, cells_of) -> list:
	"""classical_row(k, label) -> an old classical row; cells_of(path or None) -> the printed cells of one read (track_read.py's own)."""
	fair = [[lab, *cells_of(fair_file("track", k, f"__track_all+pos-mocap-*+ai-pi_fig8_T{t:g}.yaml"))] for k, lab in ONE_FAIR_ROWS]
	return in_place([classical_row(k, TRACK_SHORT.get(k, lab)) for k, lab in TRACK_RIVALS], tuple(k for k, _ in TRACK_RIVALS), fair)
