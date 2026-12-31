"""THE controller table on the ordinary day (CTRL-219, Luiz 29/12/2026): the one table's layout and cells (one_table.py) over the day's TEST reads, which lie in other
files than the old conditions' reads, so no row can mix the two. Nothing is flown or scored here.
  python -m wnn.control_bench.tables.day_table"""
import sys

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables import one_table
from wnn.control_bench.tables.allin_read import mlp_summaries
from wnn.control_bench.tables.constants import ONE_HOLD_COLS, R3_TEST_PERIODS, SUMMARY_HEAD, SUMMARY_KEYS, UNITS_EPS
from wnn.control_bench.tables.day_constants import DAY_HOLD_COLS, DAY_NOTES, DAY_ROWS, DAY_TILT_STABLE, DAY_TITLE
from wnn.control_bench.tables.day_row import CLASSICAL, R3, DayRow
from wnn.control_bench.tables.formatting import stable_pct, with_level
from wnn.control_bench.tables.mlp_size import trainer_minutes
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.run_index import finished_minutes
from wnn.control_bench.tables.seed_rows import single_summary, summary_cells
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.teacher_free_rows import seed_cell
from wnn.control_bench.tables.text_renderer import render_text
from wnn.control_bench.tables.track_read import merged_mean_cells
from wnn.control_bench.tables.yaml_renderer import table_doc
from wnn.io import research_yaml as ry


def run_minutes() -> dict:
	"""R3 run tag -> its training minutes, from runs.log."""
	log = BenchPaths.from_env().runs_log
	return finished_minutes(log.read_text(errors="replace").splitlines()) if log.exists() else {}


def hold_reads(row: DayRow) -> dict:
	"""name -> the hold read with its level attitude, one per seed."""
	files = {row.name(s): row.hold_file(row.name(s)) for s in row.seeds()}
	return {name: with_level(ry.load(p), p) for name, p in files.items()}


def hold_summary(row: DayRow, minutes: dict, full_kb: bool = True) -> list:
	"""The row in the all-in summary's own cells: label, n, SUMMARY_KEYS."""
	if row.kind == R3:
		return [row.label] + summary_cells([seed_cell(row, row.name(s), True, minutes) for s in row.seeds()], full_kb=full_kb)
	reads = hold_reads(row)
	if row.kind == CLASSICAL:
		return single_summary(row.label, *reads.values())
	arm = row.run.removeprefix("mlp").removesuffix("_s{s}")
	return mlp_summaries(((arm, row.label),), row.seeds(), reads, {k: trainer_minutes(k) for k in reads})[0]


def tilt_stable_cell(row: DayRow) -> str:
	"""stable % on the tilt alone, over every flight of the row's seeds, floored as stable % is."""
	shares = [d.get("tilt_stable_pct") for d in hold_reads(row).values()]
	if None in shares:
		return "?"
	stable = sum(round(share * UNITS_EPS / 100) for share in shares)
	return "%.2f" % stable_pct(UNITS_EPS * len(shares) - stable, UNITS_EPS * len(shares), 2)


def hold_by_label(rows: list) -> dict:
	minutes = run_minutes()
	block = TableBlock(style="plain", header=("arm", "n", *(SUMMARY_HEAD[k] for k in SUMMARY_KEYS)), rows=tuple(hold_summary(r, minutes) for r in rows))
	cells = one_table.cells_by_label({"blocks": [table_doc(block)]}, ONE_HOLD_COLS, 1)
	return {r.label: {**cells[r.label], DAY_TILT_STABLE: tilt_stable_cell(r)} for r in rows}


def fig8_by_label(rows: list) -> dict:
	return merged_mean_cells([{r.label: {s: r.track_file(r.name(s), t) for s in r.seeds()} for r in rows} for t in R3_TEST_PERIODS])


def read_both(among: tuple = DAY_ROWS) -> tuple:
	"""(hold, figure-8) cells by label of these rows that have a seed read in full: the dashboard's pages print their arms' rows from these."""
	rows = [r for r in among if r.seeds()]
	return (hold_by_label(rows), fig8_by_label(rows)) if rows else ({}, {})


def waiting() -> str:
	"""The classical rows whose version is not chosen yet, in one sentence; '' = none."""
	labels = [r.label for r in DAY_ROWS if not r.run]
	return f"Not shown yet, its version with or without the sideways sum is not fixed: {', '.join(labels)}." if labels else ""


def build_day() -> Report:
	hold, fig8 = read_both()
	report = Report("day")
	if not hold:
		report.text("The ordinary day: no row is read on TEST yet.")
		return report
	joined = one_table.join(hold, fig8, DAY_HOLD_COLS)
	report.table(one_table.table_of(joined, DAY_TITLE, tuple(filter(None, (*DAY_NOTES, waiting()))), one_table.rules_of(joined), DAY_HOLD_COLS))
	return report


if __name__ == "__main__":
	sys.stdout.write(render_text(build_day()))
