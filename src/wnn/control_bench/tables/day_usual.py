"""The two usual controller tables (all-in hold SUMMARY, figure-8 LITERATURE + ATTITUDE blocks) over the ordinary day's TEST reads (Luiz 30/12/2026: "why aren't we
using the tables we had?"). Headers, columns and printers are those of allin_read.py and track_read.py; only the flight conditions, and so the rows, differ. No column
may be added, dropped or renamed here without Luiz's yes.
  python -m wnn.control_bench.tables.day_usual"""
import sys

from wnn.control_bench.tables.allin_read import SUMMARY_TITLE
from wnn.control_bench.tables.constants import LEVEL_NOTE, R3_TEST_PERIODS, SUMMARY_BLOCKS, SUMMARY_HEAD, SUMMARY_KEYS
from wnn.control_bench.tables.day_constants import DAY_NOTES, DAY_ROWS
from wnn.control_bench.tables.day_row import CLASSICAL, R3, DayRow
from wnn.control_bench.tables.day_table import hold_summary, run_minutes
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.text_renderer import render_text
from wnn.control_bench.tables.track_read import _merged_tables, _read_cells, _track_load, _track_mean_row

HEAD = "experiment: the ordinary day (CTRL-219), pos sensor mocap; TEST, 35 drones x 100 flights per seed"


def rules_of(rows: list) -> tuple:
	"""A rule below each kind of row, as in the usual tables: reference, R3, the others."""
	r3 = [i for i, r in enumerate(rows) if r.kind == R3]
	return tuple(dict.fromkeys((1, *((r3[0], r3[-1] + 1) if r3 else ()))))


def hold_table(rows: list) -> TableBlock:
	minutes = run_minutes()
	return TableBlock(style="plain", header=("arm", "n", *(SUMMARY_HEAD[k] for k in SUMMARY_KEYS)), rows=tuple(tuple(hold_summary(r, minutes, full_kb=False)) for r in rows),
		title=SUMMARY_TITLE, caption=(LEVEL_NOTE,), seps=rules_of(rows), groups=tuple((b[0], SUMMARY_KEYS.index(b[1])) for b in SUMMARY_BLOCKS), lead=2)


def track_row(row: DayRow, t: float) -> list:
	files = {s: row.track_file(row.name(s), t) for s in row.seeds()}
	if row.kind == CLASSICAL:
		return [row.label, *_read_cells(files[1])]
	return _track_mean_row(row.label, {s: _track_load(p) for s, p in files.items()}, list(files))


def build() -> Report:
	report, rows = Report("day usual"), [r for r in DAY_ROWS if r.seeds()]
	report.text(HEAD)
	if not rows:
		return report
	report.table(hold_table(rows))
	seeds = sorted({s for r in rows for s in r.seeds()})
	_merged_tables(R3_TEST_PERIODS, [([track_row(r, t) for r in rows], seeds) for t in R3_TEST_PERIODS], "ordinary day, mocap", report)
	for note in DAY_NOTES[:4]:
		report.text(note.split(" tilt stable %")[0])   # that column is not in these tables
	return report


if __name__ == "__main__":
	sys.stdout.write(render_text(build()))
