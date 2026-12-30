"""The two usual controller tables (all-in hold SUMMARY, figure-8 LITERATURE + ATTITUDE blocks) over the ordinary day's TEST reads (Luiz 30/12/2026: "why aren't we
using the tables we had?"). Columns and printers are those of allin_read.py and track_read.py, plus one Luiz asked for: tilt stable % beside stable %. No other column
may be added, dropped or renamed here without Luiz's yes.
  python -m wnn.control_bench.tables.day_usual [--colour | --html FILE | --png FILE | --shown FOLDER]   (colours: goal_colour.py)"""
import argparse
import sys
from pathlib import Path

from wnn.control_bench.tables.allin_read import SUMMARY_TITLE
from wnn.control_bench.tables.constants import LEVEL_NOTE, R3_TEST_PERIODS, SUMMARY_BLOCKS, SUMMARY_HEAD, SUMMARY_KEYS
from wnn.control_bench.tables.day_constants import DAY_NOTES, DAY_ROWS, DAY_TILT_STABLE
from wnn.control_bench.tables.day_row import CLASSICAL, R3, DayRow
from wnn.control_bench.tables.day_table import hold_summary, run_minutes, tilt_stable_cell
from wnn.control_bench.tables.goal_colour import coloured, page
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.table_picture import picture, shown
from wnn.control_bench.tables.text_renderer import render_text
from wnn.control_bench.tables.track_read import _merged_tables, _read_cells, _track_load, _track_mean_row

HEAD = "experiment: the ordinary day (CTRL-219), pos sensor mocap; TEST, 35 drones x 100 flights per seed"


def rules_of(rows: list) -> tuple:
	"""A rule below each kind of row, as in the usual tables: reference, R3, the others."""
	r3 = [i for i, r in enumerate(rows) if r.kind == R3]
	return tuple(dict.fromkeys((1, *((r3[0], r3[-1] + 1) if r3 else ()))))


def with_tilt_stable(cells: tuple, value: str) -> tuple:
	"""arm, n, stable %, then the new cell, then the usual ones."""
	return (*cells[:3], value, *cells[3:])


def group_start(key: str) -> int:
	at = SUMMARY_KEYS.index(key)
	return at + (at > 0)   # the new column stands behind the first one


def hold_table(rows: list) -> TableBlock:
	minutes, usual = run_minutes(), ("arm", "n", *(SUMMARY_HEAD[k] for k in SUMMARY_KEYS))
	return TableBlock(style="plain", header=with_tilt_stable(usual, DAY_TILT_STABLE),
		rows=tuple(with_tilt_stable(tuple(hold_summary(r, minutes, full_kb=False)), tilt_stable_cell(r)) for r in rows),
		title=SUMMARY_TITLE, caption=(LEVEL_NOTE,), seps=rules_of(rows), groups=tuple((b[0], group_start(b[1])) for b in SUMMARY_BLOCKS), lead=2)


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
		report.text(note)
	return report


def main() -> None:
	p = argparse.ArgumentParser()
	p.add_argument("--colour", action="store_true", help="colour every number against MPCOF tuned")
	p.add_argument("--html", type=Path, help="write the coloured tables to this page instead of printing them")
	p.add_argument("--png", type=Path, help="draw the coloured tables as the picture that goes to Luiz")
	p.add_argument("--shown", type=Path, help="write the coloured tables to this folder for the terminal and print the file's name")
	a = p.parse_args()
	if a.shown:
		print(shown(coloured(build()), a.shown, "ctrl"))
	elif a.png:
		picture("Controller tables", coloured(build()), a.png)
	elif a.html:
		a.html.write_text(page(build()))
	else:
		sys.stdout.write((coloured if a.colour else render_text)(build()))


if __name__ == "__main__":
	main()
