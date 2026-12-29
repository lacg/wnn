"""THE one controller table (Luiz 28/12/2026: "let's merge those tables to have only one now"; TEST only, no VAL number is ever shown): the hold and
the figure-8 of one arm on one row. Nothing is computed here: the two standard TEST reads (scripts/ctrl_seed_table.py, all-in and track, with the R3
arms' TEST reads without the hover thrust error) run side by side and their printed cells are joined. These are the conditions before the ordinary day;
the ordinary day's table is day_table.py, with this layout.
  python -m wnn.control_bench.tables.one_table"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from wnn.control_bench.tables.constants import (ONE_FIG8_COLS, ONE_HOLD_COLS, ONE_LABELS, ONE_NOT_SHOWN, ONE_NOTES, ONE_PRINTED, ONE_R3_BASE, ONE_R3_CONTENDERS,
	ONE_TEST_ARMS)
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.teacher_free_source import R3_NO_ERROR, R3_TEST, TeacherFreeSource
from wnn.control_bench.tables.text_renderer import render_text
from wnn.io import research_yaml as ry


def read_command(experiment: str, split: str = R3_NO_ERROR) -> list:
	cmd = [sys.executable, "-m", "wnn.control_bench.tables", "--experiment", experiment, "--pos-sensor", "mocap", "--yaml", *(["--split", split] if split else [])]
	arms = [x for lab, pattern in ONE_TEST_ARMS for x in ("--arm", f"{lab}={pattern}")]
	return cmd + (["--seeds", "1-30", "--full-kb", *arms] if experiment == "all-in" else [])


def _read(experiment: str, split: str = R3_NO_ERROR) -> dict:
	return ry.loads(subprocess.run(read_command(experiment, split), check=True, stdout=subprocess.PIPE, text=True).stdout)   # a failed read shows its error


def _label(printed: str) -> str:
	"""The row's one name: the two reads print a few controllers under different ones."""
	name = printed.split(" μn=")[0].strip()
	return ONE_LABELS.get(name, name)


def cells_by_label(doc: dict, columns: tuple, tables: int) -> dict:
	"""label -> {column: cell} over the first `tables` tables of one read; a column printed twice counts where it stands first."""
	out, blocks = {}, [b for b in doc["blocks"] if b["type"] == "table"][:tables]
	gone = [c for c in columns if not any(c in t["header"] for t in blocks)]
	if gone:
		raise SystemExit(f"the standard read no longer prints {gone}: update ONE_HOLD_COLS / ONE_FIG8_COLS")
	for t in blocks:
		at = [(c, t["header"].index(c)) for c in columns if c in t["header"]]
		for r in t["rows"]:
			out.setdefault(_label(r[0]), {}).update({c: r[i] for c, i in at})
	return out


def training_cell(minutes: str) -> str:
	"""The hold read's 'min' cell in hours: '' = a classical row, nothing is trained; '–' (no seed scored) stays."""
	return "%.1f h" % (float(minutes) / 60) if minutes.isdigit() else minutes or "–"


def hold_cells(h: dict, columns: tuple) -> tuple:
	return tuple(training_cell(h.get(c, "–")) if c == "min" else h.get(c, "–") for c in columns)


def join(hold: dict, fig8: dict, hold_cols: tuple = ONE_HOLD_COLS) -> list:
	"""One row per controller of the hold read, in its order; '–' where a read has no cell."""
	return [(lab, *hold_cells(h, hold_cols), *(fig8.get(lab, {}).get(c, "–") for c in ONE_FIG8_COLS)) for lab, h in hold.items()]


def is_r3(row: tuple) -> bool:
	return row[0].startswith("R3-")


def is_shown(row: tuple) -> bool:
	"""Luiz 29/12: R3's base and the contenders of the experiments under way; every other controller but those in ONE_NOT_SHOWN."""
	if is_r3(row):
		return row[0] == ONE_R3_BASE or any(story in row[0] for story in ONE_R3_CONTENDERS)
	return row[0] not in ONE_NOT_SHOWN


def shown_rows(rows: list) -> list:
	"""The scored controllers the table shows, in the hold read's order."""
	return [r for r in rows if r[1] != "0" and is_shown(r)]


def table_of(rows: list, title: str, notes: tuple, seps: tuple, hold_cols: tuple = ONE_HOLD_COLS) -> TableBlock:
	"""The one table's layout over these joined rows (the dashboard prints an experiment's own rows with it)."""
	return TableBlock(style="plain", header=("arm", *(ONE_PRINTED.get(c, c) for c in hold_cols), *ONE_FIG8_COLS), rows=tuple(rows), title=title, notes=notes,
		seps=seps, lead=2, groups=(("HOLD 10 s", 0), ("FIGURE-8, T = 15 s | 5.5 s | 3.5 s", len(hold_cols) - 1)))


def waiting() -> str:
	"""The shown R3 seeds that have their normal TEST read but none without the thrust error yet, in one sentence; '' = none."""
	new, old = TeacherFreeSource(R3_NO_ERROR), TeacherFreeSource(R3_TEST)
	missing = [(lab, sorted(set(old.read_seeds(lab)) - set(new.read_seeds(lab)))) for _, lab in new.arms() if is_shown((lab,))]
	text = "; ".join(f"{lab} s{', s'.join(map(str, seeds))}" for lab, seeds in missing if seeds)
	return text and f"Scored on TEST, but not yet read without the thrust error, so not counted above: {text}."


def rules_of(rows: list) -> tuple:
	"""A rule below the reference and around the R3 rows."""
	r3 = [i for i, r in enumerate(rows) if is_r3(r)]
	return (1, *((r3[0], r3[-1] + 1) if r3 else ()))


def one_table(hold: dict, fig8: dict, extra: tuple = ()) -> TableBlock:
	rows = shown_rows(join(hold, fig8))
	return table_of(rows, ONE_NOTES[0], (*ONE_NOTES[1:], *extra), rules_of(rows))


def read_both(split: str = R3_NO_ERROR) -> tuple:
	"""(hold, figure-8) cells by label of the two standard TEST reads."""
	with ThreadPoolExecutor(2) as pool:
		hold, fig8 = pool.map(_read, ("all-in", "track"), (split, split))
	return cells_by_label(hold, ONE_HOLD_COLS, 1), cells_by_label(fig8, ONE_FIG8_COLS, 2)


def build_one() -> Report:
	report = Report("one")
	report.table(one_table(*read_both(), tuple(filter(None, (waiting(),)))))
	return report


if __name__ == "__main__":
	sys.stdout.write(render_text(build_one()))
