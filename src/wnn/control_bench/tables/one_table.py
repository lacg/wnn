"""THE one controller table (Luiz 28/12/2026: "let's merge those tables to have only one now"): the hold and the figure-8 of one arm on one row, the
TEST rows above, R3's VAL rows below, each part with its own MPCOF row. Nothing is computed here: the four standard reads (scripts/ctrl_seed_table.py,
all-in / track, TEST / VAL) run side by side, each in its own process, so a VAL read never opens a TEST cache, and their printed cells are joined.
  python -m wnn.control_bench.tables.one_table"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from wnn.control_bench.tables.constants import (ONE_FIG8_COLS, ONE_HOLD_COLS, ONE_LABELS, ONE_NOTES, ONE_R3_MIN_SEEDS, ONE_R3_SHORTER,
	ONE_R3_STORIES, ONE_REFERENCE, ONE_TEST_ARMS, ONE_TEST_DROP)
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.text_renderer import render_text
from wnn.io import research_yaml as ry


def read_command(experiment: str, split: str) -> list:
	cmd = [sys.executable, "-m", "wnn.control_bench.tables", "--experiment", experiment, "--pos-sensor", "mocap", "--yaml"]
	if split:
		return cmd + ["--split", split]
	arms = [x for lab, pattern in ONE_TEST_ARMS for x in ("--arm", f"{lab}={pattern}")]
	return cmd + (["--seeds", "1-30", *arms] if experiment == "all-in" else [])


def _read(job: tuple) -> dict:
	return ry.loads(subprocess.run(read_command(*job), check=True, stdout=subprocess.PIPE, text=True).stdout)   # a failed read shows its error


def _label(printed: str) -> str:
	"""The row's one name: the two reads print a few controllers under different ones."""
	name = printed.split(" μn=")[0].strip()
	for long, short in ONE_R3_SHORTER if name.startswith("R3-") else ():
		name = name.replace(long, short)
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


def join(hold: dict, fig8: dict) -> list:
	"""One row per controller of the hold read, in its order; '–' where a read has no cell."""
	return [(lab, *(h.get(c, "–") for c in ONE_HOLD_COLS), *(fig8.get(lab, {}).get(c, "–") for c in ONE_FIG8_COLS)) for lab, h in hold.items()]


def is_contender(row: tuple) -> bool:
	"""Luiz 28/12: of the R3 arms still in the race, only the ones that never failed the hold, on at least three seeds
	(the row's own seeds, also for a s1-s9 row). A count that is not known ('?', '–') is not 0 fails."""
	cell = dict(zip(ONE_HOLD_COLS, row[1:]))
	seeds = cell["n"].split("+")[0]   # '3+f' = three finished, one flying
	return (any(f"({s})" in row[0] for s in ONE_R3_STORIES) and seeds.isdigit() and int(seeds) >= ONE_R3_MIN_SEEDS
		and cell["fails"].split("/")[0] == "0")


def test_rows(rows: list) -> list:
	return [r for r in rows if r[0] not in ONE_TEST_DROP and r[ONE_HOLD_COLS.index("n") + 1] != "0"]


def val_rows(rows: list) -> list:
	"""The tuned MPCOF's row, then the contenders; two rows with the same numbers (patience stopped at 15 000 it) are printed once."""
	out = [r for r in rows if r[0] == ONE_REFERENCE]
	for r in filter(is_contender, rows):
		if r[1:] not in [o[1:] for o in out]:
			out.append(r)
	return out


def one_table(hold: dict, fig8: dict, hold_val: dict, fig8_val: dict) -> TableBlock:
	test, val = test_rows(join(hold, fig8)), val_rows(join(hold_val, fig8_val))
	rows = [("TEST " + r[0], *r[1:]) for r in test] + [("VAL  " + r[0], *r[1:]) for r in val]
	return TableBlock(style="plain", header=("arm", *ONE_HOLD_COLS, *ONE_FIG8_COLS), rows=tuple(rows), title=ONE_NOTES[0], notes=ONE_NOTES[1:],
		seps=(1, len(test), len(test) + 1), lead=2,
		groups=(("HOLD 10 s", 0), ("FIGURE-8, T = 15 s | 5.5 s | 3.5 s", len(ONE_HOLD_COLS) - 1)))


def build_one() -> Report:
	jobs = [(e, s) for s in ("", "val") for e in ("all-in", "track")]
	with ThreadPoolExecutor(len(jobs)) as pool:
		docs = list(pool.map(_read, jobs))
	report = Report("one")
	report.table(one_table(*(cells_by_label(d, c, n) for d, (c, n) in zip(docs, ((ONE_HOLD_COLS, 1), (ONE_FIG8_COLS, 2)) * 2))))
	return report


if __name__ == "__main__":
	sys.stdout.write(render_text(build_one()))
