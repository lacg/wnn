"""THE one controller table (Luiz 28/12/2026: "let's merge those tables to have only one now"; TEST only, no VAL number is ever shown): the hold and
the figure-8 of one arm on one row. Nothing is computed here: the two standard TEST reads (scripts/ctrl_seed_table.py, all-in and track, with the R3
arms' TEST reads) run side by side and their printed cells are joined.
  python -m wnn.control_bench.tables.one_table"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from wnn.control_bench.tables.constants import (ONE_FIG8_COLS, ONE_HOLD_COLS, ONE_LABELS, ONE_NOTES, ONE_PRINTED, ONE_R3_FLYING, ONE_R3_KEPT, ONE_R3_MIN_SEEDS,
	ONE_TEST_ARMS)
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.table_block import TableBlock
from wnn.control_bench.tables.teacher_free_source import R3_TEST
from wnn.control_bench.tables.text_renderer import render_text
from wnn.io import research_yaml as ry


def read_command(experiment: str) -> list:
	cmd = [sys.executable, "-m", "wnn.control_bench.tables", "--experiment", experiment, "--pos-sensor", "mocap", "--split", R3_TEST, "--yaml"]
	arms = [x for lab, pattern in ONE_TEST_ARMS for x in ("--arm", f"{lab}={pattern}")]
	return cmd + (["--seeds", "1-30", "--full-kb", *arms] if experiment == "all-in" else [])


def _read(experiment: str) -> dict:
	return ry.loads(subprocess.run(read_command(experiment), check=True, stdout=subprocess.PIPE, text=True).stdout)   # a failed read shows its error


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


def join(hold: dict, fig8: dict) -> list:
	"""One row per controller of the hold read, in its order; '–' where a read has no cell."""
	return [(lab, *(h.get(c, "–") for c in ONE_HOLD_COLS), *(fig8.get(lab, {}).get(c, "–") for c in ONE_FIG8_COLS)) for lab, h in hold.items()]


def is_r3(row: tuple) -> bool:
	return row[0].startswith("R3-")


def is_contender(row: tuple) -> bool:
	"""Luiz 28/12: R3's base arm, the arms in ONE_R3_KEPT and the experiments flying now always show; any other R3 arm only with 0 failed holds on at least three seeds.
	A count that is not known ('?', '–') is not 0 fails."""
	if row[0] in ONE_R3_KEPT or any(story in row[0] for story in ONE_R3_FLYING):
		return True
	cell = dict(zip(ONE_HOLD_COLS, row[1:]))
	return cell["n"].isdigit() and int(cell["n"]) >= ONE_R3_MIN_SEEDS and cell["fails"].split("/")[0] == "0"


def shown_rows(rows: list) -> list:
	"""Every scored controller, of the R3 arms the contenders; two R3 rows with the same numbers (patience stopped at 15 000 it) are printed once."""
	out = []
	for r in rows:
		twin = is_r3(r) and any(is_r3(o) and o[1:] == r[1:] for o in out)
		if r[1] != "0" and not twin and (not is_r3(r) or is_contender(r)):
			out.append(r)
	return out


def one_table(hold: dict, fig8: dict) -> TableBlock:
	rows = shown_rows(join(hold, fig8))
	r3 = [i for i, r in enumerate(rows) if is_r3(r)]
	return TableBlock(style="plain", header=("arm", *(ONE_PRINTED.get(c, c) for c in ONE_HOLD_COLS), *ONE_FIG8_COLS), rows=tuple(rows), title=ONE_NOTES[0], notes=ONE_NOTES[1:],
		seps=(1, *((r3[0], r3[-1] + 1) if r3 else ())), lead=2,
		groups=(("HOLD 10 s", 0), ("FIGURE-8, T = 15 s | 5.5 s | 3.5 s", len(ONE_HOLD_COLS) - 1)))


def build_one() -> Report:
	with ThreadPoolExecutor(2) as pool:
		hold, fig8 = pool.map(_read, ("all-in", "track"))
	report = Report("one")
	report.table(one_table(cells_by_label(hold, ONE_HOLD_COLS, 1), cells_by_label(fig8, ONE_FIG8_COLS, 2)))
	return report


if __name__ == "__main__":
	sys.stdout.write(render_text(build_one()))
