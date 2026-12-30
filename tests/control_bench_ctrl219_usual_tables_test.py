"""The ordinary day in the two usual controller tables: their columns are pinned to the usual ones (Luiz 30/12/2026: no new table, no column change without his yes)."""
import pytest

from wnn.control_bench.tables import day_usual as U
from wnn.control_bench.tables.constants import SUMMARY_HEAD, SUMMARY_KEYS, TRACK_MERGED_COLS
from wnn.control_bench.tables.text_renderer import render_text

SCREEN = 236   # characters of Luiz's terminal, 30/12/2026


@pytest.fixture(scope="module")
def tables():
	found = U.build().tables()
	if not found:
		pytest.skip("no stored reads on this machine")
	return found


def test_the_columns_are_the_usual_ones(tables):
	hold, lit, att = tables
	heads = [SUMMARY_HEAD[k] for k in SUMMARY_KEYS]
	assert hold.header == ("arm", "n", heads[0], "tilt stable %", *heads[1:])   # Luiz 30/12: beside stable %
	assert lit.header[3:] == ("RMSExyz m", "RMSExy m", "MEDxyz m", "MEDxy m")   # Luiz 30/12: xyz first, then xy
	assert (*lit.header[1:], *att.header[1:]) == tuple(c.split(" ", 1)[1] for c, _ in TRACK_MERGED_COLS)


def test_every_table_has_the_same_controllers(tables):
	names = [[r[0].split(" μn=")[0] for r in t.rows] for t in tables]
	assert names[0] == names[1] == names[2]


def test_a_record_is_one_line_on_the_screen(tables):
	labels = {r[0] for t in tables for r in t.rows}
	rows = [line for line in render_text(U.build()).splitlines() if any(line.lstrip("│ ").startswith(x) for x in labels)]
	assert len(rows) == sum(len(t.rows) for t in tables) and max(map(len, rows)) <= SCREEN
