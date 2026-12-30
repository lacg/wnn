"""The tables as Luiz gets them (30/12/2026): coloured terminal text, the approved columns, one record on one line, nothing cut off. Settled: change these only on Luiz's word."""
from pathlib import Path

import pytest

from wnn.control_bench.tables import goal_colour as G
from wnn.control_bench.tables import table_picture as P
from wnn.control_bench.tables.day_usual import build
from wnn.control_bench.tables.table_block import TableBlock

ROOT = Path(__file__).resolve().parents[1]
HOLD = ("arm", "n", "stable %", "tilt stable %", "att-fail %", "err °", "tilt °", "heading °", "pos m", "fails", "succ %", "track-fail %", "pos m", "cells M", "KB", "params", "min")
FLIGHT = ("controller", "succ %", "track-fail %", "RMSExyz m", "RMSExy m", "MEDxyz m", "MEDxy m")
ATTITUDE = ("controller", "tilt vs path °", "heading °")


def tables():
	return [b for b in build().blocks if isinstance(b, TableBlock)]


def test_the_approved_columns_in_the_approved_order():
	assert [tuple(t.header) for t in tables()] == [HOLD, FLIGHT, ATTITUDE]
	assert all(t.rows[0][0].startswith("MPCOF tuned") for t in tables())


def test_the_approved_colours():
	assert [G.grade(v, "1.00", False) for v in ("0.80", "0.95", "1.00", "1.10", "1.50", "1.51")] == [G.BETTER_10, G.BETTER, G.SAME, G.WORSE_10, G.WORSE_50, G.WORSE]
	assert G.ANGLE_LIMIT == 5.0 and "bold" in G.CSS[G.ANSI[G.BETTER_10]] and "bold" in G.CSS[G.ANSI[G.WORSE]]


def test_every_record_stays_on_one_line_and_no_word_is_lost():
	text = G.coloured(build())
	lines = P.fitted(text)
	widest = max(P.width_of(x) for x in lines if "│" in x or "─" in x)
	assert widest <= P.MOST and max(map(P.width_of, lines)) <= widest
	assert " ".join(lines).split() == text.split()
	table = [x for x in text.split("\n") if "│" in x]
	assert [x for x in lines if "│" in x] == table


def test_a_table_line_that_is_too_wide_is_refused():
	with pytest.raises(ValueError, match="at most 236"):
		P.fitted("│ " + "x " * 200 + "│")


def test_the_tick_hands_over_the_commands_block_and_never_the_plain_text():
	tick, show = (ROOT / "scripts/tick_tables.sh").read_text(), (ROOT / "scripts/show_tables.sh").read_text()
	assert 'cat "$new"' not in tick and tick.count("scripts/show_tables.sh ") == 2
	assert "```result-table" in show and "--shown" in show


def test_the_terminal_file_is_the_coloured_table_and_the_mod_knows_its_colours(tmp_path):
	text = G.coloured(build())
	name = P.shown(text, tmp_path, "ctrl")
	assert (tmp_path / f"{name}.ansi").read_text() == "\n".join(P.fitted(text)) + "\n"
	mod = (ROOT / "tools/claude-mods/result-tables/hooks/ansi.ts").read_text()
	for code, css in G.CSS.items():
		assert f"'{code.split(';')[-1]}': '{css.split(';')[0].split(':')[1]}'" in mod
