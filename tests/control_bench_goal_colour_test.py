"""The colours of the usual controller tables against the goal, MPCOF tuned (Luiz 30/12/2026)."""
import pytest

from wnn.control_bench.tables import day_usual, goal_colour as G
from wnn.control_bench.tables.text_renderer import render_text


@pytest.mark.parametrize("value, goal, higher, name", [
	("0.89", "1.00", False, G.BETTER_10), ("0.90", "1.00", False, G.BETTER), ("1.00", "1.00", False, G.SAME), ("1.10", "1.00", False, G.WORSE_10),
	("1.11", "1.00", False, G.WORSE_50), ("1.50", "1.00", False, G.WORSE_50), ("1.51", "1.00", False, G.WORSE), ("69.86", "58.97", True, G.BETTER_10),
	("99.76", "100.00", True, G.WORSE_10), ("–", "1.00", False, None), ("?", "1.00", False, None)])
def test_grade(value, goal, higher, name):
	assert G.grade(value, goal, higher) == name


@pytest.mark.parametrize("value, name", [("0.156", G.BETTER), ("0.269", G.SAME), ("0.769", G.WORSE_10), ("0.996", G.WORSE_50), ("2.769", G.WORSE_50), ("3.201", G.WORSE)])
def test_an_angle_is_measured_against_the_5_degree_limit(value, name):
	assert G.cell_grades(("arm", "tilt °"), ("x", value), ("goal", "0.269"), 1) == [name]


def test_a_failure_share_takes_its_partners_colour():
	header, goal, row = ("controller", "succ %", "track-fail %"), ("goal", "100.0 | 100.0", "0.00 | 0.00"), ("x", "100.0 |  99.9", "0.00 | 0.09")
	assert G.cell_grades(header, row, goal, 2) == G.cell_grades(header, row, goal, 1) == [G.SAME, G.WORSE_10]


def test_the_real_tables_keep_every_character():
	report = day_usual.build()
	if not report.tables():
		pytest.skip("no stored reads on this machine")
	text = G.coloured(report)
	assert G.CODE.sub("", text) == render_text(report) + G.CODE.sub("", G.legend())
	goal_lines = [line for line in text.splitlines() if line.lstrip("│ ").startswith("MPCOF tuned")]
	assert len(goal_lines) == 3 and not any("\x1b" in line for line in goal_lines)
	assert {s for s in G.CSS if f"\x1b[{s}m" in text} == set(G.CSS)
