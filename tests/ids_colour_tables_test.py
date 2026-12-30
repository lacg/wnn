"""The colours of the usual IDS tables (Luiz 30/12/2026)."""
import importlib.util
from pathlib import Path

import pytest

from wnn.control_bench.tables import goal_colour as G

spec = importlib.util.spec_from_file_location("ids_colour", Path(__file__).resolve().parent.parent / "scripts/ids_colour_tables.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
BOX = "│ arm    │ F1 % s1 | mean  │ ΔF1   │ FPR %  │\n│ XGB a  │   95.00±0.00  │       │ 1.00   │\n│ RF b   │   96.00±0.10  │       │ 2.00   │\n│ E      │ 96.00 | 95.70 │ -0.30 │ 1.50   │\n└──"
CIC = "arm    n F1 % val_cal FPR % val_cal │ F1 % fixed0 FPR % fixed0 │ cells M\nRF b   5  96.00±0.01   2.00±0.23 │\nE    3/3  91.00±0.43   2.10±0.13 │  96.30±0.50 0.42±0.32 │ 9.84\n"


@pytest.mark.parametrize("metric, value, goal, name", [("F1 %", "95.70", "96.00", G.WORSE_10), ("F1 %", "95.00", "96.00", G.WORSE_50), ("F1 %", "93.00", "96.00", G.WORSE),
	("F1 %", "96.10", "96.00", G.BETTER), ("acc %", "99.331", "99.33", G.SAME), ("FPR %", "0.264", "0.288", G.BETTER), ("FPR %", "2.19", "6.01", G.BETTER_10)])
def test_grade(metric, value, goal, name):
	assert C.ids_grade(metric, value, goal) == name


def codes(line):
	return [m[1] for m in G.CODE.finditer(line) if m[1] != "0"]


def test_box_the_goal_is_the_best_classical_row_and_deltas_stay_plain():
	xgb, rf, e = C.colour(BOX).split("\n")[1:4]
	assert codes(rf) == [] and codes(xgb) == [G.ANSI[G.WORSE_50], G.ANSI[G.BETTER_10]]
	assert codes(e) == [G.ANSI[G.WORSE_10], G.ANSI[G.BETTER_10]] and " -0.30 " in e


def test_cic_both_thresholds_are_held_against_the_one_goal():
	e = C.colour(CIC).split("\n")[2]
	assert codes(e) == [G.ANSI[n] for n in (G.WORSE, G.WORSE_10, G.BETTER, G.BETTER_10)] and e.endswith("9.84")


def test_no_character_changes():
	assert all(G.CODE.sub("", C.colour(t)) == t for t in (BOX, CIC))
