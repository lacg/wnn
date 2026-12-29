"""CTRL-210's table: which way is worse, and the share of a gap that goes with the thrust error. Made-up numbers."""
import pytest

from wnn.control_bench.mismatch import no_thrust_error_table as T


@pytest.mark.parametrize("column,ours,theirs,worse", [("succ %", 95.0, 99.0, 4.0), ("stable %", 100.0, 99.0, -1.0), ("pos m", 0.2, 0.15, 0.05), ("heading °", 1.0, 2.0, -1.0)])
def test_only_the_percent_columns_are_better_when_they_go_up(column, ours, theirs, worse):
	assert T.worse_by(column, ours, theirs) == pytest.approx(worse)


@pytest.mark.parametrize("column,before,after,rival,text", [("succ %", 95.0, 97.0, 99.0, "50 %"), ("tilt °", 0.4, 0.3, 0.2, "50 %"), ("tilt °", 0.4, 0.5, 0.2, "-50 %"),
	("tilt °", 0.4, 0.1, 0.2, "150 %"), ("pos m", 0.1, 0.05, 0.15, "–"), ("succ %", 100.0, 100.0, 100.0, "–")])
def test_share_of_the_gap(column, before, after, rival, text):
	assert T.share(column, before, after, rival) == text


def test_the_table_counts_the_better_and_the_equal_seeds():
	class Arm:
		name = "arm"
	row = {(t, c): 1.0 for t, c, _ in T.COLUMNS}
	better = row | {("hold", "pos m"): 0.5}
	lines = T.table(Arm, {1: (row, better), 2: (row, row)}, {"rival": row | {("hold", "pos m"): 0.5}})
	pos = next(l for l in lines if l.startswith("hold") and "pos m" in l)
	assert "1/2 =1" in pos and pos.rstrip().endswith("50 %") and len(lines) == 2 + len(T.COLUMNS)


def test_the_figure8_succ_comes_from_the_exact_count_not_the_rounded_field(monkeypatch):
	monkeypatch.setattr(T, "_track_load", lambda _: dict(success_pct=99.9, fails=2, episodes=3500, rmse3=0.1, tilt_path=1.0, heading=1.0))
	assert T.fig8_cells("any", "5.5")["5.5", "succ %"] == pytest.approx(100 - 200 / 3500)
