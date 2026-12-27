"""CTRL-192: the figure-8 attitude columns on which a perfect flight scores 0 degrees (scoring/path_attitude.py)."""
import math

import pytest

from wnn.control_bench.scoring import path_attitude as PA
from wnn.control_bench.tables import constants as C, track_read as TR
from wnn.io import research_yaml as ry

READ = dict(success_pct=99.5, fails=18, episodes=3500, rmse3=0.1677, rmse_xy=0.1295)


def test_the_reference_is_the_path_alone():
	"""No position law (gain ~0), the scored instant, and a rival keeps flying its own 1 rad/s law."""
	assert PA.reference_kwargs(False) == {"track_att_ref": "now", "pos_omega": PA.NO_LAW}
	assert PA.reference_kwargs(True) == {"track_att_ref": "now", "pos_omega_n": PA.NO_LAW, "teacher_pos_omega": 1.0}
	pull = PA.NO_LAW ** 2 * 1.0 + 2 * PA.NO_LAW * 3.0   # m/s^2 at 1 m and 3 m/s of error
	assert math.degrees(pull / 9.81) < 1e-4


@pytest.mark.parametrize("period, steepest", ((15.0, 3.5), (5.5, 17.7), (3.5, 36.7)))
def test_a_perfect_flight_can_score_zero(period, steepest):
	"""The path never needs more than the scorers' 40 deg clamp, so the reference is never cut."""
	w, most = 2 * math.pi / period, 0.0
	for i in range(4000):
		p = w * period * i / 4000
		ax, ay = -w * w * math.sin(p) + 0.78 * w * math.cos(p), -2 * w * w * math.sin(2 * p) + 0.78 * w * math.cos(2 * p)
		most = max(most, math.degrees(math.atan(math.hypot(ax, ay) / 9.81)))
	assert most == pytest.approx(steepest, abs=0.1) and most < 40


def test_a_flight_that_moved_is_refused():
	assert PA.moved(READ, dict(READ)) == []
	assert PA.moved(READ, dict(READ, rmse3=0.16771)) == ["rmse3"]
	assert PA.moved(READ, dict(READ, fails=19)) == ["fails"]
	nan = float("nan")
	assert PA.moved(dict(READ, rmse3=nan), dict(READ, rmse3=nan)) == [] and PA.moved(dict(READ, rmse3=nan), READ) == ["rmse3"]


def test_the_printed_mpcof_row_is_compared_at_its_decimals():
	probe = dict(READ, rows={})
	assert PA.moved(probe, dict(READ, success_pct=99.4857, rmse3=0.167696, rmse_xy=0.129502)) == []
	assert PA.moved(probe, dict(READ, rmse3=0.16779)) == ["rmse3"]
	assert PA.moved(probe, dict(READ, fails=17)) == ["fails"]


def test_the_table_shows_the_read_or_a_question_mark(tmp_path):
	a, b = tmp_path / "x_s1__track_fig8_T3.5.yaml", tmp_path / "x_s2__track_fig8_T3.5.yaml"
	for p in (a, b):
		ry.dump(dict(READ), p)
	PA.out_path(a).parent.mkdir()
	ry.dump(dict(tilt_path=2.0, heading=1.0), PA.out_path(a))
	i, j = C.TRACK_COLS.index("tilt vs path °"), C.TRACK_COLS.index("heading °")
	one, two = TR._track_load(a), TR._track_load(b)
	assert (TR._track_cells(one)[i], TR._track_cells(one)[j]) == ("2.00", "1.00")
	assert TR._track_cells(two)[i] == "?"
	assert TR._track_mean_row("x", {1: one, 2: two}, [1, 2])[1 + i] == "?"   # never a partial mean
	ry.dump(dict(tilt_path=4.0, heading=3.0), PA.out_path(b))
	assert TR._track_mean_row("x", {1: one, 2: TR._track_load(b)}, [1, 2])[1 + i] == "3.00"


def test_the_misleading_columns_left():
	shown = [lab for lab, _ in C.TRACK_MERGED_COLS]
	assert shown[-2:] == ["OURS tilt vs path °", "OURS heading °"]
	assert not [lab for lab in shown if "trk-stbl" in lab or "err" in lab or "steady" in lab]
