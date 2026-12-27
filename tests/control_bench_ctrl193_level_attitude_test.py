"""CTRL-193: the hold table's attitude columns on which a perfect hover scores 0 degrees (scoring/level_attitude.py)."""
import math

import numpy as np
import pytest

from wnn.control_bench.scoring import level_attitude as LA, path_attitude as PA
from wnn.control_bench.tables import constants as C, formatting as F, seed_rows as SR
from wnn.io import research_yaml as ry

READ = dict(controller="x_s1", err=2.0, steady=1.5, pos=0.2, fails=7, episodes=3500, track_fail=7, n_succ=3493, tilt_succ=2.0, pos_succ=0.1)
LEVEL = dict(fails=35, err=0.5, tilt=0.3, heading=0.4)


def flight(err, hold_deg, tilt_sum=0.0):
	return dict(err=np.array(err, float), axes=dict(hold_norm=math.radians(hold_deg), hold_yaw=math.radians(0.25)), n_succ=len(err), tilt=tilt_sum, pos_succ=0.1)


def test_the_window_is_the_flights_last_fifth():
	assert LA.window_start(10000) == 8000
	# 3 deg on the way for 8 s, then exactly level: whole-flight means 2.4 (10 s) and 3.0 (8 s) -> 0 after arrival
	w = LA.window(flight([2.4, 2.4], 0.0, 4.8), flight([3.0, 3.0], 0.0, 6.0), 10000, 8000)
	assert (w["episodes"], w["fails"], w["diverged"]) == (2, 0, 0)
	assert w["err_sum"] == pytest.approx(0, abs=1e-9) and w["tilt"] == pytest.approx(0, abs=1e-9) and w["heading"] == pytest.approx(0.25)


def test_the_bar_and_a_diverged_episode():
	nan = float("nan")
	w = LA.window(flight([1.0, 1.2, nan], 5.5), flight([0.0, 0.0, 1.0], 0.0), 10000, 8000)   # windows of 5, 6 and none
	assert (w["episodes"], w["fails"], w["diverged"]) == (3, 2, 1) and w["err_sum"] == pytest.approx(11.0)


def test_a_window_that_disagrees_with_the_scorer_is_refused():
	with pytest.raises(SystemExit, match="window mean"):
		LA.window(flight([1.0], 4.9), flight([0.0], 0.0), 10000, 8000)


def test_a_flight_that_moved_is_refused():
	assert LA.moved(READ, 3493, 349.3) == []
	assert LA.moved(READ, 3492, 349.2) == ["n_succ"] and LA.moved(READ, 3493, 349.31) == ["pos_succ"]
	printed = dict(READ, controller="mpcofBt+ai-pi", n_succ=3500, pos_succ=0.149747)
	assert LA.moved(printed, 3500, 0.1497473 * 3500) == [] and LA.moved(printed, 3500, 0.149749 * 3500) == ["pos_succ"]
	assert LA.moved(dict(printed, unit_seeds=[1]), 3500, 0.1497473 * 3500) == ["pos_succ"]


def test_a_stored_read_names_its_flight():
	hold = PA.task_of(dict(horizon_s=10.0))
	assert (hold.kind, hold.seconds) == ("hold", 10.0)
	assert PA.task_of(dict(period_s=5.5, laps=3)).kind == "fig8"


def cells(level):
	return {**F.fmt_cell(F.raw_of(dict(READ, level=level) if level else READ)), **F.fmt_tb(1000, 5)}


def row(vals):
	return dict(zip(("n",) + C.SUMMARY_KEYS, vals, strict=True))


def test_the_table_reads_level_flight_or_a_question_mark():
	r = row(SR.summary_cells([cells(LEVEL), cells(dict(LEVEL, fails=0, err=1.5))]))
	assert (r["stable"], r["att_fail"], r["err"], r["tilt"], r["heading"], r["fails"], r["pos"]) == ("99.50", "0.50", "1.000", "0.300", "0.400", "35/7000", "0.200")
	r = row(SR.summary_cells([cells(LEVEL), cells(None)]))   # never a partial mean, never the old numbers
	assert [r[k] for k in ("stable", "att_fail", "err", "tilt", "heading", "fails")] == ["?"] * 6 and (r["pos"], r["succ"]) == ("0.200", "99.80")
	assert row(SR.single_summary("x", dict(READ, level=LEVEL))[1:])["err"] == "0.500"
	assert row(SR.single_summary("x", READ)[1:])["err"] == "?"


def test_the_misleading_columns_left():
	assert "steady" not in C.SUMMARY_KEYS and not [lab for _, lab, _ in C.SEED_KEYS if "steady" in lab]


def test_the_wide_history_view_keeps_the_old_read():
	assert SR.single_row("x", dict(READ, level=LEVEL), len(C.EXP_COLUMNS) + 1)[1:4] == ["0.20", "2.000", "1.500"]


def test_the_read_is_found_beside_the_stored_one(tmp_path):
	p = tmp_path / "x__10s.yaml"
	assert "level" not in F.with_level(READ, p)
	LA.out_path(p).parent.mkdir()
	ry.dump(LEVEL, LA.out_path(p))
	assert F.with_level(READ, p)["level"] == LEVEL
