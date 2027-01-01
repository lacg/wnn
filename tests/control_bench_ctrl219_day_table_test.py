"""CTRL-219: the one controller table on the ordinary day. Made-up numbers in the files ordinary_day/read.py writes; the last test prints the real ones."""
import re

import numpy as np
import pytest

from wnn.control_bench.ordinary_day import read as reader
from wnn.control_bench.paths import REPO_ROOT, BenchPaths
from wnn.control_bench.registry import mlp_ids
from wnn.control_bench.tables import day_table as D
from wnn.control_bench.tables.constants import ONE_FIG8_COLS, ONE_HOLD_COLS
from wnn.control_bench.tables.day_constants import DAY_HOLD_COLS, DAY_NOTES, DAY_ROWS, DAY_TITLE
from wnn.control_bench.tables.day_row import CLASSICAL, RIVAL
from wnn.control_bench.tables.text_renderer import render_text
from wnn.io import research_yaml as ry

PERIODS = ("15", "5.5", "3.5")
MPCOF, BASE, PID, MLP = (next(r for r in DAY_ROWS if r.label.startswith(x)) for x in ("MPCOF", "R3-B both sets + path lean", "PID tuned", "MLP"))


@pytest.fixture
def logs(tmp_path, monkeypatch):
	monkeypatch.setenv("WNN_CTRL_LOGS", str(tmp_path))
	monkeypatch.setenv("WNN_REPO_ROOT", str(tmp_path))
	np.savez(tmp_path / "m.npz", output_cells=np.array([[n, a, 1] for n in range(4) for a in range(2000)], np.int64), output_conns=np.zeros(96, np.int64),
		thresholds=np.zeros(360, np.float32), meta=ry.dumps(dict(train_s=1.0)))
	return tmp_path


def publish(row, seed=1, pos=0.2, fails=35, tilt_stable=100.0, tasks=("hold", *PERIODS), attitude=True):
	name = row.name(seed)
	for task in tasks:
		hold = task == "hold"
		p = row.hold_file(name) if hold else row.track_file(name, float(task))
		scored = dict(err=4.6, pos=pos, fails=fails, track_fail=0, n_succ=3500.0, pos_succ=pos, tilt_stable_pct=tilt_stable, artifact="m.npz") if hold else dict(
			success_pct=100.0 - seed, rmse3=0.1, rmse_xy=0.09, med_xy=0.07, med3=0.08, max3=0.3, fails=0, track_fail_pct=0.0)
		ry.dump(dict(controller=name, split="TEST", episodes=3500, **scored), p)
		if attitude:
			seen = dict(fails=fails, err=4.6, tilt=0.3, heading=4.5) if hold else dict(tilt_path=1.0, heading=4.0)
			ry.dump(seen, p.parent / ("level_attitude" if hold else "path_attitude") / p.name)


def table():
	return D.build_day().tables()[0]


def cells(label):
	t = table()
	return next(dict(zip(t.header[:len(DAY_HOLD_COLS) + 1], r)) | {"fig8": r[-len(ONE_FIG8_COLS):]} for r in t.rows if r[0] == label)


def test_tilt_stable_is_the_only_new_column_and_stands_beside_stable():
	assert tuple(c for c in DAY_HOLD_COLS if c != "tilt stable %") == ONE_HOLD_COLS
	assert DAY_HOLD_COLS[DAY_HOLD_COLS.index("stable %") + 1] == "tilt stable %"


def test_the_order_is_mpcof_r3_pid_then_the_learned_rivals(logs):
	for row in (MLP, PID, BASE, MPCOF):
		publish(row)
	t = table()
	assert [r[0] for r in t.rows] == [r.label for r in (MPCOF, BASE, PID, MLP)] and t.seps == (1, 1, 2)
	assert all(len(r) == len(t.header) for r in t.rows)


def test_a_row_is_the_mean_over_its_seeds_and_n_counts_them(logs):
	publish(BASE, 1, pos=0.1, fails=0, tilt_stable=100.0), publish(BASE, 3, pos=0.3, fails=70, tilt_stable=99.0)
	c = cells(BASE.label)
	assert (c["n"], c["pos m"], c["fails"], c["stable %"], c["tilt stable %"], c["succ %"]) == ("2", "0.200", "70/7000", "99.00", "99.50", "100.00")
	assert c["fig8"][0] == "98.0 | 98.0 | 98.0" and c["training"] == "?" and c["KB full"] == "33"


def test_a_learned_rivals_training_is_its_trainers_clock(logs, monkeypatch):
	monkeypatch.setitem(mlp_ids.PAIRS["day"], "data", str(logs))
	publish(MLP, 1)
	assert cells(MLP.label)["training"] == "?"
	ry.dump(dict(rows=[dict(train_s=3000.0, val_s=300.0), dict(train_s=3600.0, val_s=300.0)]), logs / "mlpdayc5_s1__val.yaml")   # an MLP, each setting timed
	assert cells(MLP.label)["training"] == "2.0 h"
	ry.dump(dict(rows=[dict(val_s=600.0)], train_s=6600.0), logs / "mlpdayc5_s1__val.yaml")   # an SF-PPO
	assert cells(MLP.label)["training"] == "2.0 h"


def test_one_lost_flight_never_prints_100(logs):
	publish(MPCOF, tilt_stable=100.0 * 3499 / 3500)
	assert cells(MPCOF.label)["tilt stable %"] == "99.97"


def test_a_seed_half_read_does_not_count(logs):
	publish(BASE, 1), publish(BASE, 2, tasks=("hold", "15"))
	assert cells(BASE.label)["n"] == "1"
	publish(MLP, 1, tasks=("hold",))
	assert MLP.label not in [r[0] for r in table().rows]


def test_a_missing_attitude_read_is_unknown(logs):
	publish(BASE, attitude=False)
	c = cells(BASE.label)
	assert c["stable %"] == c["tilt °"] == "?" and c["fig8"][-2] == "? | ? | ?"


def test_the_old_conditions_and_private_drones_never_enter(logs):
	publish(MPCOF)
	folder = BASE.folder()
	for name in ("ctrl219r3bd_s1_15k__all+pos-mocap__10s", "ctrl219r3bd_s1_15k__day+pos-mocap__10s__private"):
		ry.dump({}, folder / f"{name}.yaml")
	assert [r[0] for r in table().rows] == [MPCOF.label]


def test_nothing_read_yet_is_one_sentence(logs):
	assert render_text(D.build_day()) == "The ordinary day: no row is read on TEST yet.\n"


def test_the_table_looks_where_the_reader_writes(logs):
	for task in ("hold", *PERIODS):
		o = reader.parse(["--artifact", "m.npz", "--seed", "1", "--name", BASE.name(1), "--task", task, "--out-dir", str(BASE.folder())])
		assert reader.out_path(o) == str(BASE.hold_file(BASE.name(1)) if task == "hold" else BASE.track_file(BASE.name(1), float(task)))


def test_every_row_is_a_run_its_launcher_flies():
	specs = "".join(p.read_text() for p in (REPO_ROOT / "experiments" / "controller").glob("*.toml")) + "".join(p.read_text() for p in (REPO_ROOT / "scripts").glob("ctrl2*.sh"))
	for r in DAY_ROWS:
		if r.kind == RIVAL:
			assert r.name(1) in mlp_ids.PAIR_IDS
		elif r.kind != CLASSICAL:
			assert r.run.startswith(r.story) and r.run.removeprefix(r.story).split("_s")[0] in specs


def test_labels_are_short_name_the_story_and_name_one_row():
	assert len({r.label for r in DAY_ROWS}) == len(DAY_ROWS)
	assert all(len(r.label) <= 42 and re.search(r"\(CTRL-\d+\)$", r.label) for r in DAY_ROWS)


def test_dropped_stories_and_tuning_numbers_are_not_in_it():
	text = " ".join((DAY_TITLE, *DAY_NOTES, *(r.label for r in DAY_ROWS)))
	assert not re.search(r"\bVAL\b|validation|score|CTRL-211|CTRL-218", text)


def test_the_real_files_print():
	if not (BenchPaths.from_env().logs / "ctrl220" / "data" / "test").is_dir():
		pytest.skip("not on this host")
	c = cells(MPCOF.label)
	assert (c["n"], c["stable %"], c["tilt stable %"], c["pos m"]) == ("1", "58.97", "100.00", "0.178")
