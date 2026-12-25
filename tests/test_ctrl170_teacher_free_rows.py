"""CTRL-170: the teacher-free rows of the all-in SUMMARY: read from the arms' TEST files, shown only on their own cell
(mocap, 10 s), an unread arm hidden. Run: pytest tests/test_ctrl170_teacher_free_rows.py"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wnn.control_bench.tables.constants import SUMMARY_KEYS, TEACHER_FREE_ARMS  # noqa: E402
from wnn.control_bench.tables.teacher_free_rows import teacher_free_summaries  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402


@pytest.fixture
def logs(tmp_path, monkeypatch):
	monkeypatch.setenv("WNN_CTRL_LOGS", str(tmp_path))
	monkeypatch.setenv("WNN_REPO_ROOT", str(tmp_path))
	d = tmp_path / "ctrl170" / "data" / "test"
	d.mkdir(parents=True)
	arm = TEACHER_FREE_ARMS[1][0]
	for s, fails in ((1, 35), (2, 0)):
		np.savez(tmp_path / f"m{s}.npz", output_cells=np.zeros((8000, 3), np.int64), meta=ry.dumps_line(dict(train_s=1200.0)))
		ry.dump(dict(err=2.0 + s, steady=1.0, pos=0.2, fails=fails, episodes=3500, track_fail=7, n_succ=3493, tilt_succ=2.0,
			pos_succ=0.1, artifact=f"m{s}.npz"), str(d / f"{arm}_s{s}__all+pos-mocap__10s.yaml"))
	return tmp_path


def test_row_is_the_mean_of_the_read_seeds(logs):
	rows = teacher_free_summaries([1, 2, 3], "mocap", 10.0)
	assert [r[0] for r in rows] == [TEACHER_FREE_ARMS[1][1]]   # the other arm has no read: no row
	row = dict(zip(("arm", "n") + SUMMARY_KEYS, rows[0]))
	assert (row["n"], row["stable"], row["err"], row["fails"], row["succ"]) == ("2", "99.50", "3.500", "35/7000", "99.80")
	assert (row["cells"], row["kb"], row["min"]) == ("0.008", "2", "20")


@pytest.mark.parametrize("sensor,horizon", [(None, 10.0), ("", 10.0), ("mocap", 50.0), ("flowdeck", 10.0)])
def test_no_row_on_another_cell(logs, sensor, horizon):
	assert teacher_free_summaries([1, 2], sensor, horizon) == []
