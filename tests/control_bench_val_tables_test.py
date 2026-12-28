"""The VAL split of the standard tables (Luiz 26/12/2026): its rates come from the files' own counts, and no TEST row enters."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from wnn.control_bench.tables.constants import SUMMARY_KEYS, TEACHER_FREE_VAL_ARMS, TEACHER_FREE_VAL_EPISODES, TEACHER_FREE_VAL_ROW_SEEDS
from wnn.control_bench.tables.formatting import with_level
from wnn.control_bench.tables.teacher_free_rows import artifact_path, teacher_free_summaries
from wnn.control_bench.tables.teacher_free_source import VAL, TeacherFreeSource
from wnn.io import research_yaml as ry

ROOT, SOURCE = Path(__file__).resolve().parents[1], TeacherFreeSource(VAL)


def reads(stem, label):
	files = [SOURCE.hold_file(stem.format(s=s)) for s in SOURCE.row_seeds(label, ())]
	return [with_level(ry.load(p), p) for p in files if ry.exists(p)]


@pytest.fixture(scope="module")
def rows():
	"""Every arm's row, rendered once: it loads each arm's reads."""
	return {r[0]: r for r in teacher_free_summaries([1, 2, 3], "mocap", 10.0, SOURCE)}


@pytest.mark.parametrize("stem,label", TEACHER_FREE_VAL_ARMS)
def test_hold_row_counts_its_own_episodes(stem, label, rows):
	have = reads(stem, label)
	if not have:
		pytest.skip("not read yet")
	assert {d["episodes"] for d in have} == {TEACHER_FREE_VAL_EPISODES}
	row = rows[label]
	assert row[1] == str(len(have))
	cell = dict(zip(("arm", "n") + SUMMARY_KEYS, row, strict=True))
	if not all("level" in d for d in have):   # CTRL-193: a seed's attitude is not flown yet
		assert (cell["stable"], cell["fails"], cell["err"]) == ("?", "?", "?")
		return
	fails, eps = sum(d["level"]["fails"] for d in have), TEACHER_FREE_VAL_EPISODES * len(have)
	assert cell["fails"] == f"{fails}/{eps}"
	assert abs(float(cell["stable"]) - 100 * (1 - fails / eps)) < 0.02


@pytest.mark.parametrize("recorded, want", [("/gone/wnn-copy/logs/controller/a/m.npz", "/live/logs/controller/a/m.npz"), ("/live/logs/controller/a/m.npz", "/live/logs/controller/a/m.npz"),
                                            ("logs/controller/a/m.npz", "/live/logs/controller/a/m.npz"), ("/elsewhere/m.npz", "/elsewhere/m.npz")])
def test_a_memory_is_found_after_its_checkout_is_gone(recorded, want):
	assert artifact_path(Path("/live"), recorded) == Path(want)


def test_only_the_named_rows_leave_the_paired_seeds():
	labels = {label for _, label in TEACHER_FREE_VAL_ARMS}
	assert set(TEACHER_FREE_VAL_ROW_SEEDS) <= labels
	assert all(SOURCE.row_seeds(label, (1, 2, 3, 4)) == (1, 2, 3) for label in labels - set(TEACHER_FREE_VAL_ROW_SEEDS))
	assert TeacherFreeSource().row_seeds("any", [1, 2]) == (1, 2)


def test_labels_fit_the_column():
	assert all(len(label) <= 46 for _, label in TEACHER_FREE_VAL_ARMS)


@pytest.mark.parametrize("experiment", ("all-in", "track"))
def test_val_table_has_no_test_row(experiment):
	run = lambda *a: subprocess.run([sys.executable, "scripts/ctrl_seed_table.py", "--experiment", experiment, "--split", "val", *a], cwd=ROOT,  # noqa: E731
		env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True)
	out = run("--pos-sensor", "mocap")
	assert out.returncode == 0, out.stderr
	assert "TWTMMG" not in out.stdout and "MLP (c)" not in out.stdout and "MPCOF" in out.stdout
	assert run().returncode != 0   # the VAL reads exist under the mocap sensor only
