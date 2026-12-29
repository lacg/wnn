"""CTRL-217: the reader without the thrust error finds a memory through its normal TEST read, and writes where the one table looks. No flight."""
import re

import pytest

from wnn.control_bench.mismatch import no_thrust_error as N
from wnn.control_bench.paths import REPO_ROOT
from wnn.control_bench.tables.constants import ONE_R3_CONTENDERS
from wnn.control_bench.tables.teacher_free_source import R3_NO_ERROR, TeacherFreeSource
from wnn.io import research_yaml as ry

NAME = "ctrl212r3bqz_s3_15k"


@pytest.fixture
def logs(tmp_path, monkeypatch):
	monkeypatch.setenv("WNN_CTRL_LOGS", str(tmp_path))
	monkeypatch.delenv("CTRL210_DATA", raising=False)
	(tmp_path / "ctrl212" / "data" / "test").mkdir(parents=True)
	return tmp_path


def publish(logs, npz):
	ry.dump(dict(artifact=npz), str(logs / "ctrl212" / "data" / "test" / f"{NAME}__all+pos-mocap__10s.yaml"))


def test_the_normal_read_names_the_memory(logs):
	publish(logs, "/x/data/both/ctrl170r3b_s3__it15000.npz")
	assert N.memory_of(NAME) == ("r3b", 3, "/x/data/both/ctrl170r3b_s3__it15000.npz")


@pytest.mark.parametrize("npz", ("/x/ctrl170r3b_s3.npz", "/x/ctrl170r3b_s2__it15000.npz"))
def test_another_memory_is_refused(logs, npz):
	publish(logs, npz)
	with pytest.raises(SystemExit, match="15 000 it"):
		N.memory_of(NAME)


def test_the_table_reads_the_files_the_reader_writes(logs):
	source, folder = TeacherFreeSource(R3_NO_ERROR), N.out_dir()
	assert str(source.hold_file(NAME)) == f"{folder}/{N.stem(NAME, 'hold')}.yaml"
	assert all(str(source.track_file(NAME, "all", float(t))) == f"{folder}/{N.stem(NAME, t)}.yaml" for t in ("15", "5.5", "3.5"))


def test_an_arm_that_reads_itself_without_the_error_is_found_in_its_own_folder(logs):
	own = logs / "ctrl212" / "data" / "test" / f"{N.stem(NAME, 'hold')}.yaml"
	ry.dump({}, str(own))
	assert TeacherFreeSource(R3_NO_ERROR).hold_file(NAME) == own


def test_the_waiter_reads_every_contender_of_the_one_table():
	script = (REPO_ROOT / "scripts" / "ctrl217_no_thrust_error.sh").read_text()
	stories = re.search(r'^STORIES="([^"]+)"$', script, re.M).group(1).split()
	assert sorted(set(stories) - {"ctrl207"}) == sorted(c.strip("()").lower().replace("-", "") for c in ONE_R3_CONTENDERS if c != "(CTRL-218)")   # CTRL-218 reads itself without the error; a story that is missing there never gets a row; CTRL-207 was not adopted (29/12) after its waiter had started
