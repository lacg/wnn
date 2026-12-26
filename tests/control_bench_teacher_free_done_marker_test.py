"""A teacher-free run that ends rc=0 leaves its .done (26/12/2026: CTRL-184's launcher waited for a marker the driver never wrote)."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from wnn.control_bench.experiment import teacher_free_driver as M


@pytest.mark.parametrize("rc", (0, 1))
def test_done_marker_follows_the_exit_code(tmp_path, monkeypatch, rc):
	arm = SimpleNamespace(registry_arm="armx", what="w")
	d = SimpleNamespace(out_dir=tmp_path, spec=SimpleNamespace(arm=lambda _: arm, log_tag="T", abi=118, est_hours=1, end_note="n"),
		log=lambda _: None, wait_host=lambda _: None, check_build=lambda *_: None, argv=lambda toks: toks, child_env=dict)
	d.tag, d.run_out, d.done_marker = (lambda a, s: f"{a}_s{s}"), (lambda t: tmp_path / f"{t}.out"), (lambda t: tmp_path / f"{t}.done")
	monkeypatch.setattr(M.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=rc))
	assert M.TeacherFreeDriver.fly(d, "armx", 1, ["x"], "sha") == rc
	assert Path(tmp_path / "armx_s1.done").exists() == (rc == 0)
