"""CTRL-188: the roll/pitch error inputs against level flight; the default keeps every earlier run."""
import numpy as np
import pytest

from wnn.control_bench.teacher_free import run_setup as S
from wnn.control_bench.teacher_free import rw_train as R
from wnn.io import research_yaml as ry

BASE = ["--arm", "r3b", "--seed", "1", "--iterations", "5000"]


def test_law_is_the_argv_unchanged_and_level_drops_one_flag():
	argv = ["--a", "1", S.LAW_FLAG, "--b"]
	assert S.level_argv(argv, "law") == argv and S.level_argv(argv, "level") == ["--a", "1", "--b"]
	with pytest.raises(ValueError):
		S.level_argv(argv, "none")
	with pytest.raises(SystemExit):
		S.level_argv(["--a"], "level")


def test_the_option_needs_the_heading_arm_and_reaches_the_config():
	with pytest.raises(SystemExit):
		R.config_of(R.parse(BASE + ["--tilt-inputs", "level"]))
	cfg = R.config_of(R.parse(BASE + ["--heading-weight", "3", "--tilt-inputs", "level"]))
	assert cfg.tilt_inputs == "level" and "against level flight" in R.rule_tag(cfg)
	assert "level" not in R.rule_tag(R.config_of(R.parse(BASE + ["--heading-weight", "3"])))


def test_the_scorers_read_the_setting_from_the_artifact(tmp_path):
	for config, want in (({}, "law"), ({"tilt_inputs": "level"}, "level")):
		p = tmp_path / f"{want}.npz"
		np.savez(p, meta=ry.dumps(dict(config=config)))
		assert S.tilt_inputs_of(str(p)) == want
