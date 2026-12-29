"""CTRL-188 / CTRL-191: the roll/pitch error inputs against level flight, the plain altitude error; the defaults keep every earlier run."""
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
	for i, (config, want) in enumerate((({}, ("law", "law")), ({"tilt_inputs": "level"}, ("level", "law")), ({"alt_inputs": "plain"}, ("law", "plain")))):
		p = tmp_path / f"{i}.npz"
		np.savez(p, meta=ry.dumps(dict(config=config)))
		assert S.inputs_of(str(p)) == dict(zip(("tilt_inputs", "alt_inputs"), want), finer_cuts="none", hover_command="varied", sideways_sum="none")


def test_plain_altitude_drops_the_integral_and_nothing_else():
	argv = ["--a", "1", S.ALT_LAW_FLAG, "pi", "--b"]
	assert S.plain_alt_argv(argv, "law") == argv and S.plain_alt_argv(argv, "plain") == ["--a", "1", "--b"]
	with pytest.raises(SystemExit):
		S.plain_alt_argv(["--a"], "plain")
	with pytest.raises(SystemExit):
		R.config_of(R.parse(BASE + ["--alt-inputs", "plain"]))
	cfg = R.config_of(R.parse(BASE + ["--heading-weight", "3", "--alt-inputs", "plain"]))
	assert cfg.alt_inputs == "plain" and "plain altitude" in R.rule_tag(cfg)
