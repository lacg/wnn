"""CTRL-170 heading arm: the config's refusals, the trainer choice, and the weight reaching the Rust call."""
import dataclasses as dc

import pytest

from wnn.control.reward_write_config import RewardWriteConfig
from wnn.control.reward_write_trainer import RewardWriteTrainer
from wnn.control_bench.teacher_free import rw_train as R
from wnn.control_bench.teacher_free.heading_reward_config import HeadingRewardConfig
from wnn.control_bench.teacher_free.heading_reward_trainer import HeadingRewardTrainer

BASE = ["--arm", "r3q", "--seed", "1", "--iterations", "5000"]


def test_weight_zero_is_the_plain_r3():
	cfg = R.config_of(R.parse(BASE))
	assert type(cfg) is RewardWriteConfig and R.trainer_of(cfg) is RewardWriteTrainer
	assert "heading" not in R.rule_tag(cfg)


def test_the_heading_arm_changes_only_the_weight():
	plain, cfg = R.config_of(R.parse(BASE)), R.config_of(R.parse(BASE + ["--heading-weight", "1"]))
	assert R.trainer_of(cfg) is HeadingRewardTrainer and "heading weight 1" in R.rule_tag(cfg)
	d = dc.asdict(cfg)
	assert d.pop("heading_weight") == 1.0 and d == dc.asdict(plain)


def test_refusals():
	for bad in (dict(arm="r2q", heading_weight=1.0), dict(arm="r3q", heading_weight=-1.0), dict(arm="r3q", heading_weight=float("nan"))):
		with pytest.raises(ValueError):
			HeadingRewardConfig.for_arm(**bad)


def test_the_weight_reaches_the_rust_call(monkeypatch):
	import wnn.control._accel as A
	seen = {}
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	monkeypatch.setattr(A, "reward_write_iteration_bank", lambda *a, **k: seen.update(k) or {})
	cfg = HeadingRewardConfig.for_arm("r3b", heading_weight=1.0)
	HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), cfg).step(0)
	assert seen["heading_weight"] == 1.0 and seen["bank_delta"] == cfg.bank_delta


def test_a_wheel_without_the_term_is_refused(monkeypatch):
	import wnn.control._accel as A
	monkeypatch.setattr(A, "R3_HEADING", False, raising=False)
	with pytest.raises(SystemExit):
		HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), HeadingRewardConfig.for_arm("r3q", heading_weight=1.0))
