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
	assert d.pop("heading_weight") == 1.0 and d.pop("start_yaw_deg") is None and d.pop("binary_credit") == "window" and d.pop("train_mix") == "hold" and d == dc.asdict(plain)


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


def test_the_start_heading_moves_only_the_training_start(monkeypatch):
	import math
	import wnn.control._accel as A
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	wide = R.config_of(R.parse(BASE + ["--heading-weight", "1", "--start-yaw-deg", "30"]))
	own = R.config_of(R.parse(BASE + ["--heading-weight", "1"]))
	assert dc.replace(wide, start_yaw_deg=None) == own
	assert "+-30 deg" in R.rule_tag(wide) and "deg of heading" not in R.rule_tag(own)
	for cfg, rad in ((wide, math.radians(30)), (own, 0.0873)):
		packed = type("P", (), dict(dt=0.001, max_initial_yaw_rad=0.0873, max_initial_yaw_rate=0.3))()
		HeadingRewardTrainer(None, packed, cfg)
		assert packed.max_initial_yaw_rad == rad and packed.max_initial_yaw_rate == 0.3


def test_the_start_heading_refusals():
	for bad in (0.0, -5.0, 181.0, float("nan")):
		with pytest.raises(ValueError):
			HeadingRewardConfig.for_arm("r3q", heading_weight=1.0, start_yaw_deg=bad)
	with pytest.raises(SystemExit):
		R.config_of(R.parse(BASE + ["--start-yaw-deg", "30"]))


def test_the_binary_credit_moves_only_itself_and_reaches_the_rust_call(monkeypatch):
	import wnn.control._accel as A
	b = ["--arm", "r3b", "--seed", "1", "--iterations", "5000", "--heading-weight", "3"]
	own, bank = R.config_of(R.parse(b)), R.config_of(R.parse(b + ["--binary-credit", "bank"]))
	assert dc.replace(bank, binary_credit="window") == own
	assert "BINARY credit bank" in R.rule_tag(bank) and "credit" not in R.rule_tag(own)
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	monkeypatch.setattr(A, "R3_BINARY_CREDIT", True, raising=False)
	for cfg, want in ((bank, "bank"), (own, None)):
		seen = {}
		monkeypatch.setattr(A, "reward_write_iteration_bank", lambda *a, **k: seen.update(k) or {})
		HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), cfg).step(0)
		assert seen.get("binary_credit") == want and seen["heading_weight"] == 3.0


def test_the_binary_credit_refusals(monkeypatch):
	import wnn.control._accel as A
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	monkeypatch.setattr(A, "R3_BINARY_CREDIT", False, raising=False)
	for bad in (dict(arm="r3q", binary_credit="bank"), dict(arm="r3b", binary_credit="movable")):
		with pytest.raises(ValueError):
			HeadingRewardConfig.for_arm(heading_weight=1.0, **bad)
	with pytest.raises(SystemExit):
		R.config_of(R.parse(["--arm", "r3b", "--seed", "1", "--iterations", "9", "--binary-credit", "bank"]))
	with pytest.raises(SystemExit):
		HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), HeadingRewardConfig.for_arm("r3b", heading_weight=1.0, binary_credit="bank"))


def test_the_train_mix_moves_only_the_training_references(monkeypatch):
	"""base = the paired run's own argv for the TRAINING flights; hold (default) = the HOLD regime, as before."""
	from wnn.control_bench.teacher_free import run_setup as S
	w3 = BASE + ["--heading-weight", "3"]
	mix, own = R.config_of(R.parse(w3 + ["--train-mix", "base"])), R.config_of(R.parse(w3))
	assert dc.replace(mix, train_mix="hold") == own
	assert "holds and figure-8s" in R.rule_tag(mix) and "figure-8" not in R.rule_tag(own)
	seen = []
	monkeypatch.setattr(S, "setup", lambda arm, seed, log=print, hold=None: seen.append(hold) or (_ for _ in ()).throw(KeyboardInterrupt))
	for extra in (["--train-mix", "base"], []):
		with pytest.raises(KeyboardInterrupt):
			R.train(R.parse(w3 + extra), log=lambda m: None)
	assert seen == [False, None]
	with pytest.raises(SystemExit):
		R.config_of(R.parse(BASE + ["--train-mix", "base"]))
	with pytest.raises(ValueError):
		HeadingRewardConfig.for_arm("r3q", heading_weight=3.0, train_mix="fig8")
