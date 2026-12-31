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
	assert d.pop("heading_weight") == 1.0 and d.pop("start_yaw_deg") is None and d.pop("binary_credit") == "window" and d.pop("train_mix") == "hold"
	assert d.pop("train_mass_jitter") is None and d.pop("patience") == 0 and d.pop("patience_gain_pct") == 0.2 and d.pop("compare_at") is None
	assert d.pop("rate_weight") == 0.0 and d.pop("rate_half") is None and d.pop("rate_against") == "rest" and d.pop("sideways_sum") == "none" and d.pop("tilt_inputs") == "law" and d.pop("alt_inputs") == "law" and d.pop("heading_half_deg") is None and d.pop("finer_cuts") == "none" and all(d.pop(k) is None for k in ("train_mass_range", "train_lag_range", "train_delay_ms", "near_half_m", "lean_half_deg", "start_tilt_deg", "start_tilt_every")) and d.pop("near_weight") == 0.0 and d.pop("lean_weight") == 0.0 and d.pop("train_lag_delay_trade") is False and d.pop("hover_command") == "varied" and d.pop("ordinary_day") is None and d == dc.asdict(plain)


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
	monkeypatch.setattr(S, "setup", lambda arm, seed, log=print, hold=None, tilt_inputs="law", alt_inputs="law", finer_cuts="none", hover_command="varied", sideways_sum="none": seen.append(hold) or (_ for _ in ()).throw(KeyboardInterrupt))
	for extra in (["--train-mix", "base"], []):
		with pytest.raises(KeyboardInterrupt):
			R.train(R.parse(w3 + extra), log=lambda m: None)
	assert seen == [False, None]
	with pytest.raises(SystemExit):
		R.config_of(R.parse(BASE + ["--train-mix", "base"]))
	with pytest.raises(ValueError):
		HeadingRewardConfig.for_arm("r3q", heading_weight=3.0, train_mix="fig8")


HEAD = BASE + ["--heading-weight", "3"]


def test_length_and_mass_are_the_heading_arms():
	for extra in (["--train-mass-jitter", "0.38"], ["--patience", "6"], ["--compare-at", "1000"]):
		R.config_of(R.parse(HEAD + extra))
		with pytest.raises(SystemExit):
			R.config_of(R.parse(BASE + extra))
	for bad in (dict(train_mass_jitter=1.0), dict(patience=-1), dict(compare_at=150), dict(compare_at=9000)):
		with pytest.raises(ValueError):
			HeadingRewardConfig.for_arm("r3q", iterations=5000, heading_weight=3.0, **bad)


def fake_run(monkeypatch, returns, **knobs):
	"""A training whose greedy return at the k-th learning-curve point is returns(k); (iterations flown, compare calls)."""
	import wnn.control._accel as A
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	st = dict(mean_return=0.0, lost_frac=0.0, adv_sd=0.0, keys=0, committed=0, changed=0, cap=0, capped=0)
	monkeypatch.setattr(A, "reward_write_iteration_bank", lambda *a, **k: dict(st))
	monkeypatch.setattr(A, "output_bank_asymmetry", lambda c: [], raising=False)
	points = iter(range(10 ** 6))
	monkeypatch.setattr(A, "reward_write_greedy_eval", lambda *a, **k: ([returns(next(points))], [500], [0]))
	cfg = HeadingRewardConfig.for_arm("r3q", heading_weight=3.0, **knobs)
	t, seen = HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), cfg, log=lambda *_: None), []
	t.on_compare = lambda: seen.append(len(t.history))
	t.train()
	return len(t.history), seen


def test_patience_stops_a_flat_run_and_not_a_rising_one(monkeypatch):
	assert fake_run(monkeypatch, lambda k: 5000.0, iterations=9000, patience=6) == (3500, [])
	assert fake_run(monkeypatch, lambda k: 5000.0 * 1.001 ** k, iterations=9000, patience=6) == (9000, [])
	assert fake_run(monkeypatch, lambda k: 5000.0, iterations=9000) == (9000, [])


def test_the_compare_point_is_reached_before_patience_may_stop(monkeypatch):
	assert fake_run(monkeypatch, lambda k: 5000.0, iterations=9000, patience=6, compare_at=5000) == (5000, [5000])
	assert fake_run(monkeypatch, lambda k: 5000.0, iterations=9000, patience=6, compare_at=2000) == (3500, [2000])


RATE = HEAD + ["--rate-weight", "1", "--rate-half", "0.35"]


def test_the_rate_term_moves_only_itself_and_reaches_the_rust_call(monkeypatch):
	import wnn.control._accel as A
	own, rate = R.config_of(R.parse(HEAD)), R.config_of(R.parse(RATE))
	assert dc.replace(rate, rate_weight=0.0, rate_half=None) == own
	assert "roll/pitch-rate weight 1, half at 0.35 rad/s" in R.rule_tag(rate) and "rate weight" not in R.rule_tag(own)
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	monkeypatch.setattr(A, "R3_RATE", True, raising=False)
	for cfg, want in ((rate, (1.0, 0.35)), (own, (None, None))):
		seen = {}
		monkeypatch.setattr(A, "reward_write_iteration_bank", lambda *a, **k: seen.update(k) or {})
		HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), cfg).step(0)
		assert (seen.get("rate_weight"), seen.get("rate_half")) == want and seen["heading_weight"] == 3.0


def test_the_rate_against_the_path_moves_only_itself_and_reaches_the_rust_call(monkeypatch):
	import wnn.control._accel as A
	rest, path = R.config_of(R.parse(RATE)), R.config_of(R.parse(RATE + ["--rate-against", "path"]))
	assert dc.replace(path, rate_against="rest") == rest
	assert "from the rate the path needs" in R.rule_tag(path) and "the path needs" not in R.rule_tag(rest)
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	monkeypatch.setattr(A, "R3_RATE", True, raising=False)
	monkeypatch.setattr(A, "R3_RATE_PATH", True, raising=False)
	for cfg, want in ((path, "path"), (rest, None)):   # rest is not sent: an older wheel still flies CTRL-185
		seen = {}
		monkeypatch.setattr(A, "reward_write_iteration_bank", lambda *a, **k: seen.update(k) or {})
		HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), cfg).step(0)
		assert seen.get("rate_against") == want and seen["rate_weight"] == 1.0
	monkeypatch.setattr(A, "R3_RATE_PATH", False, raising=False)
	with pytest.raises(SystemExit):   # a wheel that cannot measure it
		HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), path)
	with pytest.raises(ValueError):
		HeadingRewardConfig.for_arm("r3q", heading_weight=3.0, rate_against="path")
	with pytest.raises(ValueError):
		HeadingRewardConfig.for_arm("r3q", heading_weight=3.0, rate_weight=1.0, rate_half=0.3, rate_against="teacher")
	with pytest.raises(SystemExit):
		R.config_of(R.parse(BASE + ["--rate-against", "path"]))


def test_the_rate_term_refusals(monkeypatch):
	import wnn.control._accel as A
	for bad in (dict(rate_weight=1.0), dict(rate_weight=1.0, rate_half=0.0), dict(rate_weight=1.0, rate_half=float("nan")),
	            dict(rate_weight=-1.0, rate_half=0.35), dict(rate_weight=float("inf"), rate_half=0.35), dict(rate_half=0.35)):
		with pytest.raises(ValueError):
			HeadingRewardConfig.for_arm("r3q", heading_weight=3.0, **bad)
	for extra in (["--rate-weight", "1", "--rate-half", "0.35"], ["--rate-half", "0.35"]):
		with pytest.raises(SystemExit):
			R.config_of(R.parse(BASE + extra))
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	monkeypatch.setattr(A, "R3_RATE", False, raising=False)
	with pytest.raises(SystemExit):   # a wheel without the term
		HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), R.config_of(R.parse(RATE)))


def test_val_gate_hands_the_rate_term_to_the_trainer(monkeypatch):
	import sys
	from wnn.control_bench.teacher_free import val_gate as V
	seen = []
	monkeypatch.setattr(R, "train", lambda o, log=None: seen.append(o) or (_ for _ in ()).throw(KeyboardInterrupt))
	for extra, want in ((RATE[4:], (1.0, 0.35, "rest")), (RATE[4:] + ["--rate-against", "path"], (1.0, 0.35, "path")), (HEAD[4:], (0.0, None, "rest"))):
		monkeypatch.setattr(sys, "argv", ["val_gate", "--arm", "r3q", "--seed", "1", "--out-dir", "/nonexistent"] + extra)
		with pytest.raises(KeyboardInterrupt):
			V.main()
		assert (seen[-1].rate_weight, seen[-1].rate_half, seen[-1].rate_against) == want
	monkeypatch.setattr(sys, "argv", ["val_gate", "--arm", "r3q", "--seed", "1", "--rate-weight", "1", "--rate-half", "0.35"])
	with pytest.raises(SystemExit):
		V.main()


def test_the_heading_half_moves_only_itself_and_reaches_the_rust_call(monkeypatch):
	import math, sys
	import wnn.control._accel as A
	from wnn.control_bench.teacher_free import val_gate as V
	own, sharp = R.config_of(R.parse(HEAD)), R.config_of(R.parse(HEAD + ["--heading-half-deg", "10"]))
	assert dc.replace(sharp, heading_half_deg=None) == own
	assert "heading term half at 10 deg" in R.rule_tag(sharp) and "heading term half" not in R.rule_tag(own)
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	monkeypatch.setattr(A, "R3_HEADING_HALF", True, raising=False)
	for cfg, want in ((sharp, math.radians(10.0)), (own, None)):   # None is not sent: an older wheel still flies the first form
		seen = {}
		monkeypatch.setattr(A, "reward_write_iteration_bank", lambda *a, **k: seen.update(k) or {})
		HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), cfg).step(0)
		assert seen.get("heading_half") == want and seen["heading_weight"] == 3.0
	monkeypatch.setattr(A, "R3_HEADING_HALF", False, raising=False)
	with pytest.raises(SystemExit):   # a wheel without it
		HeadingRewardTrainer(None, type("P", (), dict(dt=0.001))(), sharp)
	for bad in (0.0, -1.0, 181.0, float("nan")):
		with pytest.raises(ValueError):
			HeadingRewardConfig.for_arm("r3q", heading_weight=3.0, heading_half_deg=bad)
	with pytest.raises(SystemExit):
		R.config_of(R.parse(BASE + ["--heading-half-deg", "10"]))
	got = []
	monkeypatch.setattr(R, "train", lambda o, log=None: got.append(o) or (_ for _ in ()).throw(KeyboardInterrupt))
	for extra, want in ((["--heading-half-deg", "10"], 10.0), ([], None)):
		monkeypatch.setattr(sys, "argv", ["val_gate", "--arm", "r3q", "--seed", "1", "--out-dir", "/nonexistent"] + HEAD[4:] + extra)
		with pytest.raises(KeyboardInterrupt):
			V.main()
		assert got[-1].heading_half_deg == want
