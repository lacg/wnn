"""CTRL-207 (varied training drones), CTRL-209 (the near-path term) and CTRL-227 (the lean term): each flag moves only itself, reaches the plant draw or the Rust call, and
is refused without the heading arm or on a wheel that lacks it."""
import dataclasses as dc
import sys

import pytest

from wnn.control_bench.teacher_free import rw_train as R
from wnn.control_bench.teacher_free import val_gate as V
from wnn.control_bench.teacher_free.heading_reward_config import HeadingRewardConfig
from wnn.control_bench.teacher_free.heading_reward_trainer import HeadingRewardTrainer

BASE = ["--arm", "r3b", "--seed", "1", "--iterations", "5000"]
HEAD = BASE + ["--heading-weight", "3"]
DRONES = ["--train-mass-range", "0.5", "1.6", "--train-lag-range", "0.2", "0.8", "--train-delay-ms", "0", "24", "--train-lag-delay-trade"]
NEAR = ["--near-weight", "1", "--near-half-m", "0.08"]
LEAN = ["--lean-weight", "1", "--lean-half-deg", "3"]


class Packed:
	dt = 0.001

	def __init__(self):
		self.mass, self.trade = None, False

	def set_train_mass_range(self, lo, hi):
		self.mass = (lo, hi)

	def set_train_lag_delay_trade(self):
		self.trade = True


def test_each_change_moves_only_its_own_fields():
	own, drones, near, lean = (R.config_of(R.parse(HEAD + x)) for x in ([], DRONES, NEAR, LEAN))
	assert (drones.train_mass_range, drones.train_lag_range, drones.train_delay_ms) == ((0.5, 1.6), (0.2, 0.8), (0.0, 24.0))
	assert dc.replace(drones, train_mass_range=None, train_lag_range=None, train_delay_ms=None, train_lag_delay_trade=False) == own
	assert dc.replace(near, near_weight=0.0, near_half_m=None) == own
	assert dc.replace(lean, lean_weight=0.0, lean_half_deg=None) == own
	assert "lean weight 1, half at 3 deg off the lean the path needs" in R.rule_tag(lean)
	assert "mass x0.5 to x1.6, drawn evenly; training motor lag 0.2 to 0.8 s; training command delay 0 to 24 ms; slow motors only with short delays" in R.rule_tag(drones)
	assert "near-path weight 1, half at 0.08 m" in R.rule_tag(near)
	assert not any(w in R.rule_tag(own) for w in ("near-path", "lean weight", "motor lag", "delay", "mass"))


def test_the_heading_arms_only():
	for extra in (DRONES, NEAR, LEAN, ["--lean-half-deg", "3"], ["--train-delay-ms", "0", "24"], ["--near-half-m", "0.08"]):
		with pytest.raises(SystemExit):
			R.config_of(R.parse(BASE + extra))


@pytest.mark.parametrize("bad", (dict(train_mass_range=(0.0, 1.6)), dict(train_mass_range=(1.6, 0.5)), dict(train_mass_range=(0.5, float("inf"))),
	dict(train_mass_range=(0.5, 1.6), train_mass_jitter=0.38), dict(train_lag_range=(-0.1, 0.8)), dict(train_lag_range=(0.8, 0.8)), dict(train_delay_ms=(-1.0, 24.0)),
	dict(train_lag_delay_trade=True), dict(train_lag_delay_trade=True, train_lag_range=(0.2, 0.8)),
	dict(near_weight=1.0), dict(near_weight=1.0, near_half_m=0.0), dict(near_weight=-1.0, near_half_m=0.08), dict(near_weight=float("nan"), near_half_m=0.08),
	dict(near_half_m=0.08), dict(lean_weight=1.0), dict(lean_weight=1.0, lean_half_deg=0.0), dict(lean_weight=-1.0, lean_half_deg=3.0), dict(lean_weight=float("nan"), lean_half_deg=3.0), dict(lean_half_deg=3.0)))
def test_refusals(bad):
	with pytest.raises(ValueError):
		HeadingRewardConfig.for_arm("r3b", heading_weight=3.0, **bad)


@pytest.fixture
def wheel(monkeypatch):
	import wnn.control._accel as A
	for flag in ("R3_HEADING", "R3_NEAR", "R3_LEAN"):
		monkeypatch.setattr(A, flag, True, raising=False)
	return A


def test_the_near_term_reaches_the_rust_call(wheel, monkeypatch):
	for extra, want in ((NEAR, (1.0, 0.08)), ([], (None, None))):   # off is not sent: an older wheel still flies the parent
		seen = {}
		monkeypatch.setattr(wheel, "reward_write_iteration_bank", lambda *a, **k: seen.update(k) or {})
		HeadingRewardTrainer(None, Packed(), R.config_of(R.parse(HEAD + extra))).step(0)
		assert (seen.get("near_weight"), seen.get("near_half")) == want and seen["heading_weight"] == 3.0
	monkeypatch.setattr(wheel, "R3_NEAR", False)
	with pytest.raises(SystemExit):
		HeadingRewardTrainer(None, Packed(), R.config_of(R.parse(HEAD + NEAR)))


def test_the_lean_term_reaches_the_rust_call_in_radians(wheel, monkeypatch):
	for extra, want in ((LEAN, (1.0, pytest.approx(0.0523598776))), ([], (None, None))):   # off is not sent
		seen = {}
		monkeypatch.setattr(wheel, "reward_write_iteration_bank", lambda *a, **k: seen.update(k) or {})
		HeadingRewardTrainer(None, Packed(), R.config_of(R.parse(HEAD + extra))).step(0)
		assert (seen.get("lean_weight"), seen.get("lean_half")) == want and "near_weight" not in seen
	monkeypatch.setattr(wheel, "R3_LEAN", False)
	with pytest.raises(SystemExit):
		HeadingRewardTrainer(None, Packed(), R.config_of(R.parse(HEAD + LEAN)))


def test_the_mass_range_reaches_the_plant_draw(wheel):
	for extra, want in ((DRONES, (0.5, 1.6)), ([], None)):
		packed = Packed()
		HeadingRewardTrainer(None, packed, R.config_of(R.parse(HEAD + extra)))
		assert packed.mass == want and packed.trade == bool(extra)
	with pytest.raises(SystemExit):
		HeadingRewardTrainer(None, type("Old", (), dict(dt=0.001))(), R.config_of(R.parse(HEAD + DRONES)))


def test_the_lag_and_the_delay_enter_after_the_setup(monkeypatch):
	"""The ladder is calibrated in setup, on the paired run's own drone; only what the trainer flies changes."""
	from wnn.control_bench.teacher_free import run_setup as S

	@dc.dataclass
	class Ec:
		train_mass_jitter: float | None = None
		train_motor_lag_range: tuple | None = None
		train_latency_ms: tuple | None = None

	for extra, want in ((DRONES, Ec(None, (0.2, 0.8), (0.0, 24.0))), ([], Ec())):
		run = type("Run", (), dict(ec0=Ec()))()
		monkeypatch.setattr(S, "setup", lambda *a, **k: run)
		monkeypatch.setattr(S, "build", lambda r: (_ for _ in ()).throw(KeyboardInterrupt))
		with pytest.raises(KeyboardInterrupt):
			R.train(R.parse(HEAD + extra), log=lambda m: None)
		assert run.ec0 == want


def test_val_gate_hands_them_to_the_trainer(monkeypatch):
	seen = []
	monkeypatch.setattr(R, "train", lambda o, log=None: seen.append(o) or (_ for _ in ()).throw(KeyboardInterrupt))
	for extra in (DRONES, NEAR, LEAN, []):
		monkeypatch.setattr(sys, "argv", ["val_gate", "--arm", "r3b", "--seed", "1", "--out-dir", "/nonexistent"] + HEAD[6:] + extra)
		with pytest.raises(KeyboardInterrupt):
			V.main()
		assert R.drones_and_near(seen[-1]) == R.drones_and_near(R.parse(HEAD + extra))
	monkeypatch.setattr(sys, "argv", ["val_gate", "--arm", "r3b", "--seed", "1"] + NEAR)
	with pytest.raises(SystemExit):
		V.main()
