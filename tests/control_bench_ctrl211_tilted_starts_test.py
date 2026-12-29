"""CTRL-211: one training iteration in N flies all its episodes from starts within a wider tilt; nothing else of the run moves, off is the parent."""
import dataclasses as dc
import sys

import pytest

from wnn.control_bench.teacher_free import rw_train as R
from wnn.control_bench.teacher_free import val_gate as V
from wnn.control_bench.teacher_free.heading_reward_config import HeadingRewardConfig
from wnn.control_bench.teacher_free.heading_reward_trainer import HeadingRewardTrainer

BASE = ["--arm", "r3b", "--seed", "1", "--iterations", "5000"]
HEAD = BASE + ["--heading-weight", "3"]
TILTED = ["--start-tilt-deg", "60", "--start-tilt-every", "4"]
PACKED = type("Packed", (), dict(dt=0.001))


@pytest.fixture
def calls(monkeypatch):
	"""Every Rust call's keywords and position arguments, the learning curve's apart."""
	import wnn.control._accel as A
	seen = dict(steps=[], curve=[])
	monkeypatch.setattr(A, "R3_HEADING", True, raising=False)
	monkeypatch.setattr(A, "reward_write_iteration_bank", lambda *a, **k: seen["steps"].append((a[3:], k)) or {"mean_return": 1.0})
	monkeypatch.setattr(A, "reward_write_greedy_eval", lambda *a, **k: seen["curve"].append(k) or ([1.0], [1.0], [0.0]))
	return seen


def trainer(extra):
	return HeadingRewardTrainer(None, PACKED(), R.config_of(R.parse(HEAD + extra)))


def test_the_change_moves_only_its_own_fields():
	own, tilted = (R.config_of(R.parse(HEAD + x)) for x in ([], TILTED))
	assert (tilted.start_tilt_deg, tilted.start_tilt_every) == (60.0, 4) and tilted.tilt_deg is None
	assert dc.replace(tilted, start_tilt_deg=None, start_tilt_every=None) == own
	assert "1 iteration in 4 starts within +-60 deg of roll and of pitch" in R.rule_tag(tilted) and "roll and of pitch" not in R.rule_tag(own)


def test_one_iteration_in_four_is_tilted_and_only_its_tilt_differs(calls):
	for extra in ([], TILTED):
		t = trainer(extra)
		rows = [t.step(it) for it in range(8)]
		assert [r.get("start_tilt_deg") for r in rows] == ([None, 60.0, None, None] * 2 if extra else [None] * 8)
		assert t.config.tilt_deg is None
	own, tilted = calls["steps"][:8], calls["steps"][8:]
	assert [k["tilt_deg"] for _, k in tilted] == [None, 60.0, None, None] * 2
	for (a, k), (b, l) in zip(own, tilted, strict=True):
		assert a == b and {**l, "tilt_deg": None} == k


def test_the_learning_curve_and_the_logged_rows_keep_the_parents_starts(calls):
	t = trainer(TILTED)
	t.greedy(0)
	assert calls["curve"][0]["tilt_deg"] is None
	assert not any(t.config.flies_tilted(it) for it in range(99, 5000, 100))
	assert sum(t.config.flies_tilted(it) for it in range(5000)) == 1250


def test_a_failing_iteration_gives_the_own_starts_back(calls, monkeypatch):
	import wnn.control._accel as A
	t = trainer(TILTED)
	monkeypatch.setattr(A, "reward_write_iteration_bank", lambda *a, **k: (_ for _ in ()).throw(ValueError))
	with pytest.raises(ValueError):
		t.step(1)
	assert t.config.tilt_deg is None


@pytest.mark.parametrize("bad", (dict(start_tilt_deg=60.0), dict(start_tilt_every=4), dict(start_tilt_deg=0.0, start_tilt_every=4), dict(start_tilt_deg=90.0, start_tilt_every=4),
	dict(start_tilt_deg=float("nan"), start_tilt_every=4), dict(start_tilt_deg=60.0, start_tilt_every=0)))
def test_refusals(bad):
	with pytest.raises(ValueError):
		HeadingRewardConfig.for_arm("r3b", heading_weight=3.0, **bad)


def test_the_heading_arm_only():
	for extra in (TILTED, TILTED[:2], TILTED[2:]):
		with pytest.raises(SystemExit):
			R.config_of(R.parse(BASE + extra))


def test_val_gate_hands_it_to_the_trainer(monkeypatch):
	seen = []
	monkeypatch.setattr(R, "train", lambda o, log=None: seen.append(o) or (_ for _ in ()).throw(KeyboardInterrupt))
	monkeypatch.setattr(sys, "argv", ["val_gate", "--arm", "r3b", "--seed", "1", "--out-dir", "/nonexistent"] + HEAD[6:] + TILTED)
	with pytest.raises(KeyboardInterrupt):
		V.main()
	assert (seen[0].start_tilt_deg, seen[0].start_tilt_every) == (60.0, 4)
