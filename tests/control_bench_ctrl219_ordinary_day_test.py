"""CTRL-219: the ordinary day reaches every scorer call and the trainer, with the same flights for every row; every other cell and run stays as it was."""
import dataclasses as dc
import math

import numpy as np
import pytest

from wnn.control_bench.ordinary_day import read as D
from wnn.control_bench.ordinary_day.cells import CONDITIONS, DAY
from wnn.control_bench.ordinary_day.flyer import Flyer
from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring.gates import PLANT_MAP, bound
from wnn.control_bench.teacher_free import rw_train as R

DRONE = D.PRIVATE_FIRST
HEAD = ["--arm", "r3b", "--seed", "1", "--iterations", "500", "--heading-weight", "3", "--train-mix", "base", "--rate-weight", "1", "--rate-half", "0.3"]
NEW = HEAD + ["--hover-command", "nominal", "--ordinary-day", "day"]


@pytest.fixture(autouse=True)
def mocap(monkeypatch):
	monkeypatch.setenv("ALLIN_POS_SENSOR", "mocap")


def named(call):
	return bound(call.real, call.args, call.kwargs)


def test_the_ruled_numbers():
	day = dict(zip(__import__("ram_controller").ordinary_day_fields(), DAY.fields(wear_per_flight=True), strict=True))
	assert (day["thrust_shared"], day["thrust_motor"], day["wear_max"]) == (0.05, 0.03, 0.15)
	assert [day[f"att_std_{a}"] for a in ("roll", "pitch", "yaw")] == [0.8, 0.6, 6.0] and [day[f"att_clip_{a}"] for a in ("roll", "pitch", "yaw")] == [1.8, 1.5, 10.0]
	assert (day["battery"], day["v_reset_lo"], day["v_reset_hi"]) == (1.0, 3.45, 4.2)
	assert (DAY.mass, DAY.inertia, DAY.delay_ms, DAY.noise, DAY.torque_axis_jitter) == (0.10, 0.20, (8.0, 12.0), 1.0, 0.0)


@pytest.mark.parametrize("task", ("hold", "3.5"))
def test_every_kind_of_row_flies_the_same_drone_and_flights(task):
	calls = {k: named(Flyer(k).call("day", task, DRONE)) for k in ("twtmmg_s1", "mpcofB88", "pidabp", "fgeo", "lqi")}
	wnn = calls.pop("twtmmg_s1")
	assert wnn["ordinary_day"] == DAY.fields(wear_per_flight=False)
	for k, rival in calls.items():
		for ours, theirs in PLANT_MAP.items():
			if ours == "alt_integral" or (ours == "model_motor_lag_s" and k == "mpcofB88"):
				continue   # the controller's own law and model, not the drone
			a, b = wnn.get(ours), rival.get(theirs)
			assert (a is None and b is None) or a == b or np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-6), (k, ours)


def test_what_the_scorer_reads_from_its_own_arguments():
	n = named(Flyer("pidabp").call("day", "hold", DRONE))
	assert all(0.85 <= x <= 1.0 for x in n["dist_motor_asym"]) and len(set(n["dist_motor_asym"])) == 4
	mass = np.array(n["s1_mass"]) / 0.0393
	assert len(mass) == 100 and 0.90 <= mass.min() < 0.92 and 1.08 < mass.max() <= 1.10
	assert max(abs(x) for x in n["s1_collective_frac"]) < 1e-200
	assert (n["inertia_jitter"], tuple(n["control_latency_ms"]), n["dist_torque_scale_jitter"], n["train_motor_lag_range"], n["motor_lag_s"]) == (0.20, (8.0, 12.0), 0.0, None, 0.20)


def test_another_cell_gets_nothing_new():
	for cell in ("all", "nom", "mm_all_1_c0"):
		assert "ordinary_day" not in Flyer("pidabp").call(cell, "hold", DRONE).kwargs and C.scorer_kwargs(cell) == {}
	assert not set(CONDITIONS) & set(C.CELL)


def test_the_trainer_option():
	own, new = R.config_of(R.parse(HEAD + ["--hover-command", "nominal"])), R.config_of(R.parse(NEW))
	assert dc.replace(new, ordinary_day=None) == own and "ordinary day" in R.rule_tag(new) and "ordinary day" not in R.rule_tag(own)
	assert R.drones_and_near_argv(R.parse(NEW))[-2:] == ["--ordinary-day", "day"]
	for bad in (HEAD + ["--ordinary-day", "day"], NEW + ["--train-mass-jitter", "0.38"], NEW + ["--train-delay-ms", "8", "12"]):
		with pytest.raises(ValueError):
			R.config_of(R.parse(bad))


def test_the_trainer_flies_it():
	"""Plumbing: the packed config of a dry run carries the ruled ranges, and one iteration of flights is another one than without the day."""
	def first(argv):
		_, _, tr, _ = R.train(R.parse(argv + ["--n-ics", "4", "--threads", "2", "--dry-run"]), log=lambda *_: None)
		return tr, tr.step(0)
	tr, row = first(NEW)
	_, other = first(HEAD + ["--hover-command", "nominal"])
	assert math.isfinite(row["mean_return"]) and row["mean_return"] != other["mean_return"]


def test_a_memory_trained_elsewhere_and_a_second_read_are_refused(tmp_path):
	from wnn.io import research_yaml as ry
	npz = tmp_path / "m.npz"
	np.savez(npz, meta=ry.dumps(dict(config=dict(ordinary_day=None))))
	argv = ["--artifact", str(npz), "--seed", "1", "--name", "m", "--task", "hold", "--out-dir", str(tmp_path)]
	with pytest.raises(SystemExit, match="trained on"):
		D.check(D.parse(argv))
	D.check(D.parse(argv + ["--trained-elsewhere"]))
	ry.dump({}, tmp_path / "m__day__hold.yaml")
	with pytest.raises(SystemExit, match="read once"):
		D.check(D.parse(argv + ["--trained-elsewhere"]))
	with pytest.raises(SystemExit):
		D.parse(["--id", "lqi", "--cell", "day_thrust20", "--task", "hold", "--out-dir", "x"])
