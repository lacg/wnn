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
	assert (day["cog_x_m"], day["cog_y_m"]) == (0.002, 0.002)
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
	ry.dump({}, tmp_path / "m__day+pos-mocap__10s.yaml")
	with pytest.raises(SystemExit, match="read once"):
		D.check(D.parse(argv + ["--trained-elsewhere"]))
	with pytest.raises(SystemExit):
		D.parse(["--id", "lqi", "--cell", "day_thrust20", "--task", "hold", "--out-dir", "x"])


def test_stable_on_the_tilt_alone():
	"""The column beside stable %: a heading that is off counts against stable, never against this one."""
	from wnn.control_bench.scoring import level_attitude as LA
	long = dict(err=np.array([7.0, 7.0, np.nan, 7.0]), tilts=np.array([1.0, 6.0, 1.0, 4.8]))
	short = dict(err=long["err"], tilts=np.array([1.0, 6.0, 1.0, 4.0]))
	assert LA.tilt_stable(long, short, 1000, 800) == 1   # the last one's window is 8.0 deg
	u, _ = Flyer("pidabp").fly("day", "hold", DRONE)
	assert u["tilt_stable"] >= u["episodes"] - u["fails"] and u["tilt_stable"] <= u["episodes"]


def test_the_learned_rivals_fly_the_day():
	"""CTRL-219's pair: the training flights and the VAL flights fly it; every other pair is as it was."""
	from wnn.control_bench.registry import mlp_ids as M
	from wnn.control_bench.rivals import day_plant as P
	ec = Flyer("twtmmg_s1")
	assert M.PAIRS["day"]["ordinary_day"] == "day" and all("ordinary_day" not in p for k, p in M.PAIRS.items() if k != "day")
	assert P.training_config(ec, None) is ec and P.val_config(ec, None) is ec and P.armed(ec, None) is ec and P.scorer_kwargs(None) == {}
	assert P.scorer_kwargs("day") == {"ordinary_day": DAY.fields(wear_per_flight=False)}


def test_mpcof_is_tuned_like_the_others():
	from wnn.control_bench.fair import flights as F, search_space as S, tune as T
	assert S.CONTROLLERS["mpcof"] == ("mpcof",) and len(S.fill("mpcof", 63)) == 63
	recipe = S.recipe("mpcof", T.START["mpcof"])
	n, kept, err = F.fly(recipe, "hold", DRONE, "day")   # CTRL-88's choice through the tuning = the row's own call
	u, _ = Flyer("mpcofB88").fly("day", "hold", DRONE)
	assert (n, kept) == (100, int(u["n_succ"])) and err == u["pos_succ"]


def test_a_rivals_training_flights_are_the_day_and_nothing_else():
	"""The paper set's paired run trains with a T/W tail; on the day every row trains on the same ranges. VAL is flown on the day too."""
	from wnn.control_bench.registry import mlp_ids as M
	from wnn.control_bench.rivals import day_plant as P, mlp_trainer as B
	_, a, ec0, spec, seeds = B.load_pair(1, M.PAIRS["day"]["base_arm"])
	assert ec0.train_tw_tail is not None
	ev = B.train_evaluator(a, ec0, spec, seeds, B.thresholds_for(a, ec0, spec, seeds), "day")
	ec = ev.episode_config
	assert (ec.train_mass_jitter, ec.train_inertia_jitter, tuple(ec.train_latency_ms), ec.train_tw_tail) == (0.10, 0.20, (8.0, 12.0), None)
	assert ec.disturbance.motor_asym_mag == 0.0 and ec.disturbance.torque_scale_jitter == 0.0 and ec.collective_cmd_jitter < 1e-20
	assert ev.packed_train_config() is not None
	val = P.val_config(ec0, "day")
	assert val.mass_jitter == 0.10 and val.inertia_jitter == 0.20 and P.scorer_kwargs("day")


def test_a_learned_row_trained_elsewhere_is_refused(tmp_path):
	argv = ["--task", "hold", "--out-dir", str(tmp_path), "--id"]
	for good in ("pidabp", "mpcofB88", "mlpdayb1_s1", "mlpdayc5_s1"):
		D.check(D.parse(argv + [good]))
	for bad in ("twtmmg_s1", "mlpdwcb1_s1"):
		with pytest.raises(SystemExit, match="not trained"):
			D.check(D.parse(argv + [bad]))


@pytest.mark.parametrize("task", ("hold", "3.5"))
def test_a_read_writes_the_files_the_launchers_and_tables_look_for(tmp_path, task):
	from wnn.io import research_yaml as ry
	o = D.parse(["--id", "pidabp", "--task", task, "--out-dir", str(tmp_path), "--private", "1"])
	D.read(o)
	stem, kind = ("pidabp__day+pos-mocap__10s__private", "level") if task == "hold" else ("pidabp__track_day+pos-mocap_fig8_T3.5__private", "path")
	main, att = ry.load(tmp_path / f"{stem}.yaml"), ry.load(tmp_path / f"{kind}_attitude" / f"{stem}.yaml")
	assert main["episodes"] == att["episodes"] == 100 and att["heading"] == main["heading"]
	wanted = ("n_succ", "track_fail", "pos_succ") if task == "hold" else ("fails", "track_fail", "rmse3", "rmse_xy", "med3", "max3", "success_pct")
	assert all(k in main for k in wanted) and ("tilt_stable_pct" in att if task == "hold" else "tilt_path" in att)


def test_a_tuned_row_is_read_with_the_chosen_gains(tmp_path):
	from wnn.control_bench.fair import tune as T
	from wnn.io import research_yaml as ry
	f = tmp_path / "tune_mpcof.yaml"
	row = dict(form="mpcof", values=T.START["mpcof"])
	ry.dump(dict(cell="day", candidates=[dict(row, stage="fill", score=0.0), dict(row, stage="final", score=0.2), dict(row, stage="without", score=0.2)]), f)
	argv = ["--tuned", str(f), "--name", "mpcof_day", "--task", "hold", "--out-dir", str(tmp_path), "--private", "1"]
	D.check(D.parse(argv))
	assert D.read(D.parse(argv))["pos"] == pooled_pos("mpcofB88")
	ry.dump(dict(candidates=[]), f)
	with pytest.raises(SystemExit, match="not tuned"):
		D.check(D.parse(argv + ["--name", "another"]))


def pooled_pos(row):
	u, _ = Flyer(row).fly("day", "hold", DRONE)
	return u["pos"]
