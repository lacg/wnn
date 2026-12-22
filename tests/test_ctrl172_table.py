"""CTRL-172 results table builder (wnn.control_bench.crossflow.table) on small synthetic run records."""
import math
import os

import numpy as np
import pytest

from wnn.control_bench.crossflow import crash_classes as CC
from wnn.control_bench.crossflow import p1 as P1
from wnn.control_bench.crossflow import p3 as P3
from wnn.control_bench.crossflow import roster as R
from wnn.control_bench.crossflow import table as TB
from wnn.control_bench.crossflow.cluster_bootstrap import contrast_ci, lower_bound
from wnn.control_bench.crossflow.missing_episode_field import MissingEpisodeField
from wnn.control_bench.crossflow.ratio_series import RatioSeries
from wnn.control_bench.crossflow.record_store import RecordStore
from wnn.control_bench.crossflow.t_quantile import T95, t95, t95_table
from wnn.control_bench.crossflow.unit_read import UnitRead
from wnn.control_bench.tables.formatting import floor_to
from wnn.io import research_yaml as ry

N = 20
UNITS = (99990101, 99990102, 99990103, 99990104)
WNN = [f"l2bnmp_mocap_trpl2h5otb10twtmmg_s{s}" for s in (1, 2, 3)]
TASKS = {"hold10": {"kind": "hold", "seconds": 10.0}, "fig8_T3.5": {"kind": "fig8", "T": 3.5, "laps": 4}}


def record(cell, k, unit, kind, lost, tw, crash=None, with_ep=True):
	lost = np.asarray(lost, dtype=bool)
	sc = np.zeros((N, 8))
	sc[:, 0] = np.arange(N)
	sc[:, 1] = np.radians(1.0 + 0.1 * lost)
	sc[:, 2] = np.radians(0.5)
	sc[:, 3] = 0.1 + lost
	sc[:, 5] = (~lost).astype(float)
	sc[:, 7] = 1000
	rec = {"cell": cell, "controller": k, "unit": unit, "task": kind, "episode_scores": sc.tolist(),
		"fail_flat": [float(lost.sum()), float(N)], "lit_flat": [float(N - lost.sum()), 0.0, 0.0, 0.1 * (N - lost.sum())],
		"foreign_tw": list(map(float, tw)), "crash": crash or ["none"] * N, "alt_steady": [-0.05] * N, "terminal": []}
	if kind == "fig8":
		s = np.zeros((N, 8))
		s[:, 1], s[:, 4], s[:, 6] = 0.04, lost.astype(float), 100.0
		rec["track_sinks"] = s.ravel().tolist()
	if with_ep:
		rec["fail_episodes"] = [[float(x), 1.0] for x in lost]
	return rec


def tw_of(unit):
	return np.where(np.arange(N) < 5, 1.35, 1.9) + 0.0 * unit


def write(spec, cell, k, task, lost_fn, crash_fn=None):
	path = os.path.join(spec["out"], f"{cell}__{k}__{task}.yaml")
	for u in UNITS:
		kind = TASKS[task]["kind"]
		ry.append_record(path, record(cell, k, u, kind, lost_fn(u), tw_of(u), None if crash_fn is None else crash_fn(u)))


def make_spec(tmp_path, wnn_x1_lost=2):
	spec = {"story": "CTRL-172", "out": str(tmp_path), "episodes": N, "width": N, "tasks": TASKS,
		"cells": {"H1": {"cell": "all", "plant": "home"}, "X1": {"cell": "all", "plant": "crazyflow"}},
		"controllers": WNN[:1] + ["mpcofB88", "pid"] + WNN[1:]}
	none = lambda u: np.zeros(N, bool)  # noqa: E731
	first = lambda m: (lambda u: np.arange(N) < m)  # noqa: E731
	for t in TASKS:
		for k in spec["controllers"]:
			write(spec, "H1", k, t, none)
		write(spec, "X1", "mpcofB88", t, first(1))
		write(spec, "X1", "pid", t, none)
		for k in WNN:
			write(spec, "X1", k, t, first(wnn_x1_lost))
	return spec


def test_t_table_matches_scipy():
	scipy = pytest.importorskip("scipy.stats")
	for df, v in T95.items():
		assert abs(float(scipy.t.ppf(0.95, df)) - v) < 5e-7
	assert t95(4) == pytest.approx(2.131847, abs=1e-6)
	with pytest.raises(ValueError):
		t95_table(41)


def test_lower_bound_and_pass_rule():
	lb = lower_bound([0.0, -0.5, 0.5, 0.2, -0.2])
	sd = np.std([0.0, -0.5, 0.5, 0.2, -0.2], ddof=1)
	assert lb["lb"] == pytest.approx(0.0 - t95(4) * sd / math.sqrt(5))
	assert P1.task_verdict([{"did": d} for d in (0.0, -0.5, 0.5, 0.2, -0.2)], 1.0)["verdict"] == "PASS"
	assert P1.task_verdict([{"did": d} for d in (-2.0, -0.5, -1.5)], 1.0)["verdict"] == "FAIL"
	assert lower_bound([1.0])["lb"] is None


def test_bootstrap_deterministic_and_paired():
	rng = np.random.default_rng(0)
	u = tuple(range(35))
	a = RatioSeries(u, rng.integers(90, 101, 35).astype(float), np.full(35, 100.0), 100.0)
	b = RatioSeries(u, rng.integers(90, 101, 35).astype(float), np.full(35, 100.0), 100.0)
	r1, r2 = contrast_ci([a, b], [1.0, -1.0], (1, 2)), contrast_ci([a, b], [1.0, -1.0], (1, 2))
	assert r1 == r2 and r1[3] == 35
	assert r1[0] == pytest.approx(a.value() - b.value())
	same = contrast_ci([a, a], [1.0, -1.0], (3,))   # a series against itself: the pairing makes every resample 0
	assert same[1] == same[2] == 0.0


def test_floored_succ_cells(tmp_path):
	spec = make_spec(tmp_path)
	s = RecordStore(spec).load("X1", "mpcofB88", "hold10").summary()
	assert s["succ_pct"] == pytest.approx(95.0) and s["lost"] == 4
	assert floor_to(100.0 * 3499 / 3500, 1) == 99.9 and floor_to(100.0 * 3499 / 3500, 2) == 99.97


def test_p1_primary_and_subset_pairing(tmp_path):
	spec = make_spec(tmp_path)
	store = RecordStore(spec)
	wnn = [(s + 1, k) for s, k in enumerate(WNN)]
	prim = P1.read(store, wnn, list(TASKS))
	# WNN loses 2/20 per unit in X1, B88 1/20: DiD = (-10) - (-5) = -5 pp on every seed -> SD 0, LB -5 -> FAIL
	assert prim["tasks"]["hold10"]["seeds"][0]["did"] == pytest.approx(-5.0)
	assert prim["tasks"]["hold10"]["verdict"] == "FAIL" and prim["p1"] == "FAIL"
	sub = P1.read(store, wnn, list(TASKS), floor=1.44)
	# the lost episodes are the first ones, which are below the floor (tw 1.35) -> removed in all four series
	assert sub["tasks"]["fig8_T3.5"]["seeds"][0]["did"] == pytest.approx(0.0)
	assert sub["tasks"]["hold10"]["seeds"][0]["episodes_kept"] == 15 * len(UNITS)
	assert sub["tasks"]["hold10"]["seeds"][0]["did"] == pytest.approx(0.0) and sub["p1"] == "PASS"
	assert P1.reading("FAIL", "PASS").startswith("the loss sits")


def test_subset_refuses_a_hold_record_without_episode_flags(tmp_path):
	rec = record("X1", "pid", UNITS[0], "hold", np.zeros(N, bool), tw_of(0), with_ep=False)
	u = UnitRead(rec, "hold")
	assert u.succ_count() == (N, N)
	with pytest.raises(MissingEpisodeField):
		u.succ_count(np.ones(N, bool))


def test_subset_requires_identical_tw(tmp_path):
	spec = make_spec(tmp_path)
	store = RecordStore(spec)
	a = store.load("X1", "pid", "hold10")
	b = store.load("X1", "mpcofB88", "hold10")
	b.units[0].tw = b.units[0].tw + 0.01
	with pytest.raises(ValueError):
		P1.task_masks([a, b], 1.44)


def test_p3_new_class_and_attribution(tmp_path):
	spec = make_spec(tmp_path, wnn_x1_lost=3)
	alt = lambda u: ["alt_down"] * 3 + ["none"] * (N - 3)  # noqa: E731
	for k in WNN:   # rewrite the WNN X1 hold records with alt_down crashes (3 of 20 = 15 % >= 1 %, 12 episodes >= 10)
		p = os.path.join(spec["out"], f"X1__{k}__hold10.yaml")
		os.remove(p)
		write(spec, "X1", k, "hold10", lambda u: np.arange(N) < 3, alt)
	roster = R.arms(spec["controllers"])
	out = P3.read(RecordStore(spec), roster, ["hold10"])
	v = out["tasks"]["hold10"]["arms"]["l2bnmp_mocap_trpl2h5otb10twtmmg"]
	assert v["new"] == ["alt_down"] and v["unexplained"] == ["alt_down"] and out["p3"] == "FAIL"
	p = os.path.join(spec["out"], "X1__pid__hold10.yaml")   # PID shows it too -> attributed to the plant / bridge
	os.remove(p)
	write(spec, "X1", "pid", "hold10", lambda u: np.arange(N) < 3, alt)
	out = P3.read(RecordStore(spec), roster, ["hold10"])
	assert out["tasks"]["hold10"]["arms"]["l2bnmp_mocap_trpl2h5otb10twtmmg"]["attributed"] == ["alt_down"]
	assert out["p3"] == "PASS"
	assert set(CC.CLASSES) >= {"alt_down", "none"}


def test_full_build_renders_and_dumps_yaml(tmp_path):
	spec = make_spec(tmp_path)
	rep, doc = TB.build(spec, ["H1", "X1"], "pilot")
	text = TB.render_text(rep)
	assert "EXPLORATORY" in text and "PROVISIONAL" in text and "MPCOF eq-info TUNED (ref)" in text
	assert text.index("MPCOF eq-info TUNED (ref)") < text.index("TWTMMG (base) s1")
	out = tmp_path / "t.yaml"
	ry.dump({**doc, "report": TB.report_doc(rep)}, str(out))
	back = ry.load(str(out))
	assert back["readouts"]["l2bnmp_mocap_trpl2h5otb10twtmmg"]["p1"]["p1"] == "FAIL" and back["cells"]["X1"]["pid"]["hold10"]["succ_pct"] == 100.0


def test_two_wnn_arms_get_their_own_verdict(tmp_path):
	"""A second recipe never moves the first one's P1 (prereg amendment A3)."""
	spec = make_spec(tmp_path)
	alone = TB.build(spec, ["H1", "X1"], "pilot")[1]["readouts"]
	second = [k.replace("twtmmg", "twtmmw2") for k in WNN]
	for cell in ("H1", "X1"):
		for k in second:
			for t in TASKS:
				write(spec, cell, k, t, lambda u: np.zeros(N, bool))
	spec["controllers"] = spec["controllers"] + second
	both = TB.build(spec, ["H1", "X1"], "pilot")[1]["readouts"]
	assert set(both) == {"l2bnmp_mocap_trpl2h5otb10twtmmg", "l2bnmp_mocap_trpl2h5otb10twtmmw2"}
	assert both["l2bnmp_mocap_trpl2h5otb10twtmmg"]["p1"] == alone["l2bnmp_mocap_trpl2h5otb10twtmmg"]["p1"]
	assert both["l2bnmp_mocap_trpl2h5otb10twtmmw2"]["p1"]["p1"] == "PASS"
