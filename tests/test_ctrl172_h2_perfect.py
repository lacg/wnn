"""CTRL-172 report-only cells H2 (our plant at Crazyflow's identified parameters), H1p / X1p (all-in physics, perfect
sensing) and the runner pieces they ride on (prereg FROZEN v3 §3.1):

  - the cf21B_crazyflow preset and the H2 lag / drag constants equal what their params file gives (recomputed here);
  - HomePlantBatch.rescale by all-ones is the identity (bit-exact trajectory), a real H2 rescale moves the plant, and a
    rescale after the first step is refused;
  - perfect sensing keeps every plant draw of the cell (episode_plant == the cell's, latency column zeroed) and the
    stack still equals the production scorer on it (G-H1b);
  - G-H1b over more than TRACE_MAX_EPS episodes (the chunked scorer trace) passes on a real call;
  - the per-episode fail sums (fail_episodes) add up to the stack's fail_flat.

  PYTHONPATH=src /Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python -m pytest tests/test_ctrl172_h2_perfect.py
"""
import os

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
os.environ["ALLIN_POS_SENSOR"] = "mocap"
import numpy as np  # noqa: E402
import pytest  # noqa: E402

rc = pytest.importorskip("ram_controller")
if rc.ABI_VERSION < 110 or not hasattr(rc.HomePlantBatch, "rescale"):
	pytest.skip("ram_controller without HomePlantBatch.rescale (CTRL-172 ABI 110, report-only cells)", allow_module_level=True)

from wnn.control_bench.crossflow import score as S  # noqa: E402
from wnn.control_bench.crossflow.h2 import ROTOR_DRAG_XY, TAU_DOWN_S, TAU_UP_S, h2_factors  # noqa: E402
from wnn.control_bench.crossflow.home_loop import HomePlant, fly  # noqa: E402
from wnn.control_bench.crossflow.smoke import plant_constants  # noqa: E402
from wnn.control_bench.crossflow.stack_call import Task, unit_call  # noqa: E402
from wnn.control_bench.scoring.published import UNITS  # noqa: E402

SHORT = Task("hold", seconds=1.0)


def _stack(controller="pid", cell="all", sensing="ours", eps=(0, 1)):
	call = unit_call(controller, cell, SHORT, UNITS[0], "off", sensing)
	(stack,) = call.stacks()
	stack.reset(list(eps))
	return call, stack


def test_preset_matches_their_params():
	cf = pytest.importorskip("crazyflow")
	del cf
	from scipy.optimize import brentq
	from crazyflow.dynamics import Dynamics, load_params
	from crazyflow.sim.sim import rotor_vel_limits
	from wnn.control.airframe import Airframe
	p = load_params(Dynamics.first_principles, "cf21B_500")
	rmax = float(rotor_vel_limits(Dynamics.first_principles, "cf21B_500")[1])
	k, kt = np.asarray(p["rpm2thrust"]), np.asarray(p["rpm2torque"])
	T = lambda r: k[0] + k[1] * r + k[2] * r * r  # noqa: E731
	rh = brentq(lambda r: 4 * T(r) - p["mass"] * 9.81, 1000.0, rmax)
	af = Airframe.preset("cf21B_crazyflow")
	assert af.mass == pytest.approx(p["mass"], rel=1e-12)
	assert af.inertia == pytest.approx(tuple(np.diag(np.asarray(p["J"]))), rel=1e-12)
	assert af.k_thrust == pytest.approx(T(rh) / (rh / rmax) ** 2, rel=1e-9)
	assert af.k_drag == pytest.approx((kt[0] + kt[1] * rh + kt[2] * rh * rh) / T(rh), rel=1e-9)
	a, b, c, d = p["rotor_dyn_coef"]
	assert TAU_UP_S == pytest.approx(1.0 / (a + 2 * b * rh), rel=1e-9)
	assert TAU_DOWN_S == pytest.approx(1.0 / (c + 2 * d * rh), rel=1e-9)
	assert ROTOR_DRAG_XY == pytest.approx(-np.asarray(p["drag_matrix"])[0][0] / p["mass"], rel=1e-6)


def test_preset_is_unflyable_as_an_airframe():
	from wnn.control.airframe import Airframe, require_inner_loop
	with pytest.raises(ValueError, match="cannot be flown"):
		require_inner_loop(Airframe.preset("cf21B_crazyflow"))


def _truth_after(plant, stack, steps):
	for _ in range(steps):
		u = np.asarray(stack.act(np.asarray(plant.truth(), dtype=np.float32)), dtype=np.float32)
		plant.step(u, None)
	return np.asarray(plant.truth())


def test_rescale_by_ones_is_the_identity_and_h2_moves_the_plant():
	call, stack = _stack()
	ref = _truth_after(HomePlant(stack), stack, 200)
	stack.reset([0, 1])
	p = HomePlant(stack)
	p.p.rescale(1.0, [1.0, 1.0, 1.0], 1.0, 1.0, 1.0, 1.0, 1.0)
	assert _truth_after(p, stack, 200).view(np.uint32).tolist() == ref.view(np.uint32).tolist()
	stack.reset([0, 1])
	p = HomePlant(stack)
	p.p.rescale(*h2_factors(plant_constants(call)[4], S.call_rotor_drag(call)).args())
	assert not np.array_equal(_truth_after(p, stack, 200), ref)
	with pytest.raises(ValueError):
		p.p.rescale(1.0, [1.0, 1.0, 1.0], 1.0, 1.0, 1.0, 1.0, 1.0)


def test_h2_factors_are_their_parameters_over_ours():
	from wnn.control.airframe import Airframe
	f = h2_factors(0.20, 0.78)
	assert f.mass == pytest.approx(0.0434 / 0.0393)
	assert f.thrust == pytest.approx(Airframe.preset("cf21B_crazyflow").k_thrust / 0.2)
	assert f.lag_up == pytest.approx(4 * TAU_UP_S / 0.20) and f.lag_down == pytest.approx(4 * TAU_DOWN_S / 0.20)
	with pytest.raises(SystemExit):
		h2_factors(0.0, 0.78)


@pytest.mark.parametrize("controller", ("pid", "l2bnmp_mocap_trpl2h5otb10twtmmg_s1"))
def test_perfect_sensing_keeps_the_physics_draws(controller):
	_, ours = _stack(controller, eps=range(8))
	_, perf = _stack(controller, sensing="perfect", eps=range(8))
	a = np.asarray(ours.episode_plant()).reshape(8, -1)
	b = np.asarray(perf.episode_plant()).reshape(8, -1)
	lat = 11   # EPISODE_PLANT control latency (physics steps)
	assert (a[:, lat] > 0).all() and (b[:, lat] == 0).all()
	keep = [c for c in range(a.shape[1]) if c != lat]
	assert np.array_equal(a[:, keep], b[:, keep])
	assert np.array_equal(np.asarray(ours.disturbance_torque_body()), np.asarray(perf.disturbance_torque_body()))


def test_gh1b_passes_on_the_perfect_cell_and_beyond_32_episodes():
	"""G-H1b re-issues the scorer trace in chunks of TRACE_MAX_EPS: 40 episodes in one batch must match bit for bit."""
	pytest.importorskip("crazyflow")
	call = unit_call("pid", "all", SHORT, UNITS[0], "off", "perfect")
	rec = S.fly_unit(call, "home", 40, 40, verify=True)
	assert len(rec["episode_scores"]) == 40
	fe = np.asarray(rec["fail_episodes"])
	assert fe.shape == (40, 2) and fe[:, 1].tolist() == [1.0] * 40
	assert fe[:, 0].sum() == rec["fail_flat"][0] and fe[:, 1].sum() == rec["fail_flat"][1]
	assert np.asarray(rec["lit_episodes"]).sum(axis=0) == pytest.approx(np.asarray(rec["lit_flat"]))


def test_sensing_spellings():
	assert S.sensing_of({"plant": "home"}) == "ours"
	assert S.sensing_of({"plant": "home", "clean": True}) == "clean"
	assert S.sensing_of({"plant": "home", "sensing": "perfect"}) == "perfect"
	with pytest.raises(SystemExit):
		S.sensing_of({"plant": "home", "sensing": "perfect", "clean": True})
	assert S.is_foreign({"plant": "crazyflow_rate"}) and not S.is_foreign({"plant": "home_h2"})
