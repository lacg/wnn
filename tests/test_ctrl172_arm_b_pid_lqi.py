"""CTRL-172 arm B for the motor-level rivals (ABI 113, Luiz 21/12): PID and LQI fly XB1 as their own CTBR cascade at
hold 1, with no export and no change to their laws.

  PYTHONPATH=src /Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python -m pytest tests/test_ctrl172_arm_b_pid_lqi.py

1. arm_b gives pid / lqi a finite rate setpoint and names the flown law (rival_law); without it they stay motor-level;
2. PID identity on OUR plant: the arm-B call (C2 cascade, hold 1) flies the motor-level PID row's episodes bit for bit
   (end to end through the stack; the scorer-level pin is abi38_tests::c2_rival_hold1_equals_the_pid_row);
3. the LQI rate identity itself is pinned in Rust (ctrl172_lqi_rate_tests.rs: motor law == ω_sp over a pure-P K_ω loop);
4. arm-B plumbing: pid and lqi hover on Crazyflow's rate loop (nom, clean, short hold) without ending early.
"""
import os

import numpy as np
import pytest

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
rc = pytest.importorskip("ram_controller")
pytest.importorskip("crazyflow")
if rc.ABI_VERSION < 113:
	pytest.skip("ram_controller ABI < 113 (no LQI rate decision / rival_law)", allow_module_level=True)

from wnn.control_bench.crossflow.crazyflow_rate_plant import CrazyflowRatePlant  # noqa: E402
from wnn.control_bench.crossflow.home_loop import fly  # noqa: E402
from wnn.control_bench.crossflow.score import plant_of  # noqa: E402
from wnn.control_bench.crossflow.smoke import plant_constants  # noqa: E402
from wnn.control_bench.crossflow.stack_call import Task, set_pos_sensor, unit_call  # noqa: E402
from wnn.control_bench.scoring.published import UNITS  # noqa: E402

HOLD = Task("hold", seconds=2.0)
S_ROWS = 7


@pytest.fixture(scope="module", autouse=True)
def _mocap():
	set_pos_sensor("mocap")


def first_setpoint(k, arm_b):
	call = unit_call(k, "nom", HOLD, UNITS[0], "off", "clean", arm_b=arm_b)
	(st,) = call.stacks()
	st.reset([0])
	st.act(np.asarray(st.truth(), dtype=np.float32))
	return st.rival_law(), np.asarray(st.setpoint())


@pytest.mark.parametrize("k,law", [("pid", "pid_fw"), ("lqi", "lqi")])
def test_arm_b_gives_a_rate_setpoint_and_names_the_law(k, law):
	(name, hold), sp = first_setpoint(k, True)
	assert name.startswith(law) and hold == 1, (name, hold)
	assert np.isfinite(sp).all(), sp
	(name0, hold0), sp0 = first_setpoint(k, False)
	assert hold0 == 0 and not np.isfinite(sp0).all(), "without arm_b the rival must stay motor-level"
	if k == "lqi":
		assert name.split()[1] in ("diag6", "lag12")


def test_pid_arm_b_call_is_the_pid_row_on_our_plant():
	out = {}
	for arm_b in (False, True):
		call = unit_call("pid", "all", Task("fig8", T=5.5, laps=0.5), UNITS[0], "off", "ours", arm_b=arm_b)
		(st,) = call.stacks()
		st.reset(list(range(4)))
		f = fly(st, plant_of("home", st, call))
		out[arm_b] = [float(v).hex() for v in np.asarray(f.scores).ravel()]
	assert out[True] == out[False], "PID C2 cascade (hold 1) must fly the motor-level PID row bit for bit"


@pytest.mark.parametrize("k", ["pid", "lqi"])
def test_arm_b_hover_stays_airborne(k):
	call = unit_call(k, "nom", HOLD, UNITS[0], "off", "clean", arm_b=True)
	(st,) = call.stacks()
	st.reset(list(range(3)))
	p = CrazyflowRatePlant(st, *plant_constants(call))
	p.arm()
	f = fly(st, p)
	assert (f.scores[:, S_ROWS] >= int(st.steps)).all(), f"{k}: an arm-B hover episode ended early"


def test_xb1_flies_a_pure_rate_loop_and_xb1s_as_shipped():
	"""Amendment A1: XB1 zeroes their body-rate loop's attitude gains (kR = ki_m = 0), also across reset(); XB1s keeps
	them as shipped; the other body-rate gains are identical."""
	from wnn.control_bench.crossflow.crazyflow_rate_shipped_plant import CrazyflowRateShippedPlant
	call = unit_call("l2bnmp_mocap_trpl2h5otb10twtmmg_s1", "nom", HOLD, UNITS[0], "off", "clean")
	(st,) = call.stacks()
	st.reset([0])
	pure, shipped = CrazyflowRatePlant(st, *plant_constants(call)), CrazyflowRateShippedPlant(st, *plant_constants(call))
	pure.arm()
	shipped.arm()
	gp, gs = pure.leveller_gains(), shipped.leveller_gains()
	assert all(v == 0.0 for k in gp for v in gp[k]), gp
	assert any(v != 0.0 for v in gs["kR"]), gs
	ps, ss = pure.sim.data.controls.body_rate.params, shipped.sim.data.controls.body_rate.params
	for k in ps:
		if k not in CrazyflowRatePlant.LEVELLER_GAINS:
			assert np.array_equal(np.asarray(ps[k]), np.asarray(ss[k])), k
