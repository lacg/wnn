"""CTRL-172 report-only cells XB1 (arm B, their body-rate loop) and XM0 / XM1p (their Mellinger) — bridge tests.

  PYTHONPATH=src /Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python -m pytest tests/test_ctrl172_arm_b_mellinger.py

1. arm A identity: the refactored CrazyflowPlant (command hooks) reproduces the pre-refactor golden bit for bit
   (tests/fixtures/ctrl172_arm_a_golden.yaml: X1, TEST unit 1, 4 episodes, pid + TWTMMG s1, hold 2 s + fig-8 half lap);
2. arm B collective map == arm A's thrust at the same uniform pwm (D5 on both arms);
3. arm B hover: TWTMMG s1 on nom clean (short hold) stays airborne and near the target;
4. arm B refuses a motor-level controller (NaN setpoint) loudly;
5. Mellinger short hold on nom clean (pid passenger) stays near the target.
"""
import os
from pathlib import Path

import numpy as np
import pytest

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
rc = pytest.importorskip("ram_controller")
pytest.importorskip("crazyflow")
if rc.ABI_VERSION < 110 or not hasattr(rc.FlightStackBatch, "SETPOINT_LEN"):
	pytest.skip("ram_controller without FlightStackBatch.setpoint (CTRL-172 ABI 110 build)", allow_module_level=True)

from wnn.control_bench.crossflow.crazyflow_mellinger_plant import CrazyflowMellingerPlant  # noqa: E402
from wnn.control_bench.crossflow.crazyflow_plant import CrazyflowPlant  # noqa: E402
from wnn.control_bench.crossflow.crazyflow_rate_plant import CrazyflowRatePlant  # noqa: E402
from wnn.control_bench.crossflow.home_loop import fly  # noqa: E402
from wnn.control_bench.crossflow.smoke import plant_constants  # noqa: E402
from wnn.control_bench.crossflow.stack_call import Task, set_pos_sensor, unit_call  # noqa: E402
from wnn.control_bench.scoring.published import UNITS  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

GOLDEN = Path(__file__).parent / "fixtures" / "ctrl172_arm_a_golden.yaml"
TWTMMG = "l2bnmp_mocap_trpl2h5otb10twtmmg_s1"
TASKS = {"hold2": Task("hold", seconds=2.0), "fig8_T5.5_half": Task("fig8", T=5.5, laps=0.5)}
S_POS, S_ROWS = 3, 7


def flown(cls, controller, cell, task, eps, sensing="ours", unit=UNITS[0]):
	call = unit_call(controller, cell, task, unit, "off", sensing)
	(st,) = call.stacks()
	st.reset(list(eps))
	p = cls(st, *plant_constants(call))
	p.arm()
	return st, p, fly(st, p)


def hexes(a):
	return [float(v).hex() for v in np.asarray(a).ravel()]


@pytest.fixture(scope="module", autouse=True)
def _mocap():
	set_pos_sensor("mocap")


def test_arm_a_identity_with_the_pre_refactor_golden():
	for g in ry.load(str(GOLDEN))["runs"]:
		_, _, f = flown(CrazyflowPlant, g["controller"], "all", TASKS[g["task"]], g["episodes"], unit=g["unit"])
		assert hexes(f.scores) == g["scores_hex"], (g["controller"], g["task"], "scores")
		assert hexes(f.terminal) == g["terminal_hex"], (g["controller"], g["task"], "terminal")
		assert hexes(f.alt_steady) == g["alt_hex"], (g["controller"], g["task"], "alt_steady")


def test_arm_b_collective_equals_arm_a_thrust_at_uniform_pwm():
	call = unit_call(TWTMMG, "nom", TASKS["hold2"], UNITS[0], "off", "clean")
	(st,) = call.stacks()
	st.reset([0])
	b = CrazyflowRatePlant(st, *plant_constants(call))
	for pwm in (0.5, 0.694, 0.8):
		x = np.asarray(b.remix.remix(np.full(4, pwm, dtype=np.float32)), dtype=np.float64)
		arm_a = b.thrust_curve(x * b.rpm_max).sum()
		assert b.collective_thrust(pwm) == pytest.approx(arm_a, rel=1e-5)


def test_arm_b_hover_stays_airborne():
	st, _, f = flown(CrazyflowRatePlant, TWTMMG, "nom", Task("hold", seconds=2.0), range(3), "clean")
	assert (f.scores[:, S_ROWS] >= int(st.steps)).all(), "an arm-B hover episode ended early"
	assert np.nanmax(np.abs(f.alt_steady)) < 0.5
	assert np.nanmax(f.scores[:, S_POS]) < 1.0


def test_arm_b_refuses_a_motor_level_controller():
	have = {}
	for k in ("pid", "lqi", "mpcofA", "mpcofB88", "mlptrc5_s1", TWTMMG):
		call = unit_call(k, "nom", TASKS["hold2"], UNITS[0], "pi" if k == "mpcofB88" else "off", "clean")
		(st,) = call.stacks()
		st.reset([0])
		st.act(np.asarray(st.truth(), dtype=np.float32))
		have[k] = bool(np.isfinite(np.asarray(st.setpoint())).all())
	print("CTBR setpoint:", have)
	assert have[TWTMMG], "the WNN base must carry a CTBR setpoint"
	motor = [k for k, v in have.items() if not v]
	if not motor:
		pytest.skip(f"no motor-level controller among {list(have)}")
	with pytest.raises(ValueError, match="no CTBR setpoint"):
		flown(CrazyflowRatePlant, motor[0], "nom", Task("hold", seconds=0.5), range(2), "clean")


def test_mellinger_hold_stays_near_target():
	st, _, f = flown(CrazyflowMellingerPlant, "pid", "nom", Task("hold", seconds=2.0), range(3), "clean")
	assert (f.scores[:, S_ROWS] >= int(st.steps)).all(), "a Mellinger hold episode ended early"
	assert np.nanmax(np.abs(f.alt_steady)) < 0.5
	assert np.nanmax(f.scores[:, S_POS]) < 1.0
