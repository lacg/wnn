"""CTRL-172 (controller ABI 109): the bit-exact HOME gate of FlightStackBatch, through the production path.

For each controller of the standard table, on TEST unit 1 of the all-in cell, both tasks:
  want = the production scorer call (captured exactly as long_score / track capture it) re-issued with the per-step
         trace of 4 episodes (track_trace_out, ABI 79/82: TRUE state, commanded pwm, held setpoint, att err, verdict)
  got  = the SAME call re-issued with flight_stack_out → FlightStackBatch, driven from Python against OUR plant as
         a stepping plant (HomePlantBatch) by home_loop.fly
and every row must match BIT FOR BIT. The cargo twin (ctrl172_flight_stack_tests.rs) pins the same identity on
fixtures; this one adds the PyO3 surface, the Python loop and the production kwargs (floored all-in cell, mocap,
latency, the run's own argv) for the WNN base, the standard MLP head (mlptrc5), SF-PPO (mlptrsfr), PID, LQI and MPCOF rows A / B / B88 / C.

Runs ONLY in the isolated Crazyflow venv on a wheel of this tree (ABI >= 109), with the run registry present:
  PYTHONPATH=src /Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python -m pytest tests/test_ctrl172_flight_stack.py
"""
import os

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
os.environ["ALLIN_POS_SENSOR"] = "mocap"   # THE standard all-in read (the spec's pos_sensor); set before any call is built
import numpy as np  # noqa: E402
import pytest  # noqa: E402

rc = pytest.importorskip("ram_controller")
if rc.ABI_VERSION < 109:
	pytest.skip(f"ram_controller ABI {rc.ABI_VERSION} < 109 (no FlightStackBatch)", allow_module_level=True)

from wnn.control_bench.crossflow.home_loop import HomePlant, fly  # noqa: E402
from wnn.control_bench.crossflow.stack_call import Task, unit_call  # noqa: E402
from wnn.control_bench.scoring.published import UNITS  # noqa: E402

BASE = "l2bnmp_mocap_trpl2h5otb10twtmmg_s1"   # TWTMMG, the adopted base (CTRL-159)
CONTROLLERS = (BASE, "mlptrc5_s1", "mlptrsfr_s1", "pid", "lqi", "mpcofA", "mpcofC", "mpcofB", "mpcofB88")
TASKS = {"hold3s": Task("hold", seconds=3.0), "fig8_T5.5": Task("fig8", T=5.5, laps=1.0)}
EPS = (0, 1, 2, 3)


def _registry_present() -> bool:
	try:
		from wnn.control_bench.registry import controller_ids as ids
		return ids.is_wnn(BASE)
	except (FileNotFoundError, SystemExit):
		return False


@pytest.mark.skipif(not _registry_present(), reason="run registry / base run not on this machine")
@pytest.mark.parametrize("task", list(TASKS))
@pytest.mark.parametrize("controller", CONTROLLERS)
def test_flight_stack_reproduces_the_production_scorer(controller, task):
	alt_i = "pi" if controller == "mpcofB88" else "off"   # THE comparator flies alt-I (pi) since 13/12
	call = unit_call(controller, "all", TASKS[task], UNITS[0], alt_i)
	want = np.asarray(call.trace(EPS), dtype=np.float64)
	(stack,) = call.stacks()
	stack.reset(list(EPS), keep_rows=True)
	f = fly(stack, HomePlant(stack), keep_rows=True)
	rows, scores = f.rows, f.scores
	assert rows.size == want.size and rows.size > 0, f"{controller} {task}: {rows.size} vs {want.size} floats"
	diff = np.flatnonzero(rows.view(np.uint64) != want.view(np.uint64))
	tr = int(rc.FlightStackBatch.TRACE_ROW)
	assert diff.size == 0, (f"{controller} {task}: first diff row {diff[0] // tr} col {diff[0] % tr}: "
	                        f"stack {rows[diff[0]]!r} vs scorer {want[diff[0]]!r} ({diff.size} floats differ)")
	assert scores.shape[0] == len(EPS)


@pytest.mark.skipif(not _registry_present(), reason="run registry / base run not on this machine")
@pytest.mark.parametrize("controller", (BASE, "pid"))
def test_clean_cell_flies_home(controller):
	"""X0 / H0 (report-only): the clean variant (no disturbance, truth, no latency) builds and flies through the stack."""
	call = unit_call(controller, "nom", TASKS["hold3s"], UNITS[0], "off", clean=True)
	(stack,) = call.stacks()
	stack.reset(list(EPS))
	f = fly(stack, HomePlant(stack))
	assert np.isfinite(f.scores).all() and f.scores.shape[0] == len(EPS)
