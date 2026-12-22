"""CTRL-175: the whole-unit path of score.py (--backend metal | cpu) on seeds that are not TEST units.

  PYTHONPATH=<site with ram_controller ABI 116>:src <venv-crazyflow>/bin/python -m pytest tests/test_ctrl175_crossflow_gpu.py

  port     one step of the Rust Crazyflow plant == the REAL simulator's from the same state, to rounding (every constant and
           mapping of cf_nominal.rs / cf_plant.rs / cf_rate_loop.rs is in that step), arms A, B and B as shipped
  home     the fast record == the per-step loop's, every field (the gate score.py runs before it records a home cell)
  shelf    a call built from the shared checkpoint load == one built from a fresh load
  shape    a fast record has the loop's fields (+ backend)
"""
import pytest

rc = pytest.importorskip("ram_controller")
pytest.importorskip("crazyflow")
if rc.ABI_VERSION < 116:
	pytest.skip("ram_controller ABI < 116 (no CrossFlight)", allow_module_level=True)

from wnn.control_bench.crossflow import score as S  # noqa: E402
from wnn.control_bench.crossflow.fast_cell import gate_diffs  # noqa: E402
from wnn.control_bench.crossflow.fast_flight import FastFlight  # noqa: E402
from wnn.control_bench.crossflow.port_gap import step_gap  # noqa: E402
from wnn.control_bench.crossflow.published_shelf import PublishedShelf  # noqa: E402
from wnn.control_bench.scoring.published import load_published  # noqa: E402
from wnn.control_bench.crossflow.stack_call import Task, set_pos_sensor, unit_call  # noqa: E402
from wnn.control_bench.scoring.published import UNITS  # noqa: E402

SEED = 55550201
WNN = "l2bnmp_mocap_trpl2h5otb10twtmmg_s1"
SHORT = Task("fig8", T=3.5, laps=1)
# One step's largest rounding against XLA (measured maxima: docs/ctrl175_crossflow_gpu.md), with room.
STEP_TOL = {"quat": 1e-6, "omega_rad_s": 1e-4, "pos_m": 4e-6, "vel_m_s": 2e-6, "rotor_rpm": 0.05, "specific_force_m_s2": 2e-3}


@pytest.fixture(autouse=True)
def mocap():
	set_pos_sensor("mocap")


@pytest.mark.parametrize("plant", ["crazyflow", "crazyflow_rate", "crazyflow_rate_shipped"])
def test_one_step_is_the_real_simulators_to_rounding(plant):
	call = unit_call("pid", "all", SHORT, SEED, "off", "ours", arm_b=plant in S.ARM_B_PLANTS)
	gap = step_gap(call, plant, 8)
	assert gap["world_steps"] > 4000
	assert {k: v for k, v in gap["max_abs"].items() if v > STEP_TOL[k]} == {}


@pytest.mark.parametrize("plant", ["home", "home_h2"])
@pytest.mark.parametrize("controller,alt_i,backend", [(WNN, "off", "metal"), ("mlptrc5_s1", "off", "metal"), ("mlptrsfr_s1", "off", "metal"),
                                                      ("pid", "off", "cpu"), ("lqi", "off", "cpu"), ("mpcofA", "off", "cpu"), ("mpcofB88", "pi", "cpu")])
def test_the_home_record_is_the_per_step_loops(controller, alt_i, backend, plant):
	call = unit_call(controller, "all", SHORT, SEED, alt_i, "ours")
	fast = FastFlight(backend).fly([call], plant, S.call_rotor_drag)[0]
	loop = S.fly_unit(call, plant, 4, 4)
	assert gate_diffs(fast, loop) == []
	assert set(fast) == set(loop) | {"backend"} and fast["backend"] == backend


@pytest.mark.parametrize("controller,plant", [("mpcofA", "home"), ("pid", "home_h2")])
def test_the_longest_task_passes_the_exact_gate(controller, plant):
	"""CTRL-178: the two T=15 cells whose f64 alt_steady sum tripped the first pilot's gate."""
	call = unit_call(controller, "all", Task("fig8", T=15.0, laps=4), UNITS[0], "off", "ours")
	assert gate_diffs(FastFlight("cpu").fly([call], plant, S.call_rotor_drag)[0], S.fly_unit(call, plant, 4, 4)) == []


def test_the_gate_sees_a_moved_score():
	call = unit_call("pid", "all", SHORT, SEED, "off", "ours")
	fast, loop = FastFlight("cpu").fly([call], "home", S.call_rotor_drag)[0], S.fly_unit(call, "home", 4, 4)
	loop["episode_scores"][1][0] += 1e-6
	assert gate_diffs(fast, loop) == ["episode_scores"]


def test_the_shared_load_builds_the_fresh_loads_call():
	shelf = PublishedShelf()
	unit_call(WNN, "all", SHORT, SEED + 1, "off", "ours", published=shelf)
	a, b = (unit_call(WNN, "all", SHORT, SEED, "off", "ours", published=p) for p in (shelf, load_published))
	assert a.args[1:] == b.args[1:] and a.kwargs.keys() == b.kwargs.keys()   # args[0]: the controller objects
	fa, fb = (FastFlight("cpu").fly([c], "crazyflow", S.call_rotor_drag)[0] for c in (a, b))
	assert repr(fa) == repr(fb)
