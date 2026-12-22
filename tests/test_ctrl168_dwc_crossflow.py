"""CTRL-168: a saved DWC payload flies the CTRL-172 cross-simulator bench through the registry id, like every other head.

  PYTHONPATH=src <venv-crazyflow>/bin/python -m pytest tests/test_ctrl168_dwc_crossflow.py

The circuit is random (no DWC is trained yet): the tests pin the PATH, never a result. The id's file and paired run are
redirected to a temporary payload and a flown WNN run, because the paper-set runs do not exist yet.
"""
import numpy as np
import pytest

rc = pytest.importorskip("ram_controller")
pytest.importorskip("crazyflow")
if rc.ABI_VERSION < 116:
	pytest.skip("ram_controller ABI < 116 (no CrossFlight)", allow_module_level=True)

from wnn.control_bench.crossflow import score as S  # noqa: E402
from wnn.control_bench.crossflow.fast_cell import gate_diffs  # noqa: E402
from wnn.control_bench.crossflow.fast_flight import FastFlight  # noqa: E402
from wnn.control_bench.crossflow.stack_call import M, Task, set_pos_sensor, unit_call  # noqa: E402
from wnn.control_bench.rivals.dwc.dwc_payload import DwcPayload  # noqa: E402

SEED, DWC, BASE = 55550201, "mlpdwcb1_s1", "l2bnmp_mocap_trpl2h5otb10twtmmg_s1"
SHORT = Task("fig8", T=3.5, laps=1)
BITS, SIZES, N, OUT = 63, (1024, 1024), 6, 4


def random_payload(in_dim: int) -> DwcPayload:
	"""The paper's circuit shape (63 bits, 2 x 1024 LUT-6) with random wiring and tables, outputs near mid-range."""
	rng, g = np.random.default_rng(3), SIZES[-1] // OUT
	widths = (in_dim * BITS, SIZES[0])
	return DwcPayload(in_dim=in_dim, out_dim=OUT, bits=BITS, n=N, sizes=SIZES, obs_mean=np.zeros(in_dim), obs_var=np.ones(in_dim),
	                  clip=10.0, thresholds=np.linspace(-3, 3, BITS), wiring=[rng.integers(0, w, (s, N)) for w, s in zip(widths, SIZES)],
	                  tables=[rng.integers(0, 2**63, s, dtype=np.uint64) for s in SIZES],
	                  action_table=np.tile(0.5 + 0.1 * (np.arange(g + 1) / g - 0.5), (OUT, 1)), squash="clamp01")


@pytest.fixture
def dwc_call(tmp_path, monkeypatch):
	set_pos_sensor("mocap")
	in_dim = int(unit_call(BASE, "all", SHORT, SEED).args[0][0].num_features())
	path = str(tmp_path / "head.npz")
	random_payload(in_dim).save(path)
	monkeypatch.setattr(M, "payload_path", lambda k: path)
	monkeypatch.setattr(M, "base_id", lambda k: BASE)
	return lambda plant: unit_call(DWC, "all", SHORT, SEED, arm_b=plant in S.ARM_B_PLANTS)


def test_the_flown_controller_carries_the_saved_circuit(dwc_call):
	c = dwc_call("home").args[0][0]
	got = DwcPayload.from_rust(OUT, c.dwc_head_export(), "feat")
	assert got.same_head(random_payload(got.in_dim))


@pytest.mark.parametrize("plant", ["home", "home_h2"])
def test_the_home_record_is_the_per_step_loops(dwc_call, plant):
	call = dwc_call(plant)
	fast = FastFlight("metal").fly([call], plant, S.call_rotor_drag)[0]
	assert gate_diffs(fast, S.fly_unit(call, plant, 4, 4)) == []


@pytest.mark.parametrize("plant", ["crazyflow", "crazyflow_rate", "crazyflow_rate_shipped"])
def test_crazyflow_is_the_same_on_metal_and_cpu(dwc_call, plant):
	call = dwc_call(plant)
	metal, cpu = ({**FastFlight(b).fly([call], plant, S.call_rotor_drag)[0], "backend": ""} for b in ("metal", "cpu"))
	assert repr(metal) == repr(cpu)
