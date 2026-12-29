"""CTRL-172 gate G-B88 (crossflow/gb88.py), its pure parts: the bit-for-bit trace comparison and the probe-venv guard.
The gate itself (the cargo probe re-run against the standard cache + the Python-built trace) runs on the flown commit:
  WNN_CTRL_PYTHON=<venv-crazyflow>/bin/python PYTHONPATH=src <venv-crazyflow>/bin/python -m wnn.control_bench.crossflow.gh1 \\
      experiments/controller/ctrl172_crossflow.yaml --controllers mpcofB88
"""
import numpy as np
import pytest

rc = pytest.importorskip("ram_controller")
if rc.ABI_VERSION < 110:
	pytest.skip("ram_controller ABI < 110", allow_module_level=True)

from wnn.control_bench.crossflow import gb88  # noqa: E402


def _rows(n, seed=0):
	return np.random.default_rng(seed).normal(size=(n, int(rc.TRACK_TRACE_ROW)))


def test_identical_traces_pass():
	a = _rows(5)
	assert gb88.trace_diff({1: a.copy()}, {1: a.copy()}) == ""


def test_one_ulp_fails_and_names_the_cell():
	a = _rows(5)
	b = a.copy()
	b[3, 7] = np.nextafter(b[3, 7], np.inf)
	why = gb88.trace_diff({1: a}, {1: b})
	assert "row 3 col 7" in why


def test_missing_unit_or_length_fails():
	a = _rows(5)
	assert "no B88 trace" in gb88.trace_diff({}, {1: a})
	assert "floats" in gb88.trace_diff({1: a[:4]}, {1: a})


def test_probe_venv_guard(monkeypatch, tmp_path):
	monkeypatch.setenv("WNN_CTRL_PYTHON", str(tmp_path / "bin" / "python"))   # another venv than the one running this
	with pytest.raises(SystemExit, match="WNN_CTRL_PYTHON"):
		gb88.require_probe_python()


def test_gh1_legacy_radian_yaw_cache_is_converted_exactly():
	import math
	from wnn.control_bench.crossflow.gh1 import ERR_YAW_COL, legacy_degrees
	u = np.random.default_rng(1).random((3, 9))
	meta = np.array('{"controller": "pid", "err_yaw_units": "scorer-native"}')
	got = legacy_degrees(u, meta)
	assert [got[i, ERR_YAW_COL] for i in range(3)] == [math.degrees(u[i, ERR_YAW_COL]) for i in range(3)]
	assert np.array_equal(np.delete(got, ERR_YAW_COL, 1), np.delete(u, ERR_YAW_COL, 1))
	assert legacy_degrees(u, np.array('{"err_yaw_units": "deg"}')) is u
