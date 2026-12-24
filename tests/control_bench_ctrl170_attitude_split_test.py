"""CTRL-170 attitude_split: the sinks -> degrees arithmetic, the refusals, and the tap restoring the scorer."""
import math

import pytest

from wnn.control.classical_baseline import AXIS_FIELDS
from wnn.control_bench.teacher_free import attitude_split as AS


def test_split_unit_converts_and_names_the_axes():
	axes = [math.radians(i) for i in range(len(AXIS_FIELDS))]
	out = AS.split_unit(axes, [90.0, math.radians(300.0), 0.0, 0.0], 100)
	assert out["tilt"] == pytest.approx(3.0)
	for k in AS.KEPT:
		assert out[k] == pytest.approx(AXIS_FIELDS.index(k))


def test_split_unit_refuses_more_than_one_controller():
	with pytest.raises(SystemExit):
		AS.split_unit([0.0] * 28, [0.0] * 8, 100)


def test_tap_collects_and_restores(monkeypatch):
	import wnn.control._accel as A

	def fake(*aa, axis_out=None, lit_out=None, **kk):
		axis_out.extend([0.0] * len(AXIS_FIELDS))
		lit_out.extend([0.0] * 4)
		return [[1.0]]
	monkeypatch.setattr(A, "score_controllers_cpu", fake)
	with AS.SplitTap() as tap:
		assert A.score_controllers_cpu() == [[1.0]]
	assert A.score_controllers_cpu is fake and len(tap.calls) == 1


def test_a_probe_row_needs_its_artifact():
	with pytest.raises(SystemExit):
		AS.subject(AS.parse(["--row", "r3q", "--out-dir", "/tmp"]))
