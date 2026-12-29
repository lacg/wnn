"""CTRL-213: the pieces of the thrust-error probe that carry its conclusions (no simulator needed)."""
import numpy as np
import pytest

from wnn.control_bench.mismatch import thrust_error_cells as TC
from wnn.control_bench.mismatch import thrust_error_probe as TP
from wnn.control_bench.mismatch import thrust_error_report as TR


def test_pinned_cuts_read_as_the_chosen_interval_at_any_value():
	cuts = [0.64, 0.68, 0.70, 0.75]
	for i in range(5):
		for value in (0.5, 0.694, 0.9):
			assert TP.interval_of(TP.pinned(cuts, i), value) == i


def test_tilt_vector_is_the_thrust_axis_in_the_world():
	a = np.radians(10.0)
	v, tilt = TP.tilt_vector(np.array([[np.cos(a / 2), 0.0, np.sin(a / 2), 0.0], [np.cos(a / 2), np.sin(a / 2), 0.0, 0.0]]))   # pitch, then roll
	assert tilt == pytest.approx([10.0, 10.0])
	assert v[0] == pytest.approx([np.degrees(np.sin(a)), 0.0]) and v[1] == pytest.approx([0.0, -np.degrees(np.sin(a))])


def test_bands_and_frequency_of_a_known_wobble():
	t = np.arange(2000) * 1e-3
	v = np.stack([1.0 + 0.5 * np.sin(2 * np.pi * 3 * t), 0 * t], 1)
	low, mid, high = TP.bands(v)
	assert mid == pytest.approx(0.5 / np.sqrt(2), rel=1e-6) and low < 1e-9 and high < 1e-9
	assert TP.main_frequency(v) == pytest.approx(3.0)


def test_used_drones_are_refused():
	TP.refuse_used(TP.UNITS, [1], [2])
	for u in (99990101, 1, 2):
		with pytest.raises(SystemExit):
			TP.refuse_used([u], [1], [2])


def test_interval_weights_cover_the_uniform_error():
	w = TR.interval_weights([0.95, 1.0, 1.05, 1.5], 1.0)
	assert w == pytest.approx([0.25, 0.25, 0.25, 0.25, 0.0])


def test_cell_lookup_and_decode():
	conns = np.array([[0, 1], [1, 2]])
	addr = TC.addresses(np.array([[True, False, True]]), conns)
	assert addr.tolist() == [[2, 1]]
	written, true = TC.lookup(np.array([[0, 2, 1], [1, 1, 0]]), addr)
	assert written.tolist() == [[True, True]] and true.tolist() == [[True, False]]
	one = np.zeros((1, 16), bool)
	one[0, 0] = True   # first bank, raising half
	assert TC.decode(one)[0].tolist() == [0.75, 0.5, 0.5, 0.5]
