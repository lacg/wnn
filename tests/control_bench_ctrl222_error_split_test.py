"""CTRL-222: the error split adds up and finds the parts that were put in; the position probe moves only what it says."""
import numpy as np
import pytest

from wnn.control_bench.probes import error_split as ES
from wnn.control_bench.probes.position_response import moved

T = 5.5
t = np.arange(1, 2201) * 0.01
W = 2 * np.pi / T
ref = np.column_stack([np.cos(W * t), 0.5 * np.sin(2 * W * t), 0 * t])


def parts(e, period=T):
	return ES.split(t, e, ref, period)


def test_the_parts_add_up_to_the_mean_square():
	e = np.cumsum(np.random.default_rng(1).normal(0, 0.01, (len(t), 3)), 0) + 0.3
	for period in (T, None):
		np.testing.assert_allclose(parts(e, period)["ms"].sum(0), (e ** 2).mean(0), rtol=1e-9)


def test_a_smaller_and_late_figure_is_found():
	lag, gain = 0.2, 0.8
	flown = gain * np.column_stack([np.cos(W * (t - lag)), 0.5 * np.sin(2 * W * (t - lag)), 0 * t])
	r = parts(ref - flown)
	g, s = ES.gain_lag(r["ratio"], T)
	np.testing.assert_allclose(g, gain, atol=1e-9)
	np.testing.assert_allclose(s, lag, atol=1e-9)
	assert r["ms"][[0, 3, 4, 5]].sum() < 1e-12


def test_offset_drift_and_shaking_go_to_their_parts():
	e = np.column_stack([0 * t + 0.1, 0.05 * np.cos(np.pi * 5 * (np.arange(len(t)) + 0.5) / len(t)), 0.02 * np.sin(2 * np.pi * 4 * t)])
	ms = parts(e, None)["ms"]
	assert [ES.PARTS[i] for i in ms.argmax(0)] == ["standing", "slow", "fast"]
	assert (ms.max(0) / ms.sum(0)).min() > 0.99


def test_lean_is_the_angle_and_a_perfect_flight_has_none():
	a, v = np.array([[3.0, -1.0]]), np.array([[0.5, 0.2]])
	need = ES.path_axis(a, v, 0.78)
	assert np.linalg.norm(ES.lean(need, need)) == 0
	half = np.radians(10) / 2
	q = np.array([[np.cos(half), 0, np.sin(half), 0]])   # 10 deg nose down: the thrust leans to +x
	up = np.array([[0.0, 0.0, 1.0]])
	turn = ES.lean(up, ES.thrust_axis(q))
	np.testing.assert_allclose(np.degrees(turn), [[0, 10, 0]], atol=1e-9)


def test_the_position_probe_moves_the_rows_and_the_hint():
	names = ["e_x", "e_y", "roll_err", "pitch_err", "pitch_err_m", "v_x"]
	f = np.array([0.1, 0.2, 0.0, 0.03, 0.03, 0.5])
	both = moved(f, names, "x", 0.3, "both")
	np.testing.assert_allclose(both, [0.3, 0.2, 0.0, 0.03 + 0.2 / 9.81, 0.03 + 0.2 / 9.81, 0.5], rtol=1e-6)
	np.testing.assert_allclose(moved(f, names, "x", 0.3, "rows")[3:], f[3:], rtol=1e-6)
	assert moved(f, names, "y", 0.4, "hint")[2] < 0 and moved(f, names, "y", 0.4, "hint")[1] == np.float32(0.2)
	np.testing.assert_allclose(moved(f, names, "x", 0.1, "both"), f, atol=1e-7)


def test_settling_windows_split_standing_from_the_rest():
	from wnn.control_bench.probes.hold_settling import WINDOW, windows
	t = np.arange(4 * WINDOW) / 1000.0
	e = np.stack([0.1 + 0.2 * np.sin(2 * np.pi * t), np.zeros_like(t), np.zeros_like(t)], 1)
	total, standing = windows(e)
	np.testing.assert_allclose(standing, 0.01, rtol=1e-9)
	np.testing.assert_allclose(total, 0.01 + 0.02, rtol=1e-9)


def test_spectrum_bands_keep_the_power_and_find_the_frequency():
	from wnn.control_bench.probes.error_split_spectrum import BANDS, bands
	t = np.arange(500) * 0.01
	x = np.stack([np.cos(2 * np.pi * 1.2 * t), np.zeros_like(t)], 1)
	power = bands(x, 0.01)
	np.testing.assert_allclose(power.sum(), x.var(0).sum(), rtol=1e-9)
	assert BANDS[int(power.argmax())] == 1.0


def test_only_an_all_zero_reference_is_made_longer():
	from wnn.control_bench.probes.position_response import REST_S, longer
	assert len(longer(([0.0] * 60906, 1))[0]) == 60906 + 6000 * (REST_S - 10)
	with pytest.raises(ValueError):
		longer(([0.0, 1.0], 1))
