"""CTRL-154 P2: the hold-gap decomposition's band split and band transfer on synthetic signals."""
import math

import numpy as np

from wnn.control_bench.probes import hold_gap_decomp as D

DT = 0.001


def test_bands_put_a_bias_and_a_2p5hz_line_where_they_belong():
	t = np.arange(2000) * DT
	d = np.stack([0.01 + 0.02 * np.sin(2 * math.pi * 2.5 * t), np.zeros_like(t)], 1)
	b = D.bands(d, DT)
	assert abs(b["bias"] - 0.01) < 1e-9
	assert b["mid"] > 0.7 * 0.02 / math.sqrt(2)   # boxcar bands are not brick-wall: ~80 % of the line passes
	assert b["jit"] < 0.2 * b["mid"] and b["mid_pitch"] == 0.0


def test_band_transfer_recovers_gain_and_lag():
	t = np.arange(8000) * DT
	f = np.fft.rfftfreq(len(t), DT)
	x = np.fft.rfft(np.sin(2 * math.pi * 2.5 * t))
	y = np.fft.rfft(3.0 * np.sin(2 * math.pi * 2.5 * t - math.radians(30)))
	h = D.band_transfer(y, x, (f >= 1.5) & (f <= 3.5))
	assert abs(abs(h) - 3.0) < 1e-6 and abs(-math.degrees(np.angle(h)) - 30.0) < 1e-6
