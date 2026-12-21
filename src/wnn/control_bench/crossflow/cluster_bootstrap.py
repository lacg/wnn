"""CTRL-172 (prereg §5.1, §5.3): the paired cluster bootstrap over TEST units and the across-seed lower bound.

A contrast is a linear combination Σ w_i · value(series_i) of pooled ratios (RatioSeries). Every series is put on the
COMMON unit set, the units are resampled with replacement B = 10 000 times, the same resample is applied to every
series, and the percentile 95 % interval of the contrast is reported. The RNG is numpy's PCG64 seeded with
(BOOT_SEED, *key) so every (seed, task, column) interval is reproducible on its own, whatever the read order.
"""
import math

import numpy as np

from wnn.control_bench.crossflow.t_quantile import t95

BOOT_SEED = 172
RESAMPLES = 10_000


def common_units(series: list) -> tuple:
	"""The units every series carries (sorted)."""
	s = set(series[0].units)
	for x in series[1:]:
		s &= set(x.units)
	return tuple(sorted(s))


def contrast(series: list, weights: list) -> float:
	units = common_units(series)
	return float(sum(w * x.on(units).value() for x, w in zip(series, weights)))


def contrast_ci(series: list, weights: list, key: tuple, resamples: int = RESAMPLES) -> tuple:
	"""(point, lo, hi, n_units): the contrast and its percentile 95 % paired cluster-bootstrap interval."""
	units = common_units(series)
	on = [x.on(units) for x in series]
	rng = np.random.default_rng([BOOT_SEED, *[int(k) for k in key]])
	idx = rng.integers(0, len(units), size=(int(resamples), len(units)))
	boot = sum(w * x.resampled(idx) for x, w in zip(on, weights))
	point = float(sum(w * x.value() for x, w in zip(on, weights)))
	lo, hi = np.nanpercentile(boot, [2.5, 97.5])
	return point, float(lo), float(hi), len(units)


def lower_bound(values: list) -> dict:
	"""Across seeds: n, mean, SD (ddof 1), t(0.95, n − 1) and LB_t = mean − t·SD/√n (None below n = 2)."""
	v = [float(x) for x in values if x is not None and not math.isnan(float(x))]
	n = len(v)
	if n == 0:
		return {"n": 0, "mean": None, "sd": None, "t95": None, "lb": None}
	mean = sum(v) / n
	if n < 2:
		return {"n": n, "mean": mean, "sd": None, "t95": None, "lb": None}
	sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1))
	t = t95(n - 1)
	return {"n": n, "mean": mean, "sd": sd, "t95": t, "lb": mean - t * sd / math.sqrt(n)}
