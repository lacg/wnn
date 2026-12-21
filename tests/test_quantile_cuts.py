"""CTRL-171 item 4: the ONE uniform-quantile cut rule (wnn.ram.quantile_cuts), shared by the IDS encoder and
the drone controller. Pins it byte-for-byte to the IDS rule as it stood before the move (IDS cut caches must
not move) and checks both callers route through it."""

import numpy as np

from wnn.ram.quantile_cuts import TIE_NUDGE, nudge_ties, uniform_quantile_cuts


def _ids_rule_pre_ctrl171(values, nb):
	"""ThermometerEncoder._distributive_thresholds verbatim as of controller ABI 105 / worker ABI 39."""
	quantiles = np.linspace(0, 100, nb + 2)[1:-1]
	thresholds = np.percentile(values, quantiles)
	for i in range(1, len(thresholds)):
		if thresholds[i] <= thresholds[i - 1]:
			thresholds[i] = thresholds[i - 1] + 1e-10
	return thresholds


def _samples(rng):
	yield rng.normal(size=5000)
	yield rng.exponential(size=3001)
	yield rng.integers(0, 4, size=2000).astype(float)     # few distinct values -> ties
	yield np.zeros(100)                                    # constant feature
	yield np.concatenate([np.zeros(900), rng.normal(size=100)])


def test_byte_identical_to_the_pre_ctrl171_ids_rule():
	rng = np.random.default_rng(171)
	for v in _samples(rng):
		for nb in (1, 2, 7, 8, 10, 12, 16, 24, 32, 64):
			assert uniform_quantile_cuts(v.copy(), nb).tobytes() == _ids_rule_pre_ctrl171(v.copy(), nb).tobytes()


def test_ladder_strictly_increasing_and_ties_nudged():
	cuts = uniform_quantile_cuts(np.zeros(50), 5)
	assert np.all(np.diff(cuts) > 0)
	assert cuts.tolist() == [0.0, TIE_NUDGE, 2 * TIE_NUDGE, 3 * TIE_NUDGE, 4 * TIE_NUDGE]
	assert nudge_ties(np.array([1.0, 0.5, 2.0])).tolist() == [1.0, 1.0 + TIE_NUDGE, 2.0]


def test_both_callers_use_the_shared_rule():
	import wnn.control.evaluator as drone
	import wnn.representations.thermometer as ids
	assert drone.uniform_quantile_cuts is uniform_quantile_cuts
	assert ids.uniform_quantile_cuts is uniform_quantile_cuts and ids.nudge_ties is nudge_ties
	enc = ids.ThermometerEncoder.__new__(ids.ThermometerEncoder)
	v = np.random.default_rng(3).normal(size=777)
	assert enc._distributive_thresholds(v.copy(), 9).tobytes() == uniform_quantile_cuts(v.copy(), 9).tobytes()
