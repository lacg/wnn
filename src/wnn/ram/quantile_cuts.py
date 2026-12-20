"""The ONE uniform-quantile thermometer cut rule, shared by the IDS encoder and the drone controller
(CTRL-171, Luiz 20/12/2026).

`uniform_quantile_cuts(values, n_cuts)` places `n_cuts` thresholds at the evenly spaced interior
quantiles k/(n_cuts+1), k = 1..n_cuts, of `values` (numpy's default linear interpolation), then
nudges every tied or decreasing cut 1e-10 above its predecessor so the ladder is strictly increasing.

This is, byte for byte, the rule the IDS encoder has always used
(`ThermometerEncoder._distributive_thresholds`, the QUANTILE cut method), so IDS cut caches do not
move. Until CTRL-171 the drone carried a second copy (`np.quantile` over
`np.linspace(1/(b+1), b/(b+1), b)`, no tie nudge): the same positions on paper, but the two position
grids differ in the last ulp for most sizes, so the two copies produced different cuts. The drone's
legacy quantile ladder now calls this function (controller ABI 106, a drone lineage change).

The position grid is computed as percentages (`np.linspace(0, 100, n + 2)[1:-1]` through
`np.percentile`); do not "simplify" it to fractions, that changes cuts in the last bit.
"""

from __future__ import annotations

import numpy as np

# The minimum gap between consecutive cuts when the data ties them (few distinct values).
TIE_NUDGE = 1e-10


def uniform_quantile_cuts(values: np.ndarray, n_cuts: int) -> np.ndarray:
	"""`n_cuts` strictly increasing thresholds at the interior uniform quantiles of `values`."""
	percents = np.linspace(0, 100, n_cuts + 2)[1:-1]
	return nudge_ties(np.percentile(values, percents))


def nudge_ties(cuts: np.ndarray) -> np.ndarray:
	"""Make a non-decreasing ladder strictly increasing IN PLACE: each cut at or below its
	predecessor moves to predecessor + TIE_NUDGE (the IDS streaming t-digest fit uses it too)."""
	for i in range(1, len(cuts)):
		if cuts[i] <= cuts[i - 1]:
			cuts[i] = cuts[i - 1] + TIE_NUDGE
	return cuts
