"""CTRL-172: one controller's per-unit (numerator, denominator) pairs, the unit of the paired cluster bootstrap.

Every number the P1 / P2 reads compare is a pooled ratio over the TEST units: succ % = 100 · Σ successes / Σ episodes,
err = Σ per-episode err / Σ episodes, ... A resample of units (prereg §5.1: resample units with replacement, keeping
each unit's rows of every series together) re-pools the same units in every series, so the pairing is kept.
"""
import dataclasses as dc

import numpy as np


@dc.dataclass(frozen=True)
class RatioSeries:
	"""num[u], den[u] over the units `units` (sorted TEST unit ids); value = scale · Σnum / Σden."""
	units: tuple
	num: np.ndarray
	den: np.ndarray
	scale: float = 1.0

	def value(self) -> float:
		d = float(self.den.sum())
		return float("nan") if d == 0 else self.scale * float(self.num.sum()) / d

	def resampled(self, idx: np.ndarray) -> np.ndarray:
		"""(B,) pooled values over the unit resamples idx (B, U) of positions into self.units."""
		d = self.den[idx].sum(axis=1)
		with np.errstate(invalid="ignore", divide="ignore"):
			return self.scale * self.num[idx].sum(axis=1) / d

	def on(self, units: tuple) -> "RatioSeries":
		"""The same series restricted / reordered to `units` (every one must be present)."""
		pos = {u: i for i, u in enumerate(self.units)}
		missing = [u for u in units if u not in pos]
		if missing:
			raise ValueError(f"RatioSeries: units {missing[:3]} missing")
		ix = np.array([pos[u] for u in units], dtype=int)
		return RatioSeries(tuple(units), self.num[ix], self.den[ix], self.scale)
