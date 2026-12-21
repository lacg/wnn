"""CTRL-172: every TEST unit of one (cell, controller, task) — the pooled standard numbers and the bootstrap series.

Pooling follows the standard reads: succ % over all the cell's episodes, err / steady / pos the mean over every
episode (drifted ones fully charged), pos (succ) weighted by each unit's n_succ (lit.lit_summary), RMSE xy the
summarize_sink mean over the successful figure-8 episodes. The summary is exact; display flooring is the renderer's.
"""
import numpy as np

from wnn.control.tracking import summarize_sink
from wnn.control_bench.crossflow import crash_classes as CC
from wnn.control_bench.crossflow.ratio_series import RatioSeries


class TaskRead:
	def __init__(self, units: list, kind: str):
		self.units = sorted(units, key=lambda u: u.unit)
		self.kind = kind
		if len({u.unit for u in self.units}) != len(self.units):
			raise ValueError("TaskRead: a unit appears twice")

	def unit_ids(self) -> tuple:
		return tuple(u.unit for u in self.units)

	def episodes(self) -> int:
		return sum(u.n for u in self.units)

	def summary(self) -> dict:
		s, n = (sum(x) for x in zip(*(u.succ_count() for u in self.units)))
		cat = lambda f: np.concatenate([f(u) for u in self.units])  # noqa: E731
		ps, ns = (sum(x) for x in zip(*(u.pos_succ_sums() for u in self.units)))
		alt = cat(lambda u: u.alt)
		out = {"units": len(self.units), "episodes": n, "successes": s, "succ_pct": 100.0 * s / n if n else None,
			"lost": sum(u.lost_unit for u in self.units), "att_fails": sum(u.att_fails() for u in self.units),
			"err": float(cat(lambda u: u.err_deg()).mean()), "steady": float(cat(lambda u: u.steady_deg()).mean()),
			"pos": float(cat(lambda u: u.pos()).mean()), "pos_succ": ps / ns if ns else None,
			"alt_steady": float(np.nanmean(alt)) if np.isfinite(alt).any() else None, "crash": self.crash_counts()}
		if self.kind == "fig8":
			out["rmse_xy"] = summarize_sink([x for u in self.units for x in u.sinks.ravel().tolist()])["rmse_xy"]
		return out

	def crash_counts(self) -> dict:
		c = {k: 0 for k in CC.CLASSES}
		for u in self.units:
			for k in u.crash:
				c[k] += 1
		return c

	def succ_series(self, masks: dict = None) -> RatioSeries:
		"""succ % per unit (masks: unit -> bool episode mask, the §5.2 subset)."""
		pairs = [u.succ_count(None if masks is None else masks[u.unit]) for u in self.units]
		return RatioSeries(self.unit_ids(), np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float), 100.0)

	def mean_series(self, column: str) -> RatioSeries:
		"""Per-unit sum and count of a per-episode column (err | pos)."""
		f = {"err": lambda u: u.err_deg(), "pos": lambda u: u.pos()}[column]
		return RatioSeries(self.unit_ids(), np.array([f(u).sum() for u in self.units]), np.array([float(u.n) for u in self.units]))

	def tw_masks(self, floor: float) -> dict:
		"""unit -> episodes whose foreign T/W >= floor."""
		return {u.unit: u.tw >= floor for u in self.units}

	def tw_by_unit(self) -> dict:
		return {u.unit: u.tw for u in self.units}
