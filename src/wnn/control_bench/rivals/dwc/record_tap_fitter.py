"""CTRL-168 B1 PLUMBING SMOKE ONLY: a DAgger fit callback that hands every round's records to the MLP fitter (which keeps
flying the loop: the only head ram_controller can fly today) AND to a DwcFitter. It measures the DWC fit on the paired
run's REAL records (feature distributions, record volume, fit wall time); it is NOT B1 — the DWC never flies its own
rollouts here (that needs the Rust DwcHead, design doc §5)."""

from __future__ import annotations

import time


class RecordTapFitter:
	def __init__(self, mlp_fitter, dwc_fitter):
		self.mlp, self.dwc = mlp_fitter, dwc_fitter
		self.dwc_s = 0.0

	def __call__(self, feats, targets, n: int, in_dim: int, out_dim: int, round_idx: int, seg=None):
		t0 = time.time()
		self.dwc(feats, targets, n, in_dim, out_dim, round_idx, seg)
		self.dwc_s += time.time() - t0
		return self.mlp(feats, targets, n, in_dim, out_dim, round_idx, seg)

	def end_fold(self, iter_fitness, keep_best: bool):
		self.dwc.end_fold(iter_fitness, keep_best)
		return self.mlp.end_fold(iter_fitness, keep_best)

	def __getattr__(self, name):
		return getattr(self.mlp, name)
