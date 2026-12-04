"""CTRL-114 (Luiz 04/12/2026, docs/ctrl114_failure_definitions_vs_literature.md §3.1): the LITERATURE block per unit,
from the scorers' opt-in fail_out (track-fail) + lit_out (controller/track_fail.rs; measurement only, rows unchanged):
  track_fail = episodes lost (> 1 m from the setpoint at any step, or the sim diverged); n_succ = the rest;
  tilt = roll/pitch-only err (deg; angle between the reference and true thrust axes, heading-invariant) over EVERY
         episode on err's steps (so tilt <= err); tilt_succ / pos_succ = over the n_succ episodes only (NaN if none).
Moved from ctrl83/score_cell.py (WNN-7).
"""
import math

import numpy as np

from wnn.control_bench.scoring.gates import die

LIT_COLS = ("track_fail", "n_succ", "tilt", "tilt_succ", "pos_succ")


def lit_unit(fl, lit, episodes, who):
	"""The LIT_COLS values of one unit from the [lost, episodes] + [n_succ, Σtilt, Σtilt_succ, Σpos_succ] sinks."""
	if len(fl) != 2 or int(fl[1]) != episodes or len(lit) != 4:
		die(f"{who}: literature sinks fail_out {fl} lit_out {lit} (expected [lost, {episodes}] + 4 sums)")
	lost, (ns, ta, ts, ps) = int(fl[0]), lit
	if int(ns) != episodes - lost:
		die(f"{who}: n_succ {ns} != episodes {episodes} - lost {lost}")
	succ = (lambda x: x / ns) if ns > 0 else (lambda x: float("nan"))  # noqa: E731
	return [lost, int(ns), math.degrees(ta / episodes), math.degrees(succ(ts)), succ(ps)]


def lit_summary(U, c0):
	"""Pooled literature summary of per-unit rows whose LIT_COLS start at column c0 (success means weighted by n_succ)."""
	ns = U[:, c0 + 1]
	w = ns.sum()
	pooled = lambda c: float(np.nansum(U[:, c] * ns) / w) if w > 0 else None  # noqa: E731
	return dict(track_fail=int(U[:, c0].sum()), n_succ=int(w), tilt=float(U[:, c0 + 2].mean()), tilt_succ=pooled(c0 + 3),
	            pos_succ=pooled(c0 + 4))
