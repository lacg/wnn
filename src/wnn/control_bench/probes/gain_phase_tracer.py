"""CTRL-116 #0 (a): reduces each traced unit to per-episode figure-fundamental rows as soon as its call returns
(scoring/track.score_pc tracer protocol: .eps + .take(unit, rows, sink)), so a 35-unit trace never sits in memory.

Per traced episode and per world axis (x at ω, y at 2ω, probes/harmonic.py) over two windows of the metric window
(k > w0, before the crash):
  lap1  the first figure period after the ramp (truncated at the crash: a lap-1 failure fits what it flew)
  last  the final period before the crash (failed) or the episode end (survived)
position gain / lag (achieved TRUE position vs the reference row) and acceleration gain / lag (d/dt of the TRUE velocity
vs the reference table's a_ref at the same step). A window shorter than half a period is not fitted (NaN).
"""
import math

import numpy as np

from wnn.control.tracking import SINK  # floats per episode (8 since controller ABI 94)
from wnn.control_bench.probes import harmonic as H
from wnn.control_bench.probes import trace_probe as TP

C_XREF, C_YREF = 10, 11


class GainPhaseTracer:
	def __init__(self, eps, table, period_s, row_len):
		self.eps, self.table, self.T, self.row_len = list(eps), table, float(period_s), int(row_len)
		self.omega = 2.0 * math.pi / self.T
		self.episodes = []

	def take(self, unit, rows, sink):
		tr = np.asarray(rows, dtype=np.float64).reshape(-1, self.row_len)
		for ep in self.eps:
			r = tr[tr[:, TP.C_EP] == ep]
			self.episodes.append(self.episode(unit, ep, r, bool(sink[ep * SINK + 4])))

	def episode(self, unit, ep, r, crashed):
		w = r[(r[:, TP.C_INWIN] > 0) & (r[:, TP.C_CRASH] == 0)]
		out = dict(unit=int(unit), ep=int(ep), crashed=crashed, t_end=float(r[-1, TP.C_T]) if len(r) else float("nan"),
		           window_s=float(w[-1, TP.C_T] - w[0, TP.C_T]) if len(w) > 1 else 0.0)
		if len(w) > 1:
			t0, t1 = w[0, TP.C_T], w[-1, TP.C_T]
			out.update(self.window("lap1", w[w[:, TP.C_T] <= t0 + self.T]))
			out.update(self.window("last", w[w[:, TP.C_T] >= t1 - self.T]))
			out["rms_xy"] = float(np.sqrt(np.mean(w[:, TP.C_EX] ** 2 + w[:, TP.C_EY] ** 2)))
		return out

	# (axis, harmonic multiple, true pos col, ref pos col, true vel col, a_ref table col)
	AXES = (("x", 1, TP.C_X, C_XREF, TP.C_VX, 4), ("y", 2, TP.C_Y, C_YREF, TP.C_VY, 5))

	def window(self, name, w):
		n = float(w[-1, TP.C_T] - w[0, TP.C_T]) if len(w) > 1 else 0.0
		res = {f"{name}_len_s": n}
		for axis in self.AXES:
			res.update(self.axis(name, w, axis) if n >= 0.5 * self.T else self.axis_nan(name, axis[0]))
		return res

	def axis(self, name, w, axis):
		ax, mult, cp, cr, cv, ca = axis
		t, k, om = w[:, TP.C_T], w[:, TP.C_K].astype(int), mult * self.omega
		pg, pl = H.transfer(t, w[:, cp], w[:, cr], om)
		ag, al = H.transfer(t, H.accel(t, w[:, cv]), self.table[k, ca], om)
		dc, fu, re = H.decompose(t, w[:, cr] - w[:, cp], om)   # position error ref − p on this axis
		return {f"{name}_{ax}_pos_gain": pg, f"{name}_{ax}_pos_lag": pl, f"{name}_{ax}_acc_gain": ag, f"{name}_{ax}_acc_lag": al,
		        f"{name}_{ax}_err_dc": abs(dc), f"{name}_{ax}_err_fund": fu, f"{name}_{ax}_err_resid": re}

	@staticmethod
	def axis_nan(name, ax):
		return {f"{name}_{ax}_{q}": float("nan") for q in ("pos_gain", "pos_lag", "acc_gain", "acc_lag", "err_dc", "err_fund", "err_resid")}
