"""CTRL-116 #0 (a): the figure fundamental of a traced signal — measurement arithmetic on the Rust trace rows only.

The TEST figure is x = A(cos ωs − 1), y = (A/2) sin 2ωs (ω = 2π/T, phase 0, no rotation), so world x carries the
fundamental at ω and world y at 2ω. Over a window [t0, t1] of one episode, achieved and reference are each projected
by least squares on {cos Ωt, sin Ωt, 1} (the constant absorbs the offset; a least-squares fit, not a DFT, so a window
shorter than a period — a failed episode's lap 1 — is still fitted, with the window length reported). The transfer
H = C_ach / C_ref gives:

  gain   = |H|            < 1 = the achieved motion is too small (feed-forward / authority deficit), > 1 = overshoot
  lag    = −arg H (deg)   > 0 = the achieved motion trails the reference (phase lag); lag/360·T = the lag in seconds
"""
import math

import numpy as np


def coeff(t, x, omega):
	"""Complex amplitude C of x(t) ≈ Re(C e^{iΩt}) + c0 (least squares); NaN when the fit is singular."""
	t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
	if len(t) < 3:
		return complex("nan")
	A = np.column_stack([np.cos(omega * t), np.sin(omega * t), np.ones_like(t)])
	(a, b, _), *_ = np.linalg.lstsq(A, x, rcond=None)
	return complex(a, -b)   # a cos + b sin = Re((a − ib) e^{iΩt})


def transfer(t, ach, ref, omega):
	"""(gain, lag_deg) of ach relative to ref at Ω; NaNs when the reference has no Ω content in the window."""
	cr, ca = coeff(t, ref, omega), coeff(t, ach, omega)
	if not (abs(cr) > 1e-9 and math.isfinite(abs(ca))):
		return float("nan"), float("nan")
	h = ca / cr
	return abs(h), -math.degrees(math.atan2(h.imag, h.real))


def decompose(t, e, omega):
	"""(dc, fundamental RMS, residual RMS) of an error signal e(t): the least-squares split into a constant (drift /
	offset), the Ω component (the per-cycle gain-phase miss) and everything else (other harmonics, noise, wander)."""
	t, e = np.asarray(t, dtype=float), np.asarray(e, dtype=float)
	if len(t) < 3:
		return float("nan"), float("nan"), float("nan")
	A = np.column_stack([np.cos(omega * t), np.sin(omega * t), np.ones_like(t)])
	(a, b, c), *_ = np.linalg.lstsq(A, e, rcond=None)
	resid = e - A @ np.array([a, b, c])
	return float(c), float(math.hypot(a, b) / math.sqrt(2.0)), float(np.sqrt(np.mean(resid ** 2)))


def accel(t, v):
	"""Achieved acceleration from the traced TRUE velocity (central differences)."""
	return np.gradient(np.asarray(v, dtype=float), np.asarray(t, dtype=float))


def quartiles(xs):
	"""(median, q25, q75, n) over the finite values; NaNs when none."""
	x = np.asarray([v for v in xs if v is not None and math.isfinite(v)], dtype=float)
	if not len(x):
		return float("nan"), float("nan"), float("nan"), 0
	q25, q50, q75 = np.quantile(x, [0.25, 0.5, 0.75])
	return float(q50), float(q25), float(q75), int(len(x))
