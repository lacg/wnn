"""thrust_err — CTRL-144 arm B (--obs-thrust-err, controller ABI 88): the fz_err row's ladder
(docs/ctrl144_tbank_ranges_spec.md §1c, docs/ctrl144_tbank_ranges_prereg.md Amendment 1, 09/12/2026).

THE ROW (computed in Rust, controller/tail_extra.rs): fz_err = acc_z - sqrt(a_cmd,x^2 + a_cmd,y^2 + g^2) in
m/s^2, the measured BODY-z specific force minus the specific thrust the student's own tracking tilt law
commands (a_cmd = (ar + wn^2 e) + 2 zeta wn ev, tilt_ref_err.rs). 0 = the law's thrust delivered. No mass,
no thrust coefficient, no estimator state, no MPCOF part: every operand is a row the student reads.

THE LADDER: zero-referenced (feature_layout.ZERO_REFERENCED), so the base is the CENTRED quantile ladder
(evaluator._centred_thresholds, whatever --calib-ladder says: fz_err has no other sensible base). It keeps
its KEEP innermost cut pairs (the fitted hover resolution) and its outer cuts move out to the fixed PHYSICAL
reach, asymmetric like the plant (InputOuterRange.reach_sides, geometric spacing, the last cut exactly at
the bound): down to -REACH_DN (the heavy-unit deficit, T/W 1.56, surplus -0.35 transient-limited: about
g * 0.30), up to +REACH_UP (the climb surplus tail +0.45..+0.56 and the T=3.5 |a| p999: about g * 0.50) —
the same physical bounds as the arm-A acc_z twin (spec §1a/§1c). Never fitted past the kept pairs: the
onset tail is about 1 % of the calibration samples.
"""

from __future__ import annotations

import numpy as np

from .input_outer_range import InputOuterRange

THRUST_ERR_ROW = "fz_err"
# Kept inner cut pairs of the centred base ladder (spec §1c: K = 2).
KEEP = 2
# The outermost cuts (m/s^2): -2.9 below, +4.9 above (spec §1c, the arm-A bounds).
REACH_DN = 2.9
REACH_UP = 4.9


def thrust_err_cuts(centred_base) -> np.ndarray:
	"""The fz_err ladder from its centred base ladder (module note); ascending, len(base) cuts."""
	base = np.asarray(centred_base, dtype=float)
	if len(base) // 2 <= KEEP:
		raise ValueError(f"{THRUST_ERR_ROW}: a {len(base)}-cut ladder keeps every pair at K={KEEP} "
		                 f"(need bits_per_feature > {2 * KEEP + 1})")
	c = InputOuterRange.reach_sides(base, KEEP, REACH_DN, REACH_UP)
	# a * (B / a)^1 can miss B by an ulp: the outermost cut is the physical bound EXACTLY (a side whose kept
	# cut already reaches its bound keeps its base cuts, InputOuterRange._side, and is left alone).
	if c[-2] < REACH_UP:
		c[-1] = REACH_UP
	if c[1] > -REACH_DN:
		c[0] = -REACH_DN
	return c


def token() -> str:
	"""Provenance of the fixed ladder constants: 'K2:-2.9:+4.9'."""
	return f"K{KEEP}:-{REACH_DN:g}:+{REACH_UP:g}"


__all__ = ["THRUST_ERR_ROW", "KEEP", "REACH_DN", "REACH_UP", "thrust_err_cuts", "token"]
