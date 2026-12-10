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

FIXED CUTS (--obs-thrust-err-cuts C1:C2:..., CTRL-144 arm B(c), Luiz 09/12/2026): the data-placed inner pairs
land at about +-0.02 / +-0.056 m/s^2, inside the accelerometer noise (about 0.126 m/s^2), so they flicker in hover.
The flag replaces the whole ladder with the given cuts VERBATIM: the same count as the centred base (the layout and
bit count do not move), strictly ascending, first == -REACH_DN and last == +REACH_UP (the physical reach), none
inside the +-DEAD_BAND noise band. Unset = the ladder above, byte-identical.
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
# No fixed cut may lie strictly inside (-DEAD_BAND, +DEAD_BAND) (m/s^2): about 1.6 sigma of the accelerometer noise.
DEAD_BAND = 0.2


def thrust_err_cuts(centred_base, fixed: str | None = None) -> np.ndarray:
	"""The fz_err ladder from its centred base ladder (module note); ascending, len(base) cuts. `fixed` (the
	--obs-thrust-err-cuts string) replaces it verbatim, checked against the base's cut count."""
	if fixed:
		return np.array(parse_fixed_cuts(fixed, len(centred_base)), dtype=float)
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


def parse_fixed_cuts(text: str, n_cuts: int) -> tuple[float, ...]:
	"""The --obs-thrust-err-cuts string as floats, or ValueError naming the broken rule (module note)."""
	try:
		cuts = tuple(float(c) for c in str(text).split(":"))
	except ValueError:
		raise ValueError(f"'{text}': colon-separated floats expected") from None
	_check_fixed_cuts(cuts, n_cuts)
	return cuts


def _check_fixed_cuts(cuts: tuple, n_cuts: int) -> None:
	if len(cuts) != n_cuts:
		raise ValueError(f"{len(cuts)} cuts, the {THRUST_ERR_ROW} ladder has {n_cuts} (= bits_per_feature)")
	if any(b <= a for a, b in zip(cuts, cuts[1:])):
		raise ValueError(f"{cuts}: cuts must be strictly ascending")
	if cuts[0] != -REACH_DN or cuts[-1] != REACH_UP:
		raise ValueError(f"first / last cut must be -{REACH_DN:g} / +{REACH_UP:g} (the physical reach), got "
		                 f"{cuts[0]:g} / {cuts[-1]:g}")
	inside = [c for c in cuts if -DEAD_BAND < c < DEAD_BAND]
	if inside:
		raise ValueError(f"cuts {inside} lie inside the +-{DEAD_BAND:g} m/s^2 noise band")


def token(fixed: str | None = None) -> str:
	"""Provenance of the ladder: 'K2:-2.9:+4.9' (data-placed), or 'fixed:<cuts>' (--obs-thrust-err-cuts, each cut
	in %g, so equal values give one token)."""
	if fixed:
		return "fixed:" + ":".join(f"{float(c):g}" for c in str(fixed).split(":"))
	return f"K{KEEP}:-{REACH_DN:g}:+{REACH_UP:g}"


__all__ = ["THRUST_ERR_ROW", "KEEP", "REACH_DN", "REACH_UP", "DEAD_BAND", "thrust_err_cuts", "parse_fixed_cuts",
           "token"]
