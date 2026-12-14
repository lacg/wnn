"""DenseInnerCuts — CTRL-149 A1 (--dense-inner-cuts): the FIXED inner cuts of an existing dense ladder take new
VALUES, same count (docs/ctrl149_inner_cuts_prereg.md).

WHY (docs/ctrl_hold_attitude_gap_twtm.md, 12/12/2026): TWTM's hold steady gap to MPCOF is ~86 % a 1.5-3 Hz roll limit
cycle. The roll/pitch RATE rows (gyro_x / gyro_y, --gyro-xy-ladder dense_hold) cut at +-0.004 | 0.013 | 0.026 | 0.80
rad/s: the inner two sit at 0.4-1.2 sigma of the gyro noise (0.0107 rad/s) and everything from 0.026 to 0.80 rad/s
(1.5-46 deg/s) is ONE bin, where 76-80 % of the student's own hover samples live (training plant, CTRL-149 design
read): the rate feedback is sign-only there, a relay. The attitude-error rows (roll_err / pitch_err, --tilt-err-ladder
dense) cut at +-0.08 | 0.20 | 0.45 deg then jump to the quantile pair at ~2.5-3 deg.

THE CHANGE: per named group, the dense ladder's fixed inner magnitudes are REPLACED by the given ones; the count must
equal today's (values only: the ladder keeps bpf cuts, its quantile pairs are still fitted beyond the last fixed cut,
the feature count and the state-prefix layout are untouched). Every other row, and every row with the flag off, is
byte-identical. The flag needs the group's dense ladder to be on (it overrides that ladder, it does not create one).

SPEC: 'GROUP=c1:c2:...[,GROUP=...]', ascending positive magnitudes; groups
	gyro_xy  gyro_x / gyro_y   rad/s   (needs --gyro-xy-ladder; 4 cuts)
	tilt     roll_err / pitch_err  DEGREES  (needs --obs-tilt-ref-err with --tilt-err-ladder dense; 3 cuts)
e.g. 'gyro_xy=0.026:0.08:0.25:0.8,tilt=0.2:0.45:1.2'.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# group -> (feature names, unit scale to the feature's own units (tilt: deg -> rad))
INNER_CUT_GROUPS: dict[str, tuple[tuple[str, ...], float]] = {
	"gyro_xy": (("gyro_x", "gyro_y"), 1.0),
	"tilt": (("roll_err", "pitch_err"), float(np.pi / 180.0)),
}
# The CLI flag that turns the group's dense ladder on.
INNER_CUT_LADDER_FLAGS: dict[str, str] = {
	"gyro_xy": "--gyro-xy-ladder", "tilt": "--obs-tilt-ref-err with --tilt-err-ladder dense",
}


@dataclass(frozen=True)
class DenseInnerCuts:
	"""Per group (name, ascending magnitudes in the spec's units), in the spec's order."""
	groups: tuple[tuple[str, tuple[float, ...]], ...]

	def __post_init__(self):
		if not self.groups:
			raise ValueError("dense inner cuts: no group given (e.g. 'gyro_xy=0.026:0.08:0.25:0.8')")
		names = [g for g, _ in self.groups]
		if len(set(names)) != len(names):
			raise ValueError(f"dense inner cuts: a group is given twice ({names})")
		for name, cuts in self.groups:
			self._check_group(name, cuts)

	@staticmethod
	def _check_group(name: str, cuts: tuple[float, ...]) -> None:
		if name not in INNER_CUT_GROUPS:
			raise ValueError(f"dense inner cuts: unknown group {name!r} — one of {sorted(INNER_CUT_GROUPS)}")
		c = np.asarray(cuts, dtype=float)
		if c.size < 1 or not np.all(np.isfinite(c)) or c[0] <= 0.0 or np.any(np.diff(c) <= 0.0):
			raise ValueError(f"dense inner cuts {name}: need strictly increasing positive magnitudes (got {list(cuts)})")

	@classmethod
	def parse(cls, spec: str) -> "DenseInnerCuts":
		"""'gyro_xy=0.026:0.08:0.25:0.8,tilt=0.2:0.45:1.2' -> DenseInnerCuts((('gyro_xy', (...)), ('tilt', (...))))."""
		return cls(groups=tuple(cls._parse_group(part) for part in str(spec).split(",")))

	@staticmethod
	def _parse_group(part: str) -> tuple[str, tuple[float, ...]]:
		name, eq, rest = part.strip().partition("=")
		if not eq or not rest:
			raise ValueError(f"dense inner cuts: bad group {part!r} — expected NAME=c1:c2:...")
		try:
			return name.strip(), tuple(float(x) for x in rest.split(":"))
		except ValueError:
			raise ValueError(f"dense inner cuts: bad number in {part!r}") from None

	def cuts_for(self, feature: str) -> "tuple[float, ...] | None":
		"""The feature's fixed inner magnitudes in ITS units (tilt in rad), or None (the row is untouched)."""
		for name, cuts in self.groups:
			rows, scale = INNER_CUT_GROUPS[name]
			if feature in rows:
				return tuple(float(c) * scale for c in cuts)
		return None

	def names(self) -> tuple[str, ...]:
		return tuple(g for g, _ in self.groups)

	def override(self, feature: str, base_inner) -> "tuple[float, ...] | None":
		"""The dense inner cuts of `feature`: this spec's when it names the row, else `base_inner`. A named row must
		already be on a dense ladder with the same number of fixed cuts (values only)."""
		mine = self.cuts_for(feature)
		if mine is None:
			return base_inner
		if base_inner is None:
			raise ValueError(f"dense inner cuts: {feature} is not on a dense ladder — the group needs "
			                 f"{INNER_CUT_LADDER_FLAGS[self._group_of(feature)]}")
		if len(mine) != len(base_inner):
			raise ValueError(f"dense inner cuts: {feature} has {len(base_inner)} fixed cuts, the spec gives {len(mine)} "
			                 f"(values only: the count stays)")
		return mine

	def _group_of(self, feature: str) -> str:
		return next(g for g, _ in self.groups if feature in INNER_CUT_GROUPS[g][0])

	def token(self) -> str:
		"""Provenance (the calibration token's inner: value): 'gyro_xy=0.026:0.08:0.25:0.8+tilt=0.2:0.45:1.2'."""
		return "+".join(f"{name}=" + ":".join(f"{float(c):g}" for c in cuts) for name, cuts in self.groups)


def add_dense_inner_cuts_arg(ap) -> None:
	"""The phased_ga option (default None = today's ladders, byte-identical)."""
	ap.add_argument("--dense-inner-cuts", default=None, metavar="GROUP=c1:c2:..[,GROUP=..]",
	                help="CTRL-149 A1: new VALUES for the fixed inner cuts of an existing dense ladder, same count "
	                     "(gyro_xy = gyro_x/gyro_y in rad/s, 4 cuts, needs --gyro-xy-ladder; tilt = roll_err/pitch_err "
	                     "in DEGREES, 3 cuts, needs --obs-tilt-ref-err with --tilt-err-ladder dense). The quantile "
	                     "pairs beyond the last fixed cut are fitted as today. Unset = today's ladder.")


def resolve_dense_inner_cuts(args) -> None:
	"""CTRL-149: --dense-inner-cuts parses and every group it names has its dense ladder on."""
	spec = getattr(args, "dense_inner_cuts", None)
	if spec is None:
		return
	try:
		cuts = DenseInnerCuts.parse(spec)
	except ValueError as e:
		raise SystemExit(f"--dense-inner-cuts: {e}")
	off = [INNER_CUT_LADDER_FLAGS[g] for g in cuts.names() if not _ladder_on(args, g)]
	if off:
		raise SystemExit(f"--dense-inner-cuts {spec}: needs {', '.join(off)} (it re-values a dense ladder the run does not fly).")


def _ladder_on(args, group: str) -> bool:
	if group == "gyro_xy":
		return getattr(args, "gyro_xy_ladder", None) is not None
	return bool(getattr(args, "obs_tilt_ref_err", False)) and getattr(args, "tilt_err_ladder", "dense") == "dense"


__all__ = ["DenseInnerCuts", "INNER_CUT_GROUPS", "INNER_CUT_LADDER_FLAGS", "add_dense_inner_cuts_arg",
           "resolve_dense_inner_cuts"]
