"""InputOuterRange — CTRL-128 (CTRL-127 lever 1, --input-outer-range): the OUTER cuts of the named input rows
reach their measured physical range, while the INNER cuts stay the ones the run fitted (docs/ctrl128_input_outer_range_prereg.md).

WHY (Plane CTRL-127, 06/12/2026): TRPL2H5's feedback rows carry ladders sized for hovering. On the student's own
observations (sat_probe --student-obs, s1-s3) at T = 3.5 s the attitude-bias input abp_r sits past its +-0.1 rad
outer cut on 74 % of steps, e_y past +-0.18 m on 74-84 %, v_y past +-0.85 m/s on 63-73 %; the drift that ends the
fast figures (0.3 -> 0.5 m of y offset) is invisible past the outer cut. In hover, the same rows live inside the
inner cuts (abp, v: < 4 % of hover samples past the 2nd cut pair), so the outer pairs can move without touching
the hover addresses.

THE LADDER: the row's base ladder (whatever the run fits for it: the quantile fit, or the fixed CTRL-107
--track-input-range ladder on ev / ar) keeps its K innermost cut pairs, indices [h-K, h+K) of its bpf sorted cuts
(h = bpf // 2; an odd ladder's middle cut is kept too). The h-K outer cuts of each half are replaced, per side, by
cuts from the outermost KEPT cut a out to the bound B, the LAST cut exactly at +-B:
	m_j = a * (B / a)^(j / n),  j = 1 .. n = h - K          (a on its own side of 0: geometric, equal ratios)
	m_j = a + (B - a) * j / n                               (a on the other side of 0: linear, still increasing)
mirrored to -B on the lower half. B is the outermost cut (set at the measured T = 3.5 s p99, so about 1 % of the
fastest figure's samples fall past it); a side whose kept cut already reaches B keeps its base outer cuts (nothing
to extend). Every other row, and every row with the flag off, is byte-identical.

SPEC: 'GROUP=K:B[,GROUP=K:B ...]', groups abp (abp_r, abp_p), pos (e_x, e_y), vel (v_x, v_y), ev (ev_x, ev_y),
ar (ar_x, ar_y); e.g. 'abp=2:0.4,pos=2:0.9,vel=2:2.5,ev=2:1.5,ar=2:6.5'.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The row groups the flag may re-reach (feature_layout names).
OUTER_RANGE_GROUPS: dict[str, tuple[str, ...]] = {
	"abp": ("abp_r", "abp_p"), "pos": ("e_x", "e_y"), "vel": ("v_x", "v_y"),
	"ev": ("ev_x", "ev_y"), "ar": ("ar_x", "ar_y"),
}
# The CLI flag each group's rows need.
OUTER_RANGE_ROW_FLAGS: dict[str, str] = {
	"abp": "--obs-att-bias-pred", "pos": "--obs-pos-err-xy", "vel": "--obs-vel-xy",
	"ev": "--obs-vel-err-xy", "ar": "--obs-acc-ref-xy",
}


@dataclass(frozen=True)
class InputOuterRange:
	"""Per group (name, kept inner pairs K, outermost cut B), in the spec's order."""
	groups: tuple[tuple[str, int, float], ...]

	def __post_init__(self):
		if not self.groups:
			raise ValueError("input outer range: no row group given (e.g. 'abp=2:0.4,pos=2:0.9')")
		names = [g for g, _, _ in self.groups]
		if len(set(names)) != len(names):
			raise ValueError(f"input outer range: a row group is given twice ({names})")
		for name, keep, bound in self.groups:
			self._check_group(name, keep, bound)

	@staticmethod
	def _check_group(name: str, keep: int, bound: float) -> None:
		if name not in OUTER_RANGE_GROUPS:
			raise ValueError(f"input outer range: unknown row group {name!r} — one of {sorted(OUTER_RANGE_GROUPS)}")
		if int(keep) < 1:
			raise ValueError(f"input outer range {name}: keep at least the innermost cut pair (K >= 1, got {keep})")
		if not (np.isfinite(bound) and float(bound) > 0.0):
			raise ValueError(f"input outer range {name}: the outermost cut B must be > 0 (got {bound:g})")

	@classmethod
	def parse(cls, spec: str) -> "InputOuterRange":
		"""'abp=2:0.4,pos=2:0.9' -> InputOuterRange((('abp', 2, 0.4), ('pos', 2, 0.9)))."""
		return cls(groups=tuple(cls._parse_group(part) for part in str(spec).split(",")))

	@staticmethod
	def _parse_group(part: str) -> tuple[str, int, float]:
		name, eq, rest = part.strip().partition("=")
		keep, colon, bound = rest.partition(":")
		if not eq or not colon:
			raise ValueError(f"input outer range: bad group {part!r} — expected NAME=K:B")
		try:
			return name.strip(), int(keep), float(bound)
		except ValueError:
			raise ValueError(f"input outer range: bad number in {part!r} (K an integer, B a number)") from None

	def group_of(self, feature: str) -> "tuple[int, float] | None":
		"""(K, B) of the group `feature` belongs to, or None (the row is untouched)."""
		for name, keep, bound in self.groups:
			if feature in OUTER_RANGE_GROUPS[name]:
				return int(keep), float(bound)
		return None

	def features(self) -> tuple[str, ...]:
		"""Every feature name the flag re-reaches."""
		return tuple(f for name, _, _ in self.groups for f in OUTER_RANGE_GROUPS[name])

	def check_bpf(self, bpf: int) -> None:
		"""Refuse a K that leaves no outer pair to move at this bits_per_feature (a silent no-op otherwise)."""
		h = int(bpf) // 2
		for name, keep, _ in self.groups:
			if int(keep) >= h:
				raise ValueError(f"input outer range {name}: K={keep} keeps every pair of a {bpf}-cut ladder "
				                 f"(need K < {h})")

	def check_layout(self, names) -> None:
		"""Refuse a spec naming a group whose rows the layout lacks (a silent no-op otherwise)."""
		have = set(names)
		for name, _, _ in self.groups:
			missing = [f for f in OUTER_RANGE_GROUPS[name] if f not in have]
			if missing:
				raise ValueError(f"input outer range {name}: the layout has no {missing} rows "
				                 f"({OUTER_RANGE_ROW_FLAGS[name]})")

	@staticmethod
	def reach(base, keep: int, bound: float) -> np.ndarray:
		"""The base ladder with its outer h-K cuts per half replaced (module note); ascending, len(base) cuts."""
		return InputOuterRange.reach_sides(base, keep, bound, bound)

	@staticmethod
	def reach_sides(base, keep: int, bound_dn: float, bound_up: float) -> np.ndarray:
		"""reach with its own bound per side: the lower half out to -bound_dn, the upper to +bound_up
		(CTRL-144 B, fz_err's asymmetric reach). bound_dn == bound_up is reach, bit for bit."""
		c = np.asarray(base, dtype=float)
		h = len(c) // 2
		n = h - int(keep)
		if n < 1:
			raise ValueError(f"input outer range: K={keep} leaves no outer cut of a {len(c)}-cut ladder")
		upper = InputOuterRange._side(float(c[len(c) - h + int(keep) - 1]), float(bound_up), n, c[len(c) - n:])
		lower = -InputOuterRange._side(-float(c[h - int(keep)]), float(bound_dn), n, -c[:n][::-1])[::-1]
		return np.concatenate([lower, c[n:len(c) - n], upper])

	@staticmethod
	def _side(a: float, bound: float, n: int, base_outer) -> np.ndarray:
		"""n cuts above the kept cut a, the last at bound (one side, written for the upper half)."""
		if a >= bound:
			return np.asarray(base_outer, dtype=float)
		j = np.arange(1, n + 1) / n
		if a > 0.0:
			return a * (bound / a) ** j
		return a + (bound - a) * j

	def token(self) -> str:
		"""Provenance (the calibration token's outer: value): 'abp=2:0.4+pos=2:0.9'."""
		return "+".join(f"{name}={int(keep)}:{float(bound):g}" for name, keep, bound in self.groups)


def add_input_outer_range_arg(ap) -> None:
	"""The phased_ga option (default None = today's ladders, byte-identical)."""
	ap.add_argument("--input-outer-range", default=None, metavar="GROUP=K:B[,GROUP=K:B]",
	                help="CTRL-128: the named input rows (abp = abp_r/abp_p, pos = e_x/e_y, vel = v_x/v_y, "
	                     "ev = ev_x/ev_y, ar = ar_x/ar_y) keep the K innermost cut pairs of their ladder and move "
	                     "the outer cuts out to the physical range, the last cut at +-B (geometric spacing). "
	                     "Unset = today's ladder. Needs the named rows and K < bits_per_feature / 2.")


def resolve_input_outer_range(args) -> None:
	"""CTRL-128: --input-outer-range parses, every group it names has its rows enabled, and K leaves an outer pair."""
	spec = getattr(args, "input_outer_range", None)
	if spec is None:
		return
	try:
		rng = InputOuterRange.parse(spec)
		rng.check_bpf(int(getattr(args, "bits_per_feature", 8)))
	except ValueError as e:
		raise SystemExit(f"--input-outer-range: {e}")
	off = [OUTER_RANGE_ROW_FLAGS[g] for g, _, _ in rng.groups if not _row_flag_on(args, OUTER_RANGE_ROW_FLAGS[g])]
	if off:
		raise SystemExit(f"--input-outer-range {spec}: needs {', '.join(off)} (it re-reaches rows the run does not have).")


def _row_flag_on(args, flag: str) -> bool:
	return bool(getattr(args, flag.removeprefix("--").replace("-", "_"), False))


__all__ = ["InputOuterRange", "OUTER_RANGE_GROUPS", "OUTER_RANGE_ROW_FLAGS", "add_input_outer_range_arg",
           "resolve_input_outer_range"]
