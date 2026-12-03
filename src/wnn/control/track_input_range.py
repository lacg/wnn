"""TrackInputRange — CTRL-107 lever 1 (--track-input-range): the tracking rows' ladder spans
their PHYSICAL range (docs/ctrl107_t35_track_input_range_prereg.md, 03/12/2026).

WHY (docs/ctrl107_t35_investigation.md, cause 1): the tracking rows take the quantile ladder
fitted on the training mix, which is mostly hold and slow figures. On TR s1 the ar rows saturate
at about +-0.9 m/s^2 and the ev rows at +-0.13 m/s. The T = 3.5 s figure demands up to 6.4 m/s^2,
and 86 % of its ar samples fall past the outer cut, so the student reads 1 m/s^2 and 6 m/s^2 of
demanded acceleration as the same address and cannot scale its tilt with the demand.

THE LADDER (fixed, seed-independent, like the block-10 dense ladders): for a row group with
inner resolution c and physical bound B, the h = bpf // 2 cut magnitudes are LOG-UNIFORM,
	m_k = c * r^k,  k = 0 .. h-1,  r = (B / c)^(1 / h),
mirrored to +-m_k. Every bin spans the same factor r (equal RELATIVE resolution: the tilt a demand
calls for is proportional to it, so a 10 % error costs the same at 0.3 and at 3 m/s^2). The
outermost bin [m_{h-1}, B] has the same log-width as the others, so B is where the ladder's
resolution runs out, not a wasted cut nothing ever crosses. An odd bpf adds one cut at 0; an even
one spends none (the dead band is +-c). Only ev_x / ev_y and ar_x / ar_y move: every other
feature's thresholds are byte-identical, and with the flag off nothing moves at all.

SPEC: 'ar=C:B,ev=C:B' (either group alone is allowed), e.g. 'ar=0.1:7,ev=0.01:2'.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The row groups the flag may re-ladder (feature_layout.TRACK_REFERENCE_FEATURES, by group).
TRACK_RANGE_GROUPS: dict[str, tuple[str, ...]] = {"ar": ("ar_x", "ar_y"), "ev": ("ev_x", "ev_y")}
# The CLI flag each group's rows need (phased_ga / tracking.add_track_args).
TRACK_RANGE_ROW_FLAGS: dict[str, str] = {"ar": "--obs-acc-ref-xy", "ev": "--obs-vel-err-xy"}


@dataclass(frozen=True)
class TrackInputRange:
	"""Per group (name, inner resolution c, physical bound B), in the spec's order."""
	groups: tuple[tuple[str, float, float], ...]

	def __post_init__(self):
		if not self.groups:
			raise ValueError("track input range: no row group given (e.g. 'ar=0.1:7,ev=0.01:2')")
		names = [g for g, _, _ in self.groups]
		if len(set(names)) != len(names):
			raise ValueError(f"track input range: a row group is given twice ({names})")
		for name, inner, bound in self.groups:
			self._check_group(name, inner, bound)

	@staticmethod
	def _check_group(name: str, inner: float, bound: float) -> None:
		if name not in TRACK_RANGE_GROUPS:
			raise ValueError(f"track input range: unknown row group {name!r} — one of {sorted(TRACK_RANGE_GROUPS)}")
		if not (np.isfinite(inner) and np.isfinite(bound)) or not 0.0 < float(inner) < float(bound):
			raise ValueError(f"track input range {name}: need 0 < inner < bound (got {inner:g}:{bound:g})")

	@classmethod
	def parse(cls, spec: str) -> "TrackInputRange":
		"""'ar=0.1:7,ev=0.01:2' -> TrackInputRange((('ar', 0.1, 7.0), ('ev', 0.01, 2.0)))."""
		groups = []
		for part in str(spec).split(","):
			name, eq, rest = part.strip().partition("=")
			inner, colon, bound = rest.partition(":")
			if not eq or not colon:
				raise ValueError(f"track input range: bad group {part!r} — expected NAME=INNER:BOUND")
			try:
				groups.append((name.strip(), float(inner), float(bound)))
			except ValueError:
				raise ValueError(f"track input range: bad number in {part!r}") from None
		return cls(groups=tuple(groups))

	def group_of(self, feature: str) -> "tuple[float, float] | None":
		"""(inner, bound) of the group feature `feature` belongs to, or None (the row is untouched)."""
		for name, inner, bound in self.groups:
			if feature in TRACK_RANGE_GROUPS[name]:
				return float(inner), float(bound)
		return None

	def features(self) -> tuple[str, ...]:
		"""Every feature name the flag re-ladders."""
		return tuple(f for name, _, _ in self.groups for f in TRACK_RANGE_GROUPS[name])

	@staticmethod
	def cuts(inner: float, bound: float, bpf: int) -> np.ndarray:
		"""The bpf thresholds of one row: +-c * r^k (k < bpf // 2), r = (B / c)^(1 / (bpf // 2)),
		ascending, plus one 0 on an odd ladder."""
		h = int(bpf) // 2
		if h < 1:
			raise ValueError(f"track input range: bits_per_feature {bpf} leaves no cut pair")
		r = (float(bound) / float(inner)) ** (1.0 / h)
		mags = float(inner) * r ** np.arange(h)
		mid = [0.0] if int(bpf) % 2 else []
		return np.concatenate([-mags[::-1], mid, mags])

	def check_layout(self, names) -> None:
		"""Refuse a spec naming a group whose rows the layout lacks (a silent no-op otherwise)."""
		have = set(names)
		for name, _, _ in self.groups:
			missing = [f for f in TRACK_RANGE_GROUPS[name] if f not in have]
			if missing:
				raise ValueError(f"track input range {name}: the layout has no {missing} rows "
				                 f"({TRACK_RANGE_ROW_FLAGS[name]})")

	def token(self) -> str:
		"""Provenance (the calibration token's track: value): 'ar=0.1:7+ev=0.01:2'."""
		return "+".join(f"{name}={float(inner):g}:{float(bound):g}" for name, inner, bound in self.groups)


__all__ = ["TrackInputRange", "TRACK_RANGE_GROUPS", "TRACK_RANGE_ROW_FLAGS"]
