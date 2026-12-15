"""MidTwins — CTRL-157 / CTRL-158 (--obs-mid-twins): a MID-range twin of named rows whose ladder fills the one coarse
bin between two of the source's cuts (docs/ctrl157_mid_twins_prereg.md, docs/ctrl158_hold_offset_prereg.md).

WHY. With a fixed bits_per_feature no cut can be ADDED to a row, and re-valuing the fixed cuts (CTRL-149 A1, same
count) costs resolution somewhere else (NOT ADOPTED at n=5: T=3.5 lost). The CTRL-154 diagnostics name two coarse bins:
	gyro_x / gyro_y   one bin over 0.026-0.80 rad/s (--gyro-xy-ladder dense_hold): the rate feedback is a relay there;
	roll_err / pitch_err   one bin over 0.45 deg to the first quantile cut (~2.5-3 deg) (--tilt-err-ladder dense);
	e_x / e_y         on TWTMW2 the student settles at a per-seed standing offset of 15-35 mm (identical on every unit,
	                  so a student property), inside the second-ring quantile bin (~14-57 mm).
THE TWIN: a row carrying the SAME raw value as its source (controller/tail_extra.rs generic source-index copy; the
Rust side is the one the outer twins use, MAX_TWINS 16 since ABI 101), whose own FIXED ladder sits strictly INSIDE
(C, B): h = bpf // 2 magnitudes per side, log-uniform,
	m_k = C * r^k,  k = 1 .. h,  r = (B / C)^(1 / (h + 1))          (neither C nor B is repeated)
mirrored to -m_k (an odd ladder adds one cut at 0). Inside +-m_1 the twin is constant (one code), past +-m_h it is
constant again; in between it resolves the gap the source reads as one bin. The source keeps every cut. Values are the
source's raw units (rad/s, rad, m), never rescaled.

SPEC: 'GROUP=C:B[,GROUP=C:B ...]', groups gyro (gyro_x, gyro_y), att (roll_err, pitch_err), pos (e_x, e_y);
e.g. 'gyro=0.026:0.8,att=0.00785:0.0436' (att in RADIANS: 0.45 deg : 2.5 deg). The twin of row X is named X_m.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The row groups a mid twin may copy (feature_layout names), in emit order within a group.
MID_TWIN_GROUPS: dict[str, tuple[str, ...]] = {
	"gyro": ("gyro_x", "gyro_y"), "att": ("roll_err", "pitch_err"), "pos": ("e_x", "e_y"),
}
MID_SUFFIX = "_m"


def mid_name(source: str) -> str:
	"""'gyro_x' -> 'gyro_x_m'."""
	return f"{source}{MID_SUFFIX}"


@dataclass(frozen=True)
class MidTwins:
	"""Per group (name, lower bound C, upper bound B), in the spec's order."""
	groups: tuple[tuple[str, float, float], ...]

	def __post_init__(self):
		if not self.groups:
			raise ValueError("mid twins: no row group given (e.g. 'gyro=0.026:0.8')")
		names = [g for g, _, _ in self.groups]
		if len(set(names)) != len(names):
			raise ValueError(f"mid twins: a row group is given twice ({names})")
		for name, lo, hi in self.groups:
			self._check_group(name, lo, hi)

	@staticmethod
	def _check_group(name: str, lo: float, hi: float) -> None:
		if name not in MID_TWIN_GROUPS:
			raise ValueError(f"mid twins: unknown row group {name!r} — one of {sorted(MID_TWIN_GROUPS)}")
		if not (np.isfinite(lo) and np.isfinite(hi)) or not 0.0 < float(lo) < float(hi):
			raise ValueError(f"mid twins {name}: need 0 < C < B (got {lo:g}:{hi:g})")

	@classmethod
	def parse(cls, spec: str) -> "MidTwins":
		"""'gyro=0.026:0.8,pos=0.008:0.06' -> MidTwins((('gyro', 0.026, 0.8), ('pos', 0.008, 0.06)))."""
		return cls(groups=tuple(cls._parse_group(part) for part in str(spec).split(",")))

	@staticmethod
	def _parse_group(part: str) -> tuple[str, float, float]:
		name, eq, rest = part.strip().partition("=")
		lo, colon, hi = rest.partition(":")
		if not eq or not colon:
			raise ValueError(f"mid twins: bad group {part!r} — expected NAME=C:B")
		try:
			return name.strip(), float(lo), float(hi)
		except ValueError:
			raise ValueError(f"mid twins: bad number in {part!r}") from None

	def sources(self) -> tuple[str, ...]:
		"""The source rows, in emit order (the spec's group order, then the group's own)."""
		return tuple(f for name, _, _ in self.groups for f in MID_TWIN_GROUPS[name])

	def names(self) -> tuple[str, ...]:
		"""The twin rows, in emit order."""
		return tuple(mid_name(f) for f in self.sources())

	def group_of(self, twin: str) -> "tuple[float, float] | None":
		"""(C, B) of a mid-twin row's group, or None (not a mid-twin row)."""
		for name, lo, hi in self.groups:
			if twin in (mid_name(f) for f in MID_TWIN_GROUPS[name]):
				return float(lo), float(hi)
		return None

	@staticmethod
	def cuts(lo: float, hi: float, bpf: int) -> np.ndarray:
		"""The bpf thresholds of one mid twin: +-C * r^k (k = 1 .. h), r = (B / C)^(1 / (h + 1)), h = bpf // 2,
		ascending, plus one 0 on an odd ladder."""
		h = int(bpf) // 2
		if h < 1:
			raise ValueError(f"mid twins: bits_per_feature {bpf} leaves no cut pair")
		r = (float(hi) / float(lo)) ** (1.0 / (h + 1))
		mags = float(lo) * r ** np.arange(1, h + 1)
		mid = [0.0] if int(bpf) % 2 else []
		return np.concatenate([-mags[::-1], mid, mags])

	def token(self) -> str:
		"""Provenance: 'gyro=0.026:0.8+att=0.00785:0.0436'."""
		return "+".join(f"{name}={float(lo):g}:{float(hi):g}" for name, lo, hi in self.groups)


__all__ = ["MidTwins", "MID_TWIN_GROUPS", "MID_SUFFIX", "mid_name"]
