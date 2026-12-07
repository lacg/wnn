"""OuterTwins — CTRL-132 (--obs-outer-twins): an OUTER-range twin of named attitude-loop rows
(docs/ctrl132_outer_twins_prereg.md, 07/12/2026).

WHY (Plane CTRL-127 diagnosis, 06/12/2026): on TRPL2H5O's own observations (satobs s1-s3) at
T = 3.5 s the attitude-loop rows still clip: gyro_x past its +-0.8 rad/s outer cut on 53-61 % of
steps (p99 4.3-4.5 rad/s), roll_err 50-66 %, roll_i 60-73 %, acc_xy 56-62 %, vz 30-40 %. Their
thermometers read sign + big/small in tracking, while in hover the same rows use every inner bin
(gyro_x: 9-25 % of hover samples in its 0.026-0.8 rad/s bin), so moving their outer cuts would
cost hover resolution, and with a fixed bits_per_feature no cut can be ADDED to a row.

THE TWIN: a second row carrying the SAME raw value (controller/tail_extra.rs, appended after the
tracking rows), whose own ladder covers only the range PAST the source's outer cut. The source
keeps every cut; the twin adds h = bpf // 2 cuts per side, log-uniform from C out to B:
	m_k = C * r^k,  k = 1 .. h,  r = (B / C)^(1 / h)          (the LAST cut exactly at +-B)
mirrored to -m_k (an odd ladder adds one cut at 0). Every m_k > C, so a twin never repeats the
source's outer cut C; inside +-m_1 the twin is constant (hover sees one code), past it it resolves
the tracking range. Values are the source's raw units (rad/s, rad, the integral's units, m/s^2,
m/s), never rescaled.

SPEC: 'GROUP=C:B[,GROUP=C:B ...]', groups gyro (gyro_x, gyro_y), att (roll_err, pitch_err),
atti (roll_i, pitch_i), acc (acc_x, acc_y), vz (vz); e.g.
'gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7'. The twin of row X is named X_o.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The row groups a twin may copy (feature_layout names), in emit order within a group.
OUTER_TWIN_GROUPS: dict[str, tuple[str, ...]] = {
	"gyro": ("gyro_x", "gyro_y"), "att": ("roll_err", "pitch_err"), "atti": ("roll_i", "pitch_i"),
	"acc": ("acc_x", "acc_y"), "vz": ("vz",),
}
TWIN_SUFFIX = "_o"


def twin_name(source: str) -> str:
	"""'gyro_x' -> 'gyro_x_o'."""
	return f"{source}{TWIN_SUFFIX}"


@dataclass(frozen=True)
class OuterTwins:
	"""Per group (name, outer cut of the source C, physical bound B), in the spec's order."""
	groups: tuple[tuple[str, float, float], ...]

	def __post_init__(self):
		if not self.groups:
			raise ValueError("outer twins: no row group given (e.g. 'gyro=0.8:4.5')")
		names = [g for g, _, _ in self.groups]
		if len(set(names)) != len(names):
			raise ValueError(f"outer twins: a row group is given twice ({names})")
		for name, inner, bound in self.groups:
			self._check_group(name, inner, bound)

	@staticmethod
	def _check_group(name: str, inner: float, bound: float) -> None:
		if name not in OUTER_TWIN_GROUPS:
			raise ValueError(f"outer twins: unknown row group {name!r} — one of {sorted(OUTER_TWIN_GROUPS)}")
		if not (np.isfinite(inner) and np.isfinite(bound)) or not 0.0 < float(inner) < float(bound):
			raise ValueError(f"outer twins {name}: need 0 < C < B (got {inner:g}:{bound:g})")

	@classmethod
	def parse(cls, spec: str) -> "OuterTwins":
		"""'gyro=0.8:4.5,vz=0.11:0.7' -> OuterTwins((('gyro', 0.8, 4.5), ('vz', 0.11, 0.7)))."""
		return cls(groups=tuple(cls._parse_group(part) for part in str(spec).split(",")))

	@staticmethod
	def _parse_group(part: str) -> tuple[str, float, float]:
		name, eq, rest = part.strip().partition("=")
		inner, colon, bound = rest.partition(":")
		if not eq or not colon:
			raise ValueError(f"outer twins: bad group {part!r} — expected NAME=C:B")
		try:
			return name.strip(), float(inner), float(bound)
		except ValueError:
			raise ValueError(f"outer twins: bad number in {part!r}") from None

	def sources(self) -> tuple[str, ...]:
		"""The source rows, in emit order (the spec's group order, then the group's own)."""
		return tuple(f for name, _, _ in self.groups for f in OUTER_TWIN_GROUPS[name])

	def group_of(self, twin: str) -> "tuple[float, float] | None":
		"""(C, B) of a twin row's group, or None (not a twin row)."""
		for name, inner, bound in self.groups:
			if twin in (twin_name(f) for f in OUTER_TWIN_GROUPS[name]):
				return float(inner), float(bound)
		return None

	@staticmethod
	def cuts(inner: float, bound: float, bpf: int) -> np.ndarray:
		"""The bpf thresholds of one twin: +-C * r^k (k = 1 .. bpf // 2), r = (B / C)^(1 / (bpf // 2)),
		ascending, plus one 0 on an odd ladder."""
		h = int(bpf) // 2
		if h < 1:
			raise ValueError(f"outer twins: bits_per_feature {bpf} leaves no cut pair")
		r = (float(bound) / float(inner)) ** (1.0 / h)
		mags = float(inner) * r ** np.arange(1, h + 1)
		mags[-1] = float(bound)
		mid = [0.0] if int(bpf) % 2 else []
		return np.concatenate([-mags[::-1], mid, mags])

	def check_layout(self, names) -> None:
		"""Refuse a source the layout lacks (a silent no-op otherwise)."""
		missing = [f for f in self.sources() if f not in set(names)]
		if missing:
			raise ValueError(f"outer twins: the layout has no {missing} rows (their obs flags are off)")

	def token(self) -> str:
		"""Provenance: 'gyro=0.8:4.5+vz=0.11:0.7'."""
		return "+".join(f"{name}={float(inner):g}:{float(bound):g}" for name, inner, bound in self.groups)


__all__ = ["OuterTwins", "OUTER_TWIN_GROUPS", "TWIN_SUFFIX", "twin_name"]
