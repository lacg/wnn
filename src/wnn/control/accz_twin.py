"""AccZTwin — CTRL-144 arm A (--obs-accz-twin LO_B:LO_C:HI_C:HI_B): a g-CENTRED outer twin of acc_z
(docs/ctrl144_tbank_ranges_spec.md §1a, docs/ctrl144_tbank_ranges_prereg.md, 09/12/2026).

WHY (docs/wnn11_crash_onset_decomposition.md): the T=3.5 failures are a per-episode thrust surplus the
anchor cannot carry (climbs +0.27..+0.56 of hover, sinks about -0.25). acc_z is the BODY-z specific force,
= f/m exactly up to IMU noise (rotor drag is BODY-xy only), so at launch acc_z - g reads the surplus. But
its fitted quantile ladder tops out at 10.70-10.77 m/s^2: +10 % and +60 % share one address, and 69-91 %
of the climb onset windows sit past the top cut.

THE TWIN: row acc_z_o carries the SAME raw value as acc_z (m/s^2, never rescaled; the Rust tail block's
generic source-index copy, controller/tail_extra.rs — no ABI change). The source keeps its 10 fitted cuts.
The twin's ladder is FIXED (never fitted: the onset tail is about 1 % of the calibration samples), centred
on the plant's g and asymmetric because the plant is (climb surplus to +56 %, sink deficit to -35 %). In
the deviation d = acc_z - g, h = bpf // 2 cuts per side, log-uniform in |d| from the inner bound C out to
the physical bound B (the LAST cut exactly at B):
	up:   g + C_up * r_up^k,   r_up = (B_up / C_up)^(1 / h),   k = 1 .. h
	down: g - C_dn * r_dn^k,   r_dn = (B_dn / C_dn)^(1 / h)
plus one cut AT g on an odd ladder. Inside (g - C_dn*r_dn, g + C_up*r_up) the twin is constant, so hover
sees one code. The first cut each side must lie PAST the source's fitted outer cut (check_source), so the
twin never repeats a source cut.

SPEC (absolute m/s^2): 'LO_B:LO_C:HI_C:HI_B', LO_B < LO_C < g < HI_C < HI_B; recommended
'6.91:9.56:10.81:14.71' (g*(1-0.30), g-0.25, g+1.00, g*(1+0.50)) -> up 11.18/11.70/12.40/13.37/14.71,
down 9.40/9.14/8.72/8.03/6.91 at bpf 10.

NOT zero-referenced (feature_layout.ZERO_REFERENCED): its operating point is g, like its source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .outer_twins import twin_name

ACCZ_SOURCE = "acc_z"
ACCZ_TWIN = twin_name(ACCZ_SOURCE)   # "acc_z_o"
# The ladder's centre: the plant's gravity (airframe.py, every airframe; controller.rs default). A
# physical constant of the ladder, not a fitted value.
ACCZ_TWIN_CENTRE = 9.81


@dataclass(frozen=True)
class AccZTwin:
	"""The four absolute bounds (m/s^2) of the g-centred acc_z twin ladder."""
	lo_b: float
	lo_c: float
	hi_c: float
	hi_b: float

	def __post_init__(self):
		vals = (self.lo_b, self.lo_c, self.hi_c, self.hi_b)
		if not all(np.isfinite(v) for v in vals):
			raise ValueError(f"acc_z twin: non-finite bound in {self.token()}")
		if not (0.0 < self.lo_b < self.lo_c < ACCZ_TWIN_CENTRE < self.hi_c < self.hi_b):
			raise ValueError(f"acc_z twin: need 0 < LO_B < LO_C < g={ACCZ_TWIN_CENTRE:g} < HI_C < HI_B "
			                 f"(got {self.token()})")

	@classmethod
	def parse(cls, spec: str) -> "AccZTwin":
		"""'6.91:9.56:10.81:14.71' -> AccZTwin(6.91, 9.56, 10.81, 14.71)."""
		parts = str(spec).split(":")
		if len(parts) != 4:
			raise ValueError(f"acc_z twin: bad spec {spec!r} — expected LO_B:LO_C:HI_C:HI_B (m/s^2)")
		try:
			lo_b, lo_c, hi_c, hi_b = (float(p) for p in parts)
		except ValueError:
			raise ValueError(f"acc_z twin: bad number in {spec!r}") from None
		return cls(lo_b, lo_c, hi_c, hi_b)

	def cuts(self, bpf: int) -> np.ndarray:
		"""The bpf ascending thresholds (module docstring); the outermost cuts are exactly LO_B / HI_B."""
		h = int(bpf) // 2
		if h < 1:
			raise ValueError(f"acc_z twin: bits_per_feature {bpf} leaves no cut pair")
		g = ACCZ_TWIN_CENTRE
		up = self._side(self.hi_c - g, self.hi_b - g, h)
		dn = self._side(g - self.lo_c, g - self.lo_b, h)
		hi = g + up
		hi[-1] = float(self.hi_b)
		lo = g - dn
		lo[-1] = float(self.lo_b)
		mid = [g] if int(bpf) % 2 else []
		return np.concatenate([lo[::-1], mid, hi])

	@staticmethod
	def _side(inner: float, bound: float, h: int) -> np.ndarray:
		"""|d| of one side's h cuts: inner * r^k, k = 1 .. h, r = (bound / inner)^(1 / h)."""
		r = (float(bound) / float(inner)) ** (1.0 / h)
		return float(inner) * r ** np.arange(1, h + 1)

	def check_source(self, source_cuts, bpf: int) -> None:
		"""Refuse a ladder whose first twin cut does not lie past the source's fitted outer cut on its side
		(spec §1a: m_1 up > the fitted top cut, m_1 down < the fitted bottom cut) — the twin would repeat
		resolution the source already has, and the run's premise (the twin reads only the tail) breaks."""
		src = np.asarray(source_cuts, dtype=float)
		tw = self.cuts(bpf)
		h = int(bpf) // 2
		first_dn, first_up = float(tw[h - 1]), float(tw[-h])
		top, bot = float(src.max()), float(src.min())
		if not (first_up > top and first_dn < bot):
			raise ValueError(f"acc_z twin {self.token()}: the first twin cuts ({first_dn:.3f}, {first_up:.3f}) must lie "
			                 f"past the source's fitted outer cuts ({bot:.3f}, {top:.3f}) m/s^2 — move LO_C / HI_C out")

	def token(self) -> str:
		"""Provenance: '6.91:9.56:10.81:14.71'."""
		return ":".join(f"{float(v):g}" for v in (self.lo_b, self.lo_c, self.hi_c, self.hi_b))


__all__ = ["AccZTwin", "ACCZ_SOURCE", "ACCZ_TWIN", "ACCZ_TWIN_CENTRE"]
