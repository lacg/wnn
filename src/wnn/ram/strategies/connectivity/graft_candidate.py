"""GraftCandidate: one point of the IDS focused graft's (W, q) search (IDS-86, design §3.2).

One (W_s, q_s) per stratum, in map order. q_s = 0 switches stratum s off and its W is then
canonicalised to 0, so the q = 0 column collapses across widths. The baseline (every q = 0)
is the ungrafted source.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class GraftCandidate:
	widths: tuple[int, ...]
	qs: tuple[int, ...]

	@classmethod
	def of(cls, widths, qs) -> "GraftCandidate":
		"""Canonical form: an inactive stratum's width is 0."""
		qs = tuple(int(q) for q in qs)
		return cls(tuple(int(w) if q > 0 else 0 for w, q in zip(widths, qs)), qs)

	@classmethod
	def baseline(cls, num_strata: int) -> "GraftCandidate":
		return cls((0,) * num_strata, (0,) * num_strata)

	@property
	def is_baseline(self) -> bool:
		return not any(self.qs)

	@property
	def total_q(self) -> int:
		return sum(self.qs)

	def tie_key(self) -> tuple:
		"""Parsimony order: baseline first; then the largest active W ascending; then Σq
		ascending; then per-stratum (W_s, q_s) in map order."""
		active_w = max((w for w, q in zip(self.widths, self.qs) if q > 0), default=0)
		return (not self.is_baseline, active_w, self.total_q, tuple(zip(self.widths, self.qs)))

	def label(self, names: tuple[str, ...]) -> str:
		"""`S112q32 T80q32`, or `base`."""
		if self.is_baseline:
			return "base"
		return " ".join(f"{n}{w}q{q}" for n, w, q in zip(names, self.widths, self.qs) if q > 0)

	def to_dict(self) -> dict:
		return {"widths": list(self.widths), "qs": list(self.qs)}

	@staticmethod
	def grid(widths: tuple[tuple[int, ...], ...], qs: tuple[tuple[int, ...], ...]) -> list["GraftCandidate"]:
		"""Every distinct candidate of the per-stratum product, baseline included, in tie order."""
		per_stratum = [[(w, q) for w in ws for q in qq] for ws, qq in zip(widths, qs)]
		cands = {GraftCandidate.of(*zip(*combo)) for combo in product(*per_stratum)}
		cands.add(GraftCandidate.baseline(len(widths)))
		return sorted(cands, key=GraftCandidate.tie_key)
