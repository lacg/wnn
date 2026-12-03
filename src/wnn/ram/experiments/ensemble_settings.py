"""EnsembleSettings: the IDS fixed-rule ensemble params resolved once (IDS-90 lever 2).

An "ensemble" flow holds ONE phase, "ensemble". Its members are FIXED BY RULE, never chosen on
VAL (Luiz 22/11: VAL is threshold calibration only): the final best_f1 genome of the LAST
completed phase of each flow in `ensemble_member_flows` (the graft winner of a graft-only flow).
`ensemble_size` k keeps the first k members ordered by their flow `seed` (ascending), so a
size sweep k = 2, 3, 5 over one list is nested and decided before any score is seen.

`ensemble_combine`:
  mean_score — mean of the members' per-row K-vector scores, then the SAME Rust decode
               (multiclass_modes_from_scores) a single model gets: every threshold mode,
               margin_val_cal's tau swept on the ensemble's VAL margins, applied to TEST.

`from_params` returns None without `ensemble_member_flows`; every other `ensemble_*` key is
then refused. `check_phase` holds the ingestion refusals that need the phase list.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

ENSEMBLE_PREFIX = "ensemble_"
ENSEMBLE_PHASE = "ensemble"
COMBINES = ("mean_score",)
# The member flows' params may differ from this flow's only in these (IDS seed cohort):
# `seed` (the member's run), ids_graft_* (they choose WHICH genome the graft reported; the
# test evaluation of a fixed genome ignores them — test_cache_key.py EXCLUDED list).
MEMBER_FREE_PREFIXES = ("ids_graft_",)
MEMBER_FREE_KEYS = ("seed",)


@dataclass(frozen=True)
class EnsembleSettings:
	member_flows: tuple[int, ...]
	combine: str
	size: int

	@classmethod
	def from_params(cls, params: dict) -> Optional["EnsembleSettings"]:
		flows = params.get("ensemble_member_flows")
		if flows is None:
			cls._refuse_keys_without_members(params)
			return None
		members = cls._member_flows(flows)
		return cls(members, cls._combine(params), cls._size(params, len(members)))

	@staticmethod
	def _refuse_keys_without_members(params: dict) -> None:
		stray = sorted(k for k in params if k.startswith(ENSEMBLE_PREFIX))
		if stray:
			raise ValueError(f"{stray} need ensemble_member_flows (a list of completed flow ids)")

	@staticmethod
	def _member_flows(flows) -> tuple[int, ...]:
		if not isinstance(flows, (list, tuple)) or not flows or any(isinstance(f, bool) or not isinstance(f, int) for f in flows):
			raise ValueError(f"ensemble_member_flows={flows!r}: expected a non-empty list of flow ids (ints)")
		if len(set(flows)) != len(flows):
			raise ValueError(f"ensemble_member_flows={flows!r}: duplicate flow ids")
		return tuple(int(f) for f in flows)

	@staticmethod
	def _combine(params: dict) -> str:
		combine = params.get("ensemble_combine", "mean_score")
		if combine not in COMBINES:
			raise ValueError(f"ensemble_combine={combine!r}: expected one of {COMBINES}")
		return combine

	@staticmethod
	def _size(params: dict, n: int) -> int:
		size = params.get("ensemble_size", n)
		if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= n:
			raise ValueError(f"ensemble_size={size!r}: expected an int in [1, {n}] (the member list has {n} flows)")
		return size

	@classmethod
	def check_phase(cls, params: dict, phase_types: list) -> Optional["EnsembleSettings"]:
		"""Ingestion refusals: an 'ensemble' phase iff ensemble_member_flows, and then it is the
		flow's ONLY phase, flat in-memory classification, with no ids_graft_* key of its own."""
		s = cls.from_params(params)
		has_phase = ENSEMBLE_PHASE in phase_types
		if s is None:
			if has_phase:
				raise ValueError("an 'ensemble' phase needs ensemble_member_flows (a list of completed flow ids)")
			return None
		if list(phase_types) != [ENSEMBLE_PHASE]:
			raise ValueError(f"ensemble_member_flows: the flow holds ONLY the 'ensemble' phase (phases: {list(phase_types)})")
		cls._check_flow_params(params)
		return s

	@staticmethod
	def _check_flow_params(params: dict) -> None:
		graft = sorted(k for k in params if k.startswith(MEMBER_FREE_PREFIXES))
		if graft:
			raise ValueError(f"an ensemble flow carries no {graft}: copy a member's params WITHOUT its ids_graft_* keys")
		if params.get("ids_classification", "binary") == "hierarchical":
			raise ValueError("ensemble: flat classification only (ids_classification='hierarchical' refused)")
		if params.get("ids_streaming", False):
			raise ValueError("ensemble: in-memory datasets only (ids_streaming refused; no streaming score export)")

	def provenance(self) -> dict:
		return {"member_flows": list(self.member_flows), "combine": self.combine, "size": self.size,
			"rule": "final best_f1 of each member flow's last completed phase; first `size` by seed"}
