"""EnsembleSettings: the IDS fixed-rule ensemble params resolved once (IDS-90 lever 2).

An "ensemble" flow holds ONE phase, "ensemble". Its members are FIXED BY RULE, never chosen on
VAL (Luiz 22/11: VAL is threshold calibration only): the final best_f1 genome of the LAST
completed phase of each flow in `ensemble_member_flows` (the graft winner of a graft-only flow).
Each member is trained ONCE; then EVERY non-empty subset of the members is scored (Luiz 03/12:
"try all the sizes"): sizes m = 1..n, 2^n - 1 subsets (31 for 5 members), each reported like a
single model. No subset is ever chosen by the phase.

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
MAX_MEMBERS = 8   # 255 subsets: one TEST row each
# The member flows' params may differ from this flow's only in these (IDS seed cohort):
# `seed` (the member's run), ids_graft_* (they choose WHICH genome the graft reported; the
# test evaluation of a fixed genome ignores them — test_cache_key.py EXCLUDED list).
MEMBER_FREE_PREFIXES = ("ids_graft_",)
MEMBER_FREE_KEYS = ("seed",)


@dataclass(frozen=True)
class EnsembleSettings:
	member_flows: tuple[int, ...]
	combine: str

	@classmethod
	def from_params(cls, params: dict) -> Optional["EnsembleSettings"]:
		flows = params.get("ensemble_member_flows")
		if flows is None:
			cls._refuse_keys_without_members(params)
			return None
		members = cls._member_flows(flows)
		return cls(members, cls._combine(params))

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
		if len(flows) > MAX_MEMBERS:
			raise ValueError(f"ensemble_member_flows: {len(flows)} members > {MAX_MEMBERS} (2^n - 1 subsets are scored)")
		return tuple(int(f) for f in flows)

	@staticmethod
	def _combine(params: dict) -> str:
		combine = params.get("ensemble_combine", "mean_score")
		if combine not in COMBINES:
			raise ValueError(f"ensemble_combine={combine!r}: expected one of {COMBINES}")
		return combine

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
		return {"member_flows": list(self.member_flows), "combine": self.combine,
			"rule": "final best_f1 of each member flow's last completed phase; every non-empty subset scored"}
