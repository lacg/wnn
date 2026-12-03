"""EnsembleMemberLoader: a COMPLETED flow's reported best_f1 genome as an ensemble member.

Everything here is a READ: the dashboard's flow / experiments / test-summary GETs and the
member flow's own checkpoint file (the GraftSourceLoader pattern). The member is FIXED BY
RULE: the final best_f1 row of the flow's LAST completed phase (for a graft-only flow, the
graft winner), its genome taken from that phase's checkpoint by genome_hash.

Refused: a member that is not completed, whose params differ from the ensemble flow's outside
`seed` and ids_graft_* (another recipe, or another dataset), with no final best_f1 row, or whose
genome is not in the checkpoint. Members are retrained from their OWN params (their seed fixes
the supervised cuts and the run seed), with the ids_graft_* keys dropped (search-only).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from wnn.ram.experiments.ensemble_settings import (
	ENSEMBLE_PREFIX, MEMBER_FREE_KEYS, MEMBER_FREE_PREFIXES, EnsembleSettings)
from wnn.ram.experiments.flow_dir_name import flow_dir_name

MEMBER_GENOME_TYPE = "best_f1"


@dataclass(frozen=True)
class EnsembleMember:
	"""One loaded member (tightly coupled to EnsembleMemberLoader)."""
	flow_id: int
	seed: int
	params: dict             # the member's params minus ids_graft_* (what its test evaluator reads)
	experiment_id: int
	phase_type: str
	genome_hash: str
	genome: object
	stored_modes: dict       # the member's stored TEST threshold_metadata (decode modes)
	footprint: Optional[dict]

	def provenance(self) -> dict:
		cell = self.stored_modes.get("margin_val_cal", {})
		return {"flow": self.flow_id, "seed": self.seed, "experiment_id": self.experiment_id,
			"phase_type": self.phase_type, "genome_hash": self.genome_hash, "footprint": self.footprint,
			"test_margin_val_cal": {k: cell.get(k) for k in ("macro_f1", "benign_fpr", "acc", "tau")}}


class EnsembleMemberLoader:

	def __init__(self, client, checkpoint_base: Path, log: Callable[[str], None]):
		self._client = client
		self._base = Path(checkpoint_base)
		self._log = log

	def select(self, s: EnsembleSettings, params: dict) -> list[EnsembleMember]:
		"""All listed members loaded and checked, then the first `size` by seed."""
		members = sorted((self.load(f, params) for f in s.member_flows), key=lambda m: m.seed)
		seeds = [m.seed for m in members]
		if len(set(seeds)) != len(seeds):
			raise ValueError(f"ensemble members share a seed {seeds}: the size rule (first k by seed) is ambiguous")
		chosen = members[:s.size]
		self._log(f"[ENSEMBLE] members by seed {[(m.flow_id, m.seed) for m in members]}; "
			f"size {s.size} keeps flows {[m.flow_id for m in chosen]}")
		return chosen

	def load(self, flow_id: int, params: dict) -> EnsembleMember:
		flow = self._client.get_flow(flow_id)
		theirs = self._check_flow(flow_id, flow, params)
		exp = self._last_phase(flow_id)
		row = self._final_row(flow_id, exp["id"])
		genome = self._genome(flow["name"], exp["sequence_order"], row["genome_hash"])
		member = EnsembleMember(flow_id, int(theirs.get("seed", 42)), self._member_params(theirs), exp["id"],
			exp["phase_type"], row["genome_hash"], genome, self._modes(row), row.get("footprint"))
		self._log(f"[ENSEMBLE] member flow {flow_id} (seed {member.seed}): {exp['phase_type']} experiment "
			f"{exp['id']} final {MEMBER_GENOME_TYPE} genome {member.genome_hash}")
		return member

	@staticmethod
	def _member_params(theirs: dict) -> dict:
		return {k: v for k, v in theirs.items() if not k.startswith(MEMBER_FREE_PREFIXES)}

	@staticmethod
	def _check_flow(flow_id: int, flow: Optional[dict], params: dict) -> dict:
		if not flow or flow.get("status") != "completed":
			raise ValueError(f"ensemble member flow {flow_id}: {(flow or {}).get('status')!r}, not completed")
		theirs = (flow.get("config") or {}).get("params") or {}
		free = lambda k: k in MEMBER_FREE_KEYS or k.startswith(MEMBER_FREE_PREFIXES) or k.startswith(ENSEMBLE_PREFIX)
		diff = sorted(k for k in set(theirs) | set(params) if not free(k) and theirs.get(k) != params.get(k))
		if diff:
			raise ValueError(f"ensemble member flow {flow_id}: params differ outside seed / ids_graft_* {diff}; "
				"an ensemble pools ONE recipe over seeds")
		return theirs

	def _last_phase(self, flow_id: int) -> dict:
		exps = [e for e in self._client.list_flow_experiments(flow_id) if e.get("status") == "completed"]
		if not exps:
			raise ValueError(f"ensemble member flow {flow_id}: no completed phase")
		return max(exps, key=lambda e: e["sequence_order"])

	def _final_row(self, flow_id: int, experiment_id: int) -> dict:
		rows = [r for r in self._client.get_flow_test_summaries(flow_id) if r.get("experiment_id") == experiment_id
			and r.get("test_point") == "final" and r.get("genome_type") == MEMBER_GENOME_TYPE]
		if len(rows) != 1:
			raise ValueError(f"ensemble member flow {flow_id}: {len(rows)} final {MEMBER_GENOME_TYPE} rows for "
				f"experiment {experiment_id} (expected 1)")
		return rows[0]

	@staticmethod
	def _modes(row: dict) -> dict:
		modes = row.get("threshold_metadata")
		if not isinstance(modes, dict) or "margin_val_cal" not in modes:
			raise ValueError(f"ensemble member genome {row.get('genome_hash')}: stored row has no margin_val_cal "
				"(not a Protocol-v2 _3way multiclass decode)")
		return modes

	def _genome(self, flow_name: str, sequence_order: int, wanted: str):
		from wnn.ram.experiments.flow import read_experiment_checkpoint
		from wnn.ram.genome_hash import genome_hash
		path = self._checkpoint_path(flow_name, sequence_order)
		result = read_experiment_checkpoint(path, "ensemble member")
		for g in [result.best_genome, *(result.final_population or [])]:
			if genome_hash(g) == wanted:
				return g
		raise ValueError(f"ensemble member: genome {wanted} not in checkpoint {path}")

	def _checkpoint_path(self, flow_name: str, sequence_order: int) -> Path:
		exp_dir = self._base / flow_dir_name(flow_name) / f"exp_{int(sequence_order):02d}"
		files = sorted(exp_dir.glob("*.json.gz"))
		if not files:
			raise ValueError(f"ensemble member: no checkpoint in {exp_dir}")
		return files[0]
