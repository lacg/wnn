"""GraftSourceLoader: a COMPLETED flow's GA winners as the graft's sources (IDS-86).

`ids_graft_source_flow` grafts a finished flow (e.g. E 7591-7593) without re-flying it and
without touching its rows. Everything here is a READ: the dashboard's flow / experiments /
test-summary GETs and the source flow's own GA checkpoint file. The new flow holds only the
graft phase; its test rows pair with the source's GA 'final' rows by genome_hash (checked in
Experiment._check_graft_pairing against `paired_hashes`).

Refused: a source flow that is not completed, whose params differ from this flow's outside
`ids_graft_*` (the retrain would not be the source's genome under the source's settings), with
no completed GA phase, or with no GA checkpoint on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from wnn.ram.experiments.flow_dir_name import flow_dir_name
from wnn.ram.experiments.graft_settings import GRAFT_PREFIX


@dataclass(frozen=True)
class GraftSource:
	"""The loaded source (tightly coupled to GraftSourceLoader)."""
	flow_id: int
	experiment_id: int
	checkpoint_path: str
	worker_abi: Optional[int]
	best_genome: object
	population: list
	metrics: list
	threshold: Optional[float]
	paired_hashes: dict


class GraftSourceLoader:

	def __init__(self, client, checkpoint_base: Path, log: Callable[[str], None]):
		self._client = client
		self._base = Path(checkpoint_base)
		self._log = log

	def load(self, source_flow: int, params: dict) -> GraftSource:
		flow = self._client.get_flow(source_flow)
		self._check_flow(source_flow, flow, params)
		ga = self._ga_experiment(source_flow)
		path = self._checkpoint_path(flow["name"], ga["sequence_order"])
		result, abi = self._read(path)
		paired = self._paired_hashes(source_flow, ga["id"])
		self._log(f"[GRAFT] source flow {source_flow} '{flow['name']}': GA experiment {ga['id']} "
			f"({len(result.final_population)} genomes, worker ABI {abi if abi is not None else 'unstamped'}), "
			f"paired GA test rows {paired}")
		return GraftSource(source_flow, ga["id"], str(path), abi, result.best_genome, result.final_population,
			result.population_metrics, result.final_threshold, paired)

	@staticmethod
	def _check_flow(source_flow: int, flow: dict, params: dict) -> None:
		if flow.get("status") != "completed":
			raise ValueError(f"ids_graft_source_flow={source_flow}: the flow is {flow.get('status')!r}, not completed")
		theirs = (flow.get("config") or {}).get("params") or {}
		keys = {k for k in set(theirs) | set(params) if not k.startswith(GRAFT_PREFIX)}
		diff = sorted(k for k in keys if theirs.get(k) != params.get(k))
		if diff:
			raise ValueError(f"ids_graft_source_flow={source_flow}: params differ outside ids_graft_* {diff}; "
				"copy the source flow's params verbatim")

	def _ga_experiment(self, source_flow: int) -> dict:
		exps = [e for e in self._client.list_flow_experiments(source_flow)
			if str(e.get("phase_type", "")).startswith("ga_") and e.get("status") == "completed"]
		if not exps:
			raise ValueError(f"ids_graft_source_flow={source_flow}: no completed GA phase")
		return max(exps, key=lambda e: e["sequence_order"])

	def _checkpoint_path(self, flow_name: str, sequence_order: int) -> Path:
		exp_dir = self._base / flow_dir_name(flow_name) / f"exp_{int(sequence_order):02d}"
		files = sorted(exp_dir.glob("*.json.gz"))
		if not files:
			raise ValueError(f"graft source: no GA checkpoint in {exp_dir}")
		return files[0]

	@staticmethod
	def _read(path: Path) -> tuple:
		import gzip
		import json
		from wnn.ram.experiments.flow import read_experiment_checkpoint
		from wnn.ram.strategies.phased.worker_abi_guard import WORKER_ABI_KEY
		result = read_experiment_checkpoint(path, "GA (graft source)")
		if not result.final_population or not result.population_metrics:
			raise ValueError(f"graft source checkpoint {path} has no final population with metrics")
		with gzip.open(path, "rt", encoding="utf-8") as f:
			abi = json.load(f).get("_metadata", {}).get(WORKER_ABI_KEY)
		return result, abi

	def _paired_hashes(self, source_flow: int, experiment_id: int) -> dict:
		rows = [r for r in self._client.get_flow_test_summaries(source_flow)
			if r.get("experiment_id") == experiment_id and r.get("test_point") == "final"]
		if not rows:
			raise ValueError(f"graft source flow {source_flow}: no GA 'final' test rows to pair with")
		return {r["genome_type"]: r["genome_hash"] for r in rows}
