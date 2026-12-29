"""FlowGenomeSource: a flow's genome, params and RECORDED test row, read-only.

The row lives in `test_summaries` (renamed from validation_summaries, column
validation_point -> test_point, in acc14738 on 12/11/2026).

Read from the dashboard DB through a read-only URI (the exporter never writes the
DB). Its columns hold YAML (WNN-12); older JSON text reads the same. The recorded `threshold_metadata` is what the fidelity gate must reproduce.
Phase matching is by `experiments.phase_type` (works for PUB50 "Grid Search
(neurons x bits)" and single-genome flows alike); default prefers ga_neurons.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from wnn.io import research_yaml as ry

PHASES = ("ga_neurons", "grid_search")

_QUERY = """
	SELECT vs.genome_hash, e.name, g.tiers_json, g.connections_json, vs.threshold_metadata, vs.worker_abi
	FROM test_summaries vs
	JOIN experiments e ON vs.experiment_id = e.id AND e.phase_type = ?
	JOIN genomes g ON g.experiment_id = e.id AND g.config_hash = vs.genome_hash
	WHERE e.flow_id = ? AND vs.test_point = ? AND vs.genome_type = ?
	ORDER BY vs.id DESC LIMIT 1
"""


@dataclass(frozen=True)
class FlowGenomeSource:
	flow_id: int
	params: dict
	genome_hash: str
	phase_name: str
	bits_per_neuron: list[int]
	neurons_per_cluster: list[int]
	connections: list[int]
	threshold_metadata: dict
	# The worker ABI that recorded the row (NULL on rows before the scoped
	# validation cache, 10/10/2026). FlowLayerTrainer refuses a rate < 1 row
	# older than the IDS-50 sampling mask (ABI 25): not reproducible by design.
	worker_abi: int | None = None

	@classmethod
	def read(cls, db_path: str, flow_id: int, genome_type: str, phase: str | None, point: str = "final") -> FlowGenomeSource:
		con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
		try:
			params = cls._params(con, flow_id)
			row = cls._row(con, flow_id, genome_type, phase, point)
		finally:
			con.close()
		genome_hash, phase_name, tiers_json, connections_json, metadata_json, worker_abi = row
		tiers = ry.loads(tiers_json)
		return cls(
			flow_id=flow_id, params=params, genome_hash=genome_hash, phase_name=phase_name,
			bits_per_neuron=list(tiers["bits_per_neuron"]), neurons_per_cluster=list(tiers["neurons_per_cluster"]),
			connections=cls._connections(connections_json), threshold_metadata=ry.loads(metadata_json or "{}"),
			worker_abi=worker_abi,
		)

	@staticmethod
	def _params(con, flow_id: int) -> dict:
		row = con.execute("SELECT config_json FROM flows WHERE id = ?", (flow_id,)).fetchone()
		if row is None:
			raise ValueError(f"Flow {flow_id} not found")
		return ry.loads(row[0])["params"]

	@staticmethod
	def _row(con, flow_id: int, genome_type: str, phase: str | None, point: str) -> tuple:
		if phase is not None and phase not in PHASES:
			raise ValueError(f"Unknown phase: {phase}. Use one of {PHASES}.")
		for phase_type in [phase] if phase else PHASES:
			row = con.execute(_QUERY, (phase_type, flow_id, point, genome_type)).fetchone()
			if row:
				return row
		raise ValueError(f"No {point} {genome_type} genome for flow {flow_id} in {phase or 'any phase'}")

	@staticmethod
	def _connections(raw: str) -> list[int]:
		raw = raw.strip()
		return [int(c) for c in (ry.loads(raw) if raw.startswith(("[", "-")) else raw.split(","))]

	def genome(self):
		from wnn.ram.genome import ClusterGenome
		return ClusterGenome(bits_per_neuron=self.bits_per_neuron, neurons_per_cluster=self.neurons_per_cluster, connections=self.connections)
