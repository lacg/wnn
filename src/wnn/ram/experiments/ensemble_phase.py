"""EnsemblePhase: the 'ensemble' phase of an IDS flow (IDS-90 lever 2, Luiz 03/12/2026).

Eval-only, like the lambda sweep: no search, no genome of its own. The members are fixed by rule
at ingestion (EnsembleMemberLoader), scored and combined in Rust (EnsembleScorer), and the
combination is reported like a single model: ONE test_summaries row, test_point 'final',
genome_type 'best_f1' (the members are best_f1 winners), every decode mode in
threshold_metadata (margin_val_cal calibrated on VAL), the VAL partition under 'val_partition'
(tuning only), and the ensemble marker under threshold_metadata['ensemble'] (members, combine,
size, total cells). The row's footprint is the SUM over members: the ensemble's size cost.
Its genome_hash is 'ens-' + 12 hex of the members' hashes; no cache scope (never served from
the test cache).
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Callable, Optional

from wnn.ram.experiments.ensemble_member_loader import EnsembleMember
from wnn.ram.experiments.ensemble_scorer import EnsembleScorer
from wnn.ram.experiments.ensemble_settings import EnsembleSettings
from wnn.ram.footprint import Footprint

ENSEMBLE_HASH_PREFIX = "ens-"
HEADLINE_MODE = "argmax"   # the headline columns, as Experiment writes them for multiclass rows


class EnsemblePhase:

	def __init__(self, settings: EnsembleSettings, members: list[EnsembleMember], client, tracker,
			log: Callable[[str], None], scorer: Optional[EnsembleScorer] = None):
		self._s = settings
		self._members = members
		self._client = client
		self._tracker = tracker
		self._log = log
		self._scorer = scorer or EnsembleScorer(log)

	def run(self, name: str, experiment_id: Optional[int], flow_id: Optional[int]):
		t0 = time.time()
		decoded = self._scorer.run(self._members, self._s.combine)
		marker = self.marker()
		self._log_result(decoded, marker)
		self._store(decoded, marker, experiment_id, flow_id)
		return self._result(name, decoded["modes"][HEADLINE_MODE], time.time() - t0)

	def genome_hash(self) -> str:
		key = f"{self._s.combine}|" + ",".join(f"{m.flow_id}:{m.genome_hash}" for m in self._members)
		return ENSEMBLE_HASH_PREFIX + hashlib.sha256(key.encode()).hexdigest()[:12]

	def footprint(self) -> Optional[Footprint]:
		prints = [Footprint.from_payload(m.footprint) for m in self._members]
		if any(p is None for p in prints):
			return None
		return Footprint(*(sum(getattr(p, f) for p in prints) for f in Footprint.__dataclass_fields__))

	def marker(self) -> dict:
		fp = self.footprint()
		return dict(self._s.provenance(), members=[m.provenance() for m in self._members],
			genome_hash=self.genome_hash(), total_footprint=fp.to_payload() if fp is not None else None)

	def _log_result(self, decoded: dict, marker: dict) -> None:
		test, val = decoded["modes"]["margin_val_cal"], decoded["val_partition"].get("margin_val_cal", {})
		cells = (marker["total_footprint"] or {}).get("logical_cells")
		self._log(f"[ENSEMBLE] {len(self._members)} members ({self._s.combine}), {cells} logical cells: TEST "
			f"margin_val_cal MacroF1={test['macro_f1']:.4%} BenignFPR={test['benign_fpr']:.4%} Acc={test['acc']:.4%} "
			f"tau={test['tau']:.6f}")
		self._log(f"[ENSEMBLE] [VAL] margin_val_cal on the VAL partition (tuning, not a report number): "
			f"MacroF1={val.get('macro_f1', float('nan')):.4%} BenignFPR={val.get('benign_fpr', float('nan')):.4%}")

	def _store(self, decoded: dict, marker: dict, experiment_id: Optional[int], flow_id: Optional[int]) -> None:
		head = decoded["modes"][HEADLINE_MODE]
		metadata = dict(decoded["modes"], val_partition=decoded["val_partition"], ensemble=marker)
		if self._client is not None and experiment_id:
			self._client.create_test_summary(experiment_id=experiment_id, test_point="final", genome_type="best_f1",
				genome_hash=marker["genome_hash"], ce=head["ce"], accuracy=head["acc"], flow_id=flow_id,
				f1_macro=head["f1"], fpr=head["benign_fpr"], threshold_metadata=json.dumps(metadata), scope=None,
				footprint=self.footprint())
			self._client.experiment_completed(experiment_id, best_ce=head["ce"], best_accuracy=head["acc"])
		if self._tracker is not None and experiment_id:
			self._tracker.update_experiment_extra_metrics(experiment_id, {"ensemble": marker})
			self._tracker.update_experiment_status(experiment_id, "completed")

	def _result(self, name: str, head: dict, elapsed: float):
		from wnn.ram.experiments.experiment import ExperimentResult
		from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
		return ExperimentResult(experiment_name=name, strategy_type="ensemble", initial_fitness=None,
			final_fitness=head["ce"], final_accuracy=head["acc"], improvement_percent=0.0, iterations_run=1,
			best_genome=ClusterGenome(bits_per_neuron=[], neurons_per_cluster=[], connections=[]),
			final_population=None, final_threshold=None, elapsed_seconds=elapsed,
			test_f1=head["f1"], test_fpr=head["benign_fpr"], test_acc=head["acc"])
