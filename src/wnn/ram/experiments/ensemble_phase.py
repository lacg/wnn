"""EnsemblePhase: the 'ensemble' phase of an IDS flow (IDS-90 lever 2, Luiz 03/12/2026).

Eval-only, like the lambda sweep: no search, no genome of its own. The members are fixed by rule
at ingestion (EnsembleMemberLoader) and trained ONCE; EVERY non-empty subset of them (sizes
m = 1..n) is combined and decoded in Rust (EnsembleScorer) and reported like a single model:
ONE test_summaries row per subset, test_point 'final', every decode mode in threshold_metadata
(margin_val_cal calibrated on that subset's VAL), its VAL partition under 'val_partition'
(tuning only) and the marker under threshold_metadata['ensemble'] (subset members, size m,
combine, cells).

Rows can never be mistaken for a single model's: genome_type is 'ens_m<m>_<flow>-<flow>...'
(never 'best_*'; the dashboard maps the 'ens_' prefix to its Ensemble type), genome_hash is
'ens-' + 12 hex of the subset's member hashes, no cache scope (never served from the test
cache). The row's footprint is the SUM over the subset's members: its size cost.
"""

from __future__ import annotations

import hashlib
import time
from typing import Callable, Optional

from wnn.ram.experiments.ensemble_member_loader import EnsembleMember
from wnn.ram.experiments.ensemble_scorer import EnsembleScorer
from wnn.ram.experiments.ensemble_settings import EnsembleSettings
from wnn.ram.footprint import Footprint
from wnn.io import research_yaml as ry

ENSEMBLE_HASH_PREFIX = "ens-"
ENSEMBLE_GENOME_TYPE_PREFIX = "ens_m"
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
		head = None
		for subset, decoded in self._scorer.run(self._members, self._s.combine):
			chosen = [self._members[i] for i in subset]
			marker = self.marker(chosen)
			self._log_subset(decoded, marker)
			self._store_row(decoded, marker, experiment_id, flow_id)
			head = decoded["modes"][HEADLINE_MODE]   # the last subset = all members
		self._complete(head, experiment_id)
		return self._result(name, head, time.time() - t0)

	@staticmethod
	def genome_type(chosen: list[EnsembleMember]) -> str:
		return f"{ENSEMBLE_GENOME_TYPE_PREFIX}{len(chosen)}_" + "-".join(str(m.flow_id) for m in chosen)

	def genome_hash(self, chosen: list[EnsembleMember]) -> str:
		key = f"{self._s.combine}|" + ",".join(f"{m.flow_id}:{m.genome_hash}" for m in chosen)
		return ENSEMBLE_HASH_PREFIX + hashlib.sha256(key.encode()).hexdigest()[:12]

	@staticmethod
	def footprint(chosen: list[EnsembleMember]) -> Optional[Footprint]:
		prints = [Footprint.from_payload(m.footprint) for m in chosen]
		if any(p is None for p in prints):
			return None
		return Footprint(*(sum(getattr(p, f) for p in prints) for f in Footprint.__dataclass_fields__))

	def marker(self, chosen: list[EnsembleMember]) -> dict:
		fp = self.footprint(chosen)
		return dict(self._s.provenance(), size_m=len(chosen), subset_flows=[m.flow_id for m in chosen],
			members=[m.provenance() for m in chosen], genome_type=self.genome_type(chosen),
			genome_hash=self.genome_hash(chosen), total_footprint=fp.to_payload() if fp is not None else None)

	def _log_subset(self, decoded: dict, marker: dict) -> None:
		test, val = decoded["modes"]["margin_val_cal"], decoded["val_partition"].get("margin_val_cal", {})
		cells = (marker["total_footprint"] or {}).get("logical_cells")
		self._log(f"[ENSEMBLE] m={marker['size_m']} {marker['subset_flows']} ({cells} cells): TEST margin_val_cal "
			f"MacroF1={test['macro_f1']:.4%} BenignFPR={test['benign_fpr']:.4%} Acc={test['acc']:.4%} | VAL (tuning) "
			f"MacroF1={val.get('macro_f1', float('nan')):.4%} BenignFPR={val.get('benign_fpr', float('nan')):.4%}")

	def _store_row(self, decoded: dict, marker: dict, experiment_id: Optional[int], flow_id: Optional[int]) -> None:
		if self._client is None or not experiment_id:
			return
		head = decoded["modes"][HEADLINE_MODE]
		metadata = dict(decoded["modes"], val_partition=decoded["val_partition"], ensemble=marker)
		fp = marker["total_footprint"]
		self._client.create_test_summary(experiment_id=experiment_id, test_point="final", genome_type=marker["genome_type"],
			genome_hash=marker["genome_hash"], ce=head["ce"], accuracy=head["acc"], flow_id=flow_id, f1_macro=head["f1"],
			fpr=head["benign_fpr"], threshold_metadata=ry.dumps(metadata), scope=None,
			footprint=Footprint.from_payload(fp))

	def _complete(self, head: dict, experiment_id: Optional[int]) -> None:
		if not experiment_id:
			return
		if self._client is not None:
			self._client.experiment_completed(experiment_id, best_ce=head["ce"], best_accuracy=head["acc"])
		if self._tracker is not None:
			summary = dict(self._s.provenance(), members=[m.provenance() for m in self._members],
				subsets=len(EnsembleScorer.subsets(len(self._members))))
			self._tracker.update_experiment_extra_metrics(experiment_id, {"ensemble": summary})
			from wnn.ram.experiments.tracker import TrackerStatus
			self._tracker.update_experiment_status(experiment_id, TrackerStatus.COMPLETED)

	def _result(self, name: str, head: dict, elapsed: float):
		"""The all-members subset as the phase result (the flow's 'final' line; no genome)."""
		from wnn.ram.experiments.experiment import ExperimentResult
		from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
		return ExperimentResult(experiment_name=name, strategy_type="ensemble", initial_fitness=None,
			final_fitness=head["ce"], final_accuracy=head["acc"], improvement_percent=0.0, iterations_run=1,
			best_genome=ClusterGenome(bits_per_neuron=[], neurons_per_cluster=[], connections=[]),
			final_population=None, final_threshold=None, elapsed_seconds=elapsed,
			test_f1=head["f1"], test_fpr=head["benign_fpr"], test_acc=head["acc"])
