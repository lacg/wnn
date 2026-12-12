"""IDS-86 flag-off bit-identity harness: a tiny grid + GA IDS flow on the graft fixtures,
digested (genome hashes, iterations, genome evaluations, test_summaries — timing fields dropped).

The SAME script runs on the pre-graft tree (origin/ids-mixed-width-fix + its ABI-32 wheel) and on
the graft branch (ABI 33) with the graft OFF; the digests must be equal. The pre-graft digest is
pinned in tests/ids86_flag_off_golden.json (test_ids_graft_flag_off.py).

	PYTHONPATH=<site>:<tree>/src:<tree> python tests/ids86_flag_off_digest.py [--out file.json]
"""

import argparse
import hashlib
import json
import os
import random
import sys

os.environ.setdefault("WNN_ORDER_INDEPENDENT_TRAIN", "1")
os.environ.setdefault("WNN_GRID_SEARCH_PARALLEL", "1")  # the parity-deterministic grid path (tracker writes in order)

DROP = ("elapsed", "time", "_ms", "duration", "scope", "footprint")
# Text fields that carry a serialized document (stored verbatim in the DB): digested as the DATA they
# hold, so the JSON -> YAML switch of their text (WNN-13) leaves the digest unchanged. ry.loads reads both.
DOC_TEXT = ("threshold_metadata", "tiers_json")
PARAMS = {"architecture_type": "ids", "ids_dataset": "unsw-nb15", "ids_classification": "binary", "seed": 20421,
	"memory_mode": "BINARY", "ids_write_rule": "vote", "ids_vote_share": 0.02, "neuron_sample_rate": 0.5,
	"ids_k_folds": 5, "ids_num_parts": 5, "fitness_weight_ce": 0.1, "fitness_weight_acc": 0.2,
	"fitness_weight_f1": 0.35, "fitness_weight_fpr": 0.35, "fitness_aggregation": "desirability"}


class Recorder:
	"""Fake dashboard client / tracker: records every call, answers the few that need a value."""

	def __init__(self, label):
		self.label, self.calls, self._n = label, [], 0

	def __getattr__(self, name):
		def call(*args, **kwargs):
			self._n += 1
			kept = {k: v for k, v in kwargs.items() if not any(d in k for d in DROP)}
			self.calls.append([name, [_plain(a) for a in args], {k: _doc(k, _plain(v)) for k, v in sorted(kept.items())}])
			return {"get_experiment_by_flow_sequence": None, "check_cached_test_summary": None,
				"create_test_summary": {}}.get(name, self._n)
		return call


def _plain(v):
	if isinstance(v, (int, float, str, bool)) or v is None:
		return v
	if isinstance(v, (list, tuple)):
		return [_plain(x) for x in v]
	if isinstance(v, dict):
		return {str(k): _doc(str(k), _plain(x)) for k, x in sorted(v.items()) if not any(d in str(k) for d in DROP)}
	if hasattr(v, "to_json"):
		return _doc("tiers_json", v.to_json())
	if hasattr(v, "value"):
		return str(v.value)
	return repr(type(v).__name__)


def _doc(key, v):
	"""A serialized-document text field -> its data (JSON or YAML text alike)."""
	if key in DOC_TEXT and isinstance(v, str) and v:
		from wnn.io import research_yaml as ry
		return _plain(ry.loads(v))
	return v


def _configs():
	from wnn.ram.experiments.experiment import ExperimentConfig, ExperimentType
	from wnn.ram.fitness import FitnessCalculatorType
	common = dict(architecture_type="ids", fitness_calculator_type=FitnessCalculatorType.HARMONIC_RANK,
		fitness_weight_ce=0.1, fitness_weight_acc=0.2, fitness_weight_f1=0.35, fitness_weight_fpr=0.35,
		fitness_aggregation="desirability", min_bits=8, max_bits=8, min_neurons=4, max_neurons=16, seed=20421,
		population_size=6, patience=2)
	grid = ExperimentConfig(name="Grid Search (neurons x bits)", experiment_type=ExperimentType.GRID_SEARCH,
		phase_type="grid_search", neurons_grid=[6, 10], bits_grid=[8], grid_top_k=2, **common)
	ga = ExperimentConfig(name="GA Neurons", experiment_type=ExperimentType.GA, phase_type="ga_neurons",
		optimize_neurons=True, generations=3, **common)
	return [grid, ga]


def run() -> dict:
	sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
	from tests import ids_graft_fixtures as F
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.flow import Flow, FlowConfig
	random.seed(0)
	s = IdsEvaluatorSettings.from_params(PARAMS)
	opt, test = IdsEvaluatorFactory(log=lambda m: None).flat(F.dataset(with_columns=False), s)
	client, tracker = Recorder("client"), Recorder("tracker")
	cfg = FlowConfig(name="ids86-flag-off-fixture", experiments=_configs(), seed=20421)
	flow = Flow(config=cfg, evaluator=opt, full_evaluator=test, logger=lambda m: None, dashboard_client=client,
		flow_id=1, tracker=tracker)
	result = flow.run()
	from wnn.ram.experiments.experiment import Experiment
	pops = [[Experiment._compute_genome_hash(None, g) for g in (r.final_population or [])] for r in result.experiment_results] \
		if hasattr(result, "experiment_results") else []
	return {"client": client.calls, "tracker": tracker.calls, "populations": pops,
		"settings_graft": getattr(s, "graft", None) is None, "retain": list(getattr(s, "retain_train_columns", ()))}


def digest(payload: dict) -> str:
	return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
	ap = argparse.ArgumentParser()
	ap.add_argument("--out")
	a = ap.parse_args()
	payload = run()
	d = digest(payload)
	print(f"[flag-off] digest {d} ({len(payload['client'])} client calls, {len(payload['tracker'])} tracker calls)")
	if a.out:
		with open(a.out, "w") as f:
			json.dump({"digest": d, "payload": payload}, f, sort_keys=True, indent=0)
