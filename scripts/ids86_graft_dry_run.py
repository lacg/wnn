"""IDS-86 READ-ONLY dry run: graft a COMPLETED E flow's GA winners with the knee config and
report the TRAIN 5-fold CV table only.

- Loads the source flow through the production GraftSourceLoader against a READ-ONLY sqlite
  shim of the dashboard GETs (mode=ro) and the flow's own GA checkpoint file.
- Re-derives the GA winners exactly as the graft phase does (bests() with the flow's own
  desirability calculator and CE anchor) and checks the pairing with the source's GA test rows.
- Searches the knee candidates (S W112 q{0,32} x T W80 q{0,32}) on the 5-fold TRAIN CV with
  per-fold pools from the other folds' rows (Rust per-fold-genome K-fold mean).
- VAL and TEST never enter the Rust cache (the report slot holds two TRAIN rows) and nothing is
  scored on them. No DB write, no checkpoint, no partial file, no flow.

	PYTHONPATH=<scratch site>:src python scripts/ids86_graft_dry_run.py [--flow 7591] [--sources best_f1|all]
"""

import argparse
import dataclasses
import os
import sqlite3
import time
from wnn.io import research_yaml as ry

DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
CHECKPOINTS = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn/checkpoints"
KNEE = {"ids_graft_strata_map": "strata_v1", "ids_graft_strata": ["S", "T"],
	"ids_graft_widths": [[112], [80]], "ids_graft_qs": [[0, 32], [0, 32]],
	"ids_graft_search": "grid", "ids_graft_select": "one_se", "ids_graft_fpr_margin": 0.00033}


class ReadOnlyDashboard:
	"""The three dashboard GETs GraftSourceLoader uses, answered from the DB opened mode=ro."""

	def __init__(self, uri: str):
		self._db = sqlite3.connect(uri, uri=True)

	def get_flow(self, flow_id):
		name, status, cfg = self._db.execute("select name, status, config_json from flows where id=?", (flow_id,)).fetchone()
		return {"id": flow_id, "name": name, "status": status, "config": ry.loads(cfg)}

	def list_flow_experiments(self, flow_id):
		rows = self._db.execute("select id, phase_type, status, sequence_order from experiments where flow_id=?", (flow_id,))
		return [dict(zip(("id", "phase_type", "status", "sequence_order"), r)) for r in rows]

	def get_flow_test_summaries(self, flow_id):
		rows = self._db.execute("select experiment_id, test_point, genome_type, genome_hash from test_summaries where flow_id=?", (flow_id,))
		return [dict(zip(("experiment_id", "test_point", "genome_type", "genome_hash"), r)) for r in rows]


def production_env(params: dict) -> None:
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.hsr_function import predict_hsr_from_params
	os.environ["WNN_EVAL_IN_PLACE"] = "1"
	IdsEvaluatorSettings.apply_oi_env(params)
	os.environ["WNN_HYBRID_SPEED_RATIO"] = str(predict_hsr_from_params(params))


def train_only(dataset):
	"""VAL dropped, TEST replaced by two TRAIN rows: neither enters the Rust cache."""
	from wnn.ids.encoded_array import InMemoryEncoded
	two = InMemoryEncoded(dataset.X_train.as_packed_uint8()[:2].copy(), total_bits=dataset.X_train.total_bits)
	return dataclasses.replace(dataset, X_test=two, y_test_binary=dataset.y_train_binary[:2].copy(),
		y_test_multi=dataset.y_train_multi[:2].copy(), X_val=None, y_val_binary=None, y_val_multi=None)


def calculator_config(params: dict):
	from wnn.ram.experiments.experiment import ExperimentConfig, ExperimentType
	from wnn.ram.fitness import FitnessCalculatorType
	return ExperimentConfig(name="Focused Graft (dry run)", experiment_type=ExperimentType.GRAFT, architecture_type="ids",
		fitness_calculator_type=FitnessCalculatorType[params["fitness_calculator"].upper()],
		fitness_weight_ce=params["fitness_weight_ce"], fitness_weight_acc=params["fitness_weight_acc"],
		fitness_weight_f1=params["fitness_weight_f1"], fitness_weight_fpr=params["fitness_weight_fpr"],
		fitness_aggregation=params["fitness_aggregation"], fitness_zrank_clamp=params.get("fitness_zrank_clamp", 3.0))


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--flow", type=int, default=7591)
	ap.add_argument("--sources", choices=("best_f1", "all"), default="best_f1")
	a = ap.parse_args()
	t0 = time.time()
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.strategies.connectivity.graft_strategy import GraftStrategy
	dash = ReadOnlyDashboard(DB_URI)
	params = {**dash.get_flow(a.flow)["config"]["params"], **KNEE, "ids_graft_source_flow": a.flow}
	production_env(params)
	source = GraftSourceLoader(dash, CHECKPOINTS, print).load(a.flow, params)
	s = IdsEvaluatorSettings.from_params(params)
	factory = IdsEvaluatorFactory(log=print)
	dataset = train_only(factory.load(s))
	opt = factory._optimizer(dataset, s)
	graft, selector = factory.focused_graft(dataset, s)
	opt.set_focused_graft(graft, selector, s.graft)
	cfg = calculator_config(params)
	exp = Experiment(cfg, opt, print)
	exp.graft_paired_hashes = source.paired_hashes
	calc = exp._fitness_calculator(cfg, exp._resolve_ce_anchor(cfg))
	sources = exp._graft_sources(source.population, source.metrics, calc)
	if a.sources == "best_f1":
		sources = [x for x in sources if any(t.value == "best_f1" for t in x[1])]
	result = GraftStrategy(opt, calc, s.graft, print, lambda p, e: [], None, None).graft_sources(sources)
	report(result, time.time() - t0)


def report(result, elapsed: float) -> None:
	prov = result.provenance
	print("\n=== IDS-86 graft DRY RUN (TRAIN 5-fold CV only; no VAL/TEST, nothing written) ===")
	print("pools (full TRAIN):", {n: (p["size"], p["hash_with_anchors"]) for n, p in prov["pools_all"].items()})
	print("per-fold pool sizes:", prov["fold_pool_sizes"])
	done = set()
	for gtype, src in prov["sources"].items():
		if src["genome_hash"] in done:
			print(f"\n[{gtype}] = source {src['genome_hash']} (above)")
			continue
		done.add(src["genome_hash"])
		print(f"\n[{gtype}] source {src['genome_hash']} -> chosen {src['label']} (refit {src['refit_hash']})")
		print(f"  {'candidate':<16} {'CV F1':>8} {'CV FPR':>8} {'CV acc':>8} {'CV CE':>8}  per-fold F1")
		for r in src["table"]:
			m = r["metrics"]
			folds = " ".join(f"{f['f1'] * 100:.3f}" for f in r["per_fold"])
			mark = "  <== chosen" if r["winner"] else ""
			print(f"  {r['label']:<16} {m['f1'] * 100:8.3f} {m['fpr'] * 100:8.3f} {m['acc'] * 100:8.3f} {m['ce']:8.4f}  {folds}{mark}")
	print(f"\nelapsed {elapsed:.0f}s")


if __name__ == "__main__":
	main()
