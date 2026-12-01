"""IDS-87 pre-TEST check D (READ-ONLY, TRAIN 5-fold CV only): the FULL IDS-87 graft procedure
(coarse_fine, one_se, B1-a ladder, B2-a skip) on a completed unswt E flow's GA winners — every
source the graft phase would graft, not only best_f1.

Same harness as scripts/ids86_graft_dry_run.py (read-only sqlite shim, GraftSourceLoader, VAL
dropped, TEST replaced by two TRAIN rows, nothing written), with the params of the IDS-87 body for
the requested arm, and the host's calculator (harmonic_rank; no fitness_aggregation key on unswt).

	PYTHONPATH=<ids87 tree>/src python scripts/ids87_graft_dry_run.py --flow 7600 [--arm G]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_graft_dry_run import CHECKPOINTS, DB_URI, ReadOnlyDashboard, production_env, report, train_only  # noqa: E402
from ids87_queue_graft_flows import bodies  # noqa: E402


def calculator_config(params: dict):
	from wnn.ram.experiments.experiment import ExperimentConfig, ExperimentType
	from wnn.ram.fitness import FitnessCalculatorType
	return ExperimentConfig(name="Focused Graft (dry run)", experiment_type=ExperimentType.GRAFT, architecture_type="ids",
		fitness_calculator_type=FitnessCalculatorType[params["fitness_calculator"].upper()],
		fitness_weight_ce=params["fitness_weight_ce"], fitness_weight_acc=params["fitness_weight_acc"],
		fitness_weight_f1=params["fitness_weight_f1"], fitness_weight_fpr=params["fitness_weight_fpr"],
		fitness_aggregation=params.get("fitness_aggregation", ExperimentConfig.fitness_aggregation),
		fitness_zrank_clamp=params.get("fitness_zrank_clamp", 3.0))


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--flow", type=int, required=True)
	ap.add_argument("--arm", default="G")
	a = ap.parse_args()
	t0 = time.time()
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.strategies.connectivity.graft_strategy import GraftStrategy
	params = next(b["config"]["params"] for b in bodies([a.arm]) if b["config"]["params"]["ids_graft_source_flow"] == a.flow)
	production_env(params)
	dash = ReadOnlyDashboard(DB_URI)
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
	result = GraftStrategy(opt, calc, s.graft, print, lambda p, e: [], None, None).graft_sources(sources)
	print(f"\n=== IDS-87 check D: flow {a.flow} arm {a.arm}, settings {s.graft.to_dict()} ===")
	report(result, time.time() - t0)


if __name__ == "__main__":
	main()
