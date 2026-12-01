"""IDS-88 pre-TEST check 3 (READ-ONLY, TRAIN 5-fold CV only): the FULL in-flow GW graft procedure
(strata_v2wide map, IDS-86 coarse_fine / one_se / fpr_margin unchanged) on a completed source flow's
GA winners, every source the graft phase would graft. Writes the phase provenance (full precision)
to <out-dir>/check3_<arm>_<flow>.json; scripts/ids88_check3_compare.py checks --arm G against the DB. Optionally the IDS-86 G params on the same
source (--arm G) for the paired CV read: same harness, so the two CV rows differ only by the map.

Same harness as scripts/ids86_graft_dry_run.py / ids87_graft_dry_run.py (read-only sqlite shim,
GraftSourceLoader, VAL dropped, TEST replaced by two TRAIN rows, nothing written). The CV score of a
pick is a selection number (best of ~87 candidates on TRAIN): never a result.

	PYTHONPATH=<ids88 tree>/src python scripts/ids88_graft_dry_run.py --flow 7591 [--arm GW|G]
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_graft_dry_run import CHECKPOINTS, DB_URI, ReadOnlyDashboard, production_env, report, train_only  # noqa: E402
from ids87_graft_dry_run import calculator_config  # noqa: E402
from ids88_queue_gwide_flows import TUNING, batch_now, flow_row  # noqa: E402


def params_for(flow: int, arm: str) -> dict:
	if arm == "GW":
		return next(b["config"]["params"] for b, _ in batch_now(False) if b["config"]["params"]["ids_graft_source_flow"] == flow)
	pair = next(p for src, p in TUNING.values() if src == flow)
	return flow_row(pair)[3]  # the IDS-86 G flow's own params, verbatim


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--flow", type=int, required=True, choices=[src for src, _ in TUNING.values()])
	ap.add_argument("--arm", default="GW", choices=["GW", "G"])
	ap.add_argument("--out-dir", default="/Users/lacg/wnn/logs/ids/ids88")
	a = ap.parse_args()
	t0 = time.time()
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.strategies.connectivity.graft_strategy import GraftStrategy
	params = params_for(a.flow, a.arm)
	production_env(params)
	source = GraftSourceLoader(ReadOnlyDashboard(DB_URI), CHECKPOINTS, print).load(a.flow, params)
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
	print(f"\n=== IDS-88 check 3: flow {a.flow} arm {a.arm}, settings {s.graft.to_dict()} ===")
	report(result, time.time() - t0)
	out = Path(a.out_dir) / f"check3_{a.arm}_{a.flow}.json"
	out.write_text(json.dumps(result.provenance))  # full precision, same shape as extra_metrics_json.graft
	print(f"provenance -> {out}")


if __name__ == "__main__":
	main()
