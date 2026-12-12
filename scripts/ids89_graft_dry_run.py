"""IDS-89 pre-TEST checks 2-3 (READ-ONLY, TRAIN 5-fold CV only; docs/ids89_t_graft_prereg.md §5).

The FULL in-flow graft procedure on a completed source flow's GA winners, VAL dropped, TEST replaced
by two TRAIN rows, nothing written to the DB (the IDS-86/88 harness). Arms:

	GW        the paired IDS-88 GW flow's own params, verbatim -> must reproduce that flow's stored
	          extra_metrics_json.graft (picks + every candidate's CV metrics + refit pool hashes):
	          the quota-off identity of the ids89 tree (check 3, --compare)
	A / AB / B  the IDS-89 bodies (scripts/ids89_queue_t_graft_flows.py): the picks are committed to
	          the prereg before any IDS-89 TEST cell exists; information, never a result.

	PYTHONPATH=<ids89 tree>/src python scripts/ids89_graft_dry_run.py --seed 20421 --arm GW --compare
	PYTHONPATH=<ids89 tree>/src python scripts/ids89_graft_dry_run.py --seed 20421 --arm AB
"""

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_graft_dry_run import CHECKPOINTS, DB_URI, ReadOnlyDashboard, production_env, report, train_only  # noqa: E402
from ids87_graft_dry_run import calculator_config  # noqa: E402
from ids89_queue_t_graft_flows import ARMS, PAIRS, arm_body, flow_row  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402


def params_for(seed: int, arm: str) -> dict:
	if arm == "GW":
		return flow_row(PAIRS[seed][1])[3]
	return arm_body(arm, seed, False)[0]["config"]["params"]


def compare(provenance: dict, pair: int) -> bool:
	"""Picks, whole candidate tables (float equality) and refit pool hashes vs the stored GW flow."""
	with sqlite3.connect(DB_URI, uri=True) as c:
		stored = ry.loads(c.execute("select extra_metrics_json from experiments where flow_id=? and phase_type='graft'",
			(pair,)).fetchone()[0])["graft"]
	ok = True
	for t, src in stored["sources"].items():
		mine = provenance["sources"].get(t)
		same = mine is not None and mine["chosen"] == src["chosen"] and mine["table"] == src["table"]
		print(f"  {t:<13} stored {src['label']:<20} dry {mine['label'] if mine else '-':<20} {'IDENTICAL' if same else 'DIFFERS'}")
		ok &= same
	for n, p in stored["pools_all"].items():
		same = provenance["pools_all"][n]["hash_with_anchors"] == p["hash_with_anchors"]
		print(f"  pool {n} {p['hash_with_anchors']} {'MATCH' if same else 'MISMATCH'}")
		ok &= same
	return ok


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--seed", type=int, required=True, choices=sorted(PAIRS))
	ap.add_argument("--arm", default="AB", choices=["GW", *sorted(ARMS)])
	ap.add_argument("--compare", action="store_true", help="--arm GW: check against the stored GW flow")
	ap.add_argument("--out-dir", default="/Users/lacg/wnn/logs/ids/ids89")
	a = ap.parse_args()
	t0 = time.time()
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.strategies.connectivity.graft_strategy import GraftStrategy
	params = params_for(a.seed, a.arm)
	production_env(params)
	source_flow = params["ids_graft_source_flow"]
	source = GraftSourceLoader(ReadOnlyDashboard(DB_URI), CHECKPOINTS, print).load(source_flow, params)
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
	print(f"\n=== IDS-89 dry run: seed {a.seed} source {source_flow} arm {a.arm}, settings {s.graft.to_dict()} ===")
	report(result, time.time() - t0)
	out = Path(a.out_dir) / f"dry_{a.arm}_{a.seed}.json"
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(result.provenance))
	print(f"provenance -> {out}")
	if a.compare:
		ok = compare(json.loads(json.dumps(result.provenance)), PAIRS[a.seed][1])
		print(f"\nCHECK 3 (GW identity vs flow {PAIRS[a.seed][1]}): {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
	main()
