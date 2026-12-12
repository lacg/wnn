"""IDS-87 B1-a/B2-a code: regression that IDS-86 behaviour is unchanged (READ-ONLY, TRAIN only).

static  — for every completed IDS-86 graft flow: (a) its GraftSettings.to_dict() under the NEW code
          equals the 'settings' stored in each of its graft_src_*.yaml partials (so resume, which
          compares them, and the frozen procedure are untouched); (b) every source genome's smallest
          cluster is larger than the largest Σq (so the B2-a filter is a no-op for it).
full    — re-runs the frozen IDS-86 procedure of one completed graft flow (its own params, coarse_fine,
          one_se) under the NEW code on TRAIN CV and compares, per source, the candidate set, every CV
          metric and the winner with that flow's stored partials.

	PYTHONPATH=<ids87 tree>/src python scripts/ids87_ids86_regression.py static
	PYTHONPATH=<ids87 tree>/src python scripts/ids87_ids86_regression.py full --flow 7645
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_graft_dry_run import CHECKPOINTS, DB_URI, ReadOnlyDashboard, calculator_config, production_env, train_only  # noqa: E402
from wnn.io import research_yaml as ry

IDS86_GRAFT_FLOWS = range(7645, 7656)


def completed_graft_flows(dash) -> list:
	out = []
	for fid in IDS86_GRAFT_FLOWS:
		f = dash.get_flow(fid)
		if f["status"] == "completed" and f["config"]["params"].get("ids_graft_strata_map") == "strata_v1":
			out.append((fid, f))
	return out


def partials(flow_name: str) -> dict:
	from wnn.ram.experiments.flow_dir_name import flow_dir_name
	files = ry.glob(Path(CHECKPOINTS) / flow_dir_name(flow_name), "exp_*/graft_src_*.yaml")
	return {p.stem.removeprefix("graft_src_"): ry.load(p) for p in files}


def static() -> bool:
	from wnn.ram.experiments.graft_settings import GraftSettings
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft
	dash, ok = ReadOnlyDashboard(DB_URI), True
	for fid, f in completed_graft_flows(dash):
		params = f["config"]["params"]
		g = GraftSettings.from_params(params)
		mine = ry.loads(ry.dumps(g.to_dict()))  # the stored form (lists, string keys)
		parts = partials(f["name"])
		same = [h for h, p in parts.items() if p["settings"] == mine]
		max_q = sum(max(q) for q in g.qs) + g.fine_step * g.fine_radius * sum(g.refine)
		src = GraftSourceLoader(dash, CHECKPOINTS, lambda m: None).load(g.source_flow, params)
		mins = sorted({FocusedGraft.min_cluster_neurons(x) for x in src.population})
		noop = mins[0] > max_q
		ok &= len(same) == len(parts) > 0 and noop
		print(f"{fid} {f['name'][:40]}…: settings dict == stored partials {len(same)}/{len(parts)}; "
			f"smallest cluster over the source population {mins[0]} vs largest Σq {max_q} -> B2-a {'no-op' if noop else 'ACTIVE'}")
	print("STATIC: " + ("PASS" if ok else "FAIL"))
	return ok


def full(flow: int) -> bool:
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.strategies.connectivity.graft_strategy import GraftStrategy
	t0 = time.time()
	dash = ReadOnlyDashboard(DB_URI)
	f = dash.get_flow(flow)
	params = f["config"]["params"]
	production_env(params)
	source = GraftSourceLoader(dash, CHECKPOINTS, print).load(params["ids_graft_source_flow"], params)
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
	return compare(result.provenance["sources"], partials(f["name"]), time.time() - t0)


def compare(mine: dict, stored: dict, elapsed: float) -> bool:
	ok, seen = True, set()
	for gtype, src in mine.items():
		h = src["genome_hash"]
		if h in seen:
			continue
		seen.add(h)
		ref = stored.get(h)
		if ref is None:
			print(f"[{gtype}] {h}: no stored partial")
			ok = False
			continue
		a = [(r["label"], r["metrics"], r["winner"]) for r in src["table"]]
		b = [(r["label"], r["metrics"], r["winner"]) for r in ref["table"]]
		same = a == b and src["chosen"] == ref["winner"]
		ok &= same
		print(f"[{gtype}] {h}: {len(a)} candidates (stored {len(b)}), chosen {src['label']} "
			f"(stored {ref['winner']}) -> {'IDENTICAL' if same else 'DIFFERENT'}")
		if not same:
			diff = [(x[0], y[0]) for x, y in zip(a, b) if x != y][:5]
			print(f"    first differences: {diff}")
	print(f"FULL: {'PASS' if ok else 'FAIL'} (elapsed {elapsed:.0f}s)")
	return ok


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("mode", choices=("static", "full"))
	ap.add_argument("--flow", type=int, default=7645)
	a = ap.parse_args()
	sys.exit(0 if (static() if a.mode == "static" else full(a.flow)) else 1)


if __name__ == "__main__":
	main()
