"""IDS-91 pre-TEST acceptance check (READ-ONLY, TRAIN 5-fold CV only; docs/ids91_e500_gw_graft_prereg.md §5).

Does the graft phase accept the E500 hosts (IDS-79, max_neurons 500, ~490 neurons per cluster)?
The body is the IDS-91 one: the E500 source's params VERBATIM outside ids_graft_*, plus the paired
graft flow's ids_graft_* keys (GW = IDS-88 7669-7671, AB = IDS-89 7675/7677/7679), with
ids_graft_source_flow -> the E500 source. Checks, in order:
	1. KNOWN_PARAMS, check_graft_phase on worker ABI 34, GraftSettings (incl. Σq < max_neurons 500);
	2. GraftSourceLoader on the E500 flow (verbatim-host refusal, 5 GA winners loaded from checkpoints);
	3. a REDUCED search (--knee, default): the arm's map/pool/anchors/bit rule/replace rule/select/quota,
	   but one width per stratum and q in {0, 32}, searched as a grid -> every genome type is built,
	   trained and scored with 5-fold TRAIN CV, the winner refit on full TRAIN. VAL dropped, TEST replaced
	   by two TRAIN rows, nothing written to the DB. Its picks are an acceptance check, never a result.
	--full runs the arm's full (coarse_fine) search instead (about 1-2 h on an E500 host).

	PYTHONPATH=src/wnn python scripts/ids91_graft_dry_run.py --seed 20421 --arm GW
	PYTHONPATH=src/wnn python scripts/ids91_graft_dry_run.py --seed 20421 --arm AB
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_graft_dry_run import CHECKPOINTS, DB_URI, ReadOnlyDashboard, production_env, report, train_only  # noqa: E402
from ids87_graft_dry_run import calculator_config  # noqa: E402
from ids89_queue_t_graft_flows import flow_row  # noqa: E402

WORKER_ABI = 34
GRAFT_PREFIX = "ids_graft_"
# seed -> (E500 source, E source, paired GW, paired AB)
HOSTS = {20421: (7639, 7591, 7669, 7675), 20422: (7640, 7592, 7670, 7677), 20423: (7641, 7593, 7671, 7679)}
ARM_COL = {"GW": 2, "AB": 3}
KNEE_DROP = ("ids_graft_coarse_widths", "ids_graft_refine", "ids_graft_fine_step", "ids_graft_fine_radius",
	"ids_graft_fine_step_w")


def body_params(seed: int, arm: str) -> dict:
	"""E500 source host verbatim + the paired graft flow's ids_graft_* + source -> E500."""
	e500, e, *_ = HOSTS[seed]
	pair = HOSTS[seed][ARM_COL[arm]]
	src = flow_row(e500)[3]
	paired = flow_row(pair)[3]
	if paired.get("ids_graft_source_flow") != e or paired.get("seed") != seed or src.get("seed") != seed:
		raise SystemExit(f"pair {pair} is not the seed-{seed} graft of E source {e}")
	host = {k: v for k, v in src.items() if not k.startswith(GRAFT_PREFIX)}
	graft = {k: v for k, v in paired.items() if k.startswith(GRAFT_PREFIX)}
	return {**host, **graft, "ids_graft_source_flow": e500}


def knee(params: dict, arm: str) -> dict:
	"""One width per stratum (S 104 = GW's modal S pick; T 80 for GW, 32 for AB so the narrow-in-wide mix and
	the quota are exercised on a 500-per-cluster host), q in {0, 32}, grid search."""
	p = {k: v for k, v in params.items() if k not in KNEE_DROP}
	p.update({"ids_graft_search": "grid", "ids_graft_widths": [[104], [80 if arm == "GW" else 32]],
		"ids_graft_qs": [[0, 32], [0, 32]]})
	return p


def validate(params: dict, seed: int) -> None:
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase, resolve_graft
	from wnn.ram.experiments.params import KNOWN_PARAMS
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise SystemExit(f"UNKNOWN PARAMS {unknown}")
	check_graft_phase(params, ["graft"], WORKER_ABI)
	g = resolve_graft(params)
	src = flow_row(HOSTS[seed][0])[3]
	diff = sorted(k for k in set(src) | set(params) if not k.startswith(GRAFT_PREFIX) and src.get(k) != params.get(k))
	if diff:
		raise SystemExit(f"host differs from E500 source: {diff}")
	print(f"[1] OK KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI}, GraftSettings: map={g.strata_map} source={g.source_flow} "
		f"max_neurons={params['max_neurons']} quota={g.feature_quota}")


def run(params: dict) -> dict:
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.strategies.connectivity.graft_strategy import GraftStrategy
	production_env(params)
	source = GraftSourceLoader(ReadOnlyDashboard(DB_URI), CHECKPOINTS, print).load(params["ids_graft_source_flow"], params)
	sizes = sorted({tuple(g.neurons_per_cluster) for g in source.population})
	print(f"[2] OK source {params['ids_graft_source_flow']} loaded: {len(source.population)} genomes, "
		f"neurons per cluster (distinct) {sizes[:3]}{' ...' if len(sizes) > 3 else ''}, max {max(max(s) for s in sizes)}")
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
	return GraftStrategy(opt, calc, s.graft, print, lambda p, e: [], None, None).graft_sources(sources).provenance


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--seed", type=int, required=True, choices=sorted(HOSTS))
	ap.add_argument("--arm", default="GW", choices=sorted(ARM_COL))
	ap.add_argument("--full", action="store_true", help="the arm's full coarse_fine search (default: the reduced knee)")
	ap.add_argument("--out-dir", default="/Users/lacg/wnn/logs/ids/ids91")
	a = ap.parse_args()
	t0 = time.time()
	full = body_params(a.seed, a.arm)
	validate(full, a.seed)
	params = full if a.full else knee(full, a.arm)
	if not a.full:
		validate(params, a.seed)
	prov = run(params)

	class _R:
		provenance = prov
	print(f"\n=== IDS-91 dry run: seed {a.seed} E500 source {HOSTS[a.seed][0]} arm {a.arm} {'FULL' if a.full else 'KNEE'} ===")
	report(_R, time.time() - t0)
	out = Path(a.out_dir) / f"dry_{a.arm}_{a.seed}_{'full' if a.full else 'knee'}.json"
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(prov))
	print(f"[3] OK graft search + refit on the E500 host ({len(prov['sources'])} sources); provenance -> {out}")


if __name__ == "__main__":
	main()
