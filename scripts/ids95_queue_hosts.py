"""IDS-95 E hosts (prereg docs/ids_cicids_ciciot_gw_transfer_prereg.md §2.1, §4): the unswr E recipe (IDS-70 E,
flow 7593 = cut E, BINARY vote nb02, fixed 80b, 64b/feature, desirability, blend_cluster) ported verbatim to
CIC-IoT-2023 subsample and CICIDS2017 random_3way. Exactly three keys change vs 7593:
	ids_dataset          -> ciciot2023_neto_subsample | cicids2017
	ids_feature_ranking  -> train_only (IDS-53 TRAIN-only top-20; both ranking files exist in train_only_v1)
	seed                 -> 20421 | 20422 | 20423
Two experiments (grid_search -> ga_neurons), the same phase list as 7593. No graft phase (graft-only flows later).

Validated before anything is posted: KNOWN_PARAMS, check_graft_phase on worker ABI 34, phases == 7593's,
params == 7593's except the three keys, the train-only ranking file exists. --post: POST /api/flows (experiments
in the body), PATCH status=queued, then from the read-only DB: COUNT(experiments) == 2, status queued, stored
params == body; any mismatch stops. A name already posted (any status but cancelled) is skipped.
Order (prereg §4): ciciot r20421-23, then cicids r20421-23.

	PYTHONPATH=src wnn/bin/python scripts/ids95_queue_hosts.py            # dry run
	PYTHONPATH=src wnn/bin/python scripts/ids95_queue_hosts.py --post
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids94_queue_flows import flow_row, phases, post_and_queue  # noqa: E402

TEMPLATE = 7593  # IDS70 unswr E (r20423), the GW host recipe
WORKER_ABI = 34
DATASETS = (("ciciot2023_neto_subsample", "ciciot"), ("cicids2017", "cicids"))
SEEDS = (20421, 20422, 20423)
CHANGED = ["ids_dataset", "ids_feature_ranking"]  # + seed (compared with the template seed set to the body seed)


def host_body(dataset: str, tag: str, seed: int) -> dict:
	_, _, template, params = flow_row(TEMPLATE)
	p = {**params, "ids_dataset": dataset, "ids_feature_ranking": "train_only", "seed": seed}
	name = f"IDS95-E-{tag}-desir-BINARY-2m-max250-xo_blend_cluster-rate0.25-rktrain-nb02-fixb80-encoff-cutE-r{seed}"
	exps = [{"name": "Grid Search (neurons x bits)", "phase_type": "grid_search", "experiment_type": "grid_search"},
		{"name": "GA Neurons", "phase_type": "ga_neurons", "experiment_type": "ga"}]
	return {"name": name, "config": {"template": template, "params": p}, "experiments": exps}


def validate(b: dict, dataset: str, seed: int) -> str:
	from wnn.ids.feature_ranking import ranking_file
	from wnn.ids.loaders import get_loader
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown}")
	ph = [e["phase_type"] for e in b["experiments"]]
	if ph != phases(TEMPLATE):
		raise ValueError(f"phases {ph} != {TEMPLATE}'s")
	check_graft_phase(params, ph, WORKER_ABI)
	src = {**flow_row(TEMPLATE)[3], "seed": seed}
	diff = sorted(k for k in set(src) | set(params) if src.get(k) != params.get(k))
	if diff != CHANGED or params["seed"] != seed:
		raise ValueError(f"{b['name']}: differs from {TEMPLATE} by {diff}, expected exactly {CHANGED}")
	loader = get_loader(dataset)
	if params["ids_split"] not in loader.valid_splits:
		raise ValueError(f"{dataset}: split {params['ids_split']} not in {loader.valid_splits}")
	rf = ranking_file(loader.ranking_key(), params["ids_split"])
	if not rf.exists():
		raise ValueError(f"no train-only ranking {rf}")
	return f"OK  {b['name']}: experiments={ph} diff-vs-{TEMPLATE}={diff} ranking={rf.name} (KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI})"


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	a = ap.parse_args()
	out = [(host_body(d, t, s), d, s) for d, t in DATASETS for s in SEEDS]
	checks = [validate(*x) for x in out]
	for (b, _, _), v in zip(out, checks):
		print(v)
	if a.post:
		for b, _, _ in out:
			post_and_queue(b)
	print(f"\n{len(out)} bodies, {len(checks)} validated, {'POSTED' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
