"""IDS-96 ciciot capacity arm (prereg docs/ids96_ciciot_capacity_prereg.md): the IDS-95 ciciot E host recipe (flow 7741,
r20421) with the per-class neuron cap raised 250 -> 500. Exactly one key changes vs 7741: max_neurons 250 -> 500.
Same seed (r20421), same experiments (grid_search -> ga_neurons), paired vs 7741 on TEST best_f1.

Validated before posting: KNOWN_PARAMS, check_graft_phase on worker ABI 34, phases == 7741's, params == 7741's except
max_neurons. --post: POST /api/flows (experiments in the body), PATCH status=queued, then the read-only DB checks of
post_and_queue (COUNT(experiments) == 2, queued, stored params == body). FIFO: it queues behind the IDS-95 hosts.

	PYTHONPATH=src wnn/bin/python scripts/ids96_queue_capacity.py            # dry run
	PYTHONPATH=src wnn/bin/python scripts/ids96_queue_capacity.py --post
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids94_queue_flows import flow_row, phases, post_and_queue  # noqa: E402

TEMPLATE = 7741  # IDS95 ciciot E host r20421 (max250)
WORKER_ABI = 34
CHANGED = ["max_neurons"]
NAME = "IDS96-E500-ciciot-desir-BINARY-2m-max500-xo_blend_cluster-rate0.25-rktrain-nb02-fixb80-encoff-cutE-r20421"


def body() -> dict:
	_, _, template, params = flow_row(TEMPLATE)
	exps = [{"name": "Grid Search (neurons x bits)", "phase_type": "grid_search", "experiment_type": "grid_search"},
		{"name": "GA Neurons", "phase_type": "ga_neurons", "experiment_type": "ga"}]
	return {"name": NAME, "config": {"template": template, "params": {**params, "max_neurons": 500}}, "experiments": exps}


def validate(b: dict) -> str:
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
	src = flow_row(TEMPLATE)[3]
	diff = sorted(k for k in set(src) | set(params) if src.get(k) != params.get(k))
	if diff != CHANGED:
		raise ValueError(f"differs from {TEMPLATE} by {diff}, expected exactly {CHANGED}")
	return f"OK  {b['name']}: experiments={ph} diff-vs-{TEMPLATE}={diff} max_neurons {src['max_neurons']} -> {params['max_neurons']}"


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	a = ap.parse_args()
	b = body()
	print(validate(b))
	if a.post:
		post_and_queue(b)
	print("POSTED" if a.post else "DRY RUN (nothing posted)")


if __name__ == "__main__":
	main()
