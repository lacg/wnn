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
from ids94_queue_flows import post_and_queue  # noqa: E402
from ids97_queue_arms import clone_body, clone_validate  # noqa: E402

TEMPLATE = 7741  # IDS95 ciciot E host r20421 (max250)
NAME = "IDS96-E500-ciciot-desir-BINARY-2m-max500-xo_blend_cluster-rate0.25-rktrain-nb02-fixb80-encoff-cutE-r20421"


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	a = ap.parse_args()
	b = clone_body(TEMPLATE, "max_neurons", 500, NAME)
	print(clone_validate(b, TEMPLATE, "max_neurons"))
	if a.post:
		post_and_queue(b)
	print("POSTED" if a.post else "DRY RUN (nothing posted)")


if __name__ == "__main__":
	main()
