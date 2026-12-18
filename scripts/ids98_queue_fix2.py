"""IDS-98 fix 2 arm F2P48 (prereg docs/ids98_fix2_prereg.md, Luiz 18/12/2026 ~14:05 EST "the fix-2 prereg is ok"):
same-seed clones of the IDS-97 P48 ciciot flows 7772 / 7775 / 7778 (r20421-23) with ONE changed key,
	ids_search_threshold = heldout_f1opt   (binary two-cluster: per genome x fold, the F1-optimal benign-margin tau on
	                                        that fold's held-out margins = margin_val_cal's rule; worker ABI 38)
Validated like scripts/ids97_queue_prior.py (KNOWN_PARAMS, resolve_search_threshold scope, graft-phase check, host
phases, params == host except EXACTLY that key), then POST /api/flows + PATCH queued + the read-only DB checks.
Refuses to post unless the live stack reports ABI >= 38, wheel == facade: on ABI 37 a two-cluster flow is refused, on
ABI <= 36 the key is unknown and the flow would silently run the train-calibrated search.

	PYTHONPATH=src wnn/bin/python scripts/ids98_queue_fix2.py            # dry run
	PYTHONPATH=src wnn/bin/python scripts/ids98_queue_fix2.py --post
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids94_queue_flows import flow_row, phases, post_and_queue  # noqa: E402
from ids97_queue_arms import clone_body, param_diff  # noqa: E402
from ids97_queue_prior import verify_stored  # noqa: E402

WORKER_ABI = 38
HOSTS = (7772, 7775, 7778)
KEY = "ids_search_threshold"
VALUE = "heldout_f1opt"


def arm_name(host: int) -> str:
	name = flow_row(host)[0]
	if not name.startswith("IDS97-P48-ciciot-"):
		raise ValueError(f"host {host} name {name!r} is not an IDS97 P48 ciciot host")
	return name.replace("IDS97-P48-", "IDS98-F2P48-")


def validate(b: dict, host: int) -> str:
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase, resolve_search_threshold
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown} (is the ABI-38 Python live?)")
	if resolve_search_threshold(params) != VALUE:
		raise ValueError(f"{b['name']}: resolve_search_threshold did not resolve to {VALUE}")
	ph = [e["phase_type"] for e in b["experiments"]]
	if not ph or ph != phases(host):
		raise ValueError(f"phases {ph} != {host}'s")
	check_graft_phase(params, ph, WORKER_ABI)
	diff = param_diff(flow_row(host)[3], params)
	if diff != [KEY]:
		raise ValueError(f"{b['name']}: differs from {host} by {diff}, expected exactly [{KEY}]")
	return f"OK  {b['name']}: experiments={ph} diff-vs-{host}: {KEY} None -> {VALUE}"


def require_abi() -> str:
	import ram_accelerator as a
	import wnn.accel as f
	if int(a.ABI_VERSION) != int(f.EXPECTED_ABI) or int(a.ABI_VERSION) < WORKER_ABI:
		raise SystemExit(f"!! refusing to post: ram_accelerator ABI {a.ABI_VERSION}, wnn.accel EXPECTED_ABI {f.EXPECTED_ABI} "
		                 f"(need equal and >= {WORKER_ABI})")
	return f"ABI {a.ABI_VERSION}/{f.EXPECTED_ABI}"


def bodies() -> list:
	return [(clone_body(h, KEY, VALUE, arm_name(h)), h) for h in HOSTS]


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	a = ap.parse_args()
	out = bodies()
	for b, h in out:
		print(validate(b, h))
	if a.post:
		print(require_abi())
		for b, _ in out:
			post_and_queue(b)
		for b, h in out:
			print(verify_stored(b, h, {KEY: VALUE}))
	print(f"\n{len(out)} bodies, {'POSTED' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
