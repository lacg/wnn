"""IDS-87b flow bodies (prereg docs/ids87_unswt_graft_transfer_prereg.md §2-§4, IDS-87b: strata_t1).

The IDS-86 focused graft (frozen procedure, docs/ids86_focused_graft_prereg.md §2 + Amendment 1)
with the strata re-derived on unswt TRAIN 5-fold CV only (strata_t1: S, T, U; docs/ids87b_unswt_strata.md) and the
B1-a width ladder (scaled by the focused-source size ratio; IDS87_LADDER below), on UNSW-NB15 temporal_3way (unswt), grafted onto the adopted unswt E winners
7600 / 7601 / 7602 through `ids_graft_source_flow` (graft-only flows, no GA re-flown).

Dry run by default: prints every POST /api/flows body and the validation result
(GraftSettings + check_graft_phase on worker ABI 34 + KNOWN_PARAMS + a verbatim-diff against
the source flow, i.e. what GraftSourceLoader._check_flow refuses). --post is only for after
Luiz has frozen the prereg AND its pre-TEST checks passed, and only after the
B1-a/B2-a code (branch ids87-graft-transfer) is live on the worker (logs/ids/ids87_deploy.log DONE).

	python scripts/ids87_queue_graft_flows.py                # dry run: 9 bodies + validation
	python scripts/ids87_queue_graft_flows.py --arms G       # one arm only
	python scripts/ids87_queue_graft_flows.py --post         # POST (after freeze + checks)

The graft params are imported from scripts/ids86_queue_graft_flows.py (one source of the
frozen procedure); IDS-86's script is not changed. Validation needs the B1-a/B2-a code
(ids_graft_fine_step_w in KNOWN_PARAMS): run from the ids87-graft-transfer tree until it is merged.
"""

import argparse
import sqlite3
import ssl
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_queue_graft_flows import ARMS, GRAFT_COMMON, GRAFT_EXP  # noqa: E402  (the frozen IDS-86 procedure)
from wnn.dashboard_api.dashboard_yaml import DashboardYaml  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

# IDS-87b (Luiz 01/12, option 2): strata_t1 = strata re-derived on unswt TRAIN 5-fold CV only
# (docs/ids87b_unswt_strata.md), replacing the unswr-found strata_v1. Three strata (S, T, U), map order.
T1_KEYS = {
	"ids_graft_strata_map": "strata_t1",
	"ids_graft_strata": ["S", "T", "U"],
	"ids_graft_qs": [[0, 16, 32, 64, 100], [0, 32, 64], [0, 32]],  # S, T = the IDS-86 S, T q's; U capped at 32: the validator's Σq bound (100 + 24 + 64 + q_U < 250 = max_neurons)
	"ids_graft_refine": [True, False, False],                         # S refined (as IDS-86 S); T, U coarse only (as IDS-86 T)
}

# B1-a (Luiz 01/12), unchanged rule: every WIDTH key scaled by |source_unswt| / |source_unswr| per stratum.
# The refined stratum takes the IDS-86 S ladder (source 219), the coarse-only strata the IDS-86 T width (source 209).
# |source| = separating pool ∪ anchor bits on full TRAIN: unswt = the strata_t1 pins (ids87b_pools.py).
SOURCE_UNSWR = (219, 209, 209)
SOURCE_UNSWT = (74, 53, 37)  # S / T / U (pins 1efdca4ec066a2ec / 8d8b8faba01c8438 / 8f03f3d029351484)
RATIO = tuple(t / r for t, r in zip(SOURCE_UNSWT, SOURCE_UNSWR))
LADDER_OF = (0, 1, 1)  # which IDS-86 ladder each strata_t1 stratum scales (0 = S, 1 = T)


def scale(w: int, s: int) -> int:
	"""round-half-up(W · ratio_s), at least the 2 anchors + 1."""
	return max(3, int(w * RATIO[s] + 0.5))


def scaled_ladder() -> dict:
	"""Every WIDTH key rescaled (fine W step included); q, the q step and the radius unchanged
	(q counts neurons, and the unswt winners have the same ~250-neuron clusters as unswr)."""
	src_w, src_c = GRAFT_COMMON["ids_graft_widths"], GRAFT_COMMON["ids_graft_coarse_widths"]
	w = {"ids_graft_widths": [[scale(x, s) for x in src_w[LADDER_OF[s]]] for s in range(len(LADDER_OF))],
		"ids_graft_coarse_widths": [[scale(x, s) for x in src_c[LADDER_OF[s]]] for s in range(len(LADDER_OF))],
		"ids_graft_fine_step_w": max(1, int(GRAFT_COMMON["ids_graft_fine_step"] * RATIO[0] + 0.5))}  # refined stratum = S
	assert w == IDS87_LADDER, f"the scaling rule no longer gives the frozen ladder: {w}"
	return w


# The resulting ladder, written out (the prereg's §2 values; scaled_ladder() asserts the rule still gives them).
IDS87_LADDER = {
	"ids_graft_widths": [[27, 30, 32, 35, 38, 41, 43, 46, 49, 51, 54], [20], [14]],
	"ids_graft_coarse_widths": [[27, 41, 54], [20], [14]],
	"ids_graft_fine_step_w": 3,
}

DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
API = "https://localhost:3000/api/flows"  # dashboard serves TLS (self-signed, local only)
HOSTS = {20421: 7600, 20422: 7601, 20423: 7602}  # unswt cut E + dedupe on, adopted 22/11 (IDS-73)
EXPECTED_SPLIT = "temporal_3way"
WORKER_ABI = 34  # deployed worker wheel (01/12); the ABI-32 guard needs >= 32


def host_flow(flow_id: int) -> tuple:
	con = sqlite3.connect(DB_URI, uri=True)
	name, status, cfg = con.execute("select name, status, config_json from flows where id=?", (flow_id,)).fetchone()
	cfg = ry.loads(cfg)
	return name, status, cfg["template"], cfg["params"]


def body(name: str, template: str, params: dict, experiments: list) -> dict:
	return {"name": name, "config": {"template": template, "params": params}, "experiments": experiments}


def graft_only(host_name: str, template: str, host_params: dict, source: int, arm: str) -> dict:
	"""Host params VERBATIM (seed included: it is the host's own) + the frozen graft keys."""
	params = {**host_params, **GRAFT_COMMON, **T1_KEYS, **scaled_ladder(), **ARMS[arm], "ids_graft_source_flow": source}
	stem = host_name.replace("IDS73-", "", 1)
	return body(f"IDS87b-{arm}-{stem}-src{source}", template, params, [GRAFT_EXP])


def bodies(arms: list) -> list:
	out = []
	for seed, src in HOSTS.items():
		name, status, template, params = host_flow(src)
		if params.get("seed") != seed or params.get("ids_split") != EXPECTED_SPLIT:
			raise SystemExit(f"host {src}: seed {params.get('seed')} / split {params.get('ids_split')} != {seed} / {EXPECTED_SPLIT}")
		if status != "completed":
			raise SystemExit(f"host {src} is {status!r}, not completed")
		out += [graft_only(name, template, params, src, arm) for arm in arms]
	return out


def validate(b: dict) -> str:
	"""The worker's ingestion refusals + the source loader's verbatim check, without the worker."""
	from wnn.ram.experiments.graft_settings import GRAFT_PREFIX
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase, resolve_graft
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown}")
	check_graft_phase(params, [e["phase_type"] for e in b["experiments"]], WORKER_ABI)
	g = resolve_graft(params)
	_, _, _, src = host_flow(g.source_flow)
	keys = {k for k in set(src) | set(params) if not k.startswith(GRAFT_PREFIX)}
	diff = sorted(k for k in keys if src.get(k) != params.get(k))
	if diff:
		raise ValueError(f"params differ from source {g.source_flow} outside ids_graft_*: {diff}")
	return (f"OK  {b['name']}: experiments={len(b['experiments'])} pool={g.pool} anchors={g.anchor_bits} "
		f"widths={list(g.all_widths)} source={g.source_flow} seed={g.seed} (KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI}, verbatim)")


def post(b: dict) -> dict:
	req = urllib.request.Request(API, DashboardYaml.encode(b), DashboardYaml.HEADERS)
	ctx = ssl.create_default_context()
	ctx.check_hostname = False
	ctx.verify_mode = ssl.CERT_NONE
	with urllib.request.urlopen(req, context=ctx) as r:
		return ry.loads(r)


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
	ap.add_argument("--quiet", action="store_true", help="validation lines only, no bodies")
	a = ap.parse_args()
	out = bodies(a.arms)
	results = [validate(b) for b in out]  # every body validated before anything is posted
	for b, v in zip(out, results):
		if not a.quiet:
			print(ry.dumps_line(b) if a.post else ry.dumps(b))
		print(v)
		if a.post:
			r = post(b)
			print(f"POSTED {r.get('id')} {b['name']} experiments={len(r.get('experiments', []))}")
	print(f"\n{len(out)} bodies, {len(results)} validated, {'POSTED' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
