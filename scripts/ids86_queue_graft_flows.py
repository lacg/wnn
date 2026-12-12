"""IDS-86 flow bodies (prereg docs/ids86_focused_graft_prereg.md §2-§4 + Amendment 1).

Prints every POST /api/flows body. Nothing is posted unless --post is given, and --post is only
run after Luiz has seen the bodies (prereg §4: both pre-TEST checks PASSED 01/12 —
logs/ids/ids86/e_rescore_abi34.txt, graft_parity_val_abi34.txt).

Batches:
	now    — 9 graft-only flows on the completed tuning hosts 7591-7593 (arms G, R-anchor, R-wide)
	         + 2 new E + graft(G) flows for the fresh seeds r20424, r20425
	later  — 4 graft-only control flows (R-anchor, R-wide) whose source is the completed r20424 /
	         r20425 flow: --later --source 20424=<flow id> --source 20425=<flow id>

Host params are copied verbatim from flow 7591 (the source loader refuses any non-graft diff);
only the seed changes for the fresh seeds.

	python scripts/ids86_queue_graft_flows.py              # dry run, batch "now"
	python scripts/ids86_queue_graft_flows.py --post       # POST batch "now"
"""

import argparse
import json
import sqlite3
import ssl
import urllib.request

DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
API = "https://localhost:3000/api/flows"  # dashboard serves TLS (self-signed, local only)
TEMPLATE_FLOW = 7591
TUNING_HOSTS = {20421: 7591, 20422: 7592, 20423: 7593}
FRESH_SEEDS = [20424, 20425]

GRAFT_COMMON = {
	"ids_graft_strata_map": "strata_v1",
	"ids_graft_strata": ["S", "T"],
	"ids_graft_bit_rule": "rfgain80_v1",
	"ids_graft_widths": [[80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160], [80]],
	"ids_graft_qs": [[0, 16, 32, 64, 100], [0, 32, 64]],
	"ids_graft_search": "coarse_fine",
	"ids_graft_coarse_widths": [[80, 120, 160], [80]],
	"ids_graft_refine": [True, False],
	"ids_graft_fine_step": 8,
	"ids_graft_fine_radius": 3,
	"ids_graft_select": "one_se",
	"ids_graft_fpr_margin": 0.00033,
	"ids_graft_replace_rule": "random_lastcopy_v1",
}
ARMS = {
	"G": {"ids_graft_pool": "focused", "ids_graft_anchor_bits": 2},
	"RA": {"ids_graft_pool": "anchored_random", "ids_graft_anchor_bits": 2},
	"RW": {"ids_graft_pool": "random", "ids_graft_anchor_bits": 0},
}
GRAFT_EXP = {"name": "Focused Graft (K-fold search)", "phase_type": "graft", "experiment_type": "graft"}
HOST_EXPS = [
	{"name": "Grid Search (neurons x bits)", "phase_type": "grid_search", "experiment_type": "grid_search"},
	{"name": "GA Neurons", "phase_type": "ga_neurons", "experiment_type": "ga"},
]


def host_flow() -> tuple:
	con = sqlite3.connect(DB_URI, uri=True)
	name, cfg = con.execute("select name, config_json from flows where id=?", (TEMPLATE_FLOW,)).fetchone()
	cfg = json.loads(cfg)  # WNN-12 phase 2
	return name, cfg["template"], cfg["params"]


def base_name(name: str, seed: int) -> str:
	return name.rsplit("-r", 1)[0] + f"-r{seed}"


def body(name: str, template: str, params: dict, experiments: list) -> dict:
	return {"name": name, "config": {"template": template, "params": params}, "experiments": experiments}


def graft_only(host_name: str, template: str, host_params: dict, seed: int, source: int, arm: str) -> dict:
	params = {**host_params, "seed": seed, **GRAFT_COMMON, **ARMS[arm], "ids_graft_source_flow": source}
	return body(f"IDS86-{arm}-{base_name(host_name, seed)}-src{source}", template, params, [GRAFT_EXP])


def fresh_host(host_name: str, template: str, host_params: dict, seed: int) -> dict:
	params = {**host_params, "seed": seed, **GRAFT_COMMON, **ARMS["G"]}
	return body(f"IDS86-G-{base_name(host_name, seed)}", template, params, HOST_EXPS + [GRAFT_EXP])


def batch_now(name: str, template: str, params: dict) -> list:
	out = [graft_only(name, template, params, s, src, arm)
		for s, src in TUNING_HOSTS.items() for arm in ARMS]
	return out + [fresh_host(name, template, params, s) for s in FRESH_SEEDS]


def batch_later(name: str, template: str, params: dict, sources: dict) -> list:
	return [graft_only(name, template, params, s, src, arm)
		for s, src in sources.items() for arm in ("RA", "RW")]


def post(b: dict) -> dict:
	req = urllib.request.Request(API, json.dumps(b).encode(), {"Content-Type": "application/json"})  # WNN-12 phase 2
	ctx = ssl.create_default_context()
	ctx.check_hostname = False
	ctx.verify_mode = ssl.CERT_NONE
	with urllib.request.urlopen(req, context=ctx) as r:
		return json.load(r)  # WNN-12 phase 2


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	ap.add_argument("--later", action="store_true")
	ap.add_argument("--source", action="append", default=[], help="SEED=FLOW_ID (with --later)")
	a = ap.parse_args()
	name, template, params = host_flow()
	sources = {int(k): int(v) for k, v in (s.split("=") for s in a.source)}
	bodies = batch_later(name, template, params, sources) if a.later else batch_now(name, template, params)
	for b in bodies:
		print(json.dumps(b) if a.post else json.dumps(b, indent=1))  # WNN-12 phase 2
		if a.post:
			r = post(b)
			print(f"POSTED {r.get('id')} {b['name']} experiments={len(r.get('experiments', []))}")


if __name__ == "__main__":
	main()
