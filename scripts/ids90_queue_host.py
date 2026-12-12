"""IDS-90 n = 10 hosts (docs/ids90_gap_options.md §1, §3): E host + in-flow G graft at a new seed.

Each body is flow 7655 (IDS-86 fresh host r20425: grid -> GA Neurons -> focused graft, strata_v1)
VERBATIM, only `seed` changes. The name follows base_name(7655) with -r{seed}, so the width table's
fresh-seed lookup ('IDS86-G-%-r{seed}', not '-src') picks it up once the seed is in its SEEDS/FRESH.

Validated before anything is posted:
	- KNOWN_PARAMS (every key registered),
	- check_graft_phase on worker ABI 34 with the 3 phases,
	- exactly 3 experiments (grid_search, ga_neurons, graft), same phase list as 7655 in the DB,
	- params == 7655's params except `seed`.
--post: POST /api/flows, PATCH {"status": "queued"}, then COUNT(experiments) in the read-only DB
(!= 3 stops). A name already posted (any status but cancelled) is skipped.

	python scripts/ids90_queue_host.py --seed 20426            # dry run
	python scripts/ids90_queue_host.py --seed 20426 --post     # POST + queue
"""

import argparse
import json
import sqlite3
import ssl
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_queue_graft_flows import GRAFT_EXP, HOST_EXPS, base_name  # noqa: E402

DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
API = "https://localhost:3000/api/flows"  # dashboard serves TLS (self-signed, local only)
TEMPLATE_FLOW = 7655
WORKER_ABI = 34
NEW_SEEDS = (20426, 20427, 20428, 20429, 20430)


def template_flow() -> tuple:
	with sqlite3.connect(DB_URI, uri=True) as c:
		name, cfg = c.execute("select name, config_json from flows where id=?", (TEMPLATE_FLOW,)).fetchone()
		phases = [r[0] for r in c.execute("select phase_type from experiments where flow_id=? order by sequence_order", (TEMPLATE_FLOW,))]
	cfg = json.loads(cfg)  # WNN-12 phase 2
	return name, cfg["template"], cfg["params"], phases


def host_body(seed: int) -> tuple:
	name, template, params, phases = template_flow()
	p = {**params, "seed": seed}
	b = {"name": base_name(name, seed), "config": {"template": template, "params": p}, "experiments": HOST_EXPS + [GRAFT_EXP]}
	return b, params, phases


def validate(b: dict, src_params: dict, src_phases: list, seed: int) -> str:
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown}")
	phases = [e["phase_type"] for e in b["experiments"]]
	if phases != src_phases or len(phases) != 3:
		raise ValueError(f"phases {phases} != template {src_phases}")
	check_graft_phase(params, phases, WORKER_ABI)
	diff = sorted(k for k in set(params) | set(src_params) if params.get(k) != src_params.get(k))
	if diff != ["seed"] or params["seed"] != seed:
		raise ValueError(f"params differ from {TEMPLATE_FLOW} by {diff}, expected exactly ['seed']")
	return (f"OK  {b['name']}: experiments={phases} diff-vs-{TEMPLATE_FLOW}={diff} seed={seed} "
		f"map={params.get('ids_graft_strata_map')} split={params.get('ids_split')} (KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI})")


def _ctx() -> ssl.SSLContext:
	ctx = ssl.create_default_context()
	ctx.check_hostname = False
	ctx.verify_mode = ssl.CERT_NONE
	return ctx


def call(method: str, url: str, body: dict) -> dict:
	req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}, method=method)  # WNN-12 phase 2
	with urllib.request.urlopen(req, context=_ctx()) as r:
		return json.load(r)  # WNN-12 phase 2


def db_one(sql: str, args: tuple):
	with sqlite3.connect(DB_URI, uri=True) as c:
		return c.execute(sql, args).fetchone()


def post_and_queue(b: dict) -> None:
	row = db_one("select id, status from flows where name = ? and status != 'cancelled'", (b["name"],))
	if row:
		print(f"SKIP {b['name']}: already posted as flow {row[0]} ({row[1]})")
		return
	fid = call("POST", API, b).get("id")
	call("PATCH", f"{API}/{fid}", {"status": "queued"})
	n = db_one("select count(*) from experiments where flow_id = ?", (fid,))[0]
	st, cfg = db_one("select status, config_json from flows where id = ?", (fid,))
	stored = json.loads(cfg)["params"]  # WNN-12 phase 2
	same = stored == b["config"]["params"]
	print(f"POSTED {fid} {b['name']} status={st} experiments={n} stored-params==body: {same}")
	if n != 3 or st != "queued" or not same:
		raise SystemExit(f"flow {fid}: experiments={n} status={st} params-equal={same} - STOP")


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--seed", type=int, action="append", required=True, choices=NEW_SEEDS)
	ap.add_argument("--post", action="store_true")
	a = ap.parse_args()
	out = [(host_body(s), s) for s in a.seed]
	checks = [validate(b, p, ph, s) for (b, p, ph), s in out]
	for ((b, _, _), _), v in zip(out, checks):
		print(json.dumps(b) if a.post else json.dumps(b, indent=1))  # WNN-12 phase 2
		print(v)
		if a.post:
			post_and_queue(b)
	print(f"\n{len(out)} bodies validated, {'POSTED' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
