"""IDS-91 flow bodies (prereg docs/ids91_e500_gw_graft_prereg.md §2-§4): the adopted unswr graft recipes
on the IDS-79 E500 hosts (max_neurons 500, flows 7639-7641), graft-only, each body paired with the same
seed's graft on the E host (max_neurons 250).

	AB500  E500 source + the IDS-89 AB graft keys (7675 / 7677 / 7679)   primary (decision arm)
	GW500  E500 source + the IDS-88 GW graft keys (7669 / 7670 / 7671)   information only

Only the host changes: body = E500 source params VERBATIM outside ids_graft_* + the paired flow's
ids_graft_* VERBATIM, with ids_graft_source_flow pointed at the E500 flow.

Dry run by default: prints every body and validates each one
	- KNOWN_PARAMS (every key registered),
	- check_graft_phase on worker ABI 34 (+ every GraftSettings refusal),
	- exactly 1 experiment (the graft phase),
	- verbatim host vs the E500 source outside ids_graft_* (what GraftSourceLoader._check_flow refuses),
	- pairing: the ids_graft_* keys differ from the paired E-host flow's by EXACTLY ids_graft_source_flow,
	  and the paired flow is the same seed's graft of the matching E host.
--post: POST /api/flows, PATCH {"status": "queued"}, then COUNT(experiments) == 1, status queued and the
stored params == the body (read-only DB). Skips a name already posted (any status but cancelled).

	python scripts/ids91_queue_e500_graft_flows.py            # dry run, 6 bodies (seed-major, AB500 then GW500)
	python scripts/ids91_queue_e500_graft_flows.py --post     # after the prereg is FROZEN
"""

import argparse
import json
import sqlite3
import ssl
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_queue_graft_flows import GRAFT_EXP  # noqa: E402

DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
API = "https://localhost:3000/api/flows"  # dashboard serves TLS (self-signed, local only)
WORKER_ABI = 34
EXPECTED_SPLIT = "random_3way"
GRAFT_PREFIX = "ids_graft_"
SOURCE_KEY = "ids_graft_source_flow"
# seed -> (E500 source, E host the paired grafts used); tuning seeds only (prereg §4)
HOSTS = {20421: (7639, 7591), 20422: (7640, 7592), 20423: (7641, 7593)}
# arm -> seed -> paired graft-on-E flow
PAIRED = {
	"AB500": {20421: 7675, 20422: 7677, 20423: 7679},
	"GW500": {20421: 7669, 20422: 7670, 20423: 7671},
}
ARMS = ("AB500", "GW500")
HOST_ONLY_DIFF = {"max_neurons"}  # E500 vs E differ by this key only (prereg §1)


def flow_row(flow_id: int) -> tuple:
	with sqlite3.connect(DB_URI, uri=True) as con:
		row = con.execute("select name, status, config_json from flows where id=?", (flow_id,)).fetchone()
	if row is None:
		raise SystemExit(f"flow {flow_id} not found")
	cfg = json.loads(row[2])  # WNN-12 phase 2
	return row[0], row[1], cfg["template"], cfg["params"]


def arm_body(arm: str, seed: int) -> tuple:
	"""E500 host params VERBATIM + the paired flow's ids_graft_* with the source re-pointed."""
	source = HOSTS[seed][0]
	name, status, template, params = flow_row(source)
	if params.get("seed") != seed or params.get("ids_split") != EXPECTED_SPLIT:
		raise SystemExit(f"source {source}: seed {params.get('seed')} / split {params.get('ids_split')} != {seed} / {EXPECTED_SPLIT}")
	if status != "completed":
		raise SystemExit(f"source {source} is {status!r}, not completed")
	paired = flow_row(PAIRED[arm][seed])[3]
	host = {k: v for k, v in params.items() if not k.startswith(GRAFT_PREFIX)}
	graft = {k: v for k, v in paired.items() if k.startswith(GRAFT_PREFIX)}
	p = {**host, **graft, SOURCE_KEY: source}
	b = {"name": f"IDS91-{arm}-{name}-src{source}", "config": {"template": template, "params": p},
		"experiments": [GRAFT_EXP]}
	return b, arm, seed


def check_pairing(params: dict, arm: str, seed: int) -> list:
	"""The paired flow is the seed's graft of the E host; graft keys differ by the source only."""
	source, e_host = HOSTS[seed]
	pair_id = PAIRED[arm][seed]
	paired = flow_row(pair_id)[3]
	if paired.get(SOURCE_KEY) != e_host or paired.get("seed") != seed:
		raise ValueError(f"pair {pair_id} is not the seed-{seed} graft of E host {e_host}")
	e_params = flow_row(e_host)[3]
	src_params = flow_row(source)[3]
	host_keys = {k for k in set(e_params) | set(src_params) if not k.startswith(GRAFT_PREFIX)}
	hdiff = {k for k in host_keys if e_params.get(k) != src_params.get(k)}
	if hdiff != HOST_ONLY_DIFF:
		raise ValueError(f"E500 {source} vs E {e_host} differ by {sorted(hdiff)}, expected {sorted(HOST_ONLY_DIFF)}")
	gkeys = {k for k in set(paired) | set(params) if k.startswith(GRAFT_PREFIX)}
	gdiff = sorted(k for k in gkeys if paired.get(k) != params.get(k))
	if gdiff != [SOURCE_KEY]:
		raise ValueError(f"graft keys vs {pair_id} differ by {gdiff}, expected exactly [{SOURCE_KEY}]")
	return gdiff


def validate(b: dict, arm: str, seed: int) -> str:
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase, resolve_graft
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown}")
	if len(b["experiments"]) != 1 or b["experiments"][0]["phase_type"] != "graft":
		raise ValueError(f"{b['name']}: expected exactly 1 graft experiment, got {b['experiments']}")
	check_graft_phase(params, [e["phase_type"] for e in b["experiments"]], WORKER_ABI)
	g = resolve_graft(params)
	source = HOSTS[seed][0]
	src = flow_row(g.source_flow)[3]
	host_keys = {k for k in set(src) | set(params) if not k.startswith(GRAFT_PREFIX)}
	diff = sorted(k for k in host_keys if src.get(k) != params.get(k))
	if diff or g.source_flow != source or params["seed"] != seed or g.seed != seed:
		raise ValueError(f"host differs from source {g.source_flow} (want {source}, seed {seed}): {diff}")
	gdiff = check_pairing(params, arm, seed)
	return (f"OK  {b['name']}: experiments=1 map={g.strata_map} max_neurons={params.get('max_neurons')} "
		f"quota={dict(g.feature_quota[1]) if g.feature_quota else None} source={g.source_flow} seed={g.seed} "
		f"pair={PAIRED[arm][seed]} graft-diff={gdiff} (KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI}, verbatim host, pairing)")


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
	same = json.loads(cfg)["params"] == b["config"]["params"]  # WNN-12 phase 2
	print(f"POSTED {fid} {b['name']} status={st} experiments={n} stored-params==body: {same}")
	if n != 1 or st != "queued" or not same:
		raise SystemExit(f"flow {fid}: experiments={n} status={st} params-equal={same} - STOP")


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	ap.add_argument("--quiet", action="store_true", help="validation lines only, no bodies")
	a = ap.parse_args()
	out = [arm_body(arm, seed) for seed in HOSTS for arm in ARMS]  # seed-major, arms interleaved
	results = [validate(*x) for x in out]  # every body validated before anything is posted
	if len({b["name"] for b, _, _ in out}) != len(out):
		raise SystemExit("duplicate body names")
	for (b, _, _), v in zip(out, results):
		if not a.quiet:
			print(json.dumps(b, indent=1))  # WNN-12 phase 2
		print(v)
		if a.post:
			post_and_queue(b)
	print(f"\n{len(out)} bodies, {len(results)} validated, {'POSTED + queued' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
