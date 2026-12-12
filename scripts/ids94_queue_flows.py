"""IDS-94 flow bodies (prereg docs/ids_unswt_gw_ab_transfer_prereg.md §2, §4.2; FROZEN 06/12/2026).

Batch 1 (`--batch 1`):
	H24, H25  pure unswt E hosts = flow 7600's body VERBATIM except `seed` (2 experiments: grid -> GA Neurons),
	          named like the E recipe (IDS73-unswt-...-cutE-r{seed}) so the unswt tables find them;
	ABt, At   graft-only on 7600 / 7601 / 7602 (r20421-23).
Batch 2 (`--batch 2 --host 20424=<flow> --host 20425=<flow>`, after both hosts complete):
	G, RA, RW (IDS-87b Amendment 1, bodies from scripts/ids87_queue_graft_flows.py) and ABt, At on each new host.

Arm bodies = the paired IDS-87b G body (source + seed the same) with EXACTLY the arm's ids_graft_* keys
changed (§2.2; B1-a-scaled ladder + S floor, and for ABt the Q-gen quota of check Q,
logs/ids/ids94/quota_derive.txt). Validation before anything is posted:
	- KNOWN_PARAMS, check_graft_phase on worker ABI 34 (every GraftSettings refusal incl. the quota's);
	- hosts: params == 7600's except `seed`, phases == 7600's (2);
	- grafts: 1 graft experiment, host params verbatim vs the source, graft keys vs the paired G body differ
	  by exactly the arm's keys; for 7600-7602 the reconstructed G body equals the flown G (7656/7659/7662).
--post: POST /api/flows (experiments in the body), PATCH status=queued, then from the read-only DB:
COUNT(experiments), status == queued, stored params == body. Any mismatch stops the batch. A name already
posted (any status but cancelled) is skipped.

	PYTHONPATH=src wnn/bin/python scripts/ids94_queue_flows.py --batch 1            # dry run
	PYTHONPATH=src wnn/bin/python scripts/ids94_queue_flows.py --batch 1 --post
"""

import argparse
import json
import sqlite3
import ssl
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_queue_graft_flows import GRAFT_EXP, HOST_EXPS  # noqa: E402
from ids87_queue_graft_flows import graft_only  # noqa: E402

DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
API = "https://localhost:3000/api/flows"  # dashboard serves TLS (self-signed, local only)
WORKER_ABI = 34
GRAFT_PREFIX = "ids_graft_"
TEMPLATE_HOST = 7600
HOSTS = {20421: 7600, 20422: 7601, 20423: 7602}  # adopted unswt E (IDS-73 cut E, dedupe on)
FLOWN_G = {7600: 7656, 7601: 7659, 7602: 7662}     # IDS-87b G (n = 3)
NEW_SEEDS = (20424, 20425)

S_LADDER = [19, 22, 24, 27, 30, 32, 35, 38, 41, 43, 46, 49, 51, 54]  # B1-a(74/219) of AB's [56..160 step 8]
T_LADDER = [8, 12, 16, 20]                                             # B1-a(53/209) of AB's [32, 48, 64, 80]
LEVER_A = {"ids_graft_widths": [S_LADDER, T_LADDER, [14]], "ids_graft_coarse_widths": [[19, 27, 41, 54], T_LADDER, [14]]}
QUOTA = {"ids_graft_feature_quota": [{}, {"ct_src_dport_ltm": 2, "ct_srv_dst": 2}, {}]}  # check Q (Q-gen + B3-a), 06/12
ARMS = {"ABt": {**LEVER_A, **QUOTA}, "At": LEVER_A}


def flow_row(flow_id: int) -> tuple:
	with sqlite3.connect(DB_URI, uri=True) as con:
		row = con.execute("select name, status, config_json from flows where id=?", (flow_id,)).fetchone()
	if row is None:
		raise SystemExit(f"flow {flow_id} not found")
	cfg = json.loads(row[2])  # WNN-12 phase 2
	return row[0], row[1], cfg["template"], cfg["params"]


def phases(flow_id: int) -> list:
	with sqlite3.connect(DB_URI, uri=True) as con:
		return [r[0] for r in con.execute("select phase_type from experiments where flow_id=? order by sequence_order", (flow_id,))]


def host_body(seed: int) -> dict:
	name, _, template, params = flow_row(TEMPLATE_HOST)
	return {"name": name.replace("-r20421", f"-r{seed}"), "config": {"template": template, "params": {**params, "seed": seed}},
		"experiments": HOST_EXPS}


def g_body(source: int) -> dict:
	name, status, template, params = flow_row(source)
	if status != "completed":
		raise SystemExit(f"source {source} is {status!r}, not completed")
	return graft_only(name, template, params, source, "G")


def arm_body(arm: str, source: int) -> dict:
	"""IDS-87b G/RA/RW: ids87 graft_only verbatim. ABt/At: the paired G body + the arm's keys."""
	if arm in ("G", "RA", "RW"):
		name, _, template, params = flow_row(source)
		return graft_only(name, template, params, source, arm)
	g = g_body(source)
	p = {**g["config"]["params"], **ARMS[arm]}
	stem = g["name"].split("-", 2)[2]  # drop 'IDS87b-G-'
	return {"name": f"IDS94-{arm}-{stem}", "config": {"template": g["config"]["template"], "params": p}, "experiments": [GRAFT_EXP]}


def known(params: dict) -> None:
	from wnn.ram.experiments.params import KNOWN_PARAMS
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown}")


def validate_host(b: dict, seed: int) -> str:
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase
	params = b["config"]["params"]
	known(params)
	src = flow_row(TEMPLATE_HOST)[3]
	ph = [e["phase_type"] for e in b["experiments"]]
	if ph != phases(TEMPLATE_HOST) or len(ph) != 2:
		raise ValueError(f"{b['name']}: phases {ph} != {TEMPLATE_HOST}'s")
	check_graft_phase(params, ph, WORKER_ABI)
	diff = sorted(k for k in set(params) | set(src) if params.get(k) != src.get(k))
	if diff != ["seed"] or params["seed"] != seed:
		raise ValueError(f"{b['name']}: differs from {TEMPLATE_HOST} by {diff}, expected exactly ['seed']")
	return f"OK  {b['name']}: experiments={ph} diff-vs-{TEMPLATE_HOST}={diff} seed={seed} (KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI})"


def validate_graft(b: dict, arm: str, source: int) -> str:
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase, resolve_graft
	params = b["config"]["params"]
	known(params)
	if [e["phase_type"] for e in b["experiments"]] != ["graft"]:
		raise ValueError(f"{b['name']}: expected exactly 1 graft experiment")
	check_graft_phase(params, ["graft"], WORKER_ABI)
	g = resolve_graft(params)
	src = flow_row(source)[3]
	host_diff = sorted(k for k in set(src) | set(params) if not k.startswith(GRAFT_PREFIX) and src.get(k) != params.get(k))
	if host_diff or g.source_flow != source or g.seed != src["seed"]:
		raise ValueError(f"{b['name']}: host differs from source {source}: {host_diff}")
	gp = g_body(source)["config"]["params"]
	if source in FLOWN_G and flow_row(FLOWN_G[source])[3] != gp:
		raise ValueError(f"reconstructed G body != flown G {FLOWN_G[source]}")
	gdiff = sorted(k for k in set(gp) | set(params) if k.startswith(GRAFT_PREFIX) and gp.get(k) != params.get(k))
	want = sorted(ARMS[arm]) if arm in ARMS else (["ids_graft_anchor_bits", "ids_graft_pool"] if arm == "RW" else
		(["ids_graft_pool"] if arm == "RA" else []))
	if gdiff != want:
		raise ValueError(f"{b['name']}: graft keys vs G differ by {gdiff}, arm {arm} changes exactly {want}")
	return (f"OK  {b['name']}: map={g.strata_map} widths={[sorted(set(w)) for w in g.widths]} coarse={[list(c) for c in g.coarse_widths]} "
		f"quota={[dict(q) for q in g.feature_quota] if g.feature_quota else None} pool={g.pool} source={source} seed={g.seed} "
		f"graft-diff-vs-G={gdiff} (KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI}, verbatim host)")


def batch(n: int, new_hosts: dict) -> list:
	"""[(body, validation-thunk)] in posting (= FIFO) order."""
	if n == 1:
		out = [(host_body(s), ("host", s)) for s in NEW_SEEDS]
		return out + [(arm_body(arm, src), (arm, src)) for src in HOSTS.values() for arm in ("ABt", "At")]
	if sorted(new_hosts) != list(NEW_SEEDS):
		raise SystemExit(f"--batch 2 needs --host for {NEW_SEEDS}")
	out = []
	for seed in NEW_SEEDS:
		src = new_hosts[seed]
		name, status, _, params = flow_row(src)
		if status != "completed" or params.get("seed") != seed or name != host_body(seed)["name"]:
			raise SystemExit(f"host {src} ({name}, {status}, seed {params.get('seed')}) is not the completed r{seed} IDS-94 host")
		out += [(arm_body(arm, src), (arm, src)) for arm in ("G", "RA", "RW", "ABt", "At")]
	return out


def validate(b: dict, tag: tuple) -> str:
	return validate_host(b, tag[1]) if tag[0] == "host" else validate_graft(b, tag[0], tag[1])


def _ctx() -> ssl.SSLContext:
	ctx = ssl.create_default_context()
	ctx.check_hostname = False
	ctx.verify_mode = ssl.CERT_NONE
	return ctx


def call(method: str, url: str, body: dict) -> dict:
	req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}, method=method)  # WNN-12 phase 2
	with urllib.request.urlopen(req, context=_ctx()) as r:
		raw = r.read()
	return json.loads(raw) if raw else {}  # WNN-12 phase 2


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
	if n != len(b["experiments"]) or st != "queued" or not same:
		raise SystemExit(f"!! flow {fid}: experiments={n} status={st} params-equal={same} - STOP")


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--batch", type=int, choices=(1, 2), required=True)
	ap.add_argument("--host", action="append", default=[], help="SEED=FLOW for batch 2, e.g. 20424=7723")
	ap.add_argument("--post", action="store_true")
	ap.add_argument("--quiet", action="store_true", help="validation lines only, no bodies")
	a = ap.parse_args()
	new_hosts = {int(k): int(v) for k, v in (h.split("=") for h in a.host)}
	out = batch(a.batch, new_hosts)
	checks = [validate(b, tag) for b, tag in out]  # every body validated before anything is posted
	if len({b["name"] for b, _ in out}) != len(out):
		raise SystemExit("duplicate body names")
	for (b, _), v in zip(out, checks):
		if not a.quiet:
			print(json.dumps(b) if a.post else json.dumps(b, indent=1))  # WNN-12 phase 2
		print(v)
	if a.post:
		for b, _ in out:
			post_and_queue(b)
	print(f"\n{len(out)} bodies, {len(checks)} validated, {'POSTED' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
