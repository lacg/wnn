"""IDS-89 flow bodies (prereg docs/ids89_t_graft_prereg.md §2-§4): the two T-stratum graft levers
on top of the adopted unswr recipe GW (IDS-88, strata_v2wide), graft-only on the IDS-88 sources,
each body paired with the same seed's GW flow.

	A   (a) T width ladder [32,48,64,80] + S floor 56 (flow params only)
	AB  (a) + (b) ids_graft_feature_quota T {ct_srv_dst: 6, ct_src_dport_ltm: 6}
	B   (b) alone — NOT flown in IDS-89 (prereg §3, §6 step 4); kept only so a follow-up prereg can dry-run it

Dry run by default: prints every POST /api/flows body and validates each one
	- KNOWN_PARAMS (every key registered),
	- check_graft_phase on worker ABI 34 (+ every GraftSettings refusal, incl. the quota's),
	- exactly 1 experiment (the graft phase),
	- verbatim host vs the SOURCE flow outside ids_graft_* (what GraftSourceLoader._check_flow refuses),
	- pairing vs the same seed's IDS-88 GW flow: the ids_graft_* keys differ EXACTLY by the arm's keys,
	  the GW flow is a strata_v2wide focused graft of the same source, and the seed matches.
--post only after Luiz has frozen the prereg, its pre-TEST checks passed, and branch ids89-t-graft
is live on the worker. --post skips a name already posted (any status but cancelled) and counts each
new flow's experiments in the DB (the POST response carries none); != 1 stops the batch.

	python scripts/ids89_queue_t_graft_flows.py                  # dry run, arms A + AB, 10 bodies
	python scripts/ids89_queue_t_graft_flows.py --arm B          # dry run, the deferred B arm
	python scripts/ids89_queue_t_graft_flows.py --post           # POST (after freeze + checks + deploy)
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
# seed -> (source flow, paired IDS-88 GW flow); tuning r20421-23, fresh r20424-25
PAIRS = {20421: (7591, 7669), 20422: (7592, 7670), 20423: (7593, 7671), 20424: (7654, 7672), 20425: (7655, 7673)}
FRESH = (20424, 20425)

S_LADDER = [56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160]
LEVER_A = {"ids_graft_widths": [S_LADDER, [32, 48, 64, 80]], "ids_graft_coarse_widths": [[56, 80, 120, 160], [32, 48, 64, 80]]}
LEVER_B = {"ids_graft_feature_quota": [{}, {"ct_srv_dst": 6, "ct_src_dport_ltm": 6}]}
ARMS = {"A": LEVER_A, "AB": {**LEVER_A, **LEVER_B}, "B": LEVER_B}
DEFAULT_ARMS = ("A", "AB")


def flow_row(flow_id: int) -> tuple:
	with sqlite3.connect(DB_URI, uri=True) as con:
		row = con.execute("select name, status, config_json from flows where id=?", (flow_id,)).fetchone()
	if row is None:
		raise SystemExit(f"flow {flow_id} not found")
	cfg = json.loads(row[2])  # WNN-12 phase 2
	return row[0], row[1], cfg["template"], cfg["params"]


def stem(name: str) -> str:
	return name[name.index("IDS70-"):]


def arm_body(arm: str, seed: int, posting: bool) -> tuple:
	"""Source host params VERBATIM + the paired GW flow's ids_graft_* + the arm's keys."""
	source, pair = PAIRS[seed]
	name, status, template, params = flow_row(source)
	if params.get("seed") != seed or params.get("ids_split") != EXPECTED_SPLIT:
		raise SystemExit(f"source {source}: seed {params.get('seed')} / split {params.get('ids_split')} != {seed} / {EXPECTED_SPLIT}")
	if status != "completed":
		raise SystemExit(f"source {source} is {status!r}, not completed")
	gw = flow_row(pair)[3]
	host = {k: v for k, v in params.items() if not k.startswith(GRAFT_PREFIX)}
	graft = {k: v for k, v in gw.items() if k.startswith(GRAFT_PREFIX)}
	p = {**host, **graft, **ARMS[arm]}
	b = {"name": f"IDS89-{arm}-{stem(name)}-src{source}", "config": {"template": template, "params": p},
		"experiments": [GRAFT_EXP]}
	return b, arm, seed


def validate(b: dict, arm: str, seed: int) -> str:
	from wnn.ids.graft_strata_map import GraftStrataMap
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
	source, pair = PAIRS[seed]
	src = flow_row(g.source_flow)[3]
	host_keys = {k for k in set(src) | set(params) if not k.startswith(GRAFT_PREFIX)}
	diff = sorted(k for k in host_keys if src.get(k) != params.get(k))
	if diff or g.source_flow != source or params["seed"] != seed or g.seed != seed:
		raise ValueError(f"host differs from source {g.source_flow} (want {source}, seed {seed}): {diff}")
	gw = flow_row(pair)[3]
	if gw.get("ids_graft_strata_map") != "strata_v2wide" or gw.get("ids_graft_pool") != "focused" \
			or gw.get("ids_graft_source_flow") != source or gw.get("seed") != seed:
		raise ValueError(f"pair {pair} is not the seed-{seed} GW (strata_v2wide focused) graft of source {source}")
	gkeys = {k for k in set(gw) | set(params) if k.startswith(GRAFT_PREFIX)}
	gdiff = sorted(k for k in gkeys if gw.get(k) != params.get(k))
	if gdiff != sorted(ARMS[arm]):
		raise ValueError(f"graft keys vs GW {pair} differ by {gdiff}, arm {arm} changes exactly {sorted(ARMS[arm])}")
	if g.feature_quota:
		t = GraftStrataMap.load(g.strata_map, "unsw-nb15").strata[1]
		if not all({f for f, _ in g.feature_quota[1]} <= set(fs) for fs in t.feature_sets):
			raise ValueError(f"quota features {g.feature_quota[1]} are not in every T separating set")
	return (f"OK  {b['name']}: experiments={len(b['experiments'])} map={g.strata_map} T-widths={sorted(set(g.widths[1]))} "
		f"S-coarse={list(g.coarse_widths[0])} quota={dict(g.feature_quota[1]) if g.feature_quota else None} "
		f"source={g.source_flow} seed={g.seed} pair=GW{pair} graft-diff={gdiff} "
		f"(KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI}, verbatim host, GW pairing)")


def post(b: dict) -> dict:
	req = urllib.request.Request(API, json.dumps(b).encode(), {"Content-Type": "application/json"})  # WNN-12 phase 2
	ctx = ssl.create_default_context()
	ctx.check_hostname = False
	ctx.verify_mode = ssl.CERT_NONE
	with urllib.request.urlopen(req, context=ctx) as r:
		return json.load(r)  # WNN-12 phase 2


def existing_flow(name: str):
	with sqlite3.connect(DB_URI, uri=True) as c:
		r = c.execute("select id from flows where name = ? and status != 'cancelled'", (name,)).fetchone()
	return r[0] if r else None


def db_experiments(flow_id) -> int:
	with sqlite3.connect(DB_URI, uri=True) as c:
		return c.execute("select count(*) from experiments where flow_id = ?", (flow_id,)).fetchone()[0]


def bodies(arms, posting: bool, seeds=None) -> list:
	"""Tuning seeds first, then fresh; arms interleaved per seed (the queue order of prereg §7)."""
	return [arm_body(arm, seed, posting) for seed in (seeds or PAIRS) for arm in arms]


def add_pairs(specs: list) -> list:
	"""--pair SEED=SOURCE:GW (IDS-90 n=10 hosts r20426-30): register that seed's host + its posted GW graft."""
	seeds = []
	for spec in specs:
		seed, rest = spec.split("=")
		source, gw = rest.split(":")
		PAIRS[int(seed)] = (int(source), int(gw))
		seeds.append(int(seed))
	return seeds


def queue(flow_id: int) -> None:
	"""POST leaves a flow 'pending'; the worker only claims 'queued' (CLAUDE.md Rule 2)."""
	req = urllib.request.Request(f"{API}/{flow_id}", json.dumps({"status": "queued"}).encode(),  # WNN-12 phase 2
		{"Content-Type": "application/json"}, method="PATCH")
	ctx = ssl.create_default_context()
	ctx.check_hostname = False
	ctx.verify_mode = ssl.CERT_NONE
	with urllib.request.urlopen(req, context=ctx) as r:
		r.read()


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	ap.add_argument("--arm", action="append", choices=sorted(ARMS), help=f"default {list(DEFAULT_ARMS)}")
	ap.add_argument("--quiet", action="store_true", help="validation lines only, no bodies")
	ap.add_argument("--pair", action="append", default=[], help="SEED=SOURCE:GW, e.g. 20426=7684:7693 (only these seeds)")
	a = ap.parse_args()
	out = bodies(tuple(a.arm or DEFAULT_ARMS), a.post, add_pairs(a.pair))
	results = [validate(*x) for x in out]  # every body validated before anything is posted
	if len({b["name"] for b, _, _ in out}) != len(out):
		raise SystemExit("duplicate body names")
	for (b, _, _), v in zip(out, results):
		if not a.quiet:
			print(json.dumps(b) if a.post else json.dumps(b, indent=1))  # WNN-12 phase 2
		print(v)
		if a.post:
			fid = existing_flow(b["name"])
			if fid is not None:
				print(f"SKIP {b['name']}: already posted as flow {fid}")
				continue
			r = post(b)
			n = db_experiments(r.get("id"))  # the POST response carries no experiments list: count in the DB
			if n != 1:
				raise SystemExit(f"flow {r.get('id')} has {n} experiments (expected 1) - STOP")
			queue(r.get("id"))
			print(f"POSTED {r.get('id')} {b['name']} experiments={n} queued")
	print(f"\n{len(out)} bodies, {len(results)} validated, {'POSTED' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
