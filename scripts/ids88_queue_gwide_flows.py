"""IDS-88 flow bodies (DRAFT prereg docs/ids88_gwide_prereg.md §2-§4): G-wide = the frozen IDS-86
focused graft with ONE change, ids_graft_strata_map strata_v1 -> strata_v2wide (one 7-feature
separating set per stratum instead of two 3-feature sets). Arm GW only: the RA/RW controls draw
from every encoded bit, never from the map's feature sets, so under strata_v2wide they would be
bit-identical to IDS-86's RA/RW flows (prereg §3) and are not re-flown.

Dry run by default: prints every POST /api/flows body and the validation result
	- KNOWN_PARAMS (every key registered),
	- check_graft_phase on worker ABI 34 (+ GraftSettings refusals),
	- verbatim vs the SOURCE flow outside ids_graft_* (what GraftSourceLoader._check_flow refuses),
	- verbatim vs the PAIRED IDS-86 G flow inside ids_graft_*: the ONLY graft key that may differ is
	  ids_graft_strata_map (and ids_graft_source_flow for the fresh seeds, whose G is in-flow).
--post is only for after Luiz has frozen the prereg, its pre-TEST checks passed, and branch
ids88-gwide is live on the worker (validation needs strata_v2wide in STRATA_MAPS: run from the
ids88-gwide tree until merged).

Batches:
	now    - 3 graft-only GW flows on the completed tuning hosts 7591-7593 (paired G = 7645/7648/7651)
	later  - 2 graft-only GW flows sourced from the completed fresh-seed IDS-86 flows
	         (default 20424=7654, 20425=7655; paired G = the graft phase of the same flow)

	python scripts/ids88_queue_gwide_flows.py                    # dry run, batch "now"
	python scripts/ids88_queue_gwide_flows.py --later            # dry run, fresh seeds (structure-only while a source runs)
	python scripts/ids88_queue_gwide_flows.py --later --source 20424=7654 --source 20425=7655
	python scripts/ids88_queue_gwide_flows.py [--later] --post   # POST (after freeze + checks + deploy)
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

DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
API = "https://localhost:3000/api/flows"  # dashboard serves TLS (self-signed, local only)
WORKER_ABI = 34  # deployed worker wheel (01/12); the ABI-32 guard needs >= 32
EXPECTED_SPLIT = "random_3way"
MAP = "strata_v2wide"
GW = {**GRAFT_COMMON, **ARMS["G"], "ids_graft_strata_map": MAP}  # the ONE change vs IDS-86 G
# seed -> (source flow, paired IDS-86 G flow). Tuning: G is a graft-only flow on the same source.
TUNING = {20421: (7591, 7645), 20422: (7592, 7648), 20423: (7593, 7651)}
# Fresh: G is the in-flow graft phase of the source itself.
FRESH_DEFAULT = {20424: 7654, 20425: 7655}
ALLOWED_GRAFT_DIFF = {"ids_graft_strata_map", "ids_graft_source_flow"}


def flow_row(flow_id: int) -> tuple:
	con = sqlite3.connect(DB_URI, uri=True)
	row = con.execute("select name, status, config_json from flows where id=?", (flow_id,)).fetchone()
	if row is None:
		raise SystemExit(f"flow {flow_id} not found")
	cfg = ry.loads(row[2])
	return row[0], row[1], cfg["template"], cfg["params"]


def stem(name: str) -> str:
	"""The host stem from 'IDS70-...' (strips an 'IDS86-G-' prefix of a fresh-seed source)."""
	return name[name.index("IDS70-"):]


def body(name: str, template: str, params: dict) -> dict:
	return {"name": name, "config": {"template": template, "params": params}, "experiments": [GRAFT_EXP]}


def gwide_body(seed: int, source: int, pair: int, posting: bool) -> tuple:
	"""Source params VERBATIM (seed included) with its ids_graft_* replaced by GW + the source pointer."""
	name, status, template, params = flow_row(source)
	if params.get("seed") != seed or params.get("ids_split") != EXPECTED_SPLIT:
		raise SystemExit(f"source {source}: seed {params.get('seed')} / split {params.get('ids_split')} != {seed} / {EXPECTED_SPLIT}")
	if status != "completed":
		if posting:
			raise SystemExit(f"source {source} is {status!r}, not completed (a graft-only flow needs its GA winners)")
		print(f"WARN source {source} is {status!r}: body validated for structure only; --post refuses until it completes")
	host = {k: v for k, v in params.items() if not k.startswith("ids_graft_")}
	p = {**host, **GW, "ids_graft_source_flow": source}
	return body(f"IDS88-GW-{stem(name)}-src{source}", template, p), pair


def batch_now(posting: bool) -> list:
	return [gwide_body(s, src, pair, posting) for s, (src, pair) in TUNING.items()]


def batch_later(sources: dict, posting: bool) -> list:
	return [gwide_body(s, src, src, posting) for s, src in sources.items()]


def validate(b: dict, pair: int) -> str:
	"""The worker's ingestion refusals + the source loader's verbatim check + the IDS-86 pairing check."""
	from wnn.ram.experiments.graft_settings import GRAFT_PREFIX
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase, resolve_graft
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown}")
	check_graft_phase(params, [e["phase_type"] for e in b["experiments"]], WORKER_ABI)
	g = resolve_graft(params)
	src = flow_row(g.source_flow)[3]
	host_keys = {k for k in set(src) | set(params) if not k.startswith(GRAFT_PREFIX)}
	diff = sorted(k for k in host_keys if src.get(k) != params.get(k))
	if diff:
		raise ValueError(f"params differ from source {g.source_flow} outside ids_graft_*: {diff}")
	g86 = flow_row(pair)[3]
	gkeys = {k for k in set(g86) | set(params) if k.startswith(GRAFT_PREFIX)}
	gdiff = sorted(k for k in gkeys if g86.get(k) != params.get(k))
	if set(gdiff) - ALLOWED_GRAFT_DIFF or "ids_graft_strata_map" not in gdiff:
		raise ValueError(f"graft keys vs IDS-86 G flow {pair} differ beyond the map: {gdiff}")
	if g86.get("ids_graft_pool") != "focused" or g86.get("ids_graft_strata_map") != "strata_v1":
		raise ValueError(f"pair {pair} is not an IDS-86 G (focused, strata_v1) flow")
	return (f"OK  {b['name']}: experiments={len(b['experiments'])} map={g.strata_map} pool={g.pool} anchors={g.anchor_bits} "
		f"source={g.source_flow} seed={g.seed} pair=G{pair} graft-diff={gdiff} "
		f"(KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI}, verbatim host, IDS-86 pairing)")


def post(b: dict) -> dict:
	req = urllib.request.Request(API, DashboardYaml.encode(b), DashboardYaml.HEADERS)
	ctx = ssl.create_default_context()
	ctx.check_hostname = False
	ctx.verify_mode = ssl.CERT_NONE
	with urllib.request.urlopen(req, context=ctx) as r:
		return ry.loads(r)


_DB = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"


def _existing_flow(name: str):
	import sqlite3
	with sqlite3.connect(_DB, uri=True) as c:
		r = c.execute("select id from flows where name = ? and status != 'cancelled'", (name,)).fetchone()
	return r[0] if r else None


def _db_experiments(flow_id) -> int:
	import sqlite3
	with sqlite3.connect(_DB, uri=True) as c:
		return c.execute("select count(*) from experiments where flow_id = ?", (flow_id,)).fetchone()[0]


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	ap.add_argument("--later", action="store_true")
	ap.add_argument("--source", action="append", default=[], help="SEED=FLOW_ID (with --later; default 20424=7654 20425=7655)")
	ap.add_argument("--quiet", action="store_true", help="validation lines only, no bodies")
	a = ap.parse_args()
	sources = {int(k): int(v) for k, v in (s.split("=") for s in a.source)} or FRESH_DEFAULT
	out = batch_later(sources, a.post) if a.later else batch_now(a.post)
	results = [validate(b, pair) for b, pair in out]  # every body validated before anything is posted
	for (b, _), v in zip(out, results):
		if not a.quiet:
			print(ry.dumps_line(b) if a.post else ry.dumps(b))
		print(v)
		if a.post:
			if _existing_flow(b["name"]) is not None:
				print(f"SKIP {b['name']}: already posted as flow {_existing_flow(b['name'])}")
				continue
			r = post(b)
			n = _db_experiments(r.get("id"))   # the POST response carries no experiments list: count in the DB
			print(f"POSTED {r.get('id')} {b['name']} experiments={n}")
			if n != 1:
				raise SystemExit(f"flow {r.get('id')} has {n} experiments (expected 1) - STOP")
	print(f"\n{len(out)} bodies, {len(results)} validated, {'POSTED' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
