"""IDS-95 graft-only flow bodies (prereg docs/ids_cicids_ciciot_gw_transfer_prereg.md §2.3, §3, §7 B/P).

Per dataset and per completed E host (r20421-23): two graft-only flows, seed-major,
	GWx  host params VERBATIM + GW's ids_graft_* keys (IDS-88, flows 7669-7673 / 7719, read from the DB and asserted
	     identical) with exactly the §2.3 changes: strata_x1 + the derived strata names, B1-a widths / coarse widths /
	     fine W step, the q ladders and refine flags per stratum rank; ids_graft_source_flow = the host;
	RA   the same body with ids_graft_pool = anchored_random (focus control).
RW is dropped (D7). The source is each host's own GA checkpoint (GraftSourceLoader, as the worker reads it).

The §2.3 keys come from scripts/ids95_derive_strata.py's derive.yaml; they are recomputed here from its pins with the
same B1-a function and must agree. The map file must be the one that derivation wrote (sha256).

Validation of every body before anything is posted (any failure -> exit 1, nothing posted):
	- KNOWN_PARAMS; check_graft_phase on worker ABI 34 (every GraftSettings refusal incl. Σq < max_neurons);
	- exactly 1 experiment (graft); host params verbatim (= the source loader's refusal) and the host = the 7593
	  E recipe except ids_dataset / ids_feature_ranking / seed; the host's GA checkpoint loads (read-only shim);
	- graft keys vs GW differ only by the §2.3 keys (+ the source, + ids_graft_pool for RA);
	- check P: every reachable width of each stratum <= its smallest per-fold source (derive.yaml).
--post: refuses a PROVISIONAL derivation / a scratch --strata-root; POST /api/flows (experiments in the body), PATCH
status=queued, then from the read-only DB: COUNT(experiments) == 1, status queued, stored params == body. A name already
posted (any status but cancelled) is skipped. Prints `POSTED <ids>`.

	PYTHONPATH=src python scripts/ids95_queue_graft_flows.py ciciot2023_neto_subsample --hosts 7741 7748 7750 --dry-run
	PYTHONPATH=src python scripts/ids95_queue_graft_flows.py ciciot2023_neto_subsample --hosts 7741 7748 7750 --post
	# provisional dry run (scratch map written by `ids95_derive_strata.py combine ... --map-root DIR`):
	PYTHONPATH=src python scripts/ids95_queue_graft_flows.py cicids2017 --hosts 7747 --strata-root DIR --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_graft_dry_run import CHECKPOINTS, ReadOnlyDashboard  # noqa: E402
from ids86_queue_graft_flows import GRAFT_EXP  # noqa: E402
from ids94_queue_flows import API, DB_URI, call, db_one, flow_row  # noqa: E402
from ids95_derive_strata import MAP_VERSION, OUT_ROOT, b1a_keys, reachable_widths  # noqa: E402
from wnn.io import research_yaml as ry

WORKER_ABI = 34
TEMPLATE = 7593                                   # the IDS-70 E recipe the IDS-95 hosts port verbatim
HOST_CHANGED = ["ids_dataset", "ids_feature_ranking", "seed"]
GW_FLOWS = (7669, 7670, 7671, 7672, 7673, 7719)  # IDS-88 GW (unswr), the verbatim graft keys
GRAFT_PREFIX = "ids_graft_"
SOURCE_KEY = "ids_graft_source_flow"
TAGS = {"ciciot2023_neto_subsample": "ciciot", "cicids2017": "cicids"}
DEFAULT_HOSTS = {"ciciot2023_neto_subsample": (7741, 7748, 7750), "cicids2017": (7747, 7749, 7751)}
X1_KEYS = ("ids_graft_strata_map", "ids_graft_strata", "ids_graft_widths", "ids_graft_coarse_widths", "ids_graft_qs",
	"ids_graft_refine", "ids_graft_fine_step_w")
ARMS = {"GWx": {}, "RA": {"ids_graft_pool": "anchored_random"}}


def fail(msg: str) -> None:
	print(f"!! {msg}", flush=True)
	raise SystemExit(1)


# ---------------------------------------------------------------------- inputs

def gw_keys() -> dict:
	"""GW's ids_graft_* (source excluded), identical on every flown GW flow."""
	keys = [{k: v for k, v in flow_row(f)[3].items() if k.startswith(GRAFT_PREFIX) and k != SOURCE_KEY} for f in GW_FLOWS]
	if any(k != keys[0] for k in keys):
		fail(f"GW flows {GW_FLOWS} do not share one set of graft keys")
	return keys[0]


def load_derive(dataset: str, derive_path: Path, strata_root: Path) -> dict:
	if not ry.exists(derive_path):
		fail(f"no derivation {derive_path} (run ids95_derive_strata.py combine first)")
	d = ry.load(derive_path)
	if d["dataset"] != dataset:
		fail(f"{derive_path} is for {d['dataset']}, not {dataset}")
	map_file = ry.find(strata_root / MAP_VERSION / f"{dataset}.yaml")
	if map_file is None:
		fail(f"no map {strata_root / MAP_VERSION / f'{dataset}.yaml'}")
	if hashlib.sha256(map_file.read_bytes()).hexdigest() != d["map_sha256"]:
		fail(f"{map_file} is not the map the derivation wrote (sha256 differs)")
	return d


def x1_keys(d: dict) -> dict:
	"""The §2.3 keys: the derivation's, re-derived here from its pins with the same B1-a function."""
	names = [s["name"] for s in d["strata"]]
	again = b1a_keys([d["pins"][n]["source"] for n in names])
	keys = {"ids_graft_strata_map": MAP_VERSION, "ids_graft_strata": names,
		**{k: again[k] for k in X1_KEYS if k in again}}
	if {k: v for k, v in keys.items() if k in d["graft_keys"]} != d["graft_keys"]:
		fail(f"B1-a recomputed {keys} != derive.yaml {d['graft_keys']}")
	return keys


# ---------------------------------------------------------------------- bodies

def body(dataset: str, host: int, arm: str, gw: dict, x1: dict) -> dict:
	name, status, template, params = flow_row(host)
	if status != "completed":
		fail(f"host {host} is {status!r}, not completed")
	host_params = {k: v for k, v in params.items() if not k.startswith(GRAFT_PREFIX)}
	p = {**host_params, **gw, **x1, **ARMS[arm], SOURCE_KEY: host}
	return {"name": f"IDS95-{arm}-{TAGS[dataset]}-r{params['seed']}-src{host}", "config": {"template": template, "params": p},
		"experiments": [GRAFT_EXP]}


def check_host(dataset: str, host: int) -> None:
	_, _, _, params = flow_row(host)
	src = {**flow_row(TEMPLATE)[3], "seed": params.get("seed")}
	diff = sorted(k for k in set(src) | set(params) if src.get(k) != params.get(k))
	if params.get("ids_dataset") != dataset or sorted(diff) != sorted(k for k in HOST_CHANGED if k != "seed"):
		fail(f"host {host}: not the IDS-95 E recipe on {dataset} (differs from {TEMPLATE} by {diff})")


def check_source(params: dict, host: int) -> str:
	"""The worker's own source loader against a read-only DB shim: the checkpoint exists and pairs."""
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	src = GraftSourceLoader(ReadOnlyDashboard(DB_URI), CHECKPOINTS, lambda m: None).load(host, params)
	return f"checkpoint {Path(src.checkpoint_path).name} ({len(src.population)} genomes, ABI {src.worker_abi})"


def check_graft_keys(params: dict, gw: dict, x1: dict, arm: str) -> list:
	"""Graft keys vs GW differ only by the §2.3 keys (+ RA's pool); each of those holds its derived value."""
	got = {k: v for k, v in params.items() if k.startswith(GRAFT_PREFIX) and k != SOURCE_KEY}
	diff = sorted(k for k in set(got) | set(gw) if got.get(k) != gw.get(k))
	allowed = set(X1_KEYS) | set(ARMS[arm])
	if not set(diff) <= allowed or any(got.get(k) != v for k, v in {**x1, **ARMS[arm]}.items()):
		fail(f"graft keys vs GW differ by {diff}; allowed {sorted(allowed)} with the derived values")
	return diff


def check_p(g, d: dict) -> str:
	keys = {"ids_graft_widths": [list(w) for w in g.widths], "ids_graft_coarse_widths": [list(w) for w in g.coarse_widths],
		"ids_graft_refine": list(g.refine), "ids_graft_fine_step_w": g.w_step}
	out = []
	for k, name in enumerate(g.strata):
		reach, lim = reachable_widths(keys, k), d["pins"][name]["min_fold_source"]
		if max(reach) > lim:
			fail(f"check P: stratum {name} reaches width {max(reach)} > its smallest per-fold source {lim}")
		out.append(f"{name}<={max(reach)}/{lim}")
	return " ".join(out)


def validate(b: dict, dataset: str, host: int, arm: str, gw: dict, x1: dict, d: dict) -> str:
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase, resolve_graft
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		fail(f"{b['name']}: UNKNOWN PARAMS {unknown}")
	if [e["phase_type"] for e in b["experiments"]] != ["graft"]:
		fail(f"{b['name']}: expected exactly 1 graft experiment")
	check_graft_phase(params, ["graft"], WORKER_ABI)
	g = resolve_graft(params)
	check_host(dataset, host)
	src = flow_row(host)[3]
	host_diff = sorted(k for k in set(src) | set(params) if not k.startswith(GRAFT_PREFIX) and src.get(k) != params.get(k))
	if host_diff or g.source_flow != host or g.seed != src["seed"]:
		fail(f"{b['name']}: host params differ from source {host}: {host_diff}")
	diff = check_graft_keys(params, gw, x1, arm)
	return (f"OK  {b['name']}: map={g.strata_map} strata={list(g.strata)} widths={[list(w) for w in g.widths]} "
		f"coarse={[list(w) for w in g.coarse_widths]} qs={[list(q) for q in g.qs]} refine={list(g.refine)} "
		f"w_step={g.w_step} pool={g.pool} seed={g.seed} | P {check_p(g, d)} | {check_source(params, host)} | "
		f"graft-diff-vs-GW={diff} (KNOWN_PARAMS, check_graft_phase@ABI{WORKER_ABI}, verbatim host)")


# ---------------------------------------------------------------------- post

def post_and_queue(b: dict) -> tuple[int, str]:
	row = db_one("select id, status from flows where name = ? and status != 'cancelled'", (b["name"],))
	if row:
		print(f"SKIP {b['name']}: already posted as flow {row[0]} ({row[1]})")
		return row[0], "skipped"
	fid = call("POST", API, b).get("id")
	call("PATCH", f"{API}/{fid}", {"status": "queued"})
	n = db_one("select count(*) from experiments where flow_id = ?", (fid,))[0]
	st, cfg = db_one("select status, config_json from flows where id = ?", (fid,))
	same = json.loads(cfg)["params"] == b["config"]["params"]  # WNN-12 phase 2
	print(f"posted {fid} {b['name']} status={st} experiments={n} stored-params==body: {same}")
	if n != 1 or st != "queued" or not same:
		fail(f"flow {fid}: experiments={n} status={st} params-equal={same} - STOP")
	return fid, "posted"


def use_strata_root(root: Path) -> None:
	"""A scratch map root for a dry run: GraftStrataMap.load reads <root>/<version>/<dataset>.yaml (in this process only)."""
	import wnn.ids.graft_strata_map as M
	M.STRATA_ROOT = root


def main() -> None:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("dataset", choices=sorted(TAGS))
	ap.add_argument("--hosts", type=int, nargs="+", help="completed E hosts (default: the 3 IDS-95 hosts)")
	ap.add_argument("--derive", type=Path, help="derive.yaml (default: logs/ids/ids95/strata/<dataset>/derive.yaml)")
	ap.add_argument("--strata-root", type=Path, help="DRY RUN ONLY: a scratch map root (a provisional map)")
	mode = ap.add_mutually_exclusive_group(required=True)
	mode.add_argument("--dry-run", action="store_true")
	mode.add_argument("--post", action="store_true")
	ap.add_argument("--quiet", action="store_true", help="validation lines only, no bodies")
	a = ap.parse_args()
	try:
		run(a)
	except SystemExit:
		raise
	except Exception as e:  # noqa: BLE001 - a validation error is a non-zero exit, nothing posted
		fail(f"{type(e).__name__}: {e}")


def run(a) -> None:
	from wnn.ids.graft_strata_map import STRATA_ROOT
	hosts = a.hosts or list(DEFAULT_HOSTS[a.dataset])
	if a.strata_root is not None:
		if a.post:
			fail("--strata-root is for --dry-run only (a provisional map is never posted)")
		use_strata_root(a.strata_root)
	root = a.strata_root or STRATA_ROOT
	derive = a.derive or ((a.strata_root / "derive" / a.dataset / "derive.yaml") if a.strata_root else OUT_ROOT / a.dataset / "derive.yaml")
	d = load_derive(a.dataset, derive, root)
	if a.post and (d["provisional"] or sorted(d["hosts"]) != sorted(hosts) or len(hosts) != 3):
		fail(f"--post needs the final 3-host derivation of these hosts (derive hosts {d['hosts']}, provisional {d['provisional']})")
	gw, x1 = gw_keys(), x1_keys(d)
	out = [(body(a.dataset, h, arm, gw, x1), h, arm) for h in hosts for arm in ARMS]
	if len({b["name"] for b, _, _ in out}) != len(out):
		fail("duplicate body names")
	checks = [validate(b, a.dataset, h, arm, gw, x1, d) for b, h, arm in out]  # all validated before any post
	for (b, _, _), v in zip(out, checks):
		if not a.quiet:
			print(json.dumps(b) if a.post else json.dumps(b, indent=1))  # WNN-12 phase 2
		print(v)
	print(f"\n{len(out)} bodies, {len(checks)} validated ({'PROVISIONAL map ' + str(root) if a.strata_root else 'map ' + str(root)})")
	if not a.post:
		print("DRY RUN (nothing posted)")
		return
	ids = [post_and_queue(b)[0] for b, _, _ in out]
	print(f"POSTED {' '.join(str(i) for i in ids)}")


if __name__ == "__main__":
	main()
