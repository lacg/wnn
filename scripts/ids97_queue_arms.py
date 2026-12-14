"""IDS-97 arms (prereg docs/ids97_vs15_cs100_prereg.md, Luiz 11/12/2026): exact same-seed clones of the IDS-95 E hosts
with ONE key changed each.
	VS15  (CIC-IoT)    7741 / 7748 / 7750 (r20421-23): ids_vote_share 0.02 -> 0.15
	CS100 (CICIDS2017) 7747 / 7749 / 7751 (r20421-23): max_neurons 250 -> 50 (per cluster; 2 clusters -> <= 100 total)
Same experiments as the host (grid_search -> ga_neurons, read from the DB), same template, same seed.

Validated before anything is posted (clone_validate): KNOWN_PARAMS, check_graft_phase on worker ABI 34, phases == the
host's, params == the host's except exactly the one key. --post: POST /api/flows (experiments in the body), PATCH
status=queued, then the read-only DB checks of post_and_queue (COUNT(experiments), queued, stored params == body); then
pause_requested == 0 and the stored-vs-host diff are re-checked from the DB. FIFO: queues behind IDS-96 (7752).

	PYTHONPATH=src wnn/bin/python scripts/ids97_queue_arms.py            # dry run
	PYTHONPATH=src wnn/bin/python scripts/ids97_queue_arms.py --post
"""

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids94_queue_flows import DB_URI, flow_row, phases, post_and_queue  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

WORKER_ABI = 34
# (arm, host flow, key, value, host-name token, arm-name token)
ARMS = (
	("VS15", 7741, "ids_vote_share", 0.15, "-nb02-", "-nb15-"),
	("VS15", 7748, "ids_vote_share", 0.15, "-nb02-", "-nb15-"),
	("VS15", 7750, "ids_vote_share", 0.15, "-nb02-", "-nb15-"),
	("CS100", 7747, "max_neurons", 50, "-max250-", "-max50-"),
	("CS100", 7749, "max_neurons", 50, "-max250-", "-max50-"),
	("CS100", 7751, "max_neurons", 50, "-max250-", "-max50-"),
)


def host_experiments(flow_id: int) -> list:
	with sqlite3.connect(DB_URI, uri=True) as con:
		rows = con.execute("select name, phase_type from experiments where flow_id=? order by sequence_order", (flow_id,))
		return [{"name": n, "phase_type": p, "experiment_type": "grid_search" if p == "grid_search" else "ga"} for n, p in rows]


def clone_body(host: int, key: str, value, name: str) -> dict:
	"""The host flow's template + params with one key set, the host's experiment list, under a new name."""
	_, _, template, params = flow_row(host)
	return {"name": name, "config": {"template": template, "params": {**params, key: value}},
		"experiments": host_experiments(host)}


def param_diff(a: dict, b: dict) -> list:
	return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def clone_validate(b: dict, host: int, key: str) -> str:
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown}")
	ph = [e["phase_type"] for e in b["experiments"]]
	if not ph or ph != phases(host):
		raise ValueError(f"phases {ph} != {host}'s")
	check_graft_phase(params, ph, WORKER_ABI)
	src = flow_row(host)[3]
	diff = param_diff(src, params)
	if diff != [key]:
		raise ValueError(f"{b['name']}: differs from {host} by {diff}, expected exactly [{key}]")
	return f"OK  {b['name']}: experiments={ph} diff-vs-{host}: {key} {src[key]} -> {params[key]}"


def arm_name(host: int, arm: str, old: str, new: str) -> str:
	name = flow_row(host)[0]
	if not name.startswith("IDS95-E-") or name.count(old) != 1:
		raise ValueError(f"host {host} name {name!r} lacks IDS95-E- / {old}")
	return name.replace("IDS95-E-", f"IDS97-{arm}-").replace(old, new)


def verify_stored(b: dict, host: int, key: str) -> str:
	with sqlite3.connect(DB_URI, uri=True) as con:
		fid, st, pr, cfg = con.execute("select id, status, pause_requested, config_json from flows where name=? "
			"and status != 'cancelled' order by id desc limit 1", (b["name"],)).fetchone()
		n = con.execute("select count(*) from experiments where flow_id=?", (fid,)).fetchone()[0]
	diff = param_diff(flow_row(host)[3], ry.loads(cfg)["params"])
	ok = n >= 1 and st == "queued" and not pr and len(cfg) > 1000 and diff == [key]
	line = f"{fid} {b['name']}: exps={n} status={st} pause_requested={pr} cfg_len={len(cfg)} diff-vs-{host}={diff}"
	if not ok:
		raise SystemExit(f"!! VERIFY FAILED {line}")
	return "VERIFIED " + line


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	a = ap.parse_args()
	out = [(clone_body(h, k, v, arm_name(h, arm, o, n)), h, k) for arm, h, k, v, o, n in ARMS]
	for b, h, k in out:
		print(clone_validate(b, h, k))  # every body validated before anything is posted
	if a.post:
		for b, _, _ in out:
			post_and_queue(b)
		for b, h, k in out:
			print(verify_stored(b, h, k))
	print(f"\n{len(out)} bodies, {'POSTED' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
