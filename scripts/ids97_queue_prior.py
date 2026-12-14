"""IDS-97 RF-prior arms (prereg docs/ids97_rf_prior_prereg.md, Luiz 11/12/2026 ~18:10 EST): same-seed clones of the
IDS-95 ciciot E hosts 7741 / 7748 / 7750 (r20421-23) with the connectivity prior switched on (worker ABI 35).
	P     ids_connectivity_prior = rf_importance_train
	P48   P + 48 bits per neuron (bits_grid [48], min_bits 48, max_bits 48)   -- a COMPRESSION claim
	Pshuf ids_connectivity_prior = rf_importance_train_shuffled               -- the control
plus (Luiz 11/12/2026 ~19:05 EST "queue C-P100 too") the cicids hosts 7747 / 7749 / 7751 (r20421-23):
	CP100 ids_connectivity_prior = rf_importance_train + max_neurons 50 (per cluster, <= 100 total)  -- size claim
Validated like scripts/ids97_queue_arms.py (KNOWN_PARAMS, graft-phase check on ABI 35, host phases, params == host
except EXACTLY the declared keys), then POST /api/flows + PATCH queued + the read-only DB checks.
Refuses to post unless the live worker stack reports ABI >= 35, wheel == facade (ram_accelerator.ABI_VERSION, wnn.accel.EXPECTED_ABI):
on ABI 34 the key is unknown and the flow would silently run the uniform draw.

	PYTHONPATH=src wnn/bin/python scripts/ids97_queue_prior.py            # dry run
	PYTHONPATH=src wnn/bin/python scripts/ids97_queue_prior.py --post
"""

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids94_queue_flows import DB_URI, flow_row, phases, post_and_queue  # noqa: E402
from ids97_queue_arms import clone_body, param_diff  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

WORKER_ABI = 35
HOSTS = (7741, 7748, 7750)
CICIDS_HOSTS = (7747, 7749, 7751)
PRIOR = "ids_connectivity_prior"
BITS48 = {"bits_grid": [48], "min_bits": 48, "max_bits": 48}
# arm -> (changed keys, name tokens host -> arm)
ARMS = {
	"P": ({PRIOR: "rf_importance_train"}, ()),
	"P48": ({PRIOR: "rf_importance_train", **BITS48}, (("-fixb80-", "-fixb48-"),)),
	"Pshuf": ({PRIOR: "rf_importance_train_shuffled"}, ()),
}
CICIDS_ARMS = {
	"CP100": ({PRIOR: "rf_importance_train", "max_neurons": 50}, (("-max250-", "-max50-"),)),
}


def arm_name(host: int, arm: str, tokens: tuple) -> str:
	name = flow_row(host)[0]
	if not name.startswith(("IDS95-E-ciciot-", "IDS95-E-cicids-")):
		raise ValueError(f"host {host} name {name!r} is not an IDS95-E ciciot / cicids host")
	name = name.replace("IDS95-E-", f"IDS97-{arm}-")
	for old, new in tokens:
		if name.count(old) != 1:
			raise ValueError(f"host {host} name lacks {old}")
		name = name.replace(old, new)
	return name


def multi_body(host: int, keys: dict, name: str) -> dict:
	b = clone_body(host, PRIOR, keys[PRIOR], name)
	b["config"]["params"].update(keys)
	return b


def validate(b: dict, host: int, keys: dict) -> str:
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown} (is the ABI-35 Python live?)")
	ph = [e["phase_type"] for e in b["experiments"]]
	if not ph or ph != phases(host):
		raise ValueError(f"phases {ph} != {host}'s")
	check_graft_phase(params, ph, WORKER_ABI)
	src = flow_row(host)[3]
	diff = param_diff(src, params)
	if diff != sorted(keys):
		raise ValueError(f"{b['name']}: differs from {host} by {diff}, expected {sorted(keys)}")
	return f"OK  {b['name']}: experiments={ph} diff-vs-{host}: " + ", ".join(f"{k} {src.get(k)} -> {params[k]}" for k in diff)


def require_abi35() -> str:
	"""The live stack must carry the prior: wheel ABI == the facade's EXPECTED_ABI, at or after 35 (deploy-1212 lands
	worker ABI 36 = 35 + the flag-off WNN-15 b reward refine; on ABI 34 the key is unknown -> silently uniform)."""
	import ram_accelerator as a
	import wnn.accel as f
	if int(a.ABI_VERSION) != int(f.EXPECTED_ABI) or int(a.ABI_VERSION) < WORKER_ABI:
		raise SystemExit(f"!! refusing to post: ram_accelerator ABI {a.ABI_VERSION}, wnn.accel EXPECTED_ABI {f.EXPECTED_ABI} "
		                 f"(need equal and >= {WORKER_ABI})")
	return f"ABI {a.ABI_VERSION}/{f.EXPECTED_ABI}"


def verify_stored(b: dict, host: int, keys: dict) -> str:
	with sqlite3.connect(DB_URI, uri=True) as con:
		fid, st, pr, cfg = con.execute("select id, status, pause_requested, config_json from flows where name=? "
			"and status != 'cancelled' order by id desc limit 1", (b["name"],)).fetchone()
		n = con.execute("select count(*) from experiments where flow_id=?", (fid,)).fetchone()[0]
	diff = param_diff(flow_row(host)[3], ry.loads(cfg)["params"])
	ok = n >= 1 and st == "queued" and not pr and len(cfg) > 1000 and diff == sorted(keys)
	line = f"{fid} {b['name']}: exps={n} status={st} pause_requested={pr} diff-vs-{host}={diff}"
	if not ok:
		raise SystemExit(f"!! VERIFY FAILED {line}")
	return "VERIFIED " + line


def bodies() -> list:
	"""Seed-major: s1 P, P48, Pshuf; then s2; then s3; then cicids CP100 s1..s3."""
	out = []
	for hosts, arms in ((HOSTS, ARMS), (CICIDS_HOSTS, CICIDS_ARMS)):
		for h in hosts:
			for arm, (keys, tokens) in arms.items():
				out.append((multi_body(h, keys, arm_name(h, arm, tokens)), h, keys))
	return out


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	a = ap.parse_args()
	out = bodies()
	for b, h, k in out:
		print(validate(b, h, k))
	if a.post:
		print(require_abi35())
		for b, _, _ in out:
			post_and_queue(b)
		for b, h, k in out:
			print(verify_stored(b, h, k))
	print(f"\n{len(out)} bodies, {'POSTED' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
