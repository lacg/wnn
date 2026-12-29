"""IDS-104 development flows (docs/ids104_unsw_graft.md): UNSW random_3way on the train-only top 20.

Batch "main" (default): 3 flows, seeds 20421-20423, three experiments each (grid search, GA, graft). One flow gives both
arms: its GA rows are E train-only, its graft rows are E train-only + the new graft, on the same network.
Batch "quota": the second variant, graft-only on the finished main flows (--source SEED=FLOW).

E is flow 7593's body with two keys changed: ids_feature_ranking and seed. The graft is the adopted GW graft with one
key changed: ids_graft_strata_map. The quota variant adds ids_graft_feature_quota.

DRY RUN by default: prints the bodies, the checks and the reference numbers. --post creates and queues the flows; only
with Luiz's go. Every body is checked before anything is sent; a name already posted is skipped.

	PYTHONPATH=src wnn/bin/python scripts/ids104_queue_flows.py
	PYTHONPATH=src wnn/bin/python scripts/ids104_queue_flows.py --batch quota --source 20421=<flow> [...]
"""

import argparse
import sqlite3
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_queue_graft_flows import ARMS, GRAFT_COMMON, GRAFT_EXP, HOST_EXPS  # noqa: E402  (the adopted graft procedure)
from ids94_queue_flows import DB_URI, flow_row, known, post_and_queue  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

TEMPLATE = 7593                                   # E, the adopted UNSW random recipe
GW_FLOW = 7671                                    # GW on that E
SPLIT = "random_3way"
SEEDS = (20421, 20422, 20423)
MAP = "strata_train_only_v1"
GRAFT = {**GRAFT_COMMON, **ARMS["G"], "ids_graft_strata_map": MAP}
COUNTER_QUOTA = {"ct_srv_src": 4, "ct_dst_src_ltm": 4}
QUOTA = {"ids_graft_feature_quota": [COUNTER_QUOTA, COUNTER_QUOTA]}
# seed -> (E, GW) on the legacy list; the first three are the paired seeds
REFERENCE = {20421: (7591, 7669), 20422: (7592, 7670), 20423: (7593, 7671), 20424: (7654, 7672), 20425: (7655, 7673),
	20426: (7684, 7693), 20427: (7695, 7696), 20428: (7698, 7699), 20429: (7701, 7719), 20430: (7702, 7721)}


def host_params(seed: int) -> dict:
	return {**flow_row(TEMPLATE)[3], "ids_feature_ranking": "train_only", "seed": seed}


def stem(seed: int) -> str:
	return f"unswr-desir-BINARY-2m-max250-xo_blend_cluster-rate0.25-rktrain-nb02-fixb80-encoff-cutE-r{seed}"


def main_body(seed: int) -> dict:
	return {"name": f"IDS104-ETG-{stem(seed)}", "config": {"template": flow_row(TEMPLATE)[2], "params": {**host_params(seed), **GRAFT}},
		"experiments": HOST_EXPS + [GRAFT_EXP]}


def quota_body(seed: int, source: int) -> dict:
	params = {**host_params(seed), **GRAFT, **QUOTA, "ids_graft_source_flow": source}
	return {"name": f"IDS104-TGQ-{stem(seed)}-src{source}", "config": {"template": flow_row(TEMPLATE)[2], "params": params},
		"experiments": [GRAFT_EXP]}


def differing(a: dict, b: dict) -> set:
	return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def check_source(b: dict, source: int) -> None:
	_, status, _, theirs = flow_row(source)
	if status != "completed":
		raise ValueError(f"source {source} is {status!r}, not completed")
	diff = {k for k in differing(theirs, b["config"]["params"]) if not k.startswith("ids_graft_")}
	if diff:
		raise ValueError(f"source {source} differs outside ids_graft_*: {sorted(diff)}")


def validate(b: dict, seed: int) -> str:
	"""Refuse anything but: E = 7593 + {feature list, seed}, graft = GW + {map} (+ quota, source)."""
	from wnn import accel
	from wnn.ids.feature_ranking import train_only_features
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase, resolve_graft
	params, phases = b["config"]["params"], [e["phase_type"] for e in b["experiments"]]
	known(params)
	if params["ids_split"] != SPLIT or params["seed"] != seed:
		raise ValueError(f"{b['name']}: split {params['ids_split']} / seed {params['seed']}")
	host = {k: v for k, v in params.items() if not k.startswith("ids_graft_")}
	diff = differing({**flow_row(TEMPLATE)[3], "seed": seed}, host)
	if diff != {"ids_feature_ranking"}:
		raise ValueError(f"{b['name']}: E differs from {TEMPLATE} by {sorted(diff)}")
	gw = {k: v for k, v in flow_row(GW_FLOW)[3].items() if k.startswith("ids_graft_") and k != "ids_graft_source_flow"}
	mine = {k: v for k, v in params.items() if k.startswith("ids_graft_") and k != "ids_graft_source_flow"}
	want = {"ids_graft_strata_map"} | ({"ids_graft_feature_quota"} if "ids_graft_source_flow" in params else set())
	if differing(gw, mine) != want:
		raise ValueError(f"{b['name']}: the graft differs from GW ({GW_FLOW}) by {sorted(differing(gw, mine))}")
	abi = accel.installed_abi()
	check_graft_phase(params, phases, abi)
	g = resolve_graft(params)
	m = GraftStrataMap.load(g.strata_map, "unsw-nb15")
	used = set(m.anchor_features) | {f for s in m.strata for fs in s.feature_sets for f in fs}
	outside = used - set(train_only_features("unsw-nb15", SPLIT, "top20"))
	if outside:
		raise ValueError(f"{b['name']}: the graft reads {sorted(outside)}, not in the train-only list")
	if g.source_flow is not None:
		check_source(b, g.source_flow)
	return f"OK  {b['name']}: {len(phases)} experiments {phases}, seed {seed}, map {g.strata_map}, worker ABI {abi}"


# ------------------------------------------------------------------ reference numbers

def test_cell(db, flow: int, phase: str) -> tuple:
	"""(F1, FPR, accuracy) in percent: TEST, best_f1, margin_val_cal, at the end of `phase`."""
	raw = db.execute("select t.threshold_metadata from test_summaries t join experiments e on e.id=t.experiment_id where t.flow_id=? "
		"and e.phase_type=? and t.test_point='final' and t.genome_type='best_f1'", (flow, phase)).fetchone()[0]
	m = ry.loads(raw)["margin_val_cal"]
	return tuple(100 * m[k] for k in ("f1", "fpr", "acc"))


def show_reference() -> None:
	print("\nReference, legacy list, TEST of random_3way, best_f1 at margin_val_cal (read from the database)")
	print("seed  |     E: F1   FPR    acc |    GW: F1   FPR    acc")
	with sqlite3.connect(DB_URI, uri=True) as db:
		rows = {s: test_cell(db, e, "ga_neurons") + test_cell(db, g, "graft") for s, (e, g) in REFERENCE.items()}
	line = "{:<5} | {:9.3f} {:.3f} {:.3f} | {:9.3f} {:.3f} {:.3f}"
	for s, r in rows.items():
		print(line.format(s, *r))
	for tag, seeds in (("mean3", SEEDS), ("mean", tuple(REFERENCE))):
		print(line.format(tag, *(statistics.mean(rows[s][i] for s in seeds) for i in range(6))))


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--batch", choices=("main", "quota"), default="main")
	ap.add_argument("--source", action="append", default=[], help="SEED=FLOW (batch quota): a finished main flow")
	ap.add_argument("--post", action="store_true", help="create and queue the flows (only with Luiz's go)")
	a = ap.parse_args()
	if a.batch == "main":
		out = [(main_body(s), s) for s in SEEDS]
	else:
		sources = {int(k): int(v) for k, v in (x.split("=") for x in a.source)}
		if not sources or set(sources) - set(SEEDS):
			raise SystemExit(f"--batch quota needs --source SEED=FLOW for seeds of {SEEDS}")
		out = [(quota_body(s, f), s) for s, f in sources.items()]
	checks = [validate(b, s) for b, s in out]
	for (b, _), line in zip(out, checks):
		print(ry.dumps(b))
		print(line)
	show_reference()
	if a.post:
		for b, _ in out:
			post_and_queue(b)
	print(f"\n{len(out)} bodies checked, {'POSTED' if a.post else 'DRY RUN, nothing sent'}")


if __name__ == "__main__":
	main()
