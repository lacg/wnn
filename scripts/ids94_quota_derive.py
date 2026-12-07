"""IDS-94 pre-TEST check Q (READ-ONLY, TRAIN only; docs/ids_unswt_gw_ab_transfer_prereg.md §2.3, §4.4).

Rule Q-gen, frozen in the prereg before this script was run, on the unswt T-role stratum (strata_t1 T):
	1. reachable: the feature's full-TRAIN pool holds >= N bits;
	2. binding:   a uniform draw at W_MIN, (W_MIN - A) * |pool_f| / (|src| - A), gives < N bits;
	3. rank reachable + binding features by rfgain share of the stratum's set (the IDS-89 check-0
	   statistic: SeparatingBitSelector's RF, TREES / RF_SEED, on the contrast's cut-E buckets);
	4. top 2 (ties: feature name); 5. refuse with < 2.
Per host (7600 / 7601 / 7602): the production loader on the IDS-87b G body's params, VAL dropped and
TEST replaced by two TRAIN rows right after the load. Asserts the IDS-87b pool pins and one quota dict
on all three hosts. Nothing is written to the DB.

	PYTHONPATH=src wnn/bin/python scripts/ids94_quota_derive.py > logs/ids/ids94/quota_derive.txt
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

HOSTS = (7600, 7601, 7602)
PINS = {"S": "1efdca4ec066a2ec", "T": "8d8b8faba01c8438", "U": "8f03f3d029351484"}
T_INDEX = 1
N = 2        # B3-a: round-half-up(6 * 53/209)
W_MIN = 8    # narrowest scaled T width
A = 2        # ids_graft_anchor_bits
TOP = 2


def g_params(host: int) -> dict:
	from ids87_queue_graft_flows import bodies
	return next(b["config"]["params"] for b in bodies(["G"]) if b["config"]["params"]["ids_graft_source_flow"] == host)


def load(params: dict):
	from ids86_graft_dry_run import train_only
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	return train_only(IdsEvaluatorFactory(log=print).load(IdsEvaluatorSettings.from_params(params)))


def rfgain_shares(sel, smap) -> dict:
	from sklearn.ensemble import RandomForestClassifier
	contrast, positive = sel._contrast[T_INDEX]
	idx = np.flatnonzero(contrast)
	y = positive[idx].astype(int)
	features = smap.strata[T_INDEX].feature_sets[0]
	print(f"  T contrast (TRAIN): {len(idx)} rows, positive {int(y.sum())}, benign {int((1 - y).sum())}")
	X = np.column_stack([sel._buckets(idx, f) for f in features])
	rf = RandomForestClassifier(n_estimators=sel.TREES, n_jobs=4, random_state=sel.RF_SEED).fit(X, y)
	gains = sel._split_gains(rf, features)
	tot = sum(gains.values())
	return {f: sum(g for (ff, _), g in gains.items() if ff == f) / tot for f in features}


def pools_checked(sel, smap, ds) -> tuple:
	pools = sel.pools(np.arange(len(ds.y_train_binary)))
	anchors = set(smap.anchor_bits(ds.encoder))
	for name, pool in zip(smap.names, pools):
		h = sel.pool_hash(pool | anchors)
		print(f"  pool {name}: {len(pool)} + {len(anchors)} anchors = {len(pool | anchors)} bits, hash {h} "
			f"{'MATCH' if h == PINS[name] else 'MISMATCH (pin ' + PINS[name] + ')'}")
		if h != PINS[name]:
			raise SystemExit(f"!! pool {name} does not reproduce the IDS-87b pin")
	return pools[T_INDEX], anchors


def q_gen(share: dict, pool: frozenset, anchors: set, ranges: dict) -> dict:
	src = len(pool | anchors)
	print(f"  Q-gen on T: n={N} W_min={W_MIN} a={A} |src|={src}")
	print(f"    {'feature':<18} {'pool':>4} {'E[bits]@Wmin':>12} {'reach':>6} {'binds':>6} {'share %':>8}")
	rows = []
	for f, s in share.items():
		k = sum(1 for b in pool if ranges[f][0] <= b < ranges[f][1])
		e = (W_MIN - A) * k / (src - A)
		ok = k >= N and e < N
		print(f"    {f:<18} {k:>4} {e:>12.3f} {str(k >= N):>6} {str(e < N):>6} {s * 100:>8.2f}")
		if ok:
			rows.append((-s, f))
	pick = [f for _, f in sorted(rows)[:TOP]]
	if len(pick) < TOP:
		raise SystemExit(f"!! Q-gen refuses: only {pick} qualify (prereg §2.3 step 5)")
	return {f: N for f in sorted(pick)}


def main() -> None:
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	picks = {}
	for host in HOSTS:
		print(f"\n=== host {host} (TRAIN only) ===")
		ds = load(g_params(host))
		smap = GraftStrataMap.load("strata_t1", "unsw-nb15", ("S", "T", "U"))
		sel = SeparatingBitSelector(smap, ds)
		pool, anchors = pools_checked(sel, smap, ds)
		picks[host] = q_gen(rfgain_shares(sel, smap), pool, anchors, ds.encoder.feature_bit_ranges())
		print(f"  Q-gen pick: {picks[host]}")
	if len({tuple(sorted(p.items())) for p in picks.values()}) != 1:
		raise SystemExit(f"!! Q-gen differs across hosts: {picks}")
	print(f"\nCHECK Q: PASS. ids_graft_feature_quota = [{{}}, {picks[HOSTS[0]]}, {{}}] (same on {list(HOSTS)}; pools = IDS-87b pins)")


if __name__ == "__main__":
	main()
