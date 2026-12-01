"""IDS-87b step 2b (TRAIN only): write strata_t1/unsw-nb15.json from the step-2a feature sets, then pin the full-TRAIN
rfgain80_v1 pools (production SeparatingBitSelector) per host: sizes, |pool ∪ anchors| and the pool hash.

	cd /Users/lacg/wnn && PYTHONPATH=.claude/worktrees/ids87-graft/src:.claude/worktrees/ids87-graft/scripts/analysis \
		nice -n 10 wnn/bin/python .claude/worktrees/ids87-graft/scripts/analysis/ids87b_pools.py [--write-map]
"""
import json
import sys

import numpy as np

import ids87b_common as C

MAP = f"{C.WT}/src/wnn/ids/graft_strata/strata_t1/unsw-nb15.json"


def write_map():
	import os
	f = json.load(open(f"{C.OUT}/features_t1.json"))
	strata = [{"name": n, "rule": {k: [v] for k, v in s["rule"].items()}, "positive": s["positive"], "negative": "benign",
		"feature_sets": [s["features"]]} for n, s in f.items()]
	os.makedirs(os.path.dirname(MAP), exist_ok=True)
	doc = {"version": "strata_t1", "dataset": "unsw-nb15",
		"source": "docs/ids87b_unswt_strata.md (IDS-87b): anchor patterns + positives from unswt TRAIN 5-fold CV OOF errors of "
			"the E winners 7600-7602; one 7-feature set per stratum by greedy forward selection (TRAIN 5-fold CV AUC, cut-E buckets). "
			"No unswt VAL or TEST.",
		"anchor_features": ["sttl", "ct_state_ttl", "dttl"], "strata": strata}
	open(MAP, "w").write(json.dumps(doc, indent="\t") + "\n")
	print("wrote", MAP)


def pins():
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	fac = C.factory()
	for flow in C.HOSTS:
		p = {**C.flow_params(flow), "ids_graft_strata_map": "strata_t1"}
		from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
		import ids57_abi_equivalence as H
		H.apply_production_env(p)
		ds = C.train_only(fac.load(IdsEvaluatorSettings.from_params({**p, **_minimal_graft()})))
		smap = GraftStrataMap.load("strata_t1", "unsw-nb15")
		anchors = set(smap.anchor_bits(ds.encoder))
		pools = SeparatingBitSelector(smap, ds).pools(np.arange(len(ds.y_train_binary)))
		ranges = ds.encoder.feature_bit_ranges()
		for st, pool in zip(smap.strata, pools):
			comp = {f: sum(1 for b in pool if a <= b < e) for f, (a, e) in ranges.items()}
			comp = {f: n for f, n in sorted(comp.items(), key=lambda kv: -kv[1]) if n}
			m = smap.member_mask(ds, smap.names.index(st.name)); pos, neg = smap.label_masks(ds, smap.names.index(st.name))
			print(f"{flow} {st.name}: TRAIN rows {int(m.sum())} ({st.positive} {int((m & pos).sum())}, benign {int((m & neg).sum())}); "
				f"pool {len(pool)} + {len(anchors)} anchors = {len(pool | anchors)} source bits; hash "
				f"{SeparatingBitSelector.pool_hash(set(pool) | anchors)}; {comp}", flush=True)


def _minimal_graft():
	"""Just enough graft keys for the loader to retain the strata rule columns (pins only; not a flow body)."""
	return {"ids_graft_strata_map": "strata_t1", "ids_graft_widths": [[20], [20], [20]], "ids_graft_qs": [[0, 32], [0, 32], [0, 32]],
		"ids_graft_fpr_margin": 0.00033, "ids_graft_select": "one_se", "ids_graft_search": "grid",
		"ids_graft_bit_rule": "rfgain80_v1", "ids_graft_replace_rule": "random_lastcopy_v1", "ids_graft_pool": "focused",
		"ids_graft_anchor_bits": 2}


if __name__ == "__main__":
	if "--write-map" in sys.argv:
		write_map()
	pins()
