"""IDS-89 TRAIN-only pre-check (INFORMATION ONLY; docs/ids89_t_graft_prereg.md §5 check 0).

READ-ONLY, CPU, TRAIN rows only (VAL and TEST never loaded into any model here). On the unswr
random_3way TRAIN partition (the host params of 7591, through the production loader):

	1. stratum T (sttl 254 & ct_state_ttl 2): Fuzzers / benign row counts;
	2. per-feature rfgain80_v1 gain share of the strata_v2wide T set (which T features separate);
	3. the full-TRAIN T pool per feature (what a quota can draw from) and, per T width of the
	   IDS-89 ladder, the expected count of ct_srv_dst / ct_src_dport_ltm bits in a UNIFORM draw
	   (hypergeometric mean) vs the quota;
	4. resolution probe: 5-fold stratified CV (on TRAIN T rows) of a 100-tree RF that sees ONLY the
	   two count features, each cut at its top-k pool bits by gain (k = 1, 2, 4, 6, all), vs all
	   7 features at full resolution. Reports CV ROC-AUC and Fuzzers recall at within-T benign FPR
	   1 % / 5 %: how many cuts of the count features carry their separation.

None of this is a tuning number for the flows: the quota and ladder are fixed in the prereg.

	PYTHONPATH=src python scripts/ids89_train_precheck.py > logs/ids/ids89/train_precheck.txt
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

COUNT = ("ct_srv_dst", "ct_src_dport_ltm")
T_LADDER = (32, 48, 64, 80)
QUOTA = 6
SOURCE_FLOW = 7591


def load():
	from ids88_queue_gwide_flows import flow_row
	from ids86_graft_dry_run import train_only
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	params = {k: v for k, v in flow_row(SOURCE_FLOW)[3].items() if not k.startswith("ids_graft_")}
	params.update({"ids_graft_strata_map": "strata_v2wide", "ids_graft_widths": [[80], [80]],
		"ids_graft_qs": [[0, 32], [0, 32]], "ids_graft_fpr_margin": 0.00033})
	s = IdsEvaluatorSettings.from_params(params)
	return train_only(IdsEvaluatorFactory(log=print).load(s))


def recall_at(y, p, fpr):
	neg = np.sort(p[y == 0])[::-1]
	thr = neg[int(np.floor(fpr * len(neg)))] if len(neg) else 1.0
	return float((p[y == 1] > thr).mean())


def cv_probe(X, y, label):
	from sklearn.ensemble import RandomForestClassifier
	from sklearn.metrics import roc_auc_score
	from sklearn.model_selection import StratifiedKFold
	p = np.zeros(len(y))
	for tr, te in StratifiedKFold(5, shuffle=True, random_state=20421).split(X, y):
		rf = RandomForestClassifier(n_estimators=100, n_jobs=4, random_state=20421, min_samples_leaf=5).fit(X[tr], y[tr])
		p[te] = rf.predict_proba(X[te])[:, 1]
	print(f"  {label:<44} AUC {roc_auc_score(y, p):.4f}  recall@FPR1% {recall_at(y, p, 0.01):.4f}  "
		f"recall@FPR5% {recall_at(y, p, 0.05):.4f}")


def main() -> None:
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	ds = load()
	smap = GraftStrataMap.load("strata_v2wide", "unsw-nb15", ("S", "T"))
	sel = SeparatingBitSelector(smap, ds)
	contrast, positive = sel._contrast[1]
	idx = np.flatnonzero(contrast)
	y = positive[idx].astype(int)
	print(f"\n1. stratum T TRAIN contrast: {len(idx)} rows, Fuzzers {int(y.sum())}, benign {int((1 - y).sum())}")

	features = smap.strata[1].feature_sets[0]
	from sklearn.ensemble import RandomForestClassifier
	X = np.column_stack([sel._buckets(idx, f) for f in features])
	rf = RandomForestClassifier(n_estimators=sel.TREES, n_jobs=4, random_state=sel.RF_SEED).fit(X, y)
	gains = sel._split_gains(rf, features)
	tot = sum(gains.values())
	share = {f: sum(g for (ff, _), g in gains.items() if ff == f) / tot for f in features}
	print("\n2. rfgain share in T (strata_v2wide T set, full TRAIN):")
	for f, v in sorted(share.items(), key=lambda kv: -kv[1]):
		print(f"  {f:<18} {v * 100:6.2f} %")

	pool = sel.pools(np.arange(len(ds.y_train_binary)))[1]
	anchors = set(smap.anchor_bits(ds.encoder))
	ranges = ds.encoder.feature_bit_ranges()
	src = len(pool | anchors)
	print(f"\n3. full-TRAIN T pool: {len(pool)} separating + {len(anchors)} anchors = {src} source bits")
	per = {f: sorted(b for b in pool if ranges[f][0] <= b < ranges[f][1]) for f in COUNT}
	for f in COUNT:
		print(f"  {f:<18} {len(per[f])} pool bits of {ranges[f][1] - ranges[f][0]} encoded")
	print(f"  expected bits per T neuron in a UNIFORM draw (W - 2 non-anchor draws from {src - 2}) vs quota {QUOTA}:")
	for w in T_LADDER:
		print(f"    W={w:<3} " + "  ".join(f"{f} {(w - 2) * len(per[f]) / (src - 2):.2f}" for f in COUNT))

	print("\n4. resolution probe (5-fold CV on TRAIN T rows; a TRAIN number, never a result):")
	cv_probe(X, y, "all 7 v2wide T features, full resolution")
	ranked = {f: [b for (ff, b), _ in sorted(gains.items(), key=lambda kv: -kv[1]) if ff == f and b in set(per[f])] for f in COUNT}
	for k in (1, 2, 4, 6, None):
		cols = []
		for f in COUNT:
			cuts = sorted(ranked[f][:k] if k else ranked[f])
			start = sel._value_range(f)[0]
			b = sel._buckets(idx, f)
			cols.append(np.searchsorted(np.asarray(cuts) - start, b, side="left"))  # cut j passed iff bucket > j
		cv_probe(np.column_stack(cols), y, f"count features only, top-{k or 'all'} pool cuts each")
	print("\nINFORMATION ONLY: the ladder and quota are frozen in the prereg; nothing here re-tunes them.")


if __name__ == "__main__":
	main()
