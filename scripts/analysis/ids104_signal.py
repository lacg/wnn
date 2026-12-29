"""IDS-104: where the GW signal lives in the 20 train-only features (TRAIN of random_3way, 5-fold CV inside each pocket).

Fuzzers against normal rows, a 200-tree forest on the encoded buckets the network sees. Reads: AUC, and Fuzzers recall
at 10 % and 25 % false alarms inside the pocket. `forward` grows the set one feature at a time (AUC, 3 forest seeds).

	PYTHONPATH=src nice -n 15 <python> scripts/analysis/ids104_signal.py sets|forward|proxy
"""
import sys

import numpy as np

import ids104_common as C

THREADS = 2
KEPT = ("sbytes", "smeansz", "dmeansz", "ct_srv_dst", "dur")                 # GW features still in the list (S)
KEPT_T = ("sbytes", "smeansz", "ct_srv_dst", "dur")
GW = {"S": ("sbytes", "Spkts", "ct_srv_dst", "smeansz", "dmeansz", "ct_src_dport_ltm", "dur"),
	"T": ("sbytes", "smeansz", "ct_srv_dst", "ct_src_dport_ltm", "proto", "Spkts", "dur")}
ANCHORS = ("sttl", "ct_state_ttl", "dttl")


def buckets(dataset) -> dict:
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	sel = SeparatingBitSelector(GraftStrataMap.load("strata_v1", "unsw-nb15"), dataset)
	out = {}
	for k, name in enumerate(("S", "T")):
		contrast, pos = sel._contrast[k]
		idx = np.flatnonzero(contrast)
		out[name] = (pos[idx].astype(int), {f: sel._buckets(idx, f) for f in dataset.encoder.feature_bit_ranges()}, idx)
	return out


def score(y, X, seeds=(0,)) -> tuple:
	from sklearn.ensemble import RandomForestClassifier
	from sklearn.metrics import roc_auc_score, roc_curve
	from sklearn.model_selection import StratifiedKFold
	rows = []
	for seed in seeds:
		p = np.zeros(len(y))
		for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
			p[te] = RandomForestClassifier(n_estimators=200, n_jobs=THREADS, random_state=seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
		fpr, tpr, _ = roc_curve(y, p)
		rows.append((roc_auc_score(y, p) * 100, np.interp(0.10, fpr, tpr) * 100, np.interp(0.25, fpr, tpr) * 100))
	return tuple(np.mean(rows, axis=0))


def show(tag, stratum, y, B, feats, seeds=(0,)):
	a, r10, r25 = score(y, np.column_stack([B[f] for f in feats]), seeds)
	print(f"{stratum} {tag:<34} n={len(feats):<2} AUC {a:.2f} rec@10 {r10:.1f} rec@25 {r25:.1f}", flush=True)
	return a


def sets(data_legacy, data_new):
	for s in ("S", "T"):
		y, B, _ = data_legacy[s]
		live = [f for f in B if f not in ANCHORS]
		show("legacy: GW 7", s, y, B, GW[s]); show("legacy: all", s, y, B, live)
		y, B, _ = data_new[s]
		live = [f for f in B if f not in ANCHORS]
		kept = KEPT if s == "S" else KEPT_T
		show("train-only: GW's survivors", s, y, B, kept); show("train-only: all", s, y, B, live)
		for f in live:
			if f not in kept:
				show(f"train-only: survivors + {f}", s, y, B, kept + (f,))
		for f in live:
			show(f"train-only: all but {f}", s, y, B, [g for g in live if g != f])


def forward(data_new):
	for s in ("S", "T"):
		y, B, _ = data_new[s]
		left, chosen = [f for f in B if f not in ANCHORS and f != "state"], []
		while len(chosen) < 9:
			best = max(left, key=lambda f: score(y, np.column_stack([B[g] for g in chosen + [f]]))[0])
			chosen.append(best); left.remove(best)
			show("forward + " + best, s, y, B, chosen, (1, 2))
		print(s, "ORDER", chosen, flush=True)


def proxy(data_legacy, data_new):
	"""How much of a lost feature's bucket the train-only buckets carry (forest R2 / accuracy inside the pocket)."""
	from sklearn.ensemble import RandomForestRegressor
	from sklearn.model_selection import cross_val_predict
	for s in ("S", "T"):
		_, L, il = data_legacy[s]; _, N, i2 = data_new[s]
		assert np.array_equal(il, i2)
		names = [f for f in N if f not in ANCHORS]
		X = np.column_stack([N[f] for f in names])
		for f in ("Spkts", "ct_src_dport_ltm", "proto"):
			y = L[f].astype(float)
			rf = RandomForestRegressor(n_estimators=60, n_jobs=THREADS, random_state=0, min_samples_leaf=2)
			p = cross_val_predict(rf, X, y, cv=5)
			imp = rf.fit(X, y).feature_importances_
			top = [(names[i], round(float(imp[i]), 2)) for i in np.argsort(-imp)[:4]]
			print(f"{s} {f:<18} distinct {len(set(y))} R2 {1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9):.3f} from {top}", flush=True)


def main():
	what = sys.argv[1]
	new = buckets(C.load("train_only")[2])
	if what == "forward":
		return forward(new)
	legacy = buckets(C.load("legacy")[2])
	sets(legacy, new) if what == "sets" else proxy(legacy, new)


if __name__ == "__main__":
	main()
