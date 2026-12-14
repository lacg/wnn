"""IDS-87b step 2a (TRAIN only): per-stratum feature set for strata_t1, by greedy forward selection.

Rule (fixed before any graft CV was run with it):
- stratum rows = unswt TRAIN rows matching the anchor pattern, positive category vs benign (the map's contrast);
- representation = the cut-E bucket of each feature (number of set thermometer value bits = exactly the information
  of that feature's encoded bits, what the WNN and the rfgain80 pool see);
- candidates = the 20 top-20 features minus the 3 anchor features (sttl, ct_state_ttl, dttl: constant in a stratum);
- score = mean 5-fold stratified CV ROC-AUC (seed 20421) of RF (100 trees, depth None, seed 20421, n_jobs 4);
- greedy forward, k = 7 (the wide7 finding, docs/ids_graft_gap_to_rf_raw.md §2a: 7-feature pools beat 3-feature sets).
VAL and TEST never loaded (train_only).

	cd /Users/lacg/wnn && PYTHONPATH=.claude/worktrees/ids87-graft/src:.claude/worktrees/ids87-graft/scripts/analysis \
		nice -n 10 wnn/bin/python .claude/worktrees/ids87-graft/scripts/analysis/ids87b_features.py
"""

import numpy as np

import ids87b_common as C
from wnn.io import research_yaml as ry

STRATA = {"S": ({"sttl": 254, "ct_state_ttl": 1}, "Fuzzers"), "T": ({"sttl": 254, "ct_state_ttl": 2}, "Fuzzers"),
	"U": ({"sttl": 62, "ct_state_ttl": 1}, "Analysis")}
ANCHORS = ("sttl", "ct_state_ttl", "dttl")
K = 7


def buckets(ds, feats):
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	sel = SeparatingBitSelector.__new__(SeparatingBitSelector)
	sel._encoder, sel._packed = ds.encoder, ds.X_train.as_packed_uint8()
	idx = np.arange(len(ds.y_train_binary))
	return {f: sel._buckets(idx, f) for f in feats}


def cv_auc(X, y):
	from sklearn.ensemble import RandomForestClassifier
	from sklearn.metrics import roc_auc_score
	from sklearn.model_selection import StratifiedKFold
	aucs = []
	for tr, ho in StratifiedKFold(5, shuffle=True, random_state=20421).split(X, y):
		m = RandomForestClassifier(n_estimators=100, n_jobs=4, random_state=20421).fit(X[tr], y[tr])
		aucs.append(roc_auc_score(y[ho], m.predict_proba(X[ho])[:, 1]))
	return float(np.mean(aucs)), float(np.std(aucs, ddof=1) / np.sqrt(len(aucs)))


def main():
	fac = C.factory()
	ds = C.load_dataset(fac)
	tr = C.raw_train(ds)
	cat = tr.attack_cat.fillna("Normal").astype(str).str.strip().values
	feats = [f for f in ds.encoder.feature_bit_ranges() if f not in ANCHORS]
	B = buckets(ds, feats)
	out = {}
	for name, (rule, pos) in STRATA.items():
		m = np.ones(len(tr), dtype=bool)
		for col, v in rule.items():
			m &= tr[col].values == v
		pm, nm = m & (cat == pos), m & (tr.label.values == 0)
		idx = np.flatnonzero(pm | nm)
		y = pm[idx].astype(int)
		print(f"\n=== {name} {rule}: {pos} {int(pm.sum())} vs benign {int(nm.sum())} (TRAIN) ===", flush=True)
		chosen, path = [], []
		for step in range(K):
			best = None
			for f in feats:
				if f in chosen:
					continue
				X = np.column_stack([B[g][idx] for g in chosen + [f]]).astype(np.float32)
				auc, se = cv_auc(X, y)
				if best is None or auc > best[1]:
					best = (f, auc, se)
			chosen.append(best[0]); path.append({"k": step + 1, "add": best[0], "cv_auc": best[1], "se": best[2]})
			print(f"  k={step + 1}: + {best[0]:<18} TRAIN 5-fold CV AUC {best[1] * 100:.2f} (SE {best[2] * 100:.2f})", flush=True)
		out[name] = {"rule": rule, "positive": pos, "features": chosen, "path": path}
	ry.dump(out, f"{C.OUT}/features_t1.yaml")


if __name__ == "__main__":
	main()
