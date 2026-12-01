"""IDS graft gap, TRAIN-CV (5 folds = the Rust trainer's own K-fold partition of the 80 % TRAIN): out-of-fold
scores for G, E, RF raw top-20 and RF on the cut-E buckets, plus a per-feature encoding-resolution ablation.
VAL and TEST are never loaded into any model here (the WNN fold evaluators hold TRAIN rows only).

- WNN: fold k trains on the other 4 folds (Rust) and is scored on fold k. G's fold-k genome is the production graft
  of E at the flow's pick with fold-k pools (rfgain80 fitted on the 4 training folds only), exactly the in-flow CV.
- RF: the classical comparator recipe (100 trees, depth None, seed 20421, n_jobs 4) on raw top-20 (HF TRAIN rows, same
  order as the worker's TRAIN) or on the cut-E bucket of each feature (bucket = number of set thermometer value bits,
  which carries exactly the information of that feature's encoded bits).
- Ablation `bucket+raw:f`: buckets everywhere except feature f, which is raw.

	cd /Users/lacg/wnn && PYTHONPATH=src:scripts/analysis nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_cv.py [wnn|rf|ablate]
"""
import sys
import time

import numpy as np

import ids_graft_gap_common as C

ABLATE = ("sbytes", "smeansz", "ct_srv_dst", "ct_src_dport_ltm", "Spkts", "dmeansz", "Dpkts", "dur")
RF_SEED = 20421


def folds(fac, dataset):
	path = f"{C.OUT}/cv_folds.npz"
	try:
		z = np.load(path)
		return [z[f"f{k}"] for k in range(5)]
	except FileNotFoundError:
		opt = fac._optimizer(dataset, C.settings(7591))
		f = [opt.train_fold_rows(k) for k in range(opt.k_folds)]
		np.savez(path, **{f"f{k}": v for k, v in enumerate(f)})
		del opt
		return f


def wnn(fac, dataset, F):
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	picks = np.load(f"{C.OUT}/val_margins.npz")
	n = len(dataset.y_train_binary)
	out = {}
	for eflow, gflow, seed in C.PAIRS:
		_, E = C.final_genome(eflow, "ga_neurons")
		pk = picks[f"pick_{eflow}"]
		pick = GraftCandidate.of(tuple(pk[:2]), tuple(pk[2:]))
		graft, sel = fac.focused_graft(dataset, C.settings(gflow))
		mE = np.full(n, np.nan); mG = np.full(n, np.nan)
		for k, hold in enumerate(F):
			train = np.sort(np.concatenate([F[j] for j in range(5) if j != k]))
			G = graft.graft(E, pick, sel.pools(train))
			ev = C.report_evaluator(fac, C.fold_dataset(dataset, train, hold), C.settings(eflow))
			mE[hold] = C.margins(ev, E); mG[hold] = C.margins(ev, G)
			del ev
			print(f"  {eflow} fold {k}: {len(train):,} train / {len(hold):,} held-out", flush=True)
		out[f"E_{eflow}"] = mE.astype(np.float32); out[f"G_{eflow}"] = mG.astype(np.float32)
	np.savez(f"{C.OUT}/cv_wnn.npz", **out)


def raw_train(dataset):
	import pandas as pd
	import verify_ids_baselines as V
	from datasets import load_dataset
	tr = load_dataset(V.HF_REPOS["unsw"], "random_3way", split="train").to_pandas()
	assert np.array_equal(tr.label.values, np.asarray(dataset.y_train_binary)), "TRAIN row order differs"
	feats = list(V.TOP20["unsw"])
	X = tr[feats].copy()
	for f in feats:
		if not pd.api.types.is_numeric_dtype(X[f]):
			X[f] = pd.Categorical(X[f]).codes
	X = X.values.astype(np.float32)
	assert not np.isnan(X).any() and not np.isinf(X).any()
	return X, feats, tr


def buckets(dataset, feats):
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	sel = SeparatingBitSelector(GraftStrataMap.load("strata_v1", "unsw-nb15"), dataset)
	idx = np.arange(len(dataset.y_train_binary))
	return np.column_stack([sel._buckets(idx, f) for f in feats]).astype(np.float32)


def oof_rf(X, y, F):
	from sklearn.ensemble import RandomForestClassifier
	p = np.full(len(y), np.nan, dtype=np.float32)
	for k, hold in enumerate(F):
		train = np.sort(np.concatenate([F[j] for j in range(5) if j != k]))
		m = RandomForestClassifier(n_estimators=100, max_depth=None, n_jobs=4, random_state=RF_SEED).fit(X[train], y[train])
		p[hold] = m.predict_proba(X[hold])[:, 1]
		del m
	return p


def rf(dataset, F, ablate: bool):
	X, feats, _ = raw_train(dataset)
	B = buckets(dataset, feats)
	y = np.asarray(dataset.y_train_binary)
	path = f"{C.OUT}/cv_rf.npz"
	try:
		out = dict(np.load(path))
	except FileNotFoundError:
		out = {}
	jobs = [("rf_raw", X), ("rf_bucket", B)]
	if ablate:
		for f in ABLATE:
			j = feats.index(f); Xb = B.copy(); Xb[:, j] = X[:, j]
			jobs.append((f"rf_bucket_raw_{f}", Xb))
	for tag, M in jobs:
		if tag in out:
			continue
		t0 = time.time()
		out[tag] = oof_rf(M, y, F)
		np.savez(path, **out)
		print(f"  {tag}: {time.time() - t0:.0f}s", flush=True)


def main():
	what = sys.argv[1] if len(sys.argv) > 1 else "wnn"
	fac = C.factory()
	dataset = C.load_dataset(fac)
	F = folds(fac, dataset)
	print("folds", [len(f) for f in F], flush=True)
	if what == "wnn":
		wnn(fac, dataset, F)
	else:
		rf(dataset, F, what == "ablate")


if __name__ == "__main__":
	main()
