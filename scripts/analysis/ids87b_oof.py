"""IDS-87b step 1 (TRAIN-CV only): out-of-fold margins of the unswt E best_f1 genomes (7600-7602), each on its OWN
host's Rust 5-fold partition, plus RF raw top-20 OOF probabilities (classical comparator recipe: 100 trees, depth None,
seed 20421, n_jobs 4) on the same folds. unswt VAL/TEST never loaded into any model.

	cd /Users/lacg/wnn && PYTHONPATH=.claude/worktrees/ids87-graft/src:.claude/worktrees/ids87-graft/scripts/analysis \
		nice -n 10 wnn/bin/python .claude/worktrees/ids87-graft/scripts/analysis/ids87b_oof.py
"""
import time

import numpy as np

import ids87b_common as C


def main():
	fac = C.factory()
	ds = C.load_dataset(fac)
	n = len(ds.y_train_binary)
	tr = C.raw_train(ds)
	X, feats = C.top20_matrix(tr)
	y = np.asarray(ds.y_train_binary).astype(int)
	out = {}
	for flow in C.HOSTS:
		t0 = time.time()
		dsf = C.load_dataset(fac, flow)
		assert np.array_equal(dsf.X_train.as_packed_uint8(), ds.X_train.as_packed_uint8()), f"{flow}: encoder differs from 7600"
		F = C.folds(fac, dsf, flow)
		gh, E = C.final_genome(flow)
		mE = np.full(n, np.nan); pR = np.full(n, np.nan)
		from sklearn.ensemble import RandomForestClassifier
		for k, hold in enumerate(F):
			train = np.sort(np.concatenate([F[j] for j in range(5) if j != k]))
			ev = C.fold_evaluator(fac, dsf, train, hold, flow)
			mE[hold] = C.margins(ev, E)
			del ev
			rf = RandomForestClassifier(n_estimators=100, max_depth=None, n_jobs=4, random_state=20421).fit(X[train], y[train])
			pR[hold] = rf.predict_proba(X[hold])[:, 1]
			del rf
		assert not np.isnan(mE).any() and not np.isnan(pR).any()
		out[f"E_{flow}"] = mE.astype(np.float32); out[f"RF_{flow}"] = pR.astype(np.float32)
		for tag, m in (("E", mE), ("RF", pR)):
			f1, fpr = C.macro_f1(m >= C.f1_opt_tau(m, y), y)
			print(f"{flow} {gh[:16]} {tag}: OOF F1 {f1:.3f} FPR {fpr:.3f}  ({time.time() - t0:.0f}s)", flush=True)
	np.savez(f"{C.OUT}/oof.npz", **out)


if __name__ == "__main__":
	main()
