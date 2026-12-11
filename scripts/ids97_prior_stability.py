"""IDS-97 connectivity-prior leak check (READ-ONLY, offline): is the train-wide RF importance the
same object as a per-fold one?

The flow's prior is fitted once on the whole 80 % TRAIN, so inside the 5-fold search fold k's
held-out labels were seen by the RF. This refits the prior's exact definition (RF 100 trees,
random_state = flow seed, binary labels, impurity importance) on each fold's FOUR training parts —
the Rust trainer's own partition (IDSEvaluator.fold_training_rows, worker ABI 33) — and reports
the Spearman rank correlation with the train-wide vector and the top-25-bit overlap. >= ~0.95 =
the train-wide prior is negligibly informed by any one held-out fold. VAL / TEST are never read.

	RAYON_NUM_THREADS=4 nice -n 15 python scripts/ids97_prior_stability.py 7741 [--seed-noise]

--seed-noise: the reference row only — the SAME full-TRAIN fit with random_state = seed + 1, i.e.
how far the RF's own randomness moves the vector (a fold row at that level is RF noise, not leak).
"""

import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ids57_abi_equivalence import apply_production_env  # noqa: E402
from ids97_gap_dump import host  # noqa: E402
from ids97_combined_prior_probe import rf_importance  # noqa: E402

TOP = 25


def fit(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
	from sklearn.ensemble import RandomForestClassifier
	return RandomForestClassifier(n_estimators=100, n_jobs=6, random_state=seed).fit(X, y).feature_importances_


def main():
	flow = int(sys.argv[1])
	name, params, seq, ghash, _ = host(flow)
	apply_production_env(params)
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	fac = IdsEvaluatorFactory(lambda m: None)
	s = IdsEvaluatorSettings.from_params(params)
	ds = fac.load(s)
	opt, _test = fac.flat(ds, s)
	seed = int(params["seed"])
	full = rf_importance(ds, seed, flow)
	X = ds.X_train.to_numpy_bool()
	y = np.asarray(ds.y_train_binary)
	if opt.num_train_rows != len(y):
		raise AssertionError(f"Rust K-fold rows {opt.num_train_rows} != dataset TRAIN rows {len(y)}")
	top_full = set(np.argsort(full)[::-1][:TOP])
	print(f"flow {flow} seed {seed}: {len(y):,} TRAIN rows x {X.shape[1]} bits; train-wide top-{TOP} share "
		f"{np.sort(full)[::-1][:TOP].sum():.3f}", flush=True)
	strong = full > 1.0 / len(full)   # bits above the uniform share: where the prior puts its mass
	print(f"fold | train rows | Spearman (all {len(full)} bits) | Spearman ({strong.sum()} above-uniform bits) | "
		f"top-{TOP} overlap | top-{TOP} share", flush=True)
	folds = [] if "--seed-noise" in sys.argv else range(opt.k_folds)
	if not folds:
		report("seed+1", np.arange(len(y)), fit(X, y, seed + 1), full, top_full, strong)
	for k in folds:
		rows = opt.fold_training_rows(k)
		report(str(k), rows, fit(X[rows], y[rows], seed), full, top_full, strong)


def report(label: str, rows: np.ndarray, imp: np.ndarray, full: np.ndarray, top_full: set, strong: np.ndarray) -> None:
	rho = spearmanr(imp, full).correlation
	rho_strong = spearmanr(imp[strong], full[strong]).correlation
	overlap = len(top_full & set(np.argsort(imp)[::-1][:TOP]))
	print(f"{label:>6} | {len(rows):>10,} | {rho:.4f} | {rho_strong:.4f} | {overlap}/{TOP} | {np.sort(imp)[::-1][:TOP].sum():.3f}",
		flush=True)


if __name__ == "__main__":
	main()
