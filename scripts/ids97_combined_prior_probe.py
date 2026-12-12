"""IDS-97 combined connectivity prior probe (READ-ONLY, offline, no flow, no DB write).

Fixed genomes at the host's shape (no GA), scored exactly like scripts/ids97_lever_probe.py:
5-fold CV of the 80 % TRAIN + the VAL partition (ROC-AUC of the margin, threshold-free, and the
val_cal cell, in-sample). TEST is never read.

Arms per width b:
	uniform     every bit uniform over the encoded bits (today's draw)
	rf_imp      every bit ~ RF importance (train-only, 100 trees, flow seed; + 1e-7), distinct per
	            neuron — what ids_connectivity_prior="rf_importance_train" draws
	comb_kK     per neuron: an ANCHOR feature ~ feature importance (sum of its bits' RF importance),
	            then its bits come from the anchor + its K most correlated features (feature-feature
	            NMI of the thermometer level codes on TRAIN, the controller WNN-11 'p1b_nmi' grouping),
	            drawn ~ RF importance within that group (widened partner by partner if the group has
	            fewer than b bits)

	RAYON_NUM_THREADS=4 nice -n 15 python scripts/ids97_combined_prior_probe.py 7741 80,48 7,8
"""

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ids57_abi_equivalence import apply_production_env  # noqa: E402
from ids97_gap_dump import host  # noqa: E402
from ids97_lever_probe import probe  # noqa: E402

NMI_ROWS = 200_000
FLOOR = 1e-7
IMP_CACHE = Path("/tmp/ids97")


def rf_importance(ds, seed: int, flow: int) -> np.ndarray:
	"""The prior's definition (RF 100 trees, random_state = flow seed, binary TRAIN labels)."""
	path = IMP_CACHE / f"rfimp_{flow}.npy"
	if path.exists():
		return np.load(path)
	from sklearn.ensemble import RandomForestClassifier
	rf = RandomForestClassifier(n_estimators=100, n_jobs=6, random_state=seed)
	imp = rf.fit(ds.X_train.to_numpy_bool(), np.asarray(ds.y_train_binary)).feature_importances_
	IMP_CACHE.mkdir(parents=True, exist_ok=True)
	np.save(path, imp)
	return imp


def feature_ranges(ds) -> list[tuple[str, int, int]]:
	ranges = ds.encoder.feature_bit_ranges()
	return sorted(((f, a, b) for f, (a, b) in ranges.items()), key=lambda t: t[1])


def feature_nmi(ds, feats, seed: int) -> np.ndarray:
	"""Feature x feature NMI of the thermometer level codes on a seeded TRAIN subsample."""
	rng = np.random.default_rng(seed)
	X = ds.X_train.to_numpy_bool()
	rows = rng.choice(len(X), size=min(NMI_ROWS, len(X)), replace=False)
	levels = np.stack([X[rows, a:b].sum(axis=1) for _, a, b in feats], axis=1)
	del X
	n = len(feats)
	nmi = np.eye(n)
	for i in range(n):
		for j in range(i + 1, n):
			nmi[i, j] = nmi[j, i] = normalized_mutual_info_score(levels[:, i], levels[:, j])
	return nmi


def draw_bits(pool: np.ndarray, w: np.ndarray, b: int, rng) -> list[int]:
	p = w[pool] / w[pool].sum()
	return [int(x) for x in rng.choice(pool, size=b, replace=False, p=p)]


def genome_uniform(nb: int, n: int, b: int, rng) -> list[int]:
	return [int(x) for _ in range(n) for x in rng.choice(nb, size=b, replace=False)]


def genome_rf(w: np.ndarray, n: int, b: int, rng) -> list[int]:
	pool = np.arange(len(w))
	return [x for _ in range(n) for x in draw_bits(pool, w, b, rng)]


def genome_combined(w: np.ndarray, feats, nmi: np.ndarray, k: int, n: int, b: int, rng) -> list[int]:
	f_imp = np.array([w[a:e].sum() for _, a, e in feats])
	conns = []
	for _ in range(n):
		anchor = int(rng.choice(len(feats), p=f_imp / f_imp.sum()))
		order = [anchor] + [int(j) for j in np.argsort(-nmi[anchor]) if j != anchor]
		take = k + 1
		while sum(feats[j][2] - feats[j][1] for j in order[:take]) < b:
			take += 1
		pool = np.concatenate([np.arange(feats[j][1], feats[j][2]) for j in order[:take]])
		conns += draw_bits(pool, w, b, rng)
	return conns


def make_genome(conns: list[int], n: int, b: int):
	from wnn.ram.genome import ClusterGenome
	return ClusterGenome([b] * n, [n - n // 2, n // 2], conns, 0.5)


def main():
	flow = int(sys.argv[1])
	widths = [int(x) for x in sys.argv[2].split(",")]
	seeds = [int(x) for x in sys.argv[3].split(",")]
	name, params, seq, ghash, _ = host(flow)
	apply_production_env(params)
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	fac = IdsEvaluatorFactory(lambda m: None)
	ds = fac.load(IdsEvaluatorSettings.from_params(params))
	seed = int(params["seed"])
	w = rf_importance(ds, seed, flow) + FLOOR
	feats = feature_ranges(ds)
	t0 = time.time()
	nmi = feature_nmi(ds, feats, seed)
	n = 486   # the host genome's neuron count (npc [245, 241] at 80 bits)
	print(f"flow {flow}: {len(w)} bits, {len(feats)} features, NMI in {time.time() - t0:.0f}s; neurons {n}", flush=True)
	for i, (f, a, e) in enumerate(feats):
		top = np.argsort(-nmi[i])[1:4]
		print(f"  {f:<28} bits {e - a:>3} imp {w[a:e].sum():.3f} | NMI partners: "
			+ ", ".join(f"{feats[j][0]}={nmi[i, j]:.2f}" for j in top), flush=True)
	print("arm        b  seed | cells | CV F1 % (mean+-SE) | CV FPR % (mean+-SE) | VAL AUC | VAL val_cal F1 / FPR", flush=True)
	for b in widths:
		for s in seeds:
			arms = {
				"uniform": lambda r: genome_uniform(len(w), n, b, r),
				"rf_imp": lambda r: genome_rf(w, n, b, r),
				"comb_k2": lambda r: genome_combined(w, feats, nmi, 2, n, b, r),
				"comb_k4": lambda r: genome_combined(w, feats, nmi, 4, n, b, r),
			}
			for label, make in arms.items():
				t0 = time.time()
				r = probe(fac, ds, params, make_genome(make(np.random.default_rng(s)), n, b), {}, None)
				print(f"{label:<9} {b:>3} {s:>4} | {r['cells']:>9} | {r['cv_f1']:.3f} +- {r['cv_f1_se']:.3f} | "
					f"{r['cv_fpr']:.3f} +- {r['cv_fpr_se']:.3f} | {r['val_auc']:.5f} | {r['val_f1']:.3f} / {r['val_fpr']:.3f}"
					f"   ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
	main()
