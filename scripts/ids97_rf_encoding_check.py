"""IDS-97 RF encoding check on CIC-IoT-2023 subsample random_3way (Luiz 14/12).

Where does the ~0.9 pp RF gap between raw top-20 (95.82 / 6.01) and our 64b cut-E encoding (94.93 / 7.08) come from?
Same RF (100 trees, max_depth None, random_state = seed), same TRAIN-only top-20, same VAL-calibrated F1-optimal
threshold (val_cal) plus fixed 0.5, scored on TEST, classical seeds r20419-23 (scripts/ids95_seed_baselines.py).

Arms (columns of the RF input):
	a  raw top-20                                   (sanity: must reproduce bl_ciciot_random_3way_raw_train_only)
	b  raw top-20 minus HTTPS
	c  b with Weight and Number replaced by their cut-E bin index
	d  every feature replaced by its cut-E bin index (= what the 64b encoding keeps, ordinal)
	e  d with HTTPS kept raw

Bin index of a feature = number of its 64b cut-E thermometer bits set, taken from the WNN's own encoder output
(load_ids_dataset, cuts fitted on TRAIN with cut_seed = the seed). Row alignment with the raw HF frames is checked
(labels equal, raw-threshold bins agree with the encoded bits).

Usage: ids97_rf_encoding_check.py <seeds 20419,...> <out.yaml> <n_jobs>
"""
import sys
import time
import statistics as st
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ids95_seed_baselines as B  # noqa: E402
import verify_ids_baselines as V  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

DATASET = "ciciot"
SPLIT = "random_3way"
ARMS = ("a", "b", "c", "d", "e")
ARM_LABEL = {
	"a": "raw top-20 (reproduce)",
	"b": "raw - HTTPS",
	"c": "raw - HTTPS, Weight/Number binned",
	"d": "all cut-E bins",
	"e": "all cut-E bins, HTTPS raw",
}
SPLITS = ("train", "test", "val")


@dataclass
class Bins:
	train: np.ndarray
	test: np.ndarray
	val: np.ndarray
	widths: dict


def encoded_bins(seed: int, names: list, raw: B.Partitions) -> Bins:
	"""Per-feature cut-E bin index (bit count) from the WNN's 64b encoding, columns in `names` order."""
	spec = B.ThermoSpec(64, "info_gain_mc", "train_only", False)
	from wnn.ids import load_ids_dataset
	ds = load_ids_dataset(B.DATASETS[DATASET], n_bits=spec.n_bits, split=SPLIT, feature_selection="top20",
		encoding_dedupe=spec.dedupe, feature_ranking=spec.ranking, cut_method=spec.cut_method, cut_seed=seed)
	enc = ds.encoder
	check_labels(ds, raw)
	out = {}
	for part, X in (("train", ds.X_train), ("test", ds.X_test), ("val", ds.X_val)):
		out[part] = bit_counts(enc, X.to_numpy_bool(), names)
	widths = {n: int(enc.feature_bit_ranges()[n][1] - enc.feature_bit_ranges()[n][0]) for n in names}
	types = {n: enc.feature_types_[n] for n in names}
	print(f"  [BINS s{seed}] widths {widths} types(non-numeric) { {n: t for n, t in types.items() if t != 'numeric'} }", flush=True)
	check_alignment(enc, names, raw.X_val, out["val"])
	return Bins(out["train"], out["test"], out["val"], widths)


def bit_counts(enc, X: np.ndarray, names: list) -> np.ndarray:
	ranges = enc.feature_bit_ranges()
	cols = []
	for n in names:
		s, e = ranges[n]
		s += 1 if enc._has_flag(n) else 0
		cols.append(X[:, s:e].sum(axis=1, dtype=np.int32))
	return np.stack(cols, axis=1).astype(np.float32)


def check_labels(ds, raw: B.Partitions) -> None:
	for name, a, b in (("train", ds.y_train_binary, raw.y_train), ("test", ds.y_test_binary, raw.y_test),
			("val", ds.y_val_binary, raw.y_val)):
		if len(a) != len(b) or not np.array_equal(np.asarray(a), np.asarray(b)):
			raise RuntimeError(f"row alignment: {name} labels differ between the encoder and the raw HF frames")


def check_alignment(enc, names: list, X_raw: np.ndarray, bins: np.ndarray) -> None:
	"""Raw values pushed through the encoder's own thresholds must give the encoded bit counts (VAL rows)."""
	for j, n in enumerate(names):
		if enc.feature_types_[n] != "numeric":
			agree = float(np.mean(X_raw[:, j] == bins[:, j]))
		else:
			mine = np.searchsorted(enc.thresholds_[n], X_raw[:, j].astype(np.float64), side="right")
			agree = float(np.mean(mine == bins[:, j]))
		if agree < 0.999:
			raise RuntimeError(f"row alignment: {n} raw-threshold bins agree on only {agree:.4%} of VAL rows")
	print("  [ALIGN] labels equal; raw-threshold bins agree >= 99.9% on every feature (VAL)", flush=True)


def arm_matrix(arm: str, part: str, names: list, raw: B.Partitions, bins: Bins) -> np.ndarray:
	X = {"train": raw.X_train, "test": raw.X_test, "val": raw.X_val}[part].astype(np.float32)
	Z = getattr(bins, part)
	idx = {n: j for j, n in enumerate(names)}
	if arm == "a":
		return X
	if arm in ("b", "c"):
		Y = X.copy()
		if arm == "c":
			for n in ("Weight", "Number"):
				Y[:, idx[n]] = Z[:, idx[n]]
		return np.delete(Y, idx["HTTPS"], axis=1)
	Y = Z.copy()
	if arm == "e":
		Y[:, idx["HTTPS"]] = X[:, idx["HTTPS"]]
	return Y


def fit_score(arm: str, seed: int, names: list, raw: B.Partitions, bins: Bins, n_jobs: int) -> dict:
	Xtr, Xte, Xva = (arm_matrix(arm, p, names, raw, bins) for p in SPLITS)
	model = RandomForestClassifier(n_estimators=100, max_depth=None, n_jobs=n_jobs, random_state=seed)
	t0 = time.time()
	model.fit(Xtr, raw.y_train)
	fit_s = time.time() - t0
	pv = model.predict_proba(Xva)[:, 1]
	pt = model.predict_proba(Xte)[:, 1]
	thr = V._val_threshold(raw.y_val, pv)
	rec = dict(dataset=DATASET, split=SPLIT, arm=arm, label=ARM_LABEL[arm], seed=seed, model="rf",
		n_features=int(Xtr.shape[1]), val_cal_thr=thr, fit_s=round(fit_s, 1))
	for mode, t in (("val_cal", thr), ("fixed_05", 0.5)):
		f1, fpr, acc, cm = V._score(raw.y_test, pt, t)
		rec[mode] = dict(test_f1=f1 * 100, test_fpr=fpr * 100, test_acc=acc * 100, test_cm=[int(c) for c in cm])
	return rec


def ms(xs: list) -> str:
	return f"{st.mean(xs):.2f}±{st.stdev(xs) if len(xs) > 1 else 0:.2f}"


def table(recs: list) -> str:
	lines = ["arm  input                               n | F1 val_cal   FPR val_cal  | F1 fixed_05  FPR fixed_05",
		"---- ----------------------------------- -- | ------------ ------------ | ------------ ------------"]
	for arm in ARMS:
		v = [r for r in recs if r["arm"] == arm]
		if not v:
			continue
		cells = [ms([r[m][k] for r in v]) for m in ("val_cal", "fixed_05") for k in ("test_f1", "test_fpr")]
		lines.append(f"{arm:<4} {ARM_LABEL[arm]:<35} {len(v):>2} | {cells[0]:<12} {cells[1]:<12} | {cells[2]:<12} {cells[3]}")
	return "\n".join(lines)


def run(seeds: list, out: Path, n_jobs: int) -> None:
	raw = B.load_raw(DATASET, SPLIT, "train_only")
	names = list(V.TOP20[DATASET])
	print(f"  [RAW] {raw.X_train.shape} features {names}", flush=True)
	recs = []
	for seed in seeds:
		bins = encoded_bins(seed, names, raw)
		for arm in ARMS:
			rec = fit_score(arm, seed, names, raw, bins, n_jobs)
			rec["bin_widths"] = bins.widths
			print(ry.dumps_line(rec), flush=True)
			ry.append_record(out, rec)
			recs.append(rec)
		del bins
		print(table(recs), flush=True)
	summary = dict(kind="summary", dataset=DATASET, split=SPLIT, seeds=seeds, table=table(recs))
	ry.append_record(out, summary)
	print("\nTEST, RF 100/None, mean±SD over seeds " + ",".join(str(s) for s in seeds) + "\n" + table(recs), flush=True)


if __name__ == "__main__":
	seeds_, out_, jobs_ = sys.argv[1:4]
	run([int(s) for s in seeds_.split(",")], Path(out_), int(jobs_))
