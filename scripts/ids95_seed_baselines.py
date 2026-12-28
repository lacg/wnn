"""Seed-repeat RF / XGBoost comparators on the WNN's protocol, any IDS dataset (IDS-95 D10).

Dataset-parametrised copy of logs/ids/unsw_headroom_1611/seed_baselines.py: same models
(RF 100/None, XGB 100/6/0.1), same VAL-calibrated F1-optimal threshold, scored on the TEST
partition of the `_3way` split. CPU only, off-worker.

Encodings (`enc`):
	raw_legacy        raw numeric, the loader's canonical top-20 (what IDS-9..12 used)
	raw_train_only    raw numeric, the TRAIN-only top-20 (what the IDS-95 hosts encode)
	thermo<N>_<cut>_<ranking>[_dd]  the WNN's own encoding via load_ids_dataset:
	                  N bits/feature, cut method (quantile | info_gain_mc), ranking
	                  (legacy | train_only), _dd = encoding dedupe on

Usage: ids95_seed_baselines.py <dataset> <split> <enc> <models rf,xgb> <seeds 20419,...> <out_dir>
Each record also has `no_copy`: the same predictions on the TEST rows with no copy in TRAIN (IDS-199).
IDS_BASELINE_JOBS = threads (default 6). One YAML record per (seed, model) appended to the stream <out_dir>/bl_<dataset>_<split>_<enc>.yaml."""
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_ids_baselines as V  # noqa: E402
from wnn.ids.no_copy_mask import NoCopyMask  # noqa: E402
from wnn.ids.no_copy_score import main_and_no_copy  # noqa: E402
from wnn.io import research_yaml as ry

# verify_ids_baselines short keys -> load_ids_dataset names
DATASETS = {"unsw": "unsw-nb15", "cicids": "cicids2017", "ciciot": "ciciot2023_neto_subsample"}
N_JOBS = int(os.environ.get("IDS_BASELINE_JOBS", "6"))


@dataclass
class Partitions:
	X_train: np.ndarray
	y_train: np.ndarray
	X_test: np.ndarray
	y_test: np.ndarray
	X_val: np.ndarray
	y_val: np.ndarray


@dataclass
class ThermoSpec:
	n_bits: int
	cut_method: str
	ranking: str
	dedupe: bool


def parse_thermo(enc: str) -> ThermoSpec:
	"""thermo64_info_gain_mc_train_only[_dd] -> ThermoSpec."""
	body = enc[len("thermo"):]
	dedupe = body.endswith("_dd")
	body = body[:-3] if dedupe else body
	bits, rest = body.split("_", 1)
	ranking = "train_only" if rest.endswith("_train_only") else "legacy"
	cut = rest[: -len(ranking) - 1]
	return ThermoSpec(int(bits), cut, ranking, dedupe)


def load_raw(dataset: str, split: str, ranking: str) -> Partitions:
	"""Raw numeric top-20 from HF; the train_only list swaps in the IDS-53 ranking."""
	from wnn.ids.paper_split import require_paper_ranking
	require_paper_ranking(split, "top20", ranking)
	if ranking == "train_only":
		from wnn.ids.feature_ranking import train_only_features
		from wnn.ids.loaders import get_loader
		key = get_loader(DATASETS[dataset]).ranking_key()
		V.TOP20[dataset] = list(train_only_features(key, split, "top20"))
	Xtr, ytr, Xte, yte, Xva, yva = V._load_raw(dataset, split)
	Xtr, Xte, Xva = V._impute(Xtr, Xte, Xva)
	return Partitions(Xtr, np.asarray(ytr), Xte, np.asarray(yte), Xva, np.asarray(yva))


def load_thermo(dataset: str, split: str, spec: ThermoSpec, seed: int) -> Partitions:
	"""The WNN's exact encoding (cut fitted on TRAIN with the flow seed)."""
	from wnn.ids import load_ids_dataset
	ds = load_ids_dataset(
		DATASETS[dataset], n_bits=spec.n_bits, split=split, feature_selection="top20",
		encoding_dedupe=spec.dedupe, feature_ranking=spec.ranking,
		cut_method=spec.cut_method, cut_seed=seed,
	)
	return Partitions(
		ds.X_train.to_numpy_bool(), np.asarray(ds.y_train_binary),
		ds.X_test.to_numpy_bool(), np.asarray(ds.y_test_binary),
		ds.X_val.to_numpy_bool(), np.asarray(ds.y_val_binary),
	)


def make_model(key: str, seed: int):
	if key == "rf":
		return RandomForestClassifier(n_estimators=100, max_depth=None, n_jobs=N_JOBS, random_state=seed)
	return XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, n_jobs=N_JOBS,
		random_state=seed, eval_metric="logloss", verbosity=0)


def node_count(model, key: str) -> int:
	if key == "rf":
		return int(sum(e.tree_.node_count for e in model.estimators_))
	return int(model.get_booster().trees_to_dataframe().shape[0])


def no_copy_mask(dataset: str, split: str, enc: str) -> NoCopyMask:
	"""The TEST rows with no copy in TRAIN on the features this encoding reads (IDS-199)."""
	from wnn.ids.loaders import LoadSpec, get_loader
	from wnn.ids.no_copy_mask_store import NoCopyMaskStore
	name, ranking = DATASETS[dataset], "train_only" if "train_only" in enc else "legacy"
	listed = get_loader(name)._ranked_features(LoadSpec(split=split, feature_selection="top20", feature_ranking=ranking))
	return NoCopyMaskStore().get(name, split, list(listed)[:20])


def fit_and_score(key: str, seed: int, p: Partitions, mask: NoCopyMask) -> dict:
	model = make_model(key, seed)
	t0 = time.time()
	model.fit(p.X_train, p.y_train)
	fit_s = time.time() - t0
	pv = model.predict_proba(p.X_val)[:, 1]
	pt = model.predict_proba(p.X_test)[:, 1]
	thr = V._val_threshold(p.y_val, pv)
	f1, fpr, acc, cm = V._score(p.y_test, pt, thr)
	vf1, vfpr, _, _ = V._score(p.y_val, pv, thr)
	again = main_and_no_copy(pt >= thr, p.y_test, mask)   # same predictions, same threshold
	if again["main"]["cm"] != [int(c) for c in cm]:
		raise RuntimeError(f"{key} s{seed}: the no-copy scorer counts {again['main']['cm']}, the main score {cm}")
	return dict(model=key, seed=seed, thr=thr, test_f1=f1 * 100, test_fpr=fpr * 100, test_acc=acc * 100,
		test_cm=[int(c) for c in cm], val_f1=vf1 * 100, val_fpr=vfpr * 100, fit_s=round(fit_s, 1),
		size_bytes=len(pickle.dumps(model)), nodes=node_count(model, key), n_features=int(p.X_train.shape[1]),
		test_recall=again["main"]["recall"], no_copy={**again["no_copy"], "mask": mask.info["key"]})


def run(dataset: str, split: str, enc: str, models: list, seeds: list, out_dir: Path) -> None:
	out_dir.mkdir(parents=True, exist_ok=True)
	out = out_dir / f"bl_{dataset}_{split}_{enc}.yaml"
	mask = no_copy_mask(dataset, split, enc)
	raw = None
	if enc.startswith("raw_"):
		raw = load_raw(dataset, split, enc[len("raw_"):])
	for seed in seeds:
		# Supervised cuts take the flow seed, so a thermo encoding is rebuilt per seed.
		p = raw if raw is not None else load_thermo(dataset, split, parse_thermo(enc), seed)
		print(f"[{dataset} {split} {enc} s{seed}] shapes {p.X_train.shape} {p.X_test.shape} {p.X_val.shape}", flush=True)
		for key in models:
			rec = dict(dataset=dataset, split=split, enc=enc, **fit_and_score(key, seed, p, mask))
			print(ry.dumps_line(rec), flush=True)
			ry.append_record(out, rec)


if __name__ == "__main__":
	ds_, split_, enc_, models_, seeds_, out_ = sys.argv[1:7]
	run(ds_, split_, enc_, models_.split(","), [int(s) for s in seeds_.split(",")], Path(out_))
