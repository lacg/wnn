"""IDS-87b (01/12/2026): shared loaders for the unswt (UNSW-NB15 temporal_3way) strata re-derivation. READ-ONLY.

TRAIN ONLY. Every evaluator holds TRAIN rows only: fold k trains on the other 4 folds of the Rust trainer's own
5-fold partition of the host (train_fold_rows) and scores fold k, rebound into the report AND val slots. unswt VAL
and TEST are dropped from the dataset object right after loading and never enter a Rust cache or an sklearn model.
No flow, no DB write. Rust does every WNN training and scoring; Python reads exported margins.

Hosts: the adopted unswt E winners (IDS-73 cut E, dedupe on), GA best_f1 final genome of 7600 / 7601 / 7602.
"""
import dataclasses
import os
import sqlite3
import sys

os.environ.setdefault("RAYON_NUM_THREADS", "4")
ROOT = "/Users/lacg/wnn"
WT = f"{ROOT}/.claude/worktrees/ids87-graft"
for p in (f"{WT}/scripts", f"{ROOT}/scripts"):
	if p not in sys.path:
		sys.path.append(p)
import numpy as np
import ids57_abi_equivalence as H

OUT = f"{WT}/logs/ids/ids87b"
os.makedirs(OUT, exist_ok=True)
HOSTS = (7600, 7601, 7602)
DB = sqlite3.connect(H.DB_URI, uri=True)
SPLIT = "temporal_3way"


def flow_params(flow: int) -> dict:
	return H.flow_params(DB, flow)


def final_genome(flow: int, phase: str = "ga_neurons"):
	gh = DB.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where "
		"t.flow_id=? and e.phase_type=? and t.test_point='final' and t.genome_type='best_f1'", (flow, phase)).fetchone()[0]
	return gh, H.stored_genome(DB, gh)


def factory():
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	return IdsEvaluatorFactory(log=lambda m: None)


def settings(flow: int):
	p = flow_params(flow)
	assert p["ids_split"] == SPLIT, p["ids_split"]
	H.apply_production_env(p)
	return H.settings_for(p)


def train_only(dataset):
	"""VAL and TEST dropped: two TRAIN rows stand in both slots (never read)."""
	from wnn.ids.encoded_array import InMemoryEncoded
	X2 = InMemoryEncoded(dataset.X_train.as_packed_uint8()[:2].copy(), total_bits=dataset.X_train.total_bits)
	yb, ym = np.asarray(dataset.y_train_binary)[:2].copy(), np.asarray(dataset.y_train_multi)[:2].copy()
	return dataclasses.replace(dataset, X_test=X2, y_test_binary=yb, y_test_multi=ym, X_val=X2, y_val_binary=yb, y_val_multi=ym)


def load_dataset(fac, flow: int = 7600):
	return train_only(fac.load(settings(flow)))


def folds(fac, dataset, flow: int):
	path = f"{OUT}/cv_folds_{flow}.npz"
	try:
		z = np.load(path)
		return [z[f"f{k}"] for k in range(5)]
	except FileNotFoundError:
		opt = fac._optimizer(dataset, settings(flow))
		f = [opt.train_fold_rows(k) for k in range(opt.k_folds)]
		np.savez(path, **{f"f{k}": v for k, v in enumerate(f)})
		del opt
		return f


def subset(enc, idx):
	from wnn.ids.encoded_array import InMemoryEncoded
	return InMemoryEncoded(enc.as_packed_uint8()[idx].copy(), total_bits=enc.total_bits)


def fold_dataset(dataset, train_idx, hold_idx):
	"""TRAIN rows `train_idx` for fitting, TRAIN rows `hold_idx` in both the report and the val slot."""
	Xh = subset(dataset.X_train, hold_idx)
	yb, ym = np.asarray(dataset.y_train_binary), np.asarray(dataset.y_train_multi)
	cols = None if dataset.train_columns is None else {k: np.asarray(v)[train_idx] for k, v in dataset.train_columns.items()}
	return dataclasses.replace(dataset, X_train=subset(dataset.X_train, train_idx), y_train_binary=yb[train_idx].copy(),
		y_train_multi=ym[train_idx].copy(), X_test=Xh, y_test_binary=yb[hold_idx].copy(), y_test_multi=ym[hold_idx].copy(),
		X_val=Xh, y_val_binary=yb[hold_idx].copy(), y_val_multi=ym[hold_idx].copy(), train_columns=cols)


def fold_evaluator(fac, dataset, train_idx, hold_idx, flow: int):
	return fac._evaluator(fold_dataset(dataset, train_idx, hold_idx), settings(flow), 1, 1, 1, None)


def margins(ev, g) -> np.ndarray:
	sc = np.asarray(ev.export_neuron_outputs(g, partition="val", packed=True).scores, dtype=np.float64)
	return sc[:, 1] - sc[:, 0]


def raw_train(dataset):
	"""unswt HF TRAIN (temporal_3way 'train' split) as a DataFrame, row order checked against the worker's TRAIN."""
	import verify_ids_baselines as V
	from datasets import load_dataset
	tr = load_dataset(V.HF_REPOS["unsw"], SPLIT, split="train").to_pandas()
	assert np.array_equal(tr.label.values, np.asarray(dataset.y_train_binary)), "TRAIN row order differs"
	return tr


def top20_matrix(tr):
	import pandas as pd
	import verify_ids_baselines as V
	feats = [f for f in V.TOP20["unsw"] if f in tr.columns]
	X = tr[feats].copy()
	for f in feats:
		if not pd.api.types.is_numeric_dtype(X[f]):
			X[f] = pd.Categorical(X[f]).codes
	return X.values.astype(np.float32), feats


def macro_f1(pred: np.ndarray, yb: np.ndarray) -> tuple[float, float]:
	tp = int((pred & (yb == 1)).sum()); fp = int((pred & (yb == 0)).sum())
	fn = int(((~pred) & (yb == 1)).sum()); tn = int(((~pred) & (yb == 0)).sum())
	f1 = (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fn + fp, 1)) / 2
	return f1 * 100, fp / max(fp + tn, 1) * 100


def f1_opt_tau(m: np.ndarray, yb: np.ndarray) -> float:
	"""F1-optimal threshold over every distinct score (pred = m >= tau)."""
	P = int((yb == 1).sum()); N = int((yb == 0).sum())
	o = np.argsort(-m, kind="stable"); ms = m[o]; ys = yb[o]
	tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]
	tp, fp, thr = tp[last], fp[last], ms[last]; fn = P - tp; tn = N - fp
	f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2
	return float(thr[int(np.argmax(f1))])
