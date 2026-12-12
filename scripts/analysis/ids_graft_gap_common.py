"""IDS graft gap analysis (01/12/2026): shared loaders. READ-ONLY.

TEST never enters a Rust cache: every evaluator here holds TRAIN plus either VAL (rebound to the report slot,
`val_as_report`) or a held-out TRAIN fold. No flow, no DB write, no checkpoint. Rust does every WNN training and
scoring (IdsEvaluatorFactory -> IDSCacheWrapper.export_neuron_outputs); Python only reads exported scores.

Genomes: E = GA best_f1 final of 7591-7593 (tuning genomes), G = graft best_f1 final of 7645 / 7648 / 7651.
"""
import dataclasses
import os
import sqlite3
import sys

os.environ.setdefault("RAYON_NUM_THREADS", "4")
ROOT = "/Users/lacg/wnn"
sys.path.insert(0, f"{ROOT}/scripts")
import numpy as np
import ids57_abi_equivalence as H
from wnn.io import research_yaml as ry

OUT = f"{ROOT}/logs/ids/ids_graft_gap"
I77 = f"{ROOT}/logs/ids/ids77"
os.makedirs(OUT, exist_ok=True)
PAIRS = ((7591, 7645, 20421), (7592, 7648, 20422), (7593, 7651, 20423))   # (E flow, G flow, RF seed)
DB = sqlite3.connect(H.DB_URI, uri=True)


def flow_params(flow: int) -> dict:
	return H.flow_params(DB, flow)


def final_genome(flow: int, phase: str):
	gh = DB.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where "
		"t.flow_id=? and e.phase_type=? and t.test_point='final' and t.genome_type='best_f1'", (flow, phase)).fetchone()[0]
	return gh, H.stored_genome(DB, gh)


def factory():
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	return IdsEvaluatorFactory(log=lambda m: None)


def load_dataset(fac, flow: int = 7645):
	"""The G flow's dataset (its params retain the strata rule columns on TRAIN)."""
	p = flow_params(flow)
	H.apply_production_env(p)
	return fac.load(H.settings_for(p))


def settings(flow: int):
	p = flow_params(flow)
	H.apply_production_env(p)
	return H.settings_for(p)


def report_evaluator(fac, dataset_val_slot, s):
	"""Full-TRAIN evaluator whose report slot is whatever `dataset_val_slot` holds (k_folds=1)."""
	return fac._evaluator(dataset_val_slot, s, 1, 1, 1, None)


def margins(ev, g, partition: str = "val") -> np.ndarray:
	sc = np.asarray(ev.export_neuron_outputs(g, partition=partition, packed=True).scores, dtype=np.float64)
	return sc[:, 1] - sc[:, 0]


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


# ------------------------------------------------------------------ readout (margin_val_cal rule, binary macro F1)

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


def rf_threshold(yb, p) -> float:
	"""The classical comparators' VAL rule (verify_ids_baselines._val_threshold: linspace .01-.99)."""
	import verify_ids_baselines as V
	return V._val_threshold(yb, p)


def log_records(name: str):
	"""A record logger: prints each record as one YAML line and appends it to <OUT>/<name>.yaml (a YAML stream)."""
	path = f"{OUT}/{name}.yaml"

	def w(**kw):
		rec = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in kw.items()}
		print(ry.dumps_line(rec), flush=True)
		ry.append_record(path, rec)
	return w
