"""IDS-95 strata derivation (prereg docs/ids_cicids_ciciot_gw_transfer_prereg.md §2.2 + §2.3 B1-a + checks S, P).

TRAIN ONLY. VAL is dropped and TEST is replaced by two TRAIN rows right after the load (the IDS-86 harness); every
model below sees TRAIN rows only. Rust does every WNN training and scoring (IDSEvaluator.export_neuron_outputs);
Python reads exported margins. Nothing is written to the DB, no flow is touched.

Two stages, so a waiter can run the per-host work as soon as each host completes:

	host <flow>
		E's TRAIN-CV OOF margins (the host's GA best_f1 final genome, Rust, the host's own train_fold_rows),
		RF raw top-20 OOF probabilities (100 trees, depth None, seed 20421, the same folds), each model's OOF
		F1-optimal threshold, the cut-E bucket of every TRAIN row, and the per-cell RF-substitution tables of every
		anchor candidate (20 single features + 190 pairs) -> logs/ids/ids95/strata/<dataset>/host_<flow>.{yaml,npz}
		and host_<flow>_cells.npz. Idempotent: skipped when cached with the same inputs.
	combine <dataset> <flow> <flow> <flow> [--map-root DIR] [--anchor-rule amended_a1a3|frozen]
		Step 2 default = IDS-95 Amendment 1 (Luiz 08/12/2026 ~19:05 EST): A1 a cell is eligible only with <= 20 % of
		TRAIN rows; A2 step 3 unchanged; A3 features without cut-E cuts are no anchor candidate. `frozen` = the 06/12 rule.
		check S (cuts, buckets and labels identical on the 3 hosts), steps 2-7, the B1-a widths / q ladders and
		check P. Writes src/wnn/ids/graft_strata/strata_x1/<dataset>.yaml, logs/.../derive.yaml and
		logs/.../derive_report.txt. --map-root (a scratch dir, never the package) allows 1-2 hosts: a PROVISIONAL
		map for dry runs only.

Exit codes and markers:
	0  `HOST OK <dataset> <flow> ...` | `STRATA OK <dataset> <names>`
	3  `NO POCKET <dataset>` (§2.2 step 7; no map file is written)
	4  `ANCHOR DEGENERATE <dataset>`: the step-2 pick has <= 3 cells, so its "sum of the 3 largest cell dF1s" is the
	   whole-partition substitution (= the whole RF - E gap), not a choice of cells. No map is written: the frozen rule
	   cannot be applied as intended and needs Luiz's amendment (found 08/12 on 7741: HTTPS, 1 cell, wins).
	1  any failure (`!! <reason>`)

	PYTHONPATH=src nice -n 15 /Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python scripts/ids95_derive_strata.py host 7741
	PYTHONPATH=src nice -n 15 ... scripts/ids95_derive_strata.py combine ciciot2023_neto_subsample 7741 7748 7750
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import resource
import sqlite3
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from wnn.ids.paper_split import is_three_way
from wnn.io import research_yaml as ry
from wnn.io.canonical_key import canonical_key_text, canonical_sha256

os.environ.setdefault("RAYON_NUM_THREADS", "3")
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
DB_URI = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
OUT_ROOT = REPO / "logs/ids/ids95/strata"
MAP_ROOT = REPO / "src/wnn/ids/graft_strata"
MAP_VERSION = "strata_x1"
DATASETS = {"ciciot2023_neto_subsample": "ciciot", "cicids2017": "cicids", "unsw-nb15": "unsw"}
GRAFT_DATASETS = ("ciciot2023_neto_subsample", "cicids2017")  # unsw-nb15: the check-S information item only
HOST_VERSION = 1      # per-host inputs (OOF, buckets, cell tables) do not depend on the anchor rule
COMBINE_VERSION = 2   # 2 = IDS-95 Amendment 1 (anchor rules selectable); keys the step-5 cache
ANCHOR_RULES = ("amended_a1a3", "frozen")
A1_MAX_ROW_SHARE = 0.20  # Amendment 1, A1: a step-2 cell is eligible only with <= 20 % of TRAIN rows
N_JOBS = 3
RF_SEED = 20421
FOLDS = 5
TOP_CELLS = 3          # step 2: sum of the 3 largest cell dF1s
MIN_ERR_SHARE = 0.05   # step 3
MIN_DF1 = 0.05         # step 3, macro-F1 percentage points
MAX_STRATA = 3
K_FEATURES = 7         # step 5 (wide7)
GW_SOURCE = 219        # §2.3: GW's full-TRAIN S/T source (strata_v2wide pins, docs/ids88_gwide_prereg.md)
GW_S_LADDER = list(range(80, 161, 8))
GW_S_COARSE = [80, 120, 160]
GW_T_LADDER = [80]
GW_FINE_STEP = 8
GW_Q = ([0, 16, 32, 64, 100], [0, 32, 64], [0, 32])  # rank 1, rank 2, rank 3 (capped as IDS-87b U)
COUNTS = ("n", "e_tp", "e_fp", "e_fn", "e_tn", "r_tp", "r_fp", "r_fn", "r_tn")


def log(msg: str) -> None:
	print(msg, flush=True)


def fail(msg: str, code: int = 1) -> None:
	log(f"!! {msg}")
	raise SystemExit(code)


def peak_rss_gb() -> float:
	return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


# ====================================================================== DB + loading

def db() -> sqlite3.Connection:
	return sqlite3.connect(DB_URI, uri=True)


def flow_row(flow: int) -> tuple:
	row = db().execute("select name, status, config_json from flows where id=?", (flow,)).fetchone()
	if row is None:
		fail(f"flow {flow} not found")
	return row[0], row[1], ry.loads(row[2])["params"]


def best_f1_genome(flow: int):
	"""The GA best_f1 final genome (what the graft's best_f1 source is), from the read-only DB."""
	import ids57_abi_equivalence as H
	row = db().execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where "
		"t.flow_id=? and e.phase_type like 'ga_%' and t.test_point='final' and t.genome_type='best_f1'", (flow,)).fetchone()
	if row is None:
		fail(f"flow {flow}: no GA best_f1 final test row")
	return row[0], H.stored_genome(db(), row[0])


def host_settings(params: dict):
	import ids57_abi_equivalence as H
	H.apply_production_env(params)
	return H.settings_for(params)


def top20(s) -> tuple[str, ...]:
	from wnn.ids.feature_ranking import train_only_features
	from wnn.ids.loaders import get_loader
	if s.feature_ranking != "train_only":
		import verify_ids_baselines as V
		return tuple(V.TOP20[DATASETS[s.dataset_name]])  # the loader's canonical (legacy) top-20
	return tuple(train_only_features(get_loader(s.dataset_name).ranking_key(), s.split, "top20"))


def load_train(s, retain: tuple[str, ...]):
	"""The flow's dataset through the worker's own factory, raw TRAIN columns `retain` kept, VAL/TEST dropped."""
	from ids86_graft_dry_run import train_only
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory

	class RetainingFactory(IdsEvaluatorFactory):
		@staticmethod
		def _retain_kwargs(_s) -> dict:
			return {"retain_train_columns": retain} if retain else {}

	return train_only(RetainingFactory(log=lambda m: None).load(s))


# ====================================================================== encoder / buckets (check S inputs)

def bucket_matrix(ds) -> tuple[list[str], np.ndarray]:
	"""Per TRAIN row and encoded feature, its cut-E bucket = the number of set thermometer value bits (the
	production SeparatingBitSelector._buckets: what the WNN and rfgain80_v1 see). A feature without cuts
	(a binary flag) has one bucket."""
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	sel = SeparatingBitSelector.__new__(SeparatingBitSelector)
	sel._encoder, sel._packed = ds.encoder, ds.X_train.as_packed_uint8()
	feats = list(ds.encoder.feature_bit_ranges())
	idx = np.arange(len(ds.y_train_binary))
	cols = [sel._buckets(idx, f) if len(ds.encoder.thresholds_.get(f, ())) else np.zeros(len(idx), np.int64) for f in feats]
	B = np.column_stack(cols)
	if B.max() > 255:
		fail("a feature has > 255 cuts; the uint8 bucket cache cannot hold it")
	return feats, B.astype(np.uint8)


def encoder_record(ds) -> dict:
	enc = ds.encoder
	feats = list(enc.feature_bit_ranges())
	thr = {f: [float(x) for x in enc.thresholds_.get(f, ())] for f in feats}
	rec = {"features": feats, "types": {f: enc.feature_types_.get(f) for f in feats},
		"bit_ranges": {f: list(enc.feature_bit_ranges()[f]) for f in feats}, "thresholds": thr,
		"total_bits": int(ds.X_train.total_bits)}
	rec["fingerprint"] = canonical_sha256(rec)[:16]  # WNN-14: was sha256(json.dumps(rec, sort_keys=True))[:16]
	return rec


# ====================================================================== OOF (E in Rust, RF raw)

def fold_partition(ds, s) -> list[np.ndarray]:
	"""The Rust trainer's own K-fold parts of the host (train_fold_rows), as the GA and the graft use them."""
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	opt = IdsEvaluatorFactory(log=lambda m: None)._optimizer(ds, s)
	parts = [opt.train_fold_rows(k) for k in range(opt._k_folds)]
	del opt
	if len(parts) != FOLDS or sorted(np.concatenate(parts).tolist()) != list(range(len(ds.y_train_binary))):
		fail(f"the fold parts are not a {FOLDS}-way partition of TRAIN")
	return parts


def _subset(enc, idx):
	from wnn.ids.encoded_array import InMemoryEncoded
	return InMemoryEncoded(enc.as_packed_uint8()[idx].copy(), total_bits=enc.total_bits)


def fold_dataset(ds, train_idx: np.ndarray, hold_idx: np.ndarray):
	"""TRAIN rows `train_idx` to fit, TRAIN rows `hold_idx` in the report AND the val slot (the IDS-87b harness)."""
	yb, ym = np.asarray(ds.y_train_binary), np.asarray(ds.y_train_multi)
	Xh = _subset(ds.X_train, hold_idx)
	return replace(ds, X_train=_subset(ds.X_train, train_idx), y_train_binary=yb[train_idx].copy(),
		y_train_multi=ym[train_idx].copy(), X_test=Xh, y_test_binary=yb[hold_idx].copy(), y_test_multi=ym[hold_idx].copy(),
		X_val=Xh, y_val_binary=yb[hold_idx].copy(), y_val_multi=ym[hold_idx].copy(), train_columns=None)


def e_fold_margins(ds, s, genome, train_idx: np.ndarray, hold_idx: np.ndarray) -> np.ndarray:
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	ev = IdsEvaluatorFactory._evaluator(fold_dataset(ds, train_idx, hold_idx), s, 1, 1, 1, None)
	sc = np.asarray(ev.export_neuron_outputs(genome, partition="val", packed=True).scores, dtype=np.float64)
	del ev
	if sc.shape != (len(hold_idx), 2):
		fail(f"export_neuron_outputs scores {sc.shape}: expected ({len(hold_idx)}, 2) (a 2-cluster host)")
	return sc[:, 1] - sc[:, 0]


def raw_matrix(ds, feats: list[str]) -> np.ndarray:
	"""The loader's raw TRAIN columns of the 20 encoded features (the raw top-20); non-numeric -> codes, ±inf -> NaN."""
	import pandas as pd
	cols = []
	for f in feats:
		v = ds.train_columns[f]
		if not pd.api.types.is_numeric_dtype(v):
			v = pd.Categorical(v).codes
		cols.append(np.asarray(v, dtype=np.float64))
	X = np.column_stack(cols)
	X[~np.isfinite(X)] = np.nan
	return X


def rf_fold_probs(X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, hold_idx: np.ndarray) -> np.ndarray:
	"""RF raw (100 trees, depth None, seed 20421); NaN -> the training folds' median (the comparator's imputer)."""
	from sklearn.ensemble import RandomForestClassifier
	med = np.nanmedian(X[train_idx], axis=0) if np.isnan(X).any() else None
	fix = (lambda A: np.where(np.isnan(A), med, A)) if med is not None else (lambda A: A)
	rf = RandomForestClassifier(n_estimators=100, max_depth=None, n_jobs=N_JOBS, random_state=RF_SEED)
	rf.fit(fix(X[train_idx]).astype(np.float32), y[train_idx])
	rf.set_params(n_jobs=1)  # deterministic tree-sum order (fit is seeded; only the threaded predict reorders)
	p = rf.predict_proba(fix(X[hold_idx]).astype(np.float32))[:, 1]
	del rf
	return p


def macro_f1(tp, fp, fn, tn):
	"""Macro F1 (attack F1 + benign F1) / 2 in percent; vectorised over count arrays."""
	f_att = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
	f_ben = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
	return (f_att + f_ben) / 2 * 100


def confusion(pred: np.ndarray, yb: np.ndarray) -> tuple[int, int, int, int]:
	return (int((pred & (yb == 1)).sum()), int((pred & (yb == 0)).sum()), int((~pred & (yb == 1)).sum()),
		int((~pred & (yb == 0)).sum()))


def f1_opt_tau(m: np.ndarray, yb: np.ndarray) -> float:
	"""F1-optimal threshold over every distinct score (pred = m >= tau); the IDS-87b rule."""
	P, N = int((yb == 1).sum()), int((yb == 0).sum())
	o = np.argsort(-m, kind="stable")
	ms, ys = m[o], yb[o]
	tp, fp = np.cumsum(ys == 1), np.cumsum(ys == 0)
	last = np.r_[ms[1:] != ms[:-1], True]
	tp, fp, thr = tp[last], fp[last], ms[last]
	return float(thr[int(np.argmax(macro_f1(tp, fp, P - tp, N - fp)))])


# ====================================================================== cell tables (steps 2-3 inputs)

def anchor_sets(n_feats: int) -> list[tuple[int, ...]]:
	return [(i,) for i in range(n_feats)] + list(itertools.combinations(range(n_feats), 2))


def cell_ids(B: np.ndarray, aset: tuple[int, ...]) -> np.ndarray:
	"""Joint cell id of every TRAIN row under the anchor set (bucket of each anchor feature, mixed radix 256)."""
	cid = np.zeros(len(B), dtype=np.int64)
	for i in aset:
		cid = cid * 256 + B[:, i].astype(np.int64)
	return cid


def cell_table(cid: np.ndarray, yb: np.ndarray, pe: np.ndarray, pr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""(cell ids, counts [n, E tp fp fn tn, RF tp fp fn tn]) of the occupied cells."""
	keys, inv = np.unique(cid, return_inverse=True)
	att = yb == 1
	masks = (np.ones(len(yb), bool), pe & att, pe & ~att, ~pe & att, ~pe & ~att, pr & att, pr & ~att, ~pr & att, ~pr & ~att)
	cnt = np.column_stack([np.bincount(inv, weights=m.astype(np.float64), minlength=len(keys)) for m in masks])
	return keys, cnt.astype(np.int64)


def substitution_df1(cnt: np.ndarray, base: tuple[int, int, int, int]) -> np.ndarray:
	"""Per cell: macro F1 with RF's OOF predictions substituted for E's in that cell only, minus E's (pp)."""
	e = np.asarray(base, dtype=np.float64)
	new = e[None, :] - cnt[:, 1:5] + cnt[:, 5:9]
	return macro_f1(*new.T) - macro_f1(*e)


# ====================================================================== stage 1: host

@dataclass
class HostPaths:
	meta: Path
	rows: Path
	cells: Path

	@classmethod
	def of(cls, dataset: str, flow: int) -> "HostPaths":
		d = OUT_ROOT / dataset
		return cls(d / f"host_{flow}.yaml", d / f"host_{flow}.npz", d / f"host_{flow}_cells.npz")


def host_inputs(flow: int) -> dict:
	name, status, params = flow_row(flow)
	if status != "completed":
		fail(f"host {flow} is {status!r}, not completed")
	if params.get("ids_dataset") not in DATASETS or not is_three_way(params.get("ids_split", "")):
		fail(f"host {flow}: dataset {params.get('ids_dataset')} / split {params.get('ids_split')} not an IDS-95 _3way host")
	gh, _ = best_f1_genome(flow)
	psha = canonical_sha256(params)[:16]  # WNN-14: was sha256(json.dumps(params, sort_keys=True))[:16]
	return {"flow": flow, "name": name, "dataset": params["ids_dataset"], "seed": params.get("seed"), "genome_hash": gh,
		"params_sha": psha, "host_version": HOST_VERSION}


def cached(paths: HostPaths, inputs: dict) -> bool:
	if not (ry.exists(paths.meta) and paths.rows.is_file() and paths.cells.is_file()):
		return False
	return ry.load(paths.meta).get("inputs") == inputs


def host_oof(ds, s, genome, parts: list[np.ndarray], X: np.ndarray, timing: dict) -> tuple[np.ndarray, np.ndarray]:
	n, yb = len(ds.y_train_binary), np.asarray(ds.y_train_binary).astype(int)
	mE, pR = np.full(n, np.nan), np.full(n, np.nan)
	for k, hold in enumerate(parts):
		train = np.sort(np.concatenate([parts[j] for j in range(FOLDS) if j != k]))
		t0 = time.time()
		mE[hold] = e_fold_margins(ds, s, genome, train, hold)
		t1 = time.time()
		pR[hold] = rf_fold_probs(X, yb, train, hold)
		timing[f"fold{k}"] = {"E_s": round(t1 - t0, 1), "RF_s": round(time.time() - t1, 1)}
		log(f"  fold {k}: E {t1 - t0:.0f}s, RF {time.time() - t1:.0f}s, peak RSS {peak_rss_gb():.1f} GB")
	if np.isnan(mE).any() or np.isnan(pR).any():
		fail("an OOF score is missing")
	return mE, pR


def oof_summary(name: str, m: np.ndarray, yb: np.ndarray) -> tuple[float, np.ndarray, dict]:
	tau = f1_opt_tau(m, yb)
	pred = m >= tau
	tp, fp, fn, tn = confusion(pred, yb)
	rec = {"tau": tau, "f1": float(macro_f1(tp, fp, fn, tn)), "fpr": fp / max(fp + tn, 1) * 100,
		"acc": (tp + tn) / len(yb) * 100, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
	log(f"  {name}: OOF macro F1 {rec['f1']:.3f}  FPR {rec['fpr']:.3f}  acc {rec['acc']:.3f}  (FN {fn}, FP {fp}, tau {tau:.6g})")
	return tau, pred, rec


def save_cells(path: Path, feats: list[str], B: np.ndarray, yb: np.ndarray, pe: np.ndarray, pr: np.ndarray) -> list[dict]:
	"""The per-cell tables of every anchor candidate, and each one's per-host step-2 score."""
	base = confusion(pe, yb)
	arrays, scores = {}, []
	for i, aset in enumerate(anchor_sets(len(feats))):
		keys, cnt = cell_table(cell_ids(B, aset), yb, pe, pr)
		d = substitution_df1(cnt, base)
		arrays[f"k{i}"], arrays[f"c{i}"], arrays[f"d{i}"] = keys, cnt, d
		scores.append({"set": [feats[j] for j in aset], "cells": len(keys), "score": float(np.sort(d)[::-1][:TOP_CELLS].sum())})
	np.savez_compressed(path, **arrays)
	return scores


def run_host(flow: int, force: bool) -> None:
	t_start = time.time()
	inputs = host_inputs(flow)
	paths = HostPaths.of(inputs["dataset"], flow)
	if not force and cached(paths, inputs):
		log(f"HOST OK {inputs['dataset']} {flow} (cached {paths.meta})")
		return
	paths.meta.parent.mkdir(parents=True, exist_ok=True)
	_, _, params = flow_row(flow)
	s = host_settings(params)
	timing = {}
	log(f"=== host {flow} {inputs['name']} (TRAIN only) ===")
	t0 = time.time()
	ds = load_train(s, top20(s))
	feats, B = bucket_matrix(ds)
	enc = encoder_record(ds)
	if sorted(feats) != sorted(ds.train_columns):
		fail(f"encoded features {feats} != the retained raw top-20 {sorted(ds.train_columns)}")
	timing["load_s"] = round(time.time() - t0, 1)
	log(f"  loaded {len(B):,} TRAIN rows, {enc['total_bits']} bits, encoder {enc['fingerprint']} ({timing['load_s']}s)")
	t0 = time.time()
	parts = fold_partition(ds, s)
	timing["folds_s"] = round(time.time() - t0, 1)
	_, genome = best_f1_genome(flow)
	X = raw_matrix(ds, feats)
	yb = np.asarray(ds.y_train_binary).astype(int)
	mE, pR = host_oof(ds, s, genome, parts, X, timing)
	_, pe, rec_e = oof_summary("E ", mE, yb)
	_, pr, rec_r = oof_summary("RF", pR, yb)
	fold_id = np.zeros(len(yb), dtype=np.int8)
	for k, p in enumerate(parts):
		fold_id[p] = k
	np.savez_compressed(paths.rows, buckets=B, yb=yb.astype(np.int8), ym=np.asarray(ds.y_train_multi).astype(np.int16),
		fold=fold_id, mE=mE.astype(np.float32), pR=pR.astype(np.float32), pe=pe, pr=pr)
	t0 = time.time()
	scores = save_cells(paths.cells, feats, B, yb, pe, pr)
	timing["cells_s"] = round(time.time() - t0, 1)
	timing["total_s"] = round(time.time() - t_start, 1)
	meta = {"inputs": inputs, "encoder": enc, "category_names": list(ds.category_names), "oof": {"E": rec_e, "RF": rec_r},
		"anchor_scores": scores, "timing": timing, "peak_rss_gb": round(peak_rss_gb(), 2), "n_train": int(len(yb))}
	ry.dump(meta, paths.meta)
	top = sorted(scores, key=lambda r: -r["score"])[:5]
	log("  top anchor candidates (this host, FROZEN rule, information only): " + "; ".join(
		f"{'+'.join(r['set'])} {r['score']:+.3f} ({r['cells']} cells)" for r in top))
	log(f"HOST OK {inputs['dataset']} {flow} total {timing['total_s']:.0f}s peak RSS {meta['peak_rss_gb']} GB -> {paths.meta}")


# ====================================================================== stage 2: combine

@dataclass
class Host:
	flow: int
	meta: dict
	rows: dict
	cells: dict

	@classmethod
	def load(cls, dataset: str, flow: int) -> "Host":
		p = HostPaths.of(dataset, flow)
		if not (ry.exists(p.meta) and p.rows.is_file() and p.cells.is_file()):
			fail(f"host {flow}: no cached host stage under {p.meta.parent} (run `host {flow}` first)")
		meta = ry.load(p.meta)
		if meta["inputs"] != host_inputs(flow):
			fail(f"host {flow}: the cache is stale (inputs changed); re-run `host {flow}`")
		return cls(flow, meta, dict(np.load(p.rows)), dict(np.load(p.cells)))


def check_s(hosts: list[Host], dataset: str) -> list[str]:
	"""Check S: one dataset, distinct seeds, identical encoder cuts, buckets and labels on every host."""
	lines = []
	if any(h.meta["inputs"]["dataset"] != dataset for h in hosts):
		fail(f"check S: a host is not on {dataset}")
	if len({h.meta["inputs"]["seed"] for h in hosts}) != len(hosts):
		fail("check S: two hosts share a seed")
	ref = hosts[0]
	for h in hosts:
		same = {"cuts": h.meta["encoder"] == ref.meta["encoder"],
			"buckets": np.array_equal(h.rows["buckets"], ref.rows["buckets"]),
			"labels": np.array_equal(h.rows["yb"], ref.rows["yb"]) and np.array_equal(h.rows["ym"], ref.rows["ym"])}
		lines.append(f"  host {h.flow} r{h.meta['inputs']['seed']}: encoder {h.meta['encoder']['fingerprint']} "
			+ " ".join(f"{k} {'IDENTICAL' if v else 'DIFFERS'}" for k, v in same.items()))
		if not all(same.values()):
			fail("check S FAILED:\n" + "\n".join(lines))
	return lines + [f"CHECK S (cuts identical on {len(hosts)} hosts): PASS"]


def step2_anchor(hosts: list[Host], rule: str) -> tuple[list[dict], dict]:
	"""Per anchor candidate: per-host sum of the dF1 of its 3 largest eligible cells, min over hosts; pick the max
	(ties: fewer features, then name order).
	frozen:        every cell eligible, every encoded feature a candidate (prereg §2.2 step 2 as frozen 06/12).
	amended_a1a3:  IDS-95 Amendment 1 (Luiz 08/12): A1 a cell is eligible only with <= 20 % of TRAIN rows;
	               A3 features without cut-E cuts are no anchor candidate (singles and pairs). Step 3 unchanged (A2)."""
	no_cuts = {f for f, t in hosts[0].meta["encoder"]["thresholds"].items() if not t}
	rows = []
	for i, cand in enumerate(hosts[0].meta["anchor_scores"]):
		if rule == "amended_a1a3" and no_cuts & set(cand["set"]):
			continue
		per = [host_anchor_score(h, i, rule) for h in hosts]
		rows.append({"i": i, "set": cand["set"], "cells": cand["cells"], "per_host": per, "score": min(per)})
	rows.sort(key=lambda r: (-r["score"], len(r["set"]), sorted(r["set"])))
	return rows, rows[0]


def host_anchor_score(h: Host, i: int, rule: str) -> float:
	d, n = h.cells[f"d{i}"], h.cells[f"c{i}"][:, 0]
	ok = n / n.sum() <= A1_MAX_ROW_SHARE if rule == "amended_a1a3" else np.ones(len(d), dtype=bool)
	return float(np.sort(d[ok])[::-1][:TOP_CELLS].sum())


def step3_cells(hosts: list[Host], pick: dict) -> list[dict]:
	"""Every cell of the chosen partition with its mean error share, per-host dF1 and counts."""
	i = pick["i"]
	keys = hosts[0].cells[f"k{i}"]
	out = []
	for h in hosts:
		if not np.array_equal(h.cells[f"k{i}"], keys):
			fail(f"host {h.flow}: the cells of {pick['set']} differ from host {hosts[0].flow}'s")
	for c, key in enumerate(keys):
		cnts = [h.cells[f"c{i}"][c] for h in hosts]
		errs = [h.meta["oof"]["E"]["fn"] + h.meta["oof"]["E"]["fp"] for h in hosts]
		share = [(x[3] + x[2]) / e for x, e in zip(cnts, errs)]
		d = [float(h.cells[f"d{i}"][c]) for h in hosts]
		out.append({"key": int(key), "n": int(cnts[0][0]), "share": float(np.mean(share)), "share_per_host": share,
			"dF1": float(np.mean(d)), "dF1_per_host": d, "dF1_min": min(d),
			"E_FN": float(np.mean([x[3] for x in cnts])), "E_FP": float(np.mean([x[2] for x in cnts])),
			"RF_FN": float(np.mean([x[7] for x in cnts])), "RF_FP": float(np.mean([x[6] for x in cnts]))})
	return sorted(out, key=lambda r: -r["share"])


def step3_strata(cells: list[dict]) -> list[dict]:
	ok = [c for c in cells if c["share"] >= MIN_ERR_SHARE and c["dF1_min"] >= MIN_DF1]
	return ok[:MAX_STRATA]


def decode_key(key: int, n: int) -> list[int]:
	out = []
	for _ in range(n):
		out.append(key % 256)
		key //= 256
	return out[::-1]


def cell_mask(B: np.ndarray, feats: list[str], aset: list[str], buckets: list[int]) -> np.ndarray:
	m = np.ones(len(B), dtype=bool)
	for f, b in zip(aset, buckets):
		m &= B[:, feats.index(f)] == b
	return m


def step4_positive(hosts: list[Host], member: np.ndarray, cats: list[str]) -> tuple[str, dict]:
	"""The attack category with the most E OOF FN in the cell (summed over the hosts)."""
	yb, ym = hosts[0].rows["yb"] == 1, hosts[0].rows["ym"].astype(int)
	fn = np.zeros(len(cats))
	for h in hosts:
		miss = member & yb & ~h.rows["pe"]
		fn += np.bincount(ym[miss], minlength=len(cats))
	by = {cats[c]: float(fn[c] / len(hosts)) for c in np.argsort(-fn) if fn[c] > 0}
	if not by:
		fail("step 4: the cell has no E OOF false negative on any host; its positive is undefined")
	return next(iter(by)), by


def cv_auc(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
	from sklearn.ensemble import RandomForestClassifier
	from sklearn.metrics import roc_auc_score
	from sklearn.model_selection import StratifiedKFold
	aucs = []
	for tr, ho in StratifiedKFold(FOLDS, shuffle=True, random_state=RF_SEED).split(X, y):
		m = RandomForestClassifier(n_estimators=100, n_jobs=N_JOBS, random_state=RF_SEED).fit(X[tr], y[tr])
		m.set_params(n_jobs=1)  # threaded predict_proba sums trees in varying order: exact ties (duplicate columns) flip
		aucs.append(roc_auc_score(y[ho], m.predict_proba(X[ho])[:, 1]))
	return float(np.mean(aucs)), float(np.std(aucs, ddof=1) / np.sqrt(len(aucs)))


def step5_candidates(feats: list[str], anchors: list[str], thresholds: dict) -> list[str]:
	"""Non-anchor features WITH cut-E cuts: a cut-less feature (a binary flag) has no cut-E bucket, and the production
	SeparatingBitSelector refuses it in a feature set (KeyError in _value_range), so the graft could not run on it."""
	return [f for f in feats if f not in anchors and thresholds[f]]


def step5_features(B: np.ndarray, feats: list[str], cand: list[str], idx: np.ndarray, y: np.ndarray) -> tuple[list, list]:
	"""Greedy forward selection of 7 candidate features on the contrast's 5-fold stratified CV AUC (cut-E buckets);
	ties keep the earlier candidate (encoder order)."""
	chosen, path = [], []
	for step in range(K_FEATURES):
		best = None
		for f in cand:
			if f in chosen:
				continue
			X = B[np.ix_(idx, [feats.index(g) for g in chosen + [f]])].astype(np.float32)
			auc, se = cv_auc(X, y)
			if best is None or auc > best[1]:
				best = (f, auc, se)
		chosen.append(best[0])
		path.append({"k": step + 1, "add": best[0], "cv_auc": best[1], "se": best[2]})
		log(f"    k={step + 1}: + {best[0]:<28} TRAIN 5-fold CV AUC {best[1] * 100:.2f} (SE {best[2] * 100:.2f})")
	return chosen, path


def range_rule(thresholds: list[float], b: int) -> dict:
	"""Bucket b of a thermometer with cuts t (bit j = value >= t[j]) is the raw interval [t[b-1], t[b])."""
	lo = None if b == 0 else thresholds[b - 1]
	hi = None if b >= len(thresholds) else thresholds[b]
	return {"ranges": [[lo, hi]]}


# ---------------------------------------------------------------------- B1-a + q (§2.3)

def scale(w: int, ratio: float) -> int:
	"""round-half-up(W · ratio), at least the 2 anchors + 1 (the IDS-87 B1-a scale)."""
	return max(3, int(w * ratio + 0.5))


def b1a_keys(sources: list[int]) -> dict:
	"""The §2.3 per-stratum widths / coarse widths / q / refine and the fine W step, from the full-TRAIN sources."""
	ratios = [src / GW_SOURCE for src in sources]
	widths, coarse = [], []
	for rank, r in enumerate(ratios):
		ladder, cl = (GW_S_LADDER, GW_S_COARSE) if rank == 0 else (GW_T_LADDER, GW_T_LADDER)
		widths.append(sorted({scale(w, r) for w in ladder}))
		coarse.append(sorted({scale(w, r) for w in cl}))
	return {"ids_graft_widths": widths, "ids_graft_coarse_widths": coarse,
		"ids_graft_qs": [list(GW_Q[k]) for k in range(len(sources))],
		"ids_graft_refine": [k == 0 for k in range(len(sources))],
		"ids_graft_fine_step_w": max(1, int(GW_FINE_STEP * ratios[0] + 0.5)), "ratios": ratios}


# ---------------------------------------------------------------------- pools + check P

def strata_doc(dataset: str, anchors: list[str], strata: list[dict], source: str) -> dict:
	return {"version": MAP_VERSION, "dataset": dataset, "source": source, "anchor_features": anchors,
		"strata": [{k: s[k] for k in ("name", "rule", "positive", "negative", "feature_sets")} for s in strata]}


def in_memory_map(doc: dict):
	"""The map exactly as GraftStrataMap.load parses it (its own _stratum), without a file under the package."""
	from wnn.ids.graft_strata_map import GraftStrataMap
	strata = tuple(GraftStrataMap._stratum(s) for s in doc["strata"])
	return GraftStrataMap(doc["version"], doc["dataset"], tuple(doc["anchor_features"]), strata, Path("<in-memory>"))


def selector(smap, ds):
	"""Production rfgain80_v1, n_jobs capped (a seeded forest is identical for any n_jobs)."""
	from wnn.ids.separating_bit_selector import SeparatingBitSelector

	class CappedSelector(SeparatingBitSelector):
		def _rfgain80(self, idx, y, features):
			from sklearn.ensemble import RandomForestClassifier
			X = np.column_stack([self._buckets(idx, f) for f in features])
			rf = RandomForestClassifier(n_estimators=self.TREES, n_jobs=N_JOBS, random_state=self.RF_SEED).fit(X, y)
			gains = self._split_gains(rf, features)
			return {b for f in features for b in self._kept_bits(gains, f)}

	return CappedSelector(smap, ds)


def check_ranges(smap, ds, B: np.ndarray, feats: list[str], strata: list[dict], anchors: list[str]) -> list[str]:
	"""Each range rule selects exactly its cut-E cell's TRAIN rows (the map reproduces the derivation)."""
	lines = []
	for k, st in enumerate(strata):
		want = cell_mask(B, feats, anchors, st["buckets"])
		got = smap.member_mask(ds, k)
		lines.append(f"  {st['name']}: range rule {int(got.sum()):,} rows, cut-E cell {int(want.sum()):,} rows: "
			f"{'IDENTICAL' if np.array_equal(got, want) else 'DIFFERS'}")
		if not np.array_equal(got, want):
			fail("range rule != cut-E cell:\n" + "\n".join(lines))
	return lines


def pools_and_check_p(smap, ds, hosts: list[Host], strata: list[dict]) -> tuple[dict, list[str]]:
	"""Full-TRAIN pools (pins) and every host's per-fold sources (pool ∪ anchors on the other 4 folds)."""
	sel = selector(smap, ds)
	anchors = set(smap.anchor_bits(ds.encoder))
	n = len(ds.y_train_binary)
	full = sel.pools(np.arange(n))
	pins = {st["name"]: {"pool": len(p), "anchors": len(anchors), "source": len(p | anchors),
		"hash_with_anchors": sel.pool_hash(p | anchors)} for st, p in zip(strata, full)}
	per_fold = {st["name"]: [] for st in strata}
	for h in hosts:
		fold = h.rows["fold"]
		for k in range(FOLDS):
			for st, p in zip(strata, sel.pools(np.flatnonzero(fold != k))):
				per_fold[st["name"]].append({"host": h.flow, "fold": k, "source": len(p | anchors)})
	for name in pins:
		pins[name]["min_fold_source"] = min(r["source"] for r in per_fold[name])
	return pins, per_fold


def check_p(keys: dict, pins: dict, strata: list[dict], hosts: list[Host]) -> list[str]:
	"""Every reachable width <= the stratum's smallest per-fold source; B2-a counts on every best_f1 source."""
	from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	lines, ok = [], True
	for k, st in enumerate(strata):
		reach = reachable_widths(keys, k)
		lim = pins[st["name"]]["min_fold_source"]
		fit = max(reach) <= lim
		ok &= fit
		lines.append(f"  {st['name']}: widths {reach} max {max(reach)} <= smallest per-fold source {lim}: {'OK' if fit else 'FAIL'}")
	cands = GraftCandidate.grid(tuple(map(tuple, keys["ids_graft_coarse_widths"])), tuple(map(tuple, keys["ids_graft_qs"])))
	for h in hosts:
		_, g = best_f1_genome(h.flow)
		lim = FocusedGraft.min_cluster_neurons(g)
		feas = [c for c in cands if c.total_q < lim and not c.is_baseline]
		ok &= bool(feas)
		lines.append(f"  B2-a host {h.flow}: smallest cluster {lim} neurons; {len(feas)} of {len(cands) - 1} non-baseline "
			f"coarse candidates feasible: {'OK' if feas else 'FAIL'}")
	lines.append(f"CHECK P: {'PASS' if ok else 'FAIL'}")
	if not ok:
		fail("check P FAILED:\n" + "\n".join(lines))
	return lines


def reachable_widths(keys: dict, k: int) -> list[int]:
	"""Every width stratum k can carry: its ladder, its coarse widths and (refined) the fine pass, clipped."""
	ws, cw = keys["ids_graft_widths"][k], keys["ids_graft_coarse_widths"][k]
	out = set(ws) | set(cw)
	if keys["ids_graft_refine"][k]:
		step = keys["ids_graft_fine_step_w"]
		out |= {min(max(w + step * j, min(cw)), max(cw)) for w in cw for j in range(-3, 4)}
	return sorted(out)


# ---------------------------------------------------------------------- combine driver

@dataclass
class Combine:
	dataset: str
	hosts: list
	map_root: Path
	out_dir: Path
	report: list
	anchor_rule: str

	def say(self, line: str = "") -> None:
		log(line)
		self.report.append(line)

	def run(self) -> None:
		for line in check_s(self.hosts, self.dataset):
			self.say(line)
		self.say_oof()
		rows, pick = step2_anchor(self.hosts, self.anchor_rule)
		self.say_anchor_table(rows, pick)
		if pick["cells"] <= TOP_CELLS:
			self.degenerate(pick)
		cells = step3_cells(self.hosts, pick)
		strata = step3_strata(cells)
		self.say_cells(cells, pick["set"])
		if not strata:
			self.no_pocket(pick)
		self.finish(pick, strata)

	def degenerate(self, pick: dict) -> None:
		self.say(f"\nThe step-2 pick {pick['set']} has {pick['cells']} cell(s) <= {TOP_CELLS}: its score is the whole-partition "
			"RF substitution, not a choice of cells. The frozen rule cannot be applied as intended; no map written.")
		self.write_report()
		log(f"ANCHOR DEGENERATE {self.dataset} {'+'.join(pick['set'])} ({pick['cells']} cells)")
		raise SystemExit(4)

	def say_oof(self) -> None:
		self.say("\nTRAIN-CV OOF (each model at its own OOF F1-optimal threshold):")
		for h in self.hosts:
			e, r = h.meta["oof"]["E"], h.meta["oof"]["RF"]
			self.say(f"  host {h.flow} r{h.meta['inputs']['seed']} E {h.meta['inputs']['genome_hash']}: E F1 {e['f1']:.3f} FPR "
				f"{e['fpr']:.3f} (FN {e['fn']} FP {e['fp']}) | RF raw F1 {r['f1']:.3f} FPR {r['fpr']:.3f} | gap {r['f1'] - e['f1']:+.3f}")

	def say_anchor_table(self, rows: list[dict], pick: dict) -> None:
		self.say(f"\nStep 2 anchor candidates (score = min over hosts of the sum of the {TOP_CELLS} largest cell dF1s, pp); top 15:")
		for r in rows[:15]:
			self.say(f"  {'+'.join(r['set']):<48} cells {r['cells']:>6}  score {r['score']:+.4f}  per host "
				+ " ".join(f"{x:+.4f}" for x in r["per_host"]))
		self.say(f"PICK anchors {pick['set']} (score {pick['score']:+.4f})")

	def say_cells(self, cells: list[dict], aset: list[str]) -> None:
		self.say(f"\nStep 3 cells of {'+'.join(aset)} (mean over hosts), top 15 by E error share:")
		self.say(f"  {'buckets':<12} {'rows':>9} {'E FN':>8} {'E FP':>8} {'RF FN':>8} {'RF FP':>8} {'share':>7} {'dF1':>8} {'min':>8}")
		for c in cells[:15]:
			b = decode_key(c["key"], len(aset))
			self.say(f"  {str(b):<12} {c['n']:>9,} {c['E_FN']:>8.0f} {c['E_FP']:>8.0f} {c['RF_FN']:>8.0f} {c['RF_FP']:>8.0f} "
				f"{c['share'] * 100:>6.1f}% {c['dF1']:>+8.3f} {c['dF1_min']:>+8.3f}")

	def no_pocket(self, pick: dict) -> None:
		self.say(f"\nNo cell of {pick['set']} holds >= {MIN_ERR_SHARE:.0%} of E's OOF errors with dF1 >= +{MIN_DF1} on every host.")
		self.write_report()
		log(f"NO POCKET {self.dataset}")
		raise SystemExit(3)

	def finish(self, pick: dict, cells: list[dict]) -> None:
		h0 = self.hosts[0]
		feats, B = h0.meta["encoder"]["features"], h0.rows["buckets"]
		strata = self.build_strata(pick["set"], cells, feats, B)
		doc = strata_doc(self.dataset, pick["set"], strata, self.source_text())
		ds = load_train(host_settings(flow_row(h0.flow)[2]), tuple(h0.meta["encoder"]["features"]))
		smap = in_memory_map(doc)
		smap.check_dataset(ds)
		for line in check_ranges(smap, ds, B, feats, strata, pick["set"]):
			self.say(line)
		self.say("\nPools (rfgain80_v1, full TRAIN; per-fold = every host's 5 fold-outs):")
		pins, per_fold = pools_and_check_p(smap, ds, self.hosts, strata)
		keys = b1a_keys([pins[s["name"]]["source"] for s in strata])
		self.say_pins(pins, keys)
		for line in check_p(keys, pins, strata, self.hosts):
			self.say(line)
		self.write_outputs(doc, pins, per_fold, keys, strata, pick)

	def build_strata(self, aset: list[str], cells: list[dict], feats: list[str], B: np.ndarray) -> list[dict]:
		cats = self.hosts[0].meta["category_names"]
		thr = self.hosts[0].meta["encoder"]["thresholds"]
		out = []
		for rank, c in enumerate(cells):
			buckets = decode_key(c["key"], len(aset))
			member = cell_mask(B, feats, aset, buckets)
			pos, fn_by = step4_positive(self.hosts, member, cats)
			pm = member & (self.hosts[0].rows["ym"] == cats.index(pos))
			nm = member & (self.hosts[0].rows["yb"] == 0)
			idx = np.flatnonzero(pm | nm)
			name = f"X{rank + 1}"
			self.say(f"\n{name}: cell {dict(zip(aset, buckets))} share {c['share'] * 100:.1f}% dF1 {c['dF1']:+.3f} "
				f"(min {c['dF1_min']:+.3f}); E FN by category {fn_by}; contrast {pos} {int(pm.sum()):,} vs benign {int(nm.sum()):,}")
			if pm.sum() == 0 or nm.sum() == 0:
				fail(f"{name}: the contrast {pos} vs benign has an empty side")
			cand = step5_candidates(feats, aset, thr)
			chosen, path = self.features(aset, buckets, pos, B, feats, cand, idx, pm[idx].astype(int))
			rule = {f: range_rule(thr[f], b) for f, b in zip(aset, buckets)}
			out.append({"name": name, "rule": rule, "positive": pos, "negative": "benign", "feature_sets": [chosen],
				"buckets": buckets, "cell": c, "path": path, "contrast": [int(pm.sum()), int(nm.sum())]})
		return out

	def features(self, aset: list, buckets: list, pos: str, B: np.ndarray, feats: list, cand: list, idx: np.ndarray,
			y: np.ndarray):
		"""Step 5, cached in out_dir by (hosts, cell, positive, contrast rows): a re-run of combine does not refit it."""
		path = self.out_dir / "step5_cache.yaml"
		# WNN-14: the key was json.dumps([...]) (no sort_keys); a pre-WNN-12 cache keyed that way simply misses (refit)
		key = canonical_key_text([COMBINE_VERSION, self.anchor_rule, sorted(h.flow for h in self.hosts), aset, buckets, pos, cand, hashlib.sha256(idx.tobytes()).hexdigest()])
		cache = ry.load_or(path, {})
		if key in cache:
			self.say(f"    step 5 cached: {cache[key][0]}")
			return cache[key]
		chosen, steps = step5_features(B, feats, cand, idx, y)
		cache[key] = [chosen, steps]
		self.out_dir.mkdir(parents=True, exist_ok=True)
		ry.dump(cache, path)
		return chosen, steps

	def say_pins(self, pins: dict, keys: dict) -> None:
		for name, p in pins.items():
			self.say(f"  {name}: pool {p['pool']} + {p['anchors']} anchor bits = source {p['source']} (hash "
				f"{p['hash_with_anchors']}); smallest per-fold source {p['min_fold_source']}")
		self.say(f"\nB1-a (ratio = source / {GW_SOURCE}): ratios {[round(r, 4) for r in keys['ratios']]}")
		for k in ("ids_graft_widths", "ids_graft_coarse_widths", "ids_graft_qs", "ids_graft_refine", "ids_graft_fine_step_w"):
			self.say(f"  {k} = {ry.dumps_line(keys[k])}")

	def source_text(self) -> str:
		hs = ", ".join(f"{h.flow} (r{h.meta['inputs']['seed']})" for h in self.hosts)
		return (f"IDS-95 (docs/ids_cicids_ciciot_gw_transfer_prereg.md §2.2, anchor rule {self.anchor_rule}"
			f"{' = Amendment 1, Luiz 08/12: A1 step-2 cells <= 20 % of TRAIN rows, A2 step 3 unchanged, A3 no cut-less anchor' if self.anchor_rule == 'amended_a1a3' else ' = frozen 06/12'}"
			f"): anchors by the TRAIN-only anchor rule and strata "
			f"by the IDS-87b rule from the TRAIN 5-fold CV OOF errors of the E hosts {hs}; one 7-feature set per stratum "
			"by greedy forward selection (TRAIN 5-fold CV AUC, cut-E buckets); range rules = cut-E bucket intervals. "
			"No VAL or TEST. scripts/ids95_derive_strata.py")

	def write_outputs(self, doc: dict, pins: dict, per_fold: dict, keys: dict, strata: list[dict], pick: dict) -> None:
		path = ry.dump(doc, self.map_root / MAP_VERSION / f"{self.dataset}.yaml")
		derive = {"dataset": self.dataset, "hosts": [h.flow for h in self.hosts], "map_path": str(path),
			# map_sha256 = the map FILE's bytes (checked by ids95_queue_graft_flows)
			"map_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "anchors": pick["set"], "anchor_score": pick["score"],
			"strata": [{k: s[k] for k in ("name", "positive", "buckets", "feature_sets", "path", "contrast", "cell")} for s in strata],
			"pins": pins, "per_fold_sources": per_fold, "graft_keys": {k: v for k, v in keys.items() if k != "ratios"},
			"ratios": keys["ratios"], "provisional": len(self.hosts) != 3, "anchor_rule": self.anchor_rule,
			"combine_version": COMBINE_VERSION}
		self.out_dir.mkdir(parents=True, exist_ok=True)
		derive_path = ry.dump(derive, self.out_dir / "derive.yaml")
		self.say(f"\nmap -> {path}\nderive -> {derive_path}")
		self.write_report()
		log(f"STRATA OK {self.dataset} {','.join(s['name'] for s in strata)}")

	def write_report(self) -> None:
		self.out_dir.mkdir(parents=True, exist_ok=True)
		(self.out_dir / "derive_report.txt").write_text("\n".join(self.report) + "\n")


def run_combine(dataset: str, flows: list[int], map_root: Path | None, info_only: bool, anchor_rule: str) -> None:
	if dataset not in GRAFT_DATASETS and not info_only:
		fail(f"{dataset}: not an IDS-95 graft dataset {GRAFT_DATASETS} (use --info-only for the check-S information item)")
	provisional = map_root is not None
	if not provisional and len(flows) != 3:
		fail(f"combine needs the 3 hosts of {dataset} (got {flows}); a provisional run needs --map-root <scratch>")
	if provisional and map_root.resolve() == MAP_ROOT.resolve():
		fail("--map-root must be a scratch directory, never the package's graft_strata")
	if len(set(flows)) != len(flows):
		fail(f"repeated host in {flows}")
	out_dir = (map_root / "derive" / dataset) if provisional else (OUT_ROOT / dataset)
	c = Combine(dataset, [Host.load(dataset, f) for f in flows], map_root or MAP_ROOT, out_dir, [], anchor_rule)
	c.say(f"IDS-95 strata derivation {dataset}, hosts {flows}{' (PROVISIONAL)' if provisional else ''}; anchor rule {anchor_rule} (combine v{COMBINE_VERSION}); {time.strftime('%d/%m/%Y %H:%M')}")
	if info_only:
		info_item(c)
		return
	c.run()


def info_item(c: Combine) -> None:
	"""Check S information item: what the step-2 anchor rule picks (and its step-3 cells); writes no map."""
	for line in check_s(c.hosts, c.dataset):
		c.say(line)
	c.say_oof()
	rows, pick = step2_anchor(c.hosts, c.anchor_rule)
	c.say_anchor_table(rows, pick)
	cells = step3_cells(c.hosts, pick)
	c.say_cells(cells, pick["set"])
	c.say(f"strata by the step-3 rule: {[decode_key(x['key'], len(pick['set'])) for x in step3_strata(cells)]}")
	c.write_report()
	log(f"INFO OK {c.dataset} anchors {pick['set']}")


def main() -> None:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="stage", required=True)
	h = sub.add_parser("host")
	h.add_argument("flow", type=int)
	h.add_argument("--force", action="store_true", help="recompute even when cached")
	c = sub.add_parser("combine")
	c.add_argument("dataset", choices=sorted(DATASETS))
	c.add_argument("flows", type=int, nargs="+")
	c.add_argument("--map-root", type=Path, default=None, help="scratch root for a PROVISIONAL map (1-2 hosts allowed)")
	c.add_argument("--info-only", action="store_true", help="steps 2-3 only, no map (the check-S information item)")
	c.add_argument("--anchor-rule", choices=ANCHOR_RULES, default="amended_a1a3",
		help="step-2 rule: amended_a1a3 (IDS-95 Amendment 1, Luiz 08/12; default) | frozen (the 06/12 prereg, provenance)")
	a = ap.parse_args()
	try:
		if a.stage == "host":
			run_host(a.flow, a.force)
		else:
			run_combine(a.dataset, a.flows, a.map_root, a.info_only, a.anchor_rule)
	except SystemExit:
		raise
	except Exception as e:  # noqa: BLE001 - any failure is a clear non-zero exit for the waiter
		import traceback
		traceback.print_exc()
		fail(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
	main()
