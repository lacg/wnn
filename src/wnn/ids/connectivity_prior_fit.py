"""
Train-only Random-Forest importance per ENCODED bit — the weights behind flow param
`ids_connectivity_prior` (worker ABI 35, Plane IDS-97).

Definition (the IDS-97 probe's, scripts/ids97_lever_probe.py + the conn_prior probes):
	RandomForestClassifier(n_estimators=100, random_state=<flow seed>) fitted on the
	encoded bool bits of dataset.X_train (the 80 % TRAIN partition) against the BINARY
	labels; importance = feature_importances_ (impurity / MDI — never a permutation
	importance on val or test). Draw weights = importance + 1e-7 (a zero-importance bit
	stays reachable, as in the probes). FIXED: there is no sharpness / mix / top-k knob,
	so nothing here can be tuned on any partition.

"rf_importance_train_shuffled" (the control arm) permutes the SAME weights over the
bits with a fixed seed (flow seed ^ SHUFFLE_SALT): identical entropy, wrong bits.

Scope (leak note): the IDS genome is shared by all K folds (one wiring, K-fold mean
fitness), so the prior is train-wide: fold k's held-out labels were seen by the RF —
the classic "feature selection outside CV" bias, the same standing as the train-only
cut-E fit. The fit never sees a val or test row (asserted below).

The importance is computed once per (data, seed) and cached on disk keyed by a
content hash of the TRAIN bits + labels, the seed and the fit definition.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

# Bump when the importance definition changes (re-keys the disk cache AND the test-cache key "cp=").
PRIOR_FIT_VERSION = "rf1"
RF_TREES = 100
RF_JOBS = 6
IMPORTANCE_FLOOR = 1e-7
SHUFFLE_SALT = 0x53485546   # "SHUF"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "wnn" / "ids_connectivity_prior"


@dataclass(frozen=True)
class PriorFit:
	"""Raw per-bit importance (unfloored, unshuffled) + where it came from."""
	importance: np.ndarray
	n_train_rows: int
	cache_file: Path
	cache_hit: bool


def fit_train_importance(dataset, seed: int, log: Callable[[str], None],
		cache_dir: Path = DEFAULT_CACHE_DIR) -> PriorFit:
	"""The flow's train-only RF importance, from the disk cache or a fresh fit."""
	X, y = train_matrix(dataset)
	path = Path(cache_dir) / f"{_cache_key(X, y, seed)}.npy"
	if path.exists():
		return PriorFit(np.load(path), len(y), path, True)
	t0 = time.time()
	importance = _fit(X, y, seed)
	path.parent.mkdir(parents=True, exist_ok=True)
	tmp = path.with_suffix(".tmp.npy")
	np.save(tmp, importance)
	tmp.replace(path)
	log(f"  [PRIOR] RF importance fitted on {len(y):,} TRAIN rows x {X.shape[1]} bits in {time.time() - t0:.0f}s -> {path}")
	return PriorFit(importance, len(y), path, False)


def train_matrix(dataset) -> tuple[np.ndarray, np.ndarray]:
	"""(bool bits, binary labels) of the TRAIN partition — and nothing else. The
	datasets carry no row ids, so the guard is structural: the matrix IS
	dataset.X_train (never X_val / X_test), its rows match y_train_binary, and the
	val/test partitions are distinct objects (the HF split files are disjoint)."""
	X_train = dataset.X_train
	for name in ("X_test", "X_val"):
		other = getattr(dataset, name, None)
		if other is not None and other is X_train:
			raise AssertionError(f"connectivity prior: dataset.X_train is dataset.{name} — refusing to fit on it")
	y = np.asarray(dataset.y_train_binary)
	if len(X_train) != len(y):
		raise AssertionError(f"connectivity prior: {len(X_train):,} TRAIN rows but {len(y):,} TRAIN labels")
	X = X_train.to_numpy_bool()
	if X.shape != (len(y), X_train.total_bits):
		raise AssertionError(f"connectivity prior: TRAIN matrix {X.shape} != ({len(y)}, {X_train.total_bits})")
	return X, y


def _fit(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
	from sklearn.ensemble import RandomForestClassifier
	rf = RandomForestClassifier(n_estimators=RF_TREES, n_jobs=RF_JOBS, random_state=int(seed))
	rf.fit(X, y)
	return np.asarray(rf.feature_importances_, dtype=np.float64)


def _cache_key(X: np.ndarray, y: np.ndarray, seed: int) -> str:
	import sklearn
	h = hashlib.sha256()
	h.update(f"{PRIOR_FIT_VERSION}|trees={RF_TREES}|seed={int(seed)}|sk={sklearn.__version__}|{X.shape}".encode())
	h.update(np.packbits(X, axis=1).tobytes())
	h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
	return h.hexdigest()[:32]


def prior_weights(importance: np.ndarray, mode: str, seed: int) -> np.ndarray:
	"""Draw weights for `mode`: importance + floor; shuffled over bits for the control."""
	w = np.asarray(importance, dtype=np.float64) + IMPORTANCE_FLOOR
	if mode == "rf_importance_train":
		return w
	if mode == "rf_importance_train_shuffled":
		return w[np.random.default_rng(int(seed) ^ SHUFFLE_SALT).permutation(len(w))]
	raise ValueError(f"ids_connectivity_prior={mode!r} has no weights")
