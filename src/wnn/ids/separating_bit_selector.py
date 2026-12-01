"""SeparatingBitSelector: the IDS focused graft's TRAIN-only separating-bit pools (IDS-86).

Rule `rfgain80_v1` (docs/ids_focused_fine_sweep_and_strata.md A.1.5): per stratum and per
feature set, a bucket random forest (200 trees, random_state 20421) on the stratum's TRAIN
rows, positive category vs benign; every split's weighted impurity decrease is credited to the
thermometer bit that split encodes; per feature, keep the bits holding 80 % of its gain plus
the crossing bit. The stratum's pool is the union over its feature sets.

A bucket is the count of set value bits of a feature's thermometer (bit j = value >=
threshold j), i.e. `searchsorted(thresholds, value, side="right")` — the encoding the WNN sees.
`pools(rows)` fits on the given TRAIN rows only: the 4 training folds of a K-fold part, or all
of TRAIN for the refit. The held-out fold never enters. This is TRAIN preprocessing of the
encoder-fit class (precedent: xgb_split_cuts), not a search loop or a metric, so it is Python.
"""

from __future__ import annotations

import hashlib
from enum import Enum

import numpy as np


class SeparatingBitRule(str, Enum):
	RFGAIN80_V1 = "rfgain80_v1"


class SeparatingBitSelector:
	"""Per-stratum separating-bit pools over a row subset of TRAIN."""

	TREES = 200
	RF_SEED = 20421
	KEEP_SHARE = 0.8

	def __init__(self, strata_map, dataset, rule: SeparatingBitRule = SeparatingBitRule.RFGAIN80_V1):
		if rule != SeparatingBitRule.RFGAIN80_V1:
			raise ValueError(f"unknown separating-bit rule {rule!r}")
		strata_map.check_dataset(dataset)
		self.rule = rule
		self._map = strata_map
		self._encoder = dataset.encoder
		self._packed = dataset.X_train.as_packed_uint8()
		self._n_train = len(dataset.y_train_binary)
		self._contrast = [self._contrast_mask(dataset, k) for k in range(len(strata_map.strata))]

	def _contrast_mask(self, dataset, k: int) -> tuple[np.ndarray, np.ndarray]:
		"""(rows in stratum k's contrast, their positive flag), over all TRAIN rows."""
		member = self._map.member_mask(dataset, k)
		pos, neg = self._map.label_masks(dataset, k)
		return member & (pos | neg), member & pos

	def pools(self, rows) -> tuple[frozenset, ...]:
		"""Per stratum (map order), the separating bits fitted on TRAIN `rows` only."""
		keep = np.zeros(self._n_train, dtype=bool)
		keep[np.asarray(rows, dtype=np.int64)] = True
		return tuple(self._stratum_pool(k, keep) for k in range(len(self._contrast)))

	def _stratum_pool(self, k: int, keep: np.ndarray) -> frozenset:
		contrast, positive = self._contrast[k]
		idx = np.flatnonzero(contrast & keep)  # ascending TRAIN order (parity with the reference)
		y = positive[idx].astype(int)
		bits: set[int] = set()
		for features in self._map.strata[k].feature_sets:
			bits |= self._rfgain80(idx, y, features)
		return frozenset(bits)

	def _rfgain80(self, idx: np.ndarray, y: np.ndarray, features: tuple[str, ...]) -> set[int]:
		from sklearn.ensemble import RandomForestClassifier
		X = np.column_stack([self._buckets(idx, f) for f in features])
		rf = RandomForestClassifier(n_estimators=self.TREES, n_jobs=4, random_state=self.RF_SEED).fit(X, y)
		gains = self._split_gains(rf, features)
		return {b for f in features for b in self._kept_bits(gains, f)}

	def _value_range(self, feature: str) -> tuple[int, int]:
		"""[start, end) of the feature's thermometer VALUE bits (a leading invalid flag skipped)."""
		start, end = self._encoder.feature_bit_ranges()[feature]
		n_thr = len(self._encoder.thresholds_[feature])
		return end - n_thr, end

	def _buckets(self, idx: np.ndarray, feature: str) -> np.ndarray:
		a, b = self._value_range(feature)
		lo, hi = a // 8, (b - 1) // 8 + 1
		block = np.unpackbits(self._packed[idx, lo:hi], axis=1, bitorder="little")
		return block[:, a - lo * 8:b - lo * 8].sum(axis=1).astype(np.int64)

	def _split_gains(self, rf, features: tuple[str, ...]) -> dict[tuple[str, int], float]:
		"""Weighted impurity decrease per (feature, bit), summed over trees and nodes in order."""
		acc: dict[tuple[str, int], float] = {}
		for est in rf.estimators_:
			t = est.tree_
			for nd in range(t.node_count):
				f = t.feature[nd]
				if f < 0:
					continue
				l, r = t.children_left[nd], t.children_right[nd]
				g = (t.weighted_n_node_samples[nd] * t.impurity[nd] - t.weighted_n_node_samples[l] * t.impurity[l]
					- t.weighted_n_node_samples[r] * t.impurity[r])
				key = (features[f], self._value_range(features[f])[0] + int(np.floor(t.threshold[nd])))
				acc[key] = acc.get(key, 0) + g
		return acc

	def _kept_bits(self, gains: dict, feature: str) -> list[int]:
		"""The bits holding KEEP_SHARE of the feature's gain (descending gain) + the crossing bit."""
		ranked = sorted(gains.items(), key=lambda kv: -kv[1])
		mine = [(key[1], g) for key, g in ranked if key[0] == feature]
		if not mine or sum(v for _, v in mine) <= 0:
			return []  # the forest never split on it (tiny fixtures); the reference would raise
		g = np.asarray([v for _, v in mine], dtype=np.float64)
		share = np.cumsum(g) / g.sum()
		kept = [b for (b, _), s in zip(mine, share) if s <= self.KEEP_SHARE]
		return kept + [next(b for (b, _), s in zip(mine, share) if s > self.KEEP_SHARE)]

	@staticmethod
	def pool_hash(bits) -> str:
		"""sha256 of the comma-joined sorted bit list, first 16 hex characters (the IDS-86 hash)."""
		return hashlib.sha256(",".join(map(str, sorted(int(b) for b in bits))).encode()).hexdigest()[:16]
