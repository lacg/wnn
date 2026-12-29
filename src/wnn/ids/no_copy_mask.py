"""NoCopyMask: the TEST rows of one split that have no exact copy in TRAIN on one feature list (IDS-103)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NoCopyMask:
	keep: np.ndarray   # bool per TEST row, file order: True = no copy in TRAIN
	labels: np.ndarray # binary label per TEST row, file order (the alignment check)
	info: dict         # split, features, file hashes, counts

	def check_rows(self, labels: np.ndarray) -> None:
		"""Refuse a model whose TEST rows are not the mask's rows in the same order."""
		if not np.array_equal(np.asarray(labels, dtype=np.int64), self.labels.astype(np.int64)):
			raise ValueError(f"no-copy mask {self.info['key']}: the TEST labels differ from the file's; other rows or another order")
