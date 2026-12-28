"""Which rows of one part have an exact copy in another: a 64-bit hash of each row over chosen columns (IDS-199).

Values are compared as stored (float64), before any encoding. A missing value equals a missing value, -0.0 equals
0.0, text is compared as text. The label is never part of the row."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LABELS = {"id", "label", "Label", "Label_orig", "attack_cat", "Attack_cat", "attack_class"}
IP_PORT = {"srcip", "dstip", "sport", "dsport"}
BLOCK = 8


def loader_features(columns: list) -> list:
	"""Every feature the loaders can encode: no label, no id, no address or port of the UNSW files."""
	return sorted(set(columns) - LABELS - IP_PORT)


def row_hash(path: Path, columns: list) -> np.ndarray:
	"""uint64 per row over `columns`, read a few columns at a time to bound memory."""
	total = None
	for i in range(0, len(columns), BLOCK):
		frame = pq.read_table(path, columns=columns[i:i + BLOCK]).to_pandas()
		for c in frame.columns:
			numeric = pd.api.types.is_numeric_dtype(frame[c])
			frame[c] = frame[c].astype(np.float64) + 0.0 if numeric else frame[c].fillna("").astype(str)
		h = pd.util.hash_pandas_object(frame, index=False).to_numpy()
		total = h if total is None else total * np.uint64(1000003) + h
	return total


def has_copy(held: Path, train: Path, columns: list) -> np.ndarray:
	"""bool per row of `held`: its values on `columns` occur in `train`, whatever the label."""
	return np.isin(row_hash(held, columns), row_hash(train, columns))
