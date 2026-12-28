"""The no-copy score (IDS-199): the reported predictions, scored again on the TEST rows without a copy in TRAIN.

Predictions come in, so the model, its threshold and the main score are untouched. Metrics are the worker's own
(Rust multiclass_metrics_from_predictions), for the WNN and for the trees alike."""

from __future__ import annotations

import numpy as np

from .no_copy_mask import NoCopyMask


def score_rows(predictions: np.ndarray, labels: np.ndarray) -> dict:
	"""Percent F1 (macro), attack recall, FPR and accuracy, with [tn, fp, fn, tp]."""
	from wnn.accel import require_accel
	n = len(labels)
	row = require_accel().multiclass_metrics_from_predictions([0.0] * (2 * n), np.asarray(predictions, dtype=np.uint32).tolist(),
		np.asarray(labels, dtype=np.int64).tolist(), 2, 0, "predictions")   # the zero scores feed only the CE, not returned
	acc, macro_f1, fpr, confusion, recall = row[3], row[4], row[6], row[7], row[9]
	return {"rows": n, "f1": 100 * macro_f1, "recall": 100 * recall[1], "fpr": 100 * fpr, "acc": 100 * acc,
		"cm": [int(c) for c in confusion]}


def main_and_no_copy(predictions: np.ndarray, labels: np.ndarray, mask: NoCopyMask) -> dict:
	"""The same predictions on the whole TEST and on its no-copy rows."""
	mask.check_rows(labels)
	predictions, labels = np.asarray(predictions), np.asarray(labels)
	return {"main": score_rows(predictions, labels), "no_copy": score_rows(predictions[mask.keep], labels[mask.keep])}
