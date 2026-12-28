"""NoCopyMaskStore: builds the no-copy mask of a dataset, split and feature list once, and keeps it on the WD drive.

A TEST row is a copy when its values on the features the model reads, before encoding, equal those of any TRAIN
row, whatever the label. The key holds the rule version, the split, the feature list and the hash of both files, so
every model of one dataset and feature list gets the same rows. Counts only: no model, no score."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from wnn.io import research_yaml as ry
from .no_copy_mask import NoCopyMask
from .paper_split_store import file_sha256
from .row_copies import has_copy, loader_features
from .split_files import split_part_file

DEFAULT_ROOT = Path("/Volumes/20260401-WDBlack-SN850X-2TB/wnn/ids_no_copy/masks")
RULE = "raw_model_features_v1"
REPOS = {"unsw-nb15": "lacg030175/UNSW-NB15", "cicids2017": "lacg030175/CICIDS2017",
	"ciciot2023_neto_subsample": "lacg030175/CIC-IoT-2023-neto-subsample"}


def class_counts(y: np.ndarray, rows: np.ndarray) -> dict:
	"""Benign and attack rows inside a row selection."""
	return {"rows": int(rows.sum()), "benign": int((y[rows] == 0).sum()), "attack": int((y[rows] == 1).sum())}


class NoCopyMaskStore:

	def __init__(self, root: Path = DEFAULT_ROOT, part_file=split_part_file):
		"""part_file(repo, split, part) -> parquet path (the tests pass their own)."""
		self._root = Path(root)
		self._part_file = part_file

	def get(self, dataset: str, split: str, features: list) -> NoCopyMask:
		"""The cached mask, built on first use. The order of `features` does not matter."""
		if dataset not in REPOS:
			raise ValueError(f"no-copy mask: unknown dataset {dataset!r}; known: {sorted(REPOS)}")
		files = {p: self._part_file(REPOS[dataset], split, p) for p in ("train", "test")}
		identity = {"rule": RULE, "dataset": dataset, "split": split, "features": sorted(features),
			"sha256": {p: file_sha256(f) for p, f in files.items()}}
		key = hashlib.sha256(ry.dumps_line(identity, sort_keys=True).encode()).hexdigest()[:16]
		stem = self._root / f"{dataset}_{split}_{key}"
		if not stem.with_suffix(".yaml").is_file():
			self._build(files, {"key": key, **identity}, stem)
		return self._read(stem, key)

	@staticmethod
	def _build(files: dict, identity: dict, stem: Path) -> None:
		y = pq.read_table(files["test"], columns=["label"])["label"].to_numpy().astype(np.int8)
		copy = has_copy(files["test"], files["train"], identity["features"])
		every = loader_features(pq.ParquetFile(files["test"]).schema_arrow.names)
		copy_every = has_copy(files["test"], files["train"], every)
		info = {**identity, "test": class_counts(y, np.ones(len(y), dtype=bool)), "no_copy": class_counts(y, ~copy),
			"copies": class_counts(y, copy), "copies_on_all_features": {"features": len(every), **class_counts(y, copy_every)}}
		stem.parent.mkdir(parents=True, exist_ok=True)
		tmp = stem.with_name(f"{stem.name}.{os.getpid()}.tmp.npz")
		np.savez_compressed(tmp, keep=~copy, labels=y)
		os.replace(tmp, stem.with_suffix(".npz"))
		ry.dump(info, stem.with_suffix(".yaml"))   # written last: its presence marks a complete mask

	@staticmethod
	def _read(stem: Path, key: str) -> NoCopyMask:
		info = ry.load(stem.with_suffix(".yaml"))
		with np.load(stem.with_suffix(".npz")) as z:
			mask = NoCopyMask(z["keep"], z["labels"], info)
		if info["key"] != key or class_counts(mask.labels, mask.keep) != info["no_copy"]:
			raise ValueError(f"no-copy mask {stem}: the rows do not match the recorded counts")
		return mask
