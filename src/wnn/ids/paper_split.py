"""The paper split (IDS-103): a second 80/10/10 split per dataset, for the final numbers only.

`random_3way` is where recipes are chosen. `random_3way_paper` has the same row pool, but its TEST and
VAL are drawn only from the old TRAIN rows; every old TEST and VAL row sits in the new TRAIN. See
docs/ids103_paper_split.md. This module holds the name and the pure draw; paper_split_store.py reads the files.
"""

from __future__ import annotations

import numpy as np

SELECTION_SPLIT = "random_3way"
PAPER_SPLIT = "random_3way_paper"
PAPER_SPLIT_SEED = 199   # the story's old number; the split is drawn, so it never changes
PARTS = ("train", "test", "validation")
THREE_WAY_SPLITS = ("temporal_3way", SELECTION_SPLIT, PAPER_SPLIT)


def is_three_way(split: str) -> bool:
	"""True for a split with its own VAL partition (Protocol v2)."""
	return split in THREE_WAY_SPLITS


def draw_paper_split(y_train: np.ndarray, y_test: np.ndarray, y_val: np.ndarray, seed: int) -> dict[str, np.ndarray]:
	"""Row ids of the new parts. A row id is the position in concat(old train, old test, old validation).
	Same part sizes as the old split, stratified on the binary label, like the old one."""
	from sklearn.model_selection import train_test_split
	n_train, n_test, n_val = len(y_train), len(y_test), len(y_val)
	kept, held = train_test_split(np.arange(n_train), test_size=n_test + n_val, random_state=seed, stratify=y_train)
	test, val = train_test_split(held, test_size=n_val, random_state=seed, stratify=y_train[held])
	train = np.concatenate([kept, np.arange(n_train, n_train + n_test + n_val)])
	return {"train": np.random.RandomState(seed).permutation(train), "test": test, "validation": val}


def check_row_ids(ids: dict[str, np.ndarray], n_old_train: int, n_pool: int) -> None:
	"""Raise unless the parts are disjoint, cover the pool, and hold no old TEST / VAL row outside TRAIN."""
	every = np.concatenate([ids[p] for p in PARTS])
	if len(every) != n_pool or not np.array_equal(np.sort(every), np.arange(n_pool)):
		raise ValueError("paper split: the parts overlap or do not cover the row pool")
	for part in ("test", "validation"):
		if ids[part].max() >= n_old_train:
			raise ValueError(f"paper split: {part} holds an old TEST / VAL row")


def require_paper_split_scope(params: dict) -> None:
	"""Refuse flow params that would carry choices made on the old split into a paper-split flow."""
	if params.get("ids_split") != PAPER_SPLIT:
		return
	if params.get("seed_from_leaderboard") or params.get("grid_source") == "leaderboard":
		raise ValueError(f"ids_split={PAPER_SPLIT!r} refuses leaderboard seeding: those genomes were ranked on TEST rows")


def require_paper_ranking(split: str, feature_selection: str, ranking: str) -> None:
	"""On the paper split a feature list must be ranked on its own TRAIN."""
	if split == PAPER_SPLIT and feature_selection != "all" and ranking != "train_only":
		raise ValueError(
			f"split {PAPER_SPLIT!r} with feature_selection={feature_selection!r} needs ids_feature_ranking='train_only' "
			f"(got {ranking!r}): the legacy lists were ranked on rows that can be in its TEST or VAL")
