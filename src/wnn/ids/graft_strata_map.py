"""GraftStrataMap: the versioned per-dataset strata map of the IDS focused graft (IDS-86).

A map file (`graft_strata/<version>/<dataset>.yaml`) names the anchor features and the
strata. Each stratum has a raw-column rule (column -> allowed values, or since IDS-95 column ->
{"ranges": [[lo, hi], ...]}: a union of half-open raw-value intervals [lo, hi), null = unbounded,
for continuous anchors such as cut-E buckets), a positive attack
category, the negative class ("benign" = binary label 0) and the feature sets its separating
bits are fitted on. Strata are read on TRAIN only, from the raw columns the loader retained
(`IDSDataset.train_columns`). See docs/ids_focused_graft_phase_design.md §2.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wnn.io import research_yaml as ry

STRATA_ROOT = Path(__file__).parent / "graft_strata"


@dataclass(frozen=True)
class GraftRangeRule:
	"""A union of half-open raw-value intervals [lo, hi) (None = unbounded); tightly coupled to GraftStratum.
	Sorted and non-overlapping by construction (`parse` refuses anything else)."""
	intervals: tuple[tuple[float | None, float | None], ...]

	@classmethod
	def parse(cls, column: str, raw: dict) -> "GraftRangeRule":
		if set(raw) != {"ranges"} or not isinstance(raw["ranges"], list) or not raw["ranges"]:
			raise ValueError(f"rule {column!r}: a dict rule must be exactly {{'ranges': [[lo, hi], ...]}}, got {raw!r}")
		ivs = []
		for iv in raw["ranges"]:
			if not isinstance(iv, list) or len(iv) != 2:
				raise ValueError(f"rule {column!r}: interval {iv!r} must be [lo, hi]")
			lo, hi = (None if b is None else float(b) for b in iv)
			if lo is not None and hi is not None and not lo < hi:
				raise ValueError(f"rule {column!r}: interval [{lo}, {hi}) is empty (need lo < hi)")
			ivs.append((lo, hi))
		ivs.sort(key=lambda t: -np.inf if t[0] is None else t[0])
		for (_, h0), (l1, _) in zip(ivs, ivs[1:]):
			if h0 is None or l1 is None or l1 < h0:
				raise ValueError(f"rule {column!r}: intervals {ivs} overlap")
		return cls(tuple(ivs))

	def mask(self, column: str, values: np.ndarray) -> np.ndarray:
		x = np.asarray(values, dtype=np.float64)
		if np.isnan(x).any():
			raise ValueError(f"rule {column!r}: TRAIN column has NaN; a range rule cannot place it")
		out = np.zeros(len(x), dtype=bool)
		for lo, hi in self.intervals:
			m = np.ones(len(x), dtype=bool)
			if lo is not None:
				m &= x >= lo
			if hi is not None:
				m &= x < hi
			out |= m
		return out


@dataclass(frozen=True)
class GraftStratum:
	"""One stratum of the map (tightly coupled to GraftStrataMap)."""
	name: str
	rule: tuple[tuple[str, "tuple | GraftRangeRule"], ...]
	positive: str
	negative: str
	feature_sets: tuple[tuple[str, ...], ...]


class GraftStrataMap:
	"""A loaded, validated strata map. Domain logic only: which TRAIN rows are in a stratum,
	which rows are its positives / negatives, and which encoded bits are the anchors."""

	def __init__(self, version: str, dataset_name: str, anchor_features: tuple[str, ...],
			strata: tuple[GraftStratum, ...], path: Path):
		self.version = version
		self.dataset_name = dataset_name
		self.anchor_features = anchor_features
		self.strata = strata
		self.path = path

	@classmethod
	def load(cls, version: str, dataset_name: str, names: tuple[str, ...] | None = None) -> "GraftStrataMap":
		"""The map file of (version, dataset), restricted to `names` (map order kept)."""
		path = ry.find(STRATA_ROOT / version / f"{dataset_name}.yaml")
		if path is None or not path.is_file():
			raise ValueError(f"ids_graft_strata_map={version!r}: no map for dataset {dataset_name!r} "
			                 f"({STRATA_ROOT / version / f'{dataset_name}.yaml'})")
		raw = ry.load(path)
		strata = tuple(cls._stratum(s) for s in raw["strata"])
		return cls(version, dataset_name, tuple(raw["anchor_features"]), cls._restrict(strata, names), path)

	@staticmethod
	def _stratum(raw: dict) -> GraftStratum:
		if raw.get("negative") != "benign":
			raise ValueError(f"stratum {raw.get('name')!r}: negative must be 'benign', got {raw.get('negative')!r}")
		rule = tuple((col, GraftRangeRule.parse(col, vals) if isinstance(vals, dict) else tuple(vals))
			for col, vals in raw["rule"].items())
		sets = tuple(tuple(fs) for fs in raw["feature_sets"])
		return GraftStratum(raw["name"], rule, raw["positive"], raw["negative"], sets)

	@staticmethod
	def _restrict(strata: tuple[GraftStratum, ...], names: tuple[str, ...] | None) -> tuple[GraftStratum, ...]:
		if names is None:
			return strata
		known = [s.name for s in strata]
		unknown = [n for n in names if n not in known]
		if unknown or len(set(names)) != len(names):
			raise ValueError(f"ids_graft_strata {list(names)}: unknown or repeated names (map has {known})")
		return tuple(s for s in strata if s.name in names)

	@property
	def names(self) -> tuple[str, ...]:
		return tuple(s.name for s in self.strata)

	def rule_columns(self) -> tuple[str, ...]:
		"""The raw TRAIN columns the strata rules read (what the loader must retain)."""
		return tuple(sorted({col for s in self.strata for col, _ in s.rule}))

	def check_dataset(self, dataset) -> None:
		"""Refuse a dataset this map cannot be read on (unknown category / missing columns / features the
		flow does not encode). Checked when the evaluator is built, so before any search hour is spent."""
		for s in self.strata:
			if s.positive not in list(dataset.category_names):
				raise ValueError(f"stratum {s.name}: unknown positive category {s.positive!r}")
		cols = dataset.train_columns or {}
		missing = [c for c in self.rule_columns() if c not in cols]
		if missing:
			raise ValueError(f"graft strata map needs the retained TRAIN columns {missing}")
		self._check_features(dataset.encoder)

	def _check_features(self, encoder) -> None:
		"""Every anchor and separating feature must be one the flow encodes (the feature list decides that)."""
		encoded = encoder.feature_bit_ranges()
		used = set(self.anchor_features) | {f for s in self.strata for fs in s.feature_sets for f in fs}
		missing = sorted(used - set(encoded))
		if missing:
			raise ValueError(f"graft strata map {self.version!r} reads {missing}, which this flow's feature list does not "
				"encode (check ids_feature_ranking / ids_feature_selection)")

	def member_mask(self, dataset, k: int) -> np.ndarray:
		"""TRAIN rows in stratum k (the raw-column rule, every condition ANDed)."""
		cols = dataset.train_columns
		mask = np.ones(len(dataset.y_train_binary), dtype=bool)
		for col, allowed in self.strata[k].rule:
			if isinstance(allowed, GraftRangeRule):
				mask &= allowed.mask(col, cols[col])
			else:
				mask &= np.isin(cols[col], np.asarray(allowed))
		return mask

	def label_masks(self, dataset, k: int) -> tuple[np.ndarray, np.ndarray]:
		"""(positive, negative) TRAIN rows of stratum k's contrast, before the stratum rule."""
		pos_idx = list(dataset.category_names).index(self.strata[k].positive)
		return np.asarray(dataset.y_train_multi) == pos_idx, np.asarray(dataset.y_train_binary) == 0

	def anchor_bits(self, encoder) -> tuple[int, ...]:
		"""Every encoded bit of the anchor features, sorted."""
		ranges = encoder.feature_bit_ranges()
		missing = [f for f in self.anchor_features if f not in ranges]
		if missing:
			raise ValueError(f"graft anchors {missing} are not encoded features")
		return tuple(sorted(b for f in self.anchor_features for b in range(*ranges[f])))

	def quota_groups(self, encoder, feature_quota) -> tuple:
		"""IDS-89 (b): per stratum, ((every encoded bit of the feature, n), ...) for FocusedGraft;
		() when feature_quota is None (no quota: the pre-IDS-89 draw)."""
		if feature_quota is None:
			return ()
		ranges = encoder.feature_bit_ranges()
		missing = sorted({f for q in feature_quota for f, _ in q if f not in ranges})
		if missing:
			raise ValueError(f"ids_graft_feature_quota features {missing} are not encoded features")
		anchored = sorted({f for q in feature_quota for f, _ in q if f in self.anchor_features})
		if anchored:
			raise ValueError(f"ids_graft_feature_quota features {anchored} are anchor features (drawn as anchors, never by a quota)")
		return tuple(tuple((tuple(range(*ranges[f])), n) for f, n in q) for q in feature_quota)

	def provenance(self) -> str:
		return f"map={self.version}/{self.path.name} strata={list(self.names)} anchors={list(self.anchor_features)}"
