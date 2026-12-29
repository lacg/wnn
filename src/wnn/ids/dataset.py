"""
UNSW-NB15 dataset loader with thermometer encoding.

Provides train/test splits as binary numpy arrays ready for RAM neurons.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from sklearn.model_selection import train_test_split

from wnn.representations.thermometer import ThermometerEncoder, ThermometerType
from .duplicate_columns import distinct_columns
from .paper_split import PAPER_SPLIT, SELECTION_SPLIT
from .encoded_array import (
	LazyEncodedArray,
	InMemoryEncoded,
	MemmapEncoded,
	StreamingEncoded,
	encode_df_to_memmap,
	write_packed_to_memmap,
)


# Standard attack categories in UNSW-NB15 (using exact dataset labels)
ATTACK_CATEGORIES = [
	"Normal",
	"Analysis",
	"Backdoor",
	"DoS",
	"Exploits",
	"Fuzzers",
	"Generic",
	"Reconnaissance",
	"Shellcode",
	"Worms",
]

# Map variant spellings to canonical names
_CATEGORY_ALIASES = {
	"backdoors": "Backdoor",
	"backdoor": "Backdoor",
	"exploit": "Exploits",
	"exploits": "Exploits",
	"fuzzer": "Fuzzers",
	"fuzzers": "Fuzzers",
	"dos": "DoS",
	"worm": "Worms",
	"worms": "Worms",
	"shellcode": "Shellcode",
	"generic": "Generic",
	"reconnaissance": "Reconnaissance",
	"analysis": "Analysis",
	"normal": "Normal",
	" fuzzers": "Fuzzers",
	" shellcode": "Shellcode",
	" reconnaissance": "Reconnaissance",
	" backdoors": "Backdoor",
	" backdoor": "Backdoor",
}


@dataclass
class IDSDataset:
	"""Preprocessed IDS dataset ready for RAM neuron training.

	X_train/X_test/X_val are LazyEncodedArray wrappers (Phase 1+). Phase 1 holds
	a bool numpy array inside InMemoryEncoded (no behavior change vs the legacy
	np.ndarray contract). Phase 2 will switch the inner storage to bit-packed
	uint8 (8x memory reduction). Phase 4 adds MemmapEncoded for disk-backed
	matrices on heavy configs.

	Consumers access bit-pattern data via:
	- dataset.X_train.as_packed_uint8()  → (n_rows, ceil(total_bits/8)) uint8
	- dataset.X_train.total_bits         → bits per row (logical width)
	- dataset.X_train[idx]               → row(s) at idx (numpy, raw layout)
	- dataset.X_train.shape              → (n_rows, total_bits) logical shape
	- len(dataset.X_train)               → n_rows
	"""
	X_train: "LazyEncodedArray"
	y_train_binary: np.ndarray  # (n_train,) int: 0=normal, 1=attack
	y_train_multi: np.ndarray  # (n_train,) int: 0-9 attack category index
	X_test: "LazyEncodedArray"
	y_test_binary: np.ndarray  # (n_test,) int
	y_test_multi: np.ndarray  # (n_test,) int
	encoder: ThermometerEncoder
	category_names: list[str]  # index → category name
	feature_names: list[str]  # feature names in order
	# Optional validation split (80/10/10, Protocol v2). When present, validation is
	# for threshold calibration and test is for the final reported metrics
	# (docs/terminology_train_val_test.md).
	X_val: "LazyEncodedArray | None" = None
	y_val_binary: np.ndarray | None = None
	y_val_multi: np.ndarray | None = None
	# Raw TRAIN columns retained on request (IDS-86 focused graft: the strata rule columns,
	# e.g. sttl / ct_state_ttl). None unless a loader was asked to retain some.
	train_columns: "dict[str, np.ndarray] | None" = None

	def release_source_data(self):
		"""F-prep hook: release any cached source DataFrames after encoding.

		Default no-op. Loaders that hold references to pandas DataFrames may
		override or pass an explicit closure. Used by Option B (Phase 3) to
		drop ~10 GB of pandas memory after the encoder consumes it.
		"""
		pass


VALID_FEATURE_SELECTIONS = ("all", "top15", "top20", "top25", "top20_split", "top20_mi8b", "top20_mi96b")


VALID_ENCODED_STORAGE = ("memory", "memmap")


def encode_features(
	df_train: pd.DataFrame,
	df_test: pd.DataFrame,
	common_features: list[str],
	top_features: list[str],
	n_bits: int | str = 8,
	method: ThermometerType = ThermometerType.DISTRIBUTIVE,
	feature_selection: str = "all",
	rest_bits: int | None = None,
	df_val: pd.DataFrame | None = None,
	auto_max_bits: int = 32,
	invalid_encoding: str = "none",
	encoded_storage: str = "memory",
	storage_dir: "Path | str | None" = None,
	encoding_dedupe: bool = False,
	cut_method: str = "quantile",
	cut_seed: int = 0,
	y_train_binary: np.ndarray | None = None,
	y_train_multi: np.ndarray | None = None,
) -> tuple[LazyEncodedArray, LazyEncodedArray, ThermometerEncoder, list[str], LazyEncodedArray | None]:
	"""Shared thermometer encoding logic for all IDS datasets.

	Feature selection modes:
	- "all": All features at uniform n_bits
	- "top15": Top-15 RF features only at n_bits
	- "top20": Top-20 RF features only at n_bits
	- "top25": Top-25 RF features only at n_bits
	- "top20_split": Top-20 at 16 bits + rest at rest_bits

	Args:
		df_train, df_test: DataFrames with numeric feature columns
		common_features: all available features
		top_features: top-N RF features for this dataset
		n_bits: bits per feature (or for rest features in top20_split)
		method: thermometer encoding strategy
		feature_selection: "all", "top20", or "top20_split"
		rest_bits: bits for non-top features in top20_split (defaults to n_bits)
		encoding_dedupe: IDS-52 (ids_encoding_dedupe="on"). Drop exact-duplicate
			feature columns and keep only train-informative thermometer bits —
			both decided on df_train ONLY (duplicate_columns.py,
			thermometer_dedupe.py). False = the original encoding, bit-identical.
		cut_method, cut_seed: IDS-70 (ids_cut_method). "quantile" = the original
			encoding, bit-identical. A supervised method fits the cuts on df_train
			and y_train_binary / y_train_multi ONLY (never df_val / df_test).

	Returns:
		(X_train, X_test, encoder, used_features, X_val) — X_val is None if df_val not provided
	"""
	if feature_selection not in VALID_FEATURE_SELECTIONS:
		raise ValueError(f"feature_selection must be one of {VALID_FEATURE_SELECTIONS}, got '{feature_selection}'")

	X_val = None
	_check_cut_method(cut_method, feature_selection)
	labels = dict(y_binary=y_train_binary, y_multi=y_train_multi)

	if feature_selection == "all":
		if encoding_dedupe:
			common_features, _ = distinct_columns(df_train, common_features)
		encoder = ThermometerEncoder(n_bits=n_bits, method=method, auto_max_bits=auto_max_bits,
									 invalid_encoding=invalid_encoding, dedupe=encoding_dedupe,
									 cut_method=cut_method, cut_seed=cut_seed)
		encoder.fit(df_train[common_features], **labels)
		if encoded_storage == "memmap":
			# Chunked encode straight to disk — the one-shot transform() would
			# materialize ~n_rows × total_bits bool intermediates in RAM
			# (~150 GB logical at 96b × 20f × 37M rows; biggest transient of
			# the 03/07 flow 4299/4300 OOM loop, see encode_df_to_memmap).
			X_train = encode_df_to_memmap(encoder, df_train[common_features], storage_dir)
			X_test = encode_df_to_memmap(encoder, df_test[common_features], storage_dir)
			if df_val is not None:
				X_val = encode_df_to_memmap(encoder, df_val[common_features], storage_dir)
			X_train_raw = X_test_raw = X_val_raw = None
			total_bits = X_train.total_bits
		else:
			X_train_raw, total_bits = encoder.transform(df_train[common_features])
			X_test_raw, _ = encoder.transform(df_test[common_features])
			if df_val is not None:
				X_val_raw, _ = encoder.transform(df_val[common_features])
			else:
				X_val_raw = None
		used_features = encoder.feature_names_ if encoding_dedupe else common_features
		print(f"  Encoder: {encoder.total_bits} total bits "
			  f"({method.value}, {n_bits} bits/feature, feature_selection=all, {len(common_features)} features"
			  f"{_cut_note(cut_method)})")

	elif feature_selection in ("top15", "top20", "top25", "top20_mi8b", "top20_mi96b"):
		top_n = {"top15": 15, "top20": 20, "top25": 25,
		         "top20_mi8b": 20, "top20_mi96b": 20}[feature_selection]
		selected = [f for f in top_features[:top_n] if f in common_features]
		if len(selected) < top_n:
			available = [f for f in top_features if f in common_features]
			selected = available[:top_n]
			if len(selected) < top_n:
				print(f"  WARNING: Only {len(selected)} of {top_n} top features found in dataset")
		if encoding_dedupe:
			selected, _ = distinct_columns(df_train, selected)
		encoder = ThermometerEncoder(n_bits=n_bits, method=method, auto_max_bits=auto_max_bits,
									 invalid_encoding=invalid_encoding, dedupe=encoding_dedupe,
									 cut_method=cut_method, cut_seed=cut_seed)
		encoder.fit(df_train[selected], **labels)
		if encoded_storage == "memmap":
			# Chunked encode straight to disk (see feature_selection="all" note).
			X_train = encode_df_to_memmap(encoder, df_train[selected], storage_dir)
			X_test = encode_df_to_memmap(encoder, df_test[selected], storage_dir)
			if df_val is not None:
				X_val = encode_df_to_memmap(encoder, df_val[selected], storage_dir)
			X_train_raw = X_test_raw = X_val_raw = None
			total_bits = X_train.total_bits
		else:
			X_train_raw, total_bits = encoder.transform(df_train[selected])
			X_test_raw, _ = encoder.transform(df_test[selected])
			if df_val is not None:
				X_val_raw, _ = encoder.transform(df_val[selected])
			else:
				X_val_raw = None
		used_features = encoder.feature_names_ if encoding_dedupe else selected
		print(f"  Encoder: {encoder.total_bits} total bits "
			  f"({method.value}, {n_bits} bits/feature, feature_selection={feature_selection}, {len(selected)} features"
			  f"{_cut_note(cut_method)})")

	elif feature_selection == "top20_split":
		rb = rest_bits if rest_bits is not None else n_bits
		top = [f for f in top_features if f in common_features]
		rest = [f for f in common_features if f not in top_features]
		if encoding_dedupe:
			distinct, _ = distinct_columns(df_train, top + rest)
			top, rest = [f for f in top if f in distinct], [f for f in rest if f in distinct]
		if len(top) < len(top_features):
			missing = set(top_features) - set(common_features)
			print(f"  WARNING: {len(missing)} top features not in dataset: {missing}")

		enc_top = ThermometerEncoder(n_bits=16, method=method, invalid_encoding=invalid_encoding, dedupe=encoding_dedupe)
		enc_top.fit(df_train[top])
		# top20_split joins two encoders' outputs at the bit-level — easiest to do
		# in bool form, then re-pack at the end.
		X_train_top_packed, top_bits = enc_top.transform(df_train[top])
		X_test_top_packed, _ = enc_top.transform(df_test[top])

		enc_rest = ThermometerEncoder(n_bits=rb, method=method, invalid_encoding=invalid_encoding, dedupe=encoding_dedupe)
		enc_rest.fit(df_train[rest])
		X_train_rest_packed, rest_bits_count = enc_rest.transform(df_train[rest])
		X_test_rest_packed, _ = enc_rest.transform(df_test[rest])

		def _unpack(packed, n_rows, n_bits_logical):
			return np.unpackbits(packed, axis=1, count=n_bits_logical, bitorder='little').astype(bool)

		n_train = len(df_train)
		n_test = len(df_test)
		top_bool_train = _unpack(X_train_top_packed, n_train, top_bits)
		rest_bool_train = _unpack(X_train_rest_packed, n_train, rest_bits_count)
		top_bool_test = _unpack(X_test_top_packed, n_test, top_bits)
		rest_bool_test = _unpack(X_test_rest_packed, n_test, rest_bits_count)

		joined_train = np.hstack([top_bool_train, rest_bool_train])
		joined_test = np.hstack([top_bool_test, rest_bool_test])
		total_bits = joined_train.shape[1]
		X_train_raw = np.packbits(joined_train.astype(np.uint8), axis=1, bitorder='little')
		X_test_raw = np.packbits(joined_test.astype(np.uint8), axis=1, bitorder='little')
		if df_val is not None:
			X_val_top_packed, _ = enc_top.transform(df_val[top])
			X_val_rest_packed, _ = enc_rest.transform(df_val[rest])
			n_val = len(df_val)
			top_bool_val = _unpack(X_val_top_packed, n_val, top_bits)
			rest_bool_val = _unpack(X_val_rest_packed, n_val, rest_bits_count)
			joined_val = np.hstack([top_bool_val, rest_bool_val])
			X_val_raw = np.packbits(joined_val.astype(np.uint8), axis=1, bitorder='little')
		else:
			X_val_raw = None
		encoder = enc_top
		used_features = enc_top.feature_names_ + enc_rest.feature_names_ if encoding_dedupe else top + rest
		print(f"  Encoder: {total_bits} total bits "
			  f"({method.value}, top-{len(top)}@16b + {len(rest)} rest@{rb}b, feature_selection=top20_split)")

	# Wrap packed numpy arrays in the chosen LazyEncodedArray storage.
	# Phase 2: bit-packed uint8 in RAM.
	# Phase 4: opt-in to disk-backed memmap via encoded_storage="memmap".
	if encoded_storage not in VALID_ENCODED_STORAGE:
		raise ValueError(
			f"encoded_storage must be one of {VALID_ENCODED_STORAGE}, got '{encoded_storage}'"
		)
	if encoded_storage == "memmap":
		if X_train_raw is not None:
			# One-shot fallback: only top20_split reaches here (its bit-level
			# two-encoder join isn't chunked yet — do NOT use it with memmap
			# on 10M+-row datasets; see encode_df_to_memmap for the safe path).
			X_train = write_packed_to_memmap(X_train_raw, total_bits=total_bits, storage_dir=storage_dir, suffix=".tmp")
			del X_train_raw
			X_test = write_packed_to_memmap(X_test_raw, total_bits=total_bits, storage_dir=storage_dir, suffix=".tmp")
			del X_test_raw
			if X_val_raw is not None:
				X_val = write_packed_to_memmap(X_val_raw, total_bits=total_bits, storage_dir=storage_dir, suffix=".tmp")
				del X_val_raw
			else:
				X_val = None
		# else: the all/topN branches already encoded chunk-wise into memmaps.
	else:
		X_train = InMemoryEncoded(X_train_raw, total_bits=total_bits)
		X_test = InMemoryEncoded(X_test_raw, total_bits=total_bits)
		X_val = InMemoryEncoded(X_val_raw, total_bits=total_bits) if X_val_raw is not None else None

	return X_train, X_test, encoder, used_features, X_val


def _check_cut_method(cut_method: str, feature_selection: str) -> None:
	"""IDS-70: a supervised cut method runs on the single-encoder paths only."""
	if cut_method != "quantile" and feature_selection == "top20_split":
		raise NotImplementedError(f"ids_cut_method={cut_method!r} is not supported with "
			"feature_selection='top20_split' (two encoders, fixed 16-bit top block)")


def _cut_note(cut_method: str) -> str:
	"""Encoder log suffix: empty for the default, so pre-IDS-70 log lines are unchanged."""
	return "" if cut_method == "quantile" else f", cut_method={cut_method}"


def map_multiclass_labels(series: pd.Series, class_to_idx: dict, split_name: str) -> np.ndarray:
	"""Map a string label column to category indices, warning LOUDLY on misses.

	Unmapped values fall back to index 0 (the benign class by convention:
	Normal/BENIGN/Benign is index 0 in every dataset's category_names).
	Historically this fallback was silent — it mislabeled the CICIDS
	"Web Attack �" rows as BENIGN in the multiclass path. The warning makes
	any future label/category drift visible at load time.
	"""
	unmapped = set(pd.unique(series)) - set(class_to_idx)
	if unmapped:
		n_bad = int(series.isin(unmapped).sum())
		print(f"  ⚠️  [MULTICLASS] {split_name}: {n_bad:,} rows with labels outside "
		      f"category_names mapped to index 0: {sorted(repr(u) for u in unmapped)}")
	return series.map(lambda x: class_to_idx.get(x, 0)).values.astype(np.int64).copy()


# ────────────────────────────────────────────────────────────────────────────
# Phase 3 — Option B (centralized): encode + build dataset in one call
# ────────────────────────────────────────────────────────────────────────────


def encode_and_build_dataset(
	df_train: pd.DataFrame,
	df_test: pd.DataFrame,
	df_val: pd.DataFrame | None,
	*,
	common_features: list[str],
	top_features: list[str],
	category_names: list[str],
	# Label-column metadata (per-dataset)
	label_binary_col: str = "label",
	label_multi_col: str | None = "attack_class",
	# Encoder config
	n_bits: int | str = 8,
	method: ThermometerType = ThermometerType.DISTRIBUTIVE,
	feature_selection: str = "all",
	rest_bits: int | None = None,
	invalid_encoding: str = "none",
	auto_max_bits: int = 32,
	encoded_storage: str = "memory",
	storage_dir: "Path | str | None" = None,
	encoding_dedupe: bool = False,
	cut_method: str = "quantile",
	cut_seed: int = 0,
	retain_train_columns: tuple = (),
) -> IDSDataset:
	"""Build an IDSDataset from DataFrames in one call, releasing them inline.

	This is the canonical entry point — loaders should compose:

	    return encode_and_build_dataset(
	        *_load_from_huggingface(...),  # chained, no caller-local df binding
	        common_features=...,
	        top_features=...,
	        ...,
	    )

	The chained call pattern is load-bearing: this function holds the ONLY
	references to df_train/df_test/df_val. After labels are extracted and
	features encoded, the explicit `del` actually frees the DataFrames
	(refcount → 0). On 46M canonical-neto datasets this releases ~10 GB before
	the IDSDataset is constructed.

	Labels are extracted with `.copy()` to break any views into the DataFrame's
	underlying buffer — otherwise the `del` wouldn't free the buffer.

	Args:
	    df_train, df_test: training and test DataFrames (consumed; deleted before return)
	    df_val: optional validation DataFrame for 80/10/10 splits (consumed if not None)
	    common_features: numeric feature columns present in all dfs
	    top_features: ranked feature list (used by feature_selection variants)
	    category_names: multi-class label names (index → name)
	    label_binary_col: column name for 0/1 binary label (default "label")
	    label_multi_col: column name for multi-class string label (default
	        "attack_class"); if None, multi_class labels mirror binary
	    n_bits, method, feature_selection, rest_bits, invalid_encoding,
	    auto_max_bits, encoding_dedupe, cut_method, cut_seed: passed through to
	    encode_features() (a supervised cut_method gets the TRAIN labels).
	    retain_train_columns: raw TRAIN columns copied onto `train_columns`
	        before the DataFrames are released (default: none, field None).

	Returns:
	    IDSDataset with LazyEncodedArray-wrapped X matrices and int64 labels.
	"""
	# 1. Extract labels first (cheap; .copy() breaks pandas views so del works)
	y_train_binary = df_train[label_binary_col].values.astype(np.int64).copy()
	y_test_binary = df_test[label_binary_col].values.astype(np.int64).copy()
	y_val_binary = (df_val[label_binary_col].values.astype(np.int64).copy()
	                if df_val is not None else None)

	if label_multi_col and label_multi_col in df_train.columns:
		class_to_idx = {cls: i for i, cls in enumerate(category_names)}
		y_train_multi = map_multiclass_labels(df_train[label_multi_col], class_to_idx, "train")
		y_test_multi = map_multiclass_labels(df_test[label_multi_col], class_to_idx, "test")
		y_val_multi = (map_multiclass_labels(df_val[label_multi_col], class_to_idx, "val")
		               if df_val is not None else None)
	else:
		# No multi-class column — duplicate binary so downstream code has a value
		y_train_multi = y_train_binary.copy()
		y_test_multi = y_test_binary.copy()
		y_val_multi = y_val_binary.copy() if y_val_binary is not None else None

	train_columns = _retained_train_columns(df_train, retain_train_columns)

	# 2. Encode features (memory-heavy step — X matrices materialized here)
	X_train, X_test, encoder, used_features, X_val = encode_features(
		df_train, df_test, common_features, top_features,
		n_bits=n_bits, method=method, feature_selection=feature_selection,
		rest_bits=rest_bits, df_val=df_val,
		invalid_encoding=invalid_encoding,
		auto_max_bits=auto_max_bits,
		encoded_storage=encoded_storage,
		storage_dir=storage_dir,
		encoding_dedupe=encoding_dedupe,
		cut_method=cut_method,
		cut_seed=cut_seed,
		y_train_binary=y_train_binary,
		y_train_multi=y_train_multi,
	)

	# 3. Release source DataFrames. This is the load-bearing memory drop —
	# requires the caller to have used a chained call (no caller-local df
	# bindings). Otherwise these `del` statements only decrement our refcount,
	# not the caller's, and the DataFrames live until the caller returns.
	del df_train, df_test
	if df_val is not None:
		del df_val

	# 4. Print balance stats (legacy info from loaders)
	print(f"  Train: {(y_train_binary == 0).sum():,} normal, "
	      f"{(y_train_binary == 1).sum():,} attack")
	print(f"  Test:  {(y_test_binary == 0).sum():,} normal, "
	      f"{(y_test_binary == 1).sum():,} attack")
	if y_val_binary is not None:
		print(f"  Val:   {(y_val_binary == 0).sum():,} normal, "
		      f"{(y_val_binary == 1).sum():,} attack")

	# 5. Construct and return
	return IDSDataset(
		X_train=X_train,
		y_train_binary=y_train_binary,
		y_train_multi=y_train_multi,
		X_test=X_test,
		y_test_binary=y_test_binary,
		y_test_multi=y_test_multi,
		encoder=encoder,
		category_names=list(category_names),
		feature_names=used_features,
		X_val=X_val,
		y_val_binary=y_val_binary,
		y_val_multi=y_val_multi,
		train_columns=train_columns,
	)


def _retained_train_columns(df_train: pd.DataFrame, columns: tuple) -> "dict[str, np.ndarray] | None":
	"""Copies of the requested raw TRAIN columns (None when none are requested)."""
	if not columns:
		return None
	missing = [c for c in columns if c not in df_train.columns]
	if missing:
		raise ValueError(f"retain_train_columns: TRAIN has no column(s) {missing}")
	return {c: df_train[c].to_numpy().copy() for c in columns}


def _select_top_features(feature_selection: str, common_features, top_features, rest_bits):
	"""Same feature-selection logic as encode_features(), factored for reuse."""
	if feature_selection == "all":
		return list(common_features), None
	if feature_selection in ("top15", "top20", "top25", "top20_mi8b", "top20_mi96b"):
		top_n = {"top15": 15, "top20": 20, "top25": 25,
		         "top20_mi8b": 20, "top20_mi96b": 20}[feature_selection]
		selected = [f for f in top_features[:top_n] if f in common_features]
		if len(selected) < top_n:
			available = [f for f in top_features if f in common_features]
			selected = available[:top_n]
		return selected, None
	if feature_selection == "top20_split":
		top = [f for f in top_features if f in common_features]
		rest = [f for f in common_features if f not in top_features]
		return top + rest, (top, rest)
	raise ValueError(f"unsupported feature_selection for streaming: {feature_selection}")


def _peek_feature_types(df_first_chunk: pd.DataFrame, columns: list[str]) -> dict[str, str]:
	"""Detect feature types from the first chunk for streaming-fit.

	Mirrors ThermometerEncoder._detect_type() logic. Streaming mode requires
	a single-chunk classification because we can't iterate the full stream
	to count uniques across the whole dataset.
	"""
	types: dict[str, str] = {}
	for col in columns:
		s = df_first_chunk[col].dropna()
		if pd.api.types.is_bool_dtype(s):
			types[col] = "binary"
		elif pd.api.types.is_numeric_dtype(s):
			u = s.unique()
			if len(u) <= 2 and set(u.astype(int).tolist()).issubset({0, 1}):
				types[col] = "binary"
			else:
				types[col] = "numeric"
		else:
			types[col] = "categorical"
	return types


def encode_and_build_dataset_streaming(
	train_factory,
	test_factory,
	val_factory,  # callable or None
	n_train: int,
	n_test: int,
	n_val: int,
	*,
	common_features: list[str],
	top_features: list[str],
	category_names: list[str],
	label_binary_col: str = "label",
	label_multi_col: "str | None" = "attack_class",
	n_bits: "int | str" = 8,
	method: ThermometerType = ThermometerType.DISTRIBUTIVE,
	feature_selection: str = "all",
	rest_bits: "int | None" = None,
	invalid_encoding: str = "none",
	auto_max_bits: int = 32,
) -> IDSDataset:
	"""Streaming counterpart to `encode_and_build_dataset` (Phase F).

	The DataFrame factories yield chunks lazily; the encoder is fitted via
	streaming t-digest quantile estimation; X_train/X_test/X_val become
	`StreamingEncoded` instances that re-fetch from the source on each
	iter_chunks() call.

	Labels (y_*_binary and y_*_multi) ARE materialized — they're small
	relative to features (8 bytes per row for binary int64; 4.6M × 8 ≈
	~370 MB for the largest current dataset). For a 1B-row dataset
	labels are still ~8 GB, which fits comfortably on disk and in RAM.
	True label streaming would require a re-architected IDSEvaluator;
	deferred to a v2 enhancement.

	Args mirror encode_and_build_dataset, with factories replacing dfs.
	"""
	# 1. Select features and detect types from a single peek into train stream
	selected, split_info = _select_top_features(feature_selection, common_features, top_features, rest_bits)
	if feature_selection == "top20_split":
		raise NotImplementedError(
			"feature_selection='top20_split' not yet supported in streaming mode "
			"(requires two encoders fitted on different feature subsets). Use "
			"'top20' or 'all' instead."
		)

	# Peek first chunk for type detection (one network fetch, ~few seconds for
	# a remote HF dataset)
	first_chunk = next(train_factory())
	feature_types = _peek_feature_types(first_chunk, selected)

	# 2. Streaming-fit the encoder on the train factory (one full pass)
	print(f"  Streaming-fit encoder over {n_train:,} train rows...")
	encoder = ThermometerEncoder(
		n_bits=n_bits, method=method, auto_max_bits=auto_max_bits,
		invalid_encoding=invalid_encoding,
	)
	encoder.begin_streaming_fit(feature_types)
	for df_chunk in train_factory():
		encoder.partial_fit(df_chunk[selected])
	encoder.finalize_fit()
	# Capture total_bits AFTER finalize; encoder doesn't expose this directly
	# so we infer from the per-feature widths + invalid_encoding flag bit.
	flag_bits = 1 if invalid_encoding == "single_bit" else 0
	total_bits = 0
	for col in selected:
		ftype = feature_types[col]
		if ftype == "binary":
			total_bits += 1
		elif ftype == "categorical":
			cats = encoder.categories_[col]
			total_bits += max(int(np.ceil(np.log2(max(len(cats), 2)))), 1)
		else:
			total_bits += encoder.per_feature_bits_[col]
		total_bits += flag_bits
	print(f"  Encoder: {total_bits} total bits, {len(selected)} features (streaming, feature_selection={feature_selection})")

	# 3. Materialize labels in one pass over each factory
	def _materialize_labels(factory, n_rows, binary_col, multi_col):
		y_bin = np.empty(n_rows, dtype=np.int64)
		y_multi = np.empty(n_rows, dtype=np.int64) if multi_col is not None else None
		class_to_idx = {cls: i for i, cls in enumerate(category_names)}
		unmapped: set = set()
		pos = 0
		for df_chunk in factory():
			n = len(df_chunk)
			y_bin[pos:pos + n] = df_chunk[binary_col].values.astype(np.int64)
			if y_multi is not None:
				if multi_col not in df_chunk.columns:
					# y_multi is np.empty — a skipped chunk would leave GARBAGE
					# rows that silently train the multiclass path on noise
					# (same hazard class as the CICIDS mojibake bug).
					raise ValueError(
						f"streaming label materialization: column '{multi_col}' "
						f"missing from a streamed chunk (columns: "
						f"{list(df_chunk.columns)[:8]}...)"
					)
				unmapped |= set(pd.unique(df_chunk[multi_col])) - set(class_to_idx)
				y_multi[pos:pos + n] = df_chunk[multi_col].map(
					lambda x: class_to_idx.get(x, 0)
				).values.astype(np.int64)
			pos += n
		if unmapped:
			# Same hazard as map_multiclass_labels: silent fallback to index 0
			# (benign) mislabels rows — make it visible at load time.
			print(f"  ⚠️  [MULTICLASS] streaming: labels outside category_names "
			      f"mapped to index 0: {sorted(repr(u) for u in unmapped)}")
		if y_multi is None:
			y_multi = y_bin.copy()
		return y_bin[:pos], y_multi[:pos]

	print(f"  Materializing labels (small): train={n_train:,}, test={n_test:,}...")
	y_train_binary, y_train_multi = _materialize_labels(train_factory, n_train, label_binary_col, label_multi_col)
	y_test_binary, y_test_multi = _materialize_labels(test_factory, n_test, label_binary_col, label_multi_col)
	if val_factory is not None and n_val > 0:
		y_val_binary, y_val_multi = _materialize_labels(val_factory, n_val, label_binary_col, label_multi_col)
	else:
		y_val_binary, y_val_multi = None, None

	# 4. Build StreamingEncoded factories that yield (packed_chunk, labels_chunk)
	# tuples. Each iter_chunks() call invokes the underlying DataFrame factory
	# AGAIN, producing a fresh HF streaming connection.
	def _make_packed_factory(df_factory, binary_col):
		def factory():
			for df_chunk in df_factory():
				packed, _ = encoder.transform(df_chunk[selected])
				labels = df_chunk[binary_col].values.astype(np.int64)
				yield (packed, labels)
		return factory

	X_train = StreamingEncoded(
		_make_packed_factory(train_factory, label_binary_col),
		n_rows=n_train, total_bits=total_bits,
	)
	X_test = StreamingEncoded(
		_make_packed_factory(test_factory, label_binary_col),
		n_rows=n_test, total_bits=total_bits,
	)
	X_val = StreamingEncoded(
		_make_packed_factory(val_factory, label_binary_col),
		n_rows=n_val, total_bits=total_bits,
	) if val_factory is not None and n_val > 0 else None

	return IDSDataset(
		X_train=X_train,
		y_train_binary=y_train_binary,
		y_train_multi=y_train_multi,
		X_test=X_test,
		y_test_binary=y_test_binary,
		y_test_multi=y_test_multi,
		encoder=encoder,
		category_names=list(category_names),
		feature_names=selected,
		X_val=X_val,
		y_val_binary=y_val_binary,
		y_val_multi=y_val_multi,
	)


def split_train_validation(
	dataset: IDSDataset,
	val_fraction: float = 0.25,
	seed: int = 42,
) -> tuple[IDSDataset, IDSDataset]:
	"""Split training data into train + validation, keeping original test set separate.

	Uses stratified sampling on multi-class labels to preserve class distribution.
	Returns two IDSDataset objects:
	  - train_dataset: reduced training set (for optimization), validation as "test" slot
	  - test_dataset: original full training set for train, original test set for eval
	                   (used only for final reporting)

	The train_dataset puts validation data in the X_test/y_test slots so the existing
	IDSEvaluator/IDSCache can use it without changes — the Rust evaluator treats
	whatever is in the "test" slot as the eval set.

	Args:
		dataset: Original dataset with full training + test data
		val_fraction: Fraction of training data to hold out (default 0.25 = 25%)
		seed: Random seed for reproducible splits

	Returns:
		(train_val_dataset, test_dataset) — first for optimization, second for final eval
	"""
	n_train = len(dataset.X_train)
	indices = np.arange(n_train)

	train_idx, val_idx = train_test_split(
		indices,
		test_size=val_fraction,
		random_state=seed,
		stratify=dataset.y_train_multi,  # stratify on multi-class for best balance
	)

	# Train-val dataset: reduced train, validation in "test" slot.
	# Use row_subset() to preserve LazyEncodedArray contract (Phase 1+).
	train_val_dataset = IDSDataset(
		X_train=dataset.X_train.row_subset(train_idx),
		y_train_binary=dataset.y_train_binary[train_idx],
		y_train_multi=dataset.y_train_multi[train_idx],
		X_test=dataset.X_train.row_subset(val_idx),
		y_test_binary=dataset.y_train_binary[val_idx],
		y_test_multi=dataset.y_train_multi[val_idx],
		encoder=dataset.encoder,
		category_names=dataset.category_names,
		feature_names=dataset.feature_names,
	)

	# Test dataset: full original train → test (for final eval after optimization)
	test_dataset = IDSDataset(
		X_train=dataset.X_train,
		y_train_binary=dataset.y_train_binary,
		y_train_multi=dataset.y_train_multi,
		X_test=dataset.X_test,
		y_test_binary=dataset.y_test_binary,
		y_test_multi=dataset.y_test_multi,
		encoder=dataset.encoder,
		category_names=dataset.category_names,
		feature_names=dataset.feature_names,
	)

	print(f"Validation split: {len(train_idx):,} train, {len(val_idx):,} val "
		  f"({val_fraction*100:.0f}% holdout, seed={seed})")

	# Show per-class distribution in validation
	for c in range(len(dataset.category_names)):
		n_t = int((dataset.y_train_multi[train_idx] == c).sum())
		n_v = int((dataset.y_train_multi[val_idx] == c).sum())
		pct = n_v / (n_t + n_v) * 100 if (n_t + n_v) > 0 else 0
		print(f"  {dataset.category_names[c]:15s}: {n_t:>7,} train, {n_v:>5,} val ({pct:.1f}%)")

	return train_val_dataset, test_dataset


def create_attack_only_dataset(dataset: IDSDataset, keep_full_test: bool = False) -> IDSDataset:
	"""Create a dataset containing only attack examples for Stage 1 classification.

	Filters to y_binary == 1, remaps multi-class labels from 1-9 → 0-8
	(dropping Normal=0). Returns a new IDSDataset with 9 attack classes.

	`keep_full_test=True` keeps the TRAIN filter but leaves the TEST partition
	whole — the S1 ROUTING evaluator. A real cascade sends S1 every row S0 called
	an attack, and that set includes the benign rows S0 got wrong; an attack-only
	test partition cannot score those, which is why the combined metric could not
	be computed before. The S1 model is unchanged (same attack-only training), so
	the routing evaluator differs only in which rows it can be asked about.

	Its OWN test metrics are meaningless in this mode — benign rows are given the
	placeholder label 0 by the same clip that already handles stray Normals — and
	must never be reported. Only its per-row PREDICTIONS are used, selected down
	to the routed rows by the caller.
	"""
	# Filter to attack examples
	train_mask = dataset.y_train_binary == 1
	test_mask = (np.ones(len(dataset.y_test_binary), dtype=bool) if keep_full_test
	             else dataset.y_test_binary == 1)

	X_train = dataset.X_train.row_subset(train_mask)
	X_test = dataset.X_test.row_subset(test_mask)

	# Remap multi-class labels: 1-9 → 0-8 (drop Normal)
	y_train_multi = dataset.y_train_multi[train_mask] - 1
	y_test_multi = dataset.y_test_multi[test_mask] - 1

	# Clamp any stray Normal labels (y_multi=0 → remapped to -1) to 0
	y_train_multi = np.clip(y_train_multi, 0, 8)
	y_test_multi = np.clip(y_test_multi, 0, 8)

	# All TRAIN examples are attacks. Test binary labels are all 1 in the normal
	# mode; in routing mode they are the real ones, since the partition is whole.
	y_train_binary = np.ones(len(X_train), dtype=np.int32)
	y_test_binary = (dataset.y_test_binary.astype(np.int32) if keep_full_test
	                 else np.ones(len(X_test), dtype=np.int32))

	# Attack category names (excluding Normal)
	attack_names = dataset.category_names[1:]  # ["Analysis", "Backdoor", ..., "Worms"]

	label = "Attack-only (ROUTING: full test)" if keep_full_test else "Attack-only dataset"
	print(f"{label}: {len(X_train):,} train, {len(X_test):,} test, "
		  f"{len(attack_names)} classes")
	for i, name in enumerate(attack_names):
		n_train = int((y_train_multi == i).sum())
		n_test = int((y_test_multi == i).sum())
		print(f"  [{i}] {name:15s}: {n_train:>7,} train, {n_test:>6,} test")

	return IDSDataset(
		X_train=X_train,
		y_train_binary=y_train_binary,
		y_train_multi=y_train_multi,
		X_test=X_test,
		y_test_binary=y_test_binary,
		y_test_multi=y_test_multi,
		encoder=dataset.encoder,
		category_names=attack_names,
		feature_names=dataset.feature_names,
	)


# Top-20 features by Random Forest importance (captures ~87% of total importance).
# Based on RF analysis of UNSW-NB15 standard split with 100 trees.
# Names match the HuggingFace dataset columns (lacg030175/UNSW-NB15).
# Note: the original UNSW CSV uses slightly different column names
# (e.g. "dinpkt" vs "Dintpkt", "dmean" vs "dmeansz"). These names
# were updated on 2026-04-09 to match HF — prior runs with top20
# feature selection on HF data silently dropped 7/20 features.
TOP20_RF_FEATURES = [
	"ct_dst_sport_ltm",
	"ct_src_dport_ltm",
	"ct_srv_dst",
	"ct_state_ttl",
	"Dintpkt",       # was "dinpkt" in original CSV
	"dmeansz",       # was "dmean" in original CSV
	"Dpkts",         # was "dpkts" in original CSV (case)
	"dttl",
	"dur",
	"sbytes",
	"Sintpkt",       # was "sinpkt" in original CSV
	"Sjit",          # was "sjit" in original CSV (case)
	"smeansz",       # was "smean" in original CSV
	"Spkts",         # was "spkts" in original CSV (case)
	"sttl",
	"swin",
	"tcprtt",
	"proto",
	"service",
	"state",
]

VALID_FEATURE_SELECTIONS = ("all", "top15", "top20", "top25", "top20_split", "top20_mi8b", "top20_mi96b")

HF_DATASET_ID = "lacg030175/UNSW-NB15"


def _load_from_huggingface(config: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str], pd.DataFrame | None]:
	"""Load train/test(/validation) from our published HuggingFace dataset.

	Configs: "temporal"/"standard" (175K/82K), "random" (90/10 deduped),
	"temporal_3way"/"random_3way" (80/10/10 with separate validation),
	"random_3way_paper" (IDS-103, final paper runs only).
	"""
	from .paper_split_store import load_split

	print(f"  Loading from HuggingFace: {HF_DATASET_ID} ({config})...")
	ds = load_split(HF_DATASET_ID, config)
	df_train = ds["train"].to_pandas()
	df_test = ds["test"].to_pandas()
	df_val = ds["validation"].to_pandas() if "validation" in ds else None

	# Features: everything except labels and IDs
	exclude = {"id", "label", "Label", "attack_cat", "Attack_cat"}
	if config in ("random", SELECTION_SPLIT, PAPER_SPLIT):
		# Random configs have IP/port columns — drop nominal features
		exclude |= {"srcip", "dstip", "sport", "dsport"}
	common_features = sorted((set(df_train.columns) - exclude) & (set(df_test.columns) - exclude))

	# Note: string columns (proto, service, state) are kept as-is.
	# ThermometerEncoder handles them as categoricals with binary coding,
	# which is correct (no false ordering imposed by LabelEncoder).

	val_str = f", {len(df_val):,} val" if df_val is not None else ""
	print(f"  {config.capitalize()} split: {len(df_train):,} train, {len(df_test):,} test{val_str}")
	print(f"  Using {len(common_features)} features")
	return df_train, df_test, common_features, df_val


def load_unsw_nb15(
	n_bits: int | str = 8,
	method: ThermometerType = ThermometerType.DISTRIBUTIVE,
	split: str = "standard",
	feature_selection: str = "all",
	rest_bits: int | None = None,
	auto_max_bits: int = 32,
	invalid_encoding: str = "none",
	encoded_storage: str = "memory",
	storage_dir=None,
	raw: bool = False,
) -> IDSDataset:
	"""Load UNSW-NB15 — thin wrapper over the unified UNSWLoader (HuggingFace-only).

	Splits: "standard"/"temporal" (175K/82K), "random" (deduped ~1.27M/158K), plus
	"temporal_3way"/"random_3way" (80/10/10 train/test/val). Feature selection:
	"all"/"top20"/"top20_split"/top20_mi*. No raw variant (the HF copy is pre-cleaned);
	raw=True raises NotImplementedError. The old local-CSV fallback (data_dir) is gone.
	"""
	if split == "standard":
		split = "temporal"
	from .loaders import UNSWLoader, LoadSpec
	return UNSWLoader().load(LoadSpec(
		split=split, n_bits=n_bits, method=method, feature_selection=feature_selection,
		rest_bits=rest_bits, auto_max_bits=auto_max_bits, invalid_encoding=invalid_encoding,
		encoded_storage=encoded_storage, storage_dir=storage_dir, raw=raw,
	))
