"""IDS-103, the no-copy score: the copy rule, the cached mask, the alignment guard and the shared scorer. Tiny files only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from wnn.ids.no_copy_mask import NoCopyMask
from wnn.ids.no_copy_mask_store import NoCopyMaskStore, class_counts
from wnn.ids.no_copy_score import main_and_no_copy, score_rows
from wnn.ids.paper_split import PAPER_SPLIT

FEATURES = ["a", "b", "proto"]
TRAIN = pd.DataFrame({"a": [1.0, 2.0, np.nan, 0.0, 5.0], "b": [1, 2, 3, 4, 5], "proto": ["tcp", "udp", None, "tcp", "tcp"],
	"other": [9, 9, 9, 9, 9], "srcip": ["x"] * 5, "label": [0, 1, 1, 0, 0]})
# rows: copy; copy with the OTHER label; missing = missing; -0.0 = 0.0; b differs; text differs; copy on the features only
TEST = pd.DataFrame({"a": [1.0, 2.0, np.nan, -0.0, 5.0, 1.0, 5.0], "b": [1, 2, 3, 4, 6, 1, 5],
	"proto": ["tcp", "udp", None, "tcp", "tcp", "udp", "tcp"], "other": [9, 9, 9, 9, 9, 9, 8], "srcip": ["y"] * 7,
	"label": [0, 0, 1, 0, 1, 1, 0]})
KEEP = [False, False, False, False, True, True, False]


def make_store(folder: Path, test: pd.DataFrame = TEST) -> NoCopyMaskStore:
	folder.mkdir(parents=True, exist_ok=True)
	TRAIN.to_parquet(folder / "train.parquet", index=False)
	test.to_parquet(folder / "test.parquet", index=False)
	return NoCopyMaskStore(folder / "masks", lambda repo, split, part: folder / f"{part}.parquet")


def test_the_copy_rule(tmp_path):
	mask = make_store(tmp_path).get("unsw-nb15", "random_3way", FEATURES)
	assert mask.keep.tolist() == KEEP and mask.labels.tolist() == TEST["label"].tolist()
	assert mask.info["no_copy"] == {"rows": 2, "benign": 0, "attack": 2}
	# on all features the last row is no copy ("other" differs); addresses are never compared
	assert mask.info["copies_on_all_features"] == {"features": 4, "rows": 4, "benign": 3, "attack": 1}


def test_hash_rule_equals_an_exact_join(tmp_path):
	rng = np.random.default_rng(0)
	frame = lambda n: pd.DataFrame({c: rng.integers(0, 4, n) / 3 for c in "abcdefghij"}).assign(label=rng.integers(0, 2, n))
	train, test = frame(200_000), frame(5_000)
	train.to_parquet(tmp_path / "train.parquet", index=False)
	test.to_parquet(tmp_path / "test.parquet", index=False)
	store = NoCopyMaskStore(tmp_path / "masks", lambda repo, split, part: tmp_path / f"{part}.parquet")
	keep = store.get("cicids2017", "random_3way", list("abcdefghij")).keep
	seen = set(map(tuple, train[list("abcdefghij")].to_numpy()))
	assert keep.tolist() == [tuple(r) not in seen for r in test[list("abcdefghij")].to_numpy()] and 0 < keep.sum() < len(keep)


def test_cache_is_keyed_by_split_features_and_data(tmp_path):
	store = make_store(tmp_path)
	keys = [store.get("unsw-nb15", "random_3way", FEATURES).info["key"], store.get("unsw-nb15", "random_3way", FEATURES[::-1]).info["key"],
		store.get("unsw-nb15", "temporal_3way", FEATURES).info["key"], store.get("unsw-nb15", "random_3way", ["a", "b"]).info["key"],
		make_store(tmp_path, TEST.assign(b=0)).get("unsw-nb15", "random_3way", FEATURES).info["key"]]
	assert keys[0] == keys[1] and len(set(keys)) == 4
	assert {p.suffix for p in (tmp_path / "masks").iterdir()} == {".npz", ".yaml"}


def test_a_tampered_mask_is_refused(tmp_path):
	store = make_store(tmp_path)
	store.get("unsw-nb15", "random_3way", FEATURES)
	npz = next((tmp_path / "masks").glob("*.npz"))
	np.savez_compressed(npz, keep=np.ones(7, dtype=bool), labels=TEST["label"].to_numpy())
	with pytest.raises(ValueError, match="recorded counts"):
		store.get("unsw-nb15", "random_3way", FEATURES)


def random_case(n: int = 4000) -> tuple:
	rng = np.random.default_rng(1)
	y = (rng.random(n) < 0.2).astype(np.int64)
	pred = np.where(rng.random(n) < 0.1, 1 - y, y)
	keep = rng.random(n) < 0.7
	return pred, y, NoCopyMask(keep, y.astype(np.int8), {"key": "t", "no_copy": class_counts(y, keep)})


def test_scorer_equals_sklearn():
	pred, y, _ = random_case()
	s = score_rows(pred, y)
	assert s["cm"] == confusion_matrix(y, pred).ravel().tolist()
	want = [f1_score(y, pred, average="macro"), recall_score(y, pred), s["cm"][1] / (s["cm"][0] + s["cm"][1]), accuracy_score(y, pred)]
	assert [s[k] for k in ("f1", "recall", "fpr", "acc")] == pytest.approx([100 * w for w in want], abs=1e-10)


def test_no_copy_uses_the_same_predictions():
	pred, y, mask = random_case()
	both = main_and_no_copy(pred, y, mask)
	assert both["main"] == score_rows(pred, y) and both["no_copy"] == score_rows(pred[mask.keep], y[mask.keep])
	assert both["no_copy"]["rows"] == int(mask.keep.sum())


def test_rows_in_another_order_are_refused():
	pred, y, mask = random_case()
	with pytest.raises(ValueError, match="another order"):
		main_and_no_copy(pred, np.roll(y, 1), mask)
	with pytest.raises(ValueError, match="another order"):
		main_and_no_copy(pred[:-1], y[:-1], mask)


def test_wnn_script_refuses_the_paper_split():
	import ids103_no_copy_wnn as W
	flow = {"ids_split": PAPER_SPLIT, "ids_single_cluster": False}
	with pytest.raises(SystemExit, match="final runs only"):
		W.check_scope(flow, False)
	W.check_scope(flow, True)
	W.check_scope({**flow, "ids_split": "random_3way"}, False)
	for bad in ({"ids_split": "random"}, {"ids_single_cluster": True}, {"ids_classification": "multi"}):
		with pytest.raises(SystemExit, match="two-cluster binary"):
			W.check_scope({**flow, "ids_split": "random_3way", **bad}, False)


def test_wnn_script_refuses_a_main_score_that_differs():
	from types import SimpleNamespace
	import ids103_no_copy_wnn as W
	pred, y, _ = random_case()
	main = score_rows(pred, y)
	tn, fp, fn, tp = main["cm"]
	stored = {"macro_f1": 0.5, "benign_fpr": 0.25, "acc": 0.75, "confusion": [[tn, fp], [fn, tp]]}
	main = {**main, "f1": 50.0, "fpr": 25.0, "acc": 75.0}
	member = SimpleNamespace(flow_id=1, stored_modes={W.MODE: stored})
	W.check_main(member, main)
	stored["confusion"] = [[tn - 1, fp + 1], [fn, tp]]
	with pytest.raises(W.MainScoreDiffers, match="--gpu"):
		W.check_main(member, main)


def test_table_reads_both_record_kinds(tmp_path, capsys):
	import ids103_no_copy_table as T
	from wnn.io import research_yaml as ry
	score = {"f1": 90.0, "recall": 80.0, "fpr": 1.0, "acc": 95.0}
	wnn = {"model": "wnn", "dataset": "cicids2017", "split": "random_3way", "mask": "m1", "main": score, "no_copy": {**score, "f1": 88.0}}
	tree = {"model": "rf", "dataset": "cicids", "split": "random_3way", "enc": "raw_train_only", **{f"test_{k}": v for k, v in score.items()},
		"val_f1": 12.34, "no_copy": {**score, "f1": 87.0, "mask": "m1"}}
	for record in (wnn, tree, {"model": "xgb", "dataset": "cicids", "split": "random_3way"}):
		ry.append_record(tmp_path / "s.yaml", record)
	T.main([str(tmp_path / "s.yaml")])
	out = capsys.readouterr().out
	assert "88.00" in out and "87.00" in out and "12.34" not in out and "xgb" not in out
