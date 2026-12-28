"""IDS-199: the paper split's draw, its place in the loaders, and the refusals around it (no big data needed)."""

import numpy as np
import pytest

from wnn.ids.loaders import CICIDSLoader, CICIoTLoader, LoadSpec, UNSWLoader
from wnn.ids.paper_split import (PAPER_SPLIT, PAPER_SPLIT_SEED, PARTS, check_row_ids, draw_paper_split, is_three_way,
	require_paper_split_scope)
from wnn.ids.paper_split_store import MANIFEST, PaperSplitStore, file_sha256, load_split
from wnn.io import research_yaml as ry
from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
from wnn.ram.experiments.test_cache_key import build_test_cache_key

REPO = "lacg030175/UNSW-NB15"


def _old_labels() -> tuple:
	rng = np.random.RandomState(0)
	return tuple((rng.rand(n) < 0.2).astype(int) for n in (8000, 1000, 1000))


def test_draw_keeps_sizes_and_never_reuses_old_test_or_val():
	y = _old_labels()
	ids = draw_paper_split(*y, PAPER_SPLIT_SEED)
	check_row_ids(ids, 8000, 10000)
	assert [len(ids[p]) for p in PARTS] == [8000, 1000, 1000]
	assert set(range(8000, 10000)) <= set(ids["train"].tolist())
	pool = np.concatenate(y)
	assert abs(pool[ids["test"]].mean() - y[0].mean()) < 0.002


def test_draw_is_deterministic_and_the_seed_matters():
	y = _old_labels()
	a, b, c = (draw_paper_split(*y, s) for s in (199, 199, 200))
	assert all(np.array_equal(a[p], b[p]) for p in PARTS)
	assert not np.array_equal(a["test"], c["test"])


def test_check_refuses_an_old_test_row_and_an_overlap():
	ids = draw_paper_split(*_old_labels(), PAPER_SPLIT_SEED)
	bad = {p: v.copy() for p, v in ids.items()}
	k = int(np.flatnonzero(bad["train"] >= 8000)[0])
	bad["train"][k], bad["test"][0] = bad["test"][0], bad["train"][k]
	with pytest.raises(ValueError, match="old TEST"):
		check_row_ids(bad, 8000, 10000)
	ids["test"][0] = ids["train"][0]
	with pytest.raises(ValueError, match="overlap"):
		check_row_ids(ids, 8000, 10000)


def test_the_name_is_three_way_and_every_loader_knows_it():
	assert is_three_way(PAPER_SPLIT) and is_three_way("temporal_3way") and not is_three_way("random")
	for loader in (UNSWLoader(), CICIDSLoader(), CICIoTLoader("neto_subsample")):
		assert PAPER_SPLIT in loader.valid_splits


@pytest.mark.parametrize("loader", [UNSWLoader(), CICIDSLoader(), CICIoTLoader("neto_subsample")])
def test_paper_split_takes_train_only_lists(loader):
	with pytest.raises(ValueError, match="train_only"):
		loader._ranked_features(LoadSpec(split=PAPER_SPLIT, feature_selection="top20"))
	spec = LoadSpec(split=PAPER_SPLIT, feature_selection="top20", feature_ranking="train_only")
	assert len(loader._ranked_features(spec)) == 20


def test_other_names_go_to_hugging_face_unchanged(monkeypatch):
	import datasets
	calls = []
	monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: calls.append((a, k)))
	load_split(REPO, "random_3way")
	load_split(REPO, "random_3way", streaming=True)
	assert calls == [((REPO, "random_3way"), {}), ((REPO, "random_3way"), {"streaming": True})]


def test_store_refuses_a_changed_file_and_an_unknown_repo(tmp_path):
	store = PaperSplitStore(tmp_path)
	path = store.part_path(REPO, "train")
	path.parent.mkdir(parents=True)
	path.write_bytes(b"not the split")
	with pytest.raises(ValueError, match="manifest hash"):
		store.load(REPO)
	with pytest.raises(ValueError, match="no random_3way_paper split"):
		store.load("lacg030175/CICIDS2017-raw")


def test_store_reads_its_files(tmp_path):
	import pandas as pd
	root, manifest, parts = tmp_path / "root", tmp_path / "manifest.yaml", {}
	seed_store = PaperSplitStore(root)
	for i, part in enumerate(PARTS):
		path = seed_store.part_path(REPO, part)
		path.parent.mkdir(parents=True, exist_ok=True)
		pd.DataFrame({"x": [i, i + 1], "label": [0, 1]}).to_parquet(path, index=False)
		parts[part] = {"rows": 2, "sha256": file_sha256(path)}
	ry.dump({"repos": {REPO: {"parts": parts}}}, manifest)
	ds = PaperSplitStore(root, manifest).load(REPO)
	assert {p: ds[p].to_pandas()["x"].tolist() for p in PARTS} == {"train": [0, 1], "test": [1, 2], "validation": [2, 3]}


def test_manifest_covers_the_three_datasets():
	assert len(ry.load(MANIFEST)["repos"]) == 3 and ry.load(MANIFEST)["seed"] == PAPER_SPLIT_SEED


def test_cached_test_rows_never_cross_splits():
	base = {"ids_dataset": "unsw-nb15", "ids_feature_selection": "top20", "ids_feature_ranking": "train_only"}
	keys = {build_test_cache_key({**base, "ids_split": s}, True) for s in ("random", "random_3way", PAPER_SPLIT)}
	assert len(keys) == 3


@pytest.mark.parametrize("extra", [{"seed_from_leaderboard": True}, {"grid_source": "leaderboard"}])
def test_leaderboard_seeding_is_refused_on_the_paper_split(extra):
	with pytest.raises(ValueError, match="leaderboard"):
		IdsEvaluatorSettings.from_params({"ids_split": PAPER_SPLIT, **extra})
	require_paper_split_scope({"ids_split": "random_3way", **extra})


@pytest.mark.parametrize("folds", [1, 0, -5, "1", None])
def test_fewer_than_two_folds_is_refused(folds):
	with pytest.raises(ValueError, match="ids_k_folds.*TEST"):
		IdsEvaluatorSettings.from_params({"ids_k_folds": folds})


def test_the_normal_fold_counts_pass():
	assert IdsEvaluatorSettings.from_params({}).k_folds == 5
	assert IdsEvaluatorSettings.from_params({"ids_k_folds": 5}).k_folds == 5
