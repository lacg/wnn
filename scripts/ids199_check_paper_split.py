"""IDS-199: data checks of the paper split of one dataset. Counts, overlaps and copies only: no model, no score.

  identity   every new file row equals the pool row its id names; the parts are disjoint and cover the pool; no old
             TEST / VAL row is in the new TEST / VAL
  legacy     the two-way `random` files equal old TRAIN and old TEST + VAL, row for row
  copies     share of held-out rows whose exact values also occur elsewhere, for three column sets (column_sets)

  nice -n 15 python scripts/ids199_check_paper_split.py lacg030175/UNSW-NB15 --out docs/ids199/unsw-nb15.yaml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ids199_build_paper_split import REPOS, source_file
from wnn.io import research_yaml as ry
from wnn.ids.feature_ranking import train_only_features
from wnn.ids.paper_split import PAPER_SPLIT, PARTS, SELECTION_SPLIT, check_row_ids
from wnn.ids.paper_split_store import PaperSplitStore

LABELS = {"id", "label", "Label", "Label_orig", "attack_cat", "Attack_cat", "attack_class"}
IP_PORT = {"srcip", "dstip", "sport", "dsport"}
CATEGORY = {"lacg030175/UNSW-NB15": "attack_cat", "lacg030175/CICIDS2017": "Label",
	"lacg030175/CIC-IoT-2023-neto-subsample": "attack_class"}
RANKING_KEY = {"lacg030175/UNSW-NB15": "unsw-nb15", "lacg030175/CICIDS2017": "cicids2017",
	"lacg030175/CIC-IoT-2023-neto-subsample": "ciciot2023_neto_subsample"}
BLOCK = 8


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


def share(held: np.ndarray, other: np.ndarray, attack: np.ndarray) -> dict:
	"""Percent of held rows (all, attacks, benign) whose hash occurs in `other`."""
	hit = np.isin(held, other)
	return {"rows": int(hit.sum()), "attack_rows": int(hit[attack].sum()), "all_pct": round(100 * hit.mean(), 2),
		"attack_pct": round(100 * hit[attack].mean(), 2), "benign_pct": round(100 * hit[~attack].mean(), 2)}


def labels(path: Path, repo: str) -> tuple:
	t = pq.read_table(path, columns=["label", CATEGORY[repo]]).to_pandas()
	names = t[CATEGORY[repo]].fillna("Normal").astype(str).str.strip().replace("", "Normal")
	return t["label"].to_numpy().astype(int), names.value_counts().to_dict()


def counts(y: np.ndarray) -> dict:
	return {"rows": len(y), "benign": int((y == 0).sum()), "attack": int(y.sum()), "attack_pct": round(100 * y.mean(), 4)}


def identity(old: dict, new: dict, ids: dict) -> dict:
	"""`old` / `new` = full-row hashes per part."""
	pool = np.concatenate([old[p] for p in PARTS])
	n_train = len(old["train"])
	check_row_ids(ids, n_train, len(pool))
	return {
		"new_files_equal_pool_rows": {p: bool(np.array_equal(new[p], pool[ids[p]])) for p in PARTS},
		"shared_row_ids": {f"{a}/{b}": int(len(np.intersect1d(ids[a], ids[b])))
			for a, b in (("train", "test"), ("train", "validation"), ("test", "validation"))},
		"old_test_or_val_rows_in_new_test": int((ids["test"] >= n_train).sum()),
		"old_test_or_val_rows_in_new_val": int((ids["validation"] >= n_train).sum()),
		"old_test_and_val_rows_in_new_train": int((ids["train"] >= n_train).sum()),
	}


def legacy(repo: str, columns: list, old: dict) -> dict:
	train, test = (row_hash(source_file(repo, "random", p), columns) for p in ("train", "test"))
	held = np.concatenate([old["test"], old["validation"]])
	return {"train_equals_old_train": bool(np.array_equal(train, old["train"])),
		"test_same_rows_as_old_test_plus_val": bool(np.array_equal(np.sort(test), np.sort(held)))}


def copies(old: dict, new: dict, y_old: dict, y_new: dict) -> dict:
	a = lambda y: y == 1
	return {
		"old_test_in_old_train": share(old["test"], old["train"], a(y_old["test"])),
		"new_test_in_new_train": share(new["test"], new["train"], a(y_new["test"])),
		"new_val_in_new_train": share(new["validation"], new["train"], a(y_new["validation"])),
		"new_test_in_old_test": share(new["test"], old["test"], a(y_new["test"])),
		"new_test_in_old_test_or_val": share(new["test"], np.concatenate([old["test"], old["validation"]]), a(y_new["test"])),
		"new_test_in_new_val": share(new["test"], new["validation"], a(y_new["test"])),
	}


def column_sets(repo: str, columns: list) -> dict:
	"""all_features = what the loaders keep; with_ip_port = the audit's UNSW rule; model_top20 = what a flow encodes."""
	full = sorted(set(columns) - LABELS - IP_PORT)
	sets = {"all_features": full, "model_top20": sorted(train_only_features(RANKING_KEY[repo], PAPER_SPLIT, "top20"))}
	if IP_PORT <= set(columns):
		sets["with_ip_port"] = sorted(set(columns) - LABELS)
	return sets


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("repo", choices=REPOS)
	ap.add_argument("--out", type=Path, required=True)
	a = ap.parse_args()
	store = PaperSplitStore()
	store.verify(a.repo)
	old_f = {p: source_file(a.repo, SELECTION_SPLIT, p) for p in PARTS}
	new_f = {p: store.part_path(a.repo, p) for p in PARTS}
	columns = pq.ParquetFile(old_f["train"]).schema_arrow.names
	with np.load(new_f["train"].parent.parent / "row_ids.npz") as z:
		ids = {p: z[p] for p in PARTS}
	lab_old, lab_new = ({p: labels(f, a.repo) for p, f in fs.items()} for fs in (old_f, new_f))
	y_old, y_new = ({p: v[0] for p, v in lab.items()} for lab in (lab_old, lab_new))
	full_old, full_new = ({p: row_hash(f, columns) for p, f in fs.items()} for fs in (old_f, new_f))
	out = {"repo": a.repo, "counts_old": {p: counts(y) for p, y in y_old.items()},
		"counts_new": {p: counts(y) for p, y in y_new.items()}, "categories_new": {p: v[1] for p, v in lab_new.items()},
		"categories_old_test": lab_old["test"][1], "same_columns_and_types": {p: pq.ParquetFile(new_f[p]).schema_arrow.equals(
			pq.ParquetFile(old_f[p]).schema_arrow) for p in PARTS},
		"identity": identity(full_old, full_new, ids), "legacy_random": legacy(a.repo, columns, full_old)}
	out["copies"] = {}
	for name, cols in column_sets(a.repo, columns).items():
		feat_old, feat_new = ({p: row_hash(f, cols) for p, f in fs.items()} for fs in (old_f, new_f))
		out["copies"][name] = {"columns": len(cols), **copies(feat_old, feat_new, y_old, y_new)}
	print(ry.dumps(ry.load(ry.dump(out, a.out))))


if __name__ == "__main__":
	main()
