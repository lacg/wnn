"""IDS-199: how often UNSW-NB15 rows of the paper TEST were scored under OTHER splits. Counts only, no model.

  official   connections of the official (temporal) files, matched by both TCP base sequence numbers, bytes and TTLs
             (the two releases format other columns differently, so whole rows cannot be compared; TCP rows only)
  ninety_ten the `random` split before 09/04/2026 was 90/10; random_3way was drawn from its concatenation with
             random_state=42, so replaying that draw gives the origin of every row

  nice -n 15 python scripts/ids199_unsw_history.py --out docs/ids199/unsw_history.yaml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ids199_build_paper_split import source_file
from ids199_check_paper_split import row_hash, share
from wnn.ids.paper_split import PARTS, SELECTION_SPLIT
from wnn.ids.paper_split_store import PaperSplitStore
from wnn.io import research_yaml as ry

REPO = "lacg030175/UNSW-NB15"
CONNECTION = ["stcpb", "dtcpb", "sbytes", "dbytes", "sttl", "dttl"]
NINETY_TEN_REVISION = "cedae5c1e2c60ec6cbc5cacf14de139199e6150d"


def official(path: Path) -> dict:
	frame = pq.read_table(path, columns=["stcpb", "label"]).to_pandas()
	tcp, attack = (frame["stcpb"] != 0).to_numpy(), (frame["label"] == 1).to_numpy()
	key = row_hash(path, CONNECTION)[tcp]
	seen = {p: row_hash(source_file(REPO, "temporal_3way", p), CONNECTION) for p in PARTS}
	return {"tcp_rows": int(tcp.sum()), "tcp_attack_rows": int((tcp & attack).sum()), "attack_rows": int(attack.sum()),
		"in_official_train": share(key, seen["train"], attack[tcp]),
		"in_official_test_or_val": share(key, np.concatenate([seen["test"], seen["validation"]]), attack[tcp])}


def ninety_ten(ids: dict) -> dict:
	from huggingface_hub import hf_hub_download
	from sklearn.model_selection import train_test_split
	names = ["train-00000-of-00002", "train-00001-of-00002", "test-00000-of-00001"]
	files = [Path(hf_hub_download(REPO, f"random/{n}.parquet", repo_type="dataset", revision=NINETY_TEN_REVISION,
		local_files_only=True)) for n in names]
	columns = pq.ParquetFile(files[0]).schema_arrow.names
	rows = np.concatenate([row_hash(f, columns) for f in files])
	y = np.concatenate([pq.read_table(f, columns=["label"])["label"].to_numpy() for f in files])
	n_train = len(rows) - pq.ParquetFile(files[2]).metadata.num_rows
	train, held = train_test_split(np.arange(len(rows)), test_size=0.2, random_state=42, stratify=y)
	test, val = train_test_split(held, test_size=0.5, random_state=42, stratify=y[held])
	origin = np.concatenate([train, test, val])
	today = np.concatenate([row_hash(source_file(REPO, SELECTION_SPLIT, p), columns) for p in PARTS])
	return {"replay_matches_random_3way": bool(np.array_equal(rows[origin], today)), "ninety_ten_test_rows": len(rows) - n_train,
		"paper_rows_from_it": {p: int((origin[ids[p]] >= n_train).sum()) for p in PARTS}}


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--out", type=Path, required=True)
	a = ap.parse_args()
	path = PaperSplitStore().part_path(REPO, "test")
	with np.load(path.parent.parent / "row_ids.npz") as z:
		ids = {p: z[p] for p in PARTS}
	out = {"official": official(path), "ninety_ten": ninety_ten(ids)}
	print(ry.dumps(ry.load(ry.dump(out, a.out))))


if __name__ == "__main__":
	main()
