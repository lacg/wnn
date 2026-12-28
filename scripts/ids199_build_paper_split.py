"""IDS-199: build the paper split of one dataset, on the WD drive only (no upload).

Reads the cached random_3way parquet files, draws the new parts (wnn/ids/paper_split.py), writes them with the
same columns and types, saves the row ids, and records hashes and counts in the manifest that git tracks.

  nice -n 15 python scripts/ids199_build_paper_split.py lacg030175/UNSW-NB15
  nice -n 15 python scripts/ids199_build_paper_split.py lacg030175/CICIDS2017
  nice -n 15 python scripts/ids199_build_paper_split.py lacg030175/CIC-IoT-2023-neto-subsample
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wnn.io import research_yaml as ry
from wnn.ids.paper_split import PAPER_SPLIT, PAPER_SPLIT_SEED, PARTS, SELECTION_SPLIT, check_row_ids, draw_paper_split
from wnn.ids.paper_split_store import DEFAULT_ROOT, MANIFEST, file_sha256

REPOS = ("lacg030175/UNSW-NB15", "lacg030175/CICIDS2017", "lacg030175/CIC-IoT-2023-neto-subsample")


def source_file(repo: str, config: str, part: str) -> Path:
	"""The cached Hugging Face file (never downloads)."""
	from huggingface_hub import hf_hub_download
	name = f"{config}/{part}-00000-of-00001.parquet"
	return Path(hf_hub_download(repo, name, repo_type="dataset", local_files_only=True))


def write_parts(repo: str, ids: dict, folder: Path) -> dict:
	files = [source_file(repo, SELECTION_SPLIT, p) for p in PARTS]
	codec = pq.ParquetFile(files[0]).metadata.row_group(0).column(0).compression
	pool = pa.concat_tables([pq.read_table(f) for f in files])
	out = {}
	for part in PARTS:
		path = folder / f"{part}-00000-of-00001.parquet"
		pq.write_table(pool.take(pa.array(ids[part])), path, compression=codec)
		out[part] = {"rows": len(ids[part]), "sha256": file_sha256(path)}
	return out


def update_manifest(repo: str, entry: dict) -> None:
	doc = ry.load(MANIFEST) if MANIFEST.is_file() else {"split": PAPER_SPLIT, "seed": PAPER_SPLIT_SEED, "repos": {}}
	doc["repos"][repo] = entry
	ry.dump(doc, MANIFEST)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("repo", choices=REPOS)
	repo = ap.parse_args().repo
	pa.set_cpu_count(2)
	files = {p: source_file(repo, SELECTION_SPLIT, p) for p in PARTS}
	y = {p: pq.read_table(f, columns=["label"])["label"].to_numpy() for p, f in files.items()}
	ids = draw_paper_split(y["train"], y["test"], y["validation"], PAPER_SPLIT_SEED)
	check_row_ids(ids, len(y["train"]), sum(map(len, y.values())))
	folder = DEFAULT_ROOT / repo.split("/")[-1] / PAPER_SPLIT
	folder.mkdir(parents=True, exist_ok=True)
	np.savez_compressed(folder.parent / "row_ids.npz", train=ids["train"], test=ids["test"], validation=ids["validation"])
	parts = write_parts(repo, ids, folder)
	source = {p: file_sha256(f) for p, f in files.items()}
	update_manifest(repo, {"source_split": SELECTION_SPLIT, "source_sha256": source, "parts": parts})
	print(repo, parts)


if __name__ == "__main__":
	main()
