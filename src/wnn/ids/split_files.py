"""Where the parquet file of one split part lives: the WD drive for the paper split, else the Hugging Face cache.

For counts and row comparisons that need columns the loaders drop. Never downloads."""

from __future__ import annotations

from pathlib import Path

from .paper_split import PAPER_SPLIT
from .paper_split_store import PaperSplitStore


def source_file(repo: str, config: str, part: str) -> Path:
	"""The cached Hugging Face file (never downloads)."""
	from huggingface_hub import hf_hub_download
	name = f"{config}/{part}-00000-of-00001.parquet"
	return Path(hf_hub_download(repo, name, repo_type="dataset", local_files_only=True))


def split_part_file(repo: str, split: str, part: str) -> Path:
	return PaperSplitStore().part_path(repo, part) if split == PAPER_SPLIT else source_file(repo, split, part)
