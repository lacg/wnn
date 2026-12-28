"""PaperSplitStore: reads the paper split (IDS-199) from the WD drive, or from Hugging Face once uploaded."""

from __future__ import annotations

import hashlib
from pathlib import Path

from wnn.io import research_yaml as ry
from .paper_split import PAPER_SPLIT, PARTS

DEFAULT_ROOT = Path("/Volumes/20260401-WDBlack-SN850X-2TB/wnn/ids_paper_split")
MANIFEST = Path(__file__).resolve().parent / "paper_split_manifest.yaml"


def file_sha256(path: Path) -> str:
	with open(path, "rb") as f:
		return hashlib.file_digest(f, "sha256").hexdigest()


class PaperSplitStore:
	"""The manifest (in git) pins every file's hash and row count; a mismatch is refused."""

	def __init__(self, root: Path = DEFAULT_ROOT, manifest: Path = MANIFEST):
		self.root = Path(root)
		self.repos = ry.load(manifest)["repos"]

	def part_path(self, repo_id: str, part: str) -> Path:
		return self.root / repo_id.split("/")[-1] / PAPER_SPLIT / f"{part}-00000-of-00001.parquet"

	def load(self, repo_id: str, streaming: bool = False):
		"""The split as a datasets DatasetDict (IterableDatasetDict when streaming)."""
		parts = self._parts(repo_id)
		if not self.part_path(repo_id, "train").parent.is_dir():
			return self._from_hub(repo_id, parts, streaming)
		self.verify(repo_id)
		from datasets import load_dataset
		files = {p: str(self.part_path(repo_id, p)) for p in PARTS}
		print(f"  [PAPER SPLIT] {repo_id} from {self.root} (hashes match the manifest)")
		return load_dataset("parquet", data_files=files, cache_dir=str(self.root / "arrow_cache"), streaming=streaming)

	def verify(self, repo_id: str) -> None:
		for part, want in self._parts(repo_id).items():
			path = self.part_path(repo_id, part)
			if not path.is_file():
				raise FileNotFoundError(f"paper split: {path} is missing")
			if file_sha256(path) != want["sha256"]:
				raise ValueError(f"paper split: {path} does not match the manifest hash")

	def _parts(self, repo_id: str) -> dict:
		if repo_id not in self.repos:
			raise ValueError(f"no {PAPER_SPLIT} split for {repo_id}; it exists for {sorted(self.repos)}")
		return self.repos[repo_id]["parts"]

	@staticmethod
	def _from_hub(repo_id: str, parts: dict, streaming: bool):
		from datasets import load_dataset
		ds = load_dataset(repo_id, PAPER_SPLIT, streaming=streaming)
		if not streaming:
			wrong = [p for p in PARTS if len(ds[p]) != parts[p]["rows"]]
			if wrong:
				raise ValueError(f"paper split from Hugging Face {repo_id}: wrong row count in {wrong}")
		return ds


def load_split(repo_id: str, config: str, streaming: bool = False):
	"""Every IDS split read goes through here. Any name but the paper split = plain load_dataset, unchanged."""
	if config == PAPER_SPLIT:
		return PaperSplitStore().load(repo_id, streaming)
	from datasets import load_dataset
	return load_dataset(repo_id, config, streaming=streaming) if streaming else load_dataset(repo_id, config)
