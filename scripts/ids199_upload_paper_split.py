"""IDS-199: publish the paper split of one dataset to its Hugging Face repository. NEEDS LUIZ'S GO.

Without --upload it only prints what it would do (no network). With --upload it adds one commit: three parquet
files under random_3way_paper/ plus the config entry in README.md. Existing files are not touched. Run it while the
IDS worker is idle.

  python scripts/ids199_upload_paper_split.py lacg030175/UNSW-NB15 [--upload]
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wnn.ids.paper_split import PAPER_SPLIT, PARTS
from wnn.ids.paper_split_store import MANIFEST, PaperSplitStore
from wnn.io import research_yaml as ry


def readme_with_config(text: str) -> str:
	"""README text with the new config added at the end of its `configs:` list."""
	front = text.split("---\n")[1]
	if PAPER_SPLIT in front:
		raise ValueError("the README already lists the paper split")
	indent = re.search(r"^configs:\n( *)- ", front, re.M).group(1)
	rows = [f"{indent}- config_name: {PAPER_SPLIT}", f"{indent}  data_files:"]
	for part in PARTS:
		rows += [f"{indent}    - split: {part}", f"{indent}      path: {PAPER_SPLIT}/{part}-*"]
	head, tail = front.split("configs:\n")
	lines = tail.splitlines(keepends=True)
	end = next((i for i, l in enumerate(lines) if re.match(r"\w", l)), len(lines))
	new = head + "configs:\n" + "".join(lines[:end]) + "\n".join(rows) + "\n" + "".join(lines[end:])
	before, after = ry.loads(front), ry.loads(new)
	if after["configs"][:-1] != before["configs"]:
		raise ValueError("the README edit changed an existing config")
	return text.replace(front, new, 1)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("repo", choices=sorted(ry.load(MANIFEST)["repos"]))
	ap.add_argument("--upload", action="store_true", help="really publish (default: print only)")
	a = ap.parse_args()
	from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
	store = PaperSplitStore()
	store.verify(a.repo)
	files = {f"{PAPER_SPLIT}/{store.part_path(a.repo, p).name}": store.part_path(a.repo, p) for p in PARTS}
	readme = readme_with_config(Path(hf_hub_download(a.repo, "README.md", repo_type="dataset",
		local_files_only=not a.upload)).read_text())
	for name, path in files.items():
		print(f"{a.repo}: {name} ({path.stat().st_size / 1e6:.1f} MB)")
	print(f"{a.repo}: README.md with config {PAPER_SPLIT}")
	if not a.upload:
		print("DRY RUN: nothing was sent")
		return
	ops = [CommitOperationAdd(n, str(p)) for n, p in files.items()] + [CommitOperationAdd("README.md", readme.encode())]
	print(HfApi().create_commit(a.repo, ops, commit_message=f"Add {PAPER_SPLIT}", repo_type="dataset"))


if __name__ == "__main__":
	main()
