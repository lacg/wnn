"""IDS-199: main TEST score beside the no-copy score, one row per model, mean and SD over the seeds. TEST only.

  python scripts/ids199_no_copy_table.py <WNN stream> <baseline stream> ...
"""

import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wnn.io import research_yaml as ry

NAMES = {"unsw": "unsw-nb15", "cicids": "cicids2017", "ciciot": "ciciot2023_neto_subsample"}
METRICS = ("f1", "recall", "fpr", "acc")


def both_scores(record: dict) -> dict:
	"""{main, no_copy} of a WNN or a baseline record."""
	if "main" in record:
		return {"main": record["main"], "no_copy": record["no_copy"]}
	return {"main": {m: record[f"test_{m}"] for m in METRICS}, "no_copy": record["no_copy"]}


def group_key(record: dict) -> tuple:
	return (NAMES.get(record["dataset"], record["dataset"]), record["split"], record["model"], record.get("enc", "reported network"),
		record.get("mask") or record["no_copy"]["mask"])


def cell(values: list) -> str:
	sd = st.stdev(values) if len(values) > 1 else None
	return f"{st.mean(values):6.2f}" + (f"±{sd:4.2f}" if sd is not None else "     ")


def main(paths: list) -> None:
	groups = {}
	for path in paths:
		for record in ry.load_records(Path(path)):
			if "no_copy" in record:   # streams written before IDS-199 have none
				groups.setdefault(group_key(record), []).append(both_scores(record))
	head = " | ".join(f"{m.upper():>6} all  {m.upper():>6} no-copy" for m in METRICS)
	print(f"{'dataset / split':<42} {'model':<5} {'input':<20} {'n':>2} | {head} | mask")
	for (dataset, split, model, enc, mask), rows in sorted(groups.items()):
		cells = " | ".join(f"{cell([r['main'][m] for r in rows])} {cell([r['no_copy'][m] for r in rows])}  " for m in METRICS)
		print(f"{dataset + ' ' + split:<42} {model:<5} {enc:<20} {len(rows):>2} | {cells} | {mask[:8]}")


if __name__ == "__main__":
	main(sys.argv[1:])
