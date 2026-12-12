"""Independent proof of the WNN-13 document-column migration (JSON text -> YAML text).

	python dashboard/scripts/verify_yaml_migration.py <pre.db> <post.db>

pre.db is the backup taken before `wnn-dashboard migrate-yaml`, post.db the migrated DB. For every
document column and every row, the legacy text is parsed with Python's json module (a parser
independent of the Rust migration) and the migrated text with wnn.io's ResearchLoader (the reader
every Python consumer uses) AND with vanilla PyYAML CSafeLoader (YAML 1.1: yes/off/dates typed);
all three documents must be equal (NaN == NaN). Also checks that no
row is still JSON-shaped and that row counts match. Exit 1 on any mismatch.
"""
import json
import math
import sqlite3
import sys

import yaml

from wnn.io import research_yaml

COLUMNS = (
	("flows", "config_json"), ("experiments", "params_json"), ("experiments", "extra_metrics_json"),
	("experiments", "gating_results"), ("test_summaries", "threshold_metadata"),
	("checkpoints", "genome_stats_json"), ("gating_runs", "config_json"), ("gating_runs", "results_json"),
	("combined_test_summaries", "per_stage_ce_json"), ("combined_test_summaries", "per_stage_acc_json"),
	("genomes", "tiers_json"), ("genomes", "hf_config_json"), ("flow_reports", "json"), ("seed_runs", "extra_json"),
)


def same(a, b) -> bool:
	if isinstance(a, float) and isinstance(b, float):
		return a == b or (math.isnan(a) and math.isnan(b))
	if isinstance(a, dict) and isinstance(b, dict):
		return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
	if isinstance(a, list) and isinstance(b, list):
		return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
	return type(a) is type(b) and a == b


def is_json_shaped(text) -> bool:
	return text is not None and text.lstrip()[:1] in ("{", "[") and text.strip() not in ("{}", "[]")


def verify_column(db: sqlite3.Connection, table: str, column: str) -> tuple[int, int, int]:
	"""(rows compared, mismatches, still JSON-shaped)."""
	sql = f"SELECT p.rowid, p.{column}, q.{column} FROM pre.{table} p JOIN main.{table} q ON q.rowid = p.rowid"
	compared = bad = shaped = 0
	for rid, old, new in db.execute(sql):
		if not is_json_shaped(old):
			continue
		compared += 1
		shaped += is_json_shaped(new)
		legacy = json.loads(old)
		# both the project reader and a VANILLA YAML 1.1 reader (timestamps and all) must agree
		if not (same(legacy, research_yaml.loads(new)) and same(legacy, yaml.load(new, Loader=yaml.CSafeLoader))):
			bad += 1
			if bad <= 3:
				print(f"  MISMATCH {table}.{column} rowid {rid}", flush=True)
	return compared, bad, shaped


def has_column(db: sqlite3.Connection, table: str, column: str) -> bool:
	return any(r[1] == column for r in db.execute(f"PRAGMA pre.table_info({table})"))


def main(pre_path: str, post_path: str) -> int:
	db = sqlite3.connect(f"file:{post_path}?mode=ro", uri=True)
	db.execute("ATTACH DATABASE ? AS pre", (f"file:{pre_path}?mode=ro",))
	failed = False
	for table, column in COLUMNS:
		if not has_column(db, table, column):
			print(f"{table}.{column}: absent")
			continue
		n_pre = db.execute(f"SELECT COUNT(*) FROM pre.{table}").fetchone()[0]
		n_post = db.execute(f"SELECT COUNT(*) FROM main.{table}").fetchone()[0]
		compared, bad, shaped = verify_column(db, table, column)
		failed |= bool(bad or shaped or n_pre != n_post)
		print(f"{table}.{column}: rows {n_pre}/{n_post}, compared {compared}, mismatches {bad}, still-JSON {shaped}", flush=True)
	print("RESULT:", "FAIL" if failed else "PASS")
	return 1 if failed else 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1], sys.argv[2]))
