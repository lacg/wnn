"""CTRL-172: the run records of a spec (score.py writes <out>/<cell>__<controller>__<task>.yaml, one record per TEST
unit). READ-ONLY, and it never opens <out>/sealed/: the foreign records are read only after score --unseal moved them
out (prereg §7 step 5). A path that resolves inside sealed/ is refused."""
import os
from concurrent.futures import ProcessPoolExecutor

from wnn.control_bench.crossflow.task_read import TaskRead
from wnn.control_bench.crossflow.unit_read import UnitRead
from wnn.io import research_yaml as ry

WORKERS = 10   # parsing is one core per file


def read_task(path: str, kind: str):
	"""The TaskRead of one record file, or None when it is absent or empty."""
	if not ry.exists(path):
		return None
	recs = list(ry.load_records(path))
	return TaskRead([UnitRead(r, kind) for r in recs], kind) if recs else None


class RecordStore:
	def __init__(self, spec: dict):
		self.spec = spec
		self.out = os.path.realpath(spec["out"])
		self.sealed = os.path.join(self.out, "sealed")
		self.reads = {}   # (cell, controller, task) -> TaskRead | None; the records of a finished flight do not change

	def path(self, cell: str, controller: str, task: str) -> str:
		p = os.path.realpath(os.path.join(self.out, f"{cell}__{controller}__{task}.yaml"))
		if p == self.sealed or p.startswith(self.sealed + os.sep):
			raise SystemExit(f"ctrl172 table: refusing a sealed record {p} (score --unseal first)")
		return p

	def kind(self, task: str) -> str:
		return "hold" if self.spec["tasks"][task]["kind"] == "hold" else "fig8"

	def load(self, cell: str, controller: str, task: str):
		"""The TaskRead of (cell, controller, task), or None when no record exists yet."""
		key = (cell, controller, task)
		if key not in self.reads:
			self.reads[key] = read_task(self.path(*key), self.kind(task))
		return self.reads[key]

	def preload(self, keys: list, workers: int = WORKERS) -> None:
		"""Parse many record files at once; load() then answers from memory (each file is read once per table)."""
		keys = [k for k in dict.fromkeys(keys) if k not in self.reads]
		if not keys:
			return
		with ProcessPoolExecutor(max_workers=min(workers, len(keys))) as pool:
			for key, read in zip(keys, pool.map(read_task, [self.path(*k) for k in keys], [self.kind(k[2]) for k in keys])):
				self.reads[key] = read

	def sealed_count(self) -> int:
		"""How many record files are still sealed (reported, never read)."""
		return len(ry.glob(self.sealed, "*.yaml")) if os.path.isdir(self.sealed) else 0
