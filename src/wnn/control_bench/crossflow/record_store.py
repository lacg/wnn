"""CTRL-172: the run records of a spec (score.py writes <out>/<cell>__<controller>__<task>.yaml, one record per TEST
unit). READ-ONLY, and it never opens <out>/sealed/: the foreign records are read only after score --unseal moved them
out (prereg §7 step 5). A path that resolves inside sealed/ is refused."""
import os

from wnn.control_bench.crossflow.task_read import TaskRead
from wnn.control_bench.crossflow.unit_read import UnitRead
from wnn.io import research_yaml as ry


class RecordStore:
	def __init__(self, spec: dict):
		self.spec = spec
		self.out = os.path.realpath(spec["out"])
		self.sealed = os.path.join(self.out, "sealed")

	def path(self, cell: str, controller: str, task: str) -> str:
		p = os.path.realpath(os.path.join(self.out, f"{cell}__{controller}__{task}.yaml"))
		if p == self.sealed or p.startswith(self.sealed + os.sep):
			raise SystemExit(f"ctrl172 table: refusing a sealed record {p} (score --unseal first)")
		return p

	def kind(self, task: str) -> str:
		return "hold" if self.spec["tasks"][task]["kind"] == "hold" else "fig8"

	def load(self, cell: str, controller: str, task: str):
		"""The TaskRead of (cell, controller, task), or None when no record exists yet."""
		p = self.path(cell, controller, task)
		if not ry.exists(p):
			return None
		recs = list(ry.load_records(p))
		if not recs:
			return None
		return TaskRead([UnitRead(r, self.kind(task)) for r in recs], self.kind(task))

	def sealed_count(self) -> int:
		"""How many record files are still sealed (reported, never read)."""
		return len(ry.glob(self.sealed, "*.yaml")) if os.path.isdir(self.sealed) else 0
