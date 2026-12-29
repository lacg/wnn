"""One row of the ordinary day's table (day_table.py): its label and where its TEST reads lie, one name per seed."""
from dataclasses import dataclass
from pathlib import Path

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.constants import R3_TEST_PERIODS, R3_TEST_SEEDS, TEACHER_FREE_HORIZON, TEACHER_FREE_SENSOR
from wnn.io import research_yaml as ry

CLASSICAL, R3, RIVAL = "classical", "r3", "rival"


@dataclass(frozen=True)
class DayRow:
	label: str
	kind: str    # CLASSICAL (one read, no seed) | R3 | RIVAL (a learned head of registry/mlp_ids.py)
	story: str   # the folder under the logs root
	run: str     # the reads' name with {s} = the seed; "" = not chosen yet, no row

	def seeds(self) -> tuple:
		"""The seeds whose hold and three figure-8 reads are all there (a classical row's one read counts as seed 1)."""
		if not self.run:
			return ()
		return tuple(s for s in ((1,) if self.kind == CLASSICAL else R3_TEST_SEEDS) if self.is_read(self.name(s)))

	def name(self, seed: int) -> str:
		return self.run.format(s=seed)

	def is_read(self, name: str) -> bool:
		return all(ry.exists(p) for p in (self.hold_file(name), *(self.track_file(name, t) for t in R3_TEST_PERIODS)))

	def hold_file(self, name: str) -> Path:
		return self.folder() / f"{name}__day+pos-{TEACHER_FREE_SENSOR}__{TEACHER_FREE_HORIZON:g}s.yaml"

	def track_file(self, name: str, t: float) -> Path:
		return self.folder() / f"{name}__track_day+pos-{TEACHER_FREE_SENSOR}_fig8_T{t:g}.yaml"

	def folder(self) -> Path:
		return BenchPaths.from_env().logs / self.story / "data" / "test"
