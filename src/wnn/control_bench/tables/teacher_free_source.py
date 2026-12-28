"""Where the teacher-free rows of the standard tables come from (Luiz 26/12/2026: R3 results in the respective tables). split "" = the arms'
one TEST read; split "val" = the reads on R3's VAL units (tuning numbers, never reported), with their own arms. One table shows one split."""
from dataclasses import dataclass
from pathlib import Path

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.constants import (TEACHER_FREE_ARMS, TEACHER_FREE_HORIZON, TEACHER_FREE_SENSOR, TEACHER_FREE_VAL_ARMS,
	TEACHER_FREE_VAL_EPISODES, TEACHER_FREE_VAL_ROW_SEEDS, TEACHER_FREE_VAL_SEEDS, UNITS_EPS)

VAL = "val"


@dataclass(frozen=True)
class TeacherFreeSource:
	split: str = ""

	@property
	def is_val(self) -> bool:
		return self.split == VAL

	@property
	def seed_episodes(self) -> int:
		return TEACHER_FREE_VAL_EPISODES if self.is_val else UNITS_EPS

	def arms(self) -> tuple:
		"""((file stem with {s} = the seed, label), ..)"""
		return TEACHER_FREE_VAL_ARMS if self.is_val else tuple((f"{arm}_s{{s}}", lab) for arm, lab in TEACHER_FREE_ARMS)

	def track_seeds(self, seeds: list) -> list:
		"""The figure-8 table pools the WNN arms' seeds; a VAL table has no such arm."""
		return list(TEACHER_FREE_VAL_SEEDS) if self.is_val else seeds

	def row_seeds(self, label: str, seeds) -> tuple:
		"""The seeds one row pools, the same in the hold and the figure-8 table."""
		return TEACHER_FREE_VAL_ROW_SEEDS.get(label, TEACHER_FREE_VAL_SEEDS) if self.is_val else tuple(seeds)

	def hold_file(self, name: str) -> Path:
		return self._file(name, f"all+pos-{TEACHER_FREE_SENSOR}__{TEACHER_FREE_HORIZON:g}s", "hold_val")

	def track_file(self, name: str, cell: str, t: float) -> Path:
		return self._file(name, f"track_{cell}+pos-{TEACHER_FREE_SENSOR}_fig8_T{t:g}", "track_mix_15k")

	def _file(self, name: str, read: str, reference_dir: str) -> Path:
		paths = BenchPaths.from_env()
		if not self.is_val:
			return paths.teacher_free_test / f"{name}__{read}.yaml"
		story = name[:7]   # 'ctrl170' = the reference memories, a later story's reads are together in its data/val
		return paths.logs / story / "data" / (reference_dir if story == "ctrl170" else VAL) / f"{name}__{read}__val.yaml"
