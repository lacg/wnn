"""Where the teacher-free rows of the standard tables come from (Luiz 26/12/2026: R3 results in the respective tables). One table shows one split:
  ""         the first recipe's one TEST read (CTRL-170)
  "r3-no-error"  the TEST reads of the R3 arms after it, without the random hover thrust error: the rows of the one table (one_table.py, CTRL-217)
  "r3-test"  the same arms' reads WITH that error of up to 10 % (docs/ctrl170_prereg.md section 38), kept for the flow pages of arms never read without it
  "val"      the reads on R3's VAL units: tuning numbers, an internal view, never shown to Luiz or reported"""
from dataclasses import dataclass
from pathlib import Path

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.constants import (R3_NO_ERROR_NOTE, R3_TEST_ARMS, R3_TEST_NOTE, R3_TEST_PERIODS, R3_TEST_SEEDS, TEACHER_FREE_ARMS, TEACHER_FREE_HORIZON,
	TEACHER_FREE_NOTE, TEACHER_FREE_SENSOR, TEACHER_FREE_TRACK_NOTE, TEACHER_FREE_VAL_ARMS, TEACHER_FREE_VAL_EPISODES, TEACHER_FREE_VAL_NOTE,
	TEACHER_FREE_VAL_ROW_SEEDS, TEACHER_FREE_VAL_SEEDS, UNITS_EPS)
from wnn.io import research_yaml as ry

VAL, R3_TEST, R3_NO_ERROR = "val", "r3-test", "r3-no-error"
R3_SPLITS = (R3_NO_ERROR, R3_TEST)   # one split = one condition, so no row can mix the two


@dataclass(frozen=True)
class TeacherFreeSource:
	split: str = ""

	@property
	def is_val(self) -> bool:
		return self.split == VAL

	@property
	def is_r3_test(self) -> bool:
		return self.split in R3_SPLITS

	@property
	def seed_episodes(self) -> int:
		return TEACHER_FREE_VAL_EPISODES if self.is_val else UNITS_EPS

	@property
	def hold_note(self) -> str:
		return {VAL: TEACHER_FREE_VAL_NOTE, R3_TEST: R3_TEST_NOTE, R3_NO_ERROR: R3_NO_ERROR_NOTE}.get(self.split, TEACHER_FREE_NOTE)

	@property
	def track_note(self) -> str:
		return {VAL: TEACHER_FREE_VAL_NOTE, R3_TEST: R3_TEST_NOTE, R3_NO_ERROR: R3_NO_ERROR_NOTE}.get(self.split, TEACHER_FREE_TRACK_NOTE)

	def arms(self) -> tuple:
		"""((file stem with {s} = the seed, label), ..)"""
		first = tuple((f"{arm}_s{{s}}", lab) for arm, lab in TEACHER_FREE_ARMS)
		return {VAL: TEACHER_FREE_VAL_ARMS, R3_TEST: R3_TEST_ARMS, R3_NO_ERROR: R3_TEST_ARMS}.get(self.split, first)

	def track_seeds(self, seeds: list) -> list:
		"""The figure-8 table pools the WNN arms' seeds; a VAL table has no such arm."""
		return list(TEACHER_FREE_VAL_SEEDS) if self.is_val else seeds

	def row_seeds(self, label: str, seeds) -> tuple:
		"""The seeds one row pools, the same in the hold and the figure-8 table."""
		if self.is_val:
			return TEACHER_FREE_VAL_ROW_SEEDS.get(label, TEACHER_FREE_VAL_SEEDS)
		return self.read_seeds(label) if self.is_r3_test else tuple(seeds)

	def read_seeds(self, label: str) -> tuple:
		"""Every seed of the arm whose hold and three figure-8 reads are all there: a seed half read is in neither table."""
		stem = {lab: stem for stem, lab in self.arms()}[label]
		return tuple(s for s in R3_TEST_SEEDS if self.is_read(stem.format(s=s)))

	def is_read(self, name: str) -> bool:
		"""The hold and the three figure-8 reads of one memory are all there."""
		return all(ry.exists(p) for p in (self.hold_file(name), *(self.track_file(name, "all", t) for t in R3_TEST_PERIODS)))

	def hold_file(self, name: str) -> Path:
		return self._file(name, f"all+pos-{TEACHER_FREE_SENSOR}__{TEACHER_FREE_HORIZON:g}s", "hold_val")

	def track_file(self, name: str, cell: str, t: float) -> Path:
		return self._file(name, f"track_{cell}+pos-{TEACHER_FREE_SENSOR}_fig8_T{t:g}", "track_mix_15k")

	def _file(self, name: str, read: str, reference_dir: str) -> Path:
		paths = BenchPaths.from_env()
		story = name[:7]   # 'ctrl170' = the reference memories, a later story's reads are together in its data/val or data/test
		if self.split == R3_NO_ERROR:   # their names say noerr where the others name the cell, 'all'
			file = f"{name}__{read.replace('all+', 'noerr+', 1)}.yaml"
			own = paths.logs / story / "data" / "test" / file   # an arm whose launcher reads it without the error itself (CTRL-218)
			return own if ry.exists(own) else paths.r3_no_thrust_error / file
		if self.split == R3_TEST:
			return paths.logs / story / "data" / "test" / f"{name}__{read}.yaml"
		if not self.is_val:
			return paths.teacher_free_test / f"{name}__{read}.yaml"
		return paths.logs / story / "data" / (reference_dir if story == "ctrl170" else VAL) / f"{name}__{read}__val.yaml"
