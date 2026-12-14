"""BenchPaths: the ONE place that knows where the controller bench reads and writes (WNN-7).

logs/controller/ is OUTPUT only: run logs (ctrl48/), score caches (ctrl83/data, ctrl93/data, ctrl101/data, ...),
probe dumps and the run registry. The directory names are historical (the story that first wrote them) and are kept
so every existing cache stays where the readers (scripts/ctrl_seed_table.py) find it; only this file names them.

The logs root is SHARED by every checkout (absolute; WNN_CTRL_LOGS overrides it, e.g. a scratch tree for a gate),
so a run scored from a worktree lands where the live readout looks. The per-cache env overrides of the old scripts
(ALLIN_DATA, TRACK_DATA) are kept with their old meaning.
"""
import os
from dataclasses import dataclass
from pathlib import Path

SHARED_LOGS = "/Users/lacg/wnn/logs/controller"
VENV_PYTHON = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python"
REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class BenchPaths:
	logs: Path      # the shared controller logs root (output only)
	repo: Path      # THIS checkout (its src tree and accelerator sources are what a scorer runs)
	python: str     # the venv interpreter every child process runs

	@classmethod
	def from_env(cls) -> "BenchPaths":
		return cls(logs=Path(os.environ.get("WNN_CTRL_LOGS", SHARED_LOGS)), repo=REPO_ROOT,
		           python=os.environ.get("WNN_CTRL_PYTHON", VENV_PYTHON))

	@property
	def runs(self) -> Path:
		"""The flown runs' .out / .done / _winner.yaml.gz (historically ctrl48/)."""
		return self.logs / "ctrl48"

	@property
	def runs_log(self) -> Path:
		return self.runs / "runs.log"

	def run_out(self, tag: str) -> Path:
		return self.runs / f"{tag}.out"

	def winner(self, tag: str) -> Path:
		return self.runs / f"{tag}_winner.yaml.gz"

	@property
	def allin_data(self) -> Path:
		"""All-in (and 2 s cell) caches; ALLIN_DATA overrides (a scratch dir for a re-score gate)."""
		return Path(os.environ.get("ALLIN_DATA") or self.logs / "ctrl83" / "data")

	@property
	def long_data(self) -> Path:
		"""The CTRL-93 long-horizon probe caches (allin.py's reproduction gate reads them)."""
		return self.logs / "ctrl93" / "data"

	@property
	def track_data(self) -> Path:
		"""Figure-8 tracking caches; TRACK_DATA overrides."""
		return Path(os.environ.get("TRACK_DATA") or self.logs / "ctrl101" / "data")

	@property
	def hold_trace_data(self) -> Path:
		return self.logs / "ctrl103" / "data" / "holdtrace"

	@property
	def registry(self) -> Path:
		"""The run registry (append-only YAML stream); WNN_CTRL_REGISTRY overrides (tests, scratch gates)."""
		return Path(os.environ.get("WNN_CTRL_REGISTRY") or self.logs / "registry" / "runs.yaml")

	@property
	def registry_seed(self) -> Path:
		return self.repo / "experiments" / "controller" / "registry_seed.yaml"

	@property
	def scoring_lock(self) -> Path:
		return self.logs / "registry" / "scoring.lock"

	@property
	def src(self) -> Path:
		return self.repo / "src"

	@property
	def accelerator(self) -> Path:
		return self.src / "wnn" / "ram" / "strategies" / "accelerator"

	def story_dir(self, story: str) -> Path:
		"""logs/controller/<story> for a story id like 'CTRL-109' (output only: gate dirs, driver out)."""
		return self.logs / story.lower().replace("-", "")
