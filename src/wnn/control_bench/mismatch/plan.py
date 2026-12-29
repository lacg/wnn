"""The CTRL-205 grid, fixed before any result (docs/ctrl205_model_mismatch_prereg.md section 3): levels, tasks, controllers."""
import dataclasses as dc
import os

from wnn.control_bench.mismatch.level import MismatchLevel
from wnn.control_bench.paths import BenchPaths

LEVELS = (("nominal", (0,)), ("mass", (0.4, 0.5, 0.62, 0.8, 1.2, 1.38, 1.6, 1.8)), ("wear", (0.2, 0.36, 0.5, 0.65)), ("lag", (0.3, 0.4, 0.6, 0.8)),
	("delay", (10, 16, 24, 32)), ("noise", (2, 4, 8, 16)), ("push", (2, 5, 10, 20)), ("all", (0.5, 1.25, 1.5, 2)))
TASKS = ("hold", "5.5", "3.5")            # hold 10 s, the figure-8 at T = 5.5 and 3.5 s
PARITY = MismatchLevel("all", 1.0, False, 100)   # the all-in cell at its own size: must repeat the table's rows


@dc.dataclass(frozen=True)
class Arm:
	name: str        # the row
	story: str       # logs/controller/<story>
	registry: str    # the TEST reads' file prefix
	folder: str      # the memories, below the story's data
	seeds: tuple


R3_ARMS = (Arm("R3-B 10 s flights (CTRL-190)", "ctrl190", "ctrl190r3bt", "", tuple(range(1, 10))), Arm("R3-B (CTRL-187)", "ctrl187", "ctrl187r3bp", "", tuple(range(1, 10))),
	Arm("R3-B 128 starts (CTRL-196 A)", "ctrl196", "ctrl196r3bn", "hints", (1, 2, 3)),
	Arm("R3-B varied drones (CTRL-207)", "ctrl207", "ctrl207r3bv", "varied", (1, 2, 3)))   # trained wider than the stars of report.py say: mass x0.5 to 1.6, lag 0.20 to 0.80 s, delay 0 to 24 ms

# CTRL-204's rows (gains frozen in fair/frozen.py), added before they flew: (id, row name)
CLASSICAL = (("fpid", "PID tuned"), ("fgeo", "Geometric tuned"), ("pidabp", "PID untuned + tilt corr."))
SENSOR = "+pos-mocap-087307d6"


def fair_test_dir():
	return BenchPaths.from_env().logs / "ctrl204" / "test"


def grid() -> list:
	return [MismatchLevel(axis, float(v)) for axis, values in LEVELS for v in values]


def steady_command_grid() -> list:
	"""The secondary read: nominal and the mass axis without the thrust offset."""
	return [dc.replace(x, steady_command=True) for x in grid() if x.axis in ("nominal", "mass")]


def arm_of(story: str) -> Arm:
	return {a.story: a for a in R3_ARMS}[story]


def artifact(arm: Arm, seed: int) -> str:
	return os.path.join(str(BenchPaths.from_env().logs), arm.story, "data", arm.folder, f"ctrl170r3b_s{seed}__it15000.npz")


def published_stem(arm: Arm, seed: int) -> str:
	return os.path.join(str(BenchPaths.from_env().logs), arm.story, "data", "test", f"{arm.registry}_s{seed}_15k")


def data_dir() -> str:
	return os.environ.get("CTRL205_DATA") or os.path.join(str(BenchPaths.from_env().logs), "ctrl205", "data")


def result_path(controller: str, level: MismatchLevel, task: str) -> str:
	return os.path.join(data_dir(), f"{controller}__{level.cell()}__{task}.yaml")


STOPPED = 3   # exit code of a read that found the stop file; 1 and 2 stay real failures


def leave_if_stopped() -> None:
	if os.path.exists(os.path.join(os.path.dirname(data_dir()), "stop")):
		print("[ctrl205] stopped by request before the next read", flush=True)
		raise SystemExit(STOPPED)
