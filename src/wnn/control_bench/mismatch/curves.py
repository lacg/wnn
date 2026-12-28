"""The CTRL-205 numbers as curves: per direction and task, each controller's succ % at every level, and the level at which it falls below 95 %."""
import statistics

from wnn.control_bench.mismatch import plan, result
from wnn.control_bench.mismatch.level import MismatchLevel

LIMIT = 95.0
MPCOF = "MPCOF tuned"
# (key, axis, levels outward from nominal, title, the values R3-B trained on, MPCOF's design value). nominal = "exact".
DIRECTIONS = (
	("mass_light", "mass", (0.8, 0.62, 0.5, 0.4), "LIGHTER, mass x nominal", (0.62, 1.38), "1.0"),
	("mass_heavy", "mass", (1.2, 1.38, 1.6, 1.8), "HEAVIER, mass x nominal", (0.62, 1.38), "1.0"),
	("wear", "wear", (0.2, 0.36, 0.5, 0.65), "THRUST LOSS, each motor loses up to", (0.0, 0.2), "0"),
	("lag", "lag", (0.3, 0.4, 0.6, 0.8), "MOTOR LAG, settling time s (nominal 0.20)", (0.2, 0.2), "0.25"),
	("delay", "delay", (10.0, 16.0, 24.0, 32.0), "COMMAND DELAY, ms", (0.0, 0.0), "0"),
	("noise", "noise", (2.0, 4.0, 8.0, 16.0), "SENSOR NOISE (gyro and accelerometer), x datasheet", (1.0, 1.0), "none"),
	("push", "push", (2.0, 5.0, 10.0, 20.0), "STEADY PUSH, centre of gravity off by mm", (0.0, 0.0), "0, but it estimates a steady push in flight"),
	("all", "all", (0.5, 1.0, 1.25, 1.5, 2.0), "EVERYTHING AT ONCE, x the all-in cell", (0.0, 0.0), "0"),
)


def succ(read) -> float:
	return 100.0 * (1.0 - sum(read["lost"]) / (read["episodes_per_unit"] * len(read["lost"])))


def r3_read(arm, seed: int, level, task: str):
	"""One memory's read; the all-in cell itself is the published TEST read."""
	if level == MismatchLevel("all", 1.0):
		return result.published(plan.published_stem(arm, seed), task)
	return result.load(f"{arm.registry}_s{seed}", level, task)


def classical_read(name: str, level, task: str):
	return result.load(name, plan.PARITY if level == MismatchLevel("all", 1.0) else level, task)


def seeds_read(arm, levels: list, tasks: tuple) -> list:
	"""The seeds with every read of these levels and tasks: a row is a mean over the same seeds everywhere."""
	return [s for s in arm.seeds if all(r3_read(arm, s, x, t) is not None for x in levels for t in tasks)]


def main_levels() -> list:
	return plan.grid() + [MismatchLevel("all", 1.0)]


def direction_levels(direction, steady: bool = False) -> list:
	return [MismatchLevel("nominal", 0.0, steady)] + [MismatchLevel(direction[1], v, steady) for v in direction[2]]


def mean_sd(values: list) -> tuple:
	return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def fall(succ_by_level: list, levels: list):
	"""(last level held, first level below the limit): None where there is none."""
	for i, s in enumerate(succ_by_level):
		if s < LIMIT:
			return (levels[i - 1].value if i else None), levels[i].value
	return levels[-1].value, None


def trained(direction, level) -> bool:
	return level.axis == "nominal" or direction[4][0] <= level.value <= direction[4][1]
