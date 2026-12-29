"""The gain ranges of the CTRL-204 tuning and how a round of candidates is drawn (docs/ctrl204_fair_pid_prereg.md, "Tuning")."""
import math
from dataclasses import dataclass, replace

import numpy as np

from wnn.control_bench.fair.frozen import FROZEN
from wnn.control_bench.fair.mpcof_recipe import MpcofRecipe
from wnn.control_bench.fair.recipe import FairRecipe

SUM = "xy_ki"   # the gain of the sideways position integral, 0 = none, in every form
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


@dataclass(frozen=True)
class Axis:
	"""One gain: its range, searched on a log scale or a linear one."""
	name: str
	lo: float
	hi: float
	log: bool = False

	def at(self, u: float) -> float:
		if self.log:
			return math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))
		return self.lo + u * (self.hi - self.lo)

	def unit(self, v: float) -> float:
		if self.log:
			return (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
		return (v - self.lo) / (self.hi - self.lo)


OUTER = (Axis("xy_omega", 0.8, 6.0, True), Axis("xy_zeta", 0.6, 1.6), Axis("xy_ki", 0.0, 0.4), Axis("lead_s", 0.0, 0.15), Axis("rate_ff", 0.0, 1.0),
         Axis("z_omega", 1.0, 6.0, True))
SPACES = {
	"pid": OUTER + (Axis("att_kp", 0.5, 4.0, True), Axis("att_ki", 0.0, 4.0), Axis("yaw_kp", 0.3, 3.0, True), Axis("rate_gain", 0.5, 2.5, True)),
	"moment": OUTER + (Axis("att_omega", 8.0, 45.0, True), Axis("att_zeta", 0.5, 1.6), Axis("att_ki", 0.05, 1.0), Axis("yaw_omega", 3.0, 25.0, True)),
	"rate": OUTER + (Axis("att_omega", 3.0, 24.0, True), Axis("att_ki", 0.0, 0.4), Axis("yaw_omega", 1.5, 12.0, True), Axis("rate_gain", 0.5, 2.5, True)),
	# CTRL-219: CTRL-88's four knobs over its grid's ranges (docs/ctrl88_mpcof_tuning_prereg.md section 1.1).
	# CTRL-220: and the sideways position integral, twice as wide as above: at the 1 rad/s of these two rows its best lies near 0.3 (private drones).
	"mpcof": (Axis("model_lag_s", 0.05, 0.25), Axis("att_weight", 50.0, 400.0, True), Axis("rate_weight", 0.125, 1.0, True), Axis("observer_gain", 0.02, 0.05, True), Axis(SUM, 0.0, 0.8)),
	# CTRL-220: the old PID with the tilt correction as shipped, its integral alone, on a grid.
	"pidabp": (Axis(SUM, 0.0, 0.8),),
}
GRID = {"pidabp": 17}   # forms with one gain: this many even steps, both ends included
# "moment" and "rate" are the geometric controller's two inner loops, searched as one controller; what each does not use:
FIXED = {"pid": {}, "moment": {"rate_gain": 0.0}, "rate": {"att_zeta": 1.0}}
KIND = {"pid": "pid", "moment": "geometric", "rate": "geometric"}
CONTROLLERS = {"pid": ("pid",), "geometric": ("moment", "rate"), "mpcof": ("mpcof",), "pidabp": ("pidabp",)}


def recipe(form: str, values: dict) -> "FairRecipe | MpcofRecipe":
	if form == "mpcof":
		return MpcofRecipe(**{k: round(v, 5) for k, v in values.items()})
	if form in GRID:
		return replace(FROZEN[form], gains=tuple({**dict(FROZEN[form].gains), **{k: round(v, 5) for k, v in values.items()}}.items()))
	gains = {**FIXED[form], **{k: round(v, 5) for k, v in values.items()}}
	z = gains.pop("z_omega")
	return FairRecipe(kind=KIND[form], gains=tuple(gains.items()), z_omega=z)


def halton(i: int, base: int) -> float:
	f, r = 1.0, 0.0
	while i > 0:
		f /= base
		r += f * (i % base)
		i //= base
	return r


def fill(form: str, n: int) -> list:
	"""n space-filling candidates (Halton, from index 21 on: the first points of the high bases line up)."""
	axes = SPACES[form]
	return [{a.name: a.at(halton(i, PRIMES[j])) for j, a in enumerate(axes)} for i in range(21, 21 + n)]


def grid(form: str) -> list:
	axis, = SPACES[form]
	return [{axis.name: axis.at(i / (GRID[form] - 1))} for i in range(GRID[form])]


def without_sum(cands: list) -> list:
	"""The same candidates [(form, values)] with no sideways integral, each once."""
	out = []
	for form, values in cands:
		c = (form, {**values, SUM: 0.0})
		if c not in out:
			out.append(c)
	return out


def near(form: str, best: dict, n: int, spread: float, rng) -> list:
	"""n candidates around `best`: a normal step of `spread` of each range, kept inside it."""
	axes, out = SPACES[form], []
	for _ in range(n):
		step = rng.normal(0.0, spread, len(axes))
		out.append({a.name: a.at(float(np.clip(a.unit(best[a.name]) + d, 0.0, 1.0))) for a, d in zip(axes, step)})
	return out
