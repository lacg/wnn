"""One fair rival's gains (CTRL-204, docs/ctrl204_fair_pid_prereg.md): what the scorer call gets on top of the PID row's own call.
The controllers are Rust (controller/fair_rival.rs); here only their numbers."""
from dataclasses import dataclass

KINDS = ("pid", "geometric", "firmware")


@dataclass(frozen=True)
class FairRecipe:
	"""kind: a KINDS name; gains: FairRival's keyword numbers; z_omega: the altitude loop (rad/s; the shared altitude integral follows it).
	tilt_correction: the predicted tilt-sensor error is taken out, as R3-B's input and MPCOF's row have it."""
	kind: str
	gains: tuple          # ((name, value), ..)
	z_omega: float = 2.0
	tilt_correction: bool = True
	drag: bool = True
	outer_every: int = 10

	def rival(self):
		from wnn.control._accel import require_accel
		R = require_accel().FairRival
		if self.kind == "firmware":
			return R.firmware()
		make = R.pid if self.kind == "pid" else R.geometric
		return make(**dict(self.gains), drag=self.drag, outer_every=self.outer_every)

	def scorer_kwargs(self) -> dict:
		return {"fair_rival": self.rival(), "probe_bias_comp": self.tilt_correction, "alt_pd_omega": self.z_omega}
