"""CTRL-175: whole TEST units of a CTRL-172 cell flown inside Rust or Metal (ram_controller.CrossFlight), no Python and no
JAX per physics step. The scorer calls, their stacks, the draws and the reductions are fly_unit's; the plant is the port of
Crazyflow's cf21B_500 (cf_plant.rs / crazyflow.metal) or OUR plant, bit-identical between the two backends.

  metal   the WNN and its MLP / SF-PPO / DWC heads; many units per dispatch
  cpu     the same episodes on the CPU, rayon over episodes; also the classical rivals (no kernel)
"""
import numpy as np

from wnn.control_bench.crossflow import crash_classes as CC
from wnn.control_bench.crossflow.crazyflow_plant import foreign_tw
from wnn.control_bench.crossflow.h2 import h2_factors
from wnn.control_bench.crossflow.smoke import plant_constants

# The plant kinds CrossFlight flies; crazyflow_mellinger (280 units) stays on the Python loop.
PLANTS = ("home", "home_h2", "crazyflow", "crazyflow_rate", "crazyflow_rate_shipped")
# Episodes per Metal command buffer: a whole 35-unit cell. The dispatch time is the episode length, not the count (200 and
# 800 episodes both take 2.6 s), so splitting a cell only repeats it; the longest task (T15) runs about 16 s in one buffer.
CHUNK = 3500


class FastFlight:
	"""One CrossFlight evaluator (its compiled Metal pipelines are reused across calls)."""

	def __init__(self, backend: str, chunk: int = CHUNK):
		import ram_controller as rc
		self.backend, self.chunk, self.flight = backend, chunk, rc.CrossFlight(backend)

	def fly(self, calls: list, plant_kind: str, rotor_drag) -> list:
		"""fly_unit's record fields for every call (one unit each). rotor_drag(call) -> 1/s, read for home_h2 only."""
		stacks = [call.stacks()[0] for call in calls]
		consts = [plant_constants(call) for call in calls]
		flown = self.flight.fly(stacks, plant_kind, [(c[3], c[4]) for c in consts], rescale_of(plant_kind, consts, calls, rotor_drag),
		                        self.chunk)
		return [{**fields(s, c[3], f), "backend": self.backend} for s, c, f in zip(stacks, consts, flown)]


def rescale_of(plant_kind: str, consts: list, calls: list, rotor_drag):
	"""CrossFlight's 9 H2 factors (home_h2) or None. One set per dispatch: the units of a cell share the airframe."""
	if plant_kind != "home_h2":
		return None
	sets = {h2_factors(c[4], rotor_drag(call)) for c, call in zip(consts, calls)}
	if len(sets) != 1:
		raise SystemExit("ctrl175: the units of one H2 batch disagree on the nominal lag or rotor drag")
	f = sets.pop()
	return [f.mass, *f.inertia, f.thrust, f.k_drag, f.lag_up, f.lag_down, f.rotor_drag]


def fields(stack, nominal_mass: float, f: dict) -> dict:
	"""CrossFlight's flat lists -> the fields fly_unit records (same shapes, same order)."""
	n, lit_n = int(stack.num_episodes), int(stack.LIT_FLOATS)
	rows = lambda key, width: np.asarray(f[key], dtype=np.float64).reshape(-1, width)
	scores = rows("episode_scores", 1 + int(stack.EPISODE_SCORE_LEN))
	terminal, fail, lit = rows("terminal", int(stack.TRUTH_LEN)), rows("fail_episodes", 2), rows("lit_episodes", lit_n)
	total = lambda a: [float(sum(col)) for col in a.T]   # episode order, as the stack folds its worlds
	return {"episode_scores": scores.tolist(), "track_sinks": list(f["track_sinks"]), "fail_flat": total(fail), "lit_flat": total(lit),
	        "foreign_tw": foreign_tw(f["episode_plant"], nominal_mass).tolist(),
	        "crash": CC.classify(scores, terminal, float(stack.target_altitude), int(stack.steps)),
	        "alt_steady": list(f["alt_steady"]), "terminal": terminal.tolist(), "fail_episodes": fail.tolist(),
	        "lit_episodes": lit.tolist()} if n == len(scores) else die_short(n, len(scores))


def die_short(n: int, got: int):
	raise SystemExit(f"ctrl175: {got} of {n} episodes came back")
