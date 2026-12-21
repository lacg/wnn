"""Drive a FlightStackBatch against a stepping plant, one batch of episodes in lockstep.

The plant protocol (OUR HomePlantBatch and crazyflow_plant.CrazyflowPlant both satisfy it):
  truth() -> float32[n_worlds * TRUTH_LEN]   our truth layout (controller.rs export_truth)
  step(pwm float32[n_worlds * 4], dist float32[n_worlds * 3])  one physical step; NaN rows = ended worlds
The stack does everything else (sensing, latency, decision, measurement). The loop is the cargo gate's
fly_home (ctrl172_flight_stack_tests.rs), so the home Python gate exercises exactly what cargo pins.
"""
import numpy as np


def fly(stack, plant, keep_rows: bool = False):
	"""Fly the stack's current batch (stack.reset already called, plant armed on it) to the end.
	Returns (trace rows float64[...] or None, episode scores float64[n_worlds, 1 + EPISODE_SCORE_LEN])."""
	steps = int(stack.steps)
	for _ in range(steps + 1):
		u = np.asarray(stack.act(plant.truth()), dtype=np.float32)
		if all(stack.done()):
			break
		plant.step(u, np.asarray(stack.disturbance_torque_body(), dtype=np.float32))
	if not all(stack.done()):
		raise RuntimeError("flight stack: an episode did not end within steps + 1 acts")
	rows = np.asarray(stack.trace_rows(), dtype=np.float64) if keep_rows else None
	scores = np.asarray(stack.episode_scores(), dtype=np.float64).reshape(int(stack.num_worlds), -1)
	return rows, scores


class HomePlant:
	"""OUR plant (HomePlantBatch) under the plant protocol: it draws its own disturbances, so `dist` is unused."""
	def __init__(self, stack):
		self.p = stack.home_plant()

	def truth(self):
		return self.p.truth()

	def step(self, pwm, dist):
		del dist   # OUR plant draws the same gust itself (the cargo gate asserts the two are bit-identical)
		self.p.step(pwm)


def batches(n: int, width: int):
	"""Episode index batches of at most `width` (lockstep worlds)."""
	return [list(range(i, min(i + width, n))) for i in range(0, n, width)]
