"""Drive a FlightStackBatch against a stepping plant, one batch of episodes in lockstep.

The plant protocol (OUR HomePlantBatch and crazyflow_plant.CrazyflowPlant both satisfy it):
  truth() -> float32[n_worlds * TRUTH_LEN]   our truth layout (controller.rs export_truth)
  step(pwm float32[n_worlds * 4], dist float32[n_worlds * 3])  one physical step; NaN rows = ended worlds
The stack does everything else (sensing, latency, decision, measurement). The loop is the cargo gate's
fly_home (ctrl172_flight_stack_tests.rs), so the home Python gate exercises exactly what cargo pins.

Two measurement-only observations ride the loop (they never feed the stack):
  terminal     each world's truth at the act that ended its episode (crash_classes.py classes crashes from it)
  alt_steady   each world's signed mean altitude error z − z_target over the scorers' tail window
               (steps ≥ ceil(0.8·steps)): the D4 nominal-anchor hover deficit, read per controller. CTRL-178: summed in
               f32 step by step and divided in f64, the arithmetic of both kernels (xp_cpu.rs, xp_episode.rs alt_mean),
               so the home gate compares it exactly
"""
import dataclasses as dc
import math

import numpy as np


@dc.dataclass
class Flight:
	rows: object        # float64 trace rows (keep_rows) or None
	scores: np.ndarray  # (n_worlds, 1 + EPISODE_SCORE_LEN)
	terminal: np.ndarray  # (n_worlds, TRUTH_LEN)
	alt_steady: np.ndarray  # (n_worlds,) m, NaN when the episode ended before the tail window


def fly(stack, plant, keep_rows: bool = False) -> Flight:
	"""Fly the stack's current batch (stack.reset already called, plant armed on it) to the end."""
	steps, n = int(stack.steps), int(stack.num_worlds)
	tail, zt = int(math.ceil(0.8 * steps)), np.float32(stack.target_altitude)
	terminal = np.full((n, int(stack.TRUTH_LEN)), np.nan)
	alt_sum, alt_n = np.zeros(n, dtype=np.float32), np.zeros(n)
	done = np.zeros(n, dtype=bool)
	for t in range(steps + 1):
		x = np.asarray(plant.truth(), dtype=np.float32)
		u = np.asarray(stack.act(x), dtype=np.float32)
		now = np.asarray(stack.done(), dtype=bool)
		xs = x.reshape(n, -1).astype(np.float64)
		ended = now & ~done
		terminal[ended] = xs[ended]
		if t >= tail:
			live = ~now
			alt_sum[live] += x.reshape(n, -1)[live, 9] - zt
			alt_n[live] += 1
		done = now
		if done.all():
			break
		plant.step(u, np.asarray(stack.disturbance_torque_body(), dtype=np.float32))
	if not done.all():
		raise RuntimeError("flight stack: an episode did not end within steps + 1 acts")
	rows = np.asarray(stack.trace_rows(), dtype=np.float64) if keep_rows else None
	scores = np.asarray(stack.episode_scores(), dtype=np.float64).reshape(n, -1)
	return Flight(rows, scores, terminal, np.where(alt_n > 0, alt_sum.astype(np.float64) / np.maximum(alt_n, 1), np.nan))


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
