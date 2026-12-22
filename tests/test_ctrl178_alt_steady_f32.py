"""CTRL-178: the per-step loop's alt_steady is the kernels' arithmetic (f32 running sum, f64 division), and the gate is exact.

  PYTHONPATH=src python -m pytest tests/test_ctrl178_alt_steady_f32.py      (no simulator, no wheel)
"""
import numpy as np

from wnn.control_bench.crossflow.fast_cell import GATE_FIELDS, gate_diffs
from wnn.control_bench.crossflow.home_loop import fly

STEPS, TARGET, TRUTH = 60000, 1.1, 20


class FakeStack:
	"""Two worlds: one flies to the end, one ends inside the tail window."""
	steps, num_worlds, TRUTH_LEN, target_altitude = STEPS, 2, TRUTH, float(np.float32(TARGET))

	def __init__(self):
		self.t = -1

	def act(self, x):
		self.t += 1
		return np.zeros(8, dtype=np.float32)

	def done(self):
		return [self.t >= STEPS, self.t >= STEPS - 100]

	def disturbance_torque_body(self):
		return np.zeros(6, dtype=np.float32)

	def episode_scores(self):
		return np.zeros(2)


class FakePlant:
	def __init__(self):
		self.z = np.random.default_rng(178).normal(1.05, 0.03, (STEPS + 1, 2)).astype(np.float32)
		self.t = 0

	def truth(self):
		x = np.zeros((2, TRUTH), dtype=np.float32)
		x[:, 9] = self.z[self.t]
		return x.ravel()

	def step(self, u, dist):
		self.t += 1


def test_alt_steady_is_the_kernels_f32_sum():
	plant = FakePlant()
	got = fly(FakeStack(), plant).alt_steady
	tail, target = int(np.ceil(np.float32(STEPS) * np.float32(0.8))), np.float32(TARGET)
	for w, end in enumerate((STEPS, STEPS - 100)):
		s = np.float32(0)
		for z in plant.z[tail:end, w]:
			s = np.float32(s + np.float32(z - target))
		assert got[w] == float(s) / (end - tail)
		assert got[w] != np.mean(plant.z[tail:end, w].astype(np.float64) - float(target))   # the old f64 sum differs here


def test_the_gate_sees_the_smallest_move_of_alt_steady():
	rec = {k: [0.25] * 4 for k in GATE_FIELDS} | {"track_sinks": []}
	assert gate_diffs(rec, rec) == []
	assert gate_diffs({**rec, "alt_steady": [0.25, 0.25, 0.25, np.nextafter(0.25, 1)]}, rec) == ["alt_steady"]


def test_the_python_tail_window_is_the_kernels():
	steps = np.arange(1, 100_001)
	assert np.array_equal(np.ceil(0.8 * steps), np.ceil((steps.astype(np.float32) * np.float32(0.8)).astype(np.float64)))
