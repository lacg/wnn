"""CTRL-175: score.py --backend metal | cpu: every unit still to fly of one (cell, controller, task) in one go through
FastFlight, as the records the per-step loop writes (+ `backend`). Metal carries the WNN, MLP and SF-PPO rows; the classical
rivals have no kernel and fly the Rust CPU twin (backend "cpu", rayon over episodes); Crazyflow's own Mellinger
(crazyflow_mellinger, 280 units) stays on the per-step Python loop.

HOME GATE (cells on OUR plant): before a home cell is recorded, the first GATE_EPS episodes of its first unit also fly the
per-step loop, whose trace must pass G-H1b, and every field of the fast record must equal the loop's. Metal == CPU twin bit
for bit is pinned in cargo (ctrl175_twin_tests / ctrl175_head_tests); the foreign plant's port gap is
docs/ctrl175_crossflow_gpu.md.
"""
import numpy as np

from wnn.control_bench.crossflow.fast_flight import PLANTS, FastFlight
from wnn.control_bench.crossflow.published_shelf import PublishedShelf

GATE_EPS = 4
# The per-episode fields the gate compares exactly. alt_steady: the loop averages in f64, the kernel in f32.
GATE_FIELDS = ("episode_scores", "terminal", "crash", "foreign_tw", "fail_episodes", "lit_episodes")
ALT_RTOL, ALT_ATOL_M = 1e-5, 1e-5


class FastCell:
	"""One scorer process's fast path: its evaluators and the runs it has loaded."""

	def __init__(self, backend: str, rivals: tuple):
		self.backend, self.rivals = backend, rivals
		self.flights, self.published = {}, PublishedShelf()

	def flies(self, plant_kind: str) -> bool:
		return plant_kind in PLANTS

	def fly(self, controller: str, plant_kind: str, calls: list, rotor_drag) -> list:
		"""The flown fields of every call (one TEST unit each), call order."""
		b = "cpu" if controller in self.rivals else self.backend
		if b not in self.flights:
			self.flights[b] = FastFlight(b)
		return self.flights[b].fly(calls, plant_kind, rotor_drag)


def gate_diffs(fast: dict, loop: dict) -> list:
	"""The fields in which the fast record's first episodes differ from the per-step loop's record of them ([] = pass)."""
	n = len(loop["episode_scores"])
	bad = [k for k in GATE_FIELDS if not same(fast[k][:n], loop[k])]
	if not same(fast["track_sinks"][:len(loop["track_sinks"])], loop["track_sinks"]):
		bad.append("track_sinks")
	close = np.allclose(fast["alt_steady"][:n], loop["alt_steady"], rtol=ALT_RTOL, atol=ALT_ATOL_M, equal_nan=True)
	return bad + ([] if close else ["alt_steady"])


def same(a: list, b: list) -> bool:
	"""Exactly equal, NaN == NaN (an episode with no hold window scores NaN)."""
	x, y = np.asarray(a), np.asarray(b)
	return np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
