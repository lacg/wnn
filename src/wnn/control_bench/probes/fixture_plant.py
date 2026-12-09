"""Per-episode plant of a track fixture (cell, T): motor wear, mass, collective fraction -> T/W and anchor surplus.

Reads the unit files of the row-B fixture dir (track.rowb_fixture_dir: <track data>/fixtures/<cell>_fig8_T<T>), one
file per unit, cached per instance. Used by crash_onset_report.py.
"""
import os

import numpy as np

M_NOM, K_THRUST, G = 0.0393, 0.2, 9.81


class FixturePlant:
	"""The fixture's per-episode plant, unit files loaded once."""

	def __init__(self, fixture_dir: str):
		self.fixture_dir = fixture_dir
		self._units: dict[int, dict] = {}

	def _unit(self, u: int) -> dict:
		if u not in self._units:
			self._units[u] = self._read(u)
		return self._units[u]

	def _read(self, u: int) -> dict:
		d = {}
		for line in open(os.path.join(self.fixture_dir, f"unit_{u}.txt")):
			p = line.split()
			try:
				d[p[0]] = np.array(p[1:], float)
			except ValueError:
				pass
		return d

	def episode(self, u: int, ep: int) -> dict:
		"""T/W, mean / min wear, mass, collective fraction and anchor surplus of episode ep on unit u."""
		d = self._unit(u)
		w = d["dist_motor_asym"]
		m, c = d["s1_mass"][ep], d["s1_collective_frac"][ep]
		return dict(tw=4 * K_THRUST * w.mean() / (m * G), wear=w.mean(), wmin=w.min(), mass=m, c=c,
		            surplus=w.mean() * (M_NOM / m) * (1 + c) ** 2 - 1)
