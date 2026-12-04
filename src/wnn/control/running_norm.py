"""CTRL-110 Step 2: a running mean / variance (Chan et al. parallel Welford, float64) — the PPO observation
normaliser and the value-target normaliser.

The observation map is z = (x - mean) * scale with scale = 1 / max(std, STD_FLOOR): the SAME expression the Rust
head's input standardisation computes (mlp_head.rs: z_i = (x_i - shift_i) * scale_i), so an exported actor carries
shift = mean and scale = this scale verbatim and flies exactly what it was trained on.
"""

from __future__ import annotations

import numpy as np

STD_FLOOR = 1e-2   # a near-constant input is not blown up (and its weight stays readable)


class RunningNorm:
	def __init__(self, dim: int):
		self.n = 0
		self.mean = np.zeros(int(dim), dtype=np.float64)
		self.m2 = np.zeros(int(dim), dtype=np.float64)

	def update(self, x: np.ndarray) -> None:
		"""Fold a batch [k, dim] (or [k]) into the statistics."""
		x = np.asarray(x, dtype=np.float64).reshape(-1, self.mean.size)
		k = x.shape[0]
		if k == 0:
			return
		bm = x.mean(axis=0)
		bm2 = ((x - bm) ** 2).sum(axis=0)
		tot = self.n + k
		d = bm - self.mean
		self.mean = self.mean + d * (k / tot)
		self.m2 = self.m2 + bm2 + d * d * (self.n * k / tot)
		self.n = tot

	def std(self) -> np.ndarray:
		return np.sqrt(self.m2 / max(self.n, 1))

	def scale(self) -> np.ndarray:
		return 1.0 / np.maximum(self.std(), STD_FLOOR)

	def shift_scale_f32(self) -> tuple:
		"""(shift, scale) as the Rust head stores them."""
		return self.mean.astype(np.float32), self.scale().astype(np.float32)

	def normalize(self, x: np.ndarray) -> np.ndarray:
		"""z = (x - shift) * scale, in float32 with the f32 constants (the Rust head's arithmetic order)."""
		shift, scale = self.shift_scale_f32()
		return (np.asarray(x, dtype=np.float32) - shift) * scale

	def state(self) -> dict:
		return dict(n=self.n, mean=self.mean.copy(), m2=self.m2.copy())
