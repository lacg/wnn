"""CTRL-168 B2: a uniform replay ring of RAW observations (normalised at sample time, as DWC sac.py does)."""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
	def __init__(self, size: int, obs_dim: int, act_dim: int, seed: int):
		self.size, self.pos, self.full = int(size), 0, False
		self.rng = np.random.default_rng(int(seed))
		f = lambda *s: np.zeros((self.size,) + s, dtype=np.float32)
		self.obs, self.next_obs, self.act = f(obs_dim), f(obs_dim), f(act_dim)
		self.tf, self.next_tf, self.rew, self.done = f(), f(), f(), f()

	def __len__(self) -> int:
		return self.size if self.full else self.pos

	def add(self, obs, tf, act, rew, next_obs, next_tf, done) -> None:
		for i in range(obs.shape[0]):
			p = self.pos
			self.obs[p], self.tf[p], self.act[p], self.rew[p] = obs[i], tf[i], act[i], rew[i]
			self.next_obs[p], self.next_tf[p], self.done[p] = next_obs[i], next_tf[i], done[i]
			self.pos = (p + 1) % self.size
			self.full = self.full or self.pos == 0

	def sample(self, n: int) -> dict:
		idx = self.rng.integers(0, len(self), int(n))
		return dict(obs=self.obs[idx], tf=self.tf[idx], act=self.act[idx], rew=self.rew[idx], next_obs=self.next_obs[idx],
		            next_tf=self.next_tf[idx], done=self.done[idx])
