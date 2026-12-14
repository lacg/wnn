"""RewardRefineConfig: the IDS cost-aware reward-write refinement pass (WNN-15 b, worker ABI 36).

After the supervised write of a genome on its train rows (the K-1 train folds in the K-fold
fitness, the full train partition for test / val scoring), `iterations` rounds of the
ram_core::learn reward-write rule (arm R, A_R-P on RAM cells) over those same rows: per round
`n_pairs` antithetic twin episodes of `rows_per_episode` rows (same rows, different exploration
coins), reward = -cost[true][decision] per row (gamma = 0), one kappa / D8-capped commit. The
Rust side (ids_learn/) owns the loop; this is the typed config only.

`cost` None = the symmetric cost (1 off the diagonal, 0 on it), sized to the cache's classes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class RewardRefineConfig:
	cost: Optional[tuple[float, ...]]  # K x K row-major, row = true class, column = predicted
	iterations: int = 4
	n_pairs: int = 32
	rows_per_episode: int = 256
	eps: float = 0.05
	kappa: int = 2
	w_scale: float = 1.0
	w_max: int = 4
	write_cap: float = 0.01
	seed: int = 0

	def cost_matrix(self, num_classes: int) -> list[float]:
		"""The K x K cost (row-major) the Rust pass takes; the symmetric one when unset."""
		if self.cost is not None:
			return [float(c) for c in self.cost]
		return [0.0 if t == p else 1.0 for t in range(num_classes) for p in range(num_classes)]

	def apply_to(self, cache, num_classes: int) -> None:
		"""Turn the pass on for an IDSCacheWrapper (validated in Rust; ValueError on a bad config)."""
		cache.set_reward_refine(
			self.cost_matrix(num_classes), self.iterations, self.n_pairs, self.rows_per_episode, self.eps,
			self.kappa, self.w_scale, self.w_max, self.write_cap, self.seed,
		)

	def key(self) -> dict:
		"""Canonical description (test-cache key / provenance): unset cost is "symmetric"."""
		return {
			"cost": "symmetric" if self.cost is None else list(self.cost),
			"it": self.iterations, "pairs": self.n_pairs, "rows": self.rows_per_episode, "eps": self.eps,
			"kappa": self.kappa, "ws": self.w_scale, "wmax": self.w_max, "cap": self.write_cap, "seed": self.seed,
		}
