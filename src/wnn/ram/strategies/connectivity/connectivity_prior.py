"""
ConnectivityPrior — per-bit draw weights for every fresh input connection
(flow param `ids_connectivity_prior`, worker ABI 35, Plane IDS-97).

Domain-blind: a weight per ENCODED input bit + its provenance. The IDS weights
(train-only RF importance) come from wnn/ids/connectivity_prior_fit.py.

The sampler is Rust (ram_core connection_prior.rs): Rust draws from it inside every
GA child / TS neighbour; Python reaches the SAME sampler through the
`ram_accelerator.ConnectionPrior` handle for the genomes it builds or edits itself
(grid genomes, GA initial population + immigrants, the Python mutate fallbacks).
Off (`None` on the configs) never reaches this class: the default path makes the
original uniform draws and is bit-identical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

TOP_BITS_LOGGED = 10


@dataclass(frozen=True)
class ConnectivityPrior:
	mode: str
	weights: tuple[float, ...]
	seed: int
	n_train_rows: int
	source: str

	def __post_init__(self) -> None:
		if not self.weights or min(self.weights) < 0.0 or sum(self.weights) <= 0.0:
			raise ValueError("connectivity prior: weights must be non-negative with a positive sum")

	@property
	def total_input_bits(self) -> int:
		return len(self.weights)

	@cached_property
	def handle(self):
		"""The Rust sampler (built once; passed by reference to every search call)."""
		from wnn.accel import require_accel
		return require_accel().ConnectionPrior(list(self.weights))

	def rust_args(self) -> dict:
		"""The keyword args every IDSCacheWrapper search call takes."""
		return {"connection_prior": self.handle}

	def generate(self, bits_per_neuron: list[int], seed: int) -> list[int]:
		"""A genome's connections (distinct bits per neuron); deterministic in `seed`."""
		return list(self.handle.generate(list(bits_per_neuron), int(seed)))

	def draw_one(self, neuron: list[int], seed: int) -> int:
		"""One more bit for a neuron that already holds `neuron`."""
		return int(self.handle.draw_one(list(neuron), int(seed)))

	def entropy_bits(self) -> float:
		total = sum(self.weights)
		return -sum((w / total) * math.log2(w / total) for w in self.weights if w > 0.0)

	def top_bits(self, k: int = TOP_BITS_LOGGED) -> list[tuple[int, float]]:
		total = sum(self.weights)
		ranked = sorted(range(len(self.weights)), key=lambda i: -self.weights[i])[:k]
		return [(i, self.weights[i] / total) for i in ranked]

	def provenance(self) -> str:
		"""The [PRIOR] log line: mode, scope, fit, entropy, top-10 bits by probability."""
		h = self.entropy_bits()
		top = ", ".join(f"b{i}={p:.4f}" for i, p in self.top_bits())
		return (f"  [PRIOR] ids_connectivity_prior={self.mode} scope=train (RF fit on {self.n_train_rows:,} TRAIN rows, "
		        f"seed {self.seed}; ONE prior for all K folds: genomes are shared across folds, so fold k's held-out "
		        f"labels were seen by the RF) source={self.source} | {self.total_input_bits} bits, entropy {h:.2f} bits "
		        f"(uniform {math.log2(self.total_input_bits):.2f}; effective {2 ** h:.0f} bits) | top-{TOP_BITS_LOGGED}: {top}")
