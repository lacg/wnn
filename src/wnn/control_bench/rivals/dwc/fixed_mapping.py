"""CTRL-181: a random interconnect kept fixed during training — the DWC paper's rule for its 16,384-LUT model, whose
learnable second interconnect would need 16,384^2 x k = 1.6B weights (Kresse & Lampert 2026 Sec. 5.1). Uniform random input
per slot; the gradient reaches the input by plain indexing (no softmax relaxation: there is no weight to relax)."""

from __future__ import annotations

import torch


class FixedMapping(torch.nn.Module):
	def __init__(self, in_size: int, out_size: int):
		super().__init__()
		self.register_buffer("idx", torch.randint(int(in_size), (int(out_size),)))

	def forward(self, x):
		return x[:, self.idx]

	def indices(self) -> torch.Tensor:
		return self.idx
