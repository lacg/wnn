"""CTRL-168: one layer of k-input, 1-bit LUTs (torch_dwn lut_layer.LUTLayer, learnable mapping, STE on): learnable wiring
-> EFD lookup (efd_function.py) -> straight-through binarisation. LUT entries init U(-1, 1), clamped to [-1, 1] before
each training forward (upstream clamp_luts); EFD alpha = 0.5 * 0.75^(n-1), beta = 0.25 / 0.75 (upstream defaults)."""

from __future__ import annotations

import torch

from .binary_ste import BinarySte
from .efd_function import EfdFunction, efd_kernel
from .fixed_mapping import FixedMapping
from .learnable_mapping import LearnableMapping


class LutLayer(torch.nn.Module):
	def __init__(self, in_size: int, out_size: int, n: int, tau: float, fixed: bool = False):
		super().__init__()
		self.in_size, self.out_size, self.n = int(in_size), int(out_size), int(n)
		self.mapping = FixedMapping(in_size, out_size * n) if fixed else LearnableMapping(in_size, out_size * n, tau)
		self.luts = torch.nn.Parameter(torch.rand(out_size, 1 << n, dtype=torch.float32) * 2 - 1)
		self.alpha = 0.5 * 0.75 ** (n - 1)
		self.beta = 0.25 / 0.75
		self.register_buffer("kernel", efd_kernel(n, self.alpha, self.beta), persistent=False)
		self.register_buffer("slots", torch.arange(out_size * n, dtype=torch.int32).view(out_size, n), persistent=False)

	def forward(self, x):
		if self.training:
			with torch.no_grad():
				self.luts.clamp_(-1.0, 1.0)
		mapped = self.mapping(x)
		return BinarySte.apply(EfdFunction.apply(mapped, self.slots, self.luts, self.kernel))

	def wiring(self) -> torch.Tensor:
		"""Deployed input index per (LUT, slot) [out_size, n] (int64)."""
		return self.mapping.indices().view(self.out_size, self.n)

	def truth_tables(self) -> torch.Tensor:
		"""Deployed truth table per LUT as a bit mask over the 2^n addresses [out_size] (int64; n <= 6)."""
		bits = (self.luts.detach() > 0).long()
		return (bits << torch.arange(1 << self.n, device=bits.device).view(1, -1)).sum(-1)
