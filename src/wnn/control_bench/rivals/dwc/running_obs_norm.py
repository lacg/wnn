"""CTRL-168: the DWC observation normaliser (DWC sac.py ObsNorm): running mean / population variance (Chan et al. parallel
update, count initialised at 1e-8), z = clamp((x - mean) / sqrt(var + 1e-8), -clip, clip)."""

from __future__ import annotations

import torch


class RunningObsNorm(torch.nn.Module):
	def __init__(self, dim: int, clip: float):
		super().__init__()
		self.clip = float(clip)
		self.register_buffer("mean", torch.zeros(int(dim)))
		self.register_buffer("var", torch.ones(int(dim)))
		self.register_buffer("count", torch.tensor(1e-8))

	@torch.no_grad()
	def update(self, x: torch.Tensor) -> None:
		b = x.to(self.mean.device, torch.float32)
		bm, bv = b.mean(0), b.var(0, unbiased=False)
		bc = torch.tensor(float(b.shape[0]), device=self.mean.device)
		delta = bm - self.mean
		tot = self.count + bc
		m2 = self.var * self.count + bv * bc + delta.pow(2) * self.count * bc / tot
		self.mean.copy_(self.mean + delta * bc / tot)
		self.var.copy_(m2 / tot)
		self.count.copy_(tot)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)
