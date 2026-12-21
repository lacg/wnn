"""CTRL-168: the DWC input encoder (DWC thermometer.py ThermometerGaussian, as sac.py fits it): B thresholds (B odd) at the
standard-normal quantiles k/B (k = 1..B-1) plus one at 0 (p = 0.5), scaled so the largest equals the normaliser's clip
bound (10), identical for every input dimension. Bit (d, b) = [z_d > t_b]; bits are flattened feature-major
(index d * B + b), exactly as upstream encode() flattens (..., D, B)."""

from __future__ import annotations

import torch


class GaussianThermometer(torch.nn.Module):
	def __init__(self, bits: int, clip: float):
		super().__init__()
		if bits % 2 != 1:
			raise ValueError(f"GaussianThermometer: bits must be odd (upstream assert), got {bits}")
		self.bits = int(bits)
		self.register_buffer("thresholds", self.compute(bits, clip))

	@staticmethod
	def compute(bits: int, clip: float) -> torch.Tensor:
		probs = torch.linspace(1, bits - 1, bits - 1, dtype=torch.float32) / bits
		probs, _ = torch.sort(torch.cat([torch.tensor([0.5], dtype=torch.float32), probs]))
		thr = torch.distributions.Normal(0.0, 1.0).icdf(probs)
		return (float(clip) / torch.max(thr)) * thr

	def forward(self, z: torch.Tensor) -> torch.Tensor:
		"""z [B, D] (normalised) -> bits [B, D * bits] float {0, 1}."""
		return (z.unsqueeze(-1) > self.thresholds).float().flatten(-2)
