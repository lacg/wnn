"""CTRL-168: the DWC output head (torch_dwn GroupSum(k, tau=1) + DWC wnn_models.RegressionBucketLayer): the last layer's
bits split into out_dim CONTIGUOUS groups of g = L / out_dim, popcount per group, x = clamp(pop / g, 1e-6, 1 - 1e-6) (the
paper runs keep this legacy clamp), y = exp(log_alpha) * (x - 1/2) + beta, learnable per output. Deployment: one popcount
and one affine (or a 2^log2(g+1)-entry table) per action."""

from __future__ import annotations

import torch

EPS = 1e-6


class PopcountHead(torch.nn.Module):
	def __init__(self, in_size: int, out_dim: int, init_log_alpha: float, beta_init: float):
		super().__init__()
		if in_size % out_dim:
			raise ValueError(f"PopcountHead: {in_size} LUTs do not split into {out_dim} groups (upstream pads; we refuse)")
		self.out_dim, self.group = int(out_dim), in_size // out_dim
		self.log_alpha = torch.nn.Parameter(torch.full((out_dim,), float(init_log_alpha)))
		self.beta = torch.nn.Parameter(torch.full((out_dim,), float(beta_init)))

	def forward(self, bits: torch.Tensor) -> torch.Tensor:
		pop = bits.view(bits.shape[0], self.out_dim, self.group).sum(-1)
		x = torch.clamp(pop / float(self.group), EPS, 1 - EPS)
		return torch.exp(self.log_alpha) * (x - 0.5) + self.beta
