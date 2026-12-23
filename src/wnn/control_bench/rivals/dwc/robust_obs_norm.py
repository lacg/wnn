"""CTRL-181 (Luiz 23/12/2026): the MLP rival's robust input scaling (wnn/control/mlp_fitter.robust_norm: median and
IQR / 1.349 over the aggregated records) in the DWC's normaliser slot, so both imitation rivals get the same treatment of
the crash states that inflate a mean / variance. Deployment is unchanged: (mean, var) carry the median and the squared
robust width. An input that never varied is unread (scale 0 in the MLP), here a mean and
width so large that z = -1 whatever the input: constant bits. (z = x / width would leak the sign: one threshold is at 0.)"""

from __future__ import annotations

import numpy as np
import torch

from wnn.control.mlp_fitter import robust_norm

from .running_obs_norm import RunningObsNorm

UNREAD_MEAN, UNREAD_VAR = 1e15, 1e30


class RobustObsNorm(RunningObsNorm):
	def __init__(self, dim: int, clip: float):
		super().__init__(dim, clip)
		self.register_buffer("scale", torch.zeros(int(dim)))
		self.mean.fill_(UNREAD_MEAN)
		self.var.fill_(UNREAD_VAR)

	def update(self, x: torch.Tensor) -> None:
		raise NotImplementedError("RobustObsNorm needs every record (refit); a running update has no median")

	@torch.no_grad()
	def refit(self, records: np.ndarray) -> None:
		cpu = lambda t: t.detach().cpu().numpy()
		shift, scale = robust_norm(records, cpu(self.mean), cpu(self.scale))
		s = scale.astype(np.float64)
		var = np.divide(1.0, s * s, out=np.full_like(s, UNREAD_VAR), where=s != 0)
		mean = np.where(s != 0, shift, UNREAD_MEAN).astype(np.float32)
		for buf, v in ((self.mean, mean), (self.scale, scale), (self.var, var.astype(np.float32))):
			buf.copy_(torch.from_numpy(v).to(buf.device))
