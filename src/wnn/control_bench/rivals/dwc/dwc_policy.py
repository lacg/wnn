"""CTRL-168: the trainable DWC (DWC wnn_models.WNN with the paper's ObsNorm in front): raw feature vector -> running
normaliser -> Gaussian thermometer -> LUT layers -> popcount head -> y (the affine output, before the squash).
`payload()` freezes it into the deployable lookup tables (DwcPayload)."""

from __future__ import annotations

import numpy as np
import torch

from .dwc_config import DwcConfig
from .dwc_payload import DwcPayload
from .gaussian_thermometer import GaussianThermometer
from .lut_layer import LutLayer
from .popcount_head import PopcountHead
from .robust_obs_norm import RobustObsNorm
from .running_obs_norm import RunningObsNorm


class DwcPolicy(torch.nn.Module):
	def __init__(self, cfg: DwcConfig, in_dim: int, out_dim: int):
		super().__init__()
		torch.manual_seed(int(cfg.seed))
		self.cfg, self.in_dim, self.out_dim = cfg, int(in_dim), int(out_dim)
		self.norm = (RobustObsNorm if cfg.norm == "robust" else RunningObsNorm)(in_dim, cfg.clip)
		self.thermo = GaussianThermometer(cfg.bits, cfg.clip)
		widths = (in_dim * cfg.bits,) + cfg.sizes
		self.layers = torch.nn.ModuleList(LutLayer(widths[i], widths[i + 1], cfg.n, cfg.tau, i in cfg.fixed_layers) for i in range(len(cfg.sizes)))
		self.head = PopcountHead(cfg.sizes[-1], out_dim, cfg.init_log_alpha, cfg.beta_init)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		h = self.thermo(self.norm(x))
		for layer in self.layers:
			h = layer(h)
		return self.head(h)

	def squash(self, y: torch.Tensor) -> torch.Tensor:
		if self.cfg.squash == "tanh01":
			return torch.tanh(y) * 0.5 + 0.5
		return torch.clamp(y, 0.0, 1.0)

	def act(self, x: torch.Tensor) -> torch.Tensor:
		"""The deterministic deployed action in [0, 1] (squash of y)."""
		return self.squash(self(x))

	@torch.no_grad()
	def action_table(self) -> torch.Tensor:
		"""[out_dim, g + 1]: the deployed action for every popcount 0..g, computed on the CPU by the training forward's own
		ops — deployment is then a table read (no libm tanh / exp on the target: bit-exact on any CPU or GPU)."""
		h = self.head
		pop = torch.arange(h.group + 1, dtype=torch.float32).view(1, -1)
		x = torch.clamp(pop / float(h.group), 1e-6, 1 - 1e-6)
		y = torch.exp(h.log_alpha.detach().cpu()).view(-1, 1) * (x - 0.5) + h.beta.detach().cpu().view(-1, 1)
		return self.squash(y)

	def payload(self, obs: str, meta: dict | None = None) -> DwcPayload:
		cpu = lambda t: t.detach().float().cpu().numpy()
		return DwcPayload(in_dim=self.in_dim, out_dim=self.out_dim, bits=self.cfg.bits, n=self.cfg.n, sizes=self.cfg.sizes,
		                  obs_mean=cpu(self.norm.mean), obs_var=cpu(self.norm.var), clip=self.cfg.clip,
		                  thresholds=cpu(self.thermo.thresholds),
		                  wiring=[l.wiring().cpu().numpy().astype(np.int32) for l in self.layers],
		                  tables=[l.truth_tables().cpu().numpy().view(np.uint64) for l in self.layers],
		                  action_table=cpu(self.action_table()), squash=self.cfg.squash,
		                  obs=obs, meta=dict(meta or {}))
