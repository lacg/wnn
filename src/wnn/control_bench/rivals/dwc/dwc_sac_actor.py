"""CTRL-168 B2: the DWC SAC actor (DWC sac.py WNNActor): mean = the DWC's affine output y, log-std from a FLOAT head on the
normalised observation (Linear(obs, 64) tanh Linear(64, act), squashed to [LOG_STD_MIN, LOG_STD_MAX]; dropped at
deployment), CleanRL get_action with action space [0, 1] (scale = bias = 1/2). Deployed action: tanh(y) / 2 + 1/2."""

from __future__ import annotations

import torch

from .dwc_config import DwcConfig
from .dwc_policy import DwcPolicy

LOG_STD_MAX, LOG_STD_MIN = 2.0, -5.0
SCALE = BIAS = 0.5


class DwcSacActor(torch.nn.Module):
	def __init__(self, arch: DwcConfig, obs_dim: int, act_dim: int, logstd_hidden: int):
		super().__init__()
		if arch.squash != "tanh01":
			raise ValueError("DwcSacActor: the SAC DWC deploys tanh01 (CleanRL squash)")
		self.dwc = DwcPolicy(arch, obs_dim, act_dim)
		self.fc1 = torch.nn.Linear(obs_dim, logstd_hidden)
		self.fc_logstd = torch.nn.Linear(logstd_hidden, act_dim)

	def forward(self, x):
		z = self.dwc.norm(x)
		log_std = torch.tanh(self.fc_logstd(torch.tanh(self.fc1(z))))
		log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
		return self.dwc(x), log_std

	def get_action(self, x):
		mean, log_std = self(x)
		normal = torch.distributions.Normal(mean, log_std.exp())
		x_t = normal.rsample()
		y_t = torch.tanh(x_t)
		log_prob = (normal.log_prob(x_t) - torch.log(SCALE * (1 - y_t.pow(2)) + 1e-6)).sum(1, keepdim=True)
		return y_t * SCALE + BIAS, log_prob, torch.tanh(mean) * SCALE + BIAS
