"""CTRL-168 B2: the SAC critic (CleanRL SoftQNetwork, float, as the DWC paper keeps it): Linear(obs + 1 + act, 256) ReLU
Linear(256, 256) ReLU Linear(256, 1). The +1 input is t / T (the time-aware critic of our RL env, controller/ppo_env.rs,
which treats the time limit as terminal — the SF-PPO rival's convention)."""

from __future__ import annotations

import torch


class SoftQNetwork(torch.nn.Module):
	def __init__(self, obs_dim: int, act_dim: int, hidden: int):
		super().__init__()
		self.net = torch.nn.Sequential(torch.nn.Linear(obs_dim + 1 + act_dim, hidden), torch.nn.ReLU(),
		                               torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))

	def forward(self, z, t_frac, a):
		return self.net(torch.cat([z, t_frac.unsqueeze(-1), a], dim=1))
