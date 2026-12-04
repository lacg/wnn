"""CTRL-110 Step 2: SimpleFlight's asymmetric actor-critic (Chen et al. 2025 §IV-B) in torch.

Actor: the Rust head's network (mlp_torch.build_head_mlp: 3 x 256, Linear -> ELU -> LayerNorm, linear output with
zero weights and bias = the decode neutral, so the untrained policy's MEAN is the hold policy) — its mean IS the
deployable head, exported to an MlpPayload in the Rust order. Gaussian with a state-independent log-std per bank
(the paper says "a Gaussian distribution"; the parameterisation is ours). The env clamps each sampled bank to
[0, 1], as the deterministic head's output is clamped.
Critic: the same network shape on [actor input, t / T] (the time vector, k = 1 — Factor 2), one output.
"""

from __future__ import annotations

import numpy as np


class SfActorCritic:
	def __init__(self, torch, in_dim: int, out_dim: int, hidden, kind: str, neutral: float, log_std_init: float):
		from .mlp_torch import build_head_mlp
		self.torch = torch
		self.in_dim, self.out_dim, self.hidden, self.kind = int(in_dim), int(out_dim), tuple(hidden), str(kind)
		self.actor = build_head_mlp(torch, in_dim, hidden, out_dim, kind, neutral)
		self.critic = build_head_mlp(torch, in_dim + 1, hidden, 1, kind, 0.0)
		self.log_std = torch.nn.Parameter(torch.full((int(out_dim),), float(log_std_init)))

	def parameters(self):
		return list(self.actor.parameters()) + list(self.critic.parameters()) + [self.log_std]

	def to(self, device):
		self.actor.to(device)
		self.critic.to(device)
		with self.torch.no_grad():
			moved = self.log_std.detach().to(device)
		self.log_std.data = moved
		return self

	def dist(self, z):
		mean = self.actor(z)
		return self.torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

	def value(self, z, t_frac):
		return self.critic(self.torch.cat([z, t_frac.unsqueeze(-1)], dim=-1)).squeeze(-1)

	def actor_params_rust_order(self) -> np.ndarray:
		from .mlp_torch import head_param_tensors
		return np.concatenate([t.detach().float().cpu().numpy().ravel() for t in head_param_tensors(self.torch, self.actor)])

	def state_dict(self) -> dict:
		return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(), log_std=self.log_std.detach().cpu().clone())
