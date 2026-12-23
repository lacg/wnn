"""CTRL-168: the learnable interconnect (torch_dwn mapping.LearnableMapping): each of the out_size LUT input slots reads the
input with the largest weight (argmax over the input axis; cached until the weights change — the argmax over
in_size x out_size weights dominated a no-grad forward); backward (DWN's straight-through rule):
  weights_grad = (2x - 1)^T g,   input_grad = g softmax(weights / tau, dim=0)^T.
LearnableMappingFunction is this module's private autograd op (tightly coupled helper)."""

from __future__ import annotations

import torch


class LearnableMappingFunction(torch.autograd.Function):
	@staticmethod
	def forward(ctx, x, weights, idx, tau: float):
		ctx.save_for_backward(x, weights)
		ctx.tau = float(tau)
		return x[:, idx]

	@staticmethod
	def backward(ctx, g):
		x, weights = ctx.saved_tensors
		weights_grad = (2 * x - 1).T @ g
		# the first layer reads the thermometer bits, which need no gradient: skip the softmax over its whole weight matrix
		input_grad = g @ torch.softmax(weights / ctx.tau, dim=0).T if ctx.needs_input_grad[0] else None
		return input_grad, weights_grad, None, None


class LearnableMapping(torch.nn.Module):
	def __init__(self, in_size: int, out_size: int, tau: float):
		super().__init__()
		self.weights = torch.nn.Parameter(torch.rand(int(in_size), int(out_size), dtype=torch.float32))
		self.tau = float(tau)
		self._cache = None   # (weights version, device, indices)

	def forward(self, x):
		return LearnableMappingFunction.apply(x, self.weights, self.indices(), self.tau)

	def indices(self) -> torch.Tensor:
		"""The deployed wiring: input index per slot [out_size] (int64), recomputed only after the weights change."""
		w = self.weights
		key = (w._version, w.device, w.data_ptr())
		if self._cache is None or self._cache[0] != key:
			self._cache = (key, w.detach().argmax(dim=0))
		return self._cache[1]
