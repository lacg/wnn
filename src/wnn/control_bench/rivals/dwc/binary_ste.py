"""CTRL-168: the straight-through binariser after each LUT layer (torch_dwn utils.STEFunction): forward [x > 0], backward
the identity."""

from __future__ import annotations

import torch


class BinarySte(torch.autograd.Function):
	@staticmethod
	def forward(ctx, x):
		return (x > 0).float()

	@staticmethod
	def backward(ctx, g):
		return g
