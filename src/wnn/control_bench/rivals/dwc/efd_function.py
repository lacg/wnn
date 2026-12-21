"""CTRL-168: Extended Finite Difference (EFD, Bacellar et al. ICML 2024) — the LUT layer's forward and surrogate backward
in plain PyTorch (CPU / MPS), a port of torch_dwn custom_operators/cuda/efd_cuda_kernel.cu.

FORWARD (per sample i, LUT j): addr = sum_l [x[i, map[j, l]] > 0] << l; out[i, j] = luts[j, addr].
BACKWARD:
  luts_grad[j, addr_ij] += g[i, j]                                         (the kernel's atomicAdd)
  input_grad[i, map[j, l]] += g[i, j] * W[j, addr_ij, l], with
  W[j, a, l] = sum_b sign_l(b) * luts[j, b] * alpha * beta^popcount((a ^ b) & ~(1 << l)),  sign_l(b) = +1 if bit l of b
  else -1. W depends on (j, a, l) only, so it is one einsum of the LUT table with a constant kernel K[l, a, b] — the
  kernel's inner 2^n loop, done once per LUT instead of once per sample. Sums run in a different order than the CUDA
  atomics (float reassociation only).
"""

from __future__ import annotations

import torch


def efd_kernel(n: int, alpha: float, beta: float, device=None) -> torch.Tensor:
	"""K[l, a, b] = sign_l(b) * alpha * beta^popcount((a ^ b) & ~(1 << l)), float32 [n, 2^n, 2^n]."""
	m = 1 << n
	a = torch.arange(m).view(m, 1)
	b = torch.arange(m).view(1, m)
	out = torch.empty(n, m, m, dtype=torch.float32)
	for l in range(n):
		x = (a ^ b) & ~(1 << l)
		dist = torch.zeros_like(x)
		for k in range(n):
			dist += (x >> k) & 1
		sign = torch.where(((b >> l) & 1) == 1, 1.0, -1.0)
		out[l] = sign * alpha * torch.pow(torch.tensor(float(beta)), dist.float())
	return out.to(device) if device is not None else out


def lut_address(x: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
	"""addr [B, L] (int64) of the inputs x [B, In] through mapping [L, n] (bit l = input map[j, l] > 0)."""
	n = mapping.shape[1]
	bits = (x[:, mapping.long()] > 0).long()                       # [B, L, n]
	weights = (1 << torch.arange(n, device=x.device)).view(1, 1, n)
	return (bits * weights).sum(-1)


class EfdFunction(torch.autograd.Function):
	"""apply(x [B, In] float, mapping [L, n] int, luts [L, 2^n] float, kernel K [n, 2^n, 2^n]) -> [B, L]."""

	@staticmethod
	def forward(ctx, x, mapping, luts, kernel):
		addr = lut_address(x, mapping)
		m = luts.shape[1]
		flat = addr + torch.arange(luts.shape[0], device=x.device).view(1, -1) * m
		ctx.save_for_backward(flat, mapping, luts, kernel)
		ctx.in_dim = x.shape[1]
		return luts.reshape(-1)[flat]

	@staticmethod
	def backward(ctx, g):
		flat, mapping, luts, kernel = ctx.saved_tensors
		g = g.contiguous()
		L, m = luts.shape
		n = mapping.shape[1]
		luts_grad = torch.zeros(L * m, dtype=g.dtype, device=g.device).index_add_(0, flat.reshape(-1), g.reshape(-1)).view(L, m)
		w = torch.einsum("jb,lab->jal", luts, kernel).reshape(L * m, n)        # W[j, a, l]
		contrib = w[flat] * g.unsqueeze(-1)                                      # [B, L, n]
		B = g.shape[0]
		input_grad = torch.zeros(B, ctx.in_dim, dtype=g.dtype, device=g.device)
		input_grad.index_add_(1, mapping.reshape(-1).long(), contrib.reshape(B, L * n))
		return input_grad, None, luts_grad, None
