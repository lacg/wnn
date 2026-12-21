"""CTRL-168: the DWC's deployed forward as pure integer lookup (numpy) — the reference the torch eval forward is pinned to
(tests) and the spec a Rust DwcHead must match bit for bit. Arithmetic in float32 in the torch op order:
z = (x - mean) / sqrt(var + 1e-8) clamped; then integer logic and one table read per action."""

from __future__ import annotations

import numpy as np

from .dwc_payload import DwcPayload

def thermometer_bits(p: DwcPayload, x: np.ndarray) -> np.ndarray:
	"""x [B, in_dim] raw features -> bits [B, in_dim * bits] uint8 (feature-major)."""
	x = np.asarray(x, dtype=np.float32)
	z = np.clip((x - p.obs_mean) / np.sqrt(p.obs_var + np.float32(1e-8)), np.float32(-p.clip), np.float32(p.clip))
	return (z[:, :, None] > p.thresholds[None, None, :]).reshape(x.shape[0], -1).astype(np.uint8)


def lut_layer(bits: np.ndarray, wiring: np.ndarray, tables: np.ndarray) -> np.ndarray:
	addr = np.zeros((bits.shape[0], wiring.shape[0]), dtype=np.uint64)
	for l in range(wiring.shape[1]):
		addr |= bits[:, wiring[:, l]].astype(np.uint64) << np.uint64(l)
	return ((tables[None, :] >> addr) & np.uint64(1)).astype(np.uint8)


def lookup_forward(p: DwcPayload, x: np.ndarray) -> np.ndarray:
	"""Deployed action [B, out_dim] in [0, 1]."""
	h = thermometer_bits(p, x)
	for w, t in zip(p.wiring, p.tables):
		h = lut_layer(h, w, t)
	g = p.sizes[-1] // p.out_dim
	pop = h.reshape(h.shape[0], p.out_dim, g).sum(-1)
	return p.action_table[np.arange(p.out_dim)[None, :], pop]
