"""CTRL-168: the DWC architecture knobs — the paper's defaults (Kresse & Lampert 2026 Sec. 3, Table 1 setup): B = 63
thermometer bits per input, two layers of 1024 LUTs, k = 6 inputs per LUT, learnable wiring in both layers (tau 0.001,
torch_dwn default), log-alpha init -0.6931 (alpha = 1/2), normaliser clip 10.

squash = how the head's affine output y becomes the controller's per-bank raw decode in [0, 1]:
  "clamp01" — B1 (DAgger): y is regressed on the raw-decode target (the MLP rival's loss), deployed clamped to [0, 1];
  "tanh01"  — B2 (SAC): the CleanRL squash tanh(y) * 0.5 + 0.5 (action space [0, 1]: scale = bias = 1/2).
beta_init: the head's initial offset. Upstream 0; for B1 we start at the decode NEUTRAL (the untrained head = the empty
WNN's hold policy, as the MLP rival's zero-weight output layer does) — a stated deviation, see the design doc.
CTRL-181: norm = "meanvar" (the paper's running mean / variance) | "robust" (the MLP rival's median / IQR scaling);
fixed_layers = the LUT layers whose random wiring stays fixed (the paper: layer 1, at 16,384 LUTs per layer only)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DwcConfig:
	bits: int = 63
	sizes: tuple = (1024, 1024)
	n: int = 6
	tau: float = 0.001
	init_log_alpha: float = -0.6931
	clip: float = 10.0
	squash: str = "clamp01"
	beta_init: float = 0.0
	seed: int = 0
	norm: str = "meanvar"
	fixed_layers: tuple = ()

	def __post_init__(self):
		self.sizes = tuple(int(s) for s in self.sizes)
		self.fixed_layers = tuple(int(i) for i in self.fixed_layers)
		if self.norm not in ("meanvar", "robust"):
			raise ValueError(f"DwcConfig.norm: 'meanvar' | 'robust', got {self.norm!r}")
		if any(not 0 <= i < len(self.sizes) for i in self.fixed_layers):
			raise ValueError(f"DwcConfig.fixed_layers {self.fixed_layers}: not a layer of {self.sizes}")
		if self.squash not in ("clamp01", "tanh01"):
			raise ValueError(f"DwcConfig.squash: 'clamp01' | 'tanh01', got {self.squash!r}")
		if not 1 <= int(self.n) <= 6:
			raise ValueError(f"DwcConfig.n: 1..6 (a truth table is one 64-bit word), got {self.n}")
