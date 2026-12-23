"""CTRL-181: the fitter's per-round snapshots (model + Adam state) on disk, for a DWC whose eight rounds do not fit in memory
(2 x 16,384 LUTs at 255 bits: about 12 GB per round). Tensors are written and read back one at a time; restore copies in
place, bit-identical to the in-memory snapshot. The folder holds one fold's rounds and is emptied by clear()."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch


class DiskSnapshots:
	def __init__(self, folder: str):
		self.dir = Path(folder)
		self.clear()

	@staticmethod
	def _tensors(model: torch.nn.Module, opt: torch.optim.Optimizer) -> dict:
		"""Every live tensor by name: the model's state, then each parameter's Adam state."""
		out = {f"m.{k}": v for k, v in model.state_dict().items()}
		for name, p in model.named_parameters():
			out |= {f"o.{name}.{k}": v for k, v in opt.state.get(p, {}).items()}
		return out

	def save(self, round_idx: int, model, opt) -> None:
		d = self.dir / str(int(round_idx))
		d.mkdir(parents=True, exist_ok=True)
		for k, t in self._tensors(model, opt).items():
			np.save(d / f"{k}.npy", t.detach().cpu().numpy())

	@torch.no_grad()
	def restore(self, round_idx: int, model, opt) -> None:
		for k, t in self._tensors(model, opt).items():
			t.copy_(torch.from_numpy(np.load(self.dir / str(int(round_idx)) / f"{k}.npy")))

	def clear(self) -> None:
		shutil.rmtree(self.dir, ignore_errors=True)
