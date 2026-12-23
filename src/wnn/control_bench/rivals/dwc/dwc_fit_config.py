"""CTRL-168 B1: the DAgger fit knobs of the DWC fitter. Optimiser = the paper's actor optimiser (Adam, eps 1e-5); lr and
epochs are the VAL-selected HP grid (dwc_dagger_grid); batch = the MLP rival's (1024) so both imitation rivals see the
same DAgger protocol. CTRL-181, for the large circuit only: fused = Adam's in-place kernel (no temporary copy of the weights);
snapshot_dir = keep the per-round snapshots on disk ("" = in memory)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DwcFitConfig:
	lr: float = 3e-4
	epochs: int = 4
	batch_size: int = 1024
	adam_eps: float = 1e-5
	seed: int = 0
	device: str = "cpu"
	fused: bool = False
	snapshot_dir: str = ""
