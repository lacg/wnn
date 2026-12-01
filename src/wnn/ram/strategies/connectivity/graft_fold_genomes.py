"""GraftFoldGenomes: one graft candidate's K per-fold genomes (IDS-86, design §3.4).

The opaque "genome" the graft's grid core ranks: fold k's genome carries focused neurons
drawn from fold k's TRAIN-only pool (the other folds' rows). Victims and draw seeds do not
depend on the fold, so the K genomes differ only where the pools differ.
"""

from __future__ import annotations

from dataclasses import dataclass

from wnn.ram.genome import ClusterGenome
from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate


@dataclass(frozen=True)
class GraftFoldGenomes:
	candidate: GraftCandidate
	folds: tuple[int, ...]
	genomes: tuple[ClusterGenome, ...]

	def __post_init__(self):
		if len(self.folds) != len(self.genomes):
			raise ValueError(f"{len(self.genomes)} genomes for {len(self.folds)} folds")
