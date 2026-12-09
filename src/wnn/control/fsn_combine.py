"""WNN-11 P1b combiner: the per-bank FSN correlation prior C = physics (+) data.

THE RULE (documented in docs/wnn11_p1b_dependence_validation.md §Combination):
	C_b = alpha * P_b + (1 - alpha) * D_b, then C_b[i, j] = 1 for every co-occur pair of bank b
where
	P_b = the physics table of bank b (H 1.0, M 0.6, LM 0.45, L 0.3; 0 for an unlisted pair),
	D_b = the measured LABEL-AWARE SYNERGY of bank b as a percentile rank in [0, 1] among the bank's off-diagonal
	      unit pairs, 0 where the synergy is <= 0 (a redundant or independent pair is never preferred by data),
	      averaged over the seeds' trace tables.
alpha = 1 is PHYSICS-ONLY (the comparison arm, `--fs-corr domain`), alpha = 0 data-only, default 0.5. The data term
is synergy, not Spearman or NMI: a control law needs interaction, and x / x-dot pairs are uncorrelated (review §4).
"""
from __future__ import annotations

import numpy as np

from wnn.control.fsn_coupling import CouplingTable

DEFAULT_ALPHA = 0.5


def combine(physics: dict, trace: CouplingTable | None, alpha: float) -> CouplingTable:
	"""The combined table (physics-only when `trace` is None or alpha == 1)."""
	if not 0.0 <= float(alpha) <= 1.0:
		raise ValueError(f"fsn combine: alpha {alpha} not in [0, 1]")
	phys = CouplingTable.from_physics(physics)
	if trace is not None and trace.names != phys.names:
		raise ValueError(f"fsn combine: trace units {trace.names} != physics units {phys.names}")
	tables = {b: _combine_bank(phys.tables[b], None if trace is None else trace.tables[b], alpha) for b in phys.tables}
	_force_co_groups(tables, physics, phys.names)
	tag = "physics" if trace is None or alpha == 1.0 else f"{trace.version}@a{alpha:g}"
	return CouplingTable(units=phys.units, tables=tables, version=f"{physics['version']}+{tag}")


def _combine_bank(p: np.ndarray, d: np.ndarray | None, alpha: float) -> np.ndarray:
	c = p.copy() if d is None else alpha * p + (1.0 - alpha) * d
	np.fill_diagonal(c, 0.0)
	return np.clip(c, 0.0, 1.0)


def _force_co_groups(tables: dict[str, np.ndarray], physics: dict, names: list[str]) -> None:
	for bank, groups in physics.get("co_groups", {}).items():
		for g in groups:
			for a in g:
				for b in g:
					if a != b:
						tables[bank][names.index(a), names.index(b)] = 1.0


def synergy_rank(synergy: np.ndarray) -> np.ndarray:
	"""D_b: percentile rank in [0, 1] of the positive synergies among the off-diagonal pairs; 0 where <= 0."""
	n = synergy.shape[0]
	off = ~np.eye(n, dtype=bool)
	vals = synergy[off]
	ranks = np.empty_like(vals)
	ranks[np.argsort(vals, kind="stable")] = np.arange(len(vals)) / max(len(vals) - 1, 1)
	out = np.zeros_like(synergy, dtype=float)
	out[off] = np.where(vals > 0.0, ranks, 0.0)
	return (out + out.T) / 2.0
