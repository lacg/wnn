"""WNN-11 P1b combiner: the per-bank FSN correlation prior C = physics (+) data.

THE RULE (documented in docs/wnn11_p1b_dependence_validation.md §Combination):
	C_b = alpha * P_b + (1 - alpha) * D_b, then C_b[i, j] = 1 for every co-occur pair of bank b
where
	P_b = the physics table of bank b (H 1.0, M 0.6, LM 0.45, L 0.3; 0 for an unlisted pair),
	D_b = the measured LABEL-AWARE SYNERGY of bank b as a percentile rank in [0, 1] among the bank's off-diagonal
	      unit pairs, 0 where the synergy is <= 0 (a redundant or independent pair is never preferred by data),
	      averaged over the seeds' trace tables.
alpha = 1 is PHYSICS-ONLY (the comparison arm, `--fs-correlation p1b_physics_v1`), alpha = 0 data-only, default 0.5.
The default data term is synergy (a control law needs interaction; x / x-dot pairs are uncorrelated, review §4).

NMI MIX (WNN-11 merge, 09/12/2026; Luiz has not yet chosen between physics-only and this mix for arm 1):
	C_b = 0.5 * P_b + 0.5 * N, then the co-occur pairs forced to 1, where
	N = the pooled NMI (unit-unit, label-free, so the same for every bank) as a percentile rank in [0, 1] among the
	    off-diagonal pairs of the units NOT in DATA_EXCLUDED_UNITS, averaged over the seeds; an excluded unit's row and
	    column are 0 and never enter the rank population.
coll_cmd is EXCLUDED from every NMI rank: it is a per-episode constant, so with 72 episodes per seed it acts as an
episode identifier and conditioning on it is rewarded by a finite-sample information estimate (P1b validation §Tables,
caveat). Its physics entries (T2 acc_z-coll_cmd H, T4 coll_cmd-alt_err M, R3 coll_cmd-gyro_z LM) still enter via P_b.
The synergy table p1b_v1 keeps its original rule (no exclusion) so it stays reproducible bit for bit.
Output: fsn_tables/trace_nmi_otb10_v1.yaml (N) and fsn_tables/p1b_nmi_v1.yaml (the mix).

EXTENSION (CTRL-144, 09/12/2026): a physics table with units the measured trace never saw (physics_v2 adds fz_err,
the arm-B row; no run has flown it, so there is no data for it) extends a combined table with `extend`: every
entry between the base table's units is copied VERBATIM (so a layout without the new units resolves exactly as
the base table), and a new unit's entries are alpha * P_b, i.e. the data term is 0 for it, the way an excluded
unit's is; co-occur pairs forced to 1. Output: p1b_physics_v2 (alpha 1) and p1b_nmi_v2 (alpha 0.5).
"""
from __future__ import annotations

import numpy as np

from wnn.control.fsn_coupling import CouplingTable

DEFAULT_ALPHA = 0.5
# Units whose data-derived ranks are episode-id artefacts (per-episode constants), excluded from the NMI rank.
DATA_EXCLUDED_UNITS = ("coll_cmd",)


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


def extend(base: CouplingTable, physics: dict, alpha: float) -> CouplingTable:
	"""`base` (a combined table over a prefix of physics' units) over every physics unit: the base entries verbatim,
	a new unit's entries alpha * P_b (no data for it yet), the co-occur pairs forced to 1 (module EXTENSION)."""
	phys = CouplingTable.from_physics(physics)
	n = len(base.names)
	if phys.names[:n] != base.names:
		raise ValueError(f"fsn extend: the base units {base.names} are not a prefix of the physics units {phys.names}")
	tables = {}
	for b in phys.tables:
		t = np.clip(float(alpha) * phys.tables[b], 0.0, 1.0)
		t[:n, :n] = base.tables[b]
		np.fill_diagonal(t, 0.0)
		tables[b] = t
	_force_co_groups(tables, physics, phys.names)
	return CouplingTable(units=phys.units, tables=tables, version=f"{physics['version']}+{base.version}@ext{alpha:g}")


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
	return data_rank(synergy, np.zeros(synergy.shape[0], dtype=bool))


def nmi_rank(nmi: np.ndarray, names: list[str], exclude: tuple[str, ...] = DATA_EXCLUDED_UNITS) -> np.ndarray:
	"""N: percentile rank in [0, 1] of the NMI among the off-diagonal pairs of the non-excluded units; 0 elsewhere."""
	unknown = [u for u in exclude if u not in names]
	if unknown:
		raise ValueError(f"fsn combine: excluded unit(s) {unknown} not in the table's units")
	return data_rank(nmi, np.array([n in exclude for n in names]))


def data_rank(values: np.ndarray, excluded: np.ndarray) -> np.ndarray:
	"""Percentile rank in [0, 1] of the positive values among the off-diagonal pairs whose units are both kept
	(`excluded[i]` drops unit i's row and column from the population; they stay 0); 0 where the value is <= 0."""
	n = values.shape[0]
	keep = ~np.eye(n, dtype=bool) & ~excluded[:, None] & ~excluded[None, :]
	vals = values[keep]
	ranks = np.empty_like(vals)
	ranks[np.argsort(vals, kind="stable")] = np.arange(len(vals)) / max(len(vals) - 1, 1)
	out = np.zeros_like(values, dtype=float)
	out[keep] = np.where(vals > 0.0, ranks, 0.0)
	return (out + out.T) / 2.0
