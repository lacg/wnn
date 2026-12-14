"""fsn_correlation — resolve `--fs-correlation` into one unit correlation table per output bank.

WNN-11 P1b/P2 merge. The FSN sampler takes a U x U table per bank (feature_quanta._corr). The flag accepts
every table format the project writes:
  * a PHYSICS table (has "pairs": fsn_tables/physics_v1.yaml) -> fsn_combine.combine(physics, None, 1.0),
    i.e. the H/M/LM/L strengths with the co-occur pairs forced to 1 (identical to p1b_physics_v1);
  * a COMBINED / TRACE table (has "tables": p1b_physics_v1, p1b_v1, p1b_nmi_v1, trace_*) -> its per-bank tables;
  * the legacy flat form {"units": [names], "C": [[...]]} -> the same table for every bank.
A bare name resolves under src/wnn/control/fsn_tables/ (fsn_coupling.load_json); anything else is a path.
"""

from __future__ import annotations

from wnn.control.fsn_combine import combine
from wnn.control.fsn_coupling import CouplingTable, load_json


def _coupling(table: dict) -> CouplingTable:
	if "pairs" in table:
		return combine(table, None, 1.0)
	return CouplingTable.from_json(table)


def bank_correlations(name_or_path: str, bank_names: list[str]) -> list["dict | None"]:
	"""One {"units": [...], "C": [[...]]} per bank (in `bank_names` order); all None when no table is given."""
	if not name_or_path:
		return [None] * len(bank_names)
	table = load_json(name_or_path)
	if "C" in table:
		return [table] * len(bank_names)
	coupling = _coupling(table)
	missing = [b for b in bank_names if b not in coupling.tables]
	if missing:
		raise ValueError(f"fs-correlation {name_or_path}: no table for bank(s) {missing} (has {list(coupling.tables)})")
	return [dict(units=coupling.names, C=coupling.tables[b].tolist()) for b in bank_names]


__all__ = ["bank_correlations"]
