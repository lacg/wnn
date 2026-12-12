"""CouplingTable — WNN-11 P1b: the controller's per-bank feature-unit coupling tables (FSN correlation prior).

A unit is one measured scalar: a feature_layout row merged with its outer twin (docs/wnn11_flight_dynamics_review.md
§5.1). Each output bank (T, p, q, r) has its own U x U table in [0, 1] (symmetric, diagonal unused), because the
same pair couples differently per bank (ar_x/ar_y: thrust magnitude in T, tilt feed-forward in p/q).

Sources (versioned YAML under src/wnn/control/fsn_tables/; WNN-12, a legacy .json name still resolves):
  * physics_v<N>.yaml — the flight-dynamics table (pairs with H/M/LM/L strength per bank, per-bank quanta, level
    masks, co-occur groups, sign-symmetric flags). `from_physics` turns the pairs into matrices.
  * trace_<run>_v<N>.yaml — measured synergy tables (probes/fsn_dependence.py), `from_json`.
  * p1b_v<N>.yaml — the combined table the sampler loads (fsn_combine.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wnn.io import research_yaml as ry

TABLES_DIR = Path(__file__).resolve().parent / "fsn_tables"
BANKS = ("T", "p", "q", "r")


@dataclass(frozen=True)
class CouplingTable:
	"""Per-bank unit-unit tables over a fixed unit list (name -> its feature_layout rows)."""
	units: dict[str, list[str]]
	tables: dict[str, np.ndarray]
	version: str

	@property
	def names(self) -> list[str]:
		return list(self.units)

	def index(self, name: str) -> int:
		return self.names.index(name)

	def get(self, bank: str, a: str, b: str) -> float:
		return float(self.tables[bank][self.index(a), self.index(b)])

	@classmethod
	def from_physics(cls, physics: dict) -> "CouplingTable":
		units, strength = physics["units"], physics["strength"]
		names = list(units)
		tables = {bank: _pair_matrix(names, physics["pairs"].get(bank, []), strength) for bank in physics["banks"]}
		return cls(units=units, tables=tables, version=physics["version"])

	@classmethod
	def from_json(cls, table: dict) -> "CouplingTable":
		"""A table written by `to_json` (trace_*.yaml, p1b_*.yaml; the dict form, names kept for callers)."""
		tables = {bank: np.asarray(table["tables"][bank], dtype=float) for bank in table["banks"]}
		return cls(units=table["units"], tables=tables, version=table["version"])

	def to_json(self) -> dict:
		return dict(version=self.version, units=self.units, banks=list(self.tables),
		            tables={b: np.round(t, 6).tolist() for b, t in self.tables.items()})


def _pair_matrix(names: list[str], pairs: list[dict], strength: dict[str, float]) -> np.ndarray:
	"""Symmetric matrix of the pairs' strengths (the max when a pair is listed twice); 0 elsewhere."""
	m = np.zeros((len(names), len(names)))
	for p in pairs:
		i, j = names.index(p["a"]), names.index(p["b"])
		m[i, j] = m[j, i] = max(m[i, j], float(strength[p["s"]]))
	return m


def load_json(name_or_path: str) -> dict:
	"""A table file by bare name ('physics_v1') or by path (its .yaml, else a legacy .json)."""
	p = Path(name_or_path)
	if not p.suffix:
		p = TABLES_DIR / f"{name_or_path}.yaml"
	return ry.load(p)


def strong_pairs(physics: dict, bank: str, levels: tuple[str, ...] = ("H",)) -> list[tuple[str, str, str]]:
	"""(a, b, group) of the physics pairs of `bank` at the given strengths (the validation set)."""
	return [(p["a"], p["b"], p["group"]) for p in physics["pairs"].get(bank, []) if p["s"] in levels]
