"""feature_quanta — the WNN-11 controller domain tables, resolved against one run's layout.

docs/wnn11_feature_specialised_neurons_design.md section 3 and the flight-dynamics review
(git 4e372401, docs/wnn11_flight_dynamics_review.md): a UNIT is one measured feature, its bits
in THRESHOLD order. Quanta and level rules are per (bank, unit) (review 5.4), so the quanta file
lists one table per output bank, in bank order (CTBR [T, p, q, r]). Outer twins are merged with
their source into ONE unit by listing the rows in threshold order (review 5.1), e.g. vz* =
[vz_o negative half, vz, vz_o positive half].

QUANTA FILE (YAML — a legacy .json reads too; version 1; shown in flow form):
  {"version": 1, "default_quantum": 2,
   "banks": [{"name": "T", "default_quantum": 2, "only_listed": false, "exclude": ["tgt_r"],
              "units": [{"name": "vz*", "rows": [["vz_o", [0, 1, 2, 3, 4]], ["vz", "all"],
                                                ["vz_o", [5, 6, 7, 8, 9]]],
                         "quantum": 8, "mirror_centre": 10, "levels": null, "weight": null}],
              "co_groups": [["ar_x", "ar_y"]]}, ...]}
  rows: [feature name, "all" | level indices of that feature's ladder (, "optional")]; a unit's levels are
  the concatenation. An "optional" row (CTRL-144) is dropped when the run's layout lacks its feature, and a unit
  left with no row is dropped: one quanta file serves layouts with and without a row (quanta_v2: the arm-A
  acc_z twin merged into acc_z, the arm-B fz_err unit), and on a layout without them it resolves exactly as the
  file without those rows. A row WITHOUT the marker must exist (a typo is an error). `levels` = allowed unit levels (None = all); `mirror_centre` = first level above
  zero of a sign-symmetric unit. `only_listed` false: every other (non-excluded) feature is its
  own unit at the bank's default quantum. With a K-frame output window each unit exists once per
  frame ("name@f"), same-name units of two frames correlate 1.0.
CORRELATION (--fs-correlation, fsn_correlation.py): one table PER BANK, matched by the quanta bank "name" (a
fsn_tables name such as physics_v1 / p1b_physics_v1 / p1b_v1 / p1b_nmi_v1, or a path; the legacy flat
{"units": [base unit names], "C": [[...]]} applies to every bank). Unit names match the quanta file's unit
names (the coupling table's merged-twin names: "vz" = vz + vz_o); missing pairs are 0.

Excluded features (rf feature mask 0: --drop-features / constant features) never enter a unit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from wnn.control.fsn_correlation import bank_correlations
from wnn.io import research_yaml as ry

QUANTA_VERSION = 1


@dataclass
class BankTable:
	"""One bank's resolved unit table (tightly-coupled output of this builder)."""
	names: list[str] = field(default_factory=list)
	unit_bits: list[list[int]] = field(default_factory=list)
	quantum: list[int] = field(default_factory=list)
	weight: "list[float] | None" = None
	level_masks: list = field(default_factory=list)
	mirror_centres: list = field(default_factory=list)
	co_groups: list[list[int]] = field(default_factory=list)
	corr: list[float] = field(default_factory=list)
	home_units: "list[int] | None" = None


@dataclass(frozen=True)
class Geometry:
	"""The run's output input space: feature names / families in layout order, bpf, frames."""
	names: tuple[str, ...]
	families: tuple[int, ...]
	bpf: int
	frames: int

	@property
	def input_bits(self) -> int:
		"""Encoded width the unit bits index into: frames x features x bpf."""
		return self.frames * len(self.names) * self.bpf


def load_json(path: str) -> dict:
	"""The quanta file (its .yaml, else the legacy .json the argv may still name). Name kept: callers / tests."""
	return ry.load(path)


def _rows_bits(rows: list, geo: Geometry, frame: int) -> list[int]:
	"""A unit's encoded bits in threshold order for one frame."""
	frame_bits = len(geo.names) * geo.bpf
	bits: list[int] = []
	for feat, levels in rows:
		if feat not in geo.names:
			raise ValueError(f"fs-quanta: feature {feat!r} is not in this run's layout")
		f = geo.names.index(feat)
		lv = range(geo.bpf) if levels == "all" else [int(x) for x in levels]
		if any(not 0 <= x < geo.bpf for x in lv):
			raise ValueError(f"fs-quanta: {feat} level outside 0..{geo.bpf - 1}")
		bits.extend(frame * frame_bits + f * geo.bpf + x for x in lv)
	return bits


OPTIONAL = "optional"


def _present_rows(unit: dict, geo: Geometry) -> dict:
	"""The unit with its optional rows of absent features dropped, every row as [feature, levels]."""
	rows = []
	for row in unit["rows"]:
		if len(row) == 3 and row[2] != OPTIONAL:
			raise ValueError(f"fs-quanta: unit {unit.get('name')}: row marker {row[2]!r} is not {OPTIONAL!r}")
		if len(row) == 3 and row[0] not in geo.names:
			continue
		rows.append([row[0], row[1]])
	return dict(unit, rows=rows)


def _bank_units(bank: dict, default_q: int, geo: Geometry, excluded: set) -> list[dict]:
	"""The bank's unit specs: listed ones + (unless only_listed) one per remaining feature."""
	dropped = excluded | set(bank.get("exclude", ()))
	units = [u for u in (_present_rows(u, geo) for u in bank.get("units", [])) if u["rows"]]
	listed = [u for u in units if not any(feat in dropped for feat, _ in u["rows"])]
	if bank.get("only_listed", False):
		return listed
	covered = {feat for u in units for feat, _ in u["rows"]}
	q = int(bank.get("default_quantum", default_q))
	rest = [{"name": n, "rows": [[n, "all"]], "quantum": min(q, geo.bpf)} for n in geo.names
	        if n not in covered and n not in dropped]
	return listed + rest


def _instantiate(units: list[dict], geo: Geometry) -> list[tuple[str, str, int, dict]]:
	"""(unit name, base name, frame, spec) per unit per frame."""
	out = []
	for frame in range(geo.frames):
		for u in units:
			name = u["name"] if geo.frames == 1 else f"{u['name']}@{frame}"
			out.append((name, u["name"], frame, u))
	return out


def _home(units: list, geo: Geometry, bank_mask: "int | None") -> "list[int] | None":
	"""RF on: the units whose every row feature serves the bank's axis family."""
	if bank_mask is None:
		return None
	fam = dict(zip(geo.names, geo.families))
	return [i for i, (_, _, _, u) in enumerate(units) if all(fam[feat] & bank_mask for feat, _ in u["rows"])]


def _corr(inst: list, corr: "dict | None") -> list[float]:
	"""U x U flat table by base name; same base name in another frame = 1.0; missing = 0."""
	index = {n: i for i, n in enumerate(corr["units"])} if corr else {}
	table = corr["C"] if corr else []
	out = []
	for _, a, fa, _ in inst:
		for _, b, fb, _ in inst:
			if a == b:
				out.append(1.0 if fa != fb else 0.0)
			elif a in index and b in index:
				out.append(float(table[index[a]][index[b]]))
			else:
				out.append(0.0)
	return out


def _groups(bank: dict, inst: list) -> list[list[int]]:
	"""Co-occur groups by unit name, per frame."""
	pos = {(base, frame): i for i, (_, base, frame, _) in enumerate(inst)}
	frames = sorted({frame for _, _, frame, _ in inst})
	out = []
	for g in bank.get("co_groups", []):
		for frame in frames:
			members = [pos[(n, frame)] for n in g if (n, frame) in pos]
			if len(members) >= 2:
				out.append(members)
	return out


def build_bank(bank: dict, default_q: int, geo: Geometry, excluded: set, corr: "dict | None",
               bank_mask: "int | None") -> BankTable:
	"""One bank's table, resolved against the run's geometry."""
	inst = _instantiate(_bank_units(bank, default_q, geo, excluded), geo)
	if not inst:
		raise ValueError(f"fs-quanta: bank {bank.get('name', '?')} has no unit left")
	t = BankTable(names=[n for n, _, _, _ in inst])
	for _, _, frame, u in inst:
		t.unit_bits.append(_rows_bits(u["rows"], geo, frame))
		t.quantum.append(int(u.get("quantum", default_q)))
		t.level_masks.append(u.get("levels"))
		t.mirror_centres.append(u.get("mirror_centre"))
	weights = [u.get("weight") for _, _, _, u in inst]
	t.weight = None if all(w is None for w in weights) else [float(w if w is not None else len(b)) for w, b in zip(weights, t.unit_bits)]
	t.co_groups = _groups(bank, inst)
	t.corr = _corr(inst, corr)
	t.home_units = _home(inst, geo, bank_mask)
	return t


def build_tables(quanta_file: str, correlation: str, geo: Geometry, excluded: set,
                 bank_masks: "tuple | None", num_banks: int) -> list[BankTable]:
	"""Every bank's table, in output bank order (`correlation`: fsn_correlation.bank_correlations)."""
	q = load_json(quanta_file)
	if int(q.get("version", 0)) != QUANTA_VERSION:
		raise ValueError(f"fs-quanta {quanta_file}: version {q.get('version')} != {QUANTA_VERSION}")
	banks = q["banks"]
	if len(banks) != num_banks:
		raise ValueError(f"fs-quanta {quanta_file}: {len(banks)} banks, the output layer has {num_banks}")
	corrs = bank_correlations(correlation, [str(b.get("name", i)) for i, b in enumerate(banks)])
	dq = int(q.get("default_quantum", 2))
	return [build_bank(b, dq, geo, excluded, corrs[i], None if bank_masks is None else int(bank_masks[i]))
	        for i, b in enumerate(banks)]


def cross_budget_bits(rf_cross: float, min_bits: int) -> int:
	"""The RF cross budget counted in bits at the width floor (floor(rf_cross x min_bits))."""
	return int(math.floor(float(rf_cross) * min_bits + 1e-9))


__all__ = ["BankTable", "Geometry", "build_bank", "build_tables", "cross_budget_bits", "QUANTA_VERSION", "OPTIONAL"]
