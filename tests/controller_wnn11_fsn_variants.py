"""WNN-11 merge (P1 + P1b + P2, ABI 87): the arm-facing knobs, Python side.

1. Luiz's three variants are expressible: --fs-min-bits 12 | --fs-spill deepen_first | --fs-spill spill reach
   FsnSettings and the Rust FsnBank (spill_policy getter); --fs-* without --feature-specialisation on is refused.
2. FSN + state neurons is refused at CLI parse (open item: per-neuron output-cell remap).
3. --fs-correlation accepts every table format: physics_v1 == p1b_physics_v1 (physics + co-groups), the NMI mix
   p1b_nmi_v1 keeps coll_cmd out of the data term, the legacy flat table applies to every bank.
4. experiments/controller/wnn11/quanta_v1.json resolves on the OTB10 rows and builds a valid FsnBank per bank.
5. FsnRuntime.stats / stats_line carry share, width mean/min/max and reachable bits.

Run: PYTHONPATH=src python tests/controller_wnn11_fsn_variants.py   (needs the ABI-87 ram_controller wheel)
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile

import numpy as np

from wnn.control import _accel as ra
from wnn.control.feature_layout import FAMILY
from wnn.control.feature_quanta import Geometry, build_tables
from wnn.control.fsn_correlation import bank_correlations
from wnn.control.fsn_coupling import BANKS, load_json
from wnn.control.fsn_settings import add_fsn_args, fsn_settings_from_args

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUANTA_V1 = os.path.join(REPO, "experiments", "controller", "wnn11", "quanta_v1.json")
PHYS = load_json("physics_v1")


def _parse(argv: list[str]) -> argparse.Namespace:
	ap = argparse.ArgumentParser()
	add_fsn_args(ap)
	return ap.parse_args(argv)


def _otb10_geometry() -> Geometry:
	rows = [m for ms in PHYS["units"].values() for m in ms]
	return Geometry(names=tuple(rows), families=tuple(int(FAMILY[r]) for r in rows), bpf=10, frames=1)


def _banks(spill: str, correlation: str, min_bits: int = 24):
	geo = _otb10_geometry()
	tables = build_tables(QUANTA_V1, correlation, geo, set(), None, 4)
	return tables, [ra.FsnBank(t.unit_bits, geo.input_bits, t.quantum, t.weight, t.corr, min_bits, 32, 0.7, 0.3, "stratified", spill,
	                           t.level_masks, t.mirror_centres, t.co_groups) for t in tables]


def test_three_variants_reach_settings_and_rust():
	on = ["--feature-specialisation", "on", "--fs-quanta", QUANTA_V1, "--fs-correlation", "p1b_physics_v1"]
	v1 = fsn_settings_from_args(_parse(on + ["--fs-min-bits", "12"]), 24)
	v2 = fsn_settings_from_args(_parse(on + ["--fs-spill", "deepen_first"]), 24)
	v3 = fsn_settings_from_args(_parse(on + ["--fs-spill", "spill"]), 24)
	assert (v1.min_bits, v1.spill) == (12, "spill") and (v2.min_bits, v2.spill) == (24, "deepen_first")
	assert v3 == fsn_settings_from_args(_parse(on), 24), "spill is the default (the P1 rule)"
	for v in (v1, v2, v3):
		_, banks = _banks(v.spill, v.correlation, v.min_bits)
		assert all(b.spill_policy == v.spill and b.min_bits == v.min_bits for b in banks)
	for stray in (["--fs-spill", "deepen_first"], ["--fs-min-bits", "12"], ["--fs-correlation", "p1b_v1"]):
		try:
			fsn_settings_from_args(_parse(stray), 24)
		except SystemExit:
			continue
		raise AssertionError(f"{stray} without --feature-specialisation on must be refused")
	print("✓ variants: --fs-min-bits 12 | --fs-spill deepen_first | --fs-spill spill reach FsnSettings + FsnBank")


def test_fsn_with_state_neurons_is_refused():
	from wnn.control.phased_ga import _refuse_fsn_combos
	base = dict(feature_specialisation="on", conn_policy="spread", feature_balance_ratio=0.0, conn_mutation_scope="free")
	_refuse_fsn_combos(argparse.Namespace(grid_state_neurons=[0], max_state_neurons=0, **base))
	for sn, cap in (([0, 4], 0), ([0], None), ([0], 2)):
		try:
			_refuse_fsn_combos(argparse.Namespace(grid_state_neurons=sn, max_state_neurons=cap, **base))
		except SystemExit as e:
			assert "single-layer" in str(e)
			continue
		raise AssertionError(f"FSN with grid sn {sn} / max {cap} must be refused")
	_refuse_fsn_combos(argparse.Namespace(feature_specialisation="off", grid_state_neurons=[4], max_state_neurons=None))
	print("✓ FSN + state neurons refused at parse (open item); flag off untouched")


def _table(per_bank: list, bank: str) -> tuple[list[str], np.ndarray]:
	d = per_bank[BANKS.index(bank)]
	return d["units"], np.asarray(d["C"])


def test_correlation_formats():
	phys, p1bp = bank_correlations("physics_v1", list(BANKS)), bank_correlations("p1b_physics_v1", list(BANKS))
	nmi = bank_correlations("p1b_nmi_v1", list(BANKS))
	for b in BANKS:
		names, c = _table(phys, b)
		assert np.allclose(c, _table(p1bp, b)[1]), f"physics_v1 != p1b_physics_v1 in bank {b}"
		k = names.index("coll_cmd")
		assert np.allclose(_table(nmi, b)[1][k], 0.5 * c[k]), f"coll_cmd entered the NMI data term in bank {b}"
	names, t = _table(nmi, "T")
	assert t[names.index("ar_x"), names.index("ar_y")] == 1.0, "co-group forced to 1"
	flat = {"units": ["a", "b"], "C": [[0, 0.4], [0.4, 0]]}
	path = os.path.join(tempfile.mkdtemp(), "flat.json")
	with open(path, "w") as f:
		json.dump(flat, f)
	assert bank_correlations(path, ["T", "p"]) == [flat, flat]
	assert bank_correlations("", ["T"]) == [None]
	try:
		bank_correlations("p1b_v1", ["T", "x"])
	except ValueError:
		pass
	else:
		raise AssertionError("an unknown bank must be refused")
	print("✓ --fs-correlation: physics_v1 == p1b_physics_v1, NMI mix excludes coll_cmd, legacy flat, unknown bank refused")


def test_quanta_v1_resolves_on_otb10():
	tables, banks = _banks("spill", "p1b_nmi_v1")
	t = tables[0]
	vz = t.names.index("vz")
	assert (len(t.unit_bits[vz]), t.quantum[vz], t.mirror_centres[vz]) == (20, 8, 10)
	ar = t.names.index("ar_x")
	assert t.level_masks[ar] == [1, 8] and t.mirror_centres[ar] is None
	assert [t.names[i] for i in t.co_groups[0]] == ["ar_x", "ar_y"]
	q = {n: t.quantum[i] for i, n in enumerate(t.names)}
	assert {k: q[k] for k in ("alt_err", "vz", "coll_cmd", "acc_z", "ar_x", "ar_y")} == PHYS["quanta"]["T"]
	for b, bank_t in zip(BANKS, tables):
		qb = {n: bank_t.quantum[i] for i, n in enumerate(bank_t.names)}
		assert all(qb[u] == v for u, v in PHYS["quanta"][b].items()), b
		assert sum(len(u) for u in bank_t.unit_bits) == 37 * 10, f"bank {b}: every OTB10 bit in one unit"
	assert [b.num_units for b in banks] == [28] * 4
	print("✓ quanta_v1: T alt_err 6 / vz* 8 (20 levels, centre 10) / coll_cmd 4 / acc_z 3 / ar outer-only pair; "
	      "p/q/r per the review; 4 valid FsnBanks")


def test_stats_line_carries_width_min():
	from wnn.control.fsn_runtime import FsnRuntime
	from wnn.control.fsn_settings import FsnSettings
	geo = _otb10_geometry()
	rt = FsnRuntime(FsnSettings(min_bits=24, quanta_file=QUANTA_V1, correlation="p1b_physics_v1", spill="deepen_first"),
	                geo, frozenset(), None, 0.2, 4)
	sampled = [[] for _ in range(32)]
	rt.project(sampled, np.random.default_rng(1))
	s = rt.stats(sampled)
	assert 24 <= s["width_min"] <= s["width_mean"] <= s["width_max"] <= 32 and 0.0 <= s["specialist_share"] <= 1.0
	line = rt.stats_line("STAGE 1 (NEURONS)", sampled)
	assert line.startswith("[fsn] STAGE 1 (NEURONS): specialists") and "min" in line and "spill deepen_first" in line
	print(f"✓ stats: {line}")


if __name__ == "__main__":
	test_three_variants_reach_settings_and_rust()
	test_fsn_with_state_neurons_is_refused()
	test_correlation_formats()
	test_quanta_v1_resolves_on_otb10()
	test_stats_line_carries_width_min()
	print("\nAll WNN-11 merge (variants) Python tests passed.")
