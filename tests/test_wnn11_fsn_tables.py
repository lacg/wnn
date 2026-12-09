"""WNN-11 P1b: the FSN coupling tables (physics_v1, trace_otb10_v1, p1b_v1, p1b_physics_v1) and the combiner rule.

Pure Python + the committed JSON: no wheel, no GPU.
"""
import numpy as np
import pytest

from wnn.control.feature_layout import FAMILY, ZERO_REFERENCED
from wnn.control.fsn_combine import combine, synergy_rank
from wnn.control.fsn_coupling import BANKS, CouplingTable, load_json, strong_pairs

PHYS = load_json("physics_v1")
NAMES = list(PHYS["units"])


def test_physics_names_are_feature_layout_rows():
	rows = [m for ms in PHYS["units"].values() for m in ms]
	assert len(rows) == len(set(rows)) == 37, "OTB10: 37 rows, each in one unit"
	assert all(r in FAMILY for r in rows), [r for r in rows if r not in FAMILY]
	for bank in BANKS:
		for p in PHYS["pairs"][bank]:
			assert p["a"] in NAMES and p["b"] in NAMES and p["s"] in PHYS["strength"], p
		assert set(PHYS["quanta"][bank]) <= set(NAMES)


def test_physics_quanta_and_flags_match_the_review():
	q = PHYS["quanta"]
	assert q["default"] == 2
	assert q["T"] == {"alt_err": 6, "vz": 8, "coll_cmd": 4, "acc_z": 3, "ar_x": 2, "ar_y": 2}
	assert q["r"] == {"yaw_err": 6, "gyro_z": 6, "yaw_err_i": 6}
	assert all(q[b][u] == 4 for b, us in (("p", ("roll_err", "gyro_x", "roll_i")), ("q", ("pitch_err", "gyro_y", "pitch_i"))) for u in us)
	assert PHYS["co_groups"]["T"] == [["ar_x", "ar_y"]]
	assert all(PHYS["level_masks"]["T"][u]["levels"] == [1, 8] for u in ("ar_x", "ar_y"))
	assert set(PHYS["not_sign_symmetric"]) == {u for u in NAMES if u not in ZERO_REFERENCED}
	assert ("alt_err", "vz", "T1") in strong_pairs(PHYS, "T")


def test_physics_only_is_the_physics_table_plus_co_groups():
	c = combine(PHYS, None, 1.0)
	p = CouplingTable.from_physics(PHYS)
	for b in BANKS:
		t = c.tables[b]
		assert np.allclose(t, t.T) and t.min() >= 0.0 and t.max() <= 1.0 and not np.diag(t).any()
		if b != "T":
			assert np.array_equal(t, p.tables[b])
	assert c.get("T", "ar_x", "ar_y") == 1.0 and c.get("T", "alt_err", "vz") == 1.0 and c.get("T", "e_x", "v_x") == 0.0


def test_mix_is_the_convex_rule():
	rng = np.random.default_rng(0)
	n = len(NAMES)
	data = CouplingTable(units=PHYS["units"], tables={b: synergy_rank(rng.normal(size=(n, n))) for b in BANKS}, version="t")
	c, p = combine(PHYS, data, 0.5), CouplingTable.from_physics(PHYS)
	i, j = NAMES.index("roll_err"), NAMES.index("gyro_x")
	assert c.tables["p"][i, j] == pytest.approx(0.5 * p.tables["p"][i, j] + 0.5 * data.tables["p"][i, j])
	with pytest.raises(ValueError):
		combine(PHYS, data, 1.5)


def test_synergy_rank_keeps_only_positive_pairs():
	s = np.array([[0.0, 0.5, -0.2], [0.5, 0.0, 0.1], [-0.2, 0.1, 0.0]])
	r = synergy_rank(s)
	assert np.allclose(r, r.T) and r[0, 2] == 0.0 and r[0, 1] > r[1, 2] > 0.0 and not np.diag(r).any()


@pytest.mark.parametrize("name, alpha", [("p1b_v1", 0.5), ("p1b_physics_v1", 1.0)])
def test_committed_p1b_tables_load(name, alpha):
	t = load_json(name)
	assert t["alpha"] == alpha and list(t["units"]) == NAMES and t["banks"] == list(BANKS)
	for b in BANKS:
		m = np.asarray(t["tables"][b])
		assert m.shape == (len(NAMES), len(NAMES)) and np.allclose(m, m.T) and 0.0 <= m.min() and m.max() <= 1.0
	assert CouplingTable.from_json(t).names == NAMES


def test_p1b_mix_is_reproducible_from_the_committed_trace():
	trace = CouplingTable.from_json(load_json("trace_otb10_v1"))
	assert trace.names == NAMES
	c, stored = combine(PHYS, trace, 0.5), CouplingTable.from_json(load_json("p1b_v1"))
	assert all(np.allclose(c.tables[b], stored.tables[b], atol=2e-6) for b in BANKS)
