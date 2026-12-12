"""IDS-95 range-matching strata rules (docs/ids_cicids_ciciot_gw_transfer_prereg.md §6).

	- GraftRangeRule: half-open [lo, hi) union semantics, unbounded ends, refusals;
	- flag-off identity: every shipped map (strata_v1 / t1 / v2wide) still loads as exact-value tuples, and
	  member_mask equals an independent np.isin reference;
	- range form == value form: the fixture strata written as ranges select the same rows and give the same
	  SeparatingBitSelector pools;
	- strata_x1 is registered (a missing map file is refused by GraftStrataMap.load, as before).
"""

import numpy as np
import pytest

from ids_graft_fixtures import dataset, strata_map
from wnn.io import research_yaml as ry
from wnn.ids.graft_strata_map import STRATA_ROOT, GraftRangeRule, GraftStrataMap, GraftStratum
from wnn.ids.separating_bit_selector import SeparatingBitSelector
from wnn.ram.experiments.graft_settings import STRATA_MAPS


def test_range_semantics_half_open_union_unbounded():
	r = GraftRangeRule.parse("x", {"ranges": [[5, 10], [None, 1], [20, None]]})
	assert r.intervals == ((None, 1.0), (5.0, 10.0), (20.0, None))
	x = np.array([-3, 0.999, 1, 4.9, 5, 9.999, 10, 19.9, 20, 1e9])
	assert r.mask("x", x).tolist() == [True, True, False, False, True, True, False, False, True, True]


@pytest.mark.parametrize("bad", [{"ranges": []}, {"ranges": [[1]]}, {"ranges": [[2, 2]]}, {"ranges": [[3, 1]]},
	{"ranges": [[0, 5], [4, 8]]}, {"ranges": [[None, 5], [None, 2]]}, {"ranges": [[0, 1]], "values": [1]}, {"lo": 0}])
def test_range_refusals(bad):
	with pytest.raises(ValueError):
		GraftRangeRule.parse("x", bad)


def test_range_refuses_nan_column():
	with pytest.raises(ValueError, match="NaN"):
		GraftRangeRule.parse("x", {"ranges": [[0, 1]]}).mask("x", np.array([0.5, np.nan]))


@pytest.mark.parametrize("version", ["strata_v1", "strata_t1", "strata_v2wide"])
def test_flag_off_shipped_maps_load_as_value_tuples(version):
	m = GraftStrataMap.load(version, "unsw-nb15")
	raw = ry.load(STRATA_ROOT / version / "unsw-nb15.yaml")
	for s, rs in zip(m.strata, raw["strata"]):
		assert s.rule == tuple((c, tuple(v)) for c, v in rs["rule"].items())
		assert not any(isinstance(v, GraftRangeRule) for _, v in s.rule)


def test_flag_off_member_mask_matches_isin_reference():
	ds, m = dataset(), strata_map()
	for k, s in enumerate(m.strata):
		ref = np.ones(len(ds.y_train_binary), dtype=bool)
		for col, vals in s.rule:
			ref &= np.isin(ds.train_columns[col], np.asarray(vals))
		assert np.array_equal(m.member_mask(ds, k), ref)


def ranged_map(base):
	"""The fixture strata with every exact value v written as the range [v, v + 1) (integer columns)."""
	ranged = tuple(GraftStratum(s.name, tuple((c, GraftRangeRule(tuple((float(v), float(v) + 1) for v in sorted(vals))))
		for c, vals in s.rule), s.positive, s.negative, s.feature_sets) for s in base.strata)
	return GraftStrataMap(base.version, base.dataset_name, base.anchor_features, ranged, base.path)


def test_range_form_equals_value_form_masks_and_pools():
	ds, base = dataset(), strata_map()
	rng_map = ranged_map(base)
	for k in range(len(base.strata)):
		assert np.array_equal(base.member_mask(ds, k), rng_map.member_mask(ds, k))
	rows = np.arange(len(ds.y_train_binary))
	assert SeparatingBitSelector(base, ds).pools(rows) == SeparatingBitSelector(rng_map, ds).pools(rows)


def test_strata_x1_registered_and_missing_file_refused():
	assert STRATA_MAPS[:3] == ("strata_v1", "strata_t1", "strata_v2wide") and "strata_x1" in STRATA_MAPS
	with pytest.raises(ValueError, match="no map for dataset"):
		GraftStrataMap.load("strata_x1", "unsw-nb15")
