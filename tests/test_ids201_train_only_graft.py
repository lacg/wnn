"""IDS-201: the UNSW graft map for the train-only top 20 (docs/ids201_unsw_graft.md).

Run: PYTHONPATH=src:. python -m pytest tests/test_ids201_train_only_graft.py -q
"""

from types import SimpleNamespace

import numpy as np
import pytest

from wnn.ids.dataset import TOP20_RF_FEATURES
from wnn.ids.feature_ranking import train_only_features
from wnn.ids.graft_strata_map import GraftStrataMap
from wnn.ram.experiments.graft_settings import STRATA_MAPS

VERSION = "strata_train_only_v1"
LEGACY_MAPS = ("strata_v1", "strata_v2wide")
SPLITS = ("random_3way", "random_3way_paper")
COUNTERS = {"ct_srv_src", "ct_dst_src_ltm"}
LOST = {"Spkts", "ct_src_dport_ltm", "proto"}


def _dataset(features):
	"""The three things check_dataset reads: categories, retained rule columns, encoded features."""
	ranges = {f: (4 * i, 4 * i + 4) for i, f in enumerate(features)}
	return SimpleNamespace(category_names=["Normal", "Fuzzers"], train_columns={c: np.zeros(1) for c in ("sttl", "ct_state_ttl")},
		encoder=SimpleNamespace(feature_bit_ranges=lambda: ranges))


def _used(m):
	return {f for s in m.strata for fs in s.feature_sets for f in fs}


def _params(version):
	from scripts.ids201_queue_flows import GRAFT
	return {"ids_dataset": "unsw-nb15", "seed": 20421, "min_bits": 80, "max_bits": 80, "max_neurons": 250, "ids_k_folds": 5,
		"ids_classification": "binary", **GRAFT, "ids_graft_strata_map": version}


def test_pockets_and_anchors_are_gw_s():
	gw, new = GraftStrataMap.load("strata_v2wide", "unsw-nb15"), GraftStrataMap.load(VERSION, "unsw-nb15")
	assert new.anchor_features == gw.anchor_features and new.names == gw.names
	assert [(s.rule, s.positive, s.negative) for s in new.strata] == [(s.rule, s.positive, s.negative) for s in gw.strata]
	for a, b in zip(gw.strata, new.strata):
		old, now = set(a.feature_sets[0]), set(b.feature_sets[0])
		assert now - old == COUNTERS and old - now <= LOST


@pytest.mark.parametrize("split", SPLITS)
def test_every_feature_is_in_the_train_only_list(split):
	feats = train_only_features("unsw-nb15", split, "top20")
	m = GraftStrataMap.load(VERSION, "unsw-nb15")
	assert len(feats) == 20 and _used(m) | set(m.anchor_features) <= set(feats)
	m.check_dataset(_dataset(feats))


@pytest.mark.parametrize("version", LEGACY_MAPS)
def test_the_legacy_maps_are_refused_on_the_train_only_list(version):
	feats = train_only_features("unsw-nb15", "random_3way", "top20")
	with pytest.raises(ValueError, match="ids_feature_ranking"):
		GraftStrataMap.load(version, "unsw-nb15").check_dataset(_dataset(feats))


@pytest.mark.parametrize("version", LEGACY_MAPS)
def test_the_legacy_maps_still_pass_on_the_legacy_list(version):
	GraftStrataMap.load(version, "unsw-nb15").check_dataset(_dataset(TOP20_RF_FEATURES))


def test_the_new_map_is_refused_on_the_legacy_list():
	with pytest.raises(ValueError, match="ct_dst_src_ltm"):
		GraftStrataMap.load(VERSION, "unsw-nb15").check_dataset(_dataset(TOP20_RF_FEATURES))


def test_settings_differ_from_gw_by_the_map_only():
	from wnn.ram.experiments.ids_param_resolution import resolve_graft
	assert STRATA_MAPS[:4] == ("strata_v1", "strata_t1", "strata_v2wide", "strata_x1") and VERSION in STRATA_MAPS
	gw, new = resolve_graft(_params("strata_v2wide")).to_dict(), resolve_graft(_params(VERSION)).to_dict()
	assert {k for k in gw if gw[k] != new[k]} == {"strata_map"}
