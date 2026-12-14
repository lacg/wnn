"""IDS-89 T-stratum graft levers (docs/ids89_t_graft_prereg.md).

(a) the T width ladder narrower than the 80-bit host + an S floor of 56: flow params only;
    pinned here that GraftSettings / the ABI-32 ingestion guard accept it and that a narrower
    focused neuron grafts and scores on real Rust next to wider host neurons.
(b) ids_graft_feature_quota: each focused neuron of a stratum draws up to n of its non-anchor
    bits from a feature's bits in its source pool. Default off = the IDS-86..88 draw, byte for
    byte (golden hashes captured from a24a5c91 before the change).

Run: PYTHONPATH=src:. python -m pytest tests/test_ids89_t_graft.py -q
"""

import dataclasses

import numpy as np
import pytest

ram_accelerator = pytest.importorskip("ram_accelerator")
if getattr(ram_accelerator, "ABI_VERSION", 0) < 33:
	pytest.skip("worker wheel predates the graft surface (ABI < 33)", allow_module_level=True)

from tests import ids_graft_fixtures as F  # noqa: E402
from wnn.io.canonical_key import canonical_sha256  # noqa: E402
from wnn.ids.separating_bit_selector import SeparatingBitSelector  # noqa: E402
from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft, GraftPool, GraftReplaceRule  # noqa: E402
from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate as C  # noqa: E402

E_PARAMS = {"ids_dataset": "unsw-nb15", "seed": 20421, "min_bits": 80, "max_bits": 80, "max_neurons": 250,
	"ids_k_folds": 5, "ids_classification": "binary"}
GW = {"ids_graft_strata_map": "strata_v2wide", "ids_graft_strata": ["S", "T"], "ids_graft_bit_rule": "rfgain80_v1",
	"ids_graft_widths": [[80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160], [80]],
	"ids_graft_qs": [[0, 16, 32, 64, 100], [0, 32, 64]], "ids_graft_search": "coarse_fine",
	"ids_graft_coarse_widths": [[80, 120, 160], [80]], "ids_graft_refine": [True, False], "ids_graft_fine_step": 8,
	"ids_graft_fine_radius": 3, "ids_graft_select": "one_se", "ids_graft_fpr_margin": 0.00033,
	"ids_graft_replace_rule": "random_lastcopy_v1", "ids_graft_pool": "focused", "ids_graft_anchor_bits": 2}
LADDER_A = {"ids_graft_widths": [[56, 64, 72] + GW["ids_graft_widths"][0], [32, 48, 64, 80]],
	"ids_graft_coarse_widths": [[56, 80, 120, 160], [32, 48, 64, 80]]}
QUOTA_B = {"ids_graft_feature_quota": [{}, {"ct_srv_dst": 6, "ct_src_dport_ltm": 6}]}

# FocusedGraft.graft on the fixtures, captured on a24a5c91 (pre-IDS-89) by the same harness as _digest.
GOLDEN = {
	"focused|S10q2 T8q2": "a05d9e8b2f200710", "focused|S6q4 T4q2": "d43e5b4dd7cd1f2a", "focused|T3q4": "c8ff15ab555d977f",
	"anchored_random|S10q2 T8q2": "af8f3ee952fb5d3d", "anchored_random|S6q4 T4q2": "07ee2c2be7dcce46",
	"anchored_random|T3q4": "aeb80a5bebb9de52", "random|S10q2 T8q2": "b0b1debedb9a0fcb",
	"random|S6q4 T4q2": "735c524ee1c9dc69", "random|T3q4": "6fe2a998be2e6f8b",
}
POOLS = tuple(frozenset(range(8 * k, 8 * k + 8)) | frozenset({30, 31, 33}) for k in (0, 1))
CANDS = (C.of((10, 8), (2, 2)), C.of((6, 4), (4, 2)), C.of((12, 3), (0, 4)))


@pytest.fixture(scope="module")
def ds():
	return F.dataset()


def _resolve(extra):
	from wnn.ram.experiments.ids_param_resolution import resolve_graft
	return resolve_graft({**E_PARAMS, **extra})


def _graft(ds, pool="focused", quota=()):
	s = F.settings(pool=pool)
	m = F.strata_map()
	return FocusedGraft(m.names, m.anchor_bits(ds.encoder), ds.X_train.total_bits, s.anchor_bits, GraftPool(pool),
		GraftReplaceRule(s.replace_rule), s.seed, quota)


def _digest(genome) -> str:
	return canonical_sha256([genome.bits_per_neuron, genome.neurons_per_cluster, genome.connections])[:16]


def _rows(genome):
	off = genome.connection_offsets
	return [genome.connections[off[i]:off[i + 1]] for i in range(len(genome.bits_per_neuron))]


# ------------------------------------------------------------------ (b) default off = byte-identical

@pytest.mark.parametrize("pool", ["focused", "anchored_random", "random"])
def test_quota_off_is_the_pre_ids89_draw(ds, pool):
	g = F.genome(ds.X_train.total_bits)
	f3 = tuple(range(*ds.encoder.feature_bit_ranges()["f3"]))
	for quota in ((), ((), ())):  # no quota, and a quota with every stratum empty
		gr = _graft(ds, pool, quota)
		for c in CANDS:
			assert _digest(gr.graft(g, c, POOLS)) == GOLDEN[f"{pool}|{c.label(('S', 'T'))}"]
	# a quota on T only leaves every S draw exactly as before
	gr = _graft(ds, pool, ((), ((f3, 2),)))
	s_only = C.of((10, 0), (2, 0))
	assert _digest(gr.graft(g, s_only, POOLS)) == _digest(_graft(ds, pool).graft(g, s_only, POOLS))


def test_settings_without_quota_are_unchanged():
	s = _resolve(GW)
	assert s.feature_quota is None and "feature_quota" not in s.to_dict(), "IDS-88 settings dicts / resume partials"
	assert _resolve({**GW, "ids_graft_feature_quota": [{}, {}]}).feature_quota is None, "all-empty = off"


# ------------------------------------------------------------------ (b) the rule

def test_quota_guarantees_the_group_bits(ds):
	ranges = ds.encoder.feature_bit_ranges()
	f3 = tuple(range(*ranges["f3"]))
	pools = (POOLS[0], frozenset(f3) | frozenset(range(*ranges["f1"])))
	gr = _graft(ds, "focused", ((), ((f3, 3),)))
	g = F.genome(ds.X_train.total_bits)
	out = gr.graft(g, C.of((0, 8), (0, 4)), pools)
	anchors = set(gr.anchor_bits.tolist())
	rows, ends = _rows(out), np.cumsum(out.neurons_per_cluster)
	focused = [rows[i] for e in ends for i in range(e - 4, e)]  # a cluster's focused neurons are its last q
	for r in focused:
		assert len(set(r)) == 8 and set(r[:2]) <= anchors and set(r[2:]) <= pools[1] | anchors
		assert sum(b in f3 for b in r[2:]) >= 3, "at least the quota from f3"
		assert r[2:5] == [b for b in r[2:5] if b in f3], "the quota bits come right after the anchors"
	assert out.neurons_per_cluster == g.neurons_per_cluster
	again = _graft(ds, "focused", ((), ((f3, 3),))).graft(g, C.of((0, 8), (0, 4)), pools)
	assert _digest(again) == _digest(out), "deterministic"
	assert _digest(out) != _digest(_graft(ds, "focused").graft(g, C.of((0, 8), (0, 4)), pools))


def test_quota_larger_than_the_group_takes_the_whole_group(ds):
	f3 = tuple(range(*ds.encoder.feature_bit_ranges()["f3"]))
	gr = _graft(ds, "focused", ((), ((f3[:2], 5),)))
	pool = (POOLS[0], frozenset(f3[:2]) | frozenset(range(0, 16)))
	assert gr.quota_available(1, pool[1]) == [2]
	out = gr.graft(F.genome(ds.X_train.total_bits), C.of((0, 9), (0, 2)), pool)
	for r in [r for r in _rows(out) if len(r) == 9][-4:]:
		assert set(f3[:2]) <= set(r), "both available group bits drawn, the rest filled"


def test_quota_on_random_pools_draws_from_the_whole_feature(ds):
	f3 = tuple(range(*ds.encoder.feature_bit_ranges()["f3"]))
	gr = _graft(ds, "random", ((), ((f3, 4),)))
	out = gr.graft(F.genome(ds.X_train.total_bits), C.of((0, 6), (0, 2)), POOLS)
	for r in [r for r in _rows(out) if len(r) == 6][-4:]:
		assert sum(b in f3 for b in r) >= 4


def test_quota_settings_and_refusals():
	s = _resolve({**GW, **QUOTA_B})
	assert s.feature_quota == ((), (("ct_src_dport_ltm", 6), ("ct_srv_dst", 6)))
	assert s.to_dict()["feature_quota"] == ((), (("ct_src_dport_ltm", 6), ("ct_srv_dst", 6)))
	for bad, match in (([{"ct_srv_dst": 6}], "expected 2 dicts"), ([{}, {"ct_srv_dst": 0}], "int >= 1"),
			([{}, {"ct_srv_dst": True}], "int >= 1"), ([{}, {"ct_srv_dst": 40, "ct_src_dport_ltm": 40}], "narrowest width"),
			("ct_srv_dst", "expected 2 dicts")):
		with pytest.raises(ValueError, match=match):
			_resolve({**GW, "ids_graft_feature_quota": bad})
	with pytest.raises(ValueError, match="ids_graft_feature_quota"):
		_resolve({"ids_graft_feature_quota": [{}, {}]})  # stray key with the map off


def test_quota_groups_refuse_unknown_and_anchor_features(ds):
	m = F.strata_map()
	assert m.quota_groups(ds.encoder, None) == ()
	groups = m.quota_groups(ds.encoder, ((), (("f3", 2),)))
	assert groups[1][0] == (tuple(range(*ds.encoder.feature_bit_ranges()["f3"])), 2)
	with pytest.raises(ValueError, match="not encoded"):
		m.quota_groups(ds.encoder, ((), (("nope", 2),)))
	with pytest.raises(ValueError, match="anchor features"):
		m.quota_groups(ds.encoder, ((), (("ttl1", 2),)))


def test_t_count_features_are_in_every_t_feature_set():
	"""The quota features are the count features common to every T separating set of both unswr maps."""
	from wnn.ids.graft_strata_map import GraftStrataMap
	for version in ("strata_v1", "strata_v2wide"):
		t = GraftStrataMap.load(version, "unsw-nb15").strata[1]
		assert t.name == "T" and all({"ct_srv_dst", "ct_src_dport_ltm"} <= set(fs) for fs in t.feature_sets)


def test_known_params_has_the_quota_key():
	from wnn.ram.experiments.params import KNOWN_PARAMS
	assert "ids_graft_feature_quota" in KNOWN_PARAMS


# ------------------------------------------------------------------ (a) narrower-than-host widths

def test_ladder_a_resolves_and_passes_ingestion_at_abi_34():
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase
	for extra in (LADDER_A, {**LADDER_A, **QUOTA_B}):
		params = {**E_PARAMS, **GW, **extra, "ids_graft_source_flow": 7591}
		check_graft_phase(params, ["graft"], 34)
		s = _resolve({**GW, **extra})
		assert min(s.all_widths) == 32 and {32, 48, 56, 64} <= set(s.all_widths) and max(s.all_widths) == 160
		with pytest.raises(ValueError, match="IDS-83"):
			check_graft_phase(params, ["graft"], 31)


def test_narrow_focused_neurons_graft_and_score_on_real_rust(ds, monkeypatch):
	"""A T graft narrower than the host (4 bits into an 8-bit host here, as 32 into 80 in the
	flow) builds a mixed-width genome the evaluator trains and scores, with and without a quota."""
	monkeypatch.setenv("WNN_ORDER_INDEPENDENT_TRAIN", "1")
	opt, _ = F.evaluators(ds)
	f3 = tuple(range(*ds.encoder.feature_bit_ranges()["f3"]))
	g = F.genome(ds.X_train.total_bits)
	sel = SeparatingBitSelector(F.strata_map(), ds)
	pools = sel.pools(np.arange(len(ds.y_train_binary)))
	outs = []
	for quota in ((), ((), ((f3, 1),))):
		out = _graft(ds, "focused", quota).graft(g, C.of((0, 4), (0, 3)), pools)
		assert sorted(set(out.bits_per_neuron)) == [4, 8]
		outs.append(out)
	m = opt.evaluate_batch([g] + outs)
	assert all(0.0 <= x.f1 <= 1.0 and 0.0 <= x.fpr <= 1.0 for x in m)


def test_strategy_search_with_quota_and_narrow_t(ds, monkeypatch):
	"""The full graft search on real Rust with (a)+(b): deterministic, quota availability logged in
	the provenance, the narrow T widths in the candidate table."""
	monkeypatch.setenv("WNN_ORDER_INDEPENDENT_TRAIN", "1")
	from wnn.ram.fitness.FitnessCalculatorHarmonicRank import FitnessCalculatorHarmonicRank
	from wnn.ram.metrics import GenomeType
	from wnn.ram.strategies.connectivity.graft_strategy import GraftStrategy
	s = dataclasses.replace(F.settings(widths=((10, 12), (4, 6, 8)), qs=((0, 2), (0, 2))),
		feature_quota=((), (("f3", 2),)))
	opt, _ = F.evaluators(ds)
	m = F.strata_map()
	gr = FocusedGraft(m.names, m.anchor_bits(ds.encoder), ds.X_train.total_bits, s.anchor_bits, GraftPool(s.pool),
		GraftReplaceRule(s.replace_rule), s.seed, m.quota_groups(ds.encoder, s.feature_quota))
	opt.set_focused_graft(gr, SeparatingBitSelector(m, ds), s)
	calc = lambda: FitnessCalculatorHarmonicRank(weight_ce=0.1, weight_acc=0.2, weight_f1=0.35, weight_fpr=0.35,
		aggregation="desirability")
	g = F.genome(ds.X_train.total_bits)
	src = [(g, [GenomeType.BEST_F1], opt.evaluate_batch([g])[0])]
	a = GraftStrategy(opt, calc(), s, lambda x: None, lambda p, e: [], None, None).graft_sources(src)
	b = GraftStrategy(opt, calc(), s, lambda x: None, lambda p, e: [], None, None).graft_sources(src)
	assert a.provenance["sources"] == b.provenance["sources"]
	avail = a.provenance["quota_available"]["T"]["f3/2"]
	assert len(avail) == 6, "5 folds + full TRAIN"
	labels = {r["label"] for r in a.provenance["sources"]["best_f1"]["table"]}
	assert {"T4q2", "T6q2", "T8q2"} <= labels
	assert a.provenance["settings"]["feature_quota"] == ((), (("f3", 2),))
