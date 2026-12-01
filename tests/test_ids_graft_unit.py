"""IDS-86 focused graft: candidates, victims/draws, settings refusals, the ABI guard, the
parsimony rule and the relative CV-FPR gate (both in ram_core, reached through wnn.accel).

Run: PYTHONPATH=src python -m pytest tests/test_ids_graft_unit.py -q
"""

import numpy as np
import pytest

ram_accelerator = pytest.importorskip("ram_accelerator")
if getattr(ram_accelerator, "ABI_VERSION", 0) < 33:
	pytest.skip("worker wheel predates the graft surface (ABI < 33)", allow_module_level=True)

from tests import ids_graft_fixtures as F  # noqa: E402
from wnn.ram.genome import ClusterGenome  # noqa: E402
from wnn.ram.metrics import IDSMetrics  # noqa: E402
from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft, GraftPool, GraftReplaceRule  # noqa: E402
from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate as C  # noqa: E402

E_PARAMS = {"ids_dataset": "unsw-nb15", "seed": 20421, "min_bits": 80, "max_bits": 80, "max_neurons": 250,
	"ids_k_folds": 5, "ids_classification": "binary"}
ON = {"ids_graft_strata_map": "strata_v1", "ids_graft_widths": [[112], [80]], "ids_graft_qs": [[0, 32], [0, 32]],
	"ids_graft_fpr_margin": 0.00033}


# ------------------------------------------------------------------ candidates

def test_grid_dedupes_q0_and_orders_baseline_then_w_then_q():
	cands = C.grid(((80, 88, 96), (80,)), ((0, 16, 32), (0, 32)))
	assert len(cands) == (3 * 2 + 1) * 2, "the q_S = 0 column collapses across the 3 widths"
	assert cands[0].is_baseline
	keys = [c.tie_key() for c in cands]
	assert keys == sorted(keys)
	assert cands[1] == C.of((80, 0), (16, 0)) and cands[2] == C.of((0, 80), (0, 32))
	assert C.of((112, 80), (0, 32)) == C((0, 80), (0, 32)), "an inactive stratum's width is canonicalised"
	assert C.of((112, 80), (32, 32)).label(("S", "T")) == "S112q32 T80q32"


# ------------------------------------------------------------------ victims + draws

@pytest.fixture(scope="module")
def ds():
	return F.dataset()


def _graft(ds, pool="focused", seed=20421):
	return F.graft_for(ds, F.settings(pool=pool, seed=seed))


def _pools(n=2):
	return tuple(frozenset(range(8 * k, 8 * k + 8)) for k in (0, 1))[:n]


def test_victims_are_nested_across_q_and_pool_independent(ds):
	g = F.genome(ds.X_train.total_bits)
	v16, v32 = _graft(ds).victims(g, 2), _graft(ds).victims(g, 4)
	for small, big in zip(v16, v32):
		assert len(small) == 2 and len(big) == 4 and small <= big
	assert _graft(ds, "anchored_random").victims(g, 4) == v32 == _graft(ds, "random").victims(g, 4)


def test_last_copy_rule_keeps_every_survivor_ordinal():
	ident = [(1, 2), (3, 4), (1, 2), (1, 2), (5, 6)]
	# drawing the FIRST (1,2) copy removes the LAST one instead.
	assert FocusedGraft._last_copies(ident, [0]) == {3}
	assert FocusedGraft._last_copies(ident, [0, 2]) == {2, 3}
	assert FocusedGraft._last_copies(ident, [1, 3]) == {1, 3}


def test_graft_is_deterministic_and_anchored(ds):
	g = F.genome(ds.X_train.total_bits)
	c = C.of((10, 8), (2, 2))
	a, b = _graft(ds).graft(g, c, _pools()), _graft(ds).graft(g, c, _pools())
	assert (a.bits_per_neuron, a.neurons_per_cluster, a.connections) == (b.bits_per_neuron, b.neurons_per_cluster, b.connections)
	assert a.neurons_per_cluster == g.neurons_per_cluster, "q replaced, q added"
	anchors = set(F.strata_map().anchor_bits(ds.encoder))
	off = a.connection_offsets
	for i, w in enumerate(a.bits_per_neuron):
		row = a.connections[off[i]:off[i + 1]]
		assert len(set(row)) == len(row)
		if w == 10:  # an S-focused neuron: 2 anchors + 8 pool bits
			assert len(set(row[:2]) & anchors) == 2 and set(row[2:]) <= set(_pools()[0]) | anchors
	assert _graft(ds).graft(g, C.baseline(2), _pools()) is g


def test_survivor_keys_are_unchanged_by_the_graft(ds):
	"""Survivors keep (cluster, connections, occurrence ordinal) — the sampling-mask identity."""
	g = F.genome(ds.X_train.total_bits)
	out = _graft(ds).graft(g, C.of((10, 0), (4, 0)), _pools())

	def keys(genome, keep_width):
		res, off, coff = [], genome.cluster_neuron_offsets, genome.connection_offsets
		for c in range(2):
			seen = {}
			for i in range(off[c], off[c + 1]):
				if genome.bits_per_neuron[i] != keep_width:
					continue
				t = tuple(genome.connections[coff[i]:coff[i + 1]])
				seen[t] = seen.get(t, 0) + 1
				res.append((c, t, seen[t] - 1))
		return res
	before, after = keys(g, 8), keys(out, 8)
	assert set(after) <= set(before) and len(before) - len(after) == 8


def test_pool_variants_draw_from_their_source(ds):
	g = F.genome(ds.X_train.total_bits)
	c = C.of((10, 0), (2, 0))
	focused = _graft(ds).graft(g, c, _pools())
	rnd = _graft(ds, "random").graft(g, c, _pools())
	assert focused.connections != rnd.connections
	with pytest.raises(ValueError, match="needs"):
		_graft(ds).graft(g, C.of((60, 0), (2, 0)), _pools())


def test_abi_guard_refuses_mixed_wide_below_32(ds, monkeypatch):
	from wnn import accel
	wide = ClusterGenome(bits_per_neuron=[80, 128], neurons_per_cluster=[2], connections=list(range(208)))
	narrow = ClusterGenome(bits_per_neuron=[80, 48], neurons_per_cluster=[2], connections=list(range(128)))
	same = ClusterGenome(bits_per_neuron=[80, 80], neurons_per_cluster=[2], connections=list(range(160)))
	monkeypatch.setattr(accel, "installed_abi", lambda: 31)
	for g in (wide, narrow):
		with pytest.raises(ValueError, match="IDS-83"):
			FocusedGraft.check_abi(g)
	FocusedGraft.check_abi(same)
	monkeypatch.setattr(accel, "installed_abi", lambda: 32)
	FocusedGraft.check_abi(wide)


# ------------------------------------------------------------------ settings + ingestion refusals

def _resolve(extra):
	from wnn.ram.experiments.ids_param_resolution import resolve_graft
	return resolve_graft({**E_PARAMS, **extra})


def test_off_is_none_and_on_resolves():
	assert _resolve({}) is None
	s = _resolve(ON)
	assert s.strata == ("S", "T") and s.search == "grid" and s.select == "one_se" and s.seed == 20421
	assert s.pool == "focused" and s.anchor_bits == 2 and s.replace_rule == "random_lastcopy_v1"


def test_strata_t1_resolves_three_strata():
	"""IDS-87b: strata_t1 (unswt TRAIN-derived) is a registered map with S, T, U; strata_v1 is unchanged."""
	from wnn.ids.graft_strata_map import GraftStrataMap
	t1 = {"ids_graft_strata_map": "strata_t1", "ids_graft_widths": [[30], [20], [20]],
		"ids_graft_qs": [[0, 32], [0, 32], [0, 32]], "ids_graft_fpr_margin": 0.00033}
	s = _resolve(t1)
	assert s.strata_map == "strata_t1" and s.strata == ("S", "T", "U")
	m = GraftStrataMap.load("strata_t1", "unsw-nb15")
	assert m.anchor_features == ("sttl", "ct_state_ttl", "dttl")
	assert all(len(st.feature_sets) == 1 and len(st.feature_sets[0]) == 7 for st in m.strata)
	assert _resolve(ON).strata == ("S", "T")


@pytest.mark.parametrize("extra, match", [
	({"ids_graft_qs": [[0, 32]]}, "ids_graft_qs"),                                    # stray key, map off
	({**ON, "ids_graft_strata_map": "v9"}, "strata_v1"),
	({**ON, "ids_dataset": "cicids2017"}, "no map"),
	({**ON, "ids_graft_strata": ["S", "X"]}, "unknown"),
	({**ON, "ids_graft_widths": [[112]]}, "ids_graft_widths"),                          # list length != strata
	({k: v for k, v in ON.items() if k != "ids_graft_fpr_margin"}, "fpr_margin"),
	({**ON, "ids_graft_fpr_margin": -0.1}, "fpr_margin"),
	({**ON, "ids_graft_replace_rule": "train_impact"}, "replace_rule"),
	({**ON, "ids_graft_pool": "wide"}, "pool"),
	({**ON, "ids_graft_select": "best"}, "select"),
	({**ON, "ids_graft_search": "fine"}, "search"),
	({**ON, "ids_graft_anchor_bits": 0}, "anchor_bits"),
	({**ON, "ids_graft_widths": [[2], [80]]}, "widths"),
	({**ON, "ids_graft_widths": [[300], [80]]}, "widths"),
	({**ON, "ids_graft_qs": [[0], [0]]}, "some q"),
	({**ON, "ids_graft_qs": [[0, 200], [0, 64]]}, "max_neurons"),
	({**ON, "ids_graft_refine": [True, False]}, "only"),
	({**ON, "ids_graft_search": "coarse_fine"}, "ids_graft_refine"),
	({**ON, "ids_receptive_fields": "family"}, "receptive_fields"),
	({**ON, "ids_streaming": True}, "ids_streaming"),
	({**ON, "ids_classification": "hierarchical"}, "classification"),
	({**ON, "ids_k_folds": 1}, "k_folds"),
	({**ON, "ids_fold_rotation": True}, "fold_rotation"),
	({**ON, "undersample_majority": True}, "undersample_majority"),
	({**ON, "ids_graft_source_flow": "x7591"}, "flow id"),
	({**ON, "ids_graft_source_flow": 0}, "flow id"),
])
def test_refusals(extra, match):
	with pytest.raises(ValueError, match=match):
		_resolve(extra)


def test_coarse_fine_resolves_with_refine():
	s = _resolve({**ON, "ids_graft_search": "coarse_fine", "ids_graft_refine": [True, False],
		"ids_graft_widths": [[80, 160], [80]], "ids_graft_qs": [[0, 16, 32, 64], [0, 32]]})
	assert s.coarse_widths == ((80, 120, 160), (80, 120, 160)) and s.refine == (True, False)
	assert 104 in s.all_widths and max(s.all_widths) == 160



def test_fine_step_w_ids87_b1a():
	"""IDS-87 B1-a: a separate width step for the fine pass; q keeps ids_graft_fine_step."""
	base = {**ON, "ids_graft_search": "coarse_fine", "ids_graft_refine": [True, False],
		"ids_graft_widths": [[22, 45], [24]], "ids_graft_coarse_widths": [[22, 33, 45], [24]],
		"ids_graft_qs": [[0, 16, 32, 64, 100], [0, 32, 64]], "ids_graft_fine_step": 8, "ids_graft_fine_radius": 3}
	old = _resolve(base)
	assert old.fine_step_w is None and old.w_step == 8
	assert "fine_step_w" not in old.to_dict(), "an IDS-86 settings dict (resume partials) is unchanged"
	new = _resolve({**base, "ids_graft_fine_step_w": 2})
	assert new.w_step == 2 and new.fine_step == 8 and new.to_dict()["fine_step_w"] == 2
	assert set(new.all_widths) >= {22, 24, 26, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45} and max(new.all_widths) == 45
	with pytest.raises(ValueError, match="fine_step_w"):
		_resolve({**base, "ids_graft_fine_step_w": 0})
	with pytest.raises(ValueError, match="coarse_fine. only"):
		_resolve({**ON, "ids_graft_fine_step_w": 2})


def test_strata_v2wide_ids88():
	"""IDS-88: strata_v2wide resolves like strata_v1 (same strata, rules, anchors), with one 7-feature set per stratum."""
	from wnn.ids.graft_strata_map import GraftStrataMap
	v1 = GraftStrataMap.load("strata_v1", "unsw-nb15")
	v2 = GraftStrataMap.load("strata_v2wide", "unsw-nb15")
	assert v2.names == v1.names == ("S", "T") and v2.anchor_features == v1.anchor_features
	for a, b in zip(v1.strata, v2.strata):
		assert (a.rule, a.positive, a.negative) == (b.rule, b.positive, b.negative)
	assert v2.strata[0].feature_sets == (("sbytes", "Spkts", "ct_srv_dst", "smeansz", "dmeansz", "ct_src_dport_ltm", "dur"),)
	assert v2.strata[1].feature_sets == (("sbytes", "smeansz", "ct_srv_dst", "ct_src_dport_ltm", "proto", "Spkts", "dur"),)
	s = _resolve({**ON, "ids_graft_strata_map": "strata_v2wide"})
	assert s.strata_map == "strata_v2wide" and s.strata == ("S", "T")
	assert _resolve(ON).to_dict()["strata_map"] == "strata_v1", "an IDS-86 settings dict is unchanged"


def test_min_cluster_neurons():
	g = ClusterGenome(bits_per_neuron=[4] * 7, neurons_per_cluster=[2, 5], connections=list(range(28)))
	assert FocusedGraft.min_cluster_neurons(g) == 2

def _phase_check(extra, phases, abi=33):
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase
	check_graft_phase({**E_PARAMS, **extra}, phases, abi)


def test_phase_placement():
	_phase_check({}, ["grid_search", "ga_neurons"])                     # off, no graft phase: no-op
	_phase_check(ON, ["grid_search", "ga_neurons", "graft"])
	_phase_check({**ON, "ids_graft_source_flow": 7591}, ["graft"])
	for extra, phases, match in (
			({}, ["grid_search", "graft"], "strata_v1"),
			(ON, ["grid_search", "ga_neurons"], "exactly one"),
			(ON, ["graft", "ga_neurons"], "exactly one"),
			(ON, ["graft"], "before it"),
			({**ON, "ids_graft_source_flow": 7591}, ["ga_neurons", "graft"], "ONLY")):
		with pytest.raises(ValueError, match=match):
			_phase_check(extra, phases)


def test_ingestion_abi_guard():
	phases = ["grid_search", "ga_neurons", "graft"]
	for widths in ([[128], [80]], [[48], [80]]):
		with pytest.raises(ValueError, match="ABI >= 32"):
			_phase_check({**ON, "ids_graft_widths": widths}, phases, abi=31)
	_phase_check({**ON, "ids_graft_widths": [[80], [80]]}, phases, abi=31)    # all-80 into 80b: not mixed
	_phase_check({**ON, "ids_graft_widths": [[128], [80]]}, phases, abi=32)


def test_known_params_cover_every_graft_key():
	from wnn.ram.experiments.graft_settings import GraftSettings
	from wnn.ram.experiments.params import KNOWN_PARAMS
	keys = {f"ids_graft_{f}" for f in GraftSettings.__dataclass_fields__}
	assert keys <= KNOWN_PARAMS, sorted(keys - KNOWN_PARAMS)


# ------------------------------------------------------------------ parsimony + FPR gate (ram_core)

def test_parsimony_order_and_bands():
	from wnn.accel import fitness_parsimony_select as pick
	assert pick([1.0, 1.0, 1.0], [1.0] * 15, 5, [True] * 3, [0, 1, 2], "one_se") == 0, "exact ties: order"
	best, c0, c1 = [0.9] * 5, [0.95, 1.10, 0.85, 1.00, 1.10], [0.91, 0.93, 0.90, 0.92, 0.94]
	flat, means = c0 + c1 + best, [1.00, 0.92, 0.90]
	assert pick(means, flat, 5, [True] * 3, [0, 1, 2], "one_se") == 2
	assert pick(means, flat, 5, [True] * 3, [0, 1, 2], "one_sd") == 0, "one_sd is ~√5 wider"
	assert pick(means, flat, 5, [True] * 3, [0, 1, 2], "argmax") == 2
	noisy_base = [0.70, 1.10, 0.80, 1.00, 0.90]
	assert pick([0.9 + 1e-9, 0.92, 0.90], noisy_base + c1 + best, 5, [True] * 3, [0, 1, 2], "one_se") == 0, \
		"a baseline within one SE of the best is chosen (no graft)"


def _m(f1, fpr):
	return IDSMetrics(ce=0.3, acc=0.95, f1=f1, fpr=fpr)


def test_relative_fpr_gate_baseline_feasible_and_breakers_never_win():
	from wnn.ram.fitness.FitnessCalculatorHarmonicRank import FitnessCalculatorHarmonicRank
	calc = FitnessCalculatorHarmonicRank(weight_ce=0.1, weight_acc=0.2, weight_f1=0.35, weight_fpr=0.35, aggregation="desirability")
	base, ok, breaker = _m(0.950, 0.0030), _m(0.955, 0.0031), _m(0.990, 0.0040)
	bound = base.fpr + 0.00033
	gated = calc.gated_fitness([base, ok, breaker], [([0.0030, 0.0031, 0.0040], bound)])
	plain = calc.fitness([base, ok, breaker])
	assert plain[2] < plain[0], "fixture: the breaker is the ungated best"
	assert gated[2] > gated[0] and gated[2] > gated[1], "above baseline + margin never wins"
	assert gated[:2] == calc.fitness([base, ok]), "feasible subset = the base combine over it"
	for agg in ("harmonic", "zscore"):
		c = FitnessCalculatorHarmonicRank(weight_ce=0.1, weight_acc=0.2, weight_f1=0.35, weight_fpr=0.35, aggregation=agg)
		g = c.gated_fitness([base, ok, breaker], [([0.0030, 0.0031, 0.0040], bound)])
		assert g[2] == max(g)


def test_graft_keys_do_not_enter_the_test_cache_key():
	"""They only choose WHICH genome is reported; genome_hash pins it (test_cache_key EXCLUDED)."""
	from wnn.ram.experiments.test_cache_key import build_test_cache_key
	p = {**E_PARAMS, "memory_mode": "BINARY", "ids_split": "random_3way"}
	assert build_test_cache_key(p, True) == build_test_cache_key({**p, **ON, "ids_graft_source_flow": 7591}, True)
