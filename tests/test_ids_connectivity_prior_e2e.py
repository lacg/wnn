"""ids_connectivity_prior end-to-end (worker ABI 35): the REAL IDSEvaluator -> PyO3
connection_prior kwarg -> Rust search_offspring / search_neighbors, and the GA strategy's
Python immigrants, on a tiny dataset (3 features x 8 thermometer bits = 24 bits).

Parents are wired to feature a's bits [0, 8) only; the prior's support is feature c's
bits [16, 24). A child bit in [8, 16) can only be a uniform draw the prior should have
replaced — the no-prior control must produce some.
"""

import numpy as np
import pytest

ram_accelerator = pytest.importorskip("ram_accelerator")
if getattr(ram_accelerator, "ABI_VERSION", 0) < 35:
	pytest.skip("worker wheel predates ids_connectivity_prior (ABI < 35)", allow_module_level=True)

from tests.test_ids_ga_knobs_e2e import _dataset  # noqa: E402
from wnn.ram.architecture.ids_evaluator import IDSEvaluator  # noqa: E402
from wnn.ram.genome import ClusterGenome  # noqa: E402
from wnn.ram.strategies.connectivity.connectivity_prior import ConnectivityPrior  # noqa: E402

PARENT_BITS = 6
NEURONS = 12


@pytest.fixture(autouse=True)
def _order_independent_training(monkeypatch):
	monkeypatch.setenv("WNN_ORDER_INDEPENDENT_TRAIN", "1")


@pytest.fixture(scope="module")
def evaluator():
	return IDSEvaluator(_dataset(), classification="binary", num_parts=5, k_folds=5, seed=7, single_cluster=True)


def _prior(tib: int) -> ConnectivityPrior:
	w = tuple(1.0 + i if 16 <= i < 24 else 0.0 for i in range(tib))
	return ConnectivityPrior(mode="rf_importance_train", weights=w, seed=7, n_train_rows=200, source="test")


def _population(n=6, seed=3):
	rng = np.random.default_rng(seed)
	pop = []
	for i in range(n):
		conns = [int(x) for _ in range(NEURONS) for x in rng.choice(8, size=PARENT_BITS, replace=False)]
		pop.append((ClusterGenome([PARENT_BITS] * NEURONS, [NEURONS], conns), 1.0 + i / 10))
	return pop


def _escapes(genomes) -> int:
	return sum(8 <= c < 16 for g in genomes for c in g.connections)


def _fresh(genomes) -> int:
	return sum(c >= 16 for g in genomes for c in g.connections)


def _offspring(ev, phase_type, crossover_bits="inherit", dedupe=False):
	return ev.search_offspring(
		population=_population(), target_count=10, max_attempts=40, accuracy_threshold=0.0,
		min_bits=4, max_bits=12, min_neurons=5, max_neurons=500,
		bits_mutation_rate=0.3, neurons_mutation_rate=0.3, crossover_rate=0.8, tournament_size=3,
		train_subset_idx=1, seed=11, phase_type=phase_type, pool_shuffle_ratio=0.8,
		assortative_mating_ratio=0.85, dedupe_neurons=dedupe, crossover_bits=crossover_bits).genomes


@pytest.mark.parametrize("phase_type", [0, 1, 2, 5])
@pytest.mark.parametrize("crossover_bits,dedupe", [("inherit", False), ("blend_cluster", True)])
def test_rust_offspring_draw_fresh_bits_from_the_prior(evaluator, phase_type, crossover_bits, dedupe):
	evaluator.set_connectivity_prior(_prior(evaluator.total_input_bits))
	try:
		children = _offspring(evaluator, phase_type, crossover_bits, dedupe)
	finally:
		evaluator.connectivity_prior = None
	assert children and _escapes(children) == 0, "a fresh bit escaped the prior"
	assert _fresh(children) > 0, "the operators drew fresh bits"


def test_uniform_control_does_escape(evaluator):
	"""The negative control: without the prior the same breeding lands bits in [8, 16)."""
	evaluator.connectivity_prior = None
	control = [g for p in (0, 1, 2, 5) for g in _offspring(evaluator, p, "blend_cluster", True)]
	assert _escapes(control) > 0


def test_rust_ts_neighbours_draw_from_the_prior(evaluator):
	evaluator.set_connectivity_prior(_prior(evaluator.total_input_bits))
	try:
		out = evaluator.search_neighbors(_population()[0][0], target_count=8, max_attempts=30, accuracy_threshold=0.0,
			min_bits=4, max_bits=12, min_neurons=5, max_neurons=500, bits_mutation_rate=0.5,
			neurons_mutation_rate=0.5, train_subset_idx=1, seed=5, phase_type=5)
	finally:
		evaluator.connectivity_prior = None
	assert out and _escapes(out) == 0 and _fresh(out) > 0


def test_ga_immigrants_draw_from_the_prior(evaluator):
	from wnn.ram.strategies.connectivity.architecture_config import ArchitectureConfig
	from wnn.ram.strategies.connectivity.architecture_ga import ArchitectureGAStrategy
	from wnn.ram.strategies.connectivity.framework import GAConfig
	prior = _prior(evaluator.total_input_bits)
	arch = ArchitectureConfig(num_clusters=1, min_bits=4, max_bits=12, min_neurons=5, max_neurons=500,
		default_bits=PARENT_BITS, default_neurons=NEURONS, total_input_bits=evaluator.total_input_bits,
		optimize_neurons=True, optimize_bits=False, connectivity_prior=prior)
	s = ArchitectureGAStrategy(arch_config=arch, ga_config=GAConfig(population_size=6), seed=5, cached_evaluator=evaluator)
	s._ensure_rng()
	immigrants = [s.create_immigrant([g for g, _ in _population()]) for _ in range(5)]
	assert _escapes(immigrants) == 0 and all(c >= 16 for g in immigrants for c in g.connections)


def test_a_prior_of_the_wrong_width_is_refused(evaluator):
	with pytest.raises(ValueError, match="covers"):
		evaluator.set_connectivity_prior(_prior(evaluator.total_input_bits + 1))
	bad = _prior(evaluator.total_input_bits + 1)
	with pytest.raises(ValueError, match="cache encodes"):
		evaluator._cache.search_neighbors(base_bits=[6] * 5, base_neurons=[5], base_connections=[0] * 30,
			target_count=1, max_attempts=1, accuracy_threshold=0.0, min_bits=4, max_bits=12, min_neurons=5,
			max_neurons=10, bits_mutation_rate=0.1, neurons_mutation_rate=0.1, train_subset_idx=1, empty_value=0.0,
			seed=1, connection_prior=bad.handle)
