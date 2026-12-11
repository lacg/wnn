"""IDS connectivity prior (worker ABI 35, Plane IDS-97): ids_connectivity_prior =
off | rf_importance_train | rf_importance_train_shuffled.

Every fresh input bit (grid genomes, GA init + immigrants, Python mutate fallbacks;
Rust GA/TS operators) is drawn with probability proportional to a train-only RF
importance. Off is the default and must leave every RNG stream bit-identical. The
Rust operator tests (ram_core connection_prior_tests.rs, neighbor_search_prior_tests.rs,
the golden digests) cover the GA/TS operators; these cover the fit, the params, the
Python creators and the Rust sampler as Python reaches it.
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ram_accelerator = pytest.importorskip("ram_accelerator")
if getattr(ram_accelerator, "ABI_VERSION", 0) < 35:
	pytest.skip("worker wheel predates ids_connectivity_prior (ABI < 35)", allow_module_level=True)

from wnn.ids.connectivity_prior_fit import (  # noqa: E402
	IMPORTANCE_FLOOR, PRIOR_FIT_VERSION, fit_train_importance, prior_weights, train_matrix)
from wnn.ram.strategies.connectivity.connectivity_prior import ConnectivityPrior  # noqa: E402

TIB = 128
SUPPORT = range(96, 128)
CHI2_DF31_P001 = 61.10


# ---------------------------------------------------------------- helpers

class _Encoded:
	def __init__(self, X: np.ndarray):
		self._X = X
		self.total_bits = X.shape[1]

	def __len__(self) -> int:
		return len(self._X)

	def to_numpy_bool(self) -> np.ndarray:
		return self._X


class _Dataset:
	"""TRAIN: bit 7 decides the label, bit 3 half-decides it, the rest are noise."""
	def __init__(self, n: int = 3000, bits: int = 40, seed: int = 0):
		rng = np.random.default_rng(seed)
		X = rng.random((n, bits)) < 0.5
		y = (X[:, 7] | (X[:, 3] & (rng.random(n) < 0.5))).astype(np.int64)
		self.X_train = _Encoded(X)
		self.y_train_binary = y
		self.X_test = _Encoded(X[:10].copy())
		self.X_val = _Encoded(X[:10].copy())


def _support_prior(mode: str = "rf_importance_train") -> ConnectivityPrior:
	w = tuple(1.0 + i if i in SUPPORT else 0.0 for i in range(TIB))
	return ConnectivityPrior(mode=mode, weights=w, seed=1, n_train_rows=100, source="test")


def _in_support(conns) -> bool:
	return all(c in SUPPORT for c in conns)


def _distinct_per_neuron(bits, conns) -> bool:
	start = 0
	for w in bits:
		if len(set(conns[start:start + w])) != w:
			return False
		start += w
	return True


# ---------------------------------------------------------------- params / keys

def test_params_default_off_and_refuse_typos():
	from wnn.ram.experiments.ids_param_resolution import resolve_connectivity_prior
	from wnn.ram.experiments.params import KNOWN_PARAMS
	assert "ids_connectivity_prior" in KNOWN_PARAMS
	assert resolve_connectivity_prior({}) == "off"
	assert resolve_connectivity_prior({"ids_connectivity_prior": None}) == "off"
	assert resolve_connectivity_prior({"ids_connectivity_prior": "rf_importance_train"}) == "rf_importance_train"
	with pytest.raises(ValueError):
		resolve_connectivity_prior({"ids_connectivity_prior": "rf_importance"})


def test_test_cache_key_unchanged_when_off_and_versioned_when_on():
	from wnn.ram.experiments.test_cache_key import build_test_cache_key
	base = {"ids_dataset": "ciciot2023_neto_subsample", "ids_split": "random_3way", "memory_mode": "BINARY"}
	off = build_test_cache_key(base, True)
	assert off == build_test_cache_key({**base, "ids_connectivity_prior": "off"}, True)
	on = build_test_cache_key({**base, "ids_connectivity_prior": "rf_importance_train"}, True)
	shuf = build_test_cache_key({**base, "ids_connectivity_prior": "rf_importance_train_shuffled"}, True)
	assert len({off, on, shuf}) == 3 and f"rf_importance_train:{PRIOR_FIT_VERSION}" in on


def test_settings_carry_the_prior_mode():
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	assert IdsEvaluatorSettings.from_params({}).connectivity_prior == "off"
	s = IdsEvaluatorSettings.from_params({"ids_connectivity_prior": "rf_importance_train_shuffled"})
	assert s.connectivity_prior == "rf_importance_train_shuffled"


# ---------------------------------------------------------------- the fit

def test_fit_is_train_only_deterministic_by_seed_and_cached(tmp_path):
	ds = _Dataset()
	logs = []
	a = fit_train_importance(ds, 20421, logs.append, tmp_path / "a")
	b = fit_train_importance(ds, 20421, logs.append, tmp_path / "b")
	assert not a.cache_hit and not b.cache_hit and np.array_equal(a.importance, b.importance)
	again = fit_train_importance(ds, 20421, logs.append, tmp_path / "a")
	assert again.cache_hit and np.array_equal(again.importance, a.importance)
	other = fit_train_importance(ds, 7, logs.append, tmp_path / "a")
	assert other.cache_file != a.cache_file and not other.cache_hit
	top = np.argsort(a.importance)[::-1][:2]
	assert set(top) == {7, 3}, "the label-deciding bits carry the importance"
	assert a.n_train_rows == 3000


def test_fit_refuses_anything_but_the_train_partition():
	ds = _Dataset()
	ds.X_val = ds.X_train
	with pytest.raises(AssertionError, match="X_val"):
		train_matrix(ds)
	ds = _Dataset()
	ds.y_train_binary = ds.y_train_binary[:-1]
	with pytest.raises(AssertionError, match="labels"):
		train_matrix(ds)


def test_weights_floor_and_shuffled_control():
	imp = np.array([0.0, 0.5, 0.3, 0.2, 0.0, 0.0])
	w = prior_weights(imp, "rf_importance_train", 1)
	assert np.allclose(w, imp + IMPORTANCE_FLOOR) and w.min() > 0
	s1 = prior_weights(imp, "rf_importance_train_shuffled", 1)
	assert np.array_equal(np.sort(s1), np.sort(w)), "same values (same entropy), permuted"
	assert np.array_equal(s1, prior_weights(imp, "rf_importance_train_shuffled", 1)), "fixed seed"
	assert not np.array_equal(s1, w)
	with pytest.raises(ValueError):
		prior_weights(imp, "off", 1)


def test_factory_off_builds_nothing_and_on_logs_the_prior_line(tmp_path, monkeypatch):
	import wnn.ids.connectivity_prior_fit as fit
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	monkeypatch.setattr(fit, "DEFAULT_CACHE_DIR", tmp_path)
	monkeypatch.setattr(fit.fit_train_importance, "__defaults__", (tmp_path,))
	logs = []
	factory = IdsEvaluatorFactory(logs.append)
	assert factory.connectivity_prior(_Dataset(), IdsEvaluatorSettings.from_params({})) is None and not logs
	on = IdsEvaluatorSettings.from_params({"ids_connectivity_prior": "rf_importance_train", "seed": 20421})
	prior = factory.connectivity_prior(_Dataset(), on)
	assert prior.total_input_bits == 40 and prior.seed == 20421 and prior.mode == "rf_importance_train"
	line = [m for m in logs if "[PRIOR] ids_connectivity_prior" in m][0]
	assert "scope=train" in line and "top-10" in line and "entropy" in line and "b7=" in line
	shuf = factory.connectivity_prior(_Dataset(), IdsEvaluatorSettings.from_params(
		{"ids_connectivity_prior": "rf_importance_train_shuffled", "seed": 20421}))
	assert sorted(shuf.weights) == sorted(prior.weights) and shuf.weights != prior.weights


# ---------------------------------------------------------------- the Rust sampler from Python

def test_rust_sampler_first_bits_follow_the_weights():
	prior = _support_prior()
	w = np.array(prior.weights)[list(SUPPORT)]
	p = w / w.sum()
	n = 40_000
	conns = prior.generate([1] * n, 97)
	counts = np.bincount(np.asarray(conns) - SUPPORT.start, minlength=len(SUPPORT))
	chi = float((((counts - p * n) ** 2) / (p * n)).sum())
	assert _in_support(conns) and chi < CHI2_DF31_P001, f"chi2 {chi:.1f}"


def test_rust_sampler_neurons_distinct_and_seed_deterministic():
	prior = _support_prior()
	bits = [20] * 50
	a = prior.generate(bits, 5)
	assert a == prior.generate(bits, 5) and a != prior.generate(bits, 6)
	assert _in_support(a) and _distinct_per_neuron(bits, a)
	assert prior.draw_one(list(range(96, 127)), 3) == 127, "the only support bit left"


def test_width_mismatch_is_refused():
	from wnn.ram.genome import generate_connections
	with pytest.raises(ValueError, match="covers 128 bits"):
		generate_connections([8], 64, 1, _support_prior())


# ---------------------------------------------------------------- creators

def _arch_config(prior):
	from wnn.ram.strategies.connectivity.architecture_config import ArchitectureConfig
	return ArchitectureConfig(num_clusters=2, min_bits=4, max_bits=30, min_neurons=5, max_neurons=40,
		optimize_bits=True, optimize_neurons=True, default_bits=8, default_neurons=10,
		total_input_bits=TIB, connectivity_prior=prior)


def _ga(prior, seed=11):
	from wnn.ram.strategies.connectivity.architecture_ga import ArchitectureGAStrategy
	from wnn.ram.strategies.connectivity.framework import GAConfig
	return ArchitectureGAStrategy(arch_config=_arch_config(prior), ga_config=GAConfig(population_size=4), seed=seed)


def test_ga_random_genomes_and_immigrants_draw_from_the_prior():
	ga = _ga(_support_prior())
	pop = [ga.create_random_genome() for _ in range(4)] + [ga.create_immigrant([])]
	for g in pop:
		assert _in_support(g.connections) and _distinct_per_neuron(g.bits_per_neuron, g.connections)


@pytest.mark.parametrize("phase", ["NEURONS", "BITS", "CONNECTIONS", "JOINT"])
def test_python_mutate_fallback_draws_fresh_bits_from_the_prior(phase):
	from wnn.ram.genome import ClusterGenome
	from wnn.ram.strategies.connectivity.adaptive_cluster import AdaptiveClusterConfig
	from wnn.ram.strategies.optimization_dimension import PhaseType
	parent = ClusterGenome([10] * 30, [15, 15], [i % 40 for i in range(300)])   # wired to [0, 40) only
	cfg = AdaptiveClusterConfig(min_bits=4, max_bits=30, min_neurons=5, max_neurons=40)
	rng = random.Random(3)
	fresh = 0
	for _ in range(30):
		child = parent.mutate(PhaseType[phase], 0.5, cfg, TIB, rng, _support_prior())
		assert all(c < 40 or c in SUPPORT for c in child.connections), "a fresh bit escaped the prior"
		fresh += sum(c in SUPPORT for c in child.connections)
	assert fresh > 0


def test_grid_genomes_draw_from_the_prior_and_off_is_unchanged():
	from wnn.ram.genome import generate_connections
	from wnn.ram.strategies.connectivity.grid_search import GridSearchConfig, GridSearchStrategy
	prior = _support_prior()
	on = GridSearchStrategy(GridSearchConfig(num_clusters=2, total_input_bits=TIB, connectivity_prior=prior), seed=9)
	g = on._create_genome(20, 16)
	assert _in_support(g.connections) and _distinct_per_neuron(g.bits_per_neuron, g.connections)
	off = GridSearchStrategy(GridSearchConfig(num_clusters=2, total_input_bits=TIB), seed=9)._create_genome(20, 16)
	expect = generate_connections([16] * 40, TIB, random.Random(9).randint(0, 2**63))
	assert off.connections == expect, "off grid genome = the original single uniform draw"
