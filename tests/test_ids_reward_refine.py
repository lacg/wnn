"""ids_cell_trainer="reward_refine" (WNN-15 b, worker ABI 36): the cost-aware reward-write
refinement pass after the supervised write.

- the params resolve strictly; ids_rw_* without the trainer are refused as inert; the pass is
  REFUSED outside its plumbed scope (streaming, hierarchical, neuron cache, a mode other than
  QUAD_WEIGHTED / BINARY, genesis phases);
- the test-cache key is byte-identical when off and pins the resolved config when on;
- off: the Rust cache is never touched; on: the K-fold fitness and the test route (shared cache)
  are refined, deterministically.

The rule's own proofs (materialize round trip, thread invariance, duplicate neurons, CPU/GPU
parity, cache-level flag-off identity) are pure Rust: accelerator/ids_learn/tests.rs.
Run: PYTHONPATH=src/wnn:src python -m pytest tests/test_ids_reward_refine.py -q
"""
import pytest

from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
from wnn.ram.experiments.ids_param_resolution import (
	require_reward_refine_phase, resolve_cell_trainer, resolve_reward_refine,
)
from wnn.ram.experiments.params import KNOWN_PARAMS
from wnn.ram.experiments.test_cache_key import build_test_cache_key
from wnn.ram.strategies.learn import RewardRefineConfig


def _abi() -> int:
	try:
		import ram_accelerator
		return int(getattr(ram_accelerator, "ABI_VERSION", 0))
	except ImportError:
		return 0


needs_abi36 = pytest.mark.skipif(_abi() < 36, reason="needs ram_accelerator ABI >= 36")
ON = {"ids_cell_trainer": "reward_refine"}
RW_KEYS = {"ids_cell_trainer", "ids_rw_cost", "ids_rw_iterations", "ids_rw_pairs", "ids_rw_rows", "ids_rw_eps",
	"ids_rw_kappa", "ids_rw_w_scale", "ids_rw_w_max", "ids_rw_write_cap", "ids_rw_seed"}


# ---------------------------------------------------------------- params


def test_params_are_registered():
	assert RW_KEYS <= KNOWN_PARAMS


@pytest.mark.parametrize("params", [{}, {"ids_cell_trainer": None}, {"ids_cell_trainer": "supervised"}])
def test_off(params):
	assert resolve_cell_trainer(params) == "supervised"
	assert resolve_reward_refine(params) is None


def test_on_defaults_and_seed():
	cfg = resolve_reward_refine({**ON, "seed": 9})
	assert cfg == RewardRefineConfig(cost=None, seed=9)
	assert cfg.cost_matrix(2) == [0.0, 1.0, 1.0, 0.0]
	assert cfg.cost_matrix(3) == [0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]


def test_on_knobs():
	cfg = resolve_reward_refine({**ON, "ids_rw_cost": [0, 1, 5, 0], "ids_rw_iterations": 2, "ids_rw_eps": 0.1,
		"ids_rw_write_cap": 0.05, "ids_rw_seed": 3})
	assert cfg.cost == (0.0, 1.0, 5.0, 0.0) and cfg.iterations == 2 and cfg.eps == 0.1
	assert cfg.write_cap == 0.05 and cfg.seed == 3


@pytest.mark.parametrize("params, match", [
	({"ids_cell_trainer": "rl"}, "expected one of"),
	({"ids_rw_cost": [0, 1, 1, 0]}, "no effect without"),
	({"ids_cell_trainer": "supervised", "ids_rw_iterations": 2}, "no effect without"),
	({**ON, "ids_rw_cost": [0, 1, 1]}, "not a K x K"),
	({**ON, "ids_rw_cost": "0,1,1,0"}, "flat K x K list"),
	({**ON, "ids_rw_iterations": 1.5}, "expected int"),
	({**ON, "ids_rw_eps": True}, "expected float"),
	({**ON, "memory_mode": "TERNARY"}, "QUAD_WEIGHTED or BINARY"),
	({**ON, "ids_classification": "hierarchical"}, "hierarchical"),
	({**ON, "ids_streaming": True}, "ids_streaming"),
	({**ON, "ids_neuron_cache": True}, "ids_neuron_cache"),
])
def test_refused(params, match):
	with pytest.raises(ValueError, match=match):
		resolve_reward_refine(params)


def test_genesis_phase_refused_only_when_on():
	require_reward_refine_phase({}, "Neurogenesis", True)
	require_reward_refine_phase(ON, "GA Neurons", False)
	with pytest.raises(ValueError, match="genesis"):
		require_reward_refine_phase(ON, "Neurogenesis", True)


def test_settings_carry_the_config():
	assert IdsEvaluatorSettings.from_params({}).reward_refine is None
	assert IdsEvaluatorSettings.from_params({**ON, "seed": 4}).reward_refine == RewardRefineConfig(cost=None, seed=4)


def test_test_cache_key():
	base = {"ids_dataset": "unsw-nb15", "seed": 7}
	off = build_test_cache_key(base, True)
	assert build_test_cache_key({**base, "ids_cell_trainer": "supervised"}, True) == off
	assert "rw=" not in off
	on = build_test_cache_key({**base, **ON}, True)
	assert on != off and "rw=" in on
	assert build_test_cache_key({**base, **ON, "ids_rw_cost": [0, 1, 5, 0]}, True) != on


# ---------------------------------------------------------------- wheel


@pytest.fixture(autouse=True)
def _order_independent_training(monkeypatch):
	monkeypatch.setenv("WNN_ORDER_INDEPENDENT_TRAIN", "1")


@pytest.fixture(scope="module")
def ds():
	from tests.test_ids_ga_knobs_e2e import _dataset
	return _dataset(n_train=1500, n_test=200)


def _evaluator(ds, refine, reuse_cache=None, **overrides):
	from wnn.ram.architecture.ids_evaluator import IDSEvaluator
	args = dict(classification="binary", num_parts=5, k_folds=5, seed=11, single_cluster=True, memory_mode=2,
		neuron_sample_rate=1.0, reward_refine=refine, reuse_cache=reuse_cache)
	return IDSEvaluator(ds, **{**args, **overrides})


def _genomes(ev, n=3, seed=1):
	import numpy as np
	from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
	rng = np.random.default_rng(seed)
	bits = [6, 6, 8, 14, 6, 8]
	return [ClusterGenome(bits_per_neuron=list(bits), neurons_per_cluster=[len(bits)],
		connections=rng.integers(0, ev.total_input_bits, size=sum(bits)).tolist()) for _ in range(n)]


def _rows(metrics):
	return [(m.ce, m.acc, m.f1, m.fpr) for m in metrics]


REFINE = RewardRefineConfig(cost=(0.0, 1.0, 5.0, 0.0), iterations=2, n_pairs=8, rows_per_episode=64, eps=0.1,
	kappa=1, write_cap=0.05, seed=5)


@needs_abi36
def test_off_never_reaches_rust(ds):
	assert _evaluator(ds, None)._cache.reward_refine() is None


@needs_abi36
def test_on_reaches_the_kfold_fitness_and_the_test_route(ds):
	off, on, again = _evaluator(ds, None), _evaluator(ds, REFINE), _evaluator(ds, REFINE)
	cfg = on._cache.reward_refine()
	assert cfg[0] == [0.0, 1.0, 5.0, 0.0] and cfg[1:4] == (2, 8, 64)
	want_off = _rows(off.evaluate_batch(_genomes(off)))
	got_on = _rows(on.evaluate_batch(_genomes(on)))
	assert got_on == _rows(again.evaluate_batch(_genomes(again))), "refined K-fold fitness is deterministic"
	assert got_on != want_off, "the refinement reached the K-fold fitness"
	# The test evaluator shares the optimizer's Rust cache (M2): it trains the same refinement.
	test_on = _evaluator(ds, REFINE, reuse_cache=on._cache, num_parts=1, k_folds=1)
	test_off = _evaluator(ds, None, reuse_cache=off._cache, num_parts=1, k_folds=1)
	g = _genomes(test_on)[0]
	assert test_on.evaluate_at_thresholds(g, [0.5]) != test_off.evaluate_at_thresholds(g, [0.5])


@needs_abi36
def test_rust_refuses_a_bad_cost(ds):
	with pytest.raises(ValueError, match="ids_rw_cost"):
		_evaluator(ds, RewardRefineConfig(cost=(0.0, 1.0, 1.0)))
