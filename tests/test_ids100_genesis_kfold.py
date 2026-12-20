"""IDS-100 (worker ABI 39): the genesis phases (synaptogenesis / neurogenesis / axonogenesis)
are scored by K-fold cross-validation on the 80 % TRAIN partition, like grid / GA / TS.

Before ABI 39 the genesis evaluation trained one train subset and scored the eval (TEST)
partition, so the test set drove genesis selection. Here, end to end through the wheel and the
real AdaptationStrategy: poisoning the test partition (and adding a val partition) leaves the
whole genesis phase — every iteration's ranking, the final population, its metrics — unchanged,
under both ids_search_threshold rules. The Rust proofs (shared scorer identity, per-fold
isolation, CPU/Metal parity) live in accelerator/ids100_genesis_kfold_tests.rs.
Run: PYTHONPATH=src/wnn:src python -m pytest tests/test_ids100_genesis_kfold.py -q
"""
import numpy as np
import pytest


def _abi() -> int:
	try:
		import ram_accelerator
		return int(getattr(ram_accelerator, "ABI_VERSION", 0))
	except ImportError:
		return 0


needs_abi39 = pytest.mark.skipif(_abi() < 39, reason="needs the ABI-39 worker wheel (IDS-100)")


@pytest.fixture(autouse=True)
def _order_independent_training(monkeypatch):
	monkeypatch.setenv("WNN_ORDER_INDEPENDENT_TRAIN", "1")


def _dataset(poison_test: bool):
	"""The e2e synthetic dataset; poisoned = test features shuffled, labels flipped, plus a val set."""
	from tests.test_ids_ga_knobs_e2e import _dataset as base
	from wnn.ids.encoded_array import InMemoryEncoded
	ds = base(n_train=1500, n_test=300)
	if not poison_test:
		return ds
	rng = np.random.default_rng(99)
	x_test = np.asarray(ds.X_test[:])
	x_bad = rng.permutation(x_test, axis=1)
	ds.X_test = InMemoryEncoded(x_bad, total_bits=ds.X_test.total_bits)
	ds.y_test_binary = 1 - ds.y_test_binary
	ds.y_test_multi = ds.y_test_binary.copy()
	ds.X_val = InMemoryEncoded(x_bad[:100], total_bits=ds.X_test.total_bits)
	ds.y_val_binary = ds.y_test_binary[:100].copy()
	ds.y_val_multi = ds.y_val_binary.copy()
	return ds


def _evaluator(ds, rule: str, k_folds: int = 5):
	from wnn.ram.architecture.ids_evaluator import IDSEvaluator
	return IDSEvaluator(ds, classification="binary", num_parts=k_folds, k_folds=k_folds, seed=11, single_cluster=True,
		memory_mode=2, neuron_sample_rate=1.0, search_threshold=rule)


def _population(ev, n=4, seed=1):
	from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
	rng = np.random.default_rng(seed)
	bits = [6, 6, 8, 10, 6, 8, 7, 9]
	return [ClusterGenome(bits_per_neuron=list(bits), neurons_per_cluster=[len(bits)],
		connections=rng.integers(0, ev.total_input_bits, size=sum(bits)).tolist()) for _ in range(n)]


def _phase(ev, mode: str):
	"""Three iterations of the real AdaptationStrategy on `ev`."""
	from wnn.ram.strategies.connectivity.adaptation import AdaptationConfig, AdaptationStrategy
	cfg = AdaptationConfig(num_clusters=1, min_bits=4, max_bits=12, min_neurons=3, max_neurons=12,
		total_input_bits=ev.total_input_bits, adaptation_mode=mode, iterations=3, population_size=4, patience=10,
		fitness_weight_f1=1.0)
	return AdaptationStrategy(cfg, seed=5, cached_evaluator=ev).optimize(initial_population=_population(ev))


def _snapshot(result):
	return [(g.bits_per_neuron, g.neurons_per_cluster, g.connections, m.ce, m.acc, m.f1, m.fpr)
		for g, m in zip(result.final_population, result.population_metrics)]


@needs_abi39
@pytest.mark.parametrize("rule", ["train_calib", "heldout_f1opt"])
@pytest.mark.parametrize("mode", ["synaptogenesis", "neurogenesis", "axonogenesis"])
def test_poisoned_test_partition_leaves_the_genesis_phase_unchanged(rule, mode):
	clean_ev, poisoned_ev = _evaluator(_dataset(False), rule), _evaluator(_dataset(True), rule)
	assert _test_scores(clean_ev) != _test_scores(poisoned_ev), "the poison must change test-partition scores"
	clean_result = _phase(clean_ev, mode)
	initial = [(g.bits_per_neuron, g.connections) for g in _population(clean_ev)]
	assert [(g.bits_per_neuron, g.connections) for g in clean_result.final_population] != initial, \
		f"{mode}: genesis never adapted — the test would prove nothing"
	assert _snapshot(clean_result) == _snapshot(_phase(poisoned_ev, mode)), \
		f"{mode}/{rule}: the test (or val) partition reached genesis selection"


def _test_scores(ev):
	"""Full train -> TEST partition scores of the first genome (the route genesis used to take)."""
	from wnn.accel import flatten_genomes
	b, n, c = flatten_genomes(_population(ev)[:1])
	return ev._cache.evaluate_genomes_full_hybrid(b, n, c, 1, 0.5, 1.0, 0)


@needs_abi39
def test_genesis_fitness_is_the_kfold_mean_when_inactive():
	"""Warmup beyond the generation = no pass applied: the genesis score is the plain K-fold CV
	mean of evaluate_batch (the shared scorer), and the threshold slot is carried."""
	from wnn.ram.architecture.base_evaluator import AdaptationConfig as EvalAdapt
	ds = _dataset(False)
	plain, genesis = _evaluator(ds, "train_calib"), _evaluator(ds, "train_calib")
	want = plain.evaluate_batch(_population(plain))
	genesis._adapt_config = EvalAdapt(synaptogenesis_enabled=True, warmup_generations=1000)
	pop = _population(genesis)
	got = genesis.evaluate_batch(pop)
	assert [(m.ce, m.acc, m.f1, m.fpr, m.threshold) for m in got] == [(m.ce, m.acc, m.f1, m.fpr, m.threshold) for m in want]
	assert [g.threshold for g in pop] == [m.threshold for m in want]


@needs_abi39
def test_genesis_without_kfold_is_refused():
	from wnn.ram.architecture.base_evaluator import AdaptationConfig as EvalAdapt
	ev = _evaluator(_dataset(False), "train_calib", k_folds=1)
	ev._adapt_config = EvalAdapt(synaptogenesis_enabled=True, warmup_generations=0)
	with pytest.raises(ValueError, match="K-fold"):
		ev.evaluate_batch(_population(ev))
