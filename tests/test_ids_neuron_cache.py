"""ids_neuron_cache (worker ABI 31): the K-fold fitness from cached per-neuron held-out bits.

- the params resolve strictly and are REFUSED outside the proven scope (BINARY +
  vote + 2+ clusters + K-fold + rate < 1; no coverage-aware scoring, fold rotation,
  receptive fields, streaming, hierarchical);
- off: the Rust cache is never touched;
- on: evaluate_batch / evaluate_offspring_batch return EXACTLY the uncached rows
  (cold and warm), and out-of-scope evaluators / genomes raise.

The bit-identity proof itself is pure Rust (accelerator/neuron_cache/neuron_cache_tests.rs,
`cargo test`); the wheel-backed tests here check the Python plumbing reaches it.
Run: PYTHONPATH=src/wnn python -m pytest tests/test_ids_neuron_cache.py -q
"""
import pytest

from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
from wnn.ram.experiments.ids_param_resolution import resolve_neuron_cache, resolve_neuron_cache_gb
from wnn.ram.experiments.params import KNOWN_PARAMS


def _abi() -> int:
	try:
		import ram_accelerator
		return int(getattr(ram_accelerator, "ABI_VERSION", 0))
	except ImportError:
		return 0


needs_abi31 = pytest.mark.skipif(_abi() < 31, reason="needs ram_accelerator ABI >= 31")
SEED = 20421
IN_SCOPE = {"memory_mode": "BINARY", "ids_write_rule": "vote", "ids_vote_share": 0.02, "neuron_sample_rate": 0.25,
	"min_bits": 80, "max_bits": 80, "bits_grid": [80]}


# ---------------------------------------------------------------- params


def test_params_are_registered():
	assert {"ids_neuron_cache", "ids_neuron_cache_gb"} <= KNOWN_PARAMS


@pytest.mark.parametrize("params, want", [({}, False), ({"ids_neuron_cache": None}, False),
	({"ids_neuron_cache": False}, False), ({**IN_SCOPE, "ids_neuron_cache": True}, True)])
def test_resolves(params, want):
	assert resolve_neuron_cache(params) is want


def test_off_resolves_on_any_flow():
	"""Off never validates the scope: every existing flow keeps resolving."""
	assert resolve_neuron_cache({"memory_mode": "QSR", "ids_single_cluster": True, "ids_neuron_cache": False}) is False


@pytest.mark.parametrize("value", ["true", "false", 1, 0])
def test_only_a_real_bool(value):
	with pytest.raises(ValueError, match="expected true or false"):
		resolve_neuron_cache({**IN_SCOPE, "ids_neuron_cache": value})


@pytest.mark.parametrize("override, reason", [
	({"memory_mode": "TERNARY"}, "memory_mode must be BINARY"),
	({"memory_mode": "PLN"}, "memory_mode must be BINARY"),
	({"memory_mode": None, "ids_write_rule": None, "ids_vote_share": None}, "memory_mode must be BINARY"),
	({"ids_write_rule": "lattice", "ids_vote_share": None}, "ids_write_rule must be 'vote'"),
	({"ids_single_cluster": True}, "ids_single_cluster is out of scope"),
	({"ids_classification": "hierarchical"}, "hierarchical classification is not plumbed"),
	({"ids_coverage_aware": True}, "ids_coverage_aware is out of scope"),
	({"ids_fold_rotation": True}, "ids_fold_rotation is out of scope"),
	({"ids_receptive_fields": "family"}, "ids_receptive_fields is out of scope"),
	({"ids_streaming": True}, "ids_streaming is out of scope"),
	({"ids_k_folds": 1, "ids_kfold_per_gen": 1}, "ids_k_folds must be > 1"),
	({"neuron_sample_rate": 1.0}, "neuron_sample_rate must be in"),
])
def test_on_is_refused_out_of_scope(override, reason):
	params = {**IN_SCOPE, "ids_neuron_cache": True, **override}
	with pytest.raises(ValueError, match=reason):
		resolve_neuron_cache(params)
	assert resolve_neuron_cache({**params, "ids_neuron_cache": False}) is False


# ---------------------------------------------------------------- one bit width per flow


def test_fixed_80_bit_blend_cluster_flow_is_allowed():
	"""Flow 7639's shape (the E / E500 fixed-width flows): min_bits == max_bits ==
	80, bits_grid [80], ga_crossover_bits blend_cluster. Widths cannot diverge, so
	the blending crossover (and joint mutation) stay allowed."""
	params = {**IN_SCOPE, "ids_neuron_cache": True, "ga_crossover_bits": "blend_cluster"}
	assert resolve_neuron_cache(params) is True
	assert resolve_neuron_cache({**params, "ga_joint_mutation": True, "ga_crossover_bits": "blend_neuron"}) is True
	assert resolve_neuron_cache({**params, "bits_grid": None}) is True, "no grid = the single min..max width"


@pytest.mark.parametrize("override, reasons", [
	({"min_bits": 64}, ["min_bits=64 != max_bits=80"]),
	({"min_bits": None, "max_bits": None, "bits_grid": None}, ["min_bits=4 != max_bits=24", "dense width"]),
	({"bits_grid": [64, 80]}, [r"bits_grid=\[64, 80\] must be the single width"]),
	({"bits_grid": [64]}, [r"bits_grid=\[64\] must be the single width"]),
	({"min_bits": 12, "max_bits": 12, "bits_grid": [12]}, [r"dense width\(s\) \[12\]"]),
	({"min_bits": 16, "ga_joint_mutation": True}, ["min_bits=16 != max_bits=80", "ga_joint_mutation=true mutates bit widths"]),
	({"bits_grid": [70, 80], "ga_crossover_bits": "blend_cluster"},
		["bits_grid=", "ga_crossover_bits='blend_cluster' blends the parents' bit widths"]),
	({"min_bits": 16, "ga_crossover_bits": "blend_neuron"}, ["ga_crossover_bits='blend_neuron'"]),
	({"stage_max_bits": [80, 34]}, ["stage_max_bits="]),
])
def test_on_is_refused_when_bit_widths_can_differ(override, reasons):
	params = {k: v for k, v in {**IN_SCOPE, "ids_neuron_cache": True, **override}.items() if v is not None}
	for reason in reasons:
		with pytest.raises(ValueError, match="ids_neuron_cache=true is refused: .*" + reason):
			resolve_neuron_cache(params)
	assert resolve_neuron_cache({**params, "ids_neuron_cache": False}) is False


def _experiments(params: dict, rows: list) -> list:
	"""flow config_json -> the worker's experiment configs (no training, no wheel call)."""
	from wnn.ram.experiments.worker import FlowWorker
	worker = FlowWorker.__new__(FlowWorker)
	worker._log = lambda _msg: None
	base = {"architecture_type": "ids", "min_neurons": 5, "max_neurons": 500}
	return worker._build_experiment_configs(rows, {**base, **params}, 2)


GRID = {"name": "Grid Search", "phase_type": "grid_search", "experiment_type": "grid_search"}
GA_NEURONS = {"name": "GA Neurons", "phase_type": "ga_neurons", "population_size": 50, "max_iterations": 250}


def test_grid_then_ga_neurons_is_allowed():
	on = {**IN_SCOPE, "ids_neuron_cache": True, "ga_crossover_bits": "blend_cluster"}
	assert len(_experiments(on, [dict(GRID), dict(GA_NEURONS)])) == 2


@pytest.mark.parametrize("row, reason", [
	({"name": "GA Bits", "phase_type": "ga_bits"}, "experiment 'GA Bits' has optimize_bits=true"),
	({"name": "TS Bits", "phase_type": "ts_bits"}, "experiment 'TS Bits' has optimize_bits=true"),
	({"name": "Legacy bits", "experiment_type": "ga", "optimize_bits": True}, "experiment 'Legacy bits' has optimize_bits=true"),
	({"name": "Synapto", "phase_type": "synaptogenesis"}, "experiment 'Synapto' is a genesis / adaptation phase"),
])
def test_bits_and_genesis_experiments_are_refused_at_ingestion(row, reason):
	on = {**IN_SCOPE, "ids_neuron_cache": True}
	with pytest.raises(ValueError, match="ids_neuron_cache=true is refused: " + reason):
		_experiments(on, [dict(GRID), dict(row)])
	off = {k: v for k, v in on.items() if k != "ids_neuron_cache"}
	assert len(_experiments(off, [dict(GRID), dict(row)])) == 2, "off: the same experiments build"


def test_cache_gb_default_and_validation():
	assert resolve_neuron_cache_gb({}) == 4.0
	assert resolve_neuron_cache_gb({**IN_SCOPE, "ids_neuron_cache": True, "ids_neuron_cache_gb": 2}) == 2.0
	with pytest.raises(ValueError, match="no effect without ids_neuron_cache=true"):
		resolve_neuron_cache_gb({"ids_neuron_cache_gb": 2})
	for bad in (0, -1, "4", True):
		with pytest.raises(ValueError, match="positive number of GB"):
			resolve_neuron_cache_gb({**IN_SCOPE, "ids_neuron_cache": True, "ids_neuron_cache_gb": bad})


def test_settings_carry_the_params():
	off = IdsEvaluatorSettings.from_params({})
	assert (off.neuron_cache, off.neuron_cache_gb) == (False, 4.0)
	on = IdsEvaluatorSettings.from_params({**IN_SCOPE, "ids_neuron_cache": True, "ids_neuron_cache_gb": 1.5})
	assert (on.neuron_cache, on.neuron_cache_gb) == (True, 1.5)


def test_not_in_the_test_cache_key():
	"""The cache changes no result, so a test row is shared with the uncached flow."""
	from wnn.ram.experiments.test_cache_key import build_test_cache_key
	base = {**IN_SCOPE, "ids_dataset": "unsw-nb15", "seed": SEED}
	assert build_test_cache_key({**base, "ids_neuron_cache": True, "ids_neuron_cache_gb": 2}, True) == build_test_cache_key(base, True)


# ---------------------------------------------------------------- evaluator (wheel)


@pytest.fixture(scope="module")
def ds():
	from tests.test_ids_ga_knobs_e2e import _dataset
	return _dataset(n_train=2000, n_test=200)


def _evaluator(ds, neuron_cache, **overrides):
	from wnn.ram.architecture.ids_evaluator import IDSEvaluator
	args = dict(classification="binary", num_parts=5, k_folds=5, seed=SEED, single_cluster=False, memory_mode=3,
		write_rule="vote", vote_share=0.02, neuron_sample_rate=0.25, neuron_cache=neuron_cache, neuron_cache_gb=1.0)
	return IDSEvaluator(ds, **{**args, **overrides})


def _genomes(ev, n=4, seed=1, bits=14, neurons=(9, 6)):
	"""Genomes over a small neuron pool: neurons repeat inside and across genomes."""
	import numpy as np
	from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
	rng = np.random.default_rng(seed)
	pool = rng.integers(0, ev.total_input_bits, size=(8, bits))
	total = sum(neurons)
	return [ClusterGenome(bits_per_neuron=[bits] * total, neurons_per_cluster=list(neurons),
		connections=pool[rng.integers(0, len(pool), size=total)].reshape(-1).tolist()) for _ in range(n)]


def _rows(metrics):
	return [(m.ce, m.acc, m.f1, m.fpr) for m in metrics]


@needs_abi31
def test_off_never_reaches_rust(ds):
	ev = _evaluator(ds, False)
	assert ev.neuron_cache is False and ev.neuron_cache_stats() is None
	assert ev._cache.neuron_cache_stats() is None


@needs_abi31
def test_on_is_bit_identical_cold_and_warm(ds):
	off, on = _evaluator(ds, False), _evaluator(ds, True)
	gs = _genomes(off)
	want = _rows(off.evaluate_batch(gs))
	assert _rows(on.evaluate_batch(_genomes(on))) == want, "cold"
	trained = on.neuron_cache_stats()["genomes_trained"]
	assert _rows(on.evaluate_batch(_genomes(on))) == want, "warm"
	assert on.neuron_cache_stats()["genomes_trained"] == trained, "a warm call trains nothing"
	assert _rows(on.evaluate_offspring_batch(_genomes(on), 0)) == _rows(off.evaluate_offspring_batch(gs, 0))


@needs_abi31
@pytest.mark.parametrize("overrides, reason", [
	({"memory_mode": 2, "write_rule": "lattice", "vote_share": None}, "memory_mode"),
	({"write_rule": "lattice", "vote_share": None}, "write rule"),
	({"single_cluster": True}, "single-cluster"),
	({"coverage_aware": True}, "coverage-aware"),
])
def test_on_refuses_an_out_of_scope_evaluator(ds, overrides, reason):
	with pytest.raises(ValueError, match=reason):
		_evaluator(ds, True, **overrides)


@needs_abi31
def test_on_refuses_no_kfold_and_fold_rotation(ds):
	with pytest.raises(ValueError, match="k_folds > 1"):
		_evaluator(ds, True, num_parts=1, k_folds=1)
	with pytest.raises(ValueError, match="ids_fold_rotation"):
		_evaluator(ds, True, fold_rotation=True)


@needs_abi31
def test_on_refuses_an_out_of_scope_genome(ds):
	ev = _evaluator(ds, True)
	with pytest.raises(ValueError, match="dense widths"):
		ev.evaluate_batch(_genomes(ev, bits=8))


def _offspring(ev, population, **kw):
	return ev.search_offspring([(g, 1.0) for g in population], target_count=4, max_attempts=12,
		accuracy_threshold=0.0, min_neurons=3, max_neurons=20, crossover_rate=1.0, seed=SEED, **kw)


@needs_abi31
def test_rust_bred_out_of_scope_offspring_fail_the_call_not_the_process(ds):
	"""The search breeds its own genomes: parents of two widths cross into
	mixed-width children no entry point vetted. That is a ValueError (an ordinary
	Exception the worker's flow handler catches) — not a PanicException."""
	ev = _evaluator(ds, True)
	parents = _genomes(ev, n=2, bits=14) + _genomes(ev, n=2, bits=16, seed=2)
	with pytest.raises(ValueError, match="ids_neuron_cache: genome .* mixes bit widths"):
		_offspring(ev, parents, min_bits=14, max_bits=16)
	# The evaluator still serves in-scope work afterwards.
	same_width = _offspring(ev, _genomes(ev, n=4, bits=14), min_bits=14, max_bits=14)
	assert same_width.genomes and all(len(set(g.bits_per_neuron)) == 1 for g in same_width.genomes)
