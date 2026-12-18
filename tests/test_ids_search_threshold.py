"""ids_search_threshold (IDS-98 fix 2, worker ABI 37): where the single-cluster K-fold
GA fitness puts each genome's decision threshold. "train_calib" (default) = today's
train-fold sweep (fitness-weighted when weights are set), bit-identical; "heldout_f1opt"
= the F1-optimal threshold (F1 only) on the fold's held-out scores. Pinned here:
  - registry / resolution / scope refusals / test-cache key / factory routing (pure Python);
  - through the real wheel (ABI >= 37): the setter, its refusals, and the non-K-fold
    search call refusing the rule.
The Rust twins (flag-off ABI-36 pins, F1-optimum, CPU/Metal parity):
ids98_search_threshold_tests.rs + adaptive::search_threshold::tests.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "wnn"))

from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
from wnn.ram.experiments.ids_param_resolution import require_search_threshold_phase, resolve_search_threshold
from wnn.ram.experiments.params import KNOWN_PARAMS
from wnn.ram.experiments.test_cache_key import build_test_cache_key


def _abi() -> int:
	try:
		import ram_accelerator
		return int(getattr(ram_accelerator, "ABI_VERSION", 0))
	except ImportError:
		return 0


needs_abi37 = pytest.mark.skipif(_abi() < 37, reason="needs ram_accelerator ABI >= 37")
KFOLD = {"ids_classification": "binary", "ids_single_cluster": True, "ids_k_folds": 5, "ids_num_parts": 5}
HELD = {**KFOLD, "ids_search_threshold": "heldout_f1opt"}


# ---- params / resolution (pure Python) ---------------------------------------

def test_registered():
	assert "ids_search_threshold" in KNOWN_PARAMS


@pytest.mark.parametrize("params, want", [({}, "train_calib"), ({"ids_search_threshold": None}, "train_calib"),
	({"ids_search_threshold": "train_calib"}, "train_calib"), (HELD, "heldout_f1opt")])
def test_resolution(params, want):
	assert resolve_search_threshold(params) == want
	assert IdsEvaluatorSettings.from_params(params).search_threshold == want


@pytest.mark.parametrize("value", ["val_cal", "heldout", "", 1, True])
def test_bad_values_raise(value):
	with pytest.raises(ValueError, match="expected one of"):
		resolve_search_threshold({**KFOLD, "ids_search_threshold": value})


@pytest.mark.parametrize("extra, why", [
	({"ids_single_cluster": False}, "single-cluster"),
	({"ids_classification": "multi"}, "single-cluster"),
	({"ids_classification": "hierarchical"}, "single-cluster"),
	({"ids_k_folds": 1, "ids_num_parts": 1}, "ids_k_folds > 1"),
	({"ids_offspring_folds": "phase", "ids_kfold_per_gen": 1}, "ids_offspring_folds='all'"),
	({"ids_streaming": True}, "ids_streaming"),
	({"ids_calib_sample": 200_000}, "ids_calib_sample"),
])
def test_out_of_scope_flows_refuse_heldout_f1opt(extra, why):
	with pytest.raises(ValueError, match=why):
		resolve_search_threshold({**HELD, **extra})
	assert resolve_search_threshold({**KFOLD, **extra, "ids_search_threshold": "train_calib"}) == "train_calib"


def test_genesis_phases_refused_only_under_the_rule():
	with pytest.raises(ValueError, match="genesis"):
		require_search_threshold_phase(HELD, "Synaptogenesis", adaptation=True)
	require_search_threshold_phase(HELD, "GA Neurons", adaptation=False)
	require_search_threshold_phase(KFOLD, "Synaptogenesis", adaptation=True)


def test_test_cache_key_ignores_it():
	base = {**KFOLD, "ids_dataset": "cicids2017"}
	assert build_test_cache_key(base, True) == build_test_cache_key({**base, "ids_search_threshold": "heldout_f1opt"}, True)


def test_reaches_the_optimizer_only(monkeypatch):
	"""A SEARCH knob: the optimizer evaluator gets it; the test evaluator (which shares the
	optimizer's Rust cache) is built with the default and so never calls the setter."""
	import wnn.ids
	import wnn.ram.architecture.ids_evaluator as ids_evaluator
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory

	class _Dataset:
		y_train_binary = [0, 1] * 4
		y_test_binary = [0, 1] * 2
		X_train = type("M", (), {"shape": (8, 24), "__len__": lambda s: 8})()
		X_test = type("M", (), {"shape": (4, 24), "__len__": lambda s: 4})()

	class _Evaluator:
		def __init__(self, **args):
			self.args = args
			self._cache = object()

		def set_fitness_weights(self, *w):
			pass

	monkeypatch.setattr(wnn.ids, "load_ids_dataset", lambda name, **a: _Dataset())
	monkeypatch.setattr(ids_evaluator, "IDSEvaluator", _Evaluator)
	optimizer, test = IdsEvaluatorFactory(lambda m: None).create(dict(HELD))
	assert optimizer.args["search_threshold"] == "heldout_f1opt"
	assert test.args["search_threshold"] == "train_calib"


# ---- through the wheel ---------------------------------------------------------

TIB = 24


def _cache(single_cluster: bool = True):
	import ram_accelerator
	rng = np.random.default_rng(98)

	def part(n):
		x = rng.integers(0, 2, size=(n, TIB), dtype=np.uint8)
		y = (x[:, 0] & x[:, 1]).astype(np.int64)
		return np.ascontiguousarray(np.packbits(x, axis=1).ravel()), [int(v) for v in y]
	(xt, yt), (xe, ye) = part(600), part(200)
	cache = ram_accelerator.IDSCacheWrapper.new_from_numpy(
		train_features=xt, train_labels=yt, eval_features=xe, eval_labels=ye, num_classes=2,
		total_features=TIB, num_parts=5, num_negatives=1, seed=42, single_cluster=single_cluster,
	)
	cache.set_memory_mode(0, 42)
	return cache


@needs_abi37
def test_wheel_setter_and_refusals():
	cache = _cache()
	assert cache.search_threshold() == "train_calib"
	cache.set_search_threshold("heldout_f1opt")
	assert cache.search_threshold() == "heldout_f1opt"
	bits, neurons, conns = [8] * 4, [4], [(n * 5 + k * 3) % TIB for n in range(4) for k in range(8)]
	cache.evaluate_genomes_kfold_hybrid(bits, neurons, conns, 1, 0, 0.0, 1.0, 0)
	with pytest.raises(ValueError, match="K-fold fitness only"):
		cache.evaluate_genomes_hybrid(bits, neurons, conns, 1, 0, 0.0, 1.0, 0)
	with pytest.raises(ValueError, match="expected"):
		cache.set_search_threshold("val_cal")
	with pytest.raises(ValueError, match="single-cluster"):
		_cache(single_cluster=False).set_search_threshold("heldout_f1opt")
	cache.set_search_threshold("train_calib")
	cache.evaluate_genomes_hybrid(bits, neurons, conns, 1, 0, 0.0, 1.0, 0)
