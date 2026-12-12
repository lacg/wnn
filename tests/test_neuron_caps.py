"""max_neurons_per_cluster: flow-param validation, the per-cluster grid shapes,
the worker -> ExperimentConfig round trip and the tracker config of a capped
grid cell. The Rust clamp itself is pinned in cargo test (ram_core
neighbor_search_cap_tests.rs / neuron_budget_tests.rs)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ram_accelerator = pytest.importorskip("ram_accelerator")

from wnn.ram.experiments.experiment import Experiment, ExperimentConfig, ExperimentType  # noqa: E402
from wnn.ram.experiments.params import KNOWN_PARAMS, validate_flow_params  # noqa: E402
from wnn.ram.experiments.worker import FlowWorker, _max_neurons_per_cluster_param  # noqa: E402
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome  # noqa: E402
from wnn.ram.strategies.connectivity.architecture_config import ArchitectureConfig  # noqa: E402
from wnn.ram.strategies.connectivity.grid_search import GridSearchConfig, GridSearchStrategy, _IDSPoint, _neurons_label  # noqa: E402
from wnn.ram.strategies.connectivity.neuron_caps import (  # noqa: E402
	cap_bounds, fit_genome, level_shape, parse_caps, rust_search_args, validate_caps)

HAS_RUST_CAPS = hasattr(ram_accelerator, "neuron_cap_fit_genome")
needs_new_wheel = pytest.mark.skipif(not HAS_RUST_CAPS, reason="needs a worker wheel with neuron_cap_fit_genome")

# Flow 7639's shape: binary, 80 bits fixed, neurons 5..500 -> the worker's derived grid.
FLOW_7639 = {"architecture_type": "ids", "min_bits": 80, "max_bits": 80, "min_neurons": 5, "max_neurons": 500}
DERIVED_GRID = [5, 100, 200, 300, 400, 500]


# ---- registry / defaults -------------------------------------------------------

def test_param_is_registered_and_defaults_to_none():
	assert "max_neurons_per_cluster" in KNOWN_PARAMS
	assert validate_flow_params({"max_neurons_per_cluster": [500, 250]}) == []
	assert ExperimentConfig(name="t", experiment_type=ExperimentType.GA).max_neurons_per_cluster is None
	assert ArchitectureConfig(num_clusters=2).max_neurons_per_cluster is None
	assert GridSearchConfig(num_clusters=2).max_neurons_per_cluster is None
	assert rust_search_args(None) == {}
	assert cap_bounds(None, 5) is None


# ---- validation ----------------------------------------------------------------

@pytest.mark.parametrize("raw", [500, "500,250", [], [500, 250.5], [500, "250"], [500, True], [500, 0], [500, -1], {"0": 500}])
def test_parse_refuses_anything_but_a_list_of_positive_ints(raw):
	with pytest.raises(ValueError, match="max_neurons_per_cluster"):
		parse_caps(raw)


def test_parse_accepts_lists_and_none():
	assert parse_caps(None) is None
	assert parse_caps([500, 250]) == [500, 250]
	assert parse_caps((250, 500)) == [250, 500]


@pytest.mark.parametrize("caps,why", [
	([500], "1 caps for 2 clusters"),
	([500, 250, 100], "3 caps for 2 clusters"),
	([500, 4], "cap 4 < min_neurons 5"),
	([400, 250], "must equal max_neurons"),
	([600, 250], "must equal max_neurons"),
])
def test_validate_refuses_bad_caps(caps, why):
	with pytest.raises(ValueError, match=why):
		validate_caps(caps, num_clusters=2, min_neurons=5, max_neurons=500)


def test_validate_accepts_good_caps_and_none():
	for caps in (None, [500, 250], [250, 500], [500, 500], [500, 5]):
		validate_caps(caps, num_clusters=2, min_neurons=5, max_neurons=500)


@pytest.mark.parametrize("clash", [{"neurons_grid": [50, 100]}, {"ids_tier_sizing": True},
                                   {"stage_neurons_grid": [[5, 10]]}, {"tiered_neurons_grid": [20, 30]}])
def test_worker_refuses_caps_next_to_an_explicit_grid_or_tier_sizing(clash):
	with pytest.raises(ValueError, match="cannot be combined"):
		_max_neurons_per_cluster_param({"max_neurons_per_cluster": [500, 250], **clash})
	assert _max_neurons_per_cluster_param(clash) is None


class _LogOnly:
	def __init__(self):
		self.lines = []

	def log(self, msg):
		self.lines.append(msg)


def test_experiment_validates_against_the_phase_and_refuses_adaptation():
	cfg = ExperimentConfig(name="t", experiment_type=ExperimentType.GA, max_neurons_per_cluster=[500, 250])
	host = _LogOnly()
	assert Experiment._neuron_caps(host, cfg, 2, 5, 500, False) == [500, 250]
	assert any("[500, 250]" in line for line in host.lines)
	with pytest.raises(ValueError, match="2 caps for 3 clusters"):
		Experiment._neuron_caps(host, cfg, 3, 5, 500, False)
	with pytest.raises(ValueError, match="cap 250 < min_neurons 300"):
		Experiment._neuron_caps(host, cfg, 2, 300, 500, False)
	with pytest.raises(NotImplementedError):
		Experiment._neuron_caps(host, cfg, 2, 5, 500, True)
	unset = ExperimentConfig(name="t", experiment_type=ExperimentType.GA)
	assert Experiment._neuron_caps(host, unset, 2, 5, 500, True) is None


# ---- grid shapes ---------------------------------------------------------------

def test_level_shapes_for_asymmetric_caps():
	shapes = [level_shape(level, [500, 250], 5) for level in DERIVED_GRID]
	assert shapes == [[5, 5], [100, 50], [200, 100], [300, 150], [400, 200], [500, 250]]
	mirrored = [level_shape(level, [250, 500], 5) for level in DERIVED_GRID]
	assert mirrored == [list(reversed(s)) for s in shapes]


@pytest.mark.parametrize("mn,mx", [(5, 500), (5, 300), (10, 250), (5, 50), (1, 15)])
def test_equal_caps_reproduce_the_uniform_levels(mn, mx):
	step = max(10, round((mx - mn) / 6 / 50) * 50) or 50            # worker.py's derived neurons grid
	grid = [mn] + list(range(((mn // step) + 1) * step, mx, step)) + [mx]
	for clusters in (1, 2, 5):
		assert [level_shape(level, [mx] * clusters, mn) for level in grid] == [[level] * clusters for level in grid]


def test_level_shape_never_leaves_the_band():
	for level in range(5, 501):
		shape = level_shape(level, [500, 250, 7], 5)
		assert shape[0] == level and 5 <= shape[1] <= 250 and 5 <= shape[2] <= 7


def _grid(caps, total=None, clusters=2, bits=(80,)):
	cfg = GridSearchConfig(num_clusters=clusters, neurons_grid=list(DERIVED_GRID), bits_grid=list(bits),
	                       total_input_bits=128, max_neurons_total=total, max_neurons_per_cluster=caps, min_neurons=5)
	return GridSearchStrategy(cfg, seed=1), cfg


def _cells(caps, total=None, bits=(80,)):
	s, cfg = _grid(caps, total, bits=bits)
	logs = []
	s._log = logs.append
	core_points = [_IDSPoint(n, b, g) for n, b, g in s._build_config_list(cfg, None)]
	genomes = [p.genome if p.genome is not None else s._create_genome(p.neurons, p.bits) for p in core_points]
	return s, core_points, genomes, logs


@pytest.mark.parametrize("caps", [[500, 250], [250, 500]])
def test_grid_reaches_the_asymmetric_corner(caps):
	_, points, genomes, _ = _cells(caps)
	assert [p.neurons for p in points] == DERIVED_GRID
	assert [g.neurons_per_cluster for g in genomes] == [level_shape(level, caps, 5) for level in DERIVED_GRID]
	assert genomes[-1].neurons_per_cluster == caps and genomes[0].neurons_per_cluster == [5, 5]
	for g in genomes:
		assert set(g.bits_per_neuron) == {80} and len(g.bits_per_neuron) == sum(g.neurons_per_cluster)
		assert len(g.connections) == 80 * sum(g.neurons_per_cluster)


def test_grid_with_equal_caps_is_todays_uniform_grid():
	_, _, capped, _ = _cells([500, 500], bits=(64, 80))
	_, _, uniform, _ = _cells(None, bits=(64, 80))
	assert [(g.neurons_per_cluster, g.bits_per_neuron) for g in capped] == \
	       [(g.neurons_per_cluster, g.bits_per_neuron) for g in uniform]
	# Same RNG draws in the same order -> the very same connections.
	assert [g.connections for g in capped] == [g.connections for g in uniform]


def test_grid_excludes_capped_levels_over_the_total_loudly():
	_, _, genomes, logs = _cells([500, 250], total=450)
	assert [g.neurons_per_cluster for g in genomes] == [[5, 5], [100, 50], [200, 100], [300, 150]]
	assert sum("EXCLUDED level" in line for line in logs) == 2
	s, cfg = _grid([500, 250], total=5)
	with pytest.raises(RuntimeError, match="0 configs"):
		s._build_config_list(cfg, None)


def test_grid_variant_keeps_the_capped_shape():
	from wnn.ram.strategies.connectivity.grid_search import _IDSGridSearchCore
	s, points, genomes, _ = _cells([500, 250])
	core = _IDSGridSearchCore.__new__(_IDSGridSearchCore)
	core._s = s
	variant = core._make_variant(points[-1])
	assert variant.neurons_per_cluster == [500, 250]
	assert variant.connections != genomes[-1].connections


def test_tracker_config_and_log_label_show_every_cluster():
	s, _, genomes, _ = _cells([500, 250])
	config = s._genome_to_config(genomes[-1])
	if config is not None:
		assert [(t.start_cluster, t.end_cluster, t.neurons, t.bits) for t in config.tiers] == [(0, 1, 500, 80), (1, 2, 250, 80)]
		assert config.total_neurons == 750
	assert _neurons_label(genomes[-1]) == "500/250"
	uniform = ClusterGenome(bits_per_neuron=[8] * 20, neurons_per_cluster=[10, 10])
	assert _neurons_label(uniform) == " 10"


# ---- flow config_json -> worker -> ExperimentConfig ------------------------------

def _build(params: dict) -> list:
	worker = FlowWorker.__new__(FlowWorker)
	worker._log = lambda _msg: None
	rows = [{"name": "Grid Search", "phase_type": "grid_search", "experiment_type": "grid_search"},
	        {"name": "GA Neurons", "phase_type": "ga_neurons", "fitness_calculator": "harmonic_rank",
	         "fitness_weight_ce": 1.0, "fitness_weight_acc": 1.0, "population_size": 50, "max_iterations": 250}]
	return worker._build_experiment_configs(rows, dict(FLOW_7639, **params), 2)


@pytest.mark.parametrize("caps", [[500, 250], [250, 500]])
def test_flow_params_round_trip_into_every_experiment_config(caps):
	import json
	params = json.loads(json.dumps({"max_neurons_per_cluster": caps, "max_neurons_total": 600}))  # WNN-12 phase 2: flows.config_json round trip
	grid, ga = _build(params)
	assert grid.max_neurons_per_cluster == caps and ga.max_neurons_per_cluster == caps
	assert grid.neurons_grid == DERIVED_GRID
	assert (ga.bitwise_max_neurons, ga.bitwise_min_neurons, ga.max_neurons_total) == (500, 5, 600)


def test_flow_without_the_param_is_unchanged():
	grid, ga = _build({})
	assert grid.max_neurons_per_cluster is None and ga.max_neurons_per_cluster is None
	assert grid.neurons_grid == DERIVED_GRID


def test_flow_with_caps_and_an_explicit_grid_is_refused_at_ingestion():
	with pytest.raises(ValueError, match="cannot be combined"):
		_build({"max_neurons_per_cluster": [500, 250], "neurons_grid": [100, 200]})
	with pytest.raises(ValueError, match="not a positive integer"):
		_build({"max_neurons_per_cluster": [500, 250.5]})


# ---- fitting genomes Python already holds ----------------------------------------

def _genome(neurons: list[int], bits: int = 2) -> ClusterGenome:
	total = sum(neurons)
	return ClusterGenome(bits_per_neuron=[bits] * total, neurons_per_cluster=list(neurons),
	                     connections=list(range(total * bits)))


def test_fit_returns_the_same_object_when_inside_caps_and_budget():
	g = _genome([4, 2])
	assert fit_genome(g, [4, 2], None, 1) is g
	assert fit_genome(g, [4, 2], 6, 1) is g
	assert fit_genome(g, None, None, 1) is g


@needs_new_wheel
def test_fit_cuts_to_the_caps_then_to_the_total():
	g = _genome([4, 4])
	cut = fit_genome(g, [4, 2], None, 1)
	assert cut.neurons_per_cluster == [4, 2]
	assert cut.connections == list(range(8)) + [8, 9, 10, 11]
	both = fit_genome(_genome([9, 9]), [6, 3], 6, 1)
	assert both.neurons_per_cluster == [4, 2]
	assert rust_search_args([500, 250]) == {"max_neurons_per_cluster": [500, 250]}


@pytest.mark.skipif(HAS_RUST_CAPS, reason="only meaningful on a wheel that predates the caps")
def test_a_wheel_without_the_caps_is_refused_loudly():
	with pytest.raises(RuntimeError, match="neuron_cap_fit_genome"):
		fit_genome(_genome([4, 4]), [4, 2], None, 1)
	with pytest.raises(RuntimeError, match="neuron_cap_fit_genome"):
		rust_search_args([500, 250])
