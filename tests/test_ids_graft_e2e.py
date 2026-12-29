"""IDS-86 focused graft end to end on fixtures (real Rust training, tiny dataset).

- no leak: fold k's pools are fitted on the other folds' rows only (label flips in fold k's
  held-out rows leave pools_k unchanged and move the other folds' pools);
- the per-fold-genome K-fold mean with the same genome in every fold IS the K-fold mean;
- the search is deterministic, the coarse_fine schedule finds a synthetic fine optimum without
  re-evaluating a candidate, the relative CV-FPR gate and the parsimony rule hold in the search;
- a completed source flow loads read-only and pairs with its GA rows; the GRAFT experiment
  writes init + final test rows (5 genome types, 7 threshold modes), label-preserving.

Run: PYTHONPATH=src python -m pytest tests/test_ids_graft_e2e.py -q
"""

import json

import numpy as np
import pytest
from wnn.io import research_yaml as ry

ram_accelerator = pytest.importorskip("ram_accelerator")
if getattr(ram_accelerator, "ABI_VERSION", 0) < 33:
	pytest.skip("worker wheel predates the graft surface (ABI < 33)", allow_module_level=True)

from tests import ids_graft_fixtures as F  # noqa: E402
from wnn.ids.separating_bit_selector import SeparatingBitSelector  # noqa: E402
from wnn.ram.genome import ClusterGenome  # noqa: E402
from wnn.ram.metrics import GenomeType, IDSMetrics  # noqa: E402
from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft, GraftPool, GraftReplaceRule  # noqa: E402
from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate as C  # noqa: E402
from wnn.ram.strategies.connectivity.graft_fold_genomes import GraftFoldGenomes  # noqa: E402
from wnn.ram.strategies.connectivity.graft_strategy import GraftStrategy  # noqa: E402

DESIR = dict(weight_ce=0.1, weight_acc=0.2, weight_f1=0.35, weight_fpr=0.35, aggregation="desirability")


@pytest.fixture(autouse=True)
def _oi(monkeypatch):
	monkeypatch.setenv("WNN_ORDER_INDEPENDENT_TRAIN", "1")


@pytest.fixture(scope="module")
def ds():
	return F.dataset()


@pytest.fixture(scope="module")
def evs(ds):
	import os
	os.environ["WNN_ORDER_INDEPENDENT_TRAIN"] = "1"
	return F.evaluators(ds, F.settings())


def _calc():
	from wnn.ram.fitness.FitnessCalculatorHarmonicRank import FitnessCalculatorHarmonicRank
	return FitnessCalculatorHarmonicRank(**DESIR)


# ------------------------------------------------------------------ no leak

def test_fold_rows_are_the_rust_partition(evs):
	opt, _ = evs
	parts = [set(opt.train_fold_rows(k).tolist()) for k in range(5)]
	assert set().union(*parts) == set(range(opt.num_train_rows)) and sum(map(len, parts)) == opt.num_train_rows
	for k in range(5):
		assert set(opt.fold_training_rows(k).tolist()).isdisjoint(parts[k])


def test_pools_never_see_the_held_out_fold(ds, evs):
	import dataclasses
	opt, _ = evs
	sel = SeparatingBitSelector(F.strata_map(), ds)
	k = 2
	held = opt.train_fold_rows(k)
	flipped_multi = ds.y_train_multi.copy()
	flipped_multi[held] = np.where(flipped_multi[held] == 1, 0, np.where(flipped_multi[held] == 0, 1, flipped_multi[held]))
	flipped = dataclasses.replace(ds, y_train_multi=flipped_multi, y_train_binary=(flipped_multi > 0).astype(np.int64))
	sel2 = SeparatingBitSelector(F.strata_map(), flipped)
	rows_k = opt.fold_training_rows(k)
	assert sel.pools(rows_k) == sel2.pools(rows_k), "fold k's pools ignore fold k's held-out labels"
	moved = [j for j in range(5) if j != k and sel.pools(opt.fold_training_rows(j)) != sel2.pools(opt.fold_training_rows(j))]
	assert moved, "the other folds' pools DO see those rows"


# ------------------------------------------------------------------ per-fold mean == K-fold mean

def test_per_fold_mean_with_equal_folds_is_the_kfold_mean(ds, evs):
	from wnn.accel import flatten_genomes
	opt, _ = evs
	g = F.genome(ds.X_train.total_bits)
	g2 = F.genome(ds.X_train.total_bits, seed=4)
	sets = [GraftFoldGenomes(C.baseline(2), tuple(range(5)), (x,) * 5) for x in (g, g2)]
	got = opt.evaluate_per_fold_mean(sets)
	b, n, c = flatten_genomes([g, g2])
	want = opt._cache.evaluate_genomes_kfold_mean_hybrid(b, n, c, 2, list(range(5)), opt._empty_value, opt._neuron_sample_rate, 0)
	for (mean, per_fold), w in zip(got, want):
		assert (mean.ce, mean.acc, mean.f1, mean.fpr, mean.threshold) == tuple(w[:5]), "bit for bit"
		assert len(per_fold) == 5
	for j in range(5):
		one = opt._cache.evaluate_genomes_kfold_hybrid(b, n, c, 2, j, opt._empty_value, opt._neuron_sample_rate, 0)
		assert (got[0][1][j].f1, got[1][1][j].fpr) == (one[0][2], one[1][3])


# ------------------------------------------------------------------ search on real Rust

def _strategy(opt, s, tmp_path=None):
	return GraftStrategy(opt, _calc(), s, lambda m: None, lambda p, e: [], None, tmp_path)


def _sources(ds, opt):
	g, g2 = F.genome(ds.X_train.total_bits), F.genome(ds.X_train.total_bits, seed=4)
	m = opt.evaluate_batch([g, g2])
	return [(g, [GenomeType.BEST_F1, GenomeType.BEST_FITNESS], m[0]), (g2, [GenomeType.BEST_CE], m[1])]


def test_search_is_deterministic_and_label_preserving(ds, evs, tmp_path):
	opt, _ = evs
	s = F.settings()
	a = _strategy(opt, s).graft_sources(_sources(ds, opt))
	b = _strategy(opt, s).graft_sources(_sources(ds, opt))
	assert a.provenance["sources"] == b.provenance["sources"], "same CV table and winners"
	assert [t for _, t, _ in a.typed_selection] == [GenomeType.BEST_F1, GenomeType.BEST_FITNESS, GenomeType.BEST_CE]
	table = a.provenance["sources"]["best_f1"]["table"]
	assert len(table) == len(C.grid(s.widths, s.qs)) and table[0]["label"] == "base"
	assert all(len(r["per_fold"]) == 5 for r in table)
	assert set(a.provenance["pools_all"]) == {"S", "T"}
	# resume: a finished source loads its partial file, same winner, no re-search
	c = _strategy(opt, s, tmp_path).graft_sources(_sources(ds, opt))
	files = [p.name for p in ry.glob(tmp_path, "graft_src_*.yaml")]
	assert len(files) == 2
	d = _strategy(opt, s, tmp_path).graft_sources(_sources(ds, opt))
	assert c.provenance["sources"] == d.provenance["sources"] == a.provenance["sources"]


def test_a_shared_source_is_searched_once():
	from wnn.ram.experiments.experiment import Experiment

	class Stub:
		graft_paired_hashes = None
		log = staticmethod(lambda m: None)
		_compute_genome_hash = Experiment._compute_genome_hash
		_check_graft_pairing = Experiment._check_graft_pairing

		def _select_test_genomes(self, pop, evals, calc):
			return [(pop[0], t, evals[0]) for t in (GenomeType.BEST_CE, GenomeType.BEST_ACC, GenomeType.BEST_F1)] + \
				[(pop[1], GenomeType.BEST_FPR, evals[1]), (pop[0], GenomeType.BEST_FITNESS, evals[0])]
	g = ClusterGenome(bits_per_neuron=[2, 2], neurons_per_cluster=[1, 1], connections=[0, 1, 2, 3])
	g2 = ClusterGenome(bits_per_neuron=[2, 2], neurons_per_cluster=[1, 1], connections=[0, 1, 2, 4])
	m = IDSMetrics(ce=0.1, acc=0.9, f1=0.9, fpr=0.01)
	out = Experiment._graft_sources(Stub(), [g, g2], [m, m], None)
	assert [(src is g, [t.value for t in types]) for src, types, _ in out] == [
		(True, ["best_ce", "best_acc", "best_f1", "best_fitness"]), (False, ["best_fpr"])]
	stub = Stub()
	stub.graft_paired_hashes = {"best_f1": "deadbeefdeadbeef"}
	with pytest.raises(ValueError, match="do not pair"):
		Experiment._graft_sources(stub, [g, g2], [m, m], None)


# ------------------------------------------------------------------ schedule + gate on a synthetic surface

class SyntheticEvaluator:
	"""Deterministic CV metrics as a function of the candidate (no training): S peaks at
	W=104, q=40; per-fold spread is tiny and common to all candidates. Records every
	candidate it is asked to evaluate."""

	k_folds = 5
	num_train_rows = 10

	def __init__(self, graft, fpr_of=None, flat=False):
		self.focused_graft = graft
		self.graft_selector = _FakeSelector()
		self.seen: list = []
		self._fpr_of = fpr_of or (lambda c: 0.01)
		self._flat = flat

	def fold_training_rows(self, k):
		return np.arange(10)

	def evaluate_per_fold_mean(self, sets):
		out = []
		for fs in sets:
			c = fs.candidate
			self.seen.append(c)
			w, q = c.widths[0], c.qs[0]
			f1 = 0.90 if (c.is_baseline or self._flat) else 0.92 - ((w - 104) / 400) ** 2 - ((q - 40) / 300) ** 2
			per = [IDSMetrics(ce=0.3, acc=0.95, f1=f1 + d, fpr=self._fpr_of(c)) for d in (-2e-4, -1e-4, 0, 1e-4, 2e-4)]
			out.append((IDSMetrics(ce=0.3, acc=0.95, f1=f1, fpr=self._fpr_of(c)), per))
		return out


class _FakeSelector:
	from wnn.ids.separating_bit_selector import SeparatingBitRule as _R
	rule = _R.RFGAIN80_V1
	pool_hash = staticmethod(SeparatingBitSelector.pool_hash)

	def pools(self, rows):
		return (frozenset(range(300)), frozenset(range(300)))


def _synthetic(s, **kw):
	graft = FocusedGraft(("S", "T"), tuple(range(300, 314)), 400, 2, GraftPool.FOCUSED, GraftReplaceRule.RANDOM_LASTCOPY_V1, 7)
	ev = SyntheticEvaluator(graft, **kw)
	rng = np.random.default_rng(1)
	g = ClusterGenome(bits_per_neuron=[8] * 200, neurons_per_cluster=[100, 100],
		connections=[int(x) for x in rng.integers(0, 400, 1600)])
	strat = GraftStrategy(ev, _calc(), s, lambda m: None, lambda p, e: [], None, None)
	return ev, strat, g


def _winner(strat, g):
	res = strat.graft_sources([(g, [GenomeType.BEST_F1], None)])
	return res.provenance["sources"]["best_f1"]["chosen"], res


def test_coarse_fine_finds_the_fine_optimum_without_re_evaluation():
	s = F.settings(search="coarse_fine", select="argmax", widths=((80, 160), (80,)), qs=((0, 16, 32, 64), (0,)),
		coarse_widths=((80, 120, 160), (80,)), refine=(True, False), fine_step=8, fine_radius=3)
	ev, strat, g = _synthetic(s)
	chosen, _ = _winner(strat, g)
	assert chosen == {"widths": [104, 0], "qs": [40, 0]}
	assert len(ev.seen) == len(set(ev.seen)), "no candidate evaluated twice"
	coarse = len(C.grid(s.coarse_widths, s.qs))
	assert coarse < len(ev.seen) <= coarse + 48
	ev2, strat2, _ = _synthetic(s)
	assert _winner(strat2, g)[0] == chosen and ev2.seen == ev.seen, "deterministic"


def test_grid_gate_and_parsimony_in_the_search():
	s = F.settings(select="argmax", widths=((96, 104, 112), (80,)), qs=((0, 40), (0,)))
	# the true optimum (104, 40) breaks the FPR bound: it can never win.
	breaks = lambda c: 0.02 if c.widths[0] == 104 else 0.01
	_, strat, g = _synthetic(s, fpr_of=breaks)
	assert _winner(strat, g)[0]["widths"][0] in (96, 112)
	# a flat surface (every graft ties the baseline within the fold spread): no graft.
	for select in ("one_se", "one_sd"):
		_, strat, g = _synthetic(F.settings(select=select, widths=((96, 104), (80,)), qs=((0, 40), (0,))), flat=True)
		assert _winner(strat, g)[0] == {"widths": [0, 0], "qs": [0, 0]}



def _small_cluster_genome(small: int = 30, big: int = 100):
	rng = np.random.default_rng(2)
	return ClusterGenome(bits_per_neuron=[8] * (small + big), neurons_per_cluster=[small, big],
		connections=[int(x) for x in rng.integers(0, 400, 8 * (small + big))])


def test_b2a_infeasible_sq_is_skipped_not_refused():
	"""IDS-87 B2-a: Σq >= the smallest cluster -> skipped for that source (never evaluated, never
	picked); the old code raised in victims() and failed the flow."""
	import dataclasses
	s = F.settings(search="coarse_fine", select="argmax", widths=((80, 160), (80,)), qs=((0, 16, 32, 64), (0, 16)),
		coarse_widths=((80, 120, 160), (80,)), refine=(True, False), fine_step=8, fine_radius=3)
	ev, strat, _ = _synthetic(s)
	g = _small_cluster_genome(small=30)
	chosen, _ = _winner(strat, g)
	assert ev.seen and all(c.total_q < 30 for c in ev.seen), "no candidate with Σq >= 30 is scored"
	assert any(c.is_baseline for c in ev.seen)
	assert sum(chosen["qs"]) < 30
	# B1-a: with a separate width step, W moves by 2 and q still by 8 in the fine pass
	s2 = dataclasses.replace(s, fine_step_w=2)
	ev2, strat2, g2 = _synthetic(s2)
	_winner(strat2, g2)
	fine_ws = {c.widths[0] for c in ev2.seen if c.qs[0] and c.widths[0] not in (80, 120, 160)}
	fine_qs = {c.qs[0] for c in ev2.seen if c.qs[0]}
	w_grid = {min(max(c + 2 * j, 80), 160) for c in (80, 120, 160) for j in range(-3, 4)}
	assert fine_ws and fine_ws <= w_grid, (fine_ws, w_grid)
	assert fine_qs <= {16, 24, 32, 40, 48, 56, 64}


def test_b2a_is_a_no_op_when_every_cluster_is_larger():
	"""IDS-86 regression: clusters larger than every Σq -> the same candidates, in the same order,
	and the same pick as without the filter."""
	s = F.settings(search="coarse_fine", select="argmax", widths=((80, 160), (80,)), qs=((0, 16, 32, 64), (0,)),
		coarse_widths=((80, 120, 160), (80,)), refine=(True, False), fine_step=8, fine_radius=3)
	ev, strat, g = _synthetic(s)
	chosen, _ = _winner(strat, g)
	ev_off, strat_off, _ = _synthetic(s)
	strat_off._feasible_q = lambda genome, cands: cands   # the pre-IDS-87 behaviour
	assert _winner(strat_off, g)[0] == chosen == {"widths": [104, 0], "qs": [40, 0]}
	assert ev_off.seen == ev.seen

# ------------------------------------------------------------------ completed source flow

class FakeClient:
	"""The dashboard GETs the loader uses + create_test_summary capture (no DB)."""

	def __init__(self, flow, experiments, summaries):
		self.flow, self.experiments, self.summaries, self.written = flow, experiments, summaries, []

	def get_flow(self, flow_id):
		return self.flow

	def list_flow_experiments(self, flow_id):
		return self.experiments

	def get_flow_test_summaries(self, flow_id):
		return self.summaries

	def check_cached_test_summary(self, genome_hash, scope):
		return None

	def create_test_summary(self, **kw):
		self.written.append(kw)
		return {}

	def __getattr__(self, name):  # every other dashboard call: a no-op
		return lambda *a, **k: None


def _source_checkpoint(tmp_path, name, pop, metrics):
	from wnn.ram.experiments.experiment import ExperimentResult
	from wnn.ram.experiments.flow_dir_name import flow_dir_name
	res = ExperimentResult(experiment_name="GA Neurons", strategy_type="GA", initial_fitness=1.0, final_fitness=0.5,
		final_accuracy=0.9, improvement_percent=1.0, iterations_run=3, best_genome=pop[0], final_population=pop,
		final_threshold=None, elapsed_seconds=1.0)
	d = tmp_path / flow_dir_name(name) / "exp_01"
	d.mkdir(parents=True)
	ry.dump({"phase_result": res.to_phase_result().serialize(), "_metadata": {},
		"population_metrics": [m.to_dict() for m in metrics]}, d / "ga_neurons.yaml.gz")


def _source_flow(ds, opt, tmp_path, params):
	from wnn.ram.experiments.experiment import Experiment
	pop = [F.genome(ds.X_train.total_bits, seed=k) for k in range(4)]
	metrics = opt.evaluate_batch(pop)
	name = "SRC-unswr-E-r1"
	_source_checkpoint(tmp_path, name, pop, metrics)
	from wnn.ram.experiments.experiment import ExperimentConfig, ExperimentType
	cfg = ExperimentConfig(name="x", experiment_type=ExperimentType.GA)
	exp = Experiment(cfg, opt, lambda m: None)
	picks = exp._select_test_genomes(pop, metrics, exp._fitness_calculator(_desir_cfg(), None))
	summaries = [{"experiment_id": 17062, "test_point": "final", "genome_type": t.value,
		"genome_hash": exp._compute_genome_hash(g)} for g, t, _ in picks]
	exps = [{"id": 17061, "phase_type": "grid_search", "status": "completed", "sequence_order": 0},
		{"id": 17062, "phase_type": "ga_neurons", "status": "completed", "sequence_order": 1}]
	flow = {"id": 1, "name": name, "status": "completed", "config": {"params": params}}
	return FakeClient(flow, exps, summaries), pop


def _desir_cfg():
	from wnn.ram.experiments.experiment import ExperimentConfig, ExperimentType
	from wnn.ram.fitness import FitnessCalculatorType
	return ExperimentConfig(name="Focused Graft (K-fold search)", experiment_type=ExperimentType.GRAFT,
		architecture_type="ids", phase_type="graft", fitness_calculator_type=FitnessCalculatorType.HARMONIC_RANK,
		fitness_weight_ce=0.1, fitness_weight_acc=0.2, fitness_weight_f1=0.35, fitness_weight_fpr=0.35,
		fitness_aggregation="desirability")


SRC_PARAMS = {"ids_dataset": "unsw-nb15", "seed": 1, "max_bits": 8}


def test_source_loader_reads_and_refuses(ds, evs, tmp_path):
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	opt, _ = evs
	client, pop = _source_flow(ds, opt, tmp_path, SRC_PARAMS)
	src = GraftSourceLoader(client, tmp_path, print).load(1, {**SRC_PARAMS, "ids_graft_strata_map": "strata_v1"})
	assert src.experiment_id == 17062 and len(src.population) == 4 and set(src.paired_hashes) >= {"best_f1"}
	for mutate, match in ((lambda c: c.flow.update(status="running"), "not completed"),
			(lambda c: c.flow["config"]["params"].update(seed=2), "params differ"),
			(lambda c: c.experiments.pop(), "no completed GA"),
			(lambda c: c.summaries.clear(), "no GA 'final'")):
		c2, _ = _source_flow(ds, opt, tmp_path / match.replace(" ", "_"), dict(SRC_PARAMS))
		mutate(c2)
		with pytest.raises(ValueError, match=match):
			GraftSourceLoader(c2, tmp_path / match.replace(" ", "_"), print).load(1, dict(SRC_PARAMS))
	with pytest.raises(ValueError, match="no finished-phase checkpoint"):
		GraftSourceLoader(client, tmp_path / "nowhere", print).load(1, dict(SRC_PARAMS))


def test_source_loader_skips_the_ga_mid_run_file(ds, evs, tmp_path):
	"""IDS-104: a real GA folder also holds the GA's mid-run state, which sorts first and has no phase result."""
	from wnn.ram.experiments.flow_dir_name import flow_dir_name
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	opt, _ = evs
	client, _ = _source_flow(ds, opt, tmp_path, SRC_PARAMS)
	folder = tmp_path / flow_dir_name(client.flow["name"]) / "exp_01"
	ry.dump({"generation": 2, "population": []}, folder / "ga_checkpoint_ga.yaml.gz")
	assert [f.name for f in ry.glob(folder, "*.yaml.gz")] == ["ga_checkpoint_ga.yaml.gz", "ga_neurons.yaml.gz"]
	src = GraftSourceLoader(client, tmp_path, print).load(1, dict(SRC_PARAMS))
	assert src.checkpoint_path.endswith("ga_neurons.yaml.gz") and len(src.population) == 4


def test_graft_experiment_from_a_completed_source(ds, evs, tmp_path):
	"""The GRAFT experiment on a completed source: init rows = the source's GA winners (paired
	hashes), final rows = the refit grafts, 5 genome types x 7 threshold modes, label-preserving."""
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	opt, test = evs
	client, pop = _source_flow(ds, opt, tmp_path, SRC_PARAMS)
	src = GraftSourceLoader(client, tmp_path, print).load(1, dict(SRC_PARAMS))
	s = F.settings()
	opt.set_focused_graft(F.graft_for(ds, s), SeparatingBitSelector(F.strata_map(), ds), s)
	exp = Experiment(_desir_cfg(), opt, print, checkpoint_dir=tmp_path / "exp_00", dashboard_client=client,
		experiment_id=99, full_evaluator=test)
	exp.graft_paired_hashes = src.paired_hashes
	res = exp.run(initial_genome=src.best_genome, initial_population=src.population, initial_evals=src.metrics)
	rows = {(r["test_point"], r["genome_type"]): r for r in client.written}
	types = [t.value for t in (GenomeType.BEST_CE, GenomeType.BEST_ACC, GenomeType.BEST_F1, GenomeType.BEST_FPR, GenomeType.BEST_FITNESS)]
	assert {(p, t) for p in ("init", "final") for t in types} <= set(rows)
	for t in types:
		assert rows[("init", t)]["genome_hash"] == src.paired_hashes[t], "init = the source's GA rows"
		modes = ry.loads(rows[("final", t)]["threshold_metadata"])
		assert len(modes.get("modes", modes)) >= 7
		chosen = res.graft_provenance["sources"][t]
		if chosen["label"] == "base":
			assert rows[("final", t)]["genome_hash"] == rows[("init", t)]["genome_hash"]
		else:
			assert rows[("final", t)]["genome_hash"] == chosen["refit_hash"]
	assert res.strategy_type == "GRAFT" and res.final_population
	assert (tmp_path / "exp_00").glob("*.yaml.gz")


def test_a_pairing_mismatch_refuses_before_any_test_row(ds, evs, tmp_path):
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	opt, test = evs
	client, _ = _source_flow(ds, opt, tmp_path, SRC_PARAMS)
	src = GraftSourceLoader(client, tmp_path, print).load(1, dict(SRC_PARAMS))
	exp = Experiment(_desir_cfg(), opt, print, dashboard_client=client, experiment_id=99, full_evaluator=test)
	exp.graft_paired_hashes = {**src.paired_hashes, "best_f1": "0000000000000000"}
	with pytest.raises(ValueError, match="do not pair"):
		exp.run(initial_genome=src.best_genome, initial_population=src.population, initial_evals=src.metrics)
	assert client.written == [], "nothing written"
