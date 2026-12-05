"""CTRL-120: GAConfig.dedupe_population / phased_ga --ga-dedupe-population.

A toy Lamarckian GA driven through the REAL GenericGAStrategy.optimize() loop:

  * the genome's fingerprint includes its cells (as RecurrentArchGenome's does);
  * a child inherits its parent's cells, and mutation is often a no-op;
  * evaluation WRITES BACK cells that depend on the architecture only (the converged
    training state), so two genomes of one architecture end with the same fingerprint.

That is the flown path: the batch dedup in _build_viable_population compares PRE-
evaluation fingerprints of the offspring batch only, never against the elites, and the
mu+lambda pool is truncated with no identity check -> the carried population holds
twins (hover l2bnmp s3 NEURONS#1 == NEURONS#2).

  * off (default): the loop is the legacy one — the golden digest was recorded on the
    pre-CTRL-120 tree (1ce30a6b) and twins DO appear (the reproduction);
  * on: no generation's carried population (nor the final one) holds two genomes with
    the same fingerprint, and the population keeps its size;
  * the helpers and the phased_ga flag plumbing (config, provenance, checkpoint meta).

Needs a worker wheel exporting counter_rng_draw_u64 (the template's per-gen seeds).
"""

import hashlib
from types import SimpleNamespace

import pytest

from wnn.ram.metrics import IDSMetrics as Metrics
from wnn.ram.strategies.connectivity.framework.configs import GAConfig
from wnn.ram.strategies.connectivity.generic_ga import GenericGAStrategy
from wnn.ram.strategies.connectivity.population_dedupe import distinct_entries, identities
from wnn.ram.strategies.phased import PhaseCheckpoint

GENES, VALUES, POP = 6, 3, 12
# Flag-off fingerprint of the toy run below, recorded on the pre-CTRL-120 tree
# (git 1ce30a6b, generic_ga.py without the dedupe hooks): history + final population.
GOLDEN_OFF = "3c4ec5c5f36138c2"


def _needs_counter_rng():
	import ram_accelerator
	if not hasattr(ram_accelerator, "counter_rng_draw_u64"):
		pytest.skip("installed worker wheel predates counter_rng exports (ABI < 14)")


class LamarckGenome:
	def __init__(self, arch, cells=None):
		self.arch = tuple(arch)
		self.cells = cells

	def fingerprint(self):
		return self.arch if self.cells is None else self.arch + (self.cells,)


def _train_cells(arch) -> tuple:
	"""The converged write-back: a function of the architecture only."""
	return ("trained",) + tuple(arch)


def _metrics(g: LamarckGenome) -> Metrics:
	err = sum((v - 1) ** 2 for v in g.arch) / GENES
	return Metrics(ce=float(err), acc=float(sum(v == 1 for v in g.arch)) / GENES)


def lamarckian_batch_eval(genomes, min_accuracy=0.0, generation=None, total_generations=None):
	for g in genomes:
		g.cells = _train_cells(g.arch)      # write-back re-stamps the fingerprint
	return [_metrics(g) for g in genomes]


class LamarckGA(GenericGAStrategy):
	"""Children inherit cells; mutation is a no-op unless a gene draw fires."""

	@property
	def name(self) -> str:
		return "ToyGA-Lamarck"

	def clone_genome(self, g):
		return LamarckGenome(g.arch, g.cells)

	def mutate_genome(self, g, rate):
		arch = [self._rng.randrange(VALUES) if self._rng.random() < rate else v for v in g.arch]
		return LamarckGenome(arch, g.cells)

	def crossover_genomes(self, p1, p2):
		arch = [a if self._rng.random() < 0.5 else b for a, b in zip(p1.arch, p2.arch)]
		return LamarckGenome(arch, p1.cells)

	def create_random_genome(self):
		return LamarckGenome([self._rng.randrange(VALUES) for _ in range(GENES)])


class PopulationRecorder:
	"""Checkpoint-manager stand-in: records every generation's carried population."""

	def __init__(self):
		self.populations = []

	def maybe_save(self, generation, ckpt):
		self.populations.append(list(ckpt.final_population))

	def save(self, ckpt):
		self.populations.append(list(ckpt.final_population))


class RecordingGA(LamarckGA):
	def _build_checkpoint(self, generation, genomes, ctx, complete):
		return PhaseCheckpoint(phase_key="toy", phase_name=self.name, strategy_type="GA",
		                       best_genome=None,
		                       final_population=[g.fingerprint() for g in genomes])


def _config(dedupe: bool) -> GAConfig:
	cfg = GAConfig(population_size=POP, generations=8, patience=50, check_interval=2,
	               mutation_rate=0.1, elitism_pct=0.25)
	if dedupe:
		cfg.dedupe_population = True
	return cfg


def _initial_population():
	import random
	r = random.Random(7)
	return [LamarckGenome([r.randrange(VALUES) for _ in range(GENES)]) for _ in range(POP)]


def _run(dedupe: bool):
	ga = RecordingGA(_config(dedupe), seed=11)
	ga._checkpoint_mgr = PopulationRecorder()
	res = ga.optimize(initial_population=_initial_population(),
	                  batch_evaluate_fn=lamarckian_batch_eval)
	return ga, res


def _twins(fps) -> int:
	return len(fps) - len(set(fps))


def run_digest(res) -> str:
	body = repr([(it, round(f, 9)) for it, f in res.history])
	body += repr([g.fingerprint() for g in res.final_population])
	return hashlib.sha256(body.encode()).hexdigest()[:16]


# ---- flag off: legacy loop, and the reproduction ---------------------------------

def test_off_is_the_legacy_loop():
	_needs_counter_rng()
	_, res = _run(dedupe=False)
	assert run_digest(res) == GOLDEN_OFF


def test_off_reproduces_carried_twins():
	"""The bug: a no-op child of an elite (or two same-arch children) converge on
	write-back and BOTH survive truncation."""
	_needs_counter_rng()
	ga, res = _run(dedupe=False)
	per_gen = [_twins(p) for p in ga._checkpoint_mgr.populations]
	assert max(per_gen) > 0
	assert _twins([g.fingerprint() for g in res.final_population]) > 0


# ---- flag on: no twins, size kept ---------------------------------------------------

def test_on_carries_no_twins_and_keeps_size():
	"""Sizes match the flag-off run generation for generation (the adaptive scaler
	escalates this toy 12 -> 13 in both), so dedupe never shrinks the population."""
	_needs_counter_rng()
	ga_off, _ = _run(dedupe=False)
	ga, res = _run(dedupe=True)
	sizes = [len(p) for p in ga._checkpoint_mgr.populations]
	assert sizes and sizes == [len(p) for p in ga_off._checkpoint_mgr.populations]
	assert all(_twins(p) == 0 for p in ga._checkpoint_mgr.populations)
	final = [g.fingerprint() for g in res.final_population]
	assert _twins(final) == 0 and len(final) == ga.config.population_size


# ---- helpers ------------------------------------------------------------------------

def test_distinct_entries_keeps_first_in_order():
	a, a2, b = LamarckGenome([1, 1]), LamarckGenome([1, 1]), LamarckGenome([2, 2])
	kept, dropped = distinct_entries([(a, "elite"), (b, "x"), (a2, "offspring")])
	assert [m for _, m in kept] == ["elite", "x"] and dropped == 1


def test_distinct_entries_against_seen_and_no_fingerprint():
	class Bare:
		pass
	a = LamarckGenome([1])
	seen = identities([(a, None)])
	kept, dropped = distinct_entries([(LamarckGenome([1]), 1), (Bare(), 2), (Bare(), 3)], seen)
	assert [m for _, m in kept] == [2, 3] and dropped == 1


# ---- phased_ga plumbing ---------------------------------------------------------------

def test_phased_ga_flag_plumbing():
	from wnn.control.ga_dedupe_population import (ga_dedupe_meta, ga_dedupe_token,
	                                              validate_ga_dedupe_population)
	from wnn.control.phased_ga import build_arg_parser
	from wnn.control.provenance import ControllerProvenance
	ap = build_arg_parser()
	off = ap.parse_args([])
	on = ap.parse_args(["--ga-dedupe-population", "on"])
	assert off.ga_dedupe_population == "off" and on.ga_dedupe_population == "on"
	validate_ga_dedupe_population(on)
	assert ga_dedupe_meta(off) == {} and ga_dedupe_token(off) == ""
	assert ga_dedupe_meta(on) == {"ga_dedupe_population": "on"} and ga_dedupe_token(on) == "on"
	with pytest.raises(SystemExit):
		validate_ga_dedupe_population(SimpleNamespace(ga_dedupe_population="maybe"))
	base = dict(wheel="w", abi=1, wheel_sha256="s", git="g", fitness_pools="p", motor_lag="m",
	            obs_pwm="o", train_asym="t", arch="a", recorder="r", neuro="n", rf="rf",
	            calib="c", drop="d", write="w", label="l", abp="b", select="s", train_ic="i")
	assert "ga_dedupe" not in ControllerProvenance(**base).line()
	assert " ga_dedupe=on fitness_pools=p" in ControllerProvenance(**base, ga_dedupe="on").line()


def test_build_ga_config_sets_field():
	from wnn.control.phased_ga import _build_ga_config, build_arg_parser
	ap = build_arg_parser()
	assert _build_ga_config(ap.parse_args([]), 3, 2).dedupe_population is False
	on = ap.parse_args(["--ga-dedupe-population", "on"])
	assert _build_ga_config(on, 3, 2).dedupe_population is True


def test_known_param_registered():
	from wnn.ram.experiments.params import KNOWN_PARAMS
	assert "controller_ga_dedupe_population" in KNOWN_PARAMS


def test_short_pool_is_topped_up_with_fresh_distinct_offspring():
	"""A pool the dedup leaves below population_size is refilled with fresh evaluated
	offspring (themselves deduped against the pool), never with a twin."""
	ga = LamarckGA(_config(dedupe=True), seed=3)
	twin = [(LamarckGenome([0] * GENES, "c"), _metrics(LamarckGenome([0] * GENES)))] * POP
	calls = []

	def fresh(population, n_needed, threshold, generation):
		calls.append(n_needed)
		start = len(calls) * 100
		return [(LamarckGenome([start + i] + [0] * (GENES - 1), "c"), Metrics(ce=1.0, acc=0.0))
		        for i in range(n_needed)] + [twin[0]]
	ga._generate_offspring = fresh
	pool = ga._distinct_pool(list(twin), [], 0.0, 0)
	fps = [g.fingerprint() for g, _ in pool]
	assert len(pool) == POP and _twins(fps) == 0 and calls == [POP - 1]
