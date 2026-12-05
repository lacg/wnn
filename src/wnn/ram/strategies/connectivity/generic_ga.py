"""
GenericGAStrategy — genome-agnostic genetic algorithm on OptimizationTemplate.

Split out of generic_strategies.py (D3, 11/06/2026); that module re-exports
everything, so existing imports keep working.
"""

import logging
import math
import random
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import Callable, Generic, Optional, Sequence, TypeVar, Any

from wnn.ram.fitness import FitnessCalculatorType, FitnessCalculatorFactory

# Optional tracker integration
try:
	from wnn.ram.experiments.tracker import ExperimentTracker, TierConfig, GenomeConfig, GenomeRole
	HAS_TRACKER = True
except ImportError:
	HAS_TRACKER = False
	ExperimentTracker = None
	TierConfig = None
	GenomeConfig = None
	GenomeRole = None

# Generic genome type
T = TypeVar('T')

# Custom TRACE level (below DEBUG)
TRACE = 5
logging.addLevelName(TRACE, "TRACE")

# Framework primitives moved to the framework/ package (D6a, 11/06/2026).
# Re-exported here so existing imports keep working.
from wnn.ram.strategies.connectivity.framework import (
	OptimizationLogger, TRACE, OverfitDetector,
	OptimizerResult, StopReason,
	EarlyStoppingConfig, EarlyStoppingTracker,
	AdaptiveLevel, AdaptiveScalerConfig, AdaptiveScaler,
	ProgressiveThresholdConfig, ProgressiveThreshold,
	OptimizationConfig, GAConfig, TSConfig, SAConfig,
)

# Cycle broken (D6a): the template now imports framework primitives from the
# framework/ package, so this import is no longer circular.
from wnn.ram.strategies.connectivity.optimization_template import OptimizationTemplate
from wnn.ram.strategies.connectivity.population_dedupe import distinct_entries, identities



def _diag_scalar(m) -> float:
	"""Lower-is-better diagnostic scalar: real CE on IDS/LM metrics, -reward on
	ControllerMetrics (which has NO ce field since 05/08/2026). Used for diversity
	spreads and the legacy best_ce tracking slots — never displayed as CE."""
	ce = getattr(m, "ce", None)
	return float(ce) if ce is not None else -float(m.reward)


def _diag_label(m) -> str:
	"""Name of what _diag_scalar actually holds, for logs. The GA is shared by IDS/LM
	and the controller, and only the IDS/LM side has a cross-entropy — calling the
	controller's -reward "CE" is what put a fabricated CE into controller logs
	(metrics were split 05/08/2026; these strings were not)."""
	return "CE" if getattr(m, "ce", None) is not None else "-reward"


def _pos_xy_str(m) -> str:
	"""ABI 32 gen-line tail: `, pos=…m, dx=…m, dy=…m` for a translating controller
	(mean 3-D position error and mean |x|, |y| error). Empty when the metrics carry
	no horizontal components (attitude-only runs, IDS/LM) — lines stay unchanged."""
	dx, dy = getattr(m, "mean_dx_m", None), getattr(m, "mean_dy_m", None)
	if dx is None or dy is None:
		return ""
	pos = getattr(m, "mean_position_error_m", None)
	pos_s = f"{pos:.3f}m" if pos is not None else "—"
	return f", pos={pos_s}, dx={dx:.3f}m, dy={dy:.3f}m"


class GenericGAStrategy(OptimizationTemplate[T]):
	"""
	Generic Genetic Algorithm strategy.

	Subclasses must implement genome operations:
	- clone_genome: Copy a genome
	- mutate_genome: Generate a mutated variant
	- crossover_genomes: Combine two parents
	- create_random_genome: Create a new random genome
	- create_immigrant (optional): fresh genome that follows the live population

	The core GA loop (selection, crossover, mutation, elitism) is implemented here.
	"""

	def __init__(
		self,
		config: Optional[GAConfig] = None,
		seed: Optional[int] = None,
		logger: Optional[Callable[[str], None]] = None,
		log_level: int = logging.DEBUG,
		shutdown_check: Optional[Callable[[], bool]] = None,
	):
		super().__init__(config or GAConfig(), seed=seed, logger=logger, log_level=log_level, shutdown_check=shutdown_check)

	@property
	def config(self) -> GAConfig:
		return self._config

	@property
	def name(self) -> str:
		return "GenericGA"

	# =========================================================================
	# Abstract genome operations - subclasses must implement
	# =========================================================================

	@abstractmethod
	def clone_genome(self, genome: T) -> T:
		"""Create a deep copy of the genome."""
		...

	@abstractmethod
	def mutate_genome(self, genome: T, mutation_rate: float) -> T:
		"""Create a mutated variant of the genome."""
		...

	@abstractmethod
	def crossover_genomes(self, parent1: T, parent2: T) -> T:
		"""Create a child by combining two parents."""
		...

	@abstractmethod
	def create_random_genome(self) -> T:
		"""Create a new random genome (random population init — no population exists yet)."""
		...

	def create_immigrant(self, reference: Sequence[T]) -> T:
		"""A fresh genome injected into an EXISTING population (random immigrants,
		random-search slots, adaptive-scaling growth). `reference` is the live
		population's genomes. Default: a plain random genome. Subclasses whose
		genomes carry dimensions the phase does not optimize override this so
		the immigrant follows the phase (ArchitectureGAStrategy: bits in a
		neurons phase are the population's mode, not a hard-coded default)."""
		return self.create_random_genome()

	# =========================================================================
	# Hooks for subclass customization
	# =========================================================================

	def _generate_offspring(
		self,
		population: list[tuple[T, Optional[float], Optional[float]]],
		n_needed: int,
		threshold: float,
		generation: int,
	) -> list[tuple[T, float, Optional[float]]]:
		"""Generate and evaluate offspring for one generation.

		Override in subclasses for Rust-accelerated offspring generation.
		Default: Python tournament selection + crossover/mutation via _build_viable_population.
		"""
		cfg = self._config
		# Live population (bare genomes) — immigrants inherit the dimensions this
		# phase does not optimize from it (create_immigrant), never from a default.
		genomes = [t[0] for t in population]

		def offspring_generator() -> T:
			# Random immigrants (E1, diversity preservation): a fresh random genome
			# enters the evaluated offspring pool with prob immigrant_fraction, so it
			# competes on REAL fitness in the mu+lambda truncation (an unevaluated
			# insert would never win a tournament and the lineage pressure would
			# remain). Counters premature convergence / lineage fixation.
			if cfg.immigrant_fraction > 0.0 and self._rng.random() < cfg.immigrant_fraction:
				return self.create_immigrant(genomes)
			p1 = self._tournament_select(population)
			p2 = self._tournament_select(population)
			if self._rng.random() < cfg.crossover_rate:
				child = self.crossover_genomes(p1, p2)
			else:
				child = self.clone_genome(p1)
			return self.mutate_genome(child, cfg.mutation_rate)

		def random_search_generator() -> T:
			# Random-search baseline (Review C): zero selection pressure — every
			# slot is a fresh random genome; evaluation, viability filtering and
			# μ+λ best-of-pool tracking stay identical to the GA. Non-optimized
			# dimensions still follow the phase (same rule as immigrants).
			return self.create_immigrant(genomes)

		generator_fn = random_search_generator if getattr(cfg, 'random_search', False) \
			else offspring_generator

		return self._build_viable_population(
			target_size=n_needed,
			generator_fn=generator_fn,
			batch_fn=self._batch_evaluate_fn,
			single_fn=self._evaluate_fn,
			min_accuracy=threshold,
			generation=generation,
			total_generations=cfg.generations,
		)

	def restore_resume_state(self, start_gen: int, ga_state: Optional[dict] = None) -> None:
		"""Template resume contract + the escalated population/mutation, applied to
		the config NOW — before optimize() seeds the population. seed_population()
		keeps only the top-k when handed more genomes than population_size, so a
		stage resumed after an escalation (e.g. 50 -> 57) would otherwise drop the
		extra genomes and diverge from the uninterrupted run."""
		super().restore_resume_state(start_gen, ga_state)
		scaler = self._resume_ga_state.get("scaler") if self._resume_start_gen > 0 else None
		if scaler:
			self._config.population_size = int(scaler["population"])
			self._config.mutation_rate = float(scaler["mutation_rate"])

	def _on_generation_start(self, generation: int, **ctx) -> None:
		"""Hook called at start of each generation: the SHARED adaptive crash-save
		+ cooperative shutdown (_checkpoint_and_maybe_stop). Raises StopIteration
		to stop the loop gracefully.

		Subclasses that add per-generation work (IDS Metal cleanup, Baldwin
		generation tracking) do it and then call super() — the checkpoint call
		lives HERE, once, so no substrate can forget it (WNN-1; it used to be
		re-invoked by hand in each substrate's override).

		ctx keys: population, best_genome, best_fitness, best_accuracy, threshold,
		early_stopper, adaptive_scaler, total_generations
		"""
		self._checkpoint_and_maybe_stop(generation, ctx)

	# ---- CTRL-58 staged-refinement hooks (controller: wnn.control.refine_mixin) ----

	def _refine_switch(self, generation: int, population: list) -> Optional[Any]:
		"""A NEW fitness calculator to rank by from this generation on, or None. The
		base never switches, so every non-controller GA is untouched."""
		return None

	def _refine_steady_floor(self) -> Optional[float]:
		"""Magnitude-patience floor (deg) for watching steady too; None = legacy."""
		return None

	def _rescore_carried(self, generation: int, genomes: list) -> Optional[list]:
		"""Metrics of `genomes` (this generation's elites, then the incumbent)
		re-measured for this generation, or None when carried scores stay valid —
		the default: metrics are frozen per genome. IDS fold rotation
		(ArchitectureGAStrategy) overrides it."""
		return None

	@staticmethod
	def _incumbent_scores(fitness_calculator: Any, m: Any) -> tuple:
		"""(fitness, acc, f1, fpr) of a re-scored incumbent. Only valid for an
		ABSOLUTE fitness (a genome scored alone), which the override enforces."""
		return fitness_calculator.fitness([m])[0], m.acc, getattr(m, "f1", None), getattr(m, "fpr", None)

	def _rerank(self, population: list, fitness_calculator: Any) -> tuple[list, list]:
		"""(population, scores) re-sorted under `fitness_calculator` (lower = better)."""
		scores = fitness_calculator.fitness([t[1] for t in population])
		order = sorted(range(len(population)), key=lambda i: scores[i])
		return [population[i] for i in order], [scores[i] for i in order]

	def _incumbent_of(self, entry: tuple, score: float) -> tuple:
		"""The loop's incumbent block for one (genome, Metrics) entry: (genome clone,
		fitness, acc, err, steady, alt, f1, fpr) — the same fields 'Update best' sets."""
		m = entry[1]
		return (self.clone_genome(entry[0]), score, m.acc,
		        getattr(m, "mean_attitude_error_deg", None), getattr(m, "mean_steady_error_deg", None),
		        getattr(m, "mean_altitude_error_m", None), getattr(m, "f1", None), getattr(m, "fpr", None))

	# ---- shared cooperative-cancel + adaptive crash-save --------------------
	# The ONE implementation of the per-generation checkpoint/shutdown logic both
	# strands used to duplicate (IDS inline in ArchitectureGAStrategy; the
	# controller via a monkey-patch). A subclass's _on_generation_start calls
	# _checkpoint_and_maybe_stop(...) and supplies _build_checkpoint(...).

	def _build_checkpoint(self, generation: int, genomes: list, ctx: dict,
	                      complete: bool):
		"""Build the PhaseCheckpoint to persist this generation. Subclasses that
		checkpoint MUST override; the default returns None (no save). `genomes` is
		the live population as BARE genomes — already unpacked from the
		(genome, metrics) tuples the GA loop carries (the shape the codecs
		serialize; the controller's old monkey-patch stored raw tuples → a latent
		serialization bug this shared path fixes)."""
		return None

	def _checkpoint_and_maybe_stop(self, generation: int, ctx: dict) -> None:
		"""Adaptive crash-save the live population via the shared
		PhasedCheckpointManager, then — if the injected shutdown_check fires —
		save once more and raise StopIteration to unwind the GA cleanly. Reads
		`self._checkpoint_mgr` / `self._shutdown_check` (both set by subclasses;
		absent → no-op). `save()` joins any in-flight async write first."""
		mgr = getattr(self, "_checkpoint_mgr", None)
		shutdown = getattr(self, "_shutdown_check", None)
		# Stash the live loop state FIRST (even without a manager wired) so an
		# UNCAUGHT exception later this generation can still be crash-saved by
		# OptimizationTemplate._crash_save_last_generation — the 18/07 phase-3
		# BINARY OverflowError escaped mid-offspring and lost 5.5h of NEURONS
		# work because nothing was persisted between generation boundaries.
		self._crash_ctx = (generation, ctx)
		if mgr is None and shutdown is None:
			return
		genomes = [t[0] for t in ctx.get("population", [])]
		if generation > 0 and mgr is not None:
			ckpt = self._stamped_checkpoint(generation, genomes, ctx)
			if ckpt is not None:
				mgr.maybe_save(generation, ckpt)
		if shutdown and shutdown():
			if mgr is not None:
				ckpt = self._stamped_checkpoint(generation, genomes, ctx)
				if ckpt is not None:
					mgr.save(ckpt)
			self._log_shutdown(generation)
			raise StopIteration("Shutdown requested")

	def _stamped_checkpoint(self, generation: int, genomes: list, ctx: dict):
		"""The substrate's checkpoint + the SHARED GA control state (WNN-1).

		_build_checkpoint is substrate-specific (IDS vs controller payload); the
		GA control state is not, so the template stamps it here for both:
		iterations_run = the generation to resume AT, and extra["ga_state"] =
		the full early-stopper + adaptive-scaler snapshots. No RNG state is
		needed — generators are rebuilt per generation from counter_rng."""
		ckpt = self._build_checkpoint(generation, genomes, ctx, complete=False)
		if ckpt is None:
			return None
		stopper, scaler = ctx.get("early_stopper"), ctx.get("adaptive_scaler")
		ga_state = {}
		if stopper is not None:
			ga_state["stopper"] = stopper.state()
			ckpt.patience = int(stopper._patience_counter)
		if scaler is not None:
			ga_state["scaler"] = scaler.state()
		if ctx.get("incumbent") is not None:
			ga_state["incumbent"] = {k: (None if v is None else float(v))
			                         for k, v in ctx["incumbent"].items()}
		ckpt.iterations_run = int(generation)
		ckpt.extra["ga_state"] = ga_state
		return ckpt

	def _log_shutdown(self, generation: int) -> None:
		"""Log the cooperative-stop line, tolerating either a logger or a plain
		callable/`print` in `self._log`."""
		msg = f"[{self.name}] Shutdown requested at generation {generation}, stopping..."
		log = getattr(self, "_log", None)
		if log is not None and hasattr(log, "info"):
			log.info(msg)
		else:
			print(msg, flush=True)

	# =========================================================================
	# Core GA loop (Template Method: called by OptimizationTemplate.optimize())
	# =========================================================================

	def _run_optimization_loop(
		self,
		population: list[tuple[T, Optional[float], Optional[float]]],
		fitness_calculator: Any,
		early_stopper: EarlyStoppingTracker,
		**kwargs,
	) -> tuple[
		T, list[tuple[int, float]], list[T], list[tuple[float, float]],
		int, bool, Optional[StopReason], Optional[float], Optional[float],
	]:
		"""
		Run the GA-specific optimization loop.

		Receives a seeded population from the base class (with cached evals
		from previous phase if available), completes it to target size, then
		runs the standard GA loop: elitism, tournament selection, crossover,
		mutation.
		"""
		cfg = self._config

		# Extract strategy-specific kwargs
		initial_genome = kwargs.get('initial_genome')
		overfitting_callback = kwargs.get('overfitting_callback')
		batch_evaluate_fn = self._batch_evaluate_fn
		evaluate_fn = self._evaluate_fn

		# Threshold setup (uses base infrastructure)
		start_threshold, end_threshold = self._threshold_range(cfg.generations)
		self._log.info(f"[{self.name}] Progressive threshold: {start_threshold:.2%} → {end_threshold:.2%} (rate: {cfg.threshold_delta/cfg.threshold_reference:.4%}/gen)")
		initial_threshold = self._compute_threshold(0.0)

		# Complete population from base's seed_population output
		if population:
			# Evaluate any without cached metrics (seeded genomes may need evaluation)
			population = self._evaluate_population(population, batch_evaluate_fn, evaluate_fn)
			remaining = cfg.population_size - len(population)
			if remaining > 0:
				self._log.info(f"[{self.name}] Filling {remaining} remaining slots from seeded population")
				best_seed = population[0][0]
				def seed_fill_generator() -> T:
					return self.mutate_genome(self.clone_genome(best_seed), cfg.mutation_rate * 3)
				new_pop = self._build_viable_population(
					target_size=remaining,
					generator_fn=seed_fill_generator,
					batch_fn=batch_evaluate_fn,
					single_fn=evaluate_fn,
					min_accuracy=initial_threshold,
				)
				population = list(population) + new_pop
		elif initial_genome is not None:
			def single_seed_generator() -> T:
				return self.mutate_genome(self.clone_genome(initial_genome), cfg.mutation_rate * 3)
			population = self._build_viable_population(
				target_size=cfg.population_size,
				generator_fn=single_seed_generator,
				batch_fn=batch_evaluate_fn,
				single_fn=evaluate_fn,
				min_accuracy=initial_threshold,
				seed_genomes=[initial_genome],
			)
		else:
			# Random initialization
			population = self._build_viable_population(
				target_size=cfg.population_size,
				generator_fn=self.create_random_genome,
				batch_fn=batch_evaluate_fn,
				single_fn=evaluate_fn,
				min_accuracy=initial_threshold,
			)

		# CTRL-120: a seeded/carried population may already hold twins.
		if cfg.dedupe_population:
			population = self._distinct_initial(population)

		# Extract Metrics from population tuples
		# Population format: (genome, Metrics) — Metrics has ce, acc, f1, fpr
		from wnn.ram.metrics import IDSMetrics, Metrics

		def _pop_metrics(pop) -> list[Metrics]:
			"""Extract Metrics list from population."""
			return [t[1] for t in pop]

		# Find initial best using fitness calculator
		metrics_list = _pop_metrics(population)
		init_scores = fitness_calculator.fitness(metrics_list)
		best_idx = min(range(len(init_scores)), key=lambda i: init_scores[i])
		best = self.clone_genome(population[best_idx][0])
		best_fitness = init_scores[best_idx]
		initial_fitness = init_scores[0] if initial_genome else best_fitness
		best_accuracy_val = metrics_list[best_idx].acc
		best_err_deg = getattr(metrics_list[best_idx], "mean_attitude_error_deg", None)  # controller-only; always bound
		# steady/alt of the INCUMBENT, tracked alongside stable/err so the whole
		# incumbent block describes ONE genome. Before 19/08 these two were read
		# from population[0] every generation while their neighbours came from the
		# incumbent, so a `(=)` line mixed two genomes: arm 4 printed an unchanged
		# fit/stable/err beside steady 17.17°->30.48° and alt 1.230->0.407m. Metrics
		# are frozen per genome (elites carry pop_metrics, never re-scored), so that
		# movement was proof of a DIFFERENT genome, not a re-measured one.
		best_steady_deg = getattr(metrics_list[best_idx], "mean_steady_error_deg", None)
		best_alt_m = getattr(metrics_list[best_idx], "mean_altitude_error_m", None)
		# Fitness-best genome's F1/FPR — feed the IDS magnitude-aware patience
		# (None for LM/controller; the patience branch then falls back).
		best_f1_val = getattr(metrics_list[best_idx], "f1", None)
		best_fpr_val = getattr(metrics_list[best_idx], "fpr", None)
		# Running global best F1/FPR (for dashboard tracking)
		init_f1s = [m.f1 for m in metrics_list if getattr(m, "f1", None) is not None]
		init_fprs = [m.fpr for m in metrics_list if getattr(m, "fpr", None) is not None]
		best_f1_global = max(init_f1s) if init_f1s else None
		best_fpr_global = min(init_fprs) if init_fprs else None

		# Resume: the INCUMBENT is best-so-far across every earlier generation, not
		# the best of the restored pool — restore it so the early-stopper and the
		# (new)/(=) line compare against the same value the uninterrupted run held.
		_inc = self._resume_ga_state.get("incumbent") if self._resume_start_gen > 0 else None
		if _inc and self._resume_best_genome is not None:
			best = self.clone_genome(self._resume_best_genome)
			best_fitness, best_accuracy_val = _inc["fitness"], _inc["acc"]
			best_err_deg, best_steady_deg, best_alt_m = _inc["err"], _inc["steady"], _inc["alt"]
			best_f1_val, best_fpr_val = _inc["f1"], _inc["fpr"]
			best_f1_global, best_fpr_global = _inc["f1_global"], _inc["fpr_global"]

		# Resume support (WNN-1): every substrate calls
		# resume_state_from_checkpoint(), which sets _resume_start_gen (the gen to
		# run next) and _resume_ga_state (the tracker + scaler snapshot the shared
		# checkpoint path stamped), so the loop CONTINUES the stage instead of
		# restarting it at gen 0 with patience and escalation reset.
		resume_start_gen = self._resume_start_gen  # formal field on OptimizationTemplate
		resume_ga_state = self._resume_ga_state if resume_start_gen > 0 else {}

		history = [(resume_start_gen, best_fitness)]

		# Initialize early stopping tracker (uses base infrastructure)
		early_stopper = self._setup_early_stopping(best_fitness)
		if "stopper" in resume_ga_state:
			early_stopper.restore_state(resume_ga_state["stopper"])
			if early_stopper._initial_fitness is None:
				# Counter-only (pre-WNN-1) checkpoint: baseline against the restored
				# population's best so further improvement is measured correctly.
				early_stopper._initial_fitness = best_fitness

		# Initialize adaptive scaler for dynamic parameter adjustment
		adaptive_scaler = AdaptiveScaler(
			base_population=cfg.population_size,
			base_mutation=cfg.mutation_rate,
			name=self.name,
		)
		if "scaler" in resume_ga_state:
			# cfg already carries the escalated values (restore_resume_state); the
			# snapshot also restores the scaler's BASE, so later transitions scale
			# from the true base, not from the escalated config it was built from.
			adaptive_scaler.restore_state(resume_ga_state["scaler"])
		if resume_start_gen > 0:
			self._log.info(
				f"[{self.name}] Resume: continuing at generation {resume_start_gen} "
				f"with patience {early_stopper._patience_counter}/{cfg.patience}, "
				f"pop={cfg.population_size}, mut={cfg.mutation_rate:.3f}")

		# Track initial diversity (spread of the diagnostic scalar: CE on IDS/LM,
		# -reward on the controller — _diag_label names which one this run holds)
		initial_ce_spread = max(_diag_scalar(m) for m in metrics_list) - min(_diag_scalar(m) for m in metrics_list) if metrics_list else 0.0
		diag_label = _diag_label(metrics_list[0]) if metrics_list else "diag"

		# Log config and initial best
		self._log.info(f"[{self.name}] Config: pop={cfg.population_size}, gens={cfg.generations}, "
					   f"elitism={cfg.elitism_pct:.0%} per metric, "
					   f"patience={cfg.patience}, check_interval={cfg.check_interval}, min_delta={cfg.min_improvement_pct}%")
		self._log.info(f"[{self.name}] Initial best: {best_fitness:.4f}, diversity ({diag_label} spread): {initial_ce_spread:.4f}")

		# Tracking for analysis
		elite_wins = 0  # Iterations where elite beat new offspring
		improved_iterations = 0
		# Track elites from first generation for survival analysis
		initial_elite_genomes = None  # Will be set after first generation
		# Track progressive threshold changes
		prev_threshold: Optional[float] = None

		# Track previous best for delta computation
		prev_best_fitness = best_fitness
		# Identity of the previous generation's pool[0] (metric tuple — metrics
		# are frozen per genome under CRN, so equality is identity). Drives the
		# (new)/(=) flag on the gen line: under a pool-relative aggregation
		# (zscore) `best_fitness` is a z-score from whichever generation's frame
		# minted it and cannot be compared across generations, so the old
		# `(=)` was a frame artifact — measured 20/09/2026 on the ABI-30 runs:
		# 16 of 48 GA gens printed (=) while a DIFFERENT genome held rank 1.
		prev_pool0_key = None

		def _fmt_duration(s):
			if s < 60:
				return f"{s:.0f}s"
			elif s < 3600:
				return f"{s/60:.1f}m"
			else:
				return f"{s/3600:.1f}h"

		shutdown_requested = False
		generation = resume_start_gen
		loop_start_time = time.time()
		cumulative_offspring_secs = 0.0
		for generation in range(resume_start_gen, cfg.generations):
			gen_start_time = time.time()
			# Every generator this generation uses is rebuilt from counter-derived
			# seeds (WNN-1): the gen's draws are a pure function of (seed, gen,
			# stage, stream), so a resume at this gen replays them exactly.
			self._reseed_generation(generation)
			# Progressive threshold: gets stricter as generations progress
			current_threshold = self._compute_threshold(generation / cfg.threshold_reference)
			# Only log if formatted values differ (avoid noise from tiny internal differences)
			if prev_threshold is not None and f"{prev_threshold:.4%}" != f"{current_threshold:.4%}":
				self._log.debug(f"[{self.name}] Threshold changed: {prev_threshold:.4%} → {current_threshold:.4%}")
			prev_threshold = current_threshold

			# Hook for subclass (Metal cleanup, checkpoint, shutdown check)
			try:
				self._on_generation_start(
					generation,
					population=population,
					best_genome=best,
					best_fitness=best_fitness,
					best_accuracy=best_accuracy_val,
					threshold=current_threshold,
					early_stopper=early_stopper,
					adaptive_scaler=adaptive_scaler,
					incumbent=dict(
						fitness=best_fitness, acc=best_accuracy_val, err=best_err_deg,
						steady=best_steady_deg, alt=best_alt_m, f1=best_f1_val, fpr=best_fpr_val,
						f1_global=best_f1_global, fpr_global=best_fpr_global),
					total_generations=cfg.generations,
				)
			except StopIteration:
				shutdown_requested = True
				break

			# Selection and reproduction
			new_population: list[tuple[T, Optional[float], Optional[float]]] = []

			# Unified elitism: keep the top elitism_pct of the population (e.g. 0.2 = 20%).
			# (Was `* elitism_pct * 2` with elitism_pct=0.1 — the ×2 made the config value
			# mean double itself, which was confusing; now elitism_pct IS the fraction.)
			n_elites = max(1, int(cfg.population_size * cfg.elitism_pct))

			# Compute fitness scores from population metrics
			pop_metrics = _pop_metrics(population)
			combined_scores = fitness_calculator.fitness(pop_metrics)
			# Debug: detect broken fitness (all identical)
			if len(combined_scores) > 1 and all(s == combined_scores[0] for s in combined_scores):
				sample = pop_metrics[:3]
				self._log.warning(
					f"[{self.name}] WARNING: All fitness scores identical ({combined_scores[0]:.4f})! "
					f"pop_size={len(population)}, "
					f"sample_metrics={[str(m) for m in sample]}, "
					f"calculator={fitness_calculator.name}"
				)
			elite_sorted = sorted(range(len(combined_scores)), key=lambda i: combined_scores[i])

			# Deduplicate elites by fingerprint — same architecture = same eval,
			# so keeping multiple copies wastes elite slots and reduces diversity.
			seen_fingerprints: set = set()
			all_elite_indices = []
			for idx in elite_sorted:
				if len(all_elite_indices) >= n_elites:
					break
				genome = population[idx][0]
				fp = genome.fingerprint() if hasattr(genome, 'fingerprint') else id(genome)
				if fp not in seen_fingerprints:
					seen_fingerprints.add(fp)
					all_elite_indices.append(idx)
			total_elites = len(all_elite_indices)

			# Track initial elites (first generation only) for survival analysis
			if generation == 0:
				initial_elite_genomes = [
					(self.clone_genome(population[idx][0]), combined_scores[idx])
					for idx in all_elite_indices
				]
				self._log.info(f"[{self.name}] Elitism: {total_elites} by {fitness_calculator.name}")

			# Add elites to new population as (genome, Metrics)
			elite_width = len(str(total_elites))
			for i, elite_idx in enumerate(all_elite_indices):
				elite_genome = self.clone_genome(population[elite_idx][0])
				elite_m = pop_metrics[elite_idx]
				new_population.append((elite_genome, elite_m))

				self._log.debug(f"[Elite {i + 1:0{elite_width}d}/{total_elites}] {elite_m} (score={combined_scores[elite_idx]:.4f})")

			# IDS-76 fold rotation: a generation that re-draws the K-fold partition
			# re-scores the carried elites + the incumbent on it, so the mu+lambda
			# pool and the new-incumbent test compare one partition. None (every
			# other run) = carried metrics stay as they are.
			_rescored = self._rescore_carried(generation, [t[0] for t in new_population] + [best])
			if _rescored is not None:
				new_population = [(t[0], m) for t, m in zip(new_population, _rescored)]
				best_fitness, best_accuracy_val, best_f1_val, best_fpr_val = self._incumbent_scores(
					fitness_calculator, _rescored[-1])

			# Store fitness scores for tournament selection (so offspring parents
			# are selected by the same metric as elites, not just raw CE)
			self._current_fitness_scores = combined_scores

			# Generate offspring via hook (overridable for Rust acceleration)
			# μ+λ: generate pop_size offspring (not pop_size - elites), then
			# pool with elites and truncation-select top pop_size.
			needed_offspring = cfg.population_size
			if self._tracker and self._tracker_experiment_id:
				best_fit_str = f"{best_fitness:.4f}" if best_fitness < 999 else "N/A"
				self._tracker.update_experiment_progress(
					self._tracker_experiment_id,
					status_message=f"Gen {generation + 1}/{cfg.generations}: evaluating {needed_offspring} offspring (best fitness={best_fit_str})",
				)
			offspring_start = time.time()
			offspring = self._generate_offspring(population, needed_offspring, current_threshold, generation)
			offspring_secs = time.time() - offspring_start
			cumulative_offspring_secs += offspring_secs

			# μ+λ selection: pool elites + offspring, keep top pop_size
			pool = new_population + offspring
			# CTRL-120: one copy per fingerprint, decided AFTER evaluation (Lamarckian
			# write-back re-stamps cells) and BEFORE ranking. Elites lead the pool, so
			# [0, total_elites) stay the elites.
			if cfg.dedupe_population:
				pool = self._distinct_pool(pool, population, current_threshold, generation)
			pool_metrics = _pop_metrics(pool)
			pool_scores = fitness_calculator.fitness(pool_metrics)

			# Truncation select: keep top pop_size by fitness score
			ranked_indices = sorted(range(len(pool)), key=lambda i: pool_scores[i])
			keep_indices = ranked_indices[:cfg.population_size]
			population = [pool[i] for i in keep_indices]
			combined_scores = [pool_scores[i] for i in keep_indices]

			# Update best (by fitness calculator score)
			gen_best_idx = 0  # After sorting, index 0 is the best
			if combined_scores[gen_best_idx] < best_fitness:
				best = self.clone_genome(population[gen_best_idx][0])
				best_fitness = combined_scores[gen_best_idx]
				best_accuracy_val = population[gen_best_idx][1].acc
				# Controller flows carry closed-loop mean attitude error (degrees);
				# None for IDS/LM (the log suffix below is then omitted).
				best_err_deg = getattr(population[gen_best_idx][1], "mean_attitude_error_deg", None)
				best_steady_deg = getattr(population[gen_best_idx][1], "mean_steady_error_deg", None)
				best_alt_m = getattr(population[gen_best_idx][1], "mean_altitude_error_m", None)
				best_f1_val = getattr(population[gen_best_idx][1], "f1", None)
				best_fpr_val = getattr(population[gen_best_idx][1], "fpr", None)

			# CTRL-58 staged refinement: a subclass latch may swap the fitness HERE, on
			# the generation it fires (base hook: never → this block is inert). Re-rank
			# only — population and cells carry over unchanged; the frozen-best mark and
			# the patience counter restart in the new fitness frame.
			_refined = self._refine_switch(generation, population)
			if _refined is not None:
				fitness_calculator = _refined
				population, combined_scores = self._rerank(population, fitness_calculator)
				(best, best_fitness, best_accuracy_val, best_err_deg, best_steady_deg,
				 best_alt_m, best_f1_val, best_fpr_val) = self._incumbent_of(population[0], combined_scores[0])
				early_stopper.reset(best_fitness)

			history.append((generation + 1, best_fitness))

			# Track elite survival: how many old elites survived into new population?
			# Elite indices in the pool are [0, total_elites), offspring are [total_elites, ...)
			surviving_elites = sum(1 for i in keep_indices if i < total_elites)
			new_candidate_count = sum(1 for i in keep_indices if i >= total_elites)

			# Track elite wins: did any old elite rank higher than best offspring?
			best_elite_rank = min(
				(ranked_indices.index(i) for i in range(total_elites) if i in set(keep_indices)),
				default=len(pool),
			)
			best_offspring_rank = min(
				(ranked_indices.index(i) for i in range(total_elites, len(pool)) if i in set(keep_indices)),
				default=len(pool),
			)
			if best_elite_rank <= best_offspring_rank:
				elite_wins += 1

			# Track improvement
			prev_best = history[-2][1] if len(history) >= 2 else history[-1][1]
			if best_fitness < prev_best:
				improved_iterations += 1

			# Log progress with timing
			gen_elapsed = time.time() - gen_start_time
			total_elapsed = time.time() - loop_start_time
			cur_metrics = _pop_metrics(population)
			gen_avg_ce = sum(_diag_scalar(m) for m in cur_metrics) / len(cur_metrics)
			gen_width = len(str(cfg.generations))
			rate = len(offspring) / offspring_secs if offspring_secs > 0 else 0
			gens_done = generation + 1
			gens_remaining = cfg.generations - gens_done
			avg_gen_secs = total_elapsed / gens_done
			eta_secs = gens_remaining * avg_gen_secs
			delta = best_fitness - prev_best_fitness
			# The gen line reports pool[0] — rank 1 of THIS generation's pool under
			# the current frame, i.e. the genome that is published if the stage
			# ends now (`_holdout_report` scores final_population[0], never the
			# frozen `best`). `best=` is its score in this frame; the tag says
			# whether rank 1 changed IDENTITY since the previous generation.
			_p0_g, _p0_m = population[gen_best_idx]
			pool0_key = (
				getattr(_p0_m, "acc", None), getattr(_p0_m, "mean_attitude_error_deg", None),
				getattr(_p0_m, "mean_steady_error_deg", None), getattr(_p0_m, "mean_altitude_error_m", None),
			)
			pool0_changed = prev_pool0_key is not None and pool0_key != prev_pool0_key
			delta_str = "new" if pool0_changed else "="
			prev_pool0_key = pool0_key
			# Physical columns of pool[0] for the line (fall back to the frozen
			# best's values for IDS/LM, which have no controller columns).
			_line_err = getattr(_p0_m, "mean_attitude_error_deg", best_err_deg)
			_line_acc = _p0_m.acc if best_err_deg is not None else best_accuracy_val
			_line_steady = getattr(_p0_m, "mean_steady_error_deg", best_steady_deg)
			_line_alt = getattr(_p0_m, "mean_altitude_error_m", best_alt_m)
			# Controller repurposes acc as the stability rate — label it 'stable' when
			# the controller-only err is present, else 'acc' for IDS/LM.
			_acc_label = "stable" if best_err_deg is not None else "acc"
			acc_str = f", {_acc_label}={_line_acc:.2%}" if _line_acc is not None else ""
			# Controller-only: mean attitude error in degrees.
			err_str = f", err={_line_err:.2f}°" if _line_err is not None else ""
			# Controller-only: steady-state error, the third leg of the err/stable/steady
			# triple. It was ALWAYS computed (evaluator stores mean_steady_error_deg per
			# genome) but never printed, which is why steady used to appear only in
			# HELD-OUT blocks. An em dash when a path lacks it — never 0.00.
			_steady = _line_steady if best_err_deg is not None else None
			steady_str = f", steady={_steady:.2f}°" if _steady is not None else (
				", steady=—" if best_err_deg is not None else "")
			# Controller-only: the VERTICAL channel, in metres. Same history as steady
			# — always computed (evaluator puts mean_altitude_error_m on the very
			# Metrics the fitness ranks), never printed. It earns a place on the gen
			# line as of 18/08, when altitude became a RANK dimension the search
			# actively trades attitude against: without it a gen line can show an
			# elite getting worse on err/steady and give no clue what it bought.
			# Metres are not degrees, so the unit is explicit and the em dash rule
			# from steady applies — never print 0.000 for "we do not know".
			_alt = _line_alt if best_err_deg is not None else None
			alt_str = f", alt={_alt:.3f}m" if _alt is not None else (
				", alt=—" if best_err_deg is not None else "")
			# ABI 32 (Luiz 31/10): under translation also the 3-D position error and
			# its horizontal components (alt above is |dz|). mean_dx_m is set ONLY
			# when the run translates, so attitude-only lines stay unchanged.
			alt_str += _pos_xy_str(_p0_m) if best_err_deg is not None else ""
			# THIS GENERATION'S leader, printed BESIDE the incumbent rather than
			# instead of it (Luiz, 19/08: "why choose? print both"). They answer
			# different questions and neither is privileged — what actually gets
			# published is the stage-select winner, chosen from the top-3 of EVERY
			# stage on the val seeds, so it is drawn from a pool of nine and is
			# frequently neither the incumbent nor this generation's leader
			# (arm 2 headlined CONNECTIONS#2, arm 5 CONNECTIONS#1).
			#   incumbent -> what this stage has banked so far
			#   gen       -> what the population is producing NOW; on a plateau it
			#                is a DIFFERENT genome, and watching it regress is how
			#                population collapse becomes visible before the
			#                incumbent line ever moves.
			# Since 20/09/2026 the first block IS pool[0], so the second block
			# shows this generation's best OFFSPRING (rank 1 among the genomes
			# generated THIS gen, elites excluded) — "what the population is
			# producing now". On a plateau it trails pool[0]; watching it regress
			# is how population collapse shows before rank 1 ever moves.
			gen_str = ""
			if best_err_deg is not None:
				_off = [i for i in ranked_indices if i >= total_elites]
				if _off:
					gm = pool[_off[0]][1]
					g_steady = getattr(gm, "mean_steady_error_deg", None)
					g_alt = getattr(gm, "mean_altitude_error_m", None)
					gen_str = (
						f" | offspring: stable={gm.acc * 100:.2f}%"
						f", err={gm.mean_attitude_error_deg:.2f}°"
						f", steady={f'{g_steady:.2f}°' if g_steady is not None else '—'}"
						f", alt={f'{g_alt:.3f}m' if g_alt is not None else '—'}"
						f"{_pos_xy_str(gm)}"
					)
				else:
					gen_str = " | offspring: —"
			# Controller-only: population shape + cell-count spread — diagnoses the
			# variable-shape GPU explosion AND the memory bloat (cells replicate on
			# bit-grow). Guarded so non-controller genomes never trip it.
			shape_str = ""
			try:
				gpop = [t[0] for t in population]
				if gpop and hasattr(gpop[0], "state_neurons") and hasattr(gpop[0], "state_bits_per_neuron"):
					sn = [g.state_neurons for g in gpop]
					sb = [g.state_bits_per_neuron for g in gpop]
					nshapes = len({(g.state_neurons, g.output_neurons,
					                g.state_bits_per_neuron, g.output_bits_per_neuron) for g in gpop})
					cells = [len(g.cells.state_universe) + len(g.cells.output_universe)
					         for g in gpop if getattr(g, "cells", None) is not None]
					# OOM instrumentation: Σ = population-total written cells, μ = per-genome mean
					# (both in thousands). RSS should track Σ; if Σ climbs monotonically across
					# gens the Lamarckian accumulate path is the culprit. See generic_ga.py Q1/Q2.
					cstr = (f" cells[{min(cells)}-{max(cells)}"
					        f" Σ{sum(cells)//1000}k μ{sum(cells)//len(cells)//1000}k]") if cells else ""
					shape_str = f" | shapes={nshapes} n[{min(sn)}-{max(sn)}] b[{min(sb)}-{max(sb)}]{cstr}"
			except Exception:
				shape_str = ""
			# Patience countdown. The early-stop counter ticks once per `check_interval`
			# gens of no-improvement and fires at `patience`, so a stage runs up to
			# patience*check_interval idle gens. Show GENS-TO-STOP (intuitive when
			# scanning) + the raw counter and cadence, not a bare count-up that misreads
			# as "5/5 = stop now".
			_pc = getattr(early_stopper, "_patience_counter", 0)
			_pmax = getattr(cfg, "patience", 0)
			_ci = max(1, getattr(cfg, "check_interval", 1))
			_gens_left = max(0, (_pmax - _pc)) * _ci
			patience_str = (
				f" | early-stop in ~{_gens_left:.0f}g "
				f"(patience {_pc:g}/{_pmax}, check every {_ci}g)"
			)
			self._log.info(
				f"[{self.name}] Gen {generation + 1:0{gen_width}d}/{cfg.generations}: "
				f"best={combined_scores[gen_best_idx]:.4f} ({delta_str})"
				f"{f', avg={gen_avg_ce:.4f}' if best_err_deg is None else ''}"
				f"{acc_str}{err_str}{steady_str}{alt_str}{gen_str} "
				f"[elites survived: {surviving_elites}/{total_elites}]{shape_str} "
				f"| {gen_elapsed:.1f}s (offspring: {offspring_secs:.1f}s, {rate:.1f} gen/s) "
				f"[elapsed: {_fmt_duration(total_elapsed)}, ETA: {_fmt_duration(eta_secs)}]"
				f"{patience_str}"
			)

			# Record iteration to tracker (if set)
			if self._tracker and self._tracker_experiment_id:
				try:
					# Bests from population using fitness calculator
					genomes_list = [t[0] for t in population]
					iter_bests = fitness_calculator.bests(genomes_list, cur_metrics)
					avg_acc = sum(m.acc for m in cur_metrics) / len(cur_metrics)

					# Patience and baseline info
					baseline_ce = early_stopper._initial_fitness
					delta_baseline = (best_fitness - baseline_ce) if baseline_ce is not None else None
					delta_previous = best_fitness - prev_best_fitness
					patience_counter = early_stopper._patience_counter if hasattr(early_stopper, '_patience_counter') else 0
					candidates_total = len(offspring)

					# Update running global best F1/FPR
					gen_f1s = [m.f1 for m in cur_metrics if getattr(m, "f1", None) is not None]
					gen_fprs = [m.fpr for m in cur_metrics if getattr(m, "fpr", None) is not None]
					if gen_f1s:
						gen_best_f1 = max(gen_f1s)
						if best_f1_global is None or gen_best_f1 > best_f1_global:
							best_f1_global = gen_best_f1
					if gen_fprs:
						gen_best_fpr = min(gen_fprs)
						if best_fpr_global is None or gen_best_fpr < best_fpr_global:
							best_fpr_global = gen_best_fpr

					iteration_id = self._tracker.record_iteration(
						experiment_id=self._tracker_experiment_id,
						iteration_num=generation + 1,
						best_ce=_diag_scalar(iter_bests.best_ce.metrics),
						best_accuracy=iter_bests.best_acc.metrics.acc,
						avg_ce=gen_avg_ce,
						avg_accuracy=avg_acc,
						elite_count=total_elites,
						offspring_count=len(offspring),
						offspring_viable=len(offspring),  # All offspring are viable at this point
						fitness_threshold=current_threshold,
						elapsed_secs=time.time() - gen_start_time,
						baseline_ce=baseline_ce,
						delta_baseline=delta_baseline,
						delta_previous=delta_previous,
						patience_counter=patience_counter,
						patience_max=cfg.patience,
						candidates_total=candidates_total,
						best_f1=best_f1_global,
						best_fpr=best_fpr_global,
						mean_attitude_error_deg=getattr(iter_bests.best_ce.metrics, "mean_attitude_error_deg", None),
					)

					# Record genome evaluations (if genome_to_config is implemented)
					if iteration_id and self._tracker_experiment_id and HAS_TRACKER and GenomeRole is not None:
						evaluations = []
						for pos, (genome, m) in enumerate(population):
							config = self.genome_to_config(genome)
							if config is not None:
								genome_id = self._tracker.get_or_create_genome(
									self._tracker_experiment_id, config
								)
								role = GenomeRole.ELITE if pos < total_elites else GenomeRole.OFFSPRING
								fs = combined_scores[pos] if pos < len(combined_scores) else None
								evaluations.append({
									"iteration_id": iteration_id,
									"genome_id": genome_id,
									"position": pos,
									"role": role,
									"ce": _diag_scalar(m),  # legacy DB column; -reward on controller flows
									"accuracy": m.acc,
									"elite_rank": pos if pos < total_elites else None,
									"fitness_score": fs,
									"f1_macro": getattr(m, "f1", None),
									"fpr": getattr(m, "fpr", None),
									# Per-genome wall-clock from IDS hybrid evaluator
									# (None on paths that don't measure).
									"eval_time_ms": m.eval_time_ms,
								})
						if evaluations:
							self._tracker.record_genome_evaluations_batch(evaluations)
				except Exception as e:
					self._log.warning(f"Tracker error: {e}")
					import traceback
					traceback.print_exc()

			# Early stopping check (checks at configured intervals).
			# Magnitude-aware path: when enabled, watch the domain's PHYSICAL
			# metrics instead of the magnitude-blind rank-WHM — err°/stable%
			# for controllers, F1/FPR for IDS — both delegate to the shared
			# check_magnitude_metrics core. Falls back to the WHM check for
			# LM (no physical metrics) or when the flag is off.
			_mag_on = getattr(early_stopper._config, "magnitude_aware", False)
			# track_pool0 (20/09/2026): watch rank 1 of the CURRENT pool (the
			# genome that is published), not the frozen `best` — see
			# OptimizationConfig.patience_tracks_pool0. `_line_err`/`_line_acc`
			# are pool[0]'s columns, computed for the gen line above.
			_track0 = getattr(early_stopper._config, "track_pool0", False)
			_watch_err = _line_err if _track0 else best_err_deg
			_watch_acc = _line_acc if _track0 else best_accuracy_val
			if _mag_on and best_err_deg is not None:
				# CTRL-58: once refining, steady is watched too (None = legacy err+stable).
				_steady_floor = self._refine_steady_floor()
				_watch_steady = None if _steady_floor is None else (_line_steady if _track0 else best_steady_deg)
				_stop = early_stopper.check_magnitude(generation, _watch_err, _watch_acc,
				                                      steady_deg=_watch_steady, steady_floor=_steady_floor)
			elif _mag_on and best_f1_val is not None and best_fpr_val is not None:
				_stop = early_stopper.check_magnitude_ids(generation, best_f1_val, best_fpr_val)
			else:
				_stop = early_stopper.check(generation, best_fitness)
			if _stop:
				break

			# Adaptive parameter scaling based on health status
			adaptive_scaler.update(early_stopper.current_level)
			if adaptive_scaler.level_changed:
				adaptive_scaler.log_transition(self._log)
				old_pop_size = cfg.population_size
				cfg.population_size = adaptive_scaler.population
				cfg.mutation_rate = adaptive_scaler.mutation_rate

				# Adjust population size if needed
				if cfg.population_size > old_pop_size:
					# Need more individuals — immigrants that follow the phase
					# (non-optimized dimensions inherited from the live population).
					needed = cfg.population_size - len(population)
					if needed > 0:
						growth_reference = [t[0] for t in population]
						new_individuals = self._build_viable_population(
							target_size=needed,
							generator_fn=lambda: self.create_immigrant(growth_reference),
							batch_fn=batch_evaluate_fn,
							single_fn=evaluate_fn,
							min_accuracy=current_threshold,
						)
						if cfg.dedupe_population:
							new_individuals = self._distinct_growth(population, new_individuals)
						population.extend(new_individuals)
				elif cfg.population_size < old_pop_size:
					# Shrink population — keep best by fitness score
					shrink_metrics = _pop_metrics(population)
					shrink_scores = fitness_calculator.fitness(shrink_metrics)
					shrink_order = sorted(range(len(shrink_scores)), key=lambda i: shrink_scores[i])
					keep_indices = shrink_order[:cfg.population_size]
					population = [population[i] for i in keep_indices]

			# Overfitting callback check (same interval as early stopping)
			if overfitting_callback is not None and (generation + 1) % cfg.check_interval == 0:
				control = overfitting_callback(best, best_fitness)
				if hasattr(control, 'early_stop') and control.early_stop:
					self._log.warning(f"[{self.name}] Overfitting early stop at gen {generation + 1}")
					early_metrics = _pop_metrics(population)
					early_scores = fitness_calculator.fitness(early_metrics)
					early_order = sorted(range(len(early_scores)), key=lambda i: early_scores[i])
					sorted_pop = [population[i] for i in early_order]
					final_population = [self.clone_genome(t[0]) for t in sorted_pop]
					pop_metrics_out = [t[1] for t in sorted_pop]
					current_final_threshold = self._compute_threshold(generation / cfg.threshold_reference)
					genomes_list = [t[0] for t in population]
					early_bests = fitness_calculator.bests(genomes_list, early_metrics)
					return (
						best, history, final_population, pop_metrics_out,
						generation + 1, True, StopReason.OVERFITTING,
						early_bests.best_acc.metrics.acc, current_final_threshold,
					)

			# Update previous best for next iteration's delta computation
			prev_best_fitness = best_fitness

		# Get final bests using fitness calculator
		final_metrics = _pop_metrics(population)
		genomes_list = [t[0] for t in population]
		final_bests = fitness_calculator.bests(genomes_list, final_metrics)
		final_accuracy = final_bests.best_acc.metrics.acc

		# Sort final population by fitness score for seeding next phase
		final_scores = fitness_calculator.fitness(final_metrics)
		scored_pop = list(zip(population, final_scores))
		scored_pop.sort(key=lambda x: x[1])
		final_population = [self.clone_genome(t[0]) for t, _ in scored_pop]
		population_metrics = [t[1] for t, _ in scored_pop]  # list[Metrics]

		# Compute final diversity
		final_ce_spread = max(_diag_scalar(m) for m in final_metrics) - min(_diag_scalar(m) for m in final_metrics) if final_metrics else 0.0

		# Count elite survivals
		elite_survivals = 0
		if initial_elite_genomes:
			final_scores_set = set(combined_scores)
			for _, elite_score in initial_elite_genomes:
				if elite_score in final_scores_set:
					elite_survivals += 1

		# Log analysis summary
		total_gens = generation + 1
		elite_win_rate = elite_wins / total_gens * 100 if total_gens > 0 else 0
		improvement_rate = improved_iterations / total_gens * 100 if total_gens > 0 else 0
		diversity_change = final_ce_spread - initial_ce_spread

		# Compute final threshold for next phase continuity
		final_threshold = self._compute_threshold(generation / cfg.threshold_reference) if cfg.generations > 0 else self._compute_threshold(0.0)

		total_wall_time = time.time() - loop_start_time
		offspring_pct = cumulative_offspring_secs / total_wall_time * 100 if total_wall_time > 0 else 0
		self._log.info(f"[{self.name}] Analysis Summary:")
		# initial_fitness == 0.0 is a LEGITIMATE score, not an error: under the
		# zscore combine a candidate at the pool median scores exactly 0.0, and
		# under the viability gate a single-feasible-candidate subset always
		# does (it is its own median). A ratio against zero is undefined, so
		# print the absolute move alone rather than crash a run on a log line
		# (found by the gated-sweep smoke, 21/08/2026 — pop-50 runs had dodged
		# it by never landing exactly on 0.0).
		if initial_fitness:
			self._log.info(f"  fitness improvement: {initial_fitness:.4f} → {best_fitness:.4f} ({(1 - best_fitness/initial_fitness)*100:+.2f}%)")
		else:
			self._log.info(f"  fitness improvement: {initial_fitness:.4f} → {best_fitness:.4f}")
		self._log.info(f"  {diag_label} spread: {initial_ce_spread:.4f} → {final_ce_spread:.4f} ({diversity_change:+.4f})")
		self._log.info(f"  Elite survivals: {elite_survivals}/{len(initial_elite_genomes) if initial_elite_genomes else 0}")
		self._log.info(f"  Elite win rate: {elite_wins}/{total_gens} ({elite_win_rate:.1f}%)")
		self._log.info(f"  Improvement rate: {improved_iterations}/{total_gens} ({improvement_rate:.1f}%)")
		self._log.info(f"  Wall time: {_fmt_duration(total_wall_time)} total, {_fmt_duration(cumulative_offspring_secs)} offspring ({offspring_pct:.0f}%)")
		self._log.info(f"  Avg gen: {total_wall_time / total_gens:.1f}s" if total_gens > 0 else "")
		self._log.info(f"  Final threshold: {final_threshold:.2%} (for next phase)")

		# Determine stop reason (uses base infrastructure)
		stop_reason = self._determine_stop_reason(shutdown_requested, early_stopper)

		return (
			best, history, final_population, population_metrics,
			generation + 1,
			early_stopper.patience_exhausted or shutdown_requested,
			stop_reason, final_accuracy, final_threshold,
		)

	# =========================================================================
	# CTRL-120 carried-population de-duplication (GAConfig.dedupe_population)
	# =========================================================================

	# Fresh-offspring rounds that may refill a pool the dedup left short.
	DEDUPE_TOPUP_ATTEMPTS = 3

	def _distinct_initial(self, population: list) -> list:
		kept, dropped = distinct_entries(population)
		if dropped:
			self._log.info(f"[{self.name}] Dedupe: dropped {dropped} twin(s) from the initial population")
		return kept

	def _distinct_pool(self, pool: list, population: list, threshold: float, generation: int) -> list:
		"""The mu+lambda pool with one copy per fingerprint (first in pool order), refilled
		with fresh evaluated offspring while it is shorter than population_size."""
		pool, dropped = distinct_entries(pool)
		seen = identities(pool)
		need = self._config.population_size - len(pool)
		for _ in range(self.DEDUPE_TOPUP_ATTEMPTS if need > 0 else 0):
			extra = self._generate_offspring(population, need, threshold, generation)
			extra, d = distinct_entries(extra, seen)
			dropped += d
			pool.extend(extra)
			need = self._config.population_size - len(pool)
			if need <= 0:
				break
		if dropped:
			self._log.info(f"[{self.name}] Dedupe: dropped {dropped} twin(s) from the gen {generation + 1} pool")
		if need > 0:
			self._log.warning(f"[{self.name}] Dedupe: only {len(pool)} distinct genomes for "
			                  f"population {self._config.population_size} after "
			                  f"{self.DEDUPE_TOPUP_ATTEMPTS} top-up rounds")
		return pool

	def _distinct_growth(self, population: list, new_individuals: list) -> list:
		"""Adaptive-escalation immigrants minus any twin of the population or of each other."""
		kept, dropped = distinct_entries(new_individuals, identities(population))
		if dropped:
			self._log.info(f"[{self.name}] Dedupe: dropped {dropped} twin(s) from the escalation growth")
		return kept

	def _evaluate_population(
		self,
		population: list[tuple[T, Optional[float], Optional[float]]],
		batch_fn: Optional[Callable[[list[T]], list[tuple[float, float]]]],
		single_fn: Callable[[T], float],
		generation: int = 0,
		total_generations: int = 0,
	) -> list[tuple[T, float, Optional[float]]]:
		"""
		Evaluate individuals with None fitness, tracking accuracy.

		Args:
			population: List of (genome, fitness, accuracy) tuples
			batch_fn: Optional batch evaluation function returning list[(CE, accuracy)]
			single_fn: Single genome evaluation function (CE only, for fallback)
			generation: Current generation (0-indexed, for logging)
			total_generations: Total generations (for logging)

		Returns:
			Updated population with fitness and accuracy filled in
		"""
		from wnn.ram.metrics import IDSMetrics, Metrics

		# Re-evaluate items without Metrics
		unknown_indices = [i for i, t in enumerate(population) if not isinstance(t[1], Metrics)]

		if not unknown_indices:
			return list(population)  # All have Metrics

		to_eval = [population[i][0] for i in unknown_indices]

		# Batch evaluate — returns list[Metrics].
		#
		# Dual-path dispatch (15/05/2026): group by (neurons_per_cluster,
		# bits_per_neuron) shape and pick GPU-batched vs CPU-per-genome per
		# group based on size.
		#
		# Why: GPU batched_train_offspring has ~1-2s fixed kernel-launch
		# overhead. Below a threshold (~8 genomes), per-genome dispatch
		# (which lets B11 affinity route single-genome calls to CPU) is
		# faster — same lesson as Phase 5.5 (commit ca9ce609). Above the
		# threshold, batching amortizes the kernel launch and GPU wins.
		#
		# Threshold tunable via WNN_SMALL_GROUP_THRESHOLD (default 8).
		# Each per-group log line includes "via {GPU-batched,CPU-per-genome}"
		# so the dashboard / human reader can see which path fired.
		if batch_fn is not None:
			if len(to_eval) >= 10:
				# Shape-grouped streaming path
				from collections import defaultdict as _defaultdict
				import time as _time
				import os as _os
				_log = getattr(self, "_log", None)
				_name = getattr(self, "name", "GA")

				# Auto-scale small-group threshold against dataset size.
				#
				# Rationale: GPU batched_train_offspring has ~constant per-call
				# overhead (kernel launch + setup). Per-call work scales with
				# n_examples × n_neurons. As n_examples grows, the fixed
				# overhead becomes a smaller fraction of wall time AND the
				# Metal queue serializes parallel single-genome calls anyway
				# (4 ThreadPool workers all share one Metal queue) — so
				# batching wins at smaller and smaller group sizes.
				#
				# Reference point: 1.1M neto-subsample → threshold 8 (empirical).
				# Scale inversely; clamp to [2, 16] to avoid pathological values.
				#
				# Env override: WNN_SMALL_GROUP_THRESHOLD wins over auto-scale.
				_evaluator = getattr(self, "_batch_evaluator", None)
				_n_train = getattr(_evaluator, "_kfold_n_train", None) if _evaluator else None
				if _n_train and _n_train > 0:
					_auto_threshold = max(2, min(16, int(8 * (1_100_000 / _n_train))))
				else:
					_auto_threshold = 8
				small_threshold = int(_os.environ.get("WNN_SMALL_GROUP_THRESHOLD", str(_auto_threshold)))

				shape_to_locals: dict = _defaultdict(list)
				for i, g in enumerate(to_eval):
					_n = tuple(getattr(g, "neurons_per_cluster", []) or [])
					_b = tuple(getattr(g, "bits_per_neuron", []) or [])
					shape_to_locals[(_n, _b)].append((i, g))

				if _log is not None:
					_log.info(
						f"[{_name}] Re-eval streaming: {len(to_eval)} genomes "
						f"→ {len(shape_to_locals)} shape groups "
						f"(threshold={small_threshold})"
					)

				new_metrics_indexed: list = [None] * len(to_eval)
				completed = 0
				best_ce_so_far: Optional[float] = None
				best_acc_so_far: Optional[float] = None
				# Track tracker access — same pattern as the main GA loop above.
				_has_tracker = bool(getattr(self, "_tracker", None) and getattr(self, "_tracker_experiment_id", None))

				# Small-group parallelism: same pattern as Phase 5.5
				# (architecture_strategies.py). Default 4 workers; B11 routes
				# single-genome calls to CPU so 4 threads parallelize cleanly
				# across CPU cores. Without this, a 5-genome small group runs
				# ~5x slower than necessary.
				_ga_parallel = int(_os.environ.get("WNN_GA_SMALL_GROUP_PARALLEL", "4"))
				from concurrent.futures import ThreadPoolExecutor as _TPE
				for shape, items in shape_to_locals.items():
					t0 = _time.time()
					if len(items) >= small_threshold:
						# Large group → GPU-batched (amortizes kernel launch)
						group_genomes = [g for _, g in items]
						group_results = batch_fn(group_genomes)
						path = "GPU-batched"
					else:
						# Small group → CPU-per-genome via ThreadPool (parallelism=4).
						# B11 routes single-genome calls to CPU; ThreadPool wraps
						# the iteration so 4 genomes run concurrently across cores.
						group_genomes = [g for _, g in items]
						if _ga_parallel > 1 and len(group_genomes) > 1:
							with _TPE(max_workers=min(_ga_parallel, len(group_genomes))) as _pool:
								group_results = list(_pool.map(lambda g: batch_fn([g])[0], group_genomes))
						else:
							group_results = [batch_fn([g])[0] for g in group_genomes]
						path = f"CPU-per-genome (p={min(_ga_parallel, len(group_genomes))})"
					elapsed = _time.time() - t0
					for (idx, _), r in zip(items, group_results):
						m = r if isinstance(r, Metrics) else IDSMetrics(
							ce=r.ce, acc=r.acc, f1=r.f1, fpr=r.fpr
						)
						new_metrics_indexed[idx] = m
						completed += 1
						if best_ce_so_far is None or _diag_scalar(m) < best_ce_so_far:
							best_ce_so_far = _diag_scalar(m)
						if best_acc_so_far is None or m.acc > best_acc_so_far:
							best_acc_so_far = m.acc
					if _log is not None:
						_n_tuple, _b_tuple = shape
						_n = _n_tuple[0] if _n_tuple else 0
						_b = _b_tuple[0] if _b_tuple else 0
						_log.info(
							f"[{_name}] Re-eval [{completed}/{len(to_eval)}] "
							f"n={_n} b={_b} group_size={len(items)} via {path} ({elapsed:.1f}s)"
						)
					# Push status to dashboard — current_iteration stays at 0
					# (pre-generation 1), but best_ce / best_accuracy / status_message
					# tick visibly so the dashboard isn't dark during seed re-eval.
					if _has_tracker:
						try:
							self._tracker.update_experiment_progress(
								self._tracker_experiment_id,
								current_iteration=0,
								best_ce=best_ce_so_far,
								best_accuracy=best_acc_so_far,
								status_message=f"Seed re-eval [{completed}/{len(to_eval)}] via {path}",
							)
						except Exception as e:
							if _log is not None:
								_log.warning(f"[{_name}] Re-eval tracker error: {e}")
				new_metrics = new_metrics_indexed
			else:
				# Small population — keep the single-call path (no streaming overhead)
				results = batch_fn(to_eval)
				new_metrics = [r if isinstance(r, Metrics) else IDSMetrics(ce=r.ce, acc=r.acc, f1=r.f1, fpr=r.fpr) for r in results]
		else:
			new_metrics = [IDSMetrics(ce=single_fn(g), acc=0.0) for g in to_eval]

		result = list(population)
		for idx, m in zip(unknown_indices, new_metrics):
			result[idx] = (result[idx][0], m)

		return result

	def _build_viable_population(
		self,
		target_size: int,
		generator_fn: Callable[[], T],
		batch_fn: Optional[Callable[[list[T]], list[tuple[float, float]]]],
		single_fn: Callable[[T], float],
		min_accuracy: float,
		seed_genomes: Optional[list[T]] = None,
		max_attempts: int = 10,
		generation: Optional[int] = None,
		total_generations: Optional[int] = None,
	):
		"""
		Build a population of viable candidates (accuracy >= min_accuracy).

		Returns list of (genome, Metrics) tuples.
		"""
		from wnn.ram.metrics import IDSMetrics, Metrics

		viable: list[tuple] = []
		filtered_count = 0

		batch_kwargs: dict = {"min_accuracy": min_accuracy}
		if generation is not None:
			batch_kwargs["generation"] = generation
		if total_generations is not None:
			batch_kwargs["total_generations"] = total_generations

		import time as _time
		known_fps: set = set()

		def _to_metrics(r) -> Metrics:
			"""Convert evaluator result to Metrics."""
			if isinstance(r, Metrics):
				return r
			return IDSMetrics(ce=r.ce, acc=r.acc, f1=r.f1, fpr=r.fpr,
						   threshold=getattr(r, 'threshold', None),
						   bit_accuracy=getattr(r, 'bit_accuracy', None))

		# Evaluate seed genomes (always accepted)
		if seed_genomes:
			unique_seeds = []
			for g in seed_genomes[:target_size]:
				fp = g.fingerprint() if hasattr(g, 'fingerprint') else id(g)
				if fp not in known_fps:
					known_fps.add(fp)
					unique_seeds.append(self.clone_genome(g))
			to_eval = unique_seeds
			self._log.info(f"[{self.name}] Evaluating {len(to_eval)} seed genomes...")
			t0 = _time.time()
			if batch_fn is not None:
				results = batch_fn(to_eval, **batch_kwargs)
				elapsed = _time.time() - t0
				metrics = [_to_metrics(r) for r in results]
				best_ce = min(_diag_scalar(m) for m in metrics) if metrics else 0.0
				best_acc = max(m.acc for m in metrics) if metrics else 0.0
				seed_label = _diag_label(metrics[0]) if metrics else "diag"
				self._log.info(f"[{self.name}] Seed eval: {len(to_eval)} genomes in {elapsed:.1f}s (best {seed_label}={best_ce:.4f}, Acc={best_acc:.2%})")
				for genome, m in zip(to_eval, metrics):
					viable.append((genome, m))
			else:
				for genome in to_eval:
					ce = single_fn(genome)
					viable.append((genome, IDSMetrics(ce=ce, acc=0.0)))
			self._log.info(f"[{self.name}] {len(viable)}/{target_size} viable after seed eval")

		# Generate new candidates until we have enough
		attempt = 0
		while len(viable) < target_size and attempt < max_attempts:
			attempt += 1
			needed = target_size - len(viable)
			batch_size = min(needed * 2, needed + 10)
			candidates = []
			for _ in range(batch_size):
				g = generator_fn()
				fp = g.fingerprint() if hasattr(g, 'fingerprint') else id(g)
				if fp not in known_fps:
					known_fps.add(fp)
					candidates.append(g)
			if not candidates:
				continue

			self._log.info(f"[{self.name}] Building population: attempt {attempt}, evaluating {len(candidates)} candidates ({len(viable)}/{target_size} viable)")
			t0 = _time.time()
			if batch_fn is not None:
				results = batch_fn(candidates, **batch_kwargs)
				elapsed = _time.time() - t0
				self._log.info(f"[{self.name}] Batch eval: {len(candidates)} candidates in {elapsed:.1f}s")
				for genome, r in zip(candidates, results):
					m = _to_metrics(r)
					if m.acc >= min_accuracy:
						viable.append((genome, m))
						if len(viable) >= target_size:
							break
					else:
						filtered_count += 1
			else:
				for genome in candidates:
					ce = single_fn(genome)
					viable.append((genome, IDSMetrics(ce=ce, acc=0.0)))
					if len(viable) >= target_size:
						break

		if filtered_count > 0:
			self._log.trace(f"[{self.name}] Filtered {filtered_count} candidates with accuracy < {min_accuracy:.2%}")

		if len(viable) < target_size:
			self._log.warning(f"[{self.name}] Warning: only {len(viable)}/{target_size} viable candidates after {max_attempts} attempts")

		return viable[:target_size]

	def _tournament_select(self, population: list[tuple[T, float, Optional[float]]], tournament_size: int = 3) -> T:
		"""Tournament selection using fitness scores (not raw CE).

		Uses pre-computed fitness scores from _current_fitness_scores if available,
		otherwise falls back to CE (population[i][1]).  Fitness scores align tournament
		selection with elite selection — both respect the fitness calculator.
		"""
		indices = self._rng.sample(range(len(population)), min(tournament_size, len(population)))
		scores = getattr(self, '_current_fitness_scores', None)
		if scores is not None and len(scores) == len(population):
			best_idx = min(indices, key=lambda i: scores[i])
		else:
			best_idx = min(indices, key=lambda i: population[i][1])
		return population[best_idx][0]
