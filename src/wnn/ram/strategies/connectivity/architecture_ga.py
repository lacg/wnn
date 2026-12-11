"""
ArchitectureGAStrategy — GA over ClusterGenome on the generic GA core

Split out of architecture_strategies.py (D3, 11/06/2026); that module
re-exports everything, so existing imports keep working.
"""

from __future__ import annotations

import json
import random
import threading
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, TYPE_CHECKING

from wnn.ram.genome import mode_or_midpoint
from wnn.ram.strategies.connectivity.neuron_caps import fit_genome
from wnn.ram.strategies.connectivity.framework import GAConfig, OptimizerResult, StopReason
from wnn.ram.strategies.connectivity.generic_ga import GenericGAStrategy
from wnn.ram.strategies.connectivity.adaptive_cluster import PhaseType
from wnn.ram.strategies.connectivity.genome_tracking import HAS_GENOME_TRACKING, TierConfig, GenomeConfig, GenomeRole
from wnn.ram.strategies.connectivity.architecture_mixin import ArchitectureStrategyMixin
from wnn.ram.strategies.connectivity.architecture_config import ArchitectureConfig
from wnn.ram.strategies.connectivity.checkpoint_manager import CheckpointConfig
from wnn.ram.strategies.phased import (
	PhasedCheckpointManager, PhaseCheckpoint, SaveCadence, ClusterGenomeCodec,
)
from wnn.ram.strategies.phased.worker_abi_guard import installed_worker_abi

if TYPE_CHECKING:
	from wnn.ram.strategies.connectivity.adaptive_cluster import (
		ClusterGenome,
		AdaptiveClusterConfig,
	)


def _cluster_band(per_cluster: Optional[list[tuple[int, int]]], c: int, lo: int, hi: int) -> tuple[int, int]:
	"""Cluster c's (min, max) band: its MCST per-cluster bounds when set, else the global band."""
	if per_cluster is not None and c < len(per_cluster):
		return per_cluster[c]
	return lo, hi


def _reference_view(reference: Sequence['ClusterGenome'] | None, num_clusters: int) -> list[tuple['ClusterGenome', list[int]]]:
	"""(genome, cluster_neuron_offsets) pairs for the reference genomes that have
	this phase's cluster count — offsets computed once per genome so per-cluster
	pooling is linear, not quadratic in num_clusters."""
	return [(g, g.cluster_neuron_offsets) for g in (reference or ()) if g.num_clusters == num_clusters]


def _ids_to_checkpoint(phase_name, iteration, population, best_genome,
                       best_fitness, threshold, extra_state) -> PhaseCheckpoint:
	"""IDS GA loop state → unified PhaseCheckpoint. `population` is a list of
	(genome, ce); only the genomes are persisted (each carries its own metrics via
	serialize, and resume re-evaluates anyway). patience_counter rides in the
	dedicated `patience` field; everything else (complete flag, config) in extra."""
	extra = dict(extra_state or {})
	patience = int(extra.pop("patience_counter", 0) or 0)
	bf = best_fitness if isinstance(best_fitness, (tuple, list)) else (best_fitness, None)
	return PhaseCheckpoint(
		phase_key=str(phase_name), phase_name=str(phase_name), strategy_type="GA",
		best_genome=best_genome,
		final_population=[g for g, _ce in population] if population else None,
		iterations_run=int(iteration), patience=patience,
		final_fitness=bf[0] if len(bf) > 0 else None,
		final_accuracy=bf[1] if len(bf) > 1 else None,
		final_threshold=threshold,
		extra=extra,
	)


def _ids_resume_from_checkpoint(ckpt: PhaseCheckpoint) -> dict:
	"""Inverse: PhaseCheckpoint → the resume_state dict the GA loop expects. ce is
	a placeholder (resume discards it and re-evaluates); patience_counter is read
	back from the dedicated field; complete/config come from extra."""
	pop = [(g, (g.metrics.ce if getattr(g, "metrics", None) else 0.0))
	       for g in (ckpt.final_population or [])]
	extra = dict(ckpt.extra or {})
	extra.setdefault("patience_counter", ckpt.patience)
	return {
		"current_iteration": ckpt.iterations_run,
		"population": pop,
		"best_genome": ckpt.best_genome,
		"best_fitness": (ckpt.final_fitness, ckpt.final_accuracy),
		"current_threshold": ckpt.final_threshold,
		"config": extra.get("config", {}),
		"extra_state": extra,
	}


class ArchitectureGAStrategy(ArchitectureStrategyMixin, GenericGAStrategy['ClusterGenome']):
	"""
	Genetic Algorithm for architecture (bits, neurons per cluster) optimization.

	Inherits core GA loop from GenericGAStrategy, implements ClusterGenome operations.
	Uses ArchitectureStrategyMixin for shared functionality (Metal cleanup, shutdown, etc.)

	Features:
	- Rust/Metal batch evaluation (default when available)
	- Rust-based offspring search with threshold (when cached_evaluator provided)
	- Population seeding from previous phases
	- Checkpoint/resume support for long runs
	"""

	def __init__(
		self,
		arch_config: ArchitectureConfig,
		ga_config: Optional[GAConfig] = None,
		seed: Optional[int] = None,
		logger: Optional[Callable[[str], None]] = None,
		batch_evaluator: Optional[Any] = None,
		cached_evaluator: Optional[Any] = None,  # BaseEvaluator for Rust search_offspring
		checkpoint_config: Optional[CheckpointConfig] = None,  # Checkpoint configuration
		phase_name: str = "GA Optimization",  # Phase name for checkpoints
		shutdown_check: Optional[Callable[[], bool]] = None,  # Callable returning True if shutdown requested
	):
		super().__init__(config=ga_config, seed=seed, logger=logger)
		self._arch_config = arch_config
		self._batch_evaluator = batch_evaluator
		# Use cached_evaluator if provided, or check if batch_evaluator has search_offspring
		if cached_evaluator is not None:
			self._cached_evaluator = cached_evaluator
		elif batch_evaluator is not None and hasattr(batch_evaluator, 'search_offspring'):
			self._cached_evaluator = batch_evaluator
		else:
			self._cached_evaluator = None
		self._checkpoint_config = checkpoint_config
		self._phase_name = phase_name
		self._shutdown_check = shutdown_check
		if not 0.0 <= self._config.immigrant_fraction <= 1.0:
			raise ValueError(f"immigrant_fraction={self._config.immigrant_fraction} must be in [0, 1]")
		# JOINT is selected ONLY by the explicit ga_joint_mutation flag; every
		# existing optimize_* combination keeps its _derive_phase_type mapping.
		self._phase_type = PhaseType.JOINT if arch_config.joint_mutation else self._derive_phase_type()

	@property
	def name(self) -> str:
		return "ArchitectureGA"

	def genome_to_config(self, genome: 'ClusterGenome') -> Optional['GenomeConfig']:
		"""Convert a ClusterGenome to a GenomeConfig for tracking."""
		return self._genome_to_config_impl(genome)

	def clone_genome(self, genome: 'ClusterGenome') -> 'ClusterGenome':
		return genome.clone()

	def mutate_genome(self, genome: 'ClusterGenome', mutation_rate: float) -> 'ClusterGenome':
		"""Phase-aware mutation dispatching to ClusterGenome.mutate()."""
		from wnn.ram.strategies.connectivity.adaptive_cluster import AdaptiveClusterConfig
		self._ensure_rng()
		cfg = self._arch_config
		mutation_config = AdaptiveClusterConfig(
			min_bits=cfg.min_bits, max_bits=cfg.max_bits,
			min_neurons=cfg.min_neurons, max_neurons=cfg.max_neurons,
			neuron_bounds_per_cluster=cfg.neuron_bounds_per_cluster,
			bits_bounds_per_cluster=cfg.bits_bounds_per_cluster,
		)
		tib = cfg.total_input_bits or 64
		mutant = genome.mutate(self._phase_type, mutation_rate, mutation_config, tib, self._rng, cfg.connectivity_prior)
		return self._project_rf(mutant)

	def crossover_genomes(self, parent1: 'ClusterGenome', parent2: 'ClusterGenome') -> 'ClusterGenome':
		"""Phase-aware crossover dispatching to ClusterGenome.crossover()."""
		self._ensure_rng()
		return self._project_rf(parent1.crossover(parent2, self._phase_type, self._rng))

	def _project_rf(self, genome: 'ClusterGenome') -> 'ClusterGenome':
		"""ids_receptive_fields: every genome this strategy builds or edits in
		Python (random init, immigrants, seed-population mutants, the Python
		breeding fallback). Off = untouched, no RNG draw.
		_ensure_rng here, not at the call sites: optimize() seeds the RNG only
		when it picks a random train subset, so a phased run (train_subset_idx
		given) reached the seed projection with _rng=None (flows 7452/7454)."""
		from wnn.ram.strategies.connectivity.receptive_fields import project_if_on
		if self._arch_config.receptive_fields is not None:
			self._ensure_rng()
		return project_if_on(self._arch_config.receptive_fields, genome, self._rng)

	def create_random_genome(self, reference: Sequence['ClusterGenome'] | None = None) -> 'ClusterGenome':
		"""
		Fresh genome — random init (reference=None) or an immigrant into a live
		population (reference = that population's genomes; see create_immigrant).

		A dimension the phase OPTIMIZES is sampled inside its band (bits from
		bits_grid ∩ band when a grid is set, else uniform). A dimension it does
		NOT optimize follows the phase: it is inherited from `reference` through
		mode_or_midpoint — per cluster, the mode of the reference's values,
		falling back to the band midpoint, clamped — the SAME convention as the
		Rust neurons operator. default_bits/default_neurons are NOT consulted
		(IDS-17: the hard-coded 8 bred 34/8 hybrids in a min_bits=34 phase).

		Bits are per-neuron (flat list). Per-cluster MCST bounds override the
		global band for their cluster.
		"""
		self._ensure_rng()
		cfg = self._arch_config
		if cfg.token_frequencies is not None:
			return self._create_frequency_scaled_genome(reference)
		return self._build_genome(reference, None)

	def create_immigrant(self, reference: Sequence['ClusterGenome']) -> 'ClusterGenome':
		"""Base-class hook: an immigrant inherits the non-optimized dimensions
		from the population it joins."""
		return self.create_random_genome(reference)

	def _create_frequency_scaled_genome(self, reference: Sequence['ClusterGenome'] | None) -> 'ClusterGenome':
		"""LM-era init: optimized dimensions scale with token frequency
		(min + f·(max−min), per cluster); non-optimized ones follow the phase
		exactly as in create_random_genome."""
		cfg = self._arch_config
		freqs = cfg.token_frequencies
		max_freq = max(freqs) if freqs else 1
		norm_freqs = [f / max_freq if max_freq > 0 else 0 for f in freqs]
		return self._build_genome(reference, norm_freqs)

	def _build_genome(self, reference: Sequence['ClusterGenome'] | None, freqs: list[float] | None) -> 'ClusterGenome':
		"""Assemble neurons → per-neuron bits → connections for one genome.
		`freqs` (per cluster, in [0, 1]) selects frequency scaling over uniform
		sampling for the optimized dimensions."""
		from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome, generate_connections

		cfg = self._arch_config
		ref = _reference_view(reference, cfg.num_clusters)
		neurons: list[int] = []
		bits_per_neuron: list[int] = []
		for c in range(cfg.num_clusters):
			f = freqs[c] if freqs is not None else None
			n = self._new_cluster_neurons(c, ref, f)
			neurons.append(n)
			bits_per_neuron.extend(self._new_neuron_bits(c, n, ref, f))
		if cfg.max_neurons_total is not None or cfg.max_neurons_per_cluster is not None:
			# Fit BEFORE drawing connections (same rule as Rust; no RNG, so the
			# default path's draw order is untouched).
			fitted = fit_genome(ClusterGenome(bits_per_neuron=bits_per_neuron, neurons_per_cluster=neurons),
			                    cfg.max_neurons_per_cluster, cfg.max_neurons_total, cfg.min_neurons)
			bits_per_neuron, neurons = fitted.bits_per_neuron, fitted.neurons_per_cluster

		connections = None
		if cfg.total_input_bits is not None:
			connections = generate_connections(bits_per_neuron, cfg.total_input_bits, self._rng.randint(0, 2**63),
			                                   cfg.connectivity_prior)
		genome = ClusterGenome(bits_per_neuron=bits_per_neuron, neurons_per_cluster=neurons, connections=connections)
		return self._project_rf(genome)

	def _phase_optimizes(self, flag: bool) -> bool:
		"""Whether this phase optimizes a dimension: its optimize_* flag, or JOINT
		(ga_joint_mutation mutates neurons AND bits, so its immigrants sample both
		inside the band instead of inheriting the population's mode)."""
		return flag or getattr(self, '_phase_type', None) == PhaseType.JOINT

	def _new_cluster_neurons(self, c: int, ref: list[tuple['ClusterGenome', list[int]]], freq: float | None) -> int:
		"""Neuron count for cluster c: sampled/scaled when optimizing neurons,
		else inherited from the reference population (mode_or_midpoint)."""
		cfg = self._arch_config
		lo, hi = _cluster_band(cfg.neuron_bounds_per_cluster, c, cfg.min_neurons, cfg.max_neurons)
		if not self._phase_optimizes(cfg.optimize_neurons):
			return mode_or_midpoint([g.neurons_per_cluster[c] for g, _ in ref], lo, hi)
		if freq is not None:
			return max(lo, min(hi, int(lo + freq * (hi - lo))))
		return self._rng.randint(lo, hi)

	def _new_neuron_bits(self, c: int, n: int, ref: list[tuple['ClusterGenome', list[int]]], freq: float | None) -> list[int]:
		"""Bits for the n neurons of cluster c: from bits_grid ∩ band (or
		uniform / frequency-scaled) when optimizing bits, else the reference
		population's mode for that cluster (mode_or_midpoint)."""
		cfg = self._arch_config
		lo, hi = _cluster_band(cfg.bits_bounds_per_cluster, c, cfg.min_bits, cfg.max_bits)
		if not self._phase_optimizes(cfg.optimize_bits):
			pooled = [b for g, off in ref for b in g.bits_per_neuron[off[c]:off[c + 1]]]
			return [mode_or_midpoint(pooled, lo, hi)] * n
		if freq is not None:
			return [max(lo, min(hi, int(lo + freq * (hi - lo))))] * n
		grid = [b for b in (cfg.bits_grid or ()) if lo <= b <= hi]
		return [self._rng.choice(grid) if grid else self._rng.randint(lo, hi) for _ in range(n)]

	# =========================================================================
	# Hooks: Rust-accelerated offspring generation + lifecycle
	# =========================================================================

	def _generate_offspring(self, population, n_needed, threshold, generation):
		"""Generate offspring via Rust search_offspring or Python fallback.
		With immigrant_fraction > 0 (Rust path), round(f·n_needed) slots are fresh
		phase-following immigrants scored like the bred offspring; the rest are
		bred by Rust. f = 0 → the original path, no extra RNG draws."""
		# Random-search baseline: bypass the Rust breeding path (it tournaments/
		# crosses/mutates) — the base implementation samples fresh random genomes
		# and still evaluates through the Rust batch evaluator.
		if getattr(self._config, 'random_search', False):
			return super()._generate_offspring(population, n_needed, threshold, generation)
		if self._cached_evaluator is None:
			# The Python breeding fallback has no dedupe operator (Rust-only):
			# refuse rather than silently run a different GA. JOINT and
			# immigrant_fraction both work on this path.
			if self._arch_config.dedupe_neurons:
				raise NotImplementedError("ga_dedupe_neurons needs the Rust offspring path (a cached IDS evaluator)")
			if self._arch_config.crossover_bits != "inherit":
				raise NotImplementedError("ga_crossover_bits needs the Rust offspring path (a cached IDS evaluator)")
			if self._arch_config.max_neurons_total is not None:
				raise NotImplementedError("max_neurons_total needs the Rust offspring path (a cached IDS evaluator)")
			if self._arch_config.max_neurons_per_cluster is not None:
				raise NotImplementedError("max_neurons_per_cluster needs the Rust offspring path (a cached IDS evaluator)")
			return super()._generate_offspring(population, n_needed, threshold, generation)
		n_immigrants = round(self._config.immigrant_fraction * n_needed)
		offspring = self._rust_offspring(population, n_needed - n_immigrants, threshold, generation)
		if n_immigrants > 0:
			offspring += self._evaluated_immigrants(population, n_immigrants)
		return offspring

	def _phase_mutation_rates(self, rate: float) -> tuple[float, float]:
		"""(bits_mutation_rate, neurons_mutation_rate) for this phase.

		Each single-dimension phase uses `rate` for its own dimension, 0.0 for
		the others. BITS and CONNECTIONS both drive their kernel off
		`bits_mutation_rate`: Rust's mutate_connections_phase gates on that field
		too, so despite the name it is the phase's generic rate. JOINT runs all
		three mutations, each at `rate` (no new rates invented)."""
		if self._phase_type == PhaseType.NEURONS:
			return 0.0, rate
		if self._phase_type == PhaseType.JOINT:
			return rate, rate
		return rate, 0.0

	def _rust_offspring(self, population, n_needed, threshold, generation):
		"""Rust-bred offspring: tournament + crossover + mutation + eval in one call."""
		cfg = self._config
		arch_cfg = self._arch_config
		bits_mutation_rate, neurons_mutation_rate = self._phase_mutation_rates(cfg.mutation_rate)

		# fitness_percentile controls selectivity: generate a larger pool,
		# rank by fitness, keep only the top fraction → return exactly n_needed.
		# e.g. percentile=0.75 → generate ceil(24/0.75)=32, rank, keep best 24.
		import math
		pct = cfg.fitness_percentile if cfg.fitness_percentile and 0 < cfg.fitness_percentile < 1.0 else None
		generate_count = math.ceil(n_needed / pct) if pct else n_needed

		# Convert (genome, Metrics) to (genome, ce_float) for Rust evaluator
		rust_population = [(t[0], t[1].ce) for t in population]

		# Pre-compute fitness scores so tournament selection uses the
		# same metric as elite selection (e.g. HarmonicRank), not raw CE
		fitness_scores = None
		if self._fitness_calculator is not None:
			pop_metrics_list = [t[1] for t in population]
			fitness_scores = self._fitness_calculator.fitness(pop_metrics_list)

		search_result = self._cached_evaluator.search_offspring(
			population=rust_population,
			target_count=generate_count,
			max_attempts=generate_count * 5,
			accuracy_threshold=threshold,
			min_bits=arch_cfg.min_bits,
			max_bits=arch_cfg.max_bits,
			min_neurons=arch_cfg.min_neurons,
			max_neurons=arch_cfg.max_neurons,
			bits_mutation_rate=bits_mutation_rate,
			neurons_mutation_rate=neurons_mutation_rate,
			crossover_rate=cfg.crossover_rate,
			tournament_size=cfg.tournament_size,
			train_subset_idx=self._phase_train_idx,
			eval_subset_idx=0,
			seed=self._offspring_seed,
			logger=self._log,
			generation=generation,
			total_generations=cfg.generations,
			return_best_n=True,
			mutable_clusters=arch_cfg.mutable_clusters,
			phase_type=int(self._phase_type),
			fitness_scores=fitness_scores,
			cluster_crossover_ratio=arch_cfg.cluster_crossover_ratio,
			pool_shuffle_ratio=arch_cfg.pool_shuffle_ratio,
			assortative_mating_ratio=arch_cfg.assortative_mating_ratio,
			dedupe_neurons=arch_cfg.dedupe_neurons,
			dedupe_fill=arch_cfg.dedupe_fill,
			crossover_bits=arch_cfg.crossover_bits,
			max_neurons_total=arch_cfg.max_neurons_total,
			max_neurons_per_cluster=arch_cfg.max_neurons_per_cluster,
		)

		# Convert to (genome, Metrics) tuples, rank by fitness, return best n_needed
		offspring = [
			(g, g.metrics)
			for g in search_result.genomes
			if hasattr(g, 'metrics') and g.metrics is not None
		]

		if pct and len(offspring) > n_needed:
			scores = self._fitness_calculator.fitness([t[1] for t in offspring])
			ranked = sorted(zip(offspring, scores), key=lambda x: x[1])
			offspring = [item for item, _ in ranked[:n_needed]]

		return offspring

	def _evaluated_immigrants(self, population, count: int):
		"""IDS-26 P2: `count` fresh immigrants (create_immigrant follows the phase:
		non-optimized dims from the live population), scored on the SAME fold and
		evaluator call as the Rust offspring, returned as (genome, Metrics). They
		join the offspring pool unfiltered and must win the μ+λ truncation."""
		reference = [t[0] for t in population]
		immigrants = [self.create_immigrant(reference) for _ in range(count)]
		metrics = self._cached_evaluator.evaluate_offspring_batch(immigrants, self._phase_train_idx)
		self._log.info(f"[{self.name}] Immigrants: {count} evaluated "
		               f"(immigrant_fraction={self._config.immigrant_fraction})")
		return list(zip(immigrants, metrics))

	def _on_reseed(self, generation):
		"""Seed for this generation's Rust offspring generator (WNN-1). Was
		`int(time.time()*1000) % 2**16 + generation` — wall-clock, so an IDS GA run
		was not reproducible from its seed even straight-through."""
		self._offspring_seed = self._derive_seed(generation, self.RNG_STREAM_OFFSPRING)

	def _on_generation_start(self, generation, **ctx):
		"""IDS-specific per-gen work (Baldwin generation tracking + Metal cleanup),
		then the SHARED cooperative-cancel + adaptive crash-save
		(_checkpoint_and_maybe_stop, base) using _build_checkpoint below."""
		# Update evaluator generation for adaptive evaluation (Baldwin effect)
		evaluator = self._cached_evaluator or self._batch_evaluator
		if evaluator is not None and hasattr(evaluator, 'set_generation'):
			evaluator.set_generation(generation, total_generations=ctx.get('total_generations'))

		# Metal cleanup (every generation except first)
		if generation > 0 and self._cached_evaluator is not None:
			self._cleanup_metal(generation, log_interval=10)

		# Shared: adaptive crash-save (cadence-throttled) + cooperative shutdown.
		super()._on_generation_start(generation, **ctx)

	def _rescore_carried(self, generation, genomes):
		"""ids_fold_rotation (IDS-76): hold generation `generation`'s K-fold
		partition; when that re-draws it, re-score `genomes` (elites + incumbent,
		chosen on the previous partition) with the call that scores offspring and
		immigrants — the K-fold CV mean on the new partition. Off, or partition
		unchanged (generation 0 on the fixed folds): None, nothing re-scored."""
		evaluator = self._cached_evaluator
		if evaluator is None or not getattr(evaluator, "fold_rotation", False):
			return None
		self._require_absolute_fitness()
		if not evaluator.begin_generation_folds(generation):
			return None
		metrics = evaluator.evaluate_offspring_batch(genomes, self._phase_train_idx)
		self._log.info(f"[{self.name}] Fold rotation: gen {generation + 1} partition re-drawn; "
		               f"re-scored {len(genomes) - 1} elites + the incumbent")
		return metrics

	def _require_absolute_fitness(self) -> None:
		"""A re-scored incumbent is compared by its fitness ALONE, which only means
		something when a genome's score does not depend on the pool."""
		aggregation = getattr(self._fitness_calculator, "aggregation", None)
		if aggregation != "desirability":
			raise ValueError(
				f"ids_fold_rotation=true needs fitness_aggregation='desirability' (absolute per genome); "
				f"got {aggregation!r}")

	def _restore_fixed_folds(self) -> None:
		"""ids_fold_rotation: put the K-fold partition back to generation 0 after
		the stage, so a later phase starts from the fixed folds."""
		evaluator = self._cached_evaluator
		if evaluator is not None and getattr(evaluator, "fold_rotation", False):
			evaluator.begin_generation_folds(0)

	def _build_checkpoint(self, generation, genomes, ctx, complete):
		"""IDS GA loop state → PhaseCheckpoint. `genomes` are bare (already
		unpacked by the shared path); _ids_to_checkpoint expects (genome, ce)
		pairs but only reads the genome, so pair with a placeholder ce."""
		return _ids_to_checkpoint(
			self._phase_name, generation,
			[(g, None) for g in genomes],
			ctx.get('best_genome'),
			(ctx.get('best_fitness'), ctx.get('best_accuracy')),
			ctx.get('threshold', 0.0),
			{'patience_counter': getattr(ctx.get('early_stopper'), '_patience_counter', 0),
			 'complete': complete},
		)

	# =========================================================================
	# Simplified optimize: setup + super() + test evaluation
	# =========================================================================

	def _resume_from_checkpoint(self, initial_population):
		"""Resume the GA from this phase's checkpoint when there is a usable one;
		return the population to seed with (the caller's on a fresh start).

		``load()`` returns None when the worker-ABI guard refuses the checkpoint
		(IDS-81: saved under another worker ABI, or legacy with none) — the phase
		then starts fresh from the provided seeds, never mixing two trainer
		lineages in one result."""
		_ckpt = self._checkpoint_mgr.load() if self._checkpoint_mgr.has_checkpoint() else None
		if _ckpt is None:
			return initial_population
		resume_state = _ids_resume_from_checkpoint(_ckpt)
		_extra = resume_state.get('extra_state') or {}
		_resume_pop = [g for g, _ in resume_state['population']]
		# GUARD: a completion checkpoint is written with population=[] +
		# complete=True purely as a "done" marker (see the final save below).
		# Resuming from it would seed an EMPTY population and offset the
		# generation counter — silently poisoning the run. Never resume from
		# a complete OR empty checkpoint; fall back to a fresh start (the
		# provided grid-seeded initial_population) and say so loudly.
		if _extra.get('complete') or not _resume_pop:
			reason = "marked complete" if _extra.get('complete') else "has an empty population"
			self._log.warning(
				f"[{self.name}] Checkpoint {reason} — NOT resuming from it; "
				f"starting fresh from the provided seed population.")
		else:
			self._log.info(f"[{self.name}] Resuming from checkpoint at generation {resume_state['current_iteration']}")
			# Restore population as initial_population (will be re-evaluated).
			initial_population = _resume_pop
			# Restore GA control state so resume CONTINUES from the exact stop.
			# The checkpoint is saved in _on_generation_start with
			# iterations_run=generation (the IN-PROGRESS gen, whose population +
			# patience are the post-(gen-1) state), so we resume AT that gen — NOT
			# +1, which would SKIP the in-progress gen and drop its patience tick.
			# (threshold is a pure function of generation, so it follows start_gen;
			#  best_fitness is recomputed from the restored population.)
			# Shared template entry point (WNN-1): generation + the FULL
			# early-stopper / adaptive-scaler snapshot, same as the controller.
			self.resume_state_from_checkpoint(_ckpt)
		return initial_population

	def optimize(
		self,
		evaluate_fn: Callable[['ClusterGenome'], float] = None,
		initial_genome: Optional['ClusterGenome'] = None,
		initial_population: Optional[list['ClusterGenome']] = None,
		batch_evaluate_fn: Optional[Callable[[list['ClusterGenome']], list[tuple[float, float]]]] = None,
		**kwargs,
	) -> OptimizerResult['ClusterGenome']:
		"""
		Run GA with optional Rust acceleration.

		Sets up Rust state, delegates to unified loop in base class (which uses
		our _generate_offspring override for Rust-accelerated offspring), then
		runs test summary on full data.
		"""
		import time

		# Checkpoint manager setup. Resume state (consumed by _run_optimization_loop):
		# default to a fresh run; overwritten below if a checkpoint is loaded.
		self.restore_resume_state(0)
		self._checkpoint_mgr: Optional[PhasedCheckpointManager] = None
		cfg_ck = self._checkpoint_config
		if cfg_ck and cfg_ck.enabled and cfg_ck.checkpoint_dir:
			# Unified store (same as the controller): codec-based yaml.gz + adaptive
			# cadence. Path stem matches the legacy "{prefix}_ga.json" so a worker
			# restart resumes pre-migration .json checkpoints (find_checkpoint_file).
			self._checkpoint_mgr = PhasedCheckpointManager(
				cfg_ck.checkpoint_dir / f"{cfg_ck.filename_prefix}_ga",
				ClusterGenomeCodec(),
				SaveCadence(cfg_ck.target_loss_seconds, cfg_ck.max_interval),
				logger=self._log.info,
				worker_abi=installed_worker_abi(),
			)
			initial_population = self._resume_from_checkpoint(initial_population)

		# Set up phase state for Rust acceleration
		if self._cached_evaluator is not None:
			# Use explicit train subset if provided (phased_search cycles through subsets),
			# otherwise pick randomly. Ensures different phases use different data.
			if 'train_subset_idx' in kwargs:
				self._phase_train_idx = kwargs.pop('train_subset_idx')
			else:
				self._ensure_rng()
				self._phase_train_idx = self._cached_evaluator.random_train_idx(self._rng)
			_describe = getattr(self._cached_evaluator, 'describe_fitness_folds', None)
			_folds = _describe(self._phase_train_idx) if _describe else f"train subset {self._phase_train_idx}"
			self._log.info(f"[{self.name}] Fitness: {_folds}")
			cfg = self._config

			# Ensure all seed genomes have connections
			if initial_population:
				for g in initial_population:
					if not g.has_connections():
						g.initialize_connections(self._cached_evaluator.total_input_bits,
						                         prior=self._arch_config.connectivity_prior)

				# Expand population with mutations if needed (unless seed_only)
				seed_count = len(initial_population)
				need_count = cfg.population_size - seed_count
				if need_count > 0 and not cfg.seed_only and not cfg.fresh_population:
					from wnn.ram.strategies.connectivity.adaptive_cluster import AdaptiveClusterConfig
					arch_cfg = self._arch_config
					mutation_config = AdaptiveClusterConfig(
						min_bits=arch_cfg.min_bits,
						max_bits=arch_cfg.max_bits,
						min_neurons=arch_cfg.min_neurons,
						max_neurons=arch_cfg.max_neurons,
						neuron_bounds_per_cluster=arch_cfg.neuron_bounds_per_cluster,
						bits_bounds_per_cluster=arch_cfg.bits_bounds_per_cluster,
					)
					mutation_rate = 0.3
					expanded = list(initial_population)
					# Dedup: track known fingerprints to avoid duplicate mutants
					known_fps = set()
					for g in initial_population:
						if hasattr(g, 'fingerprint'):
							known_fps.add(g.fingerprint())
					for i in range(need_count):
						seed = initial_population[i % seed_count]
						mutated = seed.mutate(
							self._phase_type, mutation_rate,
							mutation_config,
							self._cached_evaluator.total_input_bits,
							self._rng,
							arch_cfg.connectivity_prior,
						)
						# Re-mutate if duplicate (up to 3 retries)
						if hasattr(mutated, 'fingerprint'):
							for _ in range(3):
								fp = mutated.fingerprint()
								if fp not in known_fps:
									break
								mutated = seed.mutate(
									self._phase_type, mutation_rate,
									mutation_config,
									self._cached_evaluator.total_input_bits,
									self._rng,
									arch_cfg.connectivity_prior,
								)
							known_fps.add(mutated.fingerprint())
						expanded.append(mutated)
					initial_population = expanded

			arch_cfg = self._arch_config
			if initial_population and (arch_cfg.max_neurons_total is not None
			                           or arch_cfg.max_neurons_per_cluster is not None):
				# Seeds (grid top-K, resumed or leaderboard pops) and their mutants
				# join the GA inside the caps and the budget, like every Rust offspring.
				initial_population = [fit_genome(g, arch_cfg.max_neurons_per_cluster, arch_cfg.max_neurons_total,
				                                 arch_cfg.min_neurons)
				                      for g in initial_population]

			if initial_population and self._arch_config.receptive_fields is not None:
				# ids_receptive_fields: seeds (grid top-K, resumed or leaderboard
				# pops) and their mutants join the GA inside the families. Seeds
				# from an RF grid are already valid -> unchanged, metrics kept.
				initial_population = [self._project_rf(g.clone()) for g in initial_population]

			if cfg.fresh_population:
				initial_population = None

			# Wrap cached evaluator as batch_evaluate_fn
			evaluator = self._cached_evaluator
			phase_train_idx = self._phase_train_idx
			batch_evaluate_fn = lambda genomes, min_accuracy=None: evaluator.evaluate_batch(
				genomes,
				train_subset_idx=phase_train_idx,
				eval_subset_idx=0,
				logger=self._log,
				min_accuracy=min_accuracy,
			)

		elif self._batch_evaluator is not None and batch_evaluate_fn is None:
			batch_evaluate_fn = lambda genomes, min_accuracy=None: self._batch_evaluator.evaluate_batch(
				genomes, logger=self._log, min_accuracy=min_accuracy,
			)

		# Start live progress observer — covers genesis, re-evaluation, and all generations
		observer = self._start_live_observer()
		try:
			# Delegate to unified loop (uses our _generate_offspring override)
			result = super().optimize(
				evaluate_fn=evaluate_fn,
				initial_genome=initial_genome,
				initial_population=initial_population,
				batch_evaluate_fn=batch_evaluate_fn,
				**kwargs,
			)
		finally:
			self._stop_live_observer(observer)
			self._restore_fixed_folds()

		# Test summary (Rust path only: full-data evaluation)
		if self._cached_evaluator is not None:
			result = self._run_test_summary(result)

		# Flip the per-gen checkpoint to complete=True. Resume logic uses this
		# flag to decide whether to re-enter the GA loop (False) or skip the
		# experiment entirely (True; already done).
		# NEVER flip on SHUTDOWN: _on_generation_start just wrote the resume
		# checkpoint (population + gen + patience) for exactly this case, and
		# flipping would clobber it with the empty "done" marker — the next
		# admission would then see complete=True and restart from gen 1
		# (flow 4326 lost 83 gens to this on 09/07/2026; graceful stops broke
		# resume while hard kills — which skip this code — preserved it).
		if self._checkpoint_mgr is not None and result is not None \
				and getattr(result, 'stop_reason', None) == StopReason.SHUTDOWN:
			self._log.info(
				f"[{self.name}] Stopped by shutdown — keeping the resume checkpoint "
				f"(complete flag NOT set; next admission resumes from the saved gen)")
		elif self._checkpoint_mgr is not None and result is not None:
			try:
				final_iter = getattr(result, 'iterations_run', None) or self._config.generations
				best_genome = getattr(result, 'best_genome', None)
				best_fitness = getattr(result, 'best_fitness', None)
				if best_genome is not None:
					self._checkpoint_mgr.save(_ids_to_checkpoint(
						self._phase_name, int(final_iter) - 1,
						[],  # no need to persist final pop; experiment-level checkpoint covers it
						best_genome,
						best_fitness if best_fitness is not None else (0.0, 0.0),
						0.0,
						{'complete': True},
					))
			except Exception as exc:
				self._log.warning(f"[{self.name}] Could not flip checkpoint complete=True: {exc}")

		return result
