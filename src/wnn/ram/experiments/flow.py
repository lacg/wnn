"""
Flow Orchestration

A Flow is a sequence of experiments (like the current 6-phase pass).
This module provides:
- FlowConfig for defining flows
- Flow class for executing flows
- Factory methods for common patterns (standard-6-phase)
"""

import gzip
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from wnn.ram.fitness import FitnessCalculatorType
from wnn.ram.experiments.experiment import Experiment, ClusterType, ExperimentConfig, ExperimentResult, ExperimentType, StageMode
from wnn.ram.experiments.dashboard_client import DashboardClient, FlowConfig as APIFlowConfig
from wnn.ram.experiments.test_cache_scope import TestCacheScope
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
from wnn.ram.strategies.phased.worker_abi_guard import completed_phase_refusal, installed_worker_abi


class FlowStoppedError(Exception):
	"""Raised when a flow is stopped due to shutdown request."""
	pass


@dataclass
class FlowConfig:
	"""
	Configuration for a flow (sequence of experiments).

	A flow defines:
	- A name and description
	- A list of experiment configurations in sequence
	- Optional seed checkpoint to start from
	- Shared parameters (tier config, etc.)
	"""

	name: str
	experiments: list[ExperimentConfig]
	description: Optional[str] = None
	seed_checkpoint_path: Optional[str] = None

	# Shared architecture config
	tier_config: Optional[list[tuple[Optional[int], int, int]]] = None
	optimize_tier0_only: bool = False
	context_size: int = 4

	# Shared optimization params
	patience: int = 3
	check_interval: int = 10
	threshold_delta: float = 0.01
	threshold_reference: int = 1000
	fitness_percentile: Optional[float] = None

	# Fitness calculator settings
	fitness_calculator_type: FitnessCalculatorType = FitnessCalculatorType.NORMALIZED
	fitness_weight_ce: float = 1.0
	fitness_weight_acc: float = 1.0
	fitness_weight_f1: float = 0.0
	fitness_weight_fpr: float = 0.0
	# Rank-combine step: "harmonic" (the banked WHM) | "arithmetic" | "zscore".
	fitness_aggregation: str = "harmonic"
	fitness_f1_anchor: Optional[float] = None
	fitness_acc_anchor: Optional[float] = None
	fitness_zrank_clamp: float = 3.0

	# Random seed
	seed: Optional[int] = None

	@classmethod
	def standard_6_phase(
		cls,
		name: str,
		ga_generations: int = 250,
		ts_iterations: int = 250,
		population_size: int = 50,
		neighbors_per_iter: int = 50,
		patience: int = 3,
		phase_order: Literal["neurons_first", "bits_first"] = "neurons_first",
		tier_config: Optional[list[tuple[Optional[int], int, int]]] = None,
		optimize_tier0_only: bool = False,
		context_size: int = 4,
		fitness_percentile: Optional[float] = None,
		fitness_calculator_type: FitnessCalculatorType = FitnessCalculatorType.NORMALIZED,
		fitness_weight_ce: float = 1.0,
		fitness_weight_acc: float = 1.0,
		fitness_weight_f1: float = 0.0,
		fitness_weight_fpr: float = 0.0,
		seed: Optional[int] = None,
		description: Optional[str] = None,
		seed_checkpoint_path: Optional[str] = None,
	) -> "FlowConfig":
		"""
		Create a standard 6-phase flow configuration.

		This matches the existing PhasedSearchRunner's behavior:
		- Phase 1a/1b: GA/TS for first dimension (neurons or bits)
		- Phase 2a/2b: GA/TS for second dimension
		- Phase 3a/3b: GA/TS for connections

		Args:
			name: Flow name
			ga_generations: GA generations per phase
			ts_iterations: TS iterations per phase
			population_size: GA population / TS neighbor cache size
			neighbors_per_iter: TS neighbors per iteration
			patience: Early stopping patience
			phase_order: "neurons_first" or "bits_first"
			tier_config: Tiered architecture config
			optimize_tier0_only: Only mutate tier0 clusters
			fitness_percentile: Fitness percentile filter
			fitness_calculator_type: Fitness calculator type (NORMALIZED, HARMONIC_RANK, etc.)
			fitness_weight_ce: Weight for CE in fitness calculation
			fitness_weight_acc: Weight for accuracy in fitness calculation
			seed: Random seed
			description: Optional description
			seed_checkpoint_path: Optional checkpoint to seed from

		Returns:
			FlowConfig for standard 6-phase search
		"""
		if phase_order == "bits_first":
			phases = [
				("Phase 1a: GA Bits", "ga", True, False, False),
				("Phase 1b: TS Bits", "ts", True, False, False),
				("Phase 2a: GA Neurons", "ga", False, True, False),
				("Phase 2b: TS Neurons", "ts", False, True, False),
				("Phase 3a: GA Connections", "ga", False, False, True),
				("Phase 3b: TS Connections", "ts", False, False, True),
			]
		else:
			phases = [
				("Phase 1a: GA Neurons", ExperimentType.GA, False, True, False),
				("Phase 1b: TS Neurons", ExperimentType.TS, False, True, False),
				("Phase 2a: GA Bits", ExperimentType.GA, True, False, False),
				("Phase 2b: TS Bits", ExperimentType.TS, True, False, False),
				("Phase 3a: GA Connections", ExperimentType.GA, False, False, True),
				("Phase 3b: TS Connections", ExperimentType.TS, False, False, True),
			]

		experiments = []
		for phase_name, exp_type, opt_bits, opt_neurons, opt_conns in phases:
			config = ExperimentConfig(
				name=phase_name,
				experiment_type=exp_type,
				optimize_bits=opt_bits,
				optimize_neurons=opt_neurons,
				optimize_connections=opt_conns,
				generations=ga_generations,
				population_size=population_size,
				iterations=ts_iterations,
				neighbors_per_iter=neighbors_per_iter,
				patience=patience,
				tier_config=tier_config,
				optimize_tier0_only=optimize_tier0_only,
				fitness_percentile=fitness_percentile,
				fitness_calculator_type=fitness_calculator_type,
				fitness_weight_ce=fitness_weight_ce,
				fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
				seed=seed,
			)
			experiments.append(config)

		return cls(
			name=name,
			experiments=experiments,
			description=description or f"Standard 6-phase search ({phase_order})",
			seed_checkpoint_path=seed_checkpoint_path,
			tier_config=tier_config,
			optimize_tier0_only=optimize_tier0_only,
			context_size=context_size,
			patience=patience,
			fitness_percentile=fitness_percentile,
			fitness_calculator_type=fitness_calculator_type,
			fitness_weight_ce=fitness_weight_ce,
			fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
			seed=seed,
		)

	# Architecture type
	architecture_type: str = "tiered"

	# Bitwise-specific config
	num_clusters: int = 16
	memory_mode: str = "QUAD_WEIGHTED"
	neuron_sample_rate: float = 0.25
	min_bits: int = 10
	max_bits: int = 24
	min_neurons: int = 10
	max_neurons: int = 300
	max_bit_delta: int = 0  # Max bits change per mutation (0 = auto)
	sparse_threshold: Optional[int] = None

	# Multi-stage specific config
	num_stages: int = 1
	stage_k: Optional[list[int]] = None
	stage_cluster_type: Optional[list[str]] = None
	stage_mode: Optional[list[int]] = None
	# Invalid token mode: S1 groups reject wrong-group inputs via filtered gating
	invalid_mode: bool = False
	top_m: int = 5
	# Label smoothing: CE_smooth = -log[(1-ε) × P_hierarchical + ε/vocab_size]
	label_smoothing: float = 0.0
	# Unigram interpolation (Jelinek-Mercer): P = (1-λ_u)×P_hier + λ_u×P_unigram
	unigram_lambda: float = 0.0
	# KN bigram interpolation: P = w×P_hier + λ_u×P_unigram + λ_b×P_KN_bigram
	bigram_lambda: float = 0.0
	# Per-stage bounds override (indexed by stage)
	stage_min_bits_list: Optional[list[int]] = None
	stage_max_bits_list: Optional[list[int]] = None
	stage_min_neurons_list: Optional[list[int]] = None
	stage_max_neurons_list: Optional[list[int]] = None

	# Seed from leaderboard
	seed_from_leaderboard: bool = False
	seed_leaderboard_task_type: str = "lm"
	seed_leaderboard_stage: str = "stage_0"
	seed_leaderboard_metric: str = "ce"
	seed_leaderboard_count: int = 10

	# IDS-specific config (architecture_type="ids")
	ids_classification: str = "binary"  # "binary", "multi", or "hierarchical"
	ids_n_bits: int | str = 8  # thermometer encoding bits per feature, or "auto" for adaptive
	ids_val_fraction: float = 0.25  # validation holdout fraction
	ids_num_parts: int = 3  # training data rotation parts
	ids_fitness_weight_f1: float = 0.0  # F1-macro weight in fitness
	ids_fitness_weight_fpr: float = 0.0  # FPR weight in fitness (lower FPR = better)
	ids_split: str = "standard"  # "standard" or "random"
	balance_classes: bool = False  # Class-balanced training (upweight minority class)
	ids_single_cluster: bool = False  # Single-cluster discriminator (1 cluster, threshold 0.5)
	ids_feature_selection: str = "all"  # Feature selection mode for leaderboard filtering
	test_scope: Optional[TestCacheScope] = None  # cross-flow test-cache scope (key + worker ABI)

	@classmethod
	def bitwise_7_phase(
		cls,
		name: str,
		ga_generations: int = 250,
		ts_iterations: int = 250,
		population_size: int = 50,
		neighbors_per_iter: int = 50,
		patience: int = 3,
		context_size: int = 4,
		num_clusters: int = 16,
		memory_mode: str = "QUAD_WEIGHTED",
		neuron_sample_rate: float = 0.25,
		min_bits: int = 10,
		max_bits: int = 24,
		min_neurons: int = 10,
		max_neurons: int = 300,
		phase_order: str = "neurons_first",
		fitness_calculator_type: FitnessCalculatorType = FitnessCalculatorType.HARMONIC_RANK,
		fitness_weight_ce: float = 1.0,
		fitness_weight_acc: float = 1.0,
		sparse_threshold: Optional[int] = None,
		seed: Optional[int] = None,
		description: Optional[str] = None,
		seed_checkpoint_path: Optional[str] = None,
	) -> "FlowConfig":
		"""
		Create a bitwise 7-phase flow configuration.

		Phase 1 is always Grid Search. Phases 2-5 order depends on phase_order:
		  neurons_first: grid → neurons → bits → connections
		  bits_first: grid → bits → neurons → connections

		The grid search phase uses a special ExperimentType and evaluates
		combinations of [50,100,150,200] neurons × [14,16,18,20] bits.
		"""
		# Grid search is always first
		grid_phase = ("Phase 1: Grid Search", ExperimentType.GRID_SEARCH, False, False, False, {"phase_type": "grid_search"})

		neurons_phases = [
			("GA Neurons", ExperimentType.GA, False, True, False, {}),
			("TS Neurons", ExperimentType.TS, False, True, False, {}),
		]
		bits_phases = [
			("GA Bits", ExperimentType.GA, True, False, False, {}),
			("TS Bits", ExperimentType.TS, True, False, False, {}),
		]
		connections_phases = [
			("GA Connections", ExperimentType.GA, False, False, True, {}),
			("TS Connections", ExperimentType.TS, False, False, True, {}),
		]

		if phase_order == "bits_first":
			ordered = bits_phases + neurons_phases
		else:
			ordered = neurons_phases + bits_phases

		# Number phases 2-7
		numbered = []
		for i, (pname, *rest) in enumerate(ordered + connections_phases, start=2):
			numbered.append((f"Phase {i}: {pname}", *rest))

		phases = [grid_phase] + numbered

		# Default grid for grid search
		default_neurons_grid = [50, 100, 150, 200]
		default_bits_grid = [14, 16, 18, 20]

		experiments = []
		for phase_name, exp_type, opt_bits, opt_neurons, opt_conns, extra_params in phases:
			config = ExperimentConfig(
				name=phase_name,
				experiment_type=exp_type,
				optimize_bits=opt_bits,
				optimize_neurons=opt_neurons,
				optimize_connections=opt_conns,
				generations=ga_generations,
				population_size=population_size,
				iterations=ts_iterations,
				neighbors_per_iter=neighbors_per_iter,
				patience=patience,
				fitness_calculator_type=fitness_calculator_type,
				fitness_weight_ce=fitness_weight_ce,
				fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
				seed=seed,
				cluster_type=ClusterType.BITWISE,
				# Bitwise-specific bounds
				bitwise_min_bits=min_bits,
				bitwise_max_bits=max_bits,
				bitwise_min_neurons=min_neurons,
				bitwise_max_neurons=max_neurons,
			)
			# Grid search: set grid params (grid search is 1 step, no iterations)
			if exp_type == ExperimentType.GRID_SEARCH:
				config.neurons_grid = default_neurons_grid
				config.bits_grid = default_bits_grid
				config.generations = 1
			# Store extra params for phase_type override
			config._extra_params = extra_params
			experiments.append(config)

		return cls(
			name=name,
			experiments=experiments,
			description=description or "Bitwise 7-phase optimization (grid → GA/TS neurons → bits → connections)",
			seed_checkpoint_path=seed_checkpoint_path,
			context_size=context_size,
			patience=patience,
			fitness_calculator_type=fitness_calculator_type,
			fitness_weight_ce=fitness_weight_ce,
			fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
			seed=seed,
			architecture_type="bitwise",
			num_clusters=num_clusters,
			memory_mode=memory_mode,
			neuron_sample_rate=neuron_sample_rate,
			min_bits=min_bits,
			max_bits=max_bits,
			min_neurons=min_neurons,
			max_neurons=max_neurons,
			sparse_threshold=sparse_threshold,
		)

	@classmethod
	def bitwise_2_phase(
		cls,
		name: str,
		ga_generations: int = 250,
		population_size: int = 50,
		patience: int = 3,
		context_size: int = 4,
		num_clusters: int = 16,
		memory_mode: str = "QUAD_WEIGHTED",
		neuron_sample_rate: float = 0.25,
		min_bits: int = 10,
		max_bits: int = 24,
		min_neurons: int = 10,
		max_neurons: int = 300,
		fitness_calculator_type: FitnessCalculatorType = FitnessCalculatorType.HARMONIC_RANK,
		fitness_weight_ce: float = 1.0,
		fitness_weight_acc: float = 1.0,
		fitness_weight_f1: float = 0.0,
		fitness_weight_fpr: float = 0.0,
		sparse_threshold: Optional[int] = None,
		seed: Optional[int] = None,
		description: Optional[str] = None,
		seed_checkpoint_path: Optional[str] = None,
	) -> "FlowConfig":
		"""
		Explorer template: Grid Search + GA Neurons only.

		Fast (2 experiments, ~1hr) for screening configurations.
		GA Neurons is the highest-value phase (+2.4pt avg, 64% improve).
		"""
		phases = [
			("Grid Search (neurons × bits)", ExperimentType.GRID_SEARCH, False, False, False, {"phase_type": "grid_search"}),
			("GA Neurons", ExperimentType.GA, False, True, False, {}),
		]

		default_neurons_grid = [50, 100, 150, 200]
		default_bits_grid = [14, 16, 18, 20]

		experiments = []
		for phase_name, exp_type, opt_bits, opt_neurons, opt_conns, extra_params in phases:
			config = ExperimentConfig(
				name=phase_name,
				experiment_type=exp_type,
				optimize_bits=opt_bits,
				optimize_neurons=opt_neurons,
				optimize_connections=opt_conns,
				generations=ga_generations,
				population_size=population_size,
				iterations=1,
				neighbors_per_iter=1,
				patience=patience,
				fitness_calculator_type=fitness_calculator_type,
				fitness_weight_ce=fitness_weight_ce,
				fitness_weight_acc=fitness_weight_acc,
				fitness_weight_f1=fitness_weight_f1,
				fitness_weight_fpr=fitness_weight_fpr,
				seed=seed,
				cluster_type=ClusterType.BITWISE,
				bitwise_min_bits=min_bits,
				bitwise_max_bits=max_bits,
				bitwise_min_neurons=min_neurons,
				bitwise_max_neurons=max_neurons,
			)
			if exp_type == ExperimentType.GRID_SEARCH:
				config.neurons_grid = default_neurons_grid
				config.bits_grid = default_bits_grid
				config.generations = 1
			config._extra_params = extra_params
			experiments.append(config)

		return cls(
			name=name,
			experiments=experiments,
			description=description or "Explorer 2-phase (grid → GA neurons)",
			seed_checkpoint_path=seed_checkpoint_path,
			context_size=context_size,
			patience=patience,
			fitness_calculator_type=fitness_calculator_type,
			fitness_weight_ce=fitness_weight_ce,
			fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
			seed=seed,
			architecture_type="bitwise",
			num_clusters=num_clusters,
			memory_mode=memory_mode,
			neuron_sample_rate=neuron_sample_rate,
			min_bits=min_bits,
			max_bits=max_bits,
			min_neurons=min_neurons,
			max_neurons=max_neurons,
			sparse_threshold=sparse_threshold,
		)

	@classmethod
	def bitwise_5_phase(
		cls,
		name: str,
		ga_generations: int = 250,
		adaptation_iterations: int = 50,
		population_size: int = 50,
		patience: int = 3,
		context_size: int = 4,
		num_clusters: int = 16,
		memory_mode: str = "QUAD_WEIGHTED",
		neuron_sample_rate: float = 0.25,
		min_bits: int = 10,
		max_bits: int = 24,
		min_neurons: int = 10,
		max_neurons: int = 300,
		fitness_calculator_type: FitnessCalculatorType = FitnessCalculatorType.HARMONIC_RANK,
		fitness_weight_ce: float = 1.0,
		fitness_weight_acc: float = 1.0,
		fitness_weight_f1: float = 0.0,
		fitness_weight_fpr: float = 0.0,
		sparse_threshold: Optional[int] = None,
		seed: Optional[int] = None,
		description: Optional[str] = None,
		seed_checkpoint_path: Optional[str] = None,
	) -> "FlowConfig":
		"""
		Deep template: Grid + GA Neurons + GA Bits + Synaptogenesis + GA Connections.

		Drops all TS phases (55-77% regression rate) and keeps only GA exploration
		phases plus synaptogenesis (stats-guided connection pruning/growing).
		"""
		phases = [
			("Grid Search (neurons × bits)", ExperimentType.GRID_SEARCH, False, False, False, {"phase_type": "grid_search"}),
			("GA Neurons", ExperimentType.GA, False, True, False, {}),
			("GA Bits", ExperimentType.GA, True, False, False, {}),
			("Synaptogenesis", ExperimentType.LAMARCKIAN, False, False, False, {"phase_type": "synaptogenesis", "genesis_mode": "synaptogenesis"}),
			("GA Connections", ExperimentType.GA, False, False, True, {}),
		]

		default_neurons_grid = [50, 100, 150, 200]
		default_bits_grid = [14, 16, 18, 20]

		experiments = []
		for phase_name, exp_type, opt_bits, opt_neurons, opt_conns, extra_params in phases:
			config = ExperimentConfig(
				name=phase_name,
				experiment_type=exp_type,
				genesis_mode=extra_params.get("genesis_mode", "neurogenesis"),
				optimize_bits=opt_bits,
				optimize_neurons=opt_neurons,
				optimize_connections=opt_conns,
				generations=ga_generations,
				population_size=population_size,
				iterations=adaptation_iterations if exp_type == ExperimentType.LAMARCKIAN else 1,
				neighbors_per_iter=1,
				patience=patience,
				fitness_calculator_type=fitness_calculator_type,
				fitness_weight_ce=fitness_weight_ce,
				fitness_weight_acc=fitness_weight_acc,
				fitness_weight_f1=fitness_weight_f1,
				fitness_weight_fpr=fitness_weight_fpr,
				seed=seed,
				cluster_type=ClusterType.BITWISE,
				bitwise_min_bits=min_bits,
				bitwise_max_bits=max_bits,
				bitwise_min_neurons=min_neurons,
				bitwise_max_neurons=max_neurons,
			)
			if exp_type == ExperimentType.GRID_SEARCH:
				config.neurons_grid = default_neurons_grid
				config.bits_grid = default_bits_grid
				config.generations = 1
			config._extra_params = extra_params
			experiments.append(config)

		return cls(
			name=name,
			experiments=experiments,
			description=description or "Deep 5-phase (grid → GA neurons → GA bits → synaptogenesis → GA connections)",
			seed_checkpoint_path=seed_checkpoint_path,
			context_size=context_size,
			patience=patience,
			fitness_calculator_type=fitness_calculator_type,
			fitness_weight_ce=fitness_weight_ce,
			fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
			seed=seed,
			architecture_type="bitwise",
			num_clusters=num_clusters,
			memory_mode=memory_mode,
			neuron_sample_rate=neuron_sample_rate,
			min_bits=min_bits,
			max_bits=max_bits,
			min_neurons=min_neurons,
			max_neurons=max_neurons,
			sparse_threshold=sparse_threshold,
		)

	@classmethod
	def bitwise_10_phase(
		cls,
		name: str,
		ga_generations: int = 250,
		ts_iterations: int = 250,
		adaptation_iterations: int = 50,
		population_size: int = 50,
		neighbors_per_iter: int = 50,
		patience: int = 3,
		context_size: int = 4,
		num_clusters: int = 16,
		memory_mode: str = "QUAD_WEIGHTED",
		neuron_sample_rate: float = 0.25,
		min_bits: int = 10,
		max_bits: int = 24,
		min_neurons: int = 10,
		max_neurons: int = 300,
		fitness_calculator_type: FitnessCalculatorType = FitnessCalculatorType.HARMONIC_RANK,
		fitness_weight_ce: float = 1.0,
		fitness_weight_acc: float = 1.0,
		fitness_weight_f1: float = 0.0,    # pre-existing: referenced in body, was missing from signature
		fitness_weight_fpr: float = 0.0,
		sparse_threshold: Optional[int] = None,
		seed: Optional[int] = None,
		description: Optional[str] = None,
		seed_checkpoint_path: Optional[str] = None,
	) -> "FlowConfig":
		"""
		Create a bitwise 10-phase flow with adaptation phases.

		Pattern: explore (GA) → exploit stats (adaptation) → refine (TS) at each level.

		Phase 1:  Grid Search (neurons × bits)
		Phase 2:  GA Neurons
		Phase 3:  Neurogenesis
		Phase 4:  TS Neurons (refine)
		Phase 5:  GA Bits
		Phase 6:  Synaptogenesis
		Phase 7:  TS Bits (refine)
		Phase 8:  GA Connections
		Phase 9:  Axonogenesis
		Phase 10: TS Connections (refine)
		"""
		# Unified surface: the 3 genesis phases are now ExperimentType.LAMARCKIAN
		# with a genesis_mode (mirrors GA/TS being one type + a dimension param).
		# 6th tuple element = genesis_mode (None for non-Lamarckian phases).
		phases = [
			("Phase 1: Grid Search", ExperimentType.GRID_SEARCH, False, False, False, None),
			("Phase 2: GA Neurons", ExperimentType.GA, False, True, False, None),
			("Phase 3: Neurogenesis", ExperimentType.LAMARCKIAN, False, False, False, "neurogenesis"),
			("Phase 4: TS Neurons", ExperimentType.TS, False, True, False, None),
			("Phase 5: GA Bits", ExperimentType.GA, True, False, False, None),
			("Phase 6: Synaptogenesis", ExperimentType.LAMARCKIAN, False, False, False, "synaptogenesis"),
			("Phase 7: TS Bits", ExperimentType.TS, True, False, False, None),
			("Phase 8: GA Connections", ExperimentType.GA, False, False, True, None),
			("Phase 9: Axonogenesis", ExperimentType.LAMARCKIAN, False, False, False, "axonogenesis"),
			("Phase 10: TS Connections", ExperimentType.TS, False, False, True, None),
		]

		default_neurons_grid = [50, 100, 150, 200]
		default_bits_grid = [14, 16, 18, 20]

		experiments = []
		for phase_name, exp_type, opt_bits, opt_neurons, opt_conns, genesis_mode in phases:
			# Lamarckian phases use adaptation_iterations, GA/TS use their own
			if exp_type == ExperimentType.LAMARCKIAN:
				iters = adaptation_iterations
				gens = adaptation_iterations
			else:
				iters = ts_iterations
				gens = ga_generations

			config = ExperimentConfig(
				name=phase_name,
				experiment_type=exp_type,
				genesis_mode=genesis_mode or "neurogenesis",
				optimize_bits=opt_bits,
				optimize_neurons=opt_neurons,
				optimize_connections=opt_conns,
				generations=gens,
				population_size=population_size,
				iterations=iters,
				neighbors_per_iter=neighbors_per_iter,
				patience=patience,
				fitness_calculator_type=fitness_calculator_type,
				fitness_weight_ce=fitness_weight_ce,
				fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
				seed=seed,
				cluster_type=ClusterType.BITWISE,
				bitwise_min_bits=min_bits,
				bitwise_max_bits=max_bits,
				bitwise_min_neurons=min_neurons,
				bitwise_max_neurons=max_neurons,
			)
			if exp_type == ExperimentType.GRID_SEARCH:
				config.neurons_grid = default_neurons_grid
				config.bits_grid = default_bits_grid
				config.generations = 1
			experiments.append(config)

		return cls(
			name=name,
			experiments=experiments,
			description=description or "Bitwise 10-phase optimization (grid → GA/adapt/TS for neurons → bits → connections)",
			seed_checkpoint_path=seed_checkpoint_path,
			context_size=context_size,
			patience=patience,
			fitness_calculator_type=fitness_calculator_type,
			fitness_weight_ce=fitness_weight_ce,
			fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
			seed=seed,
			architecture_type="bitwise",
			num_clusters=num_clusters,
			memory_mode=memory_mode,
			neuron_sample_rate=neuron_sample_rate,
			min_bits=min_bits,
			max_bits=max_bits,
			min_neurons=min_neurons,
			max_neurons=max_neurons,
			sparse_threshold=sparse_threshold,
		)

	@classmethod
	def multi_stage_flow(
		cls,
		name: str,
		num_stages: int = 2,
		stage_k: Optional[list[int]] = None,
		stage_cluster_type: Optional[list[str]] = None,
		stage_mode: Optional[list[int]] = None,
		ga_generations: int = 250,
		ts_iterations: int = 250,
		adaptation_iterations: int = 50,
		population_size: int = 50,
		neighbors_per_iter: int = 50,
		patience: int = 3,
		context_size: int = 4,
		memory_mode: str = "QUAD_WEIGHTED",
		neuron_sample_rate: float = 0.25,
		min_bits: int = 4,
		max_bits: int = 24,
		min_neurons: int = 5,
		max_neurons: int = 300,
		neurons_grid: Optional[list[int]] = None,
		bits_grid: Optional[list[int]] = None,
		tiered_neurons_grid: Optional[list[int]] = None,
		tiered_bits_grid: Optional[list[int]] = None,
		# Per-stage bounds override (indexed by stage, None = use global/auto)
		stage_min_bits_list: Optional[list[int]] = None,
		stage_max_bits_list: Optional[list[int]] = None,
		stage_min_neurons_list: Optional[list[int]] = None,
		stage_max_neurons_list: Optional[list[int]] = None,
		fitness_calculator_type: FitnessCalculatorType = FitnessCalculatorType.HARMONIC_RANK,
		fitness_weight_ce: float = 1.0,
		fitness_weight_acc: float = 1.0,
		fitness_weight_f1: float = 0.0,    # pre-existing: referenced in body, was missing from signature
		fitness_weight_fpr: float = 0.0,
		sparse_threshold: Optional[int] = None,
		seed: Optional[int] = None,
		description: Optional[str] = None,
		seed_checkpoint_path: Optional[str] = None,
		template: str = "full",
	) -> "FlowConfig":
		"""Create a multi-stage flow with experiments per stage.

		Templates:
		  "full" (default): 10 phases per stage (same as bitwise-10-phase):
		    Grid → GA Neurons → Neurogenesis → TS Neurons →
		    GA Bits → Synaptogenesis → TS Bits →
		    GA Connections → Axonogenesis → TS Connections
		  "fast": 2 phases per stage for rapid K experiments:
		    Grid Search (expanded grid) → GA Neurons (250 gens, patience 5)

		Names prefixed: "S0: Grid Search", "S1: GA Neurons", etc.

		Args:
			num_stages: Number of stages (currently must be 2)
			stage_k: K per stage; uses compute_default_k() if None
			stage_cluster_type: Per-stage architecture type (default: ["bitwise", "bitwise"])
			stage_mode: StageMode values between stages (default: [INPUT_CONCAT])
			adaptation_iterations: Iterations for neurogenesis/synaptogenesis/axonogenesis phases
			neurons_grid: Grid of neuron counts for bitwise stages (default: [5,10,25,50,100,200,300])
			bits_grid: Grid of bit counts for bitwise stages (default: [4,6,8,10,12,16,20,24])
			tiered_neurons_grid: Grid of neuron counts for tiered stages (default: [20,30,40,50])
			tiered_bits_grid: Grid of bit counts for tiered stages (default: [18,19,20,21,22,23])
			template: "full" (10 phases/stage) or "fast" (2 phases/stage)
		"""
		assert num_stages == 2, "Only 2 stages supported (for now)"

		if stage_cluster_type is None:
			stage_cluster_type = ["bitwise"] * num_stages
		if stage_k is None:
			from wnn.ram.architecture.multistage_evaluator import compute_default_k
			stage_k = compute_default_k(num_stages, stage_cluster_type)
		if stage_mode is None:
			stage_mode = [StageMode.INPUT_CONCAT]

		# Default grids for bitwise stages
		if neurons_grid is None:
			neurons_grid = [5, 10, 25, 50]
		if bits_grid is None:
			bits_grid = [4, 6, 8, 10, 12, 16, 20, 24]

		# Default grids for tiered stages (smaller ranges — tiered has sparse
		# address spaces, so large neurons/bits cause degenerate scores)
		if tiered_neurons_grid is None:
			tiered_neurons_grid = [20, 30, 40, 50]
		if tiered_bits_grid is None:
			tiered_bits_grid = [18, 19, 20, 21, 22, 23]

		experiments = []
		is_fast = template == "fast"

		for stage in range(num_stages):
			prefix = f"S{stage}"
			is_tiered = stage_cluster_type[stage] == "tiered"
			is_selector = (
				stage > 0
				and stage_mode is not None
				and len(stage_mode) >= stage
				and (stage_mode[stage - 1] if isinstance(stage_mode[stage - 1], int) else stage_mode[stage - 1].value) == StageMode.SELECTOR
			)

			# Select grid and bounds based on stage type
			if is_selector:
				if is_fast:
					# Fast template: expanded grid for rapid K experiments
					stage_neurons_grid = [5, 10, 25, 50, 75, 100, 150]
					stage_bits_grid = [5, 6, 7, 8, 9, 10]
				else:
					# Full template: smaller grid (SELECTOR sub-models have 225× less data)
					stage_neurons_grid = [5, 10, 15]
					stage_bits_grid = [5, 6, 7, 8, 9, 10]
			elif is_tiered:
				stage_neurons_grid = tiered_neurons_grid
				stage_bits_grid = tiered_bits_grid
			else:
				stage_neurons_grid = neurons_grid
				stage_bits_grid = bits_grid

			# Per-stage overrides from dashboard params (take precedence)
			if stage_min_bits_list and stage < len(stage_min_bits_list):
				stage_min_bits = stage_min_bits_list[stage]
			else:
				stage_min_bits = min(stage_bits_grid)
			if stage_max_bits_list and stage < len(stage_max_bits_list):
				stage_max_bits = stage_max_bits_list[stage]
			else:
				stage_max_bits = max(stage_bits_grid)
			if stage_min_neurons_list and stage < len(stage_min_neurons_list):
				stage_min_neurons = stage_min_neurons_list[stage]
			else:
				stage_min_neurons = min(stage_neurons_grid)
			if stage_max_neurons_list and stage < len(stage_max_neurons_list):
				stage_max_neurons = stage_max_neurons_list[stage]
			else:
				stage_max_neurons = max(stage_neurons_grid)

			if is_fast:
				# Fast template: 2 phases per stage (Grid + GA Neurons)
				stage_phases = [
					(f"{prefix}: Grid Search", ExperimentType.GRID_SEARCH, False, False, False, None),
					(f"{prefix}: GA Neurons", ExperimentType.GA, False, True, False, None),
				]
			else:
				# Full template: 10 phases per stage (mirrors bitwise-10-phase).
				# Genesis phases use the unified LAMARCKIAN type + genesis_mode.
				stage_phases = [
					(f"{prefix}: Grid Search", ExperimentType.GRID_SEARCH, False, False, False, None),
					(f"{prefix}: GA Neurons", ExperimentType.GA, False, True, False, None),
					(f"{prefix}: Neurogenesis", ExperimentType.LAMARCKIAN, False, False, False, "neurogenesis"),
					(f"{prefix}: TS Neurons", ExperimentType.TS, False, True, False, None),
					(f"{prefix}: GA Bits", ExperimentType.GA, True, False, False, None),
					(f"{prefix}: Synaptogenesis", ExperimentType.LAMARCKIAN, False, False, False, "synaptogenesis"),
					(f"{prefix}: TS Bits", ExperimentType.TS, True, False, False, None),
					(f"{prefix}: GA Connections", ExperimentType.GA, False, False, True, None),
					(f"{prefix}: Axonogenesis", ExperimentType.LAMARCKIAN, False, False, False, "axonogenesis"),
					(f"{prefix}: TS Connections", ExperimentType.TS, False, False, True, None),
				]

			for phase_name, exp_type, opt_bits, opt_neurons, opt_conns, genesis_mode in stage_phases:
				if exp_type == ExperimentType.LAMARCKIAN:
					iters = adaptation_iterations
					gens = adaptation_iterations
				else:
					iters = ts_iterations
					gens = ga_generations

				# Fast template: GA neurons gets higher patience for deeper search
				phase_patience = max(patience, 5) if is_fast and exp_type == ExperimentType.GA else patience

				config = ExperimentConfig(
					name=phase_name,
					experiment_type=exp_type,
					genesis_mode=genesis_mode or "neurogenesis",
					optimize_bits=opt_bits,
					optimize_neurons=opt_neurons,
					optimize_connections=opt_conns,
					generations=gens,
					population_size=population_size,
					iterations=iters,
					neighbors_per_iter=neighbors_per_iter,
					patience=phase_patience,
					fitness_calculator_type=fitness_calculator_type,
					fitness_weight_ce=fitness_weight_ce,
					fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
					seed=seed,
					cluster_type=ClusterType.MULTI_STAGE,
					# Multi-stage config
					num_stages=num_stages,
					stage_k=stage_k,
					stage_cluster_type=stage_cluster_type,
					stage_mode=[m if isinstance(m, int) else m.value for m in stage_mode],
					target_stage=stage,
					# Stage-specific bounds (tiered uses smaller ranges)
					bitwise_min_bits=stage_min_bits,
					bitwise_max_bits=stage_max_bits,
					bitwise_min_neurons=stage_min_neurons,
					bitwise_max_neurons=stage_max_neurons,
				)
				if exp_type == ExperimentType.GRID_SEARCH:
					config.neurons_grid = stage_neurons_grid
					config.bits_grid = stage_bits_grid
					config.generations = 1
				experiments.append(config)

		return cls(
			name=name,
			experiments=experiments,
			description=description or (
				f"Multi-stage fast {num_stages * 2}-phase optimization ({num_stages} stages × 2 phases)"
				if is_fast else
				f"Multi-stage {num_stages * 10}-phase optimization ({num_stages} stages × 10 phases)"
			),
			seed_checkpoint_path=seed_checkpoint_path,
			context_size=context_size,
			patience=patience,
			fitness_calculator_type=fitness_calculator_type,
			fitness_weight_ce=fitness_weight_ce,
			fitness_weight_acc=fitness_weight_acc,
			fitness_weight_f1=fitness_weight_f1,
			fitness_weight_fpr=fitness_weight_fpr,
			seed=seed,
			architecture_type="multi_stage",
			memory_mode=memory_mode,
			neuron_sample_rate=neuron_sample_rate,
			min_bits=min_bits,
			max_bits=max_bits,
			min_neurons=min_neurons,
			max_neurons=max_neurons,
			sparse_threshold=sparse_threshold,
			num_stages=num_stages,
			stage_k=stage_k,
			stage_cluster_type=stage_cluster_type,
			stage_mode=[m if isinstance(m, int) else m.value for m in stage_mode],
		)

	def to_api_config(self) -> APIFlowConfig:
		"""Convert to API FlowConfig for dashboard registration."""
		# Convert tier_config to string format for API compatibility
		tier_config_str = None
		if self.tier_config is not None:
			tier_parts = []
			for tier in self.tier_config:
				if tier[0] is None:
					tier_parts.append(f"rest,{tier[1]},{tier[2]}")
				else:
					tier_parts.append(f"{tier[0]},{tier[1]},{tier[2]}")
			tier_config_str = ";".join(tier_parts)

		params = {
			"tier_config": tier_config_str,
			"optimize_tier0_only": self.optimize_tier0_only,
			"context_size": self.context_size,
			"patience": self.patience,
			"fitness_percentile": self.fitness_percentile,
			"fitness_calculator": self.fitness_calculator_type.name.lower(),
			"fitness_weight_ce": self.fitness_weight_ce,
			"fitness_weight_acc": self.fitness_weight_acc,
			"fitness_weight_f1": self.fitness_weight_f1,
			"fitness_weight_fpr": self.fitness_weight_fpr,
			"seed": self.seed,
			"architecture_type": self.architecture_type,
		}

		# Add bitwise-specific params
		if self.architecture_type == "bitwise":
			params.update({
				"num_clusters": self.num_clusters,
				"memory_mode": self.memory_mode,
				"neuron_sample_rate": self.neuron_sample_rate,
				"min_bits": self.min_bits,
				"max_bits": self.max_bits,
				"min_neurons": self.min_neurons,
				"max_neurons": self.max_neurons,
				"sparse_threshold": self.sparse_threshold,
			})

		# Add multi-stage params
		if self.architecture_type == "multi_stage":
			params.update({
				"num_stages": self.num_stages,
				"stage_k": self.stage_k,
				"stage_cluster_type": self.stage_cluster_type,
				"stage_mode": self.stage_mode,
				"memory_mode": self.memory_mode,
				"neuron_sample_rate": self.neuron_sample_rate,
				"min_bits": self.min_bits,
				"max_bits": self.max_bits,
				"min_neurons": self.min_neurons,
				"max_neurons": self.max_neurons,
				"sparse_threshold": self.sparse_threshold,
				"invalid_mode": self.invalid_mode,
				"top_m": self.top_m,
				"label_smoothing": self.label_smoothing,
			"unigram_lambda": self.unigram_lambda,
			"bigram_lambda": self.bigram_lambda,
			})

		return APIFlowConfig(
			name=self.name,
			experiments=[exp.to_dict() for exp in self.experiments],
			description=self.description,
			params=params,
		)


@dataclass
class FlowResult:
	"""Result from running a complete flow."""

	flow_name: str
	experiment_results: list[ExperimentResult]
	final_genome: ClusterGenome
	final_fitness: float
	final_accuracy: Optional[float]
	total_elapsed_seconds: float
	flow_id: Optional[int] = None

	# Multi-stage fields
	stage_genomes: Optional[list[ClusterGenome]] = None
	combined_ce: Optional[float] = None
	combined_accuracy: Optional[float] = None
	per_stage_ce: Optional[list[float]] = None

	def get_best_by_accuracy(self) -> Optional[ExperimentResult]:
		"""Get the experiment result with best accuracy."""
		best = None
		best_acc = -1.0
		for result in self.experiment_results:
			if result.final_accuracy and result.final_accuracy > best_acc:
				best = result
				best_acc = result.final_accuracy
		return best


@dataclass
class _RunState:
	"""Mutable state threaded through Flow.run()'s experiment loop.

	Tightly-coupled private helper for Flow — not exported.
	"""

	genome: Optional[ClusterGenome] = None
	population: Optional[list[ClusterGenome]] = None
	threshold: Optional[float] = None
	fitness: Optional[float] = None
	evals: Optional[list[tuple[float, float]]] = None  # Cached metrics from previous phase
	stopped_at_idx: Optional[int] = None  # Where we stopped, for checkpoint
	prev_train_idx: Optional[int] = None  # Previous phase's train subset, to avoid collision
	has_stages: bool = False
	is_multi_stage: bool = False
	# Frozen genomes per completed stage (multi-stage LM or IDS hierarchical)
	frozen_genomes: list[Optional[ClusterGenome]] = field(default_factory=list)
	# Populations + metrics per stage for combined test summary (best_ce, best_acc, best_fitness)
	frozen_populations: dict[int, tuple[list[ClusterGenome], list[tuple[float, float]]]] = field(default_factory=dict)


class Flow:
	"""
	Flow executor for running a sequence of experiments.

	Example usage:
		config = FlowConfig.standard_6_phase(
			name="Pass 1",
			patience=3,
			tier_config=[(100, 15, 20), (400, 10, 12), (None, 5, 8)],
		)

		flow = Flow(
			config=config,
			evaluator=cached_evaluator,
			logger=log_fn,
			checkpoint_dir=Path("checkpoints/pass1"),
		)

		result = flow.run()
		print(f"Final CE: {result.final_fitness:.4f}")
	"""

	def __init__(
		self,
		config: FlowConfig,
		evaluator: Any,  # TieredEvaluator or MultiStageEvaluator
		logger: Callable[[str], None],
		checkpoint_dir: Optional[Path] = None,
		dashboard_client: Optional[DashboardClient] = None,
		flow_id: Optional[int] = None,
		tracker: Optional[Any] = None,  # ExperimentTracker for V2 tracking
		shutdown_check: Optional[Callable[[], bool]] = None,  # Callable returning True if shutdown requested
		full_evaluator: Optional[Any] = None,  # Separate evaluator for test evaluation (held-out set)
		s1_evaluator: Optional[Any] = None,  # Hierarchical IDS: S1 optimizer evaluator
		s1_full_evaluator: Optional[Any] = None,  # Hierarchical IDS: S1 test evaluator
		s1_route_evaluator: Optional[Any] = None,  # Hierarchical IDS: S1 over the FULL test partition
	):
		"""
		Initialize flow.

		Args:
			config: Flow configuration
			evaluator: BaseEvaluator instance
			logger: Logging function
			checkpoint_dir: Directory for checkpoints
			dashboard_client: Optional dashboard client for API integration
			flow_id: Existing flow ID (skip creating new flow if provided)
			tracker: Optional V2 tracker for direct database writes
			shutdown_check: Optional callable that returns True if shutdown requested
			full_evaluator: Separate evaluator for test evaluation (trains full, evals held-out set)
			s1_evaluator: S1 evaluator for hierarchical IDS (attack-only, 9 classes)
			s1_full_evaluator: S1 test evaluator for hierarchical IDS
			s1_route_evaluator: S1 trained the same way but holding the WHOLE test
				partition, so it can score the benign rows S0 falsely routes. Without
				it there is no combined 10-class metric — only S0's binary numbers.
		"""
		self.config = config
		self.evaluator = evaluator
		self.full_evaluator = full_evaluator
		self.log = logger
		self.checkpoint_dir = checkpoint_dir
		self.dashboard_client = dashboard_client
		self.tracker = tracker
		self.shutdown_check = shutdown_check

		# Hierarchical IDS: store all evaluators for combined test summary
		self._s1_evaluator = s1_evaluator
		self._s1_full_evaluator = s1_full_evaluator
		self._s1_route_evaluator = s1_route_evaluator
		# Keep references to S0 evaluators (self.evaluator/full_evaluator get swapped at boundary)
		self._s0_evaluator = evaluator if s1_evaluator else None
		self._s0_full_evaluator = full_evaluator if s1_evaluator else None

		self._flow_id: Optional[int] = flow_id
		self._experiment_ids: dict[int, int] = {}  # idx -> experiment_id
		self._results: list[ExperimentResult] = []

	def _update_flow_status(self, message: str) -> None:
		"""Update flow status message on dashboard."""
		if self.dashboard_client and self._flow_id:
			try:
				self.dashboard_client.update_flow(self._flow_id, status_message=message)
			except Exception:
				pass  # Non-critical, don't fail the flow

	def _handle_stage_boundary(
		self,
		prev_stage: int,
		next_stage: int,
		current_genome,
		current_population,
		current_evals,
		frozen_genomes: list,
		frozen_populations: dict,
		verbose: bool = True,
	) -> None:
		"""Handle stage boundary transition (shared by multi-stage and IDS hierarchical).

		Freezes previous stage genome/population, transitions evaluators for the
		next stage, and resets state. Modifies frozen_genomes/frozen_populations in-place.
		"""
		cfg = self.config
		is_ids_hierarchical = cfg.architecture_type == "ids" and self._s1_evaluator is not None

		if verbose:
			self.log("")
			self.log("=" * 70)
			self.log(f"  STAGE BOUNDARY: S{prev_stage} → S{next_stage}")
			self.log("=" * 70)

		# Freeze previous stage genome + population
		if prev_stage < len(frozen_genomes):
			frozen_genomes[prev_stage] = current_genome
		if current_population is not None and current_evals is not None:
			frozen_populations[prev_stage] = (list(current_population), list(current_evals))
		self.log(f"  Frozen S{prev_stage} genome: {current_genome}")

		if is_ids_hierarchical:
			# IDS hierarchical: swap to S1 evaluators (entirely different dataset/classes)
			self.evaluator = self._s1_evaluator
			self.full_evaluator = self._s1_full_evaluator
			self.log(f"  Swapped evaluators: S1 (attack-only, {self.evaluator.vocab_size} classes)")
		else:
			# Multi-stage: re-encode data with previous stage's predictions and switch target
			if hasattr(self.evaluator, 'recompute_stage_with_predictions'):
				self.log(f"  Recomputing S{next_stage} data with S{prev_stage} predictions...")
				train_acc, eval_acc = self.evaluator.recompute_stage_with_predictions(
					frozen_stage=prev_stage,
					target_stage=next_stage,
					frozen_genome=current_genome,
				)
				self.log(f"  S{prev_stage} prediction accuracy: train={train_acc:.2%}, eval={eval_acc:.2%}")
				if verbose:
					self.log(f"  S{next_stage} data now uses realistic inputs from S{prev_stage}")

			self.evaluator.target_stage = next_stage
			self.log(f"  Evaluator target_stage → {next_stage}")

		self.log(f"  State reset for S{next_stage}")
		if verbose:
			self.log("")

	def _has_stage_boundaries(self) -> bool:
		"""Check if this flow has stage boundaries (multi-stage or IDS hierarchical)."""
		cfg = self.config
		if cfg.architecture_type == "multi_stage" and cfg.num_stages > 1:
			return True
		if cfg.architecture_type == "ids" and self._s1_evaluator is not None:
			return True
		return False

	def run(
		self,
		resume_from: Optional[int] = None,
		seed_genome: Optional[ClusterGenome] = None,
		seed_population: Optional[list[ClusterGenome]] = None,
		seed_threshold: Optional[float] = None,
	) -> FlowResult:
		"""
		Run the flow.

		Args:
			resume_from: Experiment index to resume from (0-indexed)
			seed_genome: Initial genome to seed first experiment
			seed_population: Initial population to seed first experiment
			seed_threshold: Initial threshold to continue from

		Returns:
			FlowResult with all experiment results
		"""
		start_time = time.time()
		self._propagate_max_bit_delta()

		if not self.config.experiments:
			return self._empty_flow_result(seed_genome, seed_threshold)

		self._log_flow_header(resume_from)
		self._register_flow()
		self._create_pending_experiments()

		seed_genome, seed_population, seed_threshold = self._resolve_seed(
			seed_genome, seed_population, seed_threshold
		)
		state = self._init_run_state(seed_genome, seed_population, seed_threshold)
		start_idx = self._determine_start_idx(resume_from)

		try:
			self._run_experiment_loop(start_idx, state)
			self._mark_flow_completed()
		except FlowStoppedError:
			self._handle_flow_stopped(state)
			raise
		except Exception as e:
			self._handle_flow_failed(e)
			raise

		return self._finalize(state, start_time)

	def _propagate_max_bit_delta(self) -> None:
		"""Propagate max_bit_delta to evaluators (controls bit mutation step size)."""
		cfg = self.config
		if cfg.max_bit_delta > 0:
			self.evaluator._max_bit_delta = cfg.max_bit_delta
			if self.full_evaluator:
				self.full_evaluator._max_bit_delta = cfg.max_bit_delta
			# Hierarchical IDS: the S1 optimizer searches with the same knob.
			if getattr(self, "_s1_evaluator", None) is not None:
				self._s1_evaluator._max_bit_delta = cfg.max_bit_delta

	def _empty_flow_result(
		self,
		seed_genome: Optional[ClusterGenome],
		seed_threshold: Optional[float],
	) -> FlowResult:
		"""Handle empty flow gracefully — complete immediately."""
		self.log("Flow has no experiments — completing immediately.")
		empty_genome = seed_genome or ClusterGenome(
			bits_per_neuron=[], neurons_per_cluster=[], connections=[],
		)
		return FlowResult(
			flow_name=self.config.name,
			experiment_results=[],
			final_genome=empty_genome,
			final_fitness=seed_threshold or 0.0,
			final_accuracy=None,
			total_elapsed_seconds=0.0,
			flow_id=self._flow_id,
		)

	def _log_flow_header(self, resume_from: Optional[int]) -> None:
		cfg = self.config
		self.log("")
		self.log("=" * 70)
		self.log(f"  FLOW: {cfg.name}")
		self.log("=" * 70)
		if cfg.description:
			self.log(f"  {cfg.description}")
		self.log(f"  Experiments: {len(cfg.experiments)}")
		if resume_from:
			self.log(f"  Resuming from experiment {resume_from}")
		self.log("")

	def _register_flow(self) -> None:
		"""Register with dashboard if client available (skip if flow_id already set)."""
		cfg = self.config
		if self.dashboard_client and self._flow_id is None:
			try:
				seed_checkpoint_id = None
				if cfg.seed_checkpoint_path:
					# Look up checkpoint ID from path
					seed_checkpoint_id = self.dashboard_client.find_checkpoint_by_path(
						cfg.seed_checkpoint_path
					)
					if seed_checkpoint_id:
						self.log(f"Found seed checkpoint ID: {seed_checkpoint_id}")

				self._flow_id = self.dashboard_client.create_flow(
					cfg.to_api_config(),
					seed_checkpoint_id=seed_checkpoint_id,
				)
				self.dashboard_client.flow_started(self._flow_id)
				self.log(f"Registered flow {self._flow_id} with dashboard")
			except Exception as e:
				self.log(f"Warning: Failed to register flow with dashboard: {e}")
		elif self._flow_id is not None:
			self.log(f"Using existing flow {self._flow_id}")

	@staticmethod
	def _pending_phase_type_and_iters(exp_config: ExperimentConfig) -> tuple[str, int]:
		"""Phase-type label + max iterations for pending-experiment creation.

		DEPRECATED per-mode types → label; unified LAMARCKIAN → genesis_mode.
		"""
		adaptation_phase_types = {
			ExperimentType.NEUROGENESIS: "neurogenesis",
			ExperimentType.SYNAPTOGENESIS: "synaptogenesis",
			ExperimentType.AXONOGENESIS: "axonogenesis",
		}
		if exp_config.experiment_type == ExperimentType.GRID_SEARCH:
			return "grid_search", 1
		if exp_config.experiment_type == ExperimentType.GRAFT:
			return "graft", 1
		if exp_config.experiment_type == ExperimentType.ENSEMBLE:
			return "ensemble", 1
		if exp_config.experiment_type == ExperimentType.LAMARCKIAN:
			return exp_config.genesis_mode, exp_config.iterations
		if exp_config.experiment_type in adaptation_phase_types:
			return adaptation_phase_types[exp_config.experiment_type], exp_config.iterations
		opt_target = "bits" if exp_config.optimize_bits else "neurons" if exp_config.optimize_neurons else "connections"
		phase_type = f"{'ga' if exp_config.experiment_type == ExperimentType.GA else 'ts'}_{opt_target}"
		max_iters = exp_config.generations if exp_config.experiment_type == ExperimentType.GA else exp_config.iterations
		return phase_type, max_iters

	def _create_pending_experiments(self) -> None:
		"""Create all experiments upfront with pending status (for both new and existing flows).

		This ensures experiments exist in DB before we start running them.
		"""
		if not (self.tracker and self._flow_id):
			return
		for idx, exp_config in enumerate(self.config.experiments):
			phase_type, max_iters = self._pending_phase_type_and_iters(exp_config)
			# Check if experiment already exists for this flow/sequence
			existing_exp = self.tracker.get_experiment_by_flow_sequence(self._flow_id, idx)
			if existing_exp:
				self._experiment_ids[idx] = existing_exp["id"]
				# Update max_iterations to match current config (may have changed since creation)
				try:
					self.tracker.update_experiment_max_iterations(existing_exp["id"], max_iters)
				except Exception:
					pass  # Best-effort update
				self.log(f"Found existing experiment {existing_exp['id']}: {exp_config.name} (sequence_order={idx}, max_iterations={max_iters})")
			else:
				exp_id = self.tracker.create_pending_experiment(
					name=exp_config.name,
					flow_id=self._flow_id,
					sequence_order=idx,
					phase_type=phase_type,
					max_iterations=max_iters,
				)
				self._experiment_ids[idx] = exp_id
				self.log(f"Created pending experiment {exp_id}: {exp_config.name} (sequence_order={idx})")

	def _resolve_seed(
		self,
		seed_genome: Optional[ClusterGenome],
		seed_population: Optional[list[ClusterGenome]],
		seed_threshold: Optional[float],
	) -> tuple[Optional[ClusterGenome], Optional[list[ClusterGenome]], Optional[float]]:
		"""Resolve seed genome/population from checkpoint, leaderboard, or tier config."""
		cfg = self.config
		self._update_flow_status("Initializing flow...")

		# Load seed from checkpoint if specified
		if cfg.seed_checkpoint_path and not seed_genome:
			seed_genome, seed_population, seed_threshold = self._load_seed_checkpoint(
				cfg.seed_checkpoint_path
			)

		# Load seed from leaderboard if configured (and no checkpoint seed)
		if cfg.seed_from_leaderboard and not seed_genome and self.dashboard_client:
			try:
				self.log("Loading seed from leaderboard...")
				seed_genome, seed_population = self._load_seed_from_leaderboard()
				if seed_genome:
					self.log(f"  Seeded from leaderboard: {seed_genome}")
					if seed_population:
						self.log(f"  Population: {len(seed_population)} genomes")
			except Exception as e:
				self.log(f"  Warning: leaderboard seed failed: {e}")

		# Create initial genome from tier config if not seeded
		if seed_genome is None and cfg.tier_config:
			seed_genome = self._create_tiered_genome()

		return seed_genome, seed_population, seed_threshold

	def _init_run_state(
		self,
		seed_genome: Optional[ClusterGenome],
		seed_population: Optional[list[ClusterGenome]],
		seed_threshold: Optional[float],
	) -> _RunState:
		"""Build the loop state, including per-stage freeze tracking."""
		cfg = self.config
		has_stages = self._has_stage_boundaries()
		is_multi_stage = cfg.architecture_type == "multi_stage" and cfg.num_stages > 1
		num_stages = cfg.num_stages if is_multi_stage else (2 if has_stages else 0)
		return _RunState(
			genome=seed_genome,
			population=seed_population,
			threshold=seed_threshold,
			has_stages=has_stages,
			is_multi_stage=is_multi_stage,
			frozen_genomes=[None] * num_stages if has_stages else [],
		)

	def _determine_start_idx(self, resume_from: Optional[int]) -> int:
		"""Resume index: explicit resume_from, else auto-detected from completed
		experiments — then clamped by the worker-ABI guard (IDS-81) so no
		completed phase from another worker ABI (or an untagged one) is reused.

		Auto-detect handles the case where a flow crashed (no graceful stop checkpoint)
		and the dashboard re-queues it without setting start_from_experiment.
		We only determine start_idx here — the skip loop in _run_experiment_loop
		handles loading checkpoints and setting genome/population/etc.
		"""
		start = resume_from if resume_from is not None else self._auto_resume_idx()
		return self._abi_clamped_start_idx(start, installed_worker_abi())

	def _abi_clamped_start_idx(self, start_idx: int, installed: Optional[int]) -> int:
		"""First skipped experiment whose completed result fails the worker-ABI
		guard (that phase and every later one re-run from scratch), else
		``start_idx``. ``installed`` None (no accelerator) = no check."""
		if installed is None or start_idx <= 0:
			return start_idx
		for idx in range(start_idx):
			reason = (completed_phase_refusal(self.checkpoint_dir / f"exp_{idx:02d}", installed)
			          if self.checkpoint_dir else f"no checkpoint dir to verify, installed ABI {installed}")
			if reason is not None:
				self.log(f"[CKPT] ⚠️ experiment {idx} ({self.config.experiments[idx].name}): {reason} — "
				         f"ABI mismatch — re-running it from scratch (completed result NOT reused)")
				return idx
		return start_idx

	def _auto_resume_idx(self) -> int:
		"""First experiment not completed in the DB with a checkpoint file on disk."""
		cfg = self.config
		if not (self.tracker and self._flow_id and self.checkpoint_dir):
			return 0

		auto_resume_idx = 0
		for idx in range(len(cfg.experiments)):
			exp_id = self._experiment_ids.get(idx)
			if not exp_id:
				break
			existing_exp = self.tracker.get_experiment_by_flow_sequence(self._flow_id, idx)
			if not existing_exp or existing_exp.get("status") != "completed":
				break
			# Verify checkpoint file exists before committing to skip
			exp_dir = self.checkpoint_dir / f"exp_{idx:02d}"
			if not exp_dir.exists() or not list(exp_dir.glob("*.json.gz")):
				self.log(f"Warning: experiment {idx} ({cfg.experiments[idx].name}) completed in DB but no checkpoint file — cannot skip")
				break
			auto_resume_idx = idx + 1

		if auto_resume_idx > 0:
			self.log(f"Auto-resuming from experiment {auto_resume_idx}/{len(cfg.experiments)} (skipping {auto_resume_idx} completed)")
		return auto_resume_idx

	def _run_experiment_loop(self, start_idx: int, state: _RunState) -> None:
		"""Run all experiments in sequence, loading checkpoints for skipped ones."""
		cfg = self.config
		for idx, exp_config in enumerate(cfg.experiments):
			if idx < start_idx:
				self._load_skipped_experiment(idx, start_idx, exp_config, state)
				continue

			# Update flow status for dashboard visibility
			self._update_flow_status(f"Starting experiment {idx + 1}/{len(cfg.experiments)}: {exp_config.name}")

			# Create experiment checkpoint directory
			exp_checkpoint_dir = None
			if self.checkpoint_dir:
				exp_checkpoint_dir = self.checkpoint_dir / f"exp_{idx:02d}"

			experiment_id, tracker_experiment_id = self._register_experiment(
				idx, exp_config, exp_checkpoint_dir
			)

			# Check for shutdown before starting experiment
			if self.shutdown_check and self.shutdown_check():
				self.log(f"Shutdown requested, stopping flow before experiment {idx}")
				state.stopped_at_idx = idx
				raise FlowStoppedError("Shutdown requested")

			# ── Lambda sweep: eval-only, no training ──
			if exp_config.experiment_type == ExperimentType.LAMBDA_SWEEP:
				result = self._run_lambda_sweep(
					exp_config, experiment_id, exp_checkpoint_dir,
				)
				self._results.append(result)
				# Lambda sweep doesn't update genome state
				continue

			# ── IDS-90 ensemble: eval-only, no genome state (the flow's only phase) ──
			if exp_config.experiment_type == ExperimentType.ENSEMBLE:
				self._results.append(self._run_ensemble(exp_config, experiment_id))
				continue

			self._run_one_experiment(
				idx, exp_config, experiment_id, tracker_experiment_id, exp_checkpoint_dir, state,
			)

			# Detect stage boundary (multi-stage LM or IDS hierarchical)
			self._maybe_freeze_stage(idx, exp_config, state, verbose=True)

	def _load_skipped_experiment(
		self,
		idx: int,
		start_idx: int,
		exp_config: ExperimentConfig,
		state: _RunState,
	) -> None:
		"""Load checkpoint (or DB results) for an experiment below the resume index."""
		cfg = self.config
		self._update_flow_status(f"Loading checkpoint for experiment {idx + 1}/{len(cfg.experiments)}: {exp_config.name}")
		result = self._load_experiment_checkpoint(idx)
		if result:
			self._results.append(result)
			state.genome = result.best_genome
			state.population = result.final_population
			state.threshold = result.final_threshold
			state.fitness = result.final_fitness
			state.evals = result.population_metrics
			# Self-heal old checkpoints: evaluate population and re-save with metrics
			if state.evals is None and state.population:
				self._update_flow_status(f"Backfilling metrics for experiment {idx + 1}: {exp_config.name} ({len(state.population)} genomes)")
				self.log(f"  Backfilling population_metrics for experiment {idx} ({len(state.population)} genomes)...")
				eval_results = self.evaluator.evaluate_batch(state.population)
				state.evals = [(r.ce, r.acc) for r in eval_results]
				result.population_metrics = state.evals
				self._resave_checkpoint(idx, result)
			self.log(f"Loaded checkpoint for experiment {idx}: CE={state.fitness:.4f}")
		else:
			# Checkpoint not found - try to query database for completed phase results
			self.log(f"Warning: No checkpoint found for experiment {idx}, querying database...")
			db_result = self._load_from_database(idx, exp_config)
			if db_result:
				state.genome, state.population, state.threshold, state.fitness = db_result
				self.log(f"Loaded from database for experiment {idx}: CE={state.fitness:.4f}")
			else:
				# Cannot skip this experiment without its results
				raise ValueError(
					f"Cannot resume from experiment {start_idx}: "
					f"No checkpoint or database results found for experiment {idx} ({exp_config.name}). "
					f"Either run from the beginning or provide a valid checkpoint."
				)
		# Stage boundary detection during skip
		self._maybe_freeze_stage(idx, exp_config, state, verbose=False)

	def _tier_config_str(self) -> Optional[str]:
		"""Convert tier_config to string format for DB."""
		cfg = self.config
		if cfg.tier_config is None:
			return None
		tier_parts = []
		for tier in cfg.tier_config:
			if tier[0] is None:
				tier_parts.append(f"rest,{tier[1]},{tier[2]}")
			else:
				tier_parts.append(f"{tier[0]},{tier[1]},{tier[2]}")
		return ";".join(tier_parts)

	@staticmethod
	def _running_phase_type(exp_config: ExperimentConfig) -> str:
		"""Phase-type label for experiment tracking at run time."""
		adaptation_phase_types = {
			ExperimentType.NEUROGENESIS: "neurogenesis",
			ExperimentType.SYNAPTOGENESIS: "synaptogenesis",
			ExperimentType.AXONOGENESIS: "axonogenesis",
		}
		if exp_config.experiment_type == ExperimentType.GRID_SEARCH:
			return "grid_search"
		if exp_config.experiment_type == ExperimentType.LAMBDA_SWEEP:
			return "lambda_sweep"
		if exp_config.experiment_type == ExperimentType.GRAFT:
			return "graft"
		if exp_config.experiment_type == ExperimentType.ENSEMBLE:
			return "ensemble"
		if exp_config.experiment_type in adaptation_phase_types:
			return adaptation_phase_types[exp_config.experiment_type]
		opt_target = "bits" if exp_config.optimize_bits else "neurons" if exp_config.optimize_neurons else "connections"
		return f"{'ga' if exp_config.experiment_type == ExperimentType.GA else 'ts'}_{opt_target}"

	def _register_experiment(
		self,
		idx: int,
		exp_config: ExperimentConfig,
		exp_checkpoint_dir: Optional[Path],
	) -> tuple[Optional[int], Optional[int]]:
		"""Create or mark-running the DB experiment record for this config spec.

		Each config spec becomes its own experiment with proper name and sequence_order.
		Returns (experiment_id, tracker_experiment_id).
		"""
		cfg = self.config
		experiment_id = None
		tracker_experiment_id = None
		phase_type = self._running_phase_type(exp_config)

		# Check if experiment already exists (created when flow was queued from dashboard)
		existing_experiment_id = self._experiment_ids.get(idx)
		if existing_experiment_id:
			experiment_id = existing_experiment_id
			tracker_experiment_id = existing_experiment_id
			# Update existing experiment status to running
			if self.dashboard_client:
				try:
					self.dashboard_client.experiment_started(experiment_id)
					self.log(f"Started experiment {experiment_id}: {exp_config.name} (existing)")
				except Exception as e:
					self.log(f"Warning: Failed to update experiment status: {e}")
			elif self.tracker:
				try:
					self.tracker.update_experiment_status(experiment_id, "running")
					self.log(f"Started experiment {experiment_id}: {exp_config.name} (existing)")
				except Exception as e:
					self.log(f"Warning: Failed to update experiment status via tracker: {e}")
		elif self.tracker:
			try:
				# Create experiment with config spec name and sequence_order
				tracker_experiment_id = self.tracker.start_experiment(
					name=exp_config.name,  # Use config spec name, NOT flow name
					flow_id=self._flow_id,
					sequence_order=idx,
					tier_config=self._tier_config_str(),
					context_size=cfg.context_size,
					population_size=exp_config.population_size,
					phase_type=phase_type,
					max_iterations=1 if exp_config.experiment_type in (ExperimentType.GRID_SEARCH, ExperimentType.LAMBDA_SWEEP, ExperimentType.GRAFT, ExperimentType.ENSEMBLE) else (exp_config.generations if exp_config.experiment_type == ExperimentType.GA else exp_config.iterations),
				)
				experiment_id = tracker_experiment_id
				self._experiment_ids[idx] = experiment_id
				self.log(f"Created experiment {experiment_id}: {exp_config.name} (sequence_order={idx})")
			except Exception as e:
				self.log(f"Warning: Failed to create experiment via tracker: {e}")

		# Fallback to dashboard_client if tracker not available
		if not experiment_id and self.dashboard_client:
			try:
				experiment_id = self.dashboard_client.create_experiment(
					name=exp_config.name,
					log_path=str(exp_checkpoint_dir) if exp_checkpoint_dir else "",
					config=exp_config.to_dict(),
				)
				self._experiment_ids[idx] = experiment_id

				# Link experiment to flow
				if self._flow_id:
					self.dashboard_client.link_experiment_to_flow(
						flow_id=self._flow_id,
						experiment_id=experiment_id,
						sequence_order=idx,
					)
				self.log(f"Created experiment {experiment_id}: {exp_config.name} (via dashboard)")
			except Exception as e:
				self.log(f"Warning: Failed to create experiment in dashboard: {e}")

		return experiment_id, tracker_experiment_id

	def _pick_train_subset(self, state: _RunState) -> int:
		"""Random train subset, avoiding previous phase's subset."""
		n = self.evaluator.num_parts
		if state.prev_train_idx is None:
			exp_train_idx = random.randint(0, n - 1)
		else:
			candidates = [i for i in range(n) if i != state.prev_train_idx]
			exp_train_idx = random.choice(candidates)
		state.prev_train_idx = exp_train_idx
		return exp_train_idx

	def _run_one_experiment(
		self,
		idx: int,
		exp_config: ExperimentConfig,
		experiment_id: Optional[int],
		tracker_experiment_id: Optional[int],
		exp_checkpoint_dir: Optional[Path],
		state: _RunState,
	) -> None:
		"""Create + run one Experiment, then roll its results into the loop state."""
		cfg = self.config
		# MCST S0 guard: a hierarchical stage-0 grid must leave the next stage
		# enough budget to pay its per-class floors.
		if (getattr(exp_config, 'ids_tier_sizing', False)
				and getattr(exp_config, 'target_stage', 0) == 0
				and self._s1_evaluator is not None
				and exp_config.tier_next_stage_classes is None):
			exp_config.tier_next_stage_classes = self._s1_evaluator.vocab_size
		experiment = Experiment(
			config=exp_config,
			evaluator=self.evaluator,
			logger=self.log,
			checkpoint_dir=exp_checkpoint_dir,
			dashboard_client=self.dashboard_client,
			experiment_id=experiment_id,
			tracker=self.tracker,
			flow_id=self._flow_id,
			shutdown_check=self.shutdown_check,
			full_evaluator=self.full_evaluator,
			test_scope=self.config.test_scope,
		)
		if exp_config.experiment_type == ExperimentType.GRAFT:
			self._seed_graft_source(experiment, state)

		result = experiment.run(
			initial_genome=state.genome,
			initial_fitness=state.fitness if exp_config.experiment_type == ExperimentType.TS else None,
			initial_population=state.population,
			initial_threshold=state.threshold,
			tracker_experiment_id=tracker_experiment_id,  # Pass this experiment's ID
			initial_evals=state.evals,
			train_subset_idx=self._pick_train_subset(state),
		)

		self._results.append(result)

		# Check if experiment was stopped due to shutdown
		if result.was_shutdown:
			self.log(f"Experiment {idx} stopped due to shutdown, stopping flow")
			state.stopped_at_idx = idx
			raise FlowStoppedError("Shutdown requested during experiment")

		# Also check shutdown_check after experiment completes
		# (in case shutdown was requested while experiment was finishing)
		if self.shutdown_check and self.shutdown_check():
			self.log(f"Shutdown detected after experiment {idx}, stopping flow")
			state.stopped_at_idx = idx
			raise FlowStoppedError("Shutdown requested after experiment")

		# Update state for next experiment
		state.genome = result.best_genome
		state.population = result.final_population
		state.threshold = result.final_threshold
		state.fitness = result.final_fitness
		state.evals = result.population_metrics

		# IDS: compute and store extra metrics (F1, FPR, per-class) on test set
		if cfg.architecture_type == "ids" and self.full_evaluator and state.genome and tracker_experiment_id:
			try:
				self._store_ids_metrics(state.genome, tracker_experiment_id, result)
			except Exception as e:
				self.log(f"  Warning: Failed to compute IDS metrics: {e}")

	# IDS-90 ensemble_member_flows: the fixed members, loaded read-only by the worker at
	# ingestion (EnsemblePhase). None = no ensemble phase.
	ensemble_phase = None

	def _run_ensemble(self, exp_config: ExperimentConfig, experiment_id: Optional[int]) -> ExperimentResult:
		if self.ensemble_phase is None:
			raise ValueError("an 'ensemble' phase needs ensemble_member_flows (the worker built no EnsemblePhase)")
		return self.ensemble_phase.run(exp_config.name, experiment_id, self._flow_id)

	# IDS-86 ids_graft_source_flow: a COMPLETED flow's GA winners, loaded read-only by the
	# worker at ingestion (GraftSourceLoader). None = the graft grafts this flow's own GA.
	graft_source = None

	def _seed_graft_source(self, experiment: Experiment, state: _RunState) -> None:
		"""Seed the graft from the source flow (its GA final population + metrics) and pin the
		pairing with its GA test rows; this flow's experiment rows are the only writes."""
		src = self.graft_source
		if src is None:
			return
		state.genome, state.population, state.evals, state.threshold = src.best_genome, src.population, src.metrics, src.threshold
		experiment.graft_paired_hashes = src.paired_hashes
		self.log(f"  [GRAFT] sources from flow {src.flow_id} experiment {src.experiment_id} ({src.checkpoint_path}, "
			f"worker ABI {src.worker_abi})")

	def _maybe_freeze_stage(
		self,
		idx: int,
		exp_config: ExperimentConfig,
		state: _RunState,
		verbose: bool,
	) -> None:
		"""Detect a stage boundary after experiment idx; freeze + reset state if crossed."""
		cfg = self.config
		if not (state.has_stages and idx + 1 < len(cfg.experiments)):
			return
		next_config = cfg.experiments[idx + 1]
		if not (hasattr(next_config, 'target_stage') and next_config.target_stage != exp_config.target_stage):
			return
		self._handle_stage_boundary(
			prev_stage=exp_config.target_stage,
			next_stage=next_config.target_stage,
			current_genome=state.genome,
			current_population=state.population,
			current_evals=state.evals,
			frozen_genomes=state.frozen_genomes,
			frozen_populations=state.frozen_populations,
			verbose=verbose,
		)
		# NO winner-based budget hand-off (Luiz 28/08): each stage draws its own
		# slice of the joint cap, planned up front. Charging S1 the S0 winner let
		# a greedy gate starve S1 to its floors.
		state.genome = None
		state.population = None
		state.fitness = None
		state.threshold = None
		state.evals = None

	def _mark_flow_completed(self) -> None:
		"""Flow completed successfully — notify dashboard."""
		if self.dashboard_client and self._flow_id:
			try:
				self.dashboard_client.flow_completed(self._flow_id)
			except Exception as e:
				self.log(f"Warning: Failed to mark flow completed: {e}")

	def _handle_flow_stopped(self, state: _RunState) -> None:
		"""Flow unwound gracefully via shutdown_check returning True.

		This can mean either:
		 (a) cancel/shutdown (worker SIGTERM, dashboard cancel) → status='cancelled'
		 (b) pause requested via POST /api/flows/<id>/pause     → status='paused'
		Distinguish by re-reading the flow's pause_requested flag from the dashboard.
		"""
		is_pause = False
		if self.dashboard_client and self._flow_id:
			try:
				cur = self.dashboard_client.get_flow(self._flow_id)
				if cur and cur.get("pause_requested"):
					is_pause = True
			except Exception:
				pass

		if is_pause:
			self.log("Flow paused at end of generation (per-gen checkpoint already on disk)")
		else:
			self.log("Flow stopped due to shutdown request")

		# Save checkpoint to database so we can resume later (same path for pause + stop;
		# the per-gen GA checkpoint on disk is the primary resume vehicle, but a DB
		# checkpoint also helps re-pick-up the flow at the right experiment index).
		if self.checkpoint_dir and state.genome and self.dashboard_client and self._flow_id:
			try:
				checkpoint_id = self._save_stop_checkpoint_to_db(
					stopped_at_idx=state.stopped_at_idx or len(self._results),
					current_genome=state.genome,
					current_fitness=state.fitness,
					current_population=state.population,
					current_threshold=state.threshold,
				)
				if checkpoint_id:
					# Update flow's seed_checkpoint_id so it resumes from here
					self.dashboard_client.set_flow_checkpoint(self._flow_id, checkpoint_id)
					self.log(f"Checkpoint saved to database (id={checkpoint_id})")
			except Exception as e:
				self.log(f"Warning: Failed to save stop checkpoint: {e}")

		# Set final status. Pause → 'paused' (resumable later via /api/flows/<id>/resume);
		# Stop → 'cancelled' (preserves existing semantics; worker re-queues for shutdown).
		if self.dashboard_client and self._flow_id:
			try:
				self.dashboard_client.update_flow(
					self._flow_id, status="paused" if is_pause else "cancelled"
				)
			except Exception:
				pass

	def _handle_flow_failed(self, error: Exception) -> None:
		"""Flow failed — notify dashboard."""
		if self.dashboard_client and self._flow_id:
			try:
				self.dashboard_client.flow_failed(self._flow_id, str(error))
			except Exception:
				pass

	def _compute_combined_for_type(
		self,
		genome_type: str,
		genome_pair: list[ClusterGenome],
	) -> Optional[tuple[float, float, list[float], list[float]]]:
		"""Evaluate one genome-type pair across stages and store to dashboard.

		Returns (ce, acc, stage_ces, stage_accs), or None if evaluation failed.
		"""
		cfg = self.config
		try:
			result = self.evaluator.compute_combined_metrics(
				genome_pair,
				label_smoothing=cfg.label_smoothing,
				invalid_mode=cfg.invalid_mode,
				top_m=cfg.top_m,
				unigram_lambda=cfg.unigram_lambda,
				bigram_lambda=cfg.bigram_lambda,
			)
		except Exception as e:
			self.log(f"  Warning: Failed to compute combined metrics for {genome_type}: {e}")
			return None

		ce = result.ce
		acc = result.acc
		stage_ces = [sm.ce for sm in result.stage_metrics] if result.stage_metrics else [0.0, 0.0]
		stage_accs = [sm.acc for sm in result.stage_metrics] if result.stage_metrics else [0.0, 0.0]
		self.log(f"  {genome_type}: CE={ce:.4f}, ACC={acc:.2%}, S0 CE={stage_ces[0]:.4f} ACC={stage_accs[0]:.2%}, S1 CE={stage_ces[1]:.4f} ACC={stage_accs[1]:.2%}")

		# Store in dashboard
		if self.dashboard_client and self._flow_id:
			try:
				self.dashboard_client.create_combined_test_summary(
					flow_id=self._flow_id,
					genome_type=genome_type,
					combined_ce=ce,
					combined_accuracy=acc,
					per_stage_ce=stage_ces,
					per_stage_acc=stage_accs,
				)
			except Exception as e:
				self.log(f"  Warning: Failed to store combined test summary: {e}")

		return ce, acc, stage_ces, stage_accs

	def _compute_multistage_combined(
		self,
		state: _RunState,
	) -> tuple[list[Optional[ClusterGenome]], Optional[float], Optional[float], Optional[list[float]]]:
		"""Multi-stage: freeze last stage + compute combined CE for all 3 genome types.

		Returns (stage_genomes_list, combined_ce, combined_accuracy, per_stage_ce).
		"""
		cfg = self.config
		combined_ce = None
		combined_accuracy = None
		per_stage_ce = None

		# Last stage genome = current genome (best_fitness)
		state.frozen_genomes[cfg.num_stages - 1] = state.genome
		stage_genomes_list = list(state.frozen_genomes)

		# Save last stage population for combined test summary
		if state.population is not None and state.evals is not None:
			state.frozen_populations[cfg.num_stages - 1] = (list(state.population), list(state.evals))

		# Check all stages have genomes
		if all(g is not None for g in stage_genomes_list):
			self.log("")
			self.log("Computing combined metrics across all stages for all genome types...")

			# Compute combined for all 3 genome types (best_ce, best_acc, best_fitness)
			genome_types_to_compute = self._build_combined_genome_pairs(
				state.frozen_genomes, state.frozen_populations, cfg.num_stages
			)

			for genome_type, genome_pair in genome_types_to_compute.items():
				combined = self._compute_combined_for_type(genome_type, genome_pair)
				# Use best_fitness as the primary combined result
				if combined is not None and genome_type == "best_fitness":
					combined_ce, combined_accuracy, per_stage_ce, _ = combined

		return stage_genomes_list, combined_ce, combined_accuracy, per_stage_ce

	@staticmethod
	def _cascade_ready(state: "_RunState") -> bool:
		"""Can a combined 10-class cascade be computed from this state?

		Exactly two things must hold: S0 was frozen at the stage boundary, and an
		S1 genome exists as the current genome. Deliberately NOT
		`all(frozen_genomes)` — frozen_genomes[1] is written by the finalizer this
		gates, so that form demanded its callee's postcondition and silently
		skipped the cascade on every hierarchical run ever made.
		"""
		return (len(state.frozen_genomes) == 2
				and state.frozen_genomes[0] is not None
				and state.genome is not None)

	def _finalize_ids_hierarchical(
		self,
		state: _RunState,
	) -> tuple[list[Optional[ClusterGenome]], Optional[float]]:
		"""IDS hierarchical: combined S0→S1 test evaluation on test set.

		Returns (stage_genomes_list, combined_accuracy or None).
		"""
		# Freeze S1 genome (state.genome at this point is the last S1 result)
		state.frozen_genomes[1] = state.genome
		stage_genomes_list = list(state.frozen_genomes)
		combined_accuracy = None
		try:
			ids_combined = self._compute_ids_hierarchical_combined(
				state.frozen_genomes[0], state.frozen_genomes[1]
			)
			if ids_combined:
				combined_accuracy = ids_combined.get("accuracy")
				self.log("")
				self.log(f"  Combined 10-class: Acc={ids_combined['accuracy']:.2%}, "
						  f"F1={ids_combined['f1_macro']:.4f}, FPR={ids_combined['fpr']:.4f}")
		except Exception as e:
			self.log(f"  Warning: Failed to compute combined IDS metrics: {e}")
		return stage_genomes_list, combined_accuracy

	def _log_flow_complete(
		self,
		final_result: ExperimentResult,
		combined_ce: Optional[float],
		combined_accuracy: Optional[float],
		elapsed: float,
	) -> None:
		self.log("")
		self.log("=" * 70)
		self.log(f"  FLOW COMPLETE: {self.config.name}")
		self.log("=" * 70)
		if combined_ce is not None:
			self.log(f"  Combined CE: {combined_ce:.4f}")
			self.log(f"  Combined Accuracy: {combined_accuracy:.2%}")
		elif combined_accuracy is not None:
			self.log(f"  Combined Accuracy: {combined_accuracy:.2%}")
		else:
			self.log(f"  Final CE: {final_result.final_fitness:.4f}")
			if final_result.final_accuracy:
				self.log(f"  Final Accuracy: {final_result.final_accuracy:.2%}")
		self.log(f"  Total Duration: {elapsed:.1f}s")
		self.log("")

	def _finalize(self, state: _RunState, start_time: float) -> FlowResult:
		"""Combined-stage test evaluation + final logging + FlowResult assembly."""
		cfg = self.config
		elapsed = time.time() - start_time

		# Get final result (handle edge case of no results)
		if not self._results:
			raise ValueError("Flow completed but no experiment results were recorded.")
		final_result = self._results[-1]

		stage_genomes_list = None
		combined_ce = None
		combined_accuracy = None
		per_stage_ce = None

		# Multi-stage: compute combined CE for all 3 genome types
		if state.is_multi_stage and state.genome is not None:
			stage_genomes_list, combined_ce, combined_accuracy, per_stage_ce = (
				self._compute_multistage_combined(state)
			)

		# IDS hierarchical: combined S0→S1 test evaluation on test set
		is_ids_hierarchical = cfg.architecture_type == "ids" and self._s0_full_evaluator is not None
		if is_ids_hierarchical:
			# The S1 genome is `state.genome` and is only written into
			# frozen_genomes[1] INSIDE _finalize_ids_hierarchical. The old guard
			# asked `all(g is not None for g in frozen_genomes)`, i.e. it demanded
			# its own callee's postcondition, so it was never satisfiable and the
			# cascade was skipped in silence. Check what actually has to be true:
			# S0 was frozen at the stage boundary, and a current S1 genome exists.
			if self._cascade_ready(state):
				stage_genomes_list, ids_accuracy = self._finalize_ids_hierarchical(state)
				if ids_accuracy is not None:
					combined_accuracy = ids_accuracy
			else:
				# LOUD, not silent: a hierarchical flow that reaches here without
				# two stages produced no cascade, and its per-stage numbers are
				# binary-scale. Saying so beats shipping them under a combined label.
				self.log(f"  Cascade SKIPPED: stages={len(state.frozen_genomes)} "
						 f"S0={'set' if state.frozen_genomes and state.frozen_genomes[0] is not None else 'MISSING'} "
						 f"S1={'set' if state.genome is not None else 'MISSING'} — no combined "
						 "10-class result. Check the phases carry S0:/S1: name prefixes.")

		self._log_flow_complete(final_result, combined_ce, combined_accuracy, elapsed)

		return FlowResult(
			flow_name=cfg.name,
			experiment_results=self._results,
			final_genome=final_result.best_genome,
			final_fitness=combined_ce if combined_ce is not None else final_result.final_fitness,
			final_accuracy=combined_accuracy if combined_accuracy is not None else final_result.final_accuracy,
			total_elapsed_seconds=elapsed,
			flow_id=self._flow_id,
			stage_genomes=stage_genomes_list,
			combined_ce=combined_ce,
			combined_accuracy=combined_accuracy,
			per_stage_ce=per_stage_ce,
		)

	def _store_ids_metrics(self, genome: ClusterGenome, experiment_id: int, exp_result=None):
		"""Store IDS metrics on the test set via tracker.

		Uses Rust-computed F1/FPR/accuracy from the experiment's test evaluation pass
		(same training run as test progression) for top-level metrics.
		Only calls predict_classes() for the per-class breakdown (confusion matrix,
		per-class F1/recall) which the Rust path doesn't provide.
		"""
		from wnn.ids.metrics import compute_ids_metrics

		evaluator = self.full_evaluator
		if not hasattr(evaluator, 'predict_classes'):
			return

		self.log(f"  Computing IDS per-class metrics on test set...")
		y_pred = evaluator.predict_classes(genome)
		y_true = evaluator.y_test
		num_classes = evaluator.num_classes
		class_names = getattr(evaluator, 'class_names', None)

		metrics = compute_ids_metrics(y_true, y_pred, num_classes)
		if class_names:
			metrics['class_names'] = class_names

		# Override top-level metrics with Rust test evaluation values (same training run
		# as test progression) so both dashboard views show identical numbers.
		if exp_result and exp_result.test_f1 is not None:
			metrics['f1_macro'] = exp_result.test_f1
			metrics['fpr'] = exp_result.test_fpr
			metrics['accuracy'] = exp_result.test_acc

		if exp_result is not None and getattr(exp_result, "graft_provenance", None):
			metrics['graft'] = exp_result.graft_provenance  # IDS-86: CV tables, pools, winners

		self.log(f"  Test: acc={metrics.get('accuracy', 0):.4f}, "
				  f"F1={metrics.get('f1_macro', 0):.4f}, "
				  f"FPR={metrics.get('fpr', 0):.4f}")

		if self.tracker:
			self.tracker.update_experiment_extra_metrics(experiment_id, metrics)

	def _hierarchical_routed_predictions(self, s0_genome, s1_genome):
		"""Route the WHOLE test partition through S0 then S1, in 10-class space.

		Returns (combined_pred, routed_mask, s0_preds). Routing is by S0's
		PREDICTION, not by the true label: benign rows S0 admits go to S1 and come
		back as some attack class, which is precisely why a cascade's benign-FPR
		equals its gate's FPR. Scoring only true attacks would hide that.
		"""
		import numpy as np

		s0_eval = self._s0_full_evaluator
		s1_route = self._s1_route_evaluator
		s0_preds = np.asarray(s0_eval.predict_classes(s0_genome))
		s1_preds = np.asarray(s1_route.predict_classes(s1_genome))
		if len(s0_preds) != len(s1_preds):
			raise ValueError(
				f"cascade row mismatch: S0 scored {len(s0_preds)} rows but the S1 routing "
				f"evaluator scored {len(s1_preds)}. Both must hold the same test partition "
				"in the same order, or the routing joins unrelated rows.")
		combined = np.zeros(len(s0_preds), dtype=np.int64)
		routed = s0_preds == 1
		# S1 speaks 0-8 (Normal dropped); the 10-class space wants 1-9.
		combined[routed] = s1_preds[routed] + 1
		return combined, routed, s0_preds

	def _compute_ids_hierarchical_combined(
		self,
		s0_genome: ClusterGenome,
		s1_genome: ClusterGenome,
	) -> Optional[dict]:
		"""TRUE combined 10-class metrics for the hierarchical IDS cascade.

		1. S0 classifies every test flow Normal (0) / Attack (1)
		2. Rows S0 called Attack go to S1, which names the attack type (0-8)
		3. Those are remapped to 1-9; everything else is 0
		4. The result is scored against the 10-class ground truth

		Until 26/08/2026 step 4 did not exist: `combined_pred` was allocated and
		abandoned, and S0's BINARY metrics were returned under the "combined" keys
		with a TODO. That made the hierarchical arm look like it beat the flat
		multi arm by ~50 points when it was simply reporting a 2-class macro-F1
		next to a 10-class one. The blocker recorded in that TODO — "the S0 test
		evaluator only has binary labels" — was stale: IDSEvaluator carries
		y_test_multi in binary mode. What was genuinely missing was an S1 that
		could score the rows S0 routes, which `s1_route_evaluator` now provides.
		"""
		import numpy as np
		from wnn.ids.metrics import compute_ids_metrics

		s0_eval = self._s0_full_evaluator
		s1_eval = self._s1_full_evaluator
		if self._s1_route_evaluator is None:
			self.log("  Cascade: no S1 routing evaluator — refusing to report S0 binary "
					 "metrics as a combined 10-class result.")
			return None
		y_true = s0_eval.y_test_multi
		if y_true is None:
			self.log("  Cascade: S0 evaluator carries no 10-class labels — cannot score.")
			return None

		self.log("Computing combined S0->S1 hierarchical metrics on test set...")
		combined_pred, routed, s0_preds = self._hierarchical_routed_predictions(s0_genome, s1_genome)
		y_true = np.asarray(y_true)
		if len(y_true) != len(combined_pred):
			raise ValueError(
				f"cascade label mismatch: {len(y_true)} ground-truth rows vs "
				f"{len(combined_pred)} predictions.")

		class_names = ["Normal"] + list(s1_eval.class_names or [])
		num_classes = len(class_names)
		combined = compute_ids_metrics(list(y_true), list(combined_pred), num_classes)

		benign = y_true == 0
		benign_fpr = float((combined_pred[benign] != 0).mean()) if benign.any() else None

		s0_metrics = compute_ids_metrics(list(s0_eval.y_test), list(s0_preds), 2)
		s1_metrics = compute_ids_metrics(
			list(s1_eval.y_test), list(s1_eval.predict_classes(s1_genome)),
			len(s1_eval.class_names or []) or 9)

		self.log(f"  S0 (binary gate): Acc={s0_metrics['accuracy']:.2%}, "
				 f"F1={s0_metrics['f1_macro']:.4f}, FPR={s0_metrics.get('fpr', float('nan')):.4f}")
		self.log(f"  S1 (9-class, true attacks): Acc={s1_metrics['accuracy']:.2%}, "
				 f"F1={s1_metrics['f1_macro']:.4f}")
		self.log(f"  Routed to S1: {int(routed.sum()):,}/{len(routed):,}")
		self.log(f"  COMBINED {num_classes}-class: Acc={combined['accuracy']:.2%}, "
				 f"macroF1={combined['f1_macro']:.4f}, benignFPR={benign_fpr:.4f}")

		combined_result = {
			"accuracy": combined["accuracy"],
			"f1_macro": combined["f1_macro"],
			"fpr": benign_fpr,
			"benign_fpr": benign_fpr,
			"num_classes": num_classes,
			"class_names": class_names,
			"per_class_recall": combined["per_class_recall"],
			"per_class_f1": combined["per_class_f1"],
			"confusion_matrix": combined["confusion_matrix"],
			"support": [int(v) for v in np.bincount(y_true, minlength=num_classes)],
			"routed_to_s1": int(routed.sum()),
			"s0_accuracy": s0_metrics["accuracy"],
			"s0_f1_macro": s0_metrics["f1_macro"],
			"s0_fpr": s0_metrics.get("fpr"),
			"s1_accuracy": s1_metrics["accuracy"],
			"s1_f1_macro": s1_metrics["f1_macro"],
		}

		self._store_hierarchical_test_summary(combined_result, s0_metrics, s1_metrics,
		                                    s0_genome=s0_genome)
		return combined_result

	def _store_hierarchical_test_summary(self, combined_result, s0_metrics, s1_metrics,
	                                   s0_genome=None) -> None:
		"""Persist the cascade result: the combined row, and the per-class detail.

		The per-class table and confusion matrix go into threshold_metadata under a
		`cascade` mode. The cascade has no tunable operating point the way the
		binary arm's seven threshold modes do — S0's own threshold already fixed
		it — so one honest mode is written rather than seven copies pretending to
		be independent calibrations.
		"""
		if not (self.dashboard_client and self._flow_id):
			return
		try:
			self.dashboard_client.create_combined_test_summary(
				flow_id=self._flow_id,
				genome_type="hierarchical_combined",
				combined_ce=0.0,  # No CE: the cascade emits hard classes, not a distribution
				combined_accuracy=combined_result["accuracy"],
				per_stage_ce=[0.0, 0.0],
				per_stage_acc=[s0_metrics["accuracy"], s1_metrics["accuracy"]],
			)
		except Exception as e:
			self.log(f"  Warning: Failed to store combined test summary: {e}")

		experiment_id = self._experiment_ids.get(len(self.config.experiments) - 1)
		if not experiment_id:
			self.log("  Note: no experiment id for the final phase — cascade per-class "
					 "detail computed but not persisted.")
			return
		try:
			metadata = {"cascade": {
				"f1": combined_result["f1_macro"],
				"fpr": combined_result["benign_fpr"],
				"acc": combined_result["accuracy"],
				"routed_to_s1": combined_result["routed_to_s1"],
				"per_class": {
					name: {
						"count": support,
						"recall": recall,
						"f1": f1,
					}
					for name, support, recall, f1 in zip(
						combined_result["class_names"], combined_result["support"],
						combined_result["per_class_recall"], combined_result["per_class_f1"])
				},
				"confusion": combined_result["confusion_matrix"],
			}}
			# Written as its own genome_type so it can never be confused with the
			# per-stage rows: those are S0 binary and S1 nine-class numbers, on
			# different label spaces, and averaging them with this one would be
			# the very mistake this whole path exists to stop.
			self.dashboard_client.create_test_summary(
				experiment_id=experiment_id,
				test_point="final",
				genome_type="hierarchical_cascade",
				genome_hash="cascade",
				ce=0.0,
				accuracy=combined_result["accuracy"],
				flow_id=self._flow_id,
				f1_macro=combined_result["f1_macro"],
				fpr=combined_result["benign_fpr"],
				threshold_metadata=json.dumps(metadata),
			)
			self.log(f"  Cascade persisted: genome_type=hierarchical_cascade, "
					 f"{combined_result['num_classes']}-class per-class + confusion")
			# The DEPLOYED gate, as its own row. The cascade uses the FROZEN S0
			# genome (the search's current-best carried across the stage
			# boundary), which for 3/5 MCSD seeds matched none of the five
			# persisted best_* rows — so without this row the DB does not
			# contain the gate that actually produced the published cascade
			# (ids_results.md §9C, the best_genome != pop[0] failure again).
			gate_meta = {"frozen_s0_gate": {
				"acc": combined_result.get("s0_accuracy"),
				"f1": combined_result.get("s0_f1_macro"),
				"fpr": combined_result.get("s0_fpr"),
				"routed_to_s1": combined_result.get("routed_to_s1"),
			}}
			if s0_genome is not None:
				gate_meta["frozen_s0_gate"]["genome"] = {
					"clusters": len(s0_genome.neurons_per_cluster),
					"neurons_per_cluster": list(s0_genome.neurons_per_cluster),
					"total_neurons": sum(s0_genome.neurons_per_cluster),
					"bits_min": min(s0_genome.bits_per_neuron),
					"bits_max": max(s0_genome.bits_per_neuron),
				}
			self.dashboard_client.create_test_summary(
				experiment_id=experiment_id,
				test_point="final",
				genome_type="frozen_s0_gate",
				genome_hash="frozen_s0",
				ce=0.0,
				accuracy=combined_result.get("s0_accuracy") or 0.0,
				flow_id=self._flow_id,
				f1_macro=combined_result.get("s0_f1_macro") or 0.0,
				fpr=combined_result.get("s0_fpr"),
				threshold_metadata=json.dumps(gate_meta),
			)
			self.log(f"  Frozen S0 gate persisted: genome_type=frozen_s0_gate"
					 + (f", {sum(s0_genome.neurons_per_cluster)} neurons" if s0_genome is not None else ""))
		except Exception as e:
			self.log(f"  Warning: Failed to store cascade per-class detail: {e}")

	def _run_lambda_sweep(
		self,
		exp_config: ExperimentConfig,
		experiment_id: Optional[int],
		checkpoint_dir: Optional[Path],
	) -> ExperimentResult:
		"""Run a lambda sweep experiment (eval-only, no training).

		Loads genomes from specified checkpoints, sweeps unigram_lambda values,
		and stores each result as a combined test summary in the dashboard.
		"""
		import time as _time
		cfg = self.config
		start = _time.time()

		self.log("")
		self.log("=" * 70)
		self.log(f"  LAMBDA SWEEP: {exp_config.name}")
		self.log("=" * 70)

		lambda_values = exp_config.lambda_values or [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
		bigram_lambda_values = exp_config.bigram_lambda_values
		self.log(f"  Lambda values: {lambda_values}")
		if bigram_lambda_values:
			self.log(f"  Bigram lambda values: {bigram_lambda_values}")
		self.log(f"  Genome type: {exp_config.genome_type}")

		# Load genomes from checkpoints
		checkpoint_ids = [exp_config.s0_checkpoint_id, exp_config.s1_checkpoint_id]
		stage_genomes: list[ClusterGenome] = []

		for stage, ckpt_id in enumerate(checkpoint_ids):
			if ckpt_id is None:
				raise ValueError(f"Missing checkpoint ID for stage {stage} (s{stage}_checkpoint_id)")

			self.log(f"  Loading S{stage} genome from checkpoint {ckpt_id}...")
			ckpt = self.dashboard_client.get_checkpoint(ckpt_id)
			if not ckpt or not ckpt.get("file_path"):
				raise ValueError(f"Checkpoint {ckpt_id} not found or has no file_path")

			ckpt_path = Path(ckpt["file_path"])
			if not ckpt_path.exists():
				raise ValueError(f"Checkpoint file not found: {ckpt_path}")

			if ckpt_path.suffix == '.gz':
				with gzip.open(ckpt_path, 'rt', encoding='utf-8') as f:
					data = json.load(f)
			else:
				with open(ckpt_path, 'r') as f:
					data = json.load(f)

			# Extract genome by type
			genome = self._extract_genome_from_checkpoint(data, exp_config.genome_type)
			if genome is None:
				raise ValueError(f"Could not find {exp_config.genome_type} genome in checkpoint {ckpt_id}")

			self.log(f"    S{stage}: {len(genome.neurons_per_cluster)} clusters, "
					 f"bits={genome.bits_per_neuron[:3]}..., neurons={genome.neurons_per_cluster[:3]}...")
			stage_genomes.append(genome)

		# Build sweep points: (unigram_lambda, bigram_lambda) pairs
		if bigram_lambda_values:
			# 2D grid sweep
			sweep_points = [(ul, bl) for ul in lambda_values for bl in bigram_lambda_values
							if ul + bl <= 1.0 + 1e-9]
			self.log("")
			self.log(f"  {'λ_uni':>8}  {'λ_bi':>8}  {'Combined CE':>12}  {'Combined Acc':>12}  {'S0 CE':>8}  {'S1 CE':>8}")
			self.log(f"  {'─'*8}  {'─'*8}  {'─'*12}  {'─'*12}  {'─'*8}  {'─'*8}")
		else:
			sweep_points = [(lam, 0.0) for lam in lambda_values]
			self.log("")
			self.log(f"  {'Lambda':>8}  {'Combined CE':>12}  {'Combined Acc':>12}  {'S0 CE':>8}  {'S1 CE':>8}")
			self.log(f"  {'─'*8}  {'─'*12}  {'─'*12}  {'─'*8}  {'─'*8}")

		best_ce = float('inf')
		best_point = (0.0, 0.0)
		results_table = []

		for uni_lam, bi_lam in sweep_points:
			result = self.evaluator.compute_combined_metrics(
				stage_genomes,
				label_smoothing=cfg.label_smoothing,
				invalid_mode=cfg.invalid_mode,
				top_m=cfg.top_m,
				unigram_lambda=uni_lam,
				bigram_lambda=bi_lam,
			)
			ce = result.ce
			acc = result.acc
			s0_ce = result.stage_metrics[0].ce if result.stage_metrics else 0.0
			s1_ce = result.stage_metrics[1].ce if result.stage_metrics and len(result.stage_metrics) > 1 else 0.0

			if bigram_lambda_values:
				self.log(f"  {uni_lam:>8.3f}  {bi_lam:>8.3f}  {ce:>12.4f}  {acc:>11.2%}  {s0_ce:>8.4f}  {s1_ce:>8.4f}")
			else:
				self.log(f"  {uni_lam:>8.3f}  {ce:>12.4f}  {acc:>11.2%}  {s0_ce:>8.4f}  {s1_ce:>8.4f}")

			if ce < best_ce:
				best_ce = ce
				best_point = (uni_lam, bi_lam)

			results_table.append({
				"unigram_lambda": uni_lam, "bigram_lambda": bi_lam,
				"ce": ce, "accuracy": acc,
				"s0_ce": s0_ce, "s1_ce": s1_ce,
			})

			# Store each result as a combined test summary
			if self.dashboard_client and self._flow_id:
				try:
					genome_label = f"uni{uni_lam:.3f}_bi{bi_lam:.3f}" if bi_lam > 0 else f"unigram_l{uni_lam:.3f}"
					self.dashboard_client.create_combined_test_summary(
						flow_id=self._flow_id,
						genome_type=genome_label,
						combined_ce=ce,
						combined_accuracy=acc,
						per_stage_ce=[s0_ce, s1_ce],
						unigram_lambda=uni_lam,
					)
				except Exception as e:
					self.log(f"    Warning: Failed to store test evaluation: {e}")

		self.log("")
		if bigram_lambda_values:
			self.log(f"  Best: λ_uni={best_point[0]:.3f}, λ_bi={best_point[1]:.3f} → CE={best_ce:.4f}")
		else:
			self.log(f"  Best: λ={best_point[0]:.3f} → CE={best_ce:.4f}")

		elapsed = _time.time() - start
		self.log(f"  Completed in {elapsed:.1f}s")

		# Mark experiment as completed
		if self.dashboard_client and experiment_id:
			try:
				self.dashboard_client.experiment_completed(
					experiment_id,
					best_ce=best_ce,
					best_accuracy=max(r["accuracy"] for r in results_table),
				)
			except Exception:
				pass
		if self.tracker and experiment_id:
			try:
				self.tracker.update_experiment_status(experiment_id, "completed")
			except Exception:
				pass

		# Return a minimal ExperimentResult
		return ExperimentResult(
			experiment_name=exp_config.name,
			strategy_type="lambda_sweep",
			initial_fitness=None,
			final_fitness=best_ce,
			final_accuracy=max(r["accuracy"] for r in results_table),
			improvement_percent=0.0,
			iterations_run=len(sweep_points),
			best_genome=stage_genomes[0],  # S0 genome as placeholder
			final_population=None,
			final_threshold=None,
			elapsed_seconds=elapsed,
		)

	def _extract_genome_from_checkpoint(
		self, data: dict, genome_type: str,
	) -> Optional[ClusterGenome]:
		"""Extract a specific genome type from checkpoint data."""
		# Try pre-saved best_ce/best_acc genomes first
		if genome_type == "best_ce" and "best_ce_genome" in data:
			return ClusterGenome.deserialize(data["best_ce_genome"])
		if genome_type == "best_acc" and "best_acc_genome" in data:
			return ClusterGenome.deserialize(data["best_acc_genome"])

		# Fall back to phase_result
		if "phase_result" in data:
			pr = data["phase_result"]
			if genome_type == "best_fitness" and "best_genome" in pr:
				return ClusterGenome.deserialize(pr["best_genome"])

			# For best_ce/best_acc, search population_metrics
			pop = pr.get("final_population")
			metrics = data.get("population_metrics")
			if pop and metrics and len(pop) == len(metrics):
				# Handle both old (tuple) and new (dict/Metrics) format
				def _get_ce(m):
					return m.get("ce", m[0]) if isinstance(m, dict) else (m.ce if hasattr(m, 'ce') else m[0])
				def _get_acc(m):
					return m.get("acc", m[1]) if isinstance(m, dict) else (m.acc if hasattr(m, 'acc') else m[1])
				if genome_type == "best_ce":
					best_idx = min(range(len(metrics)), key=lambda i: _get_ce(metrics[i]))
				elif genome_type == "best_acc":
					best_idx = max(range(len(metrics)), key=lambda i: _get_acc(metrics[i]))
				else:
					best_idx = 0
				return ClusterGenome.deserialize(pop[best_idx])

			# Last resort: use best_genome regardless of type
			if "best_genome" in pr:
				return ClusterGenome.deserialize(pr["best_genome"])

		return None

	def _build_combined_genome_pairs(
		self,
		frozen_genomes: list[Optional[ClusterGenome]],
		frozen_populations: dict[int, tuple[list[ClusterGenome], list[tuple[float, float]]]],
		num_stages: int,
	) -> dict[str, list[ClusterGenome]]:
		"""Build genome pairs for combined test summary across stages.

		For each genome type (best_ce, best_acc, best_fitness), pick the corresponding
		genome from each stage's population and pair them together.

		Returns:
			Dict mapping genome_type -> list of genomes (one per stage)
		"""
		pairs: dict[str, list[ClusterGenome]] = {}

		# best_fitness = the frozen genomes (what was already tracked)
		if all(g is not None for g in frozen_genomes):
			pairs["best_fitness"] = [g for g in frozen_genomes if g is not None]

		# best_ce and best_acc from population metrics
		for genome_type in ("best_ce", "best_acc"):
			stage_picks: list[Optional[ClusterGenome]] = []
			for stage in range(num_stages):
				if stage in frozen_populations:
					pop, metrics = frozen_populations[stage]
					if not pop or not metrics or len(pop) != len(metrics):
						stage_picks.append(frozen_genomes[stage])
						continue

					def _get_ce_s(m):
						return m.get("ce", m[0]) if isinstance(m, dict) else (m.ce if hasattr(m, 'ce') else m[0])
					def _get_acc_s(m):
						return m.get("acc", m[1]) if isinstance(m, dict) else (m.acc if hasattr(m, 'acc') else m[1])
					if genome_type == "best_ce":
						best_idx = min(range(len(metrics)), key=lambda i: _get_ce_s(metrics[i]))
					else:
						best_idx = max(range(len(metrics)), key=lambda i: _get_acc_s(metrics[i]))
					stage_picks.append(pop[best_idx])
				else:
					# Fall back to frozen genome (best_fitness) if no population tracked
					stage_picks.append(frozen_genomes[stage])

			if all(g is not None for g in stage_picks):
				pairs[genome_type] = [g for g in stage_picks if g is not None]

		return pairs

	def _load_seed_checkpoint(
		self,
		checkpoint_path: str,
	) -> tuple[Optional[ClusterGenome], Optional[list[ClusterGenome]], Optional[float]]:
		"""Load seed data from checkpoint file."""
		try:
			path = Path(checkpoint_path)

			if path.suffix == '.gz':
				with gzip.open(path, 'rt', encoding='utf-8') as f:
					data = json.load(f)
			else:
				with open(path, 'r') as f:
					data = json.load(f)

			genome = None
			population = None
			threshold = None

			# Check for phase_result format
			if 'phase_result' in data:
				pr = data['phase_result']
				if 'best_genome' in pr:
					genome = ClusterGenome.deserialize(pr['best_genome'])
				if 'final_population' in pr and pr['final_population']:
					population = [ClusterGenome.deserialize(g) for g in pr['final_population']]
				if 'final_threshold' in pr:
					threshold = pr['final_threshold']

			# Check for final format
			elif 'final' in data:
				final = data['final']
				if 'genome' in final:
					genome = ClusterGenome.deserialize(final['genome'])
				if 'final_population' in final and final['final_population']:
					population = [ClusterGenome.deserialize(g) for g in final['final_population']]
				if 'final_threshold' in final:
					threshold = final['final_threshold']

			if genome:
				self.log(f"Loaded seed from checkpoint: {checkpoint_path}")
				if population:
					self.log(f"  Population: {len(population)} genomes")
				if threshold:
					self.log(f"  Threshold: {threshold:.4%}")

			return genome, population, threshold

		except Exception as e:
			self.log(f"Warning: Failed to load seed checkpoint: {e}")
			return None, None, None

	def _load_seed_from_leaderboard(
		self,
	) -> tuple[Optional[ClusterGenome], Optional[list[ClusterGenome]]]:
		"""Load seed genome(s) from the best genomes leaderboard."""
		cfg = self.config
		# Filter by feature encoding for IDS compatibility
		feat_sel = cfg.ids_feature_selection if cfg.architecture_type == "ids" else None
		n_bits = cfg.ids_n_bits if cfg.architecture_type == "ids" else None
		entries = self.dashboard_client.list_best_genomes(
			task_type=cfg.seed_leaderboard_task_type,
			stage=cfg.seed_leaderboard_stage,
			metric=cfg.seed_leaderboard_metric,
			limit=cfg.seed_leaderboard_count,
			feature_selection=feat_sel,
			n_bits=n_bits,
		)
		if not entries:
			self.log("  No genomes found on leaderboard")
			return None, None

		population = []
		for entry in entries:
			data = self.dashboard_client.get_best_genome_data(entry["id"])
			if not data or not data.get("connections_json"):
				continue
			# Reconstruct ClusterGenome from tiers_json + connections_json
			try:
				tiers_json = data.get("tiers_json", "[]")
				connections_str = data["connections_json"]
				connections = [int(c) for c in connections_str.split(",") if c.strip()]
				# Parse tiers to get bits_per_neuron and neurons_per_cluster
				# tiers_json from genome.__str__() or stored as JSON array
				import json as _json
				tiers = _json.loads(tiers_json) if tiers_json.startswith("[") else []
				if tiers and isinstance(tiers[0], dict):
					bits_per_neuron = []
					neurons_per_cluster = []
					for tier in tiers:
						n = tier.get("neurons", 1)
						b = tier.get("bits", 1)
						c = tier.get("clusters", 1)
						bits_per_neuron.extend([b] * c)
						neurons_per_cluster.extend([n] * c)
				else:
					# Fallback: use total_clusters/neurons with defaults
					total_clusters = data.get("total_clusters", 1)
					total_neurons = data.get("total_neurons", total_clusters)
					npg = max(1, total_neurons // total_clusters)
					bits_per_neuron = [16] * total_clusters
					neurons_per_cluster = [npg] * total_clusters

				genome = ClusterGenome(
					bits_per_neuron=bits_per_neuron,
					neurons_per_cluster=neurons_per_cluster,
					connections=connections if connections else None,
				)
				population.append(genome)
			except Exception as e:
				self.log(f"  Warning: failed to deserialize leaderboard genome {entry.get('id')}: {e}")

		if not population:
			return None, None

		# Filter out genomes incompatible with current input space.
		# Connections ARE the learned knowledge — regenerating them would discard
		# everything the neurons learned. Only use genomes trained on the same input space.
		total_input_bits = None
		if self.evaluator and hasattr(self.evaluator, 'total_input_bits'):
			total_input_bits = self.evaluator.total_input_bits
		elif self.evaluator and hasattr(self.evaluator, '_total_input_bits'):
			total_input_bits = self.evaluator._total_input_bits

		if total_input_bits:
			compatible = []
			skipped = 0
			for genome in population:
				if genome.connections and max(genome.connections) >= total_input_bits:
					skipped += 1
				else:
					compatible.append(genome)
			if skipped:
				self.log(f"  Skipped {skipped}/{len(population)} genomes (connections exceed {total_input_bits} input bits)")
			population = compatible
			if not population:
				self.log("  No compatible genomes found on leaderboard")
				return None, None

		best = population[0]  # First entry = best ranked
		return best, population

	def _save_stop_checkpoint_to_db(
		self,
		stopped_at_idx: int,
		current_genome: ClusterGenome,
		current_fitness: Optional[float],
		current_population: Optional[list[ClusterGenome]],
		current_threshold: Optional[float],
	) -> Optional[int]:
		"""Save a checkpoint to the database when the flow is stopped.

		Returns:
			Checkpoint ID if successful, None otherwise.
		"""
		# Get the experiment_id for the stopped experiment (or the last completed one)
		experiment_id = self._experiment_ids.get(stopped_at_idx) or (
			self._experiment_ids.get(stopped_at_idx - 1) if stopped_at_idx > 0 else None
		)
		if not self.dashboard_client or not experiment_id:
			self.log("Warning: Cannot save stop checkpoint - no dashboard client or experiment_id")
			return None

		self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

		# Save checkpoint file
		checkpoint_name = f"stopped_at_exp_{stopped_at_idx}"
		checkpoint_path = self.checkpoint_dir / f"{checkpoint_name}.json.gz"

		data = {
			"stopped_at_experiment": stopped_at_idx,
			"total_experiments": len(self.config.experiments),
			"completed_experiments": len(self._results),
			"current_genome": current_genome.serialize() if current_genome else None,
			"current_fitness": current_fitness,
			"current_population": [g.serialize() for g in current_population] if current_population else None,
			"current_threshold": current_threshold,
			"flow_name": self.config.name,
		}

		with gzip.open(checkpoint_path, 'wt', encoding='utf-8') as f:
			json.dump(data, f, separators=(',', ':'))

		self.log(f"Checkpoint file saved: {checkpoint_path}")

		# Register in database
		try:
			checkpoint_id = self.dashboard_client.checkpoint_created(
				experiment_id=experiment_id,
				file_path=str(checkpoint_path),
				name=checkpoint_name,
				final_fitness=current_fitness,
				final_accuracy=None,
				iterations_run=stopped_at_idx,
				genome_stats={"stopped": True, "resume_from": stopped_at_idx},
				is_final=False,
				checkpoint_type="user",  # Mark as user-initiated stop checkpoint
			)
			self.log(f"  Registered checkpoint {checkpoint_id} in database")
			self.log(f"  Resume from experiment {stopped_at_idx}")
			return checkpoint_id
		except Exception as e:
			self.log(f"Warning: Failed to register checkpoint in database: {e}")
			return None

	def _load_experiment_checkpoint(self, idx: int) -> Optional[ExperimentResult]:
		"""Load checkpoint for a specific experiment."""
		if not self.checkpoint_dir:
			return None

		exp_dir = self.checkpoint_dir / f"exp_{idx:02d}"
		if not exp_dir.exists():
			return None

		# Find the checkpoint file
		checkpoints = list(exp_dir.glob("*.json.gz"))
		if not checkpoints:
			return None

		checkpoint_path = checkpoints[0]  # Take first (should be only one)

		try:
			return read_experiment_checkpoint(checkpoint_path, f"Experiment {idx}")
		except Exception as e:
			self.log(f"Warning: Failed to load checkpoint for experiment {idx}: {e}")
			return None

	def _resave_checkpoint(self, idx: int, result: ExperimentResult) -> None:
		"""Re-save a checkpoint with updated fields (e.g. backfilled population_metrics)."""
		if not self.checkpoint_dir:
			return
		exp_dir = self.checkpoint_dir / f"exp_{idx:02d}"
		checkpoints = list(exp_dir.glob("*.json.gz"))
		if not checkpoints:
			return
		checkpoint_path = checkpoints[0]
		try:
			with gzip.open(checkpoint_path, 'rt', encoding='utf-8') as f:
				data = json.load(f)
			if result.population_metrics is not None:
				data["population_metrics"] = result.population_metrics
			with gzip.open(checkpoint_path, 'wt', encoding='utf-8') as f:
				json.dump(data, f, separators=(',', ':'))
			self.log(f"  Re-saved checkpoint with population_metrics: {checkpoint_path}")
		except Exception as e:
			self.log(f"  Warning: Failed to re-save checkpoint: {e}")

	def _load_from_database(
		self,
		idx: int,
		exp_config: 'ExperimentConfig',
	) -> Optional[tuple[ClusterGenome, Optional[list[ClusterGenome]], Optional[float], float]]:
		"""
		Query database for completed phase results when checkpoint is missing.

		Returns tuple of (genome, population, threshold, fitness) or None if not found.
		"""
		if not self.dashboard_client or not self._flow_id:
			return None

		try:
			# Get experiments for this flow
			flow = self.dashboard_client.get_flow(self._flow_id)
			if not flow:
				return None

			# Find completed phases for this flow's experiments
			# We need to match by phase type and sequence
			experiments = self.dashboard_client.list_experiments(flow_id=self._flow_id)
			if not experiments:
				return None

			# Look for a completed phase matching this experiment's type
			phase_type = "ga" if exp_config.experiment_type == ExperimentType.GA else "ts"
			optimize_what = "neurons" if exp_config.optimize_neurons else ("bits" if exp_config.optimize_bits else "connections")
			expected_phase_type = f"{phase_type}_{optimize_what}"

			for exp in experiments:
				phases = self.dashboard_client.get_phases(exp['id'])
				for phase in phases:
					if phase.get('status') == 'completed' and phase.get('phase_type') == expected_phase_type:
						best_ce = phase.get('best_ce')
						best_acc = phase.get('best_accuracy')

						if best_ce is not None:
							self.log(f"Found completed phase in database: {phase.get('name')} CE={best_ce:.4f}")

							# We have the fitness, but we need the genome too
							# Try to find a checkpoint registered in the database
							checkpoints = self.dashboard_client.list_checkpoints(experiment_id=exp['id'])
							for ckpt in checkpoints:
								if ckpt.get('file_path'):
									try:
										genome, population, threshold = self._load_seed_checkpoint(ckpt['file_path'])
										if genome:
											return (genome, population, threshold, best_ce)
									except Exception:
										pass

							# If no checkpoint with genome found, we can't proceed
							self.log(f"Warning: Found completed phase but no checkpoint with genome data")
							return None

			return None

		except Exception as e:
			self.log(f"Warning: Failed to query database for experiment {idx}: {e}")
			return None

	def _create_tiered_genome(self) -> ClusterGenome:
		"""Create a genome with tiered configuration."""
		if not self.config.tier_config:
			return ClusterGenome.create_uniform(
				num_clusters=self.evaluator.vocab_size,
				bits=8,
				neurons=5,
			)

		cluster_bits = []
		neurons_per_cluster = []
		cluster_idx = 0

		for tier_spec in self.config.tier_config:
			# tier_spec can be (count, neurons, bits) or (count, neurons, bits, optimize)
			num_clusters, neurons, bits = tier_spec[0], tier_spec[1], tier_spec[2]
			if num_clusters is None:
				count = self.evaluator.vocab_size - cluster_idx
			else:
				count = min(num_clusters, self.evaluator.vocab_size - cluster_idx)

			cluster_bits.extend([bits] * count)
			neurons_per_cluster.extend([neurons] * count)
			cluster_idx += count

			if cluster_idx >= self.evaluator.vocab_size:
				break

		# Pad if needed
		while len(cluster_bits) < self.evaluator.vocab_size:
			cluster_bits.append(8)
			neurons_per_cluster.append(5)

		# Expand per-cluster bits to per-neuron
		cluster_bits = cluster_bits[:self.evaluator.vocab_size]
		neurons_per_cluster = neurons_per_cluster[:self.evaluator.vocab_size]
		bits_per_neuron = []
		for b, n in zip(cluster_bits, neurons_per_cluster):
			bits_per_neuron.extend([b] * n)

		genome = ClusterGenome(
			bits_per_neuron=bits_per_neuron,
			neurons_per_cluster=neurons_per_cluster,
		)

		# Initialize connections (ids_connectivity_prior: the IDS evaluator's prior; None = uniform)
		if not genome.has_connections():
			genome.initialize_connections(self.evaluator.total_input_bits,
			                              prior=getattr(self.evaluator, "connectivity_prior", None))

		return genome


def read_experiment_checkpoint(checkpoint_path: Path, fallback_name: str) -> ExperimentResult:
	"""One experiment checkpoint file (`exp_NN/*.json.gz`) -> ExperimentResult. Shared by the
	flow's own resume and the IDS-86 graft's read-only source-flow load."""
	with gzip.open(checkpoint_path, 'rt', encoding='utf-8') as f:
		data = json.load(f)

	pr = data.get('phase_result', {})
	metadata = data.get('_metadata', {})

	# Load population metrics (saved as list of Metrics dicts or legacy tuples)
	from wnn.ram.metrics import IDSMetrics as _Metrics
	pop_metrics_raw = data.get('population_metrics')
	pop_metrics = None
	if pop_metrics_raw is not None:
		pop_metrics = []
		for m in pop_metrics_raw:
			if isinstance(m, dict):
				pop_metrics.append(_Metrics.from_dict(m))
			elif isinstance(m, (list, tuple)):
				pop_metrics.append(_Metrics(ce=m[0], acc=m[1],
					f1=m[2] if len(m) > 2 else None,
					fpr=m[3] if len(m) > 3 else None))

	return ExperimentResult(
		experiment_name=pr.get('phase_name', fallback_name),
		strategy_type=pr.get('strategy_type', 'unknown'),
		initial_fitness=pr.get('initial_fitness'),
		final_fitness=pr.get('final_fitness', 0.0),
		final_accuracy=pr.get('final_accuracy'),
		improvement_percent=metadata.get('improvement_percent', 0.0),
		iterations_run=pr.get('iterations_run', 0),
		best_genome=ClusterGenome.deserialize(pr['best_genome']),
		final_population=[ClusterGenome.deserialize(g) for g in pr.get('final_population', [])] if pr.get('final_population') else None,
		final_threshold=pr.get('final_threshold'),
		elapsed_seconds=metadata.get('elapsed_seconds', 0.0),
		checkpoint_path=str(checkpoint_path),
		population_metrics=pop_metrics,
	)
