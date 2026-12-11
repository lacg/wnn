"""
ArchitectureConfig — bounds + dimensions config for architecture search

Split out of architecture_strategies.py (D3, 11/06/2026); that module
re-exports everything, so existing imports keep working.
"""

from __future__ import annotations

import json
import random
import threading
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Optional, TYPE_CHECKING


if TYPE_CHECKING:
	from wnn.ram.strategies.connectivity.adaptive_cluster import (
		ClusterGenome,
		AdaptiveClusterConfig,
	)

@dataclass
class ArchitectureConfig:
	"""
	Configuration for architecture optimization.

	Controls both the search space bounds and what gets optimized.
	The optimizer is phase-agnostic - callers control what to optimize
	by setting the optimize_* flags.

	Example usage:
		# Phase 1: Optimize neurons only (bits FIXED: new neurons/immigrants
		# inherit the live population's mode bits, clamped to [min_bits, max_bits];
		# default_bits only documents the phase and must sit inside that band)
		config = ArchitectureConfig(
			num_clusters=50257,
			optimize_bits=False,
			optimize_neurons=True,
			default_bits=8,
		)

		# Phase 2: Optimize bits only (pass seed genome from Phase 1)
		config = ArchitectureConfig(
			num_clusters=50257,
			optimize_bits=True,
			optimize_neurons=False,
		)

		# Phase 3: Optimize connections only (pass seed genome from Phase 2)
		config = ArchitectureConfig(
			num_clusters=50257,
			optimize_bits=False,
			optimize_neurons=False,
			optimize_connections=True,
		)
	"""
	num_clusters: int
	min_bits: int = 4
	max_bits: int = 24
	min_neurons: int = 3
	max_neurons: int = 30
	# Explicit control over what gets optimized (no magic phase numbers)
	optimize_bits: bool = True
	optimize_neurons: bool = True
	optimize_connections: bool = False
	# The phase's FIXED value for a dimension it does not optimize. Validated
	# against the band in __post_init__ (never clamped). NOT consulted by the
	# random-genome/immigrant builders any more (IDS-17, 16/09/2026): those
	# inherit the dimension from the live population via mode_or_midpoint —
	# construction sites derive these the same way (experiment.py), so they
	# document the phase rather than drive it.
	default_bits: int = 8
	default_neurons: int = 5
	# Grid the bits phase samples immigrants from (∩ [min_bits, max_bits]);
	# None/empty = uniform over the band.
	bits_grid: Optional[list[int]] = None
	# Token frequencies for frequency-scaled initialization
	token_frequencies: Optional[list[int]] = None
	# Total input bits for connection initialization/mutation
	total_input_bits: Optional[int] = None
	# Per-tier optimization: list of cluster indices that can be mutated (None = all clusters mutable)
	mutable_clusters: Optional[list[int]] = None
	# Cluster-level crossover ratio: 0.0 = all phase-specific, 1.0 = all cluster-level
	cluster_crossover_ratio: float = 0.0
	# Pool-and-shuffle crossover ratio: 0.0 = all uniform (2→2), 1.0 = all pool-and-shuffle (2→1)
	pool_shuffle_ratio: float = 0.0
	# Assortative mating ratio: 0.0 = random p2, 1.0 = always pick most similar p2 (NEAT-style)
	assortative_mating_ratio: float = 0.85
	# IDS-26 P1 (flow param ga_dedupe_neurons): neuron crossover keeps each
	# cluster's neurons distinct by (bits, connections); shortfall = fresh random
	# neurons at the parents' mode bits. Rust offspring path (IDS) only.
	dedupe_neurons: bool = False
	# With dedupe_neurons (flow param ga_dedupe_fill): True = top a deduped cluster
	# back up to its count with fresh neurons; False = keep only its distinct
	# neurons — the child may SHRINK — refilling only up to max(min_neurons, 1).
	dedupe_fill: bool = True
	# Flow param ga_crossover_bits (19/10/2026): width rule for every crossover
	# child — "inherit" (each neuron keeps its parent's width; mixed parents give
	# mixed clusters), "blend_neuron" (per position, width ~ U[min, max] of the two
	# parents' widths there) or "blend_cluster" (one width per cluster ~ U[min, max]
	# of both parents' cluster widths). Rust offspring path (IDS) only.
	crossover_bits: str = "inherit"
	# Flow param max_neurons_total (19/10/2026): cap on the genome's SUM of neurons
	# (max_neurons caps each cluster). Over budget = every cluster shrinks in
	# proportion (Rust neuron_budget.rs). None = per-cluster cap only (original).
	max_neurons_total: int | None = None
	# Flow param max_neurons_per_cluster (29/11/2026): cluster c's own neuron cap,
	# used instead of max_neurons (neuron_caps.py). The Rust GA/TS operators read
	# this list; the Python builders read the same caps as neuron_bounds_per_cluster.
	# None = the global cap (original).
	max_neurons_per_cluster: Optional[list[int]] = None
	# IDS-26 (flow param ga_joint_mutation): the GA runs PhaseType.JOINT —
	# NEURONS crossover + neurons → bits → connections mutation on every child.
	# Chosen ONLY by this flag; _derive_phase_type's mapping is untouched.
	joint_mutation: bool = False
	# Per-cluster (min, max) bounds — MCST support tiering (None = global bounds)
	neuron_bounds_per_cluster: Optional[list[tuple[int, int]]] = None
	bits_bounds_per_cluster: Optional[list[tuple[int, int]]] = None
	# ids_receptive_fields="family" (worker ABI 27): every genome this strategy
	# builds or edits in Python is projected onto per-neuron feature families
	# (Rust does the GA children / TS neighbours / genesis). None = off: no
	# projection, no RNG draw. A ReceptiveFields (connectivity/receptive_fields.py).
	receptive_fields: Any = None
	# ids_connectivity_prior (worker ABI 35, IDS-97): every fresh input bit this
	# strategy draws in Python follows these per-bit weights (Rust does the GA
	# children / TS neighbours). None = uniform, the original draws. A
	# ConnectivityPrior (connectivity/connectivity_prior.py).
	connectivity_prior: Any = None

	def __post_init__(self) -> None:
		"""VALIDATE the fixed defaults against their bands — never clamp. An
		out-of-band default_bits (the dataclass literal 8 under min_bits=34)
		is exactly how the B34 recipe bred 34/8 hybrids (IDS-17); a construction
		site must DERIVE the defaults from the phase (the seed population's mode
		or the band midpoint — see experiment.py) rather than rely on a repair."""
		_require_in_band("default_bits", self.default_bits, "min_bits", self.min_bits, "max_bits", self.max_bits)
		_require_in_band("default_neurons", self.default_neurons,
		                 "min_neurons", self.min_neurons, "max_neurons", self.max_neurons)


def _require_in_band(name: str, value: int, lo_name: str, lo: int, hi_name: str, hi: int) -> None:
	"""Raise ValueError naming the flow-visible params when value ∉ [lo, hi]."""
	if lo > hi:
		raise ValueError(f"ArchitectureConfig: {lo_name}={lo} > {hi_name}={hi} (empty band)")
	if not (lo <= value <= hi):
		raise ValueError(
			f"ArchitectureConfig: {name}={value} is outside [{lo_name}={lo}, {hi_name}={hi}] — "
			f"derive it from the phase (seed population mode or band midpoint), do not clamp")
