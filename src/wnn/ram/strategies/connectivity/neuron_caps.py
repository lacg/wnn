"""Per-cluster neuron caps (flow param max_neurons_per_cluster, 29/11/2026).

`max_neurons` is ONE cap shared by every cluster; `max_neurons_per_cluster`
gives cluster c its own cap (one int per cluster, cluster 0 first). `min_neurons`
stays global. The config VALIDATES — a bad list raises, nothing is clamped:

  * exactly one cap per cluster, each a whole number;
  * min_neurons <= cap <= max_neurons for every cluster;
  * max(caps) == max_neurons — `max_neurons` stays the true global bound that
    the grid levels, memory estimates and band checks already read.

Grid: the levels stay the worker's uniform `neurons_grid` (derived from
min/max_neurons); `level_shape` reads each level as a FRACTION of max_neurons and
gives cluster c that fraction of its own cap. Equal caps reproduce the uniform
grid exactly; the top level is the caps themselves, the bottom min_neurons.

The GA/TS rule (each cluster cut to its cap, then the optional max_neurons_total
shrink) lives in Rust (ram_core neuron_budget.rs); `fit_genome` applies that SAME
function to genomes Python already holds. None = the global cap (original).
"""
from __future__ import annotations

from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
	from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome

PARAM = "max_neurons_per_cluster"


def parse_caps(raw: object) -> Optional[list[int]]:
	"""The flow param as a list of positive ints, or None when absent. Refuses
	anything else (a scalar, a string, 250.5, True) instead of coercing it."""
	if raw is None:
		return None
	if not isinstance(raw, (list, tuple)) or not raw:
		raise ValueError(f"{PARAM}={raw!r}: expected a non-empty list with one integer cap per cluster")
	for cap in raw:
		if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
			raise ValueError(f"{PARAM}={list(raw)!r}: cap {cap!r} is not a positive integer")
	return list(raw)


def validate_caps(caps: Optional[list[int]], num_clusters: int, min_neurons: int, max_neurons: int) -> None:
	"""One cap per cluster, inside [min_neurons, max_neurons], the largest equal
	to max_neurons. Raises ValueError naming the flow-visible params."""
	if caps is None:
		return
	if len(caps) != num_clusters:
		raise ValueError(f"{PARAM}={caps}: {len(caps)} caps for {num_clusters} clusters (need exactly one per cluster)")
	low = [cap for cap in caps if cap < max(min_neurons, 1)]
	if low:
		raise ValueError(f"{PARAM}={caps}: cap {low[0]} < min_neurons {max(min_neurons, 1)}")
	if max(caps) != max_neurons:
		raise ValueError(
			f"{PARAM}={caps}: the largest cap ({max(caps)}) must equal max_neurons ({max_neurons}) — "
			f"max_neurons is the global bound; set it to the largest per-cluster cap")


def cap_bounds(caps: Optional[list[int]], min_neurons: int) -> Optional[list[tuple[int, int]]]:
	"""Per-cluster (min, max) neuron bands for the Python genome builders."""
	if caps is None:
		return None
	return [(min_neurons, cap) for cap in caps]


def level_shape(level: int, caps: list[int], min_neurons: int) -> list[int]:
	"""Neurons per cluster for one grid level: cluster c gets level / max(caps)
	of its own cap (rounded half up), never below min_neurons. A cluster at the
	largest cap gets `level` itself, so equal caps give the uniform grid."""
	top = max(caps)
	return [max(min_neurons, min(cap, (2 * level * cap + top) // (2 * top))) for cap in caps]


def within_caps(neurons: list[int], caps: list[int]) -> bool:
	return all(n <= cap for n, cap in zip(neurons, caps))


def fit_genome(genome: 'ClusterGenome', caps: Optional[list[int]], total: Optional[int],
               min_neurons: int) -> 'ClusterGenome':
	"""The genome cut to the caps, then to the total budget (the SAME object
	when it already fits both). Rust does the cut — never a Python copy."""
	if caps is None:
		from wnn.ram.strategies.connectivity.neuron_budget import fit_genome as fit_total
		return fit_total(genome, total, min_neurons)
	neurons = genome.neurons_per_cluster
	if within_caps(neurons, caps) and (total is None or sum(neurons) <= total):
		return genome
	from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
	bits, fitted, conns = _rust_fit()(
		list(genome.bits_per_neuron), list(neurons), list(genome.connections or []),
		list(caps), None if total is None else int(total), int(min_neurons))
	return ClusterGenome(bits_per_neuron=list(bits), neurons_per_cluster=list(fitted),
	                     connections=list(conns) if genome.connections else None)


def _rust_fit():
	"""ram_accelerator.neuron_cap_fit_genome, or a loud refusal on a wheel that
	predates the per-cluster caps (it would silently ignore them)."""
	from wnn.accel import require_accel
	fit = getattr(require_accel(), "neuron_cap_fit_genome", None)
	if fit is None:
		raise RuntimeError(f"{PARAM} needs a ram_accelerator wheel with neuron_cap_fit_genome — rebuild the worker wheel")
	return fit


def rust_search_args(caps: Optional[list[int]]) -> dict:
	"""The Rust search_offspring / search_neighbors kwargs: empty when the caps
	are unset, so the call is the pre-caps call (bit-identical, any wheel)."""
	if caps is None:
		return {}
	_rust_fit()
	return {PARAM: list(caps)}
