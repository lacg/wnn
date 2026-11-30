//! ram_core::neuron_budget bridge (flow param `max_neurons_total`, ABI 21).
//!
//! Rust enforces the whole-genome budget on every GA child / TS neighbour inside
//! mutate_genome; the Python side builds the GRID genomes and IMMIGRANTS itself,
//! so it calls this same function for their per-cluster counts (one rule, one
//! implementation — never a Python copy).

use pyo3::prelude::*;

#[pyfunction]
pub(crate) fn neuron_budget_counts(neurons: Vec<usize>, total: usize, min_neurons: usize) -> Vec<usize>
{
	ram_core::neuron_budget::budget_counts(&neurons, total, min_neurons)
}

/// Fit a whole genome (bits per neuron, neurons per cluster, connections) to the
/// budget, truncating each cluster from its end — for genomes Python already
/// holds (grid leaderboard seeds, GA initial population, TS start genome).
#[pyfunction]
pub(crate) fn neuron_budget_fit_genome(
	bits: Vec<usize>,
	neurons: Vec<usize>,
	connections: Vec<i64>,
	total: usize,
	min_neurons: usize,
) -> (Vec<usize>, Vec<usize>, Vec<i64>)
{
	ram_core::neuron_budget::fit_genome(&bits, &neurons, &connections, total, min_neurons)
}

/// Flow param `max_neurons_per_cluster`, validated at the PyO3 boundary: one cap
/// per cluster, none below `min_neurons`. A bad list is refused, never clamped.
pub(crate) fn per_cluster_caps_arg(caps: Option<Vec<usize>>, num_clusters: usize, min_neurons: usize) -> PyResult<Option<Vec<usize>>>
{
	let Some(caps) = caps
	else
	{
		return Ok(None);
	};
	if caps.len() != num_clusters
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"max_neurons_per_cluster: {} caps for {} clusters",
			caps.len(),
			num_clusters
		)));
	}
	if let Some(&low) = caps.iter().find(|&&cap| cap < min_neurons.max(1))
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"max_neurons_per_cluster: cap {} < min_neurons {}",
			low,
			min_neurons.max(1)
		)));
	}
	Ok(Some(caps))
}

/// `neuron_budget_fit_genome` under per-cluster caps (flow param
/// `max_neurons_per_cluster`) plus the optional total budget: each cluster is cut
/// to its own cap, then the capped genome is fitted to `total` — the rule every
/// GA child / TS neighbour gets in mutate_genome, for genomes Python already
/// holds (grid leaderboard seeds, GA initial population).
#[pyfunction]
#[pyo3(signature = (bits, neurons, connections, caps, total, min_neurons))]
pub(crate) fn neuron_cap_fit_genome(
	bits: Vec<usize>,
	neurons: Vec<usize>,
	connections: Vec<i64>,
	caps: Vec<usize>,
	total: Option<usize>,
	min_neurons: usize,
) -> PyResult<(Vec<usize>, Vec<usize>, Vec<i64>)>
{
	let caps = per_cluster_caps_arg(Some(caps), neurons.len(), min_neurons)?;
	Ok(ram_core::neuron_budget::fit_genome_capped(&bits, &neurons, &connections, caps.as_deref(), total, min_neurons))
}
