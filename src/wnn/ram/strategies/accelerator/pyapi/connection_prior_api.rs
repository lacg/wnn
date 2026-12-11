//! ram_core::connection_prior bridge (flow param `ids_connectivity_prior`, ABI 35).
//!
//! Rust draws every fresh input bit of a GA child / TS neighbour from the prior
//! inside mutate_genome and the crossover refills; the Python side builds the GRID
//! genomes, the GA initial population + immigrants and runs the Python mutate
//! fallbacks, so it draws through THIS object — one sampler, never a Python copy.

use pyo3::prelude::*;
use rand::SeedableRng;
use ram_core::connection_prior::{ConnectionPrior, InputDraw};
use std::sync::Arc;

/// Python `ram_accelerator.ConnectionPrior(weights)`: one per flow, built once
/// from the per-bit weights and passed by reference to every search call.
#[pyclass(name = "ConnectionPrior", frozen)]
pub(crate) struct PyConnectionPrior
{
	inner: Arc<ConnectionPrior>,
}

#[pymethods]
impl PyConnectionPrior
{
	#[new]
	fn new(weights: Vec<f64>) -> PyResult<Self>
	{
		let inner = ConnectionPrior::new(weights).map_err(pyo3::exceptions::PyValueError::new_err)?;
		Ok(PyConnectionPrior { inner: Arc::new(inner) })
	}

	#[getter]
	fn total_input_bits(&self) -> usize
	{
		self.inner.total_input_bits()
	}

	fn weights(&self) -> Vec<f64>
	{
		self.inner.weights().to_vec()
	}

	/// A genome's connections, neuron by neuron (distinct bits per neuron).
	fn generate(&self, bits_per_neuron: Vec<usize>, seed: u64) -> Vec<i64>
	{
		let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
		self.draw().connections(&bits_per_neuron, &mut rng)
	}

	/// One more bit for a neuron that already holds `neuron` (never one of them
	/// while a positive-weight bit is left).
	fn draw_one(&self, neuron: Vec<i64>, seed: u64) -> i64
	{
		let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
		self.draw().one(&neuron, &mut rng)
	}
}

impl PyConnectionPrior
{
	fn draw(&self) -> InputDraw<'_>
	{
		InputDraw { total_input_bits: self.inner.total_input_bits(), prior: Some(&self.inner) }
	}
}

/// The flow's prior from a search call's kwarg (None = uniform). Refuses a table
/// whose width differs from the cache's encoded input.
pub(crate) fn connection_prior_arg(
	prior: Option<PyRef<'_, PyConnectionPrior>>,
	total_input_bits: usize,
) -> PyResult<Option<Arc<ConnectionPrior>>>
{
	let Some(p) = prior else { return Ok(None) };
	if p.inner.total_input_bits() != total_input_bits
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"connection prior: {} weights, the cache encodes {total_input_bits} bits",
			p.inner.total_input_bits()
		)));
	}
	Ok(Some(p.inner.clone()))
}
