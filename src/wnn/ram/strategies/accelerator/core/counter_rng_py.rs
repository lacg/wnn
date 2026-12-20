//! The ONE PyO3 bridge to `counter_rng` (CTRL-171, 20/12/2026), registered by BOTH wheels — the
//! `cancel` pattern: the pyfunctions live once in ram_core and each cdylib adds them to its module
//! (`m.add_function(wrap_pyfunction!(ram_core::counter_rng_py::counter_rng_draw_u64, m)?)`).
//!
//! Before CTRL-171 the worker (`pyapi/counter_rng_api.rs`, WNN-1) and the controller (`lib.rs`) each
//! carried a copy of these three wrappers. Same names, same signatures, same ram_core calls, so the
//! Python surface of both wheels is unchanged.
//!
//! Consumers: the shared GA template (OptimizationTemplate, IDS AND controller) derives every
//! generation's seeds from `counter_rng_draw_u64(run_seed, generation, stage, stream, 0, 0)`, so a resumed
//! generation replays its draws exactly with no RNG state in the checkpoint; the Python mirror
//! (wnn/ram/counter_rng.py) is proven identical draw for draw against them. NOT a per-cell Python draw
//! API — operators belong in Rust.

use pyo3::prelude::*;

#[pyfunction]
pub fn counter_rng_draw_u64(seed: u64, generation: u64, genome: u64, layer: u64, index: u64, sub: u64) -> u64
{
	crate::counter_rng::draw_u64(seed, generation, genome, layer, index, sub)
}

#[pyfunction]
pub fn counter_rng_uniform(seed: u64, generation: u64, genome: u64, layer: u64, index: u64, sub: u64) -> f64
{
	crate::counter_rng::uniform(seed, generation, genome, layer, index, sub)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn counter_rng_below(n: u64, seed: u64, generation: u64, genome: u64, layer: u64, index: u64, sub: u64) -> u64
{
	crate::counter_rng::below(n, seed, generation, genome, layer, index, sub)
}
