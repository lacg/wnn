//! WNN-11 (ABI 87): the controller GA operators of feature specialisation, over ONE bank's output
//! suffixes (the forced state prefix never enters: it is rebuilt canonically by the genome).
//!
//! The layout is the RF one (`arch_project_receptive_fields`): a flat suffix list plus `offsets`
//! (len = neurons + 1), so every neuron may have its own width. `neuron_base` is the bank's first
//! output neuron: draws sit at counter coordinates (seed, generation, genome, layer, base + n),
//! so a neuron's draws never depend on the other banks or on visiting order, and `changed` comes
//! back in GLOBAL output-neuron indices (the cells the caller must drop).
//!
//! Index bases are disjoint from every other arch operator: 0x5000 for the projection (init and
//! repair; RF is 0x4000), 0x6000 for the quanta-aware mutation. When the flag is off none of this
//! is called, so the standalone RF projection and the index drift stay bit-identical.

use crate::fsn_bank::FsnBank;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ram_core::feature_specialisation::{AllowedUnits, CounterDraw, MutationKind, ProjectedGenome, QuantaMutation, QuantaProjection};

const FSN_PROJECT_INDEX: u64 = 0x5000;
const FSN_MUTATE_INDEX: u64 = 0x6000;

/// The counter-RNG coordinates of one call (one genome, one layer, one generation).
#[derive(Clone, Copy)]
struct FsnCoords
{
	seed: u64,
	generation: u64,
	genome: u64,
	layer: u64,
}

impl FsnCoords
{
	fn draw(self, index_base: u64, neuron_base: usize) -> CounterDraw
	{
		CounterDraw::new(self.seed, self.generation, self.genome, self.layer, index_base + neuron_base as u64)
	}
}

/// The bank's allowed units: RF off (None) = every unit home; RF on = the family + a cross budget.
fn allowed(bank: &FsnBank, home_units: Option<Vec<usize>>, cross_budget_bits: usize) -> PyResult<AllowedUnits>
{
	let units = bank.fs().map().num_units();
	match home_units
	{
		None => Ok(AllowedUnits::all(units)),
		Some(home) => AllowedUnits::family(units, &home, cross_budget_bits).map_err(PyValueError::new_err),
	}
}

/// offsets (len n + 1, ascending, last = len) -> per-neuron widths.
fn widths_of(offsets: &[usize], total: usize) -> PyResult<Vec<usize>>
{
	if offsets.first() != Some(&0) || offsets.last() != Some(&total) || offsets.windows(2).any(|w| w[1] < w[0])
	{
		return Err(PyValueError::new_err(format!("fsn: offsets must ascend from 0 to {total}")));
	}
	Ok(offsets.windows(2).map(|w| w[1] - w[0]).collect())
}

/// (flat suffixes, offsets, changed neurons in global indices).
fn to_py(g: ProjectedGenome, neuron_base: usize) -> (Vec<i64>, Vec<usize>, Vec<u32>)
{
	let mut offsets = Vec::with_capacity(g.widths.len() + 1);
	offsets.push(0);
	g.widths.iter().for_each(|&w| offsets.push(offsets.last().copied().unwrap_or(0) + w));
	(g.connections, offsets, g.changed.iter().map(|&n| (n + neuron_base) as u32).collect())
}

/// THE FSN repair (init: empty neurons become fresh ones; every operator: quanta, groups, cap,
/// floor, RF family and cross budget in ONE pass). Idempotent: a satisfied neuron draws nothing.
#[pyfunction]
#[pyo3(signature = (bank, sampled, offsets, neuron_base, home_units, cross_budget_bits, seed, generation, genome, layer))]
#[allow(clippy::too_many_arguments)]
pub fn arch_fsn_project(
	bank: PyRef<'_, FsnBank>,
	sampled: Vec<i64>,
	offsets: Vec<usize>,
	neuron_base: usize,
	home_units: Option<Vec<usize>>,
	cross_budget_bits: usize,
	seed: u64,
	generation: u64,
	genome: u64,
	layer: u64,
) -> PyResult<(Vec<i64>, Vec<usize>, Vec<u32>)>
{
	let widths = widths_of(&offsets, sampled.len())?;
	let allowed = allowed(&bank, home_units, cross_budget_bits)?;
	let mut draw = FsnCoords { seed, generation, genome, layer }.draw(FSN_PROJECT_INDEX, neuron_base);
	let g = QuantaProjection::new(bank.fs()).project(&widths, &sampled, &[allowed], &mut draw).map_err(PyValueError::new_err)?;
	Ok(to_py(g, neuron_base))
}

/// Quanta-aware mutation of one bank (`kind` "connections" | "bits"), NOT re-projected: the caller
/// ends the operator in `arch_fsn_project`, the single repair site.
#[pyfunction]
#[pyo3(signature = (bank, sampled, offsets, neuron_base, home_units, cross_budget_bits, kind, rate, seed, generation, genome, layer))]
#[allow(clippy::too_many_arguments)]
pub fn arch_fsn_mutate(
	bank: PyRef<'_, FsnBank>,
	sampled: Vec<i64>,
	offsets: Vec<usize>,
	neuron_base: usize,
	home_units: Option<Vec<usize>>,
	cross_budget_bits: usize,
	kind: &str,
	rate: f64,
	seed: u64,
	generation: u64,
	genome: u64,
	layer: u64,
) -> PyResult<(Vec<i64>, Vec<usize>, Vec<u32>)>
{
	let kind = match kind
	{
		"connections" => MutationKind::Connections,
		"bits" => MutationKind::Bits,
		_ => return Err(PyValueError::new_err(format!("fsn: mutation kind must be 'connections' or 'bits', got {kind:?}"))),
	};
	let widths = widths_of(&offsets, sampled.len())?;
	let allowed = allowed(&bank, home_units, cross_budget_bits)?;
	let mut draw = FsnCoords { seed, generation, genome, layer }.draw(FSN_MUTATE_INDEX, neuron_base);
	let g = QuantaMutation::new(bank.fs()).mutate(&widths, &sampled, &[allowed], kind, rate, &mut draw).map_err(PyValueError::new_err)?;
	Ok(to_py(g, neuron_base))
}

/// Per-genome FSN telemetry of one bank: (realised specialist share, per-neuron log2 reachable
/// addresses = sum_u log2(c_u + 1), design section 7).
#[pyfunction]
pub fn arch_fsn_stats(bank: PyRef<'_, FsnBank>, sampled: Vec<i64>, offsets: Vec<usize>) -> PyResult<(f64, Vec<f64>)>
{
	let widths = widths_of(&offsets, sampled.len())?;
	let fs = bank.fs();
	let share = fs.realised_specialist_share(&widths, &sampled).map_err(PyValueError::new_err)?;
	let reach = fs.reachable_bits(&widths, &sampled).map_err(PyValueError::new_err)?;
	Ok((share, reach))
}
