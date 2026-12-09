//! WNN-11 (ABI 87): one output BANK's feature specialisation, built once per run from host data.
//!
//! A thin, immutable PyO3 handle around ram_core's `FeatureSpecialisation`. The controller has one
//! per bank (T, p, q, r): the quanta and level rules are per (bank, unit) (flight-dynamics review
//! section 5.4), so the caller builds one map per bank. Every domain table (unit bits in threshold
//! order, quanta, weights, level masks, sign-mirror centres, co-occur groups, the correlation
//! table) arrives as plain data from `wnn/control/feature_quanta.py`; nothing here names a feature.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ram_core::feature_specialisation::{CorrelationTable, FeatureMap, FeatureSpecialisation, LevelSpread, SpecialisationSpec, SpillPolicy};

#[pyclass(frozen, module = "ram_controller")]
pub struct FsnBank
{
	fs: FeatureSpecialisation,
}

impl FsnBank
{
	pub(crate) fn fs(&self) -> &FeatureSpecialisation
	{
		&self.fs
	}
}

/// The spec's level-spread name ("stratified" | "random").
fn level_spread(name: &str) -> PyResult<LevelSpread>
{
	match name
	{
		"stratified" => Ok(LevelSpread::Stratified),
		"random" => Ok(LevelSpread::Random),
		_ => Err(PyValueError::new_err(format!("fsn: level_spread must be 'stratified' or 'random', got {name:?}"))),
	}
}

/// The spec's spill-policy name ("spill" | "deepen_first"; ram_core `SpillPolicy`).
fn spill_policy(name: &str) -> PyResult<SpillPolicy>
{
	match name
	{
		"spill" => Ok(SpillPolicy::Spill),
		"deepen_first" => Ok(SpillPolicy::DeepenFirst),
		_ => Err(PyValueError::new_err(format!("fsn: spill_policy must be 'spill' or 'deepen_first', got {name:?}"))),
	}
}

#[pymethods]
impl FsnBank
{
	/// `unit_bits[u]`: unit u's encoded bits in THRESHOLD order, each in [0, `input_bits`) (the
	/// encoded input width; out-of-range bits raise ValueError); `corr`: a flat U x U table.
	#[new]
	#[pyo3(signature = (unit_bits, input_bits, quantum, weight, corr, min_bits, max_bits, specialist_fraction, corr_floor, level_spread_name, spill_policy_name, level_masks, mirror_centres, co_groups))]
	#[allow(clippy::too_many_arguments)]
	fn new(
		unit_bits: Vec<Vec<i64>>,
		input_bits: usize,
		quantum: Vec<u8>,
		weight: Option<Vec<f32>>,
		corr: Vec<f32>,
		min_bits: u16,
		max_bits: u16,
		specialist_fraction: f32,
		corr_floor: f32,
		level_spread_name: &str,
		spill_policy_name: &str,
		level_masks: Vec<Option<Vec<usize>>>,
		mirror_centres: Vec<Option<usize>>,
		co_groups: Vec<Vec<usize>>,
	) -> PyResult<Self>
	{
		let units = unit_bits.len();
		let map = FeatureMap::new(unit_bits, quantum, weight, input_bits)
			.and_then(|m| m.with_level_masks(level_masks))
			.and_then(|m| m.with_mirror_centres(mirror_centres))
			.and_then(|m| m.with_co_groups(co_groups))
			.map_err(PyValueError::new_err)?;
		let corr = CorrelationTable::new(units, corr).map_err(PyValueError::new_err)?;
		let spec = SpecialisationSpec {
			min_bits,
			max_bits,
			specialist_fraction,
			corr_floor,
			level_spread: level_spread(level_spread_name)?,
			spill_policy: spill_policy(spill_policy_name)?,
		};
		Ok(Self { fs: FeatureSpecialisation::new(map, corr, spec).map_err(PyValueError::new_err)? })
	}

	#[getter]
	fn min_bits(&self) -> usize
	{
		self.fs.min_bits()
	}

	#[getter]
	fn max_bits(&self) -> usize
	{
		self.fs.max_bits()
	}

	/// The specialist fallback ("spill" | "deepen_first").
	#[getter]
	fn spill_policy(&self) -> &'static str
	{
		match self.fs.spec().spill_policy
		{
			SpillPolicy::Spill => "spill",
			SpillPolicy::DeepenFirst => "deepen_first",
		}
	}

	#[getter]
	fn num_units(&self) -> usize
	{
		self.fs.map().num_units()
	}

	/// The unit of an encoded bit (None: in no unit, never drawn).
	fn unit_of(&self, bit: i64) -> Option<usize>
	{
		self.fs.map().unit_of(bit)
	}
}
