//! ABI 87 (WNN-11 P1b): the PyO3 surface of the feature-dependence tables.
//!
//!   sample_student_records    — the trained student's (features, label) at every decision step of
//!                               the training rollout (student_records.rs), as numpy arrays;
//!   feature_dependence_tables — ram_core DependenceTables (NMI, per-bank synergy, relevance,
//!                               |Spearman|) over any recorded rows; domain-blind.

use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use ram_core::feature_specialisation::{DependenceSpec, DependenceTables, TraceRecords};

use crate::calib_sampler::student_flies;
use crate::controller::WnnController;
use crate::dagger_train::{validate_train_regime, RewardGatedConfigPacked};
use crate::student_records::sample_student_records_rs;

fn value_err(e: String) -> PyErr
{
	pyo3::exceptions::PyValueError::new_err(e)
}

/// (features [rows, n_feats] f32, labels [rows, 4] f32, episode [rows] u32). `controller` is the
/// TRAINED student (read only); `cfg` the reference config (the student flies, no exploration).
#[pyfunction]
#[pyo3(signature = (controller, cfg, num_episodes, seed))]
pub fn sample_student_records<'py>(
	py: Python<'py>,
	mut controller: PyRefMut<'_, WnnController>,
	cfg: RewardGatedConfigPacked,
	num_episodes: usize,
	seed: u64,
) -> PyResult<Bound<'py, pyo3::types::PyTuple>>
{
	validate_train_regime(&controller, &student_flies(&cfg)).map_err(|e| value_err(format!("sample_student_records: {e}")))?;
	if cfg.steps_per_episode == 0 || num_episodes == 0
	{
		return Err(value_err("sample_student_records: steps_per_episode and num_episodes must be > 0".into()));
	}
	let r = sample_student_records_rs(&mut controller, &cfg, num_episodes, seed);
	let rows = r.episode.len();
	let feats = r.features.into_pyarray(py).reshape([rows, r.n_feats])?;
	let labels = r.labels.into_pyarray(py).reshape([rows, 4])?;
	pyo3::types::PyTuple::new(py, [feats.into_any(), labels.into_any(), r.episode.into_pyarray(py).into_any()])
}

/// Dependence tables of recorded rows: `values` [rows, n_feats], `labels` [rows, n_banks],
/// `cuts[f]` = feature f's thermometer cuts, `units[u]` = the features merged into unit u.
/// Returns {name: ndarray}: nmi / spearman [u, u]; synergy / joint_mi [banks, u, u]; label_mi
/// [banks, u]; unit_entropy [u]; label_entropy [banks] (bits).
#[pyfunction]
#[pyo3(signature = (values, labels, cuts, units, label_bins))]
pub fn feature_dependence_tables<'py>(
	py: Python<'py>,
	values: PyReadonlyArray2<'py, f32>,
	labels: PyReadonlyArray2<'py, f32>,
	cuts: Vec<Vec<f32>>,
	units: Vec<Vec<usize>>,
	label_bins: usize,
) -> PyResult<Bound<'py, PyDict>>
{
	let records = trace_records(&values, &labels)?;
	let spec = DependenceSpec { cuts, units, label_bins };
	let t = py.allow_threads(|| DependenceTables::measure(&records, &spec)).map_err(value_err)?;
	tables_dict(py, t)
}

fn trace_records(values: &PyReadonlyArray2<'_, f32>, labels: &PyReadonlyArray2<'_, f32>) -> PyResult<TraceRecords>
{
	let (v, l) = (values.as_array(), labels.as_array());
	if v.nrows() != l.nrows()
	{
		return Err(value_err(format!("feature_dependence_tables: {} value rows vs {} label rows", v.nrows(), l.nrows())));
	}
	Ok(TraceRecords {
		values: v.iter().copied().collect(),
		labels: l.iter().copied().collect(),
		n_rows: v.nrows(),
		n_feats: v.ncols(),
		n_banks: l.ncols(),
	})
}

fn tables_dict(py: Python<'_>, t: DependenceTables) -> PyResult<Bound<'_, PyDict>>
{
	let (u, k) = (t.n_units, t.n_banks);
	let d = PyDict::new(py);
	d.set_item("nmi", t.nmi.into_pyarray(py).reshape([u, u])?)?;
	d.set_item("spearman", t.spearman.into_pyarray(py).reshape([u, u])?)?;
	d.set_item("synergy", t.synergy.into_pyarray(py).reshape([k, u, u])?)?;
	d.set_item("joint_mi", t.joint_mi.into_pyarray(py).reshape([k, u, u])?)?;
	d.set_item("label_mi", t.label_mi.into_pyarray(py).reshape([k, u])?)?;
	d.set_item("unit_entropy", t.unit_entropy.into_pyarray(py))?;
	d.set_item("label_entropy", t.label_entropy.into_pyarray(py))?;
	Ok(d)
}
