//! CTRL-168 (ABI 108): the Python wire form of a DWC head — ONE tuple shared by
//! WnnController.set_dwc_head, WnnController.dwc_head_export and the dagger_train_mlp fit callback:
//!   ("dwc", bits, n, sizes, mean, var, clip, thresholds, wiring, tables, action_table)
//! with sizes list[int], mean / var / thresholds / action_table float32 sequences, wiring a list of
//! per-layer uint32 sequences (LUT-major, n wires each), tables a list of per-layer uint64 sequences
//! (one truth table per LUT). Python: wnn/control_bench/rivals/dwc/dwc_payload.py rust_tuple / from_rust.

use crate::dwc_head::{DwcHead, DwcParts};
use pyo3::prelude::*;

/// The tuple's tag (a dense MLP's fit-callback tuple starts with its hidden-width list instead).
pub(crate) const DWC_TAG: &str = "dwc";

type Wire = (String, usize, usize, Vec<usize>, Vec<f32>, Vec<f32>, f32, Vec<f32>, Vec<Vec<u32>>, Vec<Vec<u64>>, Vec<f32>);

/// True when `obj` is a DWC wire tuple (first element the string "dwc").
pub(crate) fn is_dwc_tuple(obj: &Bound<'_, PyAny>) -> bool
{
	obj.get_item(0).ok().and_then(|t| t.extract::<String>().ok()).is_some_and(|t| t == DWC_TAG)
}

/// The DWC parts of a wire tuple.
pub(crate) fn parts_from_tuple(obj: &Bound<'_, PyAny>) -> Result<DwcParts, String>
{
	let w: Wire = obj.extract().map_err(|e| {
		format!("dwc head: expected (\"dwc\", bits, n, sizes, mean, var, clip, thresholds, wiring, tables, action_table): {e}")
	})?;
	if w.0 != DWC_TAG
	{
		return Err(format!("dwc head: tuple tag {:?} != {DWC_TAG:?}", w.0));
	}
	Ok(DwcParts { bits: w.1, n: w.2, sizes: w.3, mean: w.4, var: w.5, clip: w.6, thresholds: w.7, wiring: w.8, tables: w.9, action_table: w.10 })
}

/// A DWC head on `out_dim` banks from a wire tuple (in_dim = the mean's length).
pub(crate) fn head_from_tuple(obj: &Bound<'_, PyAny>, out_dim: usize) -> Result<DwcHead, String>
{
	let p = parts_from_tuple(obj)?;
	DwcHead::new(p.mean.len(), out_dim, p)
}

/// The wire tuple of a head.
pub(crate) fn to_tuple<'py>(py: Python<'py>, h: &DwcHead) -> PyResult<Bound<'py, PyAny>>
{
	let p = h.parts();
	let w: Wire = (DWC_TAG.to_string(), p.bits, p.n, p.sizes, p.mean, p.var, p.clip, p.thresholds, p.wiring, p.tables, p.action_table);
	w.into_pyobject(py).map(|t| t.into_any())
}
