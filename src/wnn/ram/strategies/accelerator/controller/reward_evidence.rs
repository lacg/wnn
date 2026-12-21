//! CTRL-147 arm R2 (ABI 93, docs/ctrl147_r2_prereg.md): EVIDENCE-ACCUMULATING reward writes on the
//! controller — the controller adapter of `ram_core::learn::evidence_write_iteration`.
//!
//! The flights, the reward, the twins and the credit are arm R's, unchanged (`with_reward_env`:
//! StudentRewardEnv over the frozen controller, OutputCellStore for the commit). What changes is the
//! rule: the centred evidence x = Σ ±w·(fired − p) of every visited output cell is carried across
//! iterations in a `RewardEvidenceLedger` (one per run, held by the Python trainer); a cell commits
//! (QUAD one nudge, BINARY the overwrite) when |S| / √Q ≥ z_commit after ≥ min_iters visited
//! iterations, under the D8 cap ranked by |z|; its accumulator resets only when the commit changes it.
//! Arm R's entry point and its pins are untouched (wnn15_learn_pins.rs).

use crate::controller::WnnController;
use crate::dagger_train::RewardGatedConfigPacked;
use crate::output_cell_store::OutputCellStore;
use crate::reward_evidence_ledger::RewardEvidenceLedger;
use crate::reward_writes::{with_reward_env, RwParams, RwStats};
use pyo3::prelude::*;
use ram_core::learn::{evidence_write_iteration, EvidenceLedger, EvidenceParams, EvidenceStats};

/// Arm R2, one iteration on `c` (its output cells are written in place), carrying `ledger`.
pub(crate) fn evidence_write_iteration_core(c: &WnnController, cfg: &RewardGatedConfigPacked, p: &RwParams, e: &EvidenceParams, ledger: &mut EvidenceLedger) -> Result<(RwStats, EvidenceStats), String>
{
	with_reward_env(c, cfg, p, |env| evidence_write_iteration(env, &mut OutputCellStore { c }, &p.rule(), e, ledger))
}

/// ARM R2: one evidence-accumulating reward-write iteration on `controller`, carrying `ledger`.
/// Returns a dict: arm R's statistics plus the ledger's (ledger_cells, candidates, max_z) and, when
/// `diag`, the split-half diagnostic (split_tests, split_agree, split_agreement, split_heldout_z,
/// split_signal).
#[pyfunction]
#[pyo3(signature = (controller, cfg, ledger, iteration, seed, n_ics = 32, eps = 0.25, gamma = 0.99, w_scale = 4.0, w_max = 8, episode_steps = 5000, tilt_deg = None, threads = 2, write_cap = 0.01, z_commit = 3.0, min_iters = 100, diag_z = 2.0, diag = false))]
#[allow(clippy::too_many_arguments)]
pub fn reward_write_iteration_accumulate<'py>(
	py: Python<'py>,
	controller: PyRef<'py, WnnController>,
	cfg: RewardGatedConfigPacked,
	mut ledger: PyRefMut<'py, RewardEvidenceLedger>,
	iteration: u64,
	seed: u64,
	n_ics: usize,
	eps: f32,
	gamma: f64,
	w_scale: f64,
	w_max: u32,
	episode_steps: usize,
	tilt_deg: Option<f64>,
	threads: usize,
	write_cap: f64,
	z_commit: f64,
	min_iters: u32,
	diag_z: f64,
	diag: bool,
) -> PyResult<Bound<'py, pyo3::types::PyDict>>
{
	let tilt_rad = tilt_deg.unwrap_or(cfg.full_tilt_deg).to_radians();
	// κ is arm R's hysteresis: R2 does not read it (1 = the smallest valid value).
	let p = RwParams { iteration, seed, n_ics, eps, gamma, kappa: 1, w_scale, w_max, write_cap, steps: episode_steps, tilt_rad, threads };
	let e = EvidenceParams { z_commit, min_iters, diag_z, diag, ..EvidenceParams::DECLARED };
	let c: &WnnController = &controller;
	let l: &mut EvidenceLedger = &mut ledger.ledger;
	let (st, ev) = py.allow_threads(|| evidence_write_iteration_core(c, &cfg, &p, &e, l)).map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;
	evidence_dict(py, &st, &ev)
}

/// The statistics dict of one evidence iteration (arms R2 and CTRL-170 R3): arm R's statistics plus
/// the ledger's (ledger_cells, candidates, max_z) and, when computed, the split-half diagnostic.
pub(crate) fn evidence_dict<'py>(py: Python<'py>, st: &RwStats, ev: &EvidenceStats) -> PyResult<Bound<'py, pyo3::types::PyDict>>
{
	let d = pyo3::types::PyDict::new(py);
	d.set_item("mean_return", st.mean_return)?;
	d.set_item("mean_decisions", st.mean_decisions)?;
	d.set_item("lost_frac", st.lost_frac)?;
	d.set_item("adv_sd", st.adv_sd)?;
	d.set_item("keys", st.keys)?;
	d.set_item("committed", st.committed)?;
	d.set_item("saturated", st.saturated)?;
	d.set_item("changed", st.changed)?;
	d.set_item("cap", st.cap)?;
	d.set_item("capped", st.capped)?;
	d.set_item("ledger_cells", ev.ledger_cells)?;
	d.set_item("candidates", ev.candidates)?;
	d.set_item("max_z", ev.max_z)?;
	if let Some(s) = ev.split_half
	{
		d.set_item("split_tests", s.tests)?;
		d.set_item("split_agree", s.agree)?;
		d.set_item("split_agreement", s.agreement())?;
		d.set_item("split_heldout_z", s.heldout_z())?;
		d.set_item("split_signal", s.signal_present())?;
	}
	Ok(d)
}
