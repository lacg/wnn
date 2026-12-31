//! CTRL-170 arm R3 (ABI 103, docs/ctrl170_teacher_free_design.md Rank 2; docs/ctrl170_prereg.md):
//! PERTURBATION reward writes on the controller — the controller adapter of
//! `ram_core::learn::perturb_write_iteration`.
//!
//! The flights, the reward, the twins' crediting, the persistent ledger, the z commit, the D8 cap and
//! the split-half diagnostic are arm R2's (one `RewardEvidenceLedger` per run). What changes is the
//! noise: the output cells are read GREEDILY and each BANK's raw decode gets an antithetic ±δ coin
//! per decision (bank_perturb.rs `Coin`; 4 noise sources per decision instead of 256 cell coins), and
//! a cell is credited with its bank's direction through the antagonist target (reward_writes.rs
//! `bank_eligibility`): the E and I cells of a bank move coherently by construction. Arms R / R2 and
//! their pins are untouched (wnn15_learn_pins.rs, ctrl170_flag_off_pins.rs).
//!
//! CTRL-170 R3-Q fix (21/12/2026, docs/ctrl170_prereg.md erratum E1): the QUAD eligibility credits every
//! cell that can still move its bank's way (reward_writes.rs `movable_eligibility`), passing cells already
//! at their commit value are counted `saturated`, and `step_evidence` selects what a QUAD change does to
//! the accumulator. BINARY R3 is bit-identical (ctrl170_r3q_fix_pins.rs).

use crate::bank_reward_env::BankRewardEnv;
use crate::binary_credit::BinaryCredit;
use crate::controller::WnnController;
use crate::dagger_train::RewardGatedConfigPacked;
use crate::heading_term::HeadingTerm;
use crate::lean_term::LeanTerm;
use crate::near_term::NearTerm;
use crate::output_cell_store::OutputCellStore;
use crate::rate_term::{RateAgainst, RateTerm};
use crate::reward_evidence::evidence_dict;
use crate::reward_evidence_ledger::RewardEvidenceLedger;
use crate::reward_writes::{checked_output_trainer, teacher_free_regime, RwParams, RwStats, StudentFlight};
use pyo3::prelude::*;
use ram_core::learn::{perturb_write_iteration, EvidenceLedger, EvidenceParams, EvidenceStats, StepEvidence};

/// Arm R3, one iteration on `c` (its output cells are written in place), carrying `ledger`; `delta`
/// = the bank perturbation in raw decode units.
pub(crate) fn bank_write_iteration_core(c: &WnnController, cfg: &RewardGatedConfigPacked, p: &RwParams, delta: f32, e: &EvidenceParams, ledger: &mut EvidenceLedger) -> Result<(RwStats, EvidenceStats), String>
{
	bank_write_iteration_heading(c, cfg, p, delta, HeadingTerm::OFF, None, None, None, BinaryCredit::Window, e, ledger)
}

/// `bank_write_iteration_core` with the heading term in the paid reward (sf_reward.rs `heading_reward`;
/// OFF = the declared R3, bit-identical), the rate term (`rate_reward`; None = off), the near-path term (`near_reward`; None = off), the lean term (`lean_reward`; None = off) and the BINARY credit rule (`Window` = the declared R3).
pub(crate) fn bank_write_iteration_heading(c: &WnnController, cfg: &RewardGatedConfigPacked, p: &RwParams, delta: f32, heading: HeadingTerm, rate: Option<RateTerm>, near: Option<NearTerm>, lean: Option<LeanTerm>, credit: BinaryCredit, e: &EvidenceParams, ledger: &mut EvidenceLedger) -> Result<(RwStats, EvidenceStats), String>
{
	if !(heading.weight.is_finite() && heading.weight >= 0.0)
	{
		return Err(format!("R3: heading_weight {} must be finite and >= 0", heading.weight));
	}
	checked_output_trainer(c, p)?;
	if credit != BinaryCredit::Window && c.memory_mode_u8() != ram_core::neuron_memory::BINARY
	{
		return Err("R3: binary_credit is BINARY's (QUAD already credits every cell that can move)".into());
	}
	if c.output_decode_u8() != ram_core::bank_decode::DECODE_ANTAGONIST
	{
		return Err("R3: needs the antagonist output decode (the eligibility is the antagonist target's)".into());
	}
	// δ below one thermometer step reaches no cell: target(d + δ) = target(d − δ) for every level
	if (delta * c.levels_per_motor() as f32) < 1.0
	{
		return Err(format!("R3: bank_delta {delta} is below one decode step (1 / {} levels): no cell would get evidence", c.levels_per_motor()));
	}
	// the substrate checks of the perturbation itself (mode, MLP head, δ range) on a throwaway clone
	c.clone().set_bank_perturb(Some(crate::bank_perturb::BankPerturb::Coin { delta, seed: 0, sign: 1 }))?;
	let free = teacher_free_regime(c, cfg, p.steps)?;
	let env = BankRewardEnv {
		c,
		flight: StudentFlight { cfg: &free, tilt_rad: p.tilt_rad, steps: p.steps, stop_at_loss: true, heading, rate, near, lean },
		num_out: c.num_motors() * c.levels_per_motor(),
		delta,
		credit,
	};
	perturb_write_iteration(&env, &mut OutputCellStore { c }, &p.rule(), e, ledger)
}

/// The per-bank E − I asymmetry of the WRITTEN output cells (the R3 observable "per-bank E − I
/// asymmetry growing", docs/ctrl170_teacher_free_design.md §3 P2): per bank (mean weight of its
/// written E cells − the mode's unwritten weight) − (same for its I cells). A direction-free memory
/// (diagnosis §1: E and I drifting together) reads ≈ 0; a learned direction reads ≠ 0.
pub(crate) fn bank_asymmetry_core(c: &WnnController) -> Vec<f64>
{
	let (levels, mode) = (c.levels_per_motor(), c.memory_mode_u8());
	let unwritten = crate::cell_mode::cell_weight(c.output_cell_or_default(0, u64::MAX), mode) as f64;
	let mut acc = vec![[(0.0f64, 0usize); 2]; c.num_motors()];
	for (n, _, v) in c.export_cells().1
	{
		let (bank, half) = (n / levels, ((n % levels) >= levels / 2) as usize);
		let e = &mut acc[bank][half];
		e.0 += crate::cell_mode::cell_weight(v, mode) as f64 - unwritten;
		e.1 += 1;
	}
	acc.iter().map(|b| b[0].0 / b[0].1.max(1) as f64 - b[1].0 / b[1].1.max(1) as f64).collect()
}

/// The per-bank E − I asymmetry of `controller`'s written output cells (bank_asymmetry_core).
#[pyfunction]
pub fn output_bank_asymmetry(controller: PyRef<'_, WnnController>) -> Vec<f64>
{
	bank_asymmetry_core(&controller)
}

/// ARM R3: one perturbation reward-write iteration on `controller`, carrying `ledger`. Returns the
/// same dict as `reward_write_iteration_accumulate` (arm R2). `step_evidence` (`reset` | `keep`,
/// CTRL-170 R3-Q fix, ABI 112): what a QUAD change does to the cell's accumulator (StepEvidence).
/// `heading_weight` (CTRL-170 heading arm, wheel capability `R3_HEADING`): the heading term's weight; 0 = off.
/// `binary_credit` (`window` | `bank`, wheel capability `R3_BINARY_CREDIT`): the cells a BINARY decision credits.
/// `rate_weight`, `rate_half` (CTRL-185, wheel capability `R3_RATE`): the roll/pitch-rate term's weight and its half-anchor in
/// rad/s (needed > 0 with a weight); weight 0 = off.
/// `rate_against` (`rest` | `path`, CTRL-187, wheel capability `R3_RATE_PATH`): the rate itself, or its distance from the rate the
/// target path needs (path_rate.rs).
/// `heading_half` (rad, CTRL-194, wheel capability `R3_HEADING_HALF`): where the heading term pays half; 0 = its first form, e^(-|heading|).
/// `near_weight`, `near_half` (CTRL-209, wheel capability `R3_NEAR`): the near-path term's weight and the 3-D distance (m) where it pays half; weight 0 = off.
/// `lean_weight`, `lean_half` (CTRL-227, wheel capability `R3_LEAN`): the lean term's weight and the angle (rad) off the path's lean where it pays half; weight 0 = off.
#[pyfunction]
#[pyo3(signature = (controller, cfg, ledger, iteration, seed, n_ics = 32, bank_delta = 0.0625, gamma = 0.99, w_scale = 4.0, w_max = 8, episode_steps = 5000, tilt_deg = None, threads = 2, write_cap = 0.01, z_commit = 3.0, min_iters = 100, diag_z = 2.0, diag = false, step_evidence = "reset", heading_weight = 0.0, binary_credit = "window", rate_weight = 0.0, rate_half = 0.0, rate_against = "rest", heading_half = 0.0, near_weight = 0.0, near_half = 0.0, lean_weight = 0.0, lean_half = 0.0))]
#[allow(clippy::too_many_arguments)]
pub fn reward_write_iteration_bank<'py>(
	py: Python<'py>,
	controller: PyRef<'py, WnnController>,
	cfg: RewardGatedConfigPacked,
	mut ledger: PyRefMut<'py, RewardEvidenceLedger>,
	iteration: u64,
	seed: u64,
	n_ics: usize,
	bank_delta: f32,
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
	step_evidence: &str,
	heading_weight: f32,
	binary_credit: &str,
	rate_weight: f32,
	rate_half: f32,
	rate_against: &str,
	heading_half: f32,
	near_weight: f32,
	near_half: f32,
	lean_weight: f32,
	lean_half: f32,
) -> PyResult<Bound<'py, pyo3::types::PyDict>>
{
	let tilt_rad = tilt_deg.unwrap_or(cfg.full_tilt_deg).to_radians();
	// eps and κ are R's: R3 reads neither (0 / 1 = the smallest valid values).
	let p = RwParams { iteration, seed, n_ics, eps: 0.0, gamma, kappa: 1, w_scale, w_max, write_cap, steps: episode_steps, tilt_rad, threads };
	let step = StepEvidence::parse(step_evidence).map_err(pyo3::exceptions::PyValueError::new_err)?;
	let credit = BinaryCredit::parse(binary_credit).map_err(pyo3::exceptions::PyValueError::new_err)?;
	let rate = RateAgainst::parse(rate_against).and_then(|a| RateTerm::new(rate_weight, rate_half, a)).map_err(pyo3::exceptions::PyValueError::new_err)?;
	let heading = HeadingTerm::new(heading_weight, heading_half).map_err(pyo3::exceptions::PyValueError::new_err)?;
	let near = NearTerm::new(near_weight, near_half).map_err(pyo3::exceptions::PyValueError::new_err)?;
	let lean = LeanTerm::new(lean_weight, lean_half).map_err(pyo3::exceptions::PyValueError::new_err)?;
	let e = EvidenceParams { z_commit, min_iters, diag_z, diag, step };
	let c: &WnnController = &controller;
	let l: &mut EvidenceLedger = &mut ledger.ledger;
	let (st, ev) = py.allow_threads(|| bank_write_iteration_heading(c, &cfg, &p, bank_delta, heading, rate, near, lean, credit, &e, l)).map_err(pyo3::exceptions::PyValueError::new_err)?;
	evidence_dict(py, &st, &ev)
}
