//! CTRL-170 section 16: the opt-in BINARY credit rule. `Window` is the declared R3 bit for bit; `Bank` credits every
//! cell both ways (mean 0 over the coin), is thread invariant, and is refused on QUAD.

use crate::heading_term::HeadingTerm;
use crate::bank_reward_env::BankRewardEnv;
use crate::binary_credit::{whole_bank_eligibility, BinaryCredit};
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::reward_bank::{bank_write_iteration_core, bank_write_iteration_heading};
use crate::reward_writes::{teacher_free_regime, RwParams, StudentFlight};
use ram_core::learn::{EvidenceLedger, EvidenceParams, PerturbEnv, StepEvidence};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const STEPS: usize = 600;
const LOOSE: EvidenceParams = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: false, step: StepEvidence::Reset };

fn params(iteration: u64, threads: usize) -> RwParams
{
	RwParams { iteration, seed: 0x1730, n_ics: 3, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: STEPS, tilt_rad: 10f64.to_radians(), threads }
}

/// The memory after 4 loose BINARY iterations (None = the declared entry point).
fn run(credit: Option<BinaryCredit>, threads: usize) -> Vec<(usize, u64, u8)>
{
	let c = rw_student(BINARY, 0x1730);
	let mut ledger = EvidenceLedger::new();
	for it in 0..4
	{
		match credit
		{
			None => bank_write_iteration_core(&c, &rw_cfg(), &params(it, threads), 0.125, &LOOSE, &mut ledger),
			Some(k) => bank_write_iteration_heading(&c, &rw_cfg(), &params(it, threads), 0.125, HeadingTerm::OFF, None, None, None, k, &LOOSE, &mut ledger),
		}
		.expect("R3 iteration");
	}
	let mut cells = c.export_cells().1;
	cells.sort_unstable();
	cells
}

#[test]
fn ctrl170_binary_credit_window_is_the_declared_r3()
{
	assert_eq!(run(Some(BinaryCredit::Window), 2), run(None, 2));
	assert_ne!(run(Some(BinaryCredit::Bank), 2), run(None, 2), "vacuous: the rule changed nothing");
}

#[test]
fn ctrl170_binary_credit_bank_is_thread_invariant()
{
	assert_eq!(run(Some(BinaryCredit::Bank), 1), run(Some(BinaryCredit::Bank), 4));
}

/// Every cell, both signs, exact opposites under the two coins: mean 0 whatever the cell holds.
#[test]
fn ctrl170_binary_credit_bank_is_centred()
{
	let (mut up, mut dn) = (Vec::new(), Vec::new());
	whole_bank_eligibility(8, 1, &mut up);
	whole_bank_eligibility(8, -1, &mut dn);
	assert_eq!(up, vec![1, 1, 1, 1, -1, -1, -1, -1]);
	assert!(up.iter().zip(&dn).all(|(a, b)| a + b == 0));
}

/// On the real student: `Bank` credits every level of every bank at every decision, `Window` only the levels at the command.
#[test]
fn ctrl170_binary_credit_reaches_every_level()
{
	let c = rw_student(BINARY, 0x1731);
	let free = teacher_free_regime(&c, &rw_cfg(), STEPS).unwrap();
	let units = 4 * c.levels_per_motor();
	let elig = |credit| BankRewardEnv { c: &c, flight: StudentFlight { cfg: &free, tilt_rad: 10f64.to_radians(), steps: STEPS, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None }, num_out: units, delta: 0.125, credit }.rollout(11, 22, 1).1.visits.elig;
	let (window, bank) = (elig(BinaryCredit::Window), elig(BinaryCredit::Bank));
	assert_eq!(window.len(), bank.len());
	assert!(bank.iter().all(|&e| e != 0));
	assert!(window[..units].iter().any(|&e| e == 0) && window[..units].iter().any(|&e| e != 0));
	assert!(window.iter().zip(&bank).all(|(w, b)| *w == 0 || w == b), "the window's credit is a subset of the bank's");
}

#[test]
fn ctrl170_binary_credit_refusals()
{
	let err = bank_write_iteration_heading(&rw_student(QUAD_WEIGHTED, 1), &rw_cfg(), &params(0, 1), 0.25, HeadingTerm::OFF, None, None, None, BinaryCredit::Bank, &LOOSE, &mut EvidenceLedger::new()).unwrap_err();
	assert!(err.contains("binary_credit"), "{err}");
	assert!(BinaryCredit::parse("movable").is_err() && BinaryCredit::parse("bank") == Ok(BinaryCredit::Bank));
}
