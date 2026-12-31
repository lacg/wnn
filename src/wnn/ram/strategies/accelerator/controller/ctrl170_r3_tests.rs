//! CTRL-170 arm R3 (ABI 103) on the real student: the bank-perturbed iteration is thread invariant in
//! both modes (cells, ledger and statistics at 1 vs 4 threads); every recorded eligibility is a
//! bank's coherent direction (E cells +σ, I cells −σ, σ = the twin's coin); the twins of a pair fly
//! opposite perturbations; the teacher guard counts no teacher call; and the declared rule (z 3,
//! ≥ 100 visited iterations) writes nothing in the first iterations.

use crate::heading_term::HeadingTerm;
use crate::bank_reward_env::BankRewardEnv;
use crate::binary_credit::BinaryCredit;
use crate::controller::WnnController;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::reward_bank::{bank_asymmetry_core, bank_write_iteration_core};
use crate::reward_writes::{teacher_free_regime, RwParams, RwStats, StudentFlight};
use ram_core::learn::{CellEvidence, EvidenceLedger, EvidenceParams, EvidenceStats, PerturbEnv};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const STEPS: usize = 600;
/// Two decode steps of the test student's 8 levels per bank (production: 64 levels, δ 1/16 = 4 steps).
const DELTA: f32 = 0.25;

fn params(iteration: u64, threads: usize) -> RwParams
{
	RwParams { iteration, seed: 0x1703, n_ics: 3, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: STEPS, tilt_rad: 10f64.to_radians(), threads }
}

const LOOSE: EvidenceParams = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: true, ..EvidenceParams::DECLARED };

struct Run
{
	cells: Vec<(usize, u64, u8)>,
	ledger: Vec<((u32, u64), CellEvidence)>,
	stats: Vec<(RwStats, EvidenceStats)>,
	asym: Vec<f64>,
}

fn run(mode: u8, threads: usize, e: &EvidenceParams, iterations: u64) -> Run
{
	let c: WnnController = rw_student(mode, 0x1703);
	let mut ledger = EvidenceLedger::new();
	let mut stats = Vec::new();
	for it in 0..iterations
	{
		stats.push(bank_write_iteration_core(&c, &rw_cfg(), &params(it, threads), DELTA, e, &mut ledger).expect("R3 iteration"));
	}
	let mut cells = c.export_cells().1;
	cells.sort_unstable();
	Run { cells, ledger: ledger.sorted(), stats, asym: bank_asymmetry_core(&c) }
}

#[test]
fn ctrl170_r3_thread_invariant_both_modes()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let a = run(mode, 1, &LOOSE, 4);
		let b = run(mode, 4, &LOOSE, 4);
		assert_eq!(a.cells, b.cells, "mode {mode}: threads moved the cells");
		assert_eq!(a.ledger, b.ledger, "mode {mode}: threads moved the ledger");
		assert_eq!(a.stats, b.stats, "mode {mode}: threads moved the stats");
		assert_eq!(a.asym, b.asym);
		assert!(a.stats.iter().map(|s| s.0.changed).sum::<usize>() > 0, "mode {mode}: vacuous — nothing committed");
		assert!(a.stats.iter().all(|s| s.1.split_half.is_some() && s.0.adv_sd > 0.0));
		assert!(a.asym.iter().all(|x| x.is_finite()) && a.asym.len() == 4);
	}
}

/// δ below one decode step is refused (no cell could ever get evidence).
#[test]
fn ctrl170_r3_refuses_sub_step_delta()
{
	let c = rw_student(QUAD_WEIGHTED, 0x1705);
	let err = bank_write_iteration_core(&c, &rw_cfg(), &params(0, 1), 0.1, &LOOSE, &mut EvidenceLedger::new()).unwrap_err();
	assert!(err.contains("below one decode step"), "{err}");
}

#[test]
fn ctrl170_r3_declared_rule_writes_nothing_early()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let a = run(mode, 2, &EvidenceParams { diag: true, ..EvidenceParams::DECLARED }, 3);
		assert!(a.cells.is_empty(), "mode {mode}: {} cells written before min_iters", a.cells.len());
		assert!(!a.ledger.is_empty(), "mode {mode}: no evidence recorded");
	}
}

/// The eligibility of every decision is a coherent bank direction, and the twin flies the opposite one.
#[test]
fn ctrl170_r3_eligibility_is_coherent_and_antithetic()
{
	let c = rw_student(QUAD_WEIGHTED, 0x1704);
	let free = teacher_free_regime(&c, &rw_cfg(), STEPS).unwrap();
	let env = BankRewardEnv { c: &c, flight: StudentFlight { cfg: &free, tilt_rad: 10f64.to_radians(), steps: STEPS, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None }, num_out: 4 * c.levels_per_motor(), delta: DELTA, credit: BinaryCredit::Window };
	let (oa, ta) = env.rollout(11, 22, 1);
	let (ob, tb) = env.rollout(11, 22, -1);
	let levels = c.levels_per_motor();
	let (half, units) = (levels / 2, 4 * levels);
	assert_eq!(ta.visits.elig.len(), ta.visits.addrs.len());
	assert!(ta.visits.fired.is_empty());
	let mut nonzero = 0;
	for (t, row) in ta.visits.elig.chunks(units).enumerate()
	{
		for m in 0..4
		{
			let bank = &row[m * levels..(m + 1) * levels];
			for (l, &e) in bank.iter().enumerate()
			{
				// E cells carry one sign, I cells the other, never both signs within a half
				let others = if l < half { &bank[..half] } else { &bank[half..] };
				assert!(others.iter().all(|&o| o == 0 || o == e || e == 0), "decision {t} bank {m}: mixed signs within a half");
				nonzero += (e != 0) as usize;
			}
			let e_sum: i32 = bank[..half].iter().map(|&e| e as i32).sum();
			let i_sum: i32 = bank[half..].iter().map(|&e| e as i32).sum();
			assert!(e_sum * i_sum <= 0, "decision {t} bank {m}: E and I pushed the same way");
		}
	}
	assert!(nonzero > 0, "vacuous: no eligibility recorded");
	// the twins start identically: the first decision's eligibilities are exact opposites
	let first_a = &ta.visits.elig[..units];
	let first_b = &tb.visits.elig[..units];
	assert!(first_a.iter().zip(first_b).all(|(a, b)| *a == -*b));
	assert!(oa.decisions > 0 && ob.decisions > 0);
}

/// R3 is teacher-free: no teacher entry point is reached (the guard's per-thread counter stays 0).
#[test]
fn ctrl170_r3_teacher_guard_counts_nothing()
{
	let before = crate::teacher_guard::builds();
	let _ = run(QUAD_WEIGHTED, 1, &LOOSE, 2);
	assert_eq!(crate::teacher_guard::builds(), before, "a teacher was built during R3");
}

/// CTRL-170 R3-Q fix: the QUAD eligibility credits every cell that can still move its bank's way
/// (E +σ, I −σ) and none that is saturated that way; σ = 0 (a clamped coin) credits nothing.
#[test]
fn ctrl170_r3q_movable_eligibility_skips_saturated_cells()
{
	let bank = [0u8, 1, 2, 3, 3, 2, 1, 0];
	let mut up = Vec::new();
	crate::reward_writes::movable_eligibility(&bank, QUAD_WEIGHTED, 1, &mut up);
	assert_eq!(up, vec![1, 1, 1, 0, -1, -1, -1, 0]);
	let mut dn = Vec::new();
	crate::reward_writes::movable_eligibility(&bank, QUAD_WEIGHTED, -1, &mut dn);
	assert_eq!(dn, vec![0, -1, -1, -1, 0, 1, 1, 1]);
	let mut none = Vec::new();
	crate::reward_writes::movable_eligibility(&bank, QUAD_WEIGHTED, 0, &mut none);
	assert!(none.iter().all(|&e| e == 0));
}

/// CTRL-170 R3-Q fix on the real student: an untrained QUAD memory (every cell WEAK_FALSE, movable both
/// ways) credits EVERY level of every bank at the first decision — the old window credited δ·levels.
#[test]
fn ctrl170_r3q_untrained_quad_credits_every_level()
{
	let c = rw_student(QUAD_WEIGHTED, 0x1712);
	let free = teacher_free_regime(&c, &rw_cfg(), STEPS).unwrap();
	let env = BankRewardEnv { c: &c, flight: StudentFlight { cfg: &free, tilt_rad: 10f64.to_radians(), steps: STEPS, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None }, num_out: 4 * c.levels_per_motor(), delta: DELTA, credit: BinaryCredit::Window };
	let (_, tr) = env.rollout(11, 22, 1);
	let levels = c.levels_per_motor();
	let first = &tr.visits.elig[..4 * levels];
	assert!(first.iter().all(|&e| e != 0), "an untouched QUAD cell left uncredited: {first:?}");
	for bank in first.chunks(levels)
	{
		assert!(bank[..levels / 2].iter().all(|&e| e == bank[0]) && bank[levels / 2..].iter().all(|&e| e == -bank[0]));
	}
}
