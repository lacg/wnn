//! CTRL-147 arm R2 (ABI 93) on the real student: the evidence-accumulating iteration is thread
//! invariant in both modes (cells, ledger and statistics at 1 vs 4 threads), the ledger persists and
//! grows across iterations, and the DECLARED thresholds (z 3, ≥ 100 visited iterations) write nothing
//! in the first iterations (no premature commits). Arm R's own pins live in wnn15_learn_pins.rs.

use crate::controller::WnnController;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::reward_evidence::evidence_write_iteration_core;
use crate::reward_writes::{RwParams, RwStats};
use ram_core::learn::{CellEvidence, EvidenceLedger, EvidenceParams, EvidenceStats};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const STEPS: usize = 600;

fn params(iteration: u64, threads: usize) -> RwParams
{
	RwParams { iteration, seed: 0x1472, n_ics: 3, eps: 0.25, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: STEPS, tilt_rad: 10f64.to_radians(), threads }
}

/// A permissive rule so that a few iterations commit something (z 1, one visited iteration).
const LOOSE: EvidenceParams = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: true, ..EvidenceParams::DECLARED };

struct Run
{
	cells: Vec<(usize, u64, u8)>,
	ledger: Vec<((u32, u64), CellEvidence)>,
	stats: Vec<(RwStats, EvidenceStats)>,
	ledger_sizes: Vec<usize>,
}

fn run(mode: u8, threads: usize, e: &EvidenceParams, iterations: u64) -> Run
{
	let c: WnnController = rw_student(mode, 0x1472);
	let mut ledger = EvidenceLedger::new();
	let mut stats = Vec::new();
	let mut ledger_sizes = Vec::new();
	for it in 0..iterations
	{
		stats.push(evidence_write_iteration_core(&c, &rw_cfg(), &params(it, threads), e, &mut ledger).expect("iteration"));
		ledger_sizes.push(ledger.len());
	}
	let mut cells = c.export_cells().1;
	cells.sort_unstable();
	Run { cells, ledger: ledger.sorted(), stats, ledger_sizes }
}

/// Thread invariance, both modes, and the ledger persists (it never shrinks; every iteration's keys
/// are cells it visited, and the ledger holds at least as many).
#[test]
fn ctrl147_r2_thread_invariant_both_modes_and_ledger_persists()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let a = run(mode, 1, &LOOSE, 4);
		let b = run(mode, 4, &LOOSE, 4);
		assert_eq!(a.cells, b.cells, "mode {mode}: threads moved the cells");
		assert_eq!(a.ledger, b.ledger, "mode {mode}: threads moved the ledger");
		assert_eq!(a.stats, b.stats, "mode {mode}: threads moved the stats");
		assert!(a.stats.iter().map(|s| s.0.changed).sum::<usize>() > 0, "mode {mode}: vacuous — nothing committed");
		assert!(a.ledger_sizes.windows(2).all(|w| w[0] <= w[1]), "mode {mode}: the ledger shrank {:?}", a.ledger_sizes);
		for (s, &size) in a.stats.iter().zip(&a.ledger_sizes)
		{
			assert!(s.0.keys <= size && s.1.ledger_cells == size, "mode {mode}: keys {} ledger {size}", s.0.keys);
			assert!(s.1.split_half.is_some());
		}
		assert!(a.ledger.iter().any(|(_, c)| c.half_sq[0] > 0) && a.ledger.iter().any(|(_, c)| c.half_sq[1] > 0), "mode {mode}: one pair half got no evidence");
	}
}

/// The declared rule (z 3, ≥ 100 visited iterations) cannot commit in the first iterations.
#[test]
fn ctrl147_r2_declared_rule_writes_nothing_early()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let a = run(mode, 2, &EvidenceParams { diag: true, ..EvidenceParams::DECLARED }, 3);
		assert!(a.cells.is_empty(), "mode {mode}: {} cells written before min_iters", a.cells.len());
		assert!(a.stats.iter().all(|s| s.0.committed == 0));
		assert!(!a.ledger.is_empty(), "mode {mode}: no evidence recorded");
	}
}
