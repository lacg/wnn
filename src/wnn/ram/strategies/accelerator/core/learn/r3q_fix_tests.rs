//! CTRL-170 R3-Q fix (21/12/2026): the saturation test, the saturated count and the step-evidence
//! policy, substrate-neutral (the controller's eligibility tests: ctrl170_r3_tests.rs).

use super::evidence_tests::{iteration, store};
use super::*;
use crate::cell_mode::CellMode;
use crate::neuron_memory::{BINARY, FALSE_U8, QUAD_WEIGHTED, TRUE_U8};

/// `can_move` (by weight) agrees with the commit lattice: a cell can move toward `dir` iff one signed
/// commit changes it — every QUAD state and both BINARY states, both directions.
#[test]
fn r3q_can_move_matches_the_commit_lattice()
{
	for (mode, cells) in [(QUAD_WEIGHTED, vec![0u8, 1, 2, 3]), (BINARY, vec![FALSE_U8, TRUE_U8])]
	{
		let cm = CellMode::of(mode);
		for &c in &cells
		{
			for dir in [-1i8, 1]
			{
				let moves = cm.signed_commit(c, dir as i64, 1).unwrap() != c;
				assert_eq!(can_move(c, mode, dir), moves, "mode {mode} cell {c} dir {dir}");
			}
			assert!(!can_move(c, mode, 0));
		}
	}
}

/// Three passing cells: one QUAD step up from WEAK_FALSE (intermediate), one up from WEAK_TRUE
/// (reaches TRUE), one already TRUE (saturated): committed 2, saturated 1; Reset drops both changed
/// accumulators, KeepIntermediate only the one that reached the end of the lattice.
#[test]
fn r3q_saturated_count_and_step_evidence()
{
	let mut s = store(QUAD_WEIGHTED, 1);
	s.write(0, 2, 2);
	s.write(0, 3, 3);
	for (step, kept) in [(StepEvidence::Reset, false), (StepEvidence::KeepIntermediate, true)]
	{
		let mut l = EvidenceLedger::new();
		let cand = l.absorb(&iteration(&[(0, 1, [40, 0], [100, 0]), (0, 2, [40, 0], [100, 0]), (0, 3, [40, 0], [100, 0])]));
		let e = EvidenceParams { min_iters: 1, step, ..EvidenceParams::DECLARED };
		let c = evidence_commit_plan(&l, &cand, &s, &e, usize::MAX);
		assert_eq!((c.plan.committed, c.saturated), (2, 1), "{step:?}");
		assert_eq!(c.plan.changes, vec![(0, 1, 2), (0, 2, 3)]);
		l.settle(&c);
		assert_eq!(l.get(0, 1).unwrap().sum != 0, kept, "{step:?}: the intermediate step's accumulator");
		assert_eq!(l.get(0, 2).unwrap().sum, 0, "{step:?}: reaching TRUE resets");
		assert_eq!(l.get(0, 3).unwrap().sum, 40, "{step:?}: a saturated pass keeps its evidence (no change)");
	}
}

/// BINARY: every change reaches the end of the 1-bit lattice, so both policies give the same commit.
#[test]
fn r3q_step_evidence_is_moot_on_binary()
{
	let cells = [(0u32, 1u64, [40i64, 0i64], [100u128, 0u128]), (0, 2, [-40, 0], [100, 0])];
	let s = store(BINARY, FALSE_U8);
	let plan = |step| {
		let mut l = EvidenceLedger::new();
		let cand = l.absorb(&iteration(&cells));
		let c = evidence_commit_plan(&l, &cand, &s, &EvidenceParams { min_iters: 1, step, ..EvidenceParams::DECLARED }, usize::MAX);
		l.settle(&c);
		(c, l.sorted())
	};
	assert_eq!(plan(StepEvidence::Reset), plan(StepEvidence::KeepIntermediate));
	assert_eq!(StepEvidence::parse("keep"), Ok(StepEvidence::KeepIntermediate));
	assert_eq!(StepEvidence::parse(StepEvidence::Reset.name()), Ok(StepEvidence::Reset));
	assert!(StepEvidence::parse("decay").is_err());
}
