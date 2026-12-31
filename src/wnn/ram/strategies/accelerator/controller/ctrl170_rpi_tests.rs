//! CTRL-170 route 1 (ABI 103) on the real student:
//!   (a) the snapshot is exact: replaying to a branch state and flying the k = 0 branch to the end
//!       pays, reward for reward, the same suffix as the unbranched greedy flight (Clone = CRN twin);
//!   (b) a held bank perturbation moves the flight (k = ±1 differ from k = 0 somewhere);
//!   (c) a round is thread invariant (1 vs 4 threads: cells and statistics), QUAD (nudge) and BINARY
//!       (vote round), and writes labels (plumbing, not a learning claim);
//!   (d) no teacher is built (the guard's per-thread counter stays 0);
//!   (e) a sub-step delta and a vote share on QUAD are refused.

use crate::heading_term::HeadingTerm;
use crate::controller::WnnController;
use crate::ctrl147_tests::{rw_cfg, rw_student, rw_student_levels};
use crate::reward_writes::{teacher_free_regime, FlightSink, StudentFlight};
use crate::rollout_improvement::{branch, replay_to, rollout_improvement_round_core, RpiStats};
use crate::rpi_params::RpiParams;
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};
use ram_core::vote_share::VoteShare;

const STEPS: usize = 400;

fn params(round: u64, threads: usize) -> RpiParams
{
	RpiParams { round, seed: 0x1707, points: 8, delta: 0.25, hold: 5, horizon: 20, draws: 2, dead_band: 0.0, steps: STEPS, tilt_rad: 35f64.to_radians(), threads, write_all_banks: false }
}

fn cells(c: &WnnController) -> Vec<(usize, u64, u8)>
{
	let mut v = c.export_cells().1;
	v.sort_unstable();
	v
}

#[test]
fn ctrl170_rpi_snapshot_branch_zero_is_the_greedy_suffix()
{
	let c = rw_student(QUAD_WEIGHTED, 0x1707);
	let free = teacher_free_regime(&c, &rw_cfg(), STEPS).unwrap();
	let flight = StudentFlight { cfg: &free, tilt_rad: 10f64.to_radians(), steps: STEPS, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None };
	let mut checked = 0;
	for ep in [3u64, 5, 9]
	{
		let mut rewards: Vec<f32> = Vec::new();
		let mut cc = c.clone();
		let out = flight.fly(&mut cc, ep, FlightSink::Rewards(&mut rewards));
		if out.decisions < 4
		{
			continue;
		}
		let t_star = out.decisions / 2;
		let snap = replay_to(&c, &flight, ep, t_star).expect("replay reaches the branch state");
		let p = RpiParams { horizon: STEPS, ..params(0, 1) };
		let (ret, seen, _) = branch(&snap, &flight, &p, 0, 0, None, true).expect("aligned branch state");
		let suffix: f64 = rewards[t_star as usize..].iter().map(|&r| r as f64).sum();
		assert_eq!(ret.to_bits(), suffix.to_bits(), "episode {ep}: the k = 0 branch is not the greedy suffix ({ret} vs {suffix})");
		let (addrs, decode) = seen.unwrap();
		assert_eq!(addrs.len(), 4 * c.levels_per_motor());
		assert_eq!(decode.len(), 4);
		// (b) a held perturbation moves the flight
		let moved = (0..4).any(|b| [-1i8, 1].iter().any(|&k| branch(&snap, &flight, &p, b, k, None, false).unwrap().0.to_bits() != ret.to_bits()));
		assert!(moved, "episode {ep}: no held bank perturbation changed the branch return");
		checked += 1;
	}
	assert!(checked > 0, "vacuous: no episode flew enough decisions");
}

/// The round test's student and parameters: 32 levels per bank (δ 1/16 = 2 decode steps) and the
/// bank held through the whole horizon (one onset jump: SimpleFlight's smoothness term
/// 2·exp(−‖Δa‖) has a kink at 0, so a hold that also RELEASES inside the horizon pays two jumps and
/// on this short test episode almost never wins — measured while building, docs/ctrl170_prereg.md §5).
fn round_params(round: u64, threads: usize) -> RpiParams
{
	RpiParams { points: 16, delta: 0.0625, hold: 30, horizon: 30, ..params(round, threads) }
}

fn round_run(mode: u8, threads: usize, vote: Option<VoteShare>, rounds: u64) -> (Vec<(usize, u64, u8)>, Vec<RpiStats>)
{
	let mut c = rw_student_levels(mode, 0x1708, 32);
	let stats = (0..rounds).map(|r| rollout_improvement_round_core(&mut c, &rw_cfg(), &round_params(r, threads), vote).expect("round")).collect();
	(cells(&c), stats)
}

#[test]
fn ctrl170_rpi_round_thread_invariant_and_writes()
{
	for (mode, vote) in [(QUAD_WEIGHTED, None), (BINARY, Some(VoteShare::MAJORITY))]
	{
		let a = round_run(mode, 1, vote, 3);
		let b = round_run(mode, 4, vote, 3);
		assert_eq!(a.0, b.0, "mode {mode}: threads moved the cells");
		assert_eq!(a.1, b.1, "mode {mode}: threads moved the statistics");
		let labels: usize = a.1.iter().map(|s| s.labels).sum();
		let changed: usize = a.1.iter().map(|s| s.cells_changed).sum();
		assert!(a.1.iter().all(|s| s.branched > 0 && s.decisions_flown > 0), "mode {mode}: no branch state");
		assert!(labels > 0 && changed > 0, "mode {mode}: vacuous — labels {labels}, cells changed {changed}");
		for s in &a.1
		{
			assert!(s.labels <= s.improved_first && s.agree <= s.improved_first && s.labels <= s.agree, "mode {mode}: {s:?}");
			assert!(s.greedy_return.is_finite() && s.mean_gain >= 0.0);
		}
	}
}

#[test]
fn ctrl170_rpi_teacher_guard_counts_nothing()
{
	let before = crate::teacher_guard::builds();
	let _ = round_run(QUAD_WEIGHTED, 1, None, 1);
	assert_eq!(crate::teacher_guard::builds(), before, "a teacher was built during route 1");
}

#[test]
fn ctrl170_rpi_refusals()
{
	let mut c = rw_student(QUAD_WEIGHTED, 0x1709);
	let e = rollout_improvement_round_core(&mut c, &rw_cfg(), &RpiParams { delta: 0.1, ..params(0, 1) }, None).unwrap_err();
	assert!(e.contains("below one decode step"), "{e}");
	assert!(rollout_improvement_round_core(&mut c, &rw_cfg(), &params(0, 1), Some(VoteShare::MAJORITY)).is_err(), "QUAD has no vote writer");
	assert!(rollout_improvement_round_core(&mut c, &rw_cfg(), &RpiParams { draws: 3, ..params(0, 1) }, None).is_err());
	assert!(c.export_cells().1.is_empty(), "a refused round wrote cells");
}

