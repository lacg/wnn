//! CTRL-147 arm R2 (docs/ctrl147_r2_prereg.md): the persistent ledger, the centred evidence, the z
//! commit, the D8 cap ranked by |z|, the split-half diagnostic, and the whole iteration on a toy
//! substrate (thread invariance, both modes, a null unit that must not drift).

use super::*;
use crate::cell_mode::CellMode;
use crate::neuron_memory::{BINARY, EMPTY_U8, FALSE_U8, QUAD_WEIGHTED, TRUE_U8};
use rustc_hash::FxHashMap;
use std::sync::Mutex;

pub(super) struct MapStore
{
	cells: FxHashMap<(u32, u64), u8>,
	default: u8,
	mode: u8,
}

impl CellStore for MapStore
{
	fn read(&self, unit: u32, addr: u64) -> u8
	{
		self.cells.get(&(unit, addr)).copied().unwrap_or(self.default)
	}

	fn write(&mut self, unit: u32, addr: u64, value: u8)
	{
		self.cells.insert((unit, addr), value);
	}

	fn memory_mode(&self) -> u8
	{
		self.mode
	}
}

pub(super) fn store(mode: u8, default: u8) -> MapStore
{
	MapStore { cells: FxHashMap::default(), default, mode }
}

/// An iteration's evidence with one cell per entry: (unit, addr, [s0, s1], [q0, q1]).
pub(super) fn iteration(cells: &[(u32, u64, [i64; 2], [u128; 2])]) -> IterationEvidence
{
	let mut it = IterationEvidence::default();
	for &(n, a, half_sum, half_sq) in cells
	{
		it.cells.insert((n, a), CellIterEvidence { half_sum, half_sq });
	}
	it
}

const DECL: EvidenceParams = EvidenceParams::DECLARED;

/// The centred evidence in integers: x = D·F − p_D·W; a fired visit under A > 0 on a p = 0.75 cell
/// is +0.25 D per unit weight, a silent one −0.75 D; the fire probability follows the explore read.
#[test]
fn r2_centered_evidence_integer_form()
{
	let d = ELIGIBILITY_SCALE;
	let p75 = scaled_fire_prob(0.75);
	assert_eq!(p75, 3 * d / 4);
	assert_eq!(centered_evidence(4, 4, p75), d); // one fired visit, w 4: 4·(1 − 0.75)·D
	assert_eq!(centered_evidence(0, 4, p75), -3 * d); // silent: 4·(0 − 0.75)·D
	assert_eq!(centered_evidence(-4, -4, p75), -d); // A < 0 flips the sign
	let x = ExploreRead { eps: 0.05, seed: 0, channel: 13 };
	assert_eq!(x.fire_prob(2, QUAD_WEIGHTED), 0.75);
	assert_eq!(x.fire_prob(3, QUAD_WEIGHTED), 0.95);
	assert_eq!(x.fire_prob(0, QUAD_WEIGHTED), 0.05);
	assert_eq!(x.fire_prob(TRUE_U8, BINARY), 0.95);
	assert_eq!(x.fire_prob(FALSE_U8, BINARY), 0.05);
	// the fire probability is what `fired` fires with
	for (cell, mode) in [(2u8, QUAD_WEIGHTED), (TRUE_U8, BINARY), (FALSE_U8, BINARY)]
	{
		let n = 40_000u32;
		let rate = (0..n).filter(|&r| x.fired(cell, mode, r, 3)).count() as f64 / n as f64;
		assert!((rate - x.fire_prob(cell, mode) as f64).abs() < 0.01, "cell {cell} mode {mode}: rate {rate}");
	}
	// episode evidence: (F, W) per cell, zero-weight visits still make the cell a key
	let v = VisitBatch { units: 2, addrs: vec![7, 9, 7, 9], fired: vec![true, false, false, true], elig: vec![] };
	let ep = EpisodeEvidence::from_visits(&v, &[1.0, -0.01], 1.0, 4.0, 8);
	assert_eq!(ep.cells[&(0, 7)], (4, 4));
	assert_eq!(ep.cells[&(1, 9)], (0, 4));
	assert_eq!(ep.cells.len(), 2);
}

/// The ledger PERSISTS: evidence adds across iterations, unvisited cells keep theirs, and the
/// diagnostic halves are kept apart by pair half.
#[test]
fn r2_ledger_persists_across_iterations()
{
	let mut l = EvidenceLedger::new();
	let c1 = l.absorb(&iteration(&[(0, 1, [5, 3], [25, 9]), (1, 2, [-4, 0], [16, 0])]));
	assert_eq!(c1, vec![(0, 1), (1, 2)]);
	let c2 = l.absorb(&iteration(&[(0, 1, [2, -1], [4, 1])]));
	assert_eq!(c2, vec![(0, 1)], "only the visited cell is a candidate");
	let a = l.get(0, 1).unwrap();
	assert_eq!((a.sum, a.sq, a.iters, a.half_sum, a.half_sq), (9, 39, 2, [7, 2], [29, 10]));
	let b = l.get(1, 2).unwrap();
	assert_eq!((b.sum, b.sq, b.iters), (-4, 16, 1), "an unvisited cell keeps its evidence");
	// the merge from episodes: pair half = (episode / 2) % 2; centred by the frozen cell's p
	let s = store(QUAD_WEIGHTED, EMPTY_U8); // WEAK_TRUE, p = 0.75
	let ep = |f, w| {
		let mut e = EpisodeEvidence::default();
		e.cells.insert((0, 1), (f, w));
		e
	};
	let eps = [ep(4, 4), ep(0, 4), ep(4, 4), ep(0, 0)]; // pairs 0 (even) and 1 (odd)
	let it = IterationEvidence::merge(&eps, &s, &ExploreRead { eps: 0.05, seed: 0, channel: 13 });
	let d = ELIGIBILITY_SCALE;
	let c = it.cells[&(0, 1)];
	assert_eq!(c.half_sum, [d - 3 * d, d]);
	assert_eq!(c.half_sq, [(d * d + 9 * d * d) as u128, (d * d) as u128]);
}

/// The z commit: n ≥ min_iters AND |S|/√Q ≥ z; a CHANGE resets the commit accumulator, a commit that
/// leaves the cell unchanged (already saturated) keeps it; both modes.
#[test]
fn r2_z_commit_both_modes()
{
	let ev = |sum: i64, sq: u128, iters: u32| CellEvidence { sum, sq, iters, ..CellEvidence::default() };
	assert!(ev(30, 100, 100).passes(3.0, 100));
	assert!(ev(-30, 100, 100).passes(3.0, 100));
	assert!(!ev(29, 100, 100).passes(3.0, 100));
	assert!(!ev(30, 100, 99).passes(3.0, 100), "the min-iterations floor");
	assert!(!ev(30, 0, 100).passes(3.0, 100));
	for (mode, start, up) in [(QUAD_WEIGHTED, EMPTY_U8, 3u8), (BINARY, FALSE_U8, TRUE_U8)]
	{
		let mut l = EvidenceLedger::new();
		let p = EvidenceParams { min_iters: 2, ..DECL };
		let cand = l.absorb(&iteration(&[(0, 1, [20, 0], [100, 0]), (0, 2, [-20, 0], [100, 0])]));
		let s = store(mode, start);
		let c = evidence_commit_plan(&l, &cand, &s, &p, usize::MAX);
		assert_eq!(c.plan.committed, 0, "mode {mode}: one iteration is below min_iters 2");
		let cand = l.absorb(&iteration(&[(0, 1, [10, 0], [25, 0]), (0, 2, [-10, 0], [25, 0])]));
		let mut s = store(mode, start);
		let c = evidence_commit_plan(&l, &cand, &s, &p, usize::MAX);
		// z = 30 / √125 = 2.68 < 3: nothing yet
		assert_eq!(c.plan.committed, 0, "mode {mode}");
		let cand = l.absorb(&iteration(&[(0, 1, [20, 0], [25, 0]), (0, 2, [-20, 0], [25, 0])]));
		let c = evidence_commit_plan(&l, &cand, &s, &p, usize::MAX); // z = 50 / √150 = 4.08
		// BINARY's −S on FALSE passes but is already there: saturated, not committed (R3-Q fix)
		assert_eq!((c.plan.committed, c.saturated), if mode == BINARY { (1, 1) } else { (2, 0) }, "mode {mode}");
		let mut want = vec![(0u32, 1u64, up)];
		if mode == QUAD_WEIGHTED
		{
			want.push((0, 2, 1)); // one step down from WEAK_TRUE
		}
		assert_eq!(c.plan.changes, want, "mode {mode}: BINARY −S on FALSE is no change");
		c.plan.apply(&mut s);
		l.settle(&c);
		assert_eq!(l.get(0, 1).unwrap().sum, 0, "mode {mode}: a change resets the commit accumulator");
		assert_eq!(l.get(0, 1).unwrap().half_sum, [50, 0], "the diagnostic halves are never reset");
		let kept = l.get(0, 2).unwrap().sum;
		assert_eq!(kept != 0, mode == BINARY, "mode {mode}: an unchanged commit keeps its evidence");
		assert_eq!(CellMode::of(mode).fire_bit(s.read(0, 1)), true);
	}
}

/// D8 cap ranked by |z| (not |S|): a big-|S| / low-z cell loses to a small-|S| / high-z cell; ties by
/// (unit, address); the withheld cell stays a candidate without a new visit; insertion order free.
#[test]
fn r2_cap_ranks_by_z_and_keeps_withheld()
{
	let p = EvidenceParams { min_iters: 1, ..DECL };
	let cells = [(4u32, 9u64, [400i64, 0i64], [10_000u128, 0u128]), (2, 3, [50, 0], [100, 0]), (1, 5, [50, 0], [100, 0]), (0, 0, [1, 0], [100, 0])];
	let mut l = EvidenceLedger::new();
	let cand = l.absorb(&iteration(&cells));
	let s = store(QUAD_WEIGHTED, EMPTY_U8);
	let c = evidence_commit_plan(&l, &cand, &s, &p, 2);
	// z: (4,9) 4.0 |S| 400; (2,3) 5.0; (1,5) 5.0; (0,0) 0.1 — the two z = 5 cells win, (1,5) first
	let keys: Vec<(u32, u64)> = c.plan.changes.iter().map(|x| (x.0, x.1)).collect();
	assert_eq!(keys, vec![(1, 5), (2, 3)]);
	assert_eq!((c.plan.committed, c.plan.withheld, c.withheld_keys.clone()), (3, 1, vec![(4, 9)]));
	assert!((c.max_z - 5.0).abs() < 1e-12);
	let mut rev = EvidenceLedger::new();
	let rc: Vec<_> = cells.iter().rev().copied().collect();
	let cand_r = rev.absorb(&iteration(&rc));
	assert_eq!(evidence_commit_plan(&rev, &cand_r, &s, &p, 2), c, "insertion order moved the plan");
	l.settle(&c);
	assert_eq!(l.pending(), &[(4, 9)]);
	let cand2 = l.absorb(&iteration(&[(7, 7, [0, 0], [1, 0])]));
	assert_eq!(cand2, vec![(4, 9), (7, 7)], "the withheld cell stays a candidate");
	let c2 = evidence_commit_plan(&l, &cand2, &s, &p, 2);
	assert_eq!(c2.plan.changes, vec![(4, 9, 3)]);
}

/// The split-half diagnostic: select on one half, read the other; agreeing / disagreeing / null.
#[test]
fn r2_split_half_agreement()
{
	let mut a = SplitHalfAgreement::default();
	a.add_cell([30, 20], [100, 100], 2.0); // both halves z ≥ 2, same sign: 2 tests, 2 agree
	a.add_cell([30, -5], [100, 100], 2.0); // selected on half 0 only: 1 test, disagrees
	a.add_cell([10, 10], [100, 100], 2.0); // z_half = 1: never selected
	a.add_cell([30, 0], [100, 0], 2.0); // held-out sum 0: no test, no held-out variance
	assert_eq!((a.tests, a.agree), (3, 2));
	assert_eq!((a.heldout_sum, a.heldout_sq), (20 + 30 - 5, 300));
	assert!((a.agreement() - 2.0 / 3.0).abs() < 1e-12);
	assert!(!a.signal_present(), "3 tests cannot be a signal");
	// null: independent symmetric halves → agreement ≈ 0.5, held-out z ≈ N(0, 1)
	let mut null = SplitHalfAgreement::default();
	let mut sig = SplitHalfAgreement::default();
	for i in 0..20_000u64
	{
		let g = |k: u64| (crate::counter_rng::uniform(0x5f1, i, k, 0, 0, 0) * 2.0 - 1.0) * 1000.0;
		let (s0, s1) = (g(0) as i64, g(1) as i64);
		null.add_cell([s0, s1], [111_111, 111_111], 2.0);
		sig.add_cell([s0 + 300, s1 + 300], [111_111, 111_111], 2.0);
	}
	assert!((null.agreement() - 0.5).abs() < 0.03, "null agreement {}", null.agreement());
	assert!(null.heldout_z().abs() < 4.0, "null held-out z {}", null.heldout_z());
	assert!(!null.signal_present());
	assert!(sig.signal_present(), "signal: agreement {} z {}", sig.agreement(), sig.heldout_z());
	// the ledger read is the same function over every cell
	let mut l = EvidenceLedger::new();
	l.absorb(&iteration(&[(0, 1, [30, 20], [100, 100]), (0, 2, [30, -5], [100, 100])]));
	assert_eq!(l.split_half(2.0).tests, 3);
}

/// A toy substrate with a SURVIVAL confound: per row every unit reads address row % 4 and fires
/// through the explore read; reward 1 iff unit 0 fired, and the episode ENDS the first time unit 0
/// is silent. Units 1 and 2 never matter, but the twin that lives longer (A > 0) visits them more —
/// the confound that an uncentred eligibility turns into drift when evidence accumulates.
struct SurvivalEnv<'a>
{
	store: &'a Mutex<MapStore>,
	rows: usize,
}

impl RewardEnv for SurvivalEnv<'_>
{
	fn explore_channel(&self) -> u64
	{
		13
	}

	fn rollout(&self, _episode_seed: u64, explore: ExploreRead) -> (EpisodeOutcome, RewardTrace)
	{
		let s = self.store.lock().unwrap();
		let mut tr = RewardTrace::new(3);
		let mut ret = 0.0;
		let mut lost = false;
		for r in 0..self.rows
		{
			let addr = (r % 4) as u64;
			let mut first = false;
			for n in 0..3usize
			{
				let f = explore.fired(s.read(n as u32, addr), s.mode, r as u32, n);
				first |= n == 0 && f;
				tr.visits.addrs.push(addr);
				tr.visits.fired.push(f);
			}
			tr.rewards.push(first as u8 as f32);
			ret += first as u8 as f64;
			if !first
			{
				lost = true;
				break;
			}
		}
		tr.settle();
		let decisions = tr.rewards.len() as u32;
		(EpisodeOutcome { ret, decisions, lost }, tr)
	}
}

struct LockedStore<'a>(&'a Mutex<MapStore>);

impl CellStore for LockedStore<'_>
{
	fn read(&self, unit: u32, addr: u64) -> u8
	{
		self.0.lock().unwrap().read(unit, addr)
	}

	fn write(&mut self, unit: u32, addr: u64, value: u8)
	{
		self.0.lock().unwrap().write(unit, addr, value)
	}

	fn memory_mode(&self) -> u8
	{
		self.0.lock().unwrap().mode
	}
}

struct ToyRun
{
	cells: Vec<((u32, u64), u8)>,
	ledger: Vec<((u32, u64), CellEvidence)>,
	stats: Vec<(RewardWriteStats, EvidenceStats)>,
	/// Σ over the null units' episode evidence of the UNCENTRED eligibility (2F − W) and of its square.
	uncentred: (i64, i64),
}

fn toy_run(mode: u8, start: u8, threads: usize, iterations: u64) -> ToyRun
{
	let m = Mutex::new(store(mode, start));
	let env = SurvivalEnv { store: &m, rows: 12 };
	let e = EvidenceParams { z_commit: 3.0, min_iters: 5, diag_z: 2.0, diag: true, ..DECL };
	let mut ledger = EvidenceLedger::new();
	let mut stats = Vec::new();
	let mut uncentred = (0i64, 0i64);
	for it in 0..iterations
	{
		let p = RewardWriteParams { iteration: it, seed: 0x52, n_pairs: 16, eps: 0.05, gamma: 0.9, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, threads };
		// the null units' uncentred evidence on this iteration's flights (the counterfactual R-style vote)
		let b = TwinBatch::fly(&env, &p).unwrap();
		if !b.is_flat()
		{
			for (j, (_, tr)) in b.flights.iter().enumerate()
			{
				let ep = EpisodeEvidence::from_visits(&tr.visits, &b.advs[j], b.sd, p.w_scale, p.w_max);
				for (&(n, _), &(f, w)) in &ep.cells
				{
					if n > 0
					{
						uncentred.0 += 2 * f - w;
						uncentred.1 += (2 * f - w) * (2 * f - w);
					}
				}
			}
		}
		stats.push(evidence_write_iteration(&env, &mut LockedStore(&m), &p, &e, &mut ledger).unwrap());
	}
	let mut cells: Vec<((u32, u64), u8)> = m.into_inner().unwrap().cells.into_iter().collect();
	cells.sort_unstable();
	ToyRun { cells, ledger: ledger.sorted(), stats, uncentred }
}

/// The whole R2 iteration on the survival toy: 1 vs 4 threads give identical cells, ledgers and stats
/// (both modes); the rewarded unit 0 is driven to fire; the null units do not drift although their
/// UNCENTRED evidence would (the reason R2 centres the eligibility).
#[test]
fn r2_iteration_thread_invariant_learns_and_null_units_do_not_drift()
{
	for (mode, start) in [(QUAD_WEIGHTED, EMPTY_U8), (BINARY, FALSE_U8)]
	{
		let a = toy_run(mode, start, 1, 120);
		let b = toy_run(mode, start, 4, 120);
		assert_eq!(a.cells, b.cells, "mode {mode}: threads moved the cells");
		assert_eq!(a.ledger, b.ledger, "mode {mode}: threads moved the ledger");
		assert_eq!(a.stats, b.stats, "mode {mode}: threads moved the stats");
		let cm = CellMode::of(mode);
		let changed: usize = a.stats.iter().map(|s| s.0.changed).sum();
		assert!(changed > 0, "mode {mode}: vacuous");
		// unit 0 (rewarded) ends firing on all 4 addresses
		for addr in 0..4u64
		{
			let v = a.cells.iter().find(|c| c.0 == (0, addr)).map(|c| c.1).unwrap_or(start);
			assert!(cm.fire_bit(v), "mode {mode}: unit 0 @ {addr} not firing ({v})");
			if mode == QUAD_WEIGHTED
			{
				assert_eq!(v, 3, "QUAD unit 0 @ {addr} should reach TRUE");
			}
		}
		// the null units: centred evidence stays within noise, uncentred evidence drifts
		let (s, q): (i64, u128) = a.ledger.iter().filter(|e| e.0 .0 > 0).fold((0, 0), |acc, e| (acc.0 + e.1.half_sum[0] + e.1.half_sum[1], acc.1 + e.1.half_sq[0] + e.1.half_sq[1]));
		let z_centred = s as f64 / (q as f64).sqrt();
		let z_uncentred = a.uncentred.0 as f64 / (a.uncentred.1 as f64).sqrt();
		assert!(z_centred.abs() < 4.0, "mode {mode}: centred null evidence drifted (z {z_centred:.2})");
		assert!(z_uncentred.abs() > 6.0, "mode {mode}: the survival confound should bias the uncentred vote (z {z_uncentred:.2})");
		let null_changed = a.cells.iter().filter(|c| c.0 .0 > 0 && c.1 != start).count();
		assert!(null_changed <= 2, "mode {mode}: {null_changed} of 8 null cells moved");
		// the diagnostic is reported every iteration here
		assert!(a.stats.iter().all(|s| s.1.split_half.is_some()));
	}
}

/// Zero advantage everywhere (ε = 0 on BINARY: the twins fly identically): no evidence, no change.
#[test]
fn r2_zero_advantage_leaves_ledger_and_memory()
{
	let m = Mutex::new(store(BINARY, TRUE_U8));
	let env = SurvivalEnv { store: &m, rows: 6 };
	let mut ledger = EvidenceLedger::new();
	let p = RewardWriteParams { iteration: 0, seed: 1, n_pairs: 4, eps: 0.0, gamma: 0.9, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, threads: 2 };
	let (st, ev) = evidence_write_iteration(&env, &mut LockedStore(&m), &p, &DECL, &mut ledger).unwrap();
	assert_eq!((st.adv_sd, st.changed, ev.ledger_cells), (0.0, 0, 0));
	assert!(ledger.is_empty() && m.lock().unwrap().cells.is_empty());
	assert!(EvidenceParams { min_iters: 0, ..DECL }.validate().is_err());
	assert!(EvidenceParams { z_commit: 0.0, ..DECL }.validate().is_err());
}
