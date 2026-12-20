//! The reward-write rule's pure parts (moved with the rule from controller/ctrl147_tests.rs,
//! WNN-15 a1): the write rule in both modes, the credit, the toy bandit, the D8 cap, and a toy
//! substrate through the whole `reward_write_iteration` (thread invariance).

use super::*;
use crate::cell_mode::CellMode;
use crate::neuron_memory::{BINARY, EMPTY_U8, FALSE_U8, QUAD_WEIGHTED, TERNARY, TRUE_U8};
use rustc_hash::FxHashMap;
use std::sync::Mutex;

/// A map-backed cell store; unwritten cells read as `default`.
struct MapStore
{
	cells: FxHashMap<(u32, u64), u8>,
	default: u8,
	mode: u8,
}

impl MapStore
{
	fn new(mode: u8, default: u8) -> MapStore
	{
		MapStore { cells: FxHashMap::default(), default, mode }
	}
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

fn commit(cell: u8, net: i64, kappa: i64, mode: u8) -> Option<u8>
{
	CellMode::of(mode).signed_commit(cell, net, kappa)
}

/// (a) The write rule, both modes.
#[test]
fn learn_write_rule_both_modes()
{
	// hysteresis: |net| < κ commits nothing
	assert_eq!(commit(2, 7, 8, QUAD_WEIGHTED), None);
	assert_eq!(commit(0, -7, 8, BINARY), None);
	// QUAD: ONE lattice step toward sign(net), saturating
	assert_eq!(commit(2, 8, 8, QUAD_WEIGHTED), Some(3));
	assert_eq!(commit(3, 100, 8, QUAD_WEIGHTED), Some(3));
	assert_eq!(commit(2, -8, 8, QUAD_WEIGHTED), Some(1));
	assert_eq!(commit(1, -9, 8, QUAD_WEIGHTED), Some(0));
	assert_eq!(commit(0, -9, 8, QUAD_WEIGHTED), Some(0));
	// BINARY: the 1-bit OVERWRITE to sign(net)
	assert_eq!(commit(0, 8, 8, BINARY), Some(TRUE_U8));
	assert_eq!(commit(TRUE_U8, -8, 8, BINARY), Some(FALSE_U8));
	// weights: round(w_scale·|A|), clamped to w_max
	assert_eq!(vote_weight(0.1, 4.0, 8), 0);
	assert_eq!(vote_weight(-1.0, 4.0, 8), 4);
	assert_eq!(vote_weight(9.0, 4.0, 8), 8);
	// the tally's sign: A > 0 reinforces the fired bit, A < 0 its negation
	let v = VisitBatch { units: 2, addrs: vec![7, 9, 7, 9], fired: vec![true, false, true, false], elig: vec![] };
	let mut t = RewardTally::new();
	t.add(&v, &[1.0, -1.0], 1.0, 4.0, 8);
	// decision 0 (A = +1): n0@7 fired → +4, n1@9 not fired → −4; decision 1 (A = −1): n0@7 fired → −4,
	// n1@9 not fired → +4. Net 0 on both: opposite evidence cancels exactly.
	assert_eq!((t.net(0, 7), t.net(1, 9)), (Some(0), Some(0)));
	let mut t2 = RewardTally::new();
	t2.add(&v, &[2.0, 2.0], 1.0, 4.0, 8);
	assert_eq!((t2.net(0, 7), t2.net(1, 9)), (Some(16), Some(-16)), "A > 0 twice: toward fired (+8 +8) / not fired (−8 −8)");
	// returns and twin advantages
	assert_eq!(discounted_returns(&[1.0, 1.0, 1.0], 0.5), vec![1.75, 1.5, 1.0]);
	let (a, b) = twin_advantages(&[3.0, 2.0, 1.0], &[1.0]);
	assert_eq!((a, b), (vec![2.0, 2.0, 1.0], vec![-2.0]));
	assert_eq!(batch_sd(&[vec![1.0, -1.0], vec![1.0, -1.0]]), 1.0);
}

/// (b) The explore read: BINARY ε = 0 is the greedy fire bit; QUAD fires with the cell's weight;
/// only QUAD_WEIGHTED / BINARY and ε ∈ [0, 0.5] are accepted.
#[test]
fn learn_explore_read()
{
	let x = ExploreRead { eps: 0.0, seed: 3, channel: 13 };
	for row in 0..64u32
	{
		assert!(x.fired(TRUE_U8, BINARY, row, 5));
		assert!(!x.fired(FALSE_U8, BINARY, row, 5));
	}
	let n = 40_000u32;
	let rate = (0..n).filter(|&r| x.fired(2, QUAD_WEIGHTED, r, 1)).count() as f64 / n as f64;
	assert!((rate - 0.75).abs() < 0.01, "WEAK_TRUE fire rate {rate}");
	assert!(ExploreRead { eps: 0.6, seed: 0, channel: 13 }.validate(QUAD_WEIGHTED).is_err());
	assert!(ExploreRead { eps: 0.1, seed: 0, channel: 13 }.validate(TERNARY).is_err());
	assert!(ExploreRead { eps: 0.1, seed: 0, channel: 13 }.validate(BINARY).is_ok());
}

/// (c) The toy bandit: 1 unit, 1 address, reward 1 iff it fires. Twins, the batch-SD
/// normalisation, the tally and the commit rule; both modes converge to TRUE.
#[test]
fn learn_toy_bandit_converges_to_true()
{
	for (mode, start, want) in [(QUAD_WEIGHTED, EMPTY_U8, 3u8), (BINARY, FALSE_U8, TRUE_U8)]
	{
		let mut cell = start;
		let mut hit = None;
		for it in 0..200u32
		{
			let fire = |k: u64| ExploreRead { eps: 0.25, seed: 0xB4D17 ^ k, channel: 13 }.fired(cell, mode, it, 0);
			let (fa, fb) = (fire(1), fire(2));
			let (ra, rb) = (fa as u8 as f32, fb as u8 as f32);
			let (aa, ab) = twin_advantages(&discounted_returns(&[ra], 0.99), &discounted_returns(&[rb], 0.99));
			let all = [aa[0], ab[0]];
			let sd = ((all[0] * all[0] + all[1] * all[1]) / 2.0 - ((all[0] + all[1]) / 2.0).powi(2)).sqrt();
			if !(sd > 0.0)
			{
				continue;
			}
			let mut t = RewardTally::new();
			t.add(&VisitBatch { units: 1, addrs: vec![0], fired: vec![fa], elig: vec![] }, &aa, sd, 4.0, 8);
			t.add(&VisitBatch { units: 1, addrs: vec![0], fired: vec![fb], elig: vec![] }, &ab, sd, 4.0, 8);
			if let Some(v) = commit(cell, t.net(0, 0).unwrap(), 8, mode)
			{
				cell = v;
			}
			if cell == want && hit.is_none()
			{
				hit = Some(it);
			}
		}
		assert_eq!(cell, want, "mode {mode}: the bandit did not converge to TRUE (cell {cell})");
		assert!(hit.is_some_and(|h| h < 100), "mode {mode}: converged too late ({hit:?})");
	}
}

/// (d) D8: the write cap — binds / does not bind, deterministic ranking, both modes.
#[test]
fn learn_write_cap_binds_deterministically_both_modes()
{
	for (mode, cur) in [(QUAD_WEIGHTED, EMPTY_U8), (BINARY, FALSE_U8)]
	{
		let mut items: Vec<((u32, u64), i64)> = Vec::new();
		// 6 cells over κ = 8 (nets 20, -20, 30, 9, 9, 8 — every one a change from `cur` except BINARY's negatives),
		// 194 visited below κ: 200 visited ⇒ the 1 % cap is 2.
		for (k, net) in [((3, 1), 20i64), ((1, 2), -20), ((2, 5), 30), ((0, 9), 9), ((0, 4), 9), ((5, 5), 8)]
		{
			items.push((k, net));
		}
		for i in 0..194u64
		{
			items.push(((7, 1000 + i), (i % 7) as i64 - 3));
		}
		let mut t = RewardTally::new();
		for &((n, a), net) in &items
		{
			t.insert(n, a, net);
		}
		assert_eq!(write_cap_cells(t.len(), 0.01), 2);
		let store = MapStore::new(mode, cur);
		let all = commit_plan(&t, &store, 8, usize::MAX);
		assert_eq!(all.committed, 6);
		assert_eq!(all.withheld, 0, "an unbinding cap withheld a change");
		let plan = commit_plan(&t, &store, 8, 2);
		assert_eq!(plan.changes.len(), 2);
		assert_eq!(plan.withheld, all.changes.len() - 2);
		// largest |net| first, ties by (unit, address): 30 @ (2,5), then 20 @ (1,2) before 20 @ (3,1)
		let keys: Vec<(u32, u64)> = plan.changes.iter().map(|p| (p.0, p.1)).collect();
		let want = if mode == BINARY { vec![(2, 5), (3, 1)] } else { vec![(2, 5), (1, 2)] }; // BINARY: −20 on FALSE is no change
		assert_eq!(keys, want, "mode {mode}");
		// insertion order cannot move the plan
		let mut t2 = RewardTally::new();
		for &((n, a), net) in items.iter().rev()
		{
			t2.insert(n, a, net);
		}
		assert_eq!(commit_plan(&t2, &store, 8, 2), plan);
		// apply writes exactly the plan
		let mut s = MapStore::new(mode, cur);
		plan.apply(&mut s);
		assert_eq!(s.cells.len(), 2);
		assert!(plan.changes.iter().all(|&(n, a, v)| s.read(n, a) == v));
	}
}

/// A toy substrate: `units` units read address = (episode draw + row) mod 8; reward 1 per row iff
/// unit 0 fired. Reads the frozen store under a lock (the rule never writes during rollouts).
struct ToyEnv<'a>
{
	store: &'a Mutex<MapStore>,
	units: usize,
	rows: usize,
}

impl RewardEnv for ToyEnv<'_>
{
	fn explore_channel(&self) -> u64
	{
		13
	}

	fn rollout(&self, episode_seed: u64, explore: ExploreRead) -> (EpisodeOutcome, RewardTrace)
	{
		let s = self.store.lock().unwrap();
		let mut tr = RewardTrace::new(self.units);
		let mut ret = 0.0f64;
		for r in 0..self.rows
		{
			let mut first = false;
			for n in 0..self.units
			{
				let addr = (episode_seed.wrapping_add(r as u64)) % 8;
				let f = explore.fired(s.read(n as u32, addr), s.mode, r as u32, n);
				first |= n == 0 && f;
				tr.visits.addrs.push(addr);
				tr.visits.fired.push(f);
			}
			tr.rewards.push(first as u8 as f32);
			ret += first as u8 as f64;
		}
		tr.settle();
		(EpisodeOutcome { ret, decisions: self.rows as u32, lost: false }, tr)
	}
}

/// Lock-forwarding store over the same map the env reads.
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

fn toy_run(mode: u8, start: u8, threads: usize) -> (Vec<((u32, u64), u8)>, Vec<RewardWriteStats>)
{
	let m = Mutex::new(MapStore::new(mode, start));
	let env = ToyEnv { store: &m, units: 3, rows: 6 };
	let mut stats = Vec::new();
	for it in 0..6u64
	{
		let p = RewardWriteParams { iteration: it, seed: 0x15, n_pairs: 8, eps: 0.25, gamma: 0.9, kappa: 2, w_scale: 4.0, w_max: 8, write_cap: 1.0, threads };
		stats.push(reward_write_iteration(&env, &mut LockedStore(&m), &p).unwrap());
	}
	let mut cells: Vec<((u32, u64), u8)> = m.into_inner().unwrap().cells.into_iter().collect();
	cells.sort_unstable();
	(cells, stats)
}

/// (e) The whole iteration on a toy substrate: 1 vs 4 threads commit identical cells and stats,
/// and the rewarded unit 0 is pushed toward firing.
#[test]
fn learn_iteration_is_thread_invariant_on_a_toy_substrate()
{
	// QUAD starts at WEAK_FALSE (1): not firing, so a fire bit on unit 0 is the rule's doing
	for (mode, start) in [(QUAD_WEIGHTED, 1u8), (BINARY, FALSE_U8)]
	{
		let (c1, s1) = toy_run(mode, start, 1);
		let (c4, s4) = toy_run(mode, start, 4);
		assert_eq!(c1, c4, "mode {mode}: threads moved the cells");
		assert_eq!(s1, s4, "mode {mode}: threads moved the stats");
		assert!(s1.iter().map(|s| s.changed).sum::<usize>() > 0, "mode {mode}: vacuous");
		let cm = CellMode::of(mode);
		let unit0_fire = c1.iter().filter(|((n, _), v)| *n == 0 && cm.fire_bit(*v)).count();
		assert!(unit0_fire > 0, "mode {mode}: the rewarded unit never moved toward firing: {c1:?}");
	}
}
