//! CTRL-170 arm R3 (perturbation writes) on a toy two-group substrate: the antithetic coin is
//! centred, the rewarded group's E cell is driven up and its I cell down (coherent direction by
//! construction), the null group does not drift, 1 vs 4 threads are bit-identical, and the split-half
//! diagnostic separates the signal group (held-out z ≥ 3) from the null group and from a null env.

use super::*;
use crate::cell_mode::CellMode;
use crate::counter_rng::uniform;
use crate::neuron_memory::{BINARY, EMPTY_U8, FALSE_U8, QUAD_WEIGHTED};
use rustc_hash::FxHashMap;
use std::sync::Mutex;

struct MapStore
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

/// Units 0 (E) / 1 (I) = group A, 2 (E) / 3 (I) = group B. Each group's perturbation coin per row is
/// s = ±1; the twin flies sign·s. Reward per row = 0.5 + gain·(sign·s_A) + per-twin noise; group B
/// never pays. Every unit visits address row % 4.
struct GroupEnv
{
	rows: usize,
	gain: f32,
}

const CH: u64 = 0x7e;

fn coin(seed: u64, row: usize, group: u64) -> i8
{
	if uniform(seed, row as u64, 0, CH, group, 0) < 0.5 { 1 } else { -1 }
}

impl PerturbEnv for GroupEnv
{
	fn rollout(&self, episode_seed: u64, coin_seed: u64, sign: i8) -> (EpisodeOutcome, RewardTrace)
	{
		let mut tr = RewardTrace::new(4);
		let mut ret = 0.0f64;
		for row in 0..self.rows
		{
			let (sa, sb) = (sign * coin(coin_seed, row, 0), sign * coin(coin_seed, row, 1));
			for e in [sa, -sa, sb, -sb]
			{
				tr.visits.addrs.push(row as u64 % 4);
				tr.visits.elig.push(e);
			}
			// per-twin noise (keyed by the sign too), so a null env still gives non-flat batches
			let noise = uniform(episode_seed, row as u64, (sign > 0) as u64, CH, 9, 0) as f32 - 0.5;
			let r = 0.5 + self.gain * sa as f32 + noise;
			tr.rewards.push(r);
			ret += r as f64;
		}
		tr.settle();
		(EpisodeOutcome { ret, decisions: self.rows as u32, lost: false }, tr)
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

struct Run
{
	cells: Vec<((u32, u64), u8)>,
	ledger: EvidenceLedger,
	stats: Vec<(RewardWriteStats, EvidenceStats)>,
}

fn run(mode: u8, start: u8, gain: f32, threads: usize, iterations: u64, e: &EvidenceParams) -> Run
{
	let m = Mutex::new(MapStore { cells: FxHashMap::default(), default: start, mode });
	let env = GroupEnv { rows: 10, gain };
	let mut ledger = EvidenceLedger::new();
	let mut stats = Vec::new();
	for it in 0..iterations
	{
		let p = RewardWriteParams { iteration: it, seed: 0x170, n_pairs: 16, eps: 0.0, gamma: 0.9, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, threads };
		stats.push(perturb_write_iteration(&env, &mut LockedStore(&m), &p, e, &mut ledger).unwrap());
	}
	let mut cells: Vec<((u32, u64), u8)> = m.into_inner().unwrap().cells.into_iter().collect();
	cells.sort_unstable();
	Run { cells, ledger, stats }
}

/// The split-half read restricted to `units` (the substrate-neutral diagnostic, per group).
fn split_half_of(ledger: &EvidenceLedger, units: &[u32], diag_z: f64) -> SplitHalfAgreement
{
	let mut s = SplitHalfAgreement::default();
	for ((n, _), c) in ledger.sorted()
	{
		if units.contains(&n)
		{
			s.add_cell(c.half_sum, c.half_sq, diag_z);
		}
	}
	s
}

const E: EvidenceParams = EvidenceParams { z_commit: 3.0, min_iters: 3, diag_z: 2.0, diag: true, ..EvidenceParams::DECLARED };

/// The signed eligibility of one row folds as Σ sw·e (integers), every visited cell is a key.
#[test]
fn r3_signed_episode_evidence_integer_form()
{
	let v = VisitBatch { units: 2, addrs: vec![7, 9, 7, 9], fired: vec![], elig: vec![1, -1, -1, 0] };
	// sd 1, w_scale 4: A = +1 → w 4; A = −0.5 → w 2, sign −
	let ep = SignedEpisodeEvidence::from_visits(&v, &[1.0, -0.5], 1.0, 4.0, 8);
	assert_eq!(ep.cells.get(&(0, 7)), Some(&(4 + 2)));
	assert_eq!(ep.cells.get(&(1, 9)), Some(&-4));
	assert_eq!(ep.cells.len(), 2);
	// pair 0 = episodes 0 + 1 (one sample, the sum), pair 1 = episode 2 alone (half 1)
	let it = IterationEvidence::from_signed(&[ep.clone(), ep.clone(), ep]);
	assert_eq!(it.cells[&(0, 7)].half_sum, [12, 6]);
	assert_eq!(it.cells[&(0, 7)].half_sq, [144, 36]);
}

/// Thread invariance (both modes); the rewarded group moves in the rewarded DIRECTION (E up, I down);
/// the null group does not drift; the split-half diagnostic sees the signal group and not the null.
#[test]
fn r3_iteration_thread_invariant_coherent_direction_null_group_still()
{
	for (mode, start) in [(QUAD_WEIGHTED, EMPTY_U8), (BINARY, FALSE_U8)]
	{
		let a = run(mode, start, 0.3, 1, 40, &E);
		let b = run(mode, start, 0.3, 4, 40, &E);
		assert_eq!(a.cells, b.cells, "mode {mode}: threads moved the cells");
		assert_eq!(a.ledger, b.ledger, "mode {mode}: threads moved the ledger");
		assert_eq!(a.stats, b.stats, "mode {mode}: threads moved the stats");
		let cm = CellMode::of(mode);
		let read = |unit: u32, addr: u64| a.cells.iter().find(|c| c.0 == (unit, addr)).map(|c| c.1).unwrap_or(start);
		for addr in 0..4u64
		{
			assert!(cm.fire_bit(read(0, addr)), "mode {mode}: E cell of the rewarded group @ {addr} not firing");
			assert!(!cm.fire_bit(read(1, addr)), "mode {mode}: I cell of the rewarded group @ {addr} firing");
		}
		let null_moved = a.cells.iter().filter(|c| c.0 .0 >= 2 && c.1 != start).count();
		assert!(null_moved <= 2, "mode {mode}: {null_moved} of 8 null-group cells moved (the sequential z test at min_iters 3 admits a few)");
		let sig = split_half_of(&a.ledger, &[0, 1], E.diag_z);
		let null = split_half_of(&a.ledger, &[2, 3], E.diag_z);
		assert!(sig.signal_present(), "mode {mode}: no split-half signal on the rewarded group (z {:.2}, agree {:.3})", sig.heldout_z(), sig.agreement());
		assert!(null.heldout_z() < 3.0, "mode {mode}: split-half 'signal' on the null group (z {:.2})", null.heldout_z());
	}
}

/// A null env (no group pays): the ledger's split-half read stays below the declared bar, and with a
/// min_iters guard (the declared rule's protection against repeated looks) almost nothing commits.
#[test]
fn r3_null_env_has_no_split_half_signal()
{
	let a = run(QUAD_WEIGHTED, EMPTY_U8, 0.0, 2, 40, &EvidenceParams { min_iters: 20, ..E });
	let s = a.ledger.split_half(E.diag_z);
	assert!(!s.signal_present(), "null env: split-half z {:.2} agree {:.3}", s.heldout_z(), s.agreement());
	assert!(a.cells.len() <= 2, "null env: {} cells moved", a.cells.len());
	assert!(a.stats.iter().all(|s| s.0.adv_sd > 0.0), "the toy's noise must give non-flat batches");
}

/// The twin signs: +1 for twin 0, −1 for twin 1.
#[test]
fn r3_antithetic_sign()
{
	assert_eq!((antithetic_sign(0), antithetic_sign(1)), (1, -1));
}
