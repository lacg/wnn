//! Arm G (GA-Memory v2) pure parts: per-mode variation stays in the lattice, the universe's growth
//! and pruning are deterministic and behaviour-neutral, and a toy closed-loop substrate through the
//! whole `MemoryGa` reproduces bit for bit at 1 and 4 threads (and learns).

use super::*;
use crate::cell_mode::CellMode;
use crate::neuron_memory::{BINARY, EMPTY_U8, FALSE_U8, QUAD_WEIGHTED, TERNARY};
use rustc_hash::FxHashMap;

/// A toy closed loop whose visited addresses depend on its own cells: 4 units, state s in 0..4096;
/// at step t unit (s mod 4) reads address s; it fires when its cell reads TRUE-ish; the next state
/// is (5s + 3 + 7·fire) mod 4096. Fitness = fires over fixed starts (CRN); capture = the visited
/// cells from round-keyed starts. Genomes are scored in parallel on `threads` workers.
struct ToyLoop
{
	mode: u8,
	unwritten: u8,
	threads: usize,
	steps: usize,
}

impl ToyLoop
{
	fn fires(&self, cell: u8) -> bool
	{
		if self.mode == BINARY { cell == 1 } else { cell >= 2 }
	}

	fn cells(&self, g: &MemoryGenome, u: &AddressUniverse) -> FxHashMap<(u32, u64), u8>
	{
		let mut m = MapStore(FxHashMap::default(), self.mode);
		g.apply(u, &mut m, self.unwritten);
		m.0
	}

	/// (fires, visits) of one flight from `s0`. Fires count only on even units, so the optimum is
	/// NOT "everything TRUE" and the search has something to discover.
	fn fly(&self, cells: &FxHashMap<(u32, u64), u8>, s0: u64) -> (f64, FxHashMap<(u32, u64), u32>)
	{
		let (mut s, mut fires, mut v) = (s0 % 4096, 0.0, FxHashMap::default());
		for _ in 0..self.steps
		{
			let key = ((s % 4) as u32, s);
			*v.entry(key).or_insert(0u32) += 1;
			let f = self.fires(cells.get(&key).copied().unwrap_or(self.unwritten));
			fires += if key.0 % 2 == 0 { f as u8 as f64 } else { -(f as u8 as f64) };
			s = (5 * s + 3 + 7 * f as u64) % 4096;
		}
		(fires, v)
	}
}

struct MapStore(FxHashMap<(u32, u64), u8>, u8);

impl CellStore for MapStore
{
	fn read(&self, unit: u32, addr: u64) -> u8
	{
		self.0.get(&(unit, addr)).copied().unwrap_or(EMPTY_U8)
	}

	fn write(&mut self, unit: u32, addr: u64, value: u8)
	{
		self.0.insert((unit, addr), value);
	}

	fn memory_mode(&self) -> u8
	{
		self.1
	}
}

impl FitnessEnv for ToyLoop
{
	fn score(&self, genomes: &[&MemoryGenome], u: &AddressUniverse) -> Result<Vec<f64>, String>
	{
		map_indexed(self.threads, genomes.len(), |i| {
			let cells = self.cells(genomes[i], u);
			(0..8u64).map(|s0| self.fly(&cells, s0 * 13).0).sum::<f64>()
		})
	}

	fn capture(&self, genomes: &[&MemoryGenome], u: &AddressUniverse, round: u32) -> Result<VisitCounts, String>
	{
		let parts = map_indexed(self.threads, genomes.len() * 4, |j| {
			let cells = self.cells(genomes[j / 4], u);
			self.fly(&cells, 1000 + 17 * round as u64 + j as u64).1
		})?;
		Ok(VisitCounts::from_parts(parts))
	}
}

fn toy(mode: u8, threads: usize) -> ToyLoop
{
	let unwritten = if mode == BINARY { FALSE_U8 } else { EMPTY_U8 };
	ToyLoop { mode, unwritten, threads, steps: 40 }
}

fn params(seed: u64) -> MemoryGaParams
{
	MemoryGaParams { population: 12, elites: 3, k_init: 4.0, max_cells: 10_000, seed_random: 3, seed, ..MemoryGaParams::default() }
}

/// FNV-1a over everything a run produced.
fn digest(ga: &MemoryGa, stats: &[MemoryGaStats]) -> u64
{
	let mut h = 0xcbf2_9ce4_8422_2325u64;
	let mut word = |w: u64| {
		for b in w.to_le_bytes()
		{
			h ^= b as u64;
			h = h.wrapping_mul(0x0000_0100_0000_01b3);
		}
	};
	for &(n, a) in ga.universe().keys()
	{
		word(n as u64);
		word(a);
	}
	for g in ga.population()
	{
		for &v in &g.values
		{
			word(v as u64);
		}
	}
	for s in stats
	{
		for f in [s.best, s.mean, s.success_rate, s.mutation_survival, s.k_next]
		{
			word(f.to_bits());
		}
		word(s.universe as u64);
	}
	h
}

fn run(mode: u8, threads: usize, gens: u64) -> (u64, Vec<MemoryGaStats>)
{
	let env = toy(mode, threads);
	let mut ga = MemoryGa::seed(params(0x15a2), mode, env.unwritten, &env).expect("seed");
	let mut stats = Vec::new();
	for g in 0..gens
	{
		stats.push(ga.step(&env).expect("step"));
		if (g + 1) % 3 == 0
		{
			ga.grow_round(&env).expect("grow");
		}
	}
	(digest(&ga, &stats), stats)
}

#[test]
fn g_mutation_stays_in_lattice_per_mode()
{
	let u = {
		let mut u = AddressUniverse::new();
		let mut m = FxHashMap::default();
		for i in 0..500u64
		{
			m.insert(((i % 7) as u32, i), 1 + (i % 5) as u32);
		}
		u.grow(&VisitCounts::from_parts([m]), 0);
		u
	};
	let sampler = VisitSampler::new(&u);
	for (mode, start, hi) in [(QUAD_WEIGHTED, EMPTY_U8, 3u8), (BINARY, FALSE_U8, 1u8)]
	{
		let cm = variation_mode(mode).unwrap();
		let mut g = MemoryGenome::unwritten(u.len(), start);
		for gen in 0..200u64
		{
			let before = g.clone();
			let picks = mutate_visit_weighted(&mut g, &sampler, 32, cm, VariationKey::new(7, gen, 1));
			assert!(!picks.is_empty());
			for (i, (&b, &a)) in before.values.iter().zip(&g.values).enumerate()
			{
				assert!(a <= hi, "{cm}: cell {i} left the lattice ({a})");
				let moved = (a as i16 - b as i16).abs();
				if picks.binary_search(&i).is_err()
				{
					assert_eq!(moved, 0, "{cm}: an unpicked cell moved");
				}
				else if cm == CellMode::Binary
				{
					assert_eq!(moved, 1, "BINARY: a picked cell must flip");
				}
				else
				{
					assert!(moved <= 1, "QUAD: one lattice step at most");
				}
			}
			let c = crossover_uniform(&before, &g, VariationKey::new(7, gen, 2));
			assert!(c.values.iter().zip(before.values.iter().zip(&g.values)).all(|(&x, (&a, &b))| x == a || x == b), "crossover invented a value");
		}
		let r = random_genome(4000, cm, VariationKey::new(9, 0, 0));
		assert!(r.values.iter().all(|&v| v <= hi));
		assert!((0..=hi).all(|v| r.values.contains(&v)), "{cm}: random genome misses a lattice value");
	}
	assert!(variation_mode(TERNARY).is_err(), "TERNARY has no G operator: must be refused");
}

#[test]
fn g_visit_sampler_never_picks_unvisited_cells()
{
	let mut u = AddressUniverse::new();
	u.grow(&VisitCounts::from_parts([[((0u32, 1u64), 5u32), ((0, 2), 0), ((1, 3), 2)].into_iter().collect()]), 0);
	let s = VisitSampler::new(&u);
	for j in 0..2000u64
	{
		assert_ne!(s.pick(&VariationKey::new(1, 0, 0), j), Some(1), "a zero-visit cell was drawn");
	}
	assert_eq!(VisitSampler::new(&AddressUniverse::new()).pick(&VariationKey::new(1, 0, 0), 0), None);
}

#[test]
fn g_universe_growth_is_deterministic_and_neutral()
{
	let env = toy(QUAD_WEIGHTED, 1);
	let mut u = AddressUniverse::new();
	let empty = MemoryGenome::unwritten(0, env.unwritten);
	u.grow(&env.capture(&[&empty], &u, 0).unwrap(), 0);
	let mut g = MemoryGenome::unwritten(u.len(), env.unwritten);
	let s = VisitSampler::new(&u);
	mutate_visit_weighted(&mut g, &s, 8, CellMode::QuadWeighted, VariationKey::new(3, 0, 0));
	let before = env.score(&[&g], &u).unwrap()[0];
	// A capture split in two parts merged in either order is the same capture.
	let v = env.capture(&[&g], &u, 5).unwrap();
	let halves = |rev: bool| {
		let mut a: FxHashMap<(u32, u64), u32> = FxHashMap::default();
		let mut b: FxHashMap<(u32, u64), u32> = FxHashMap::default();
		for (i, (&k, &c)) in v.keys.iter().zip(&v.visits).enumerate()
		{
			if i % 2 == 0 { a.insert(k, c) } else { b.insert(k, c) };
		}
		if rev { VisitCounts::from_parts([b, a]) } else { VisitCounts::from_parts([a, b]) }
	};
	assert_eq!(halves(false), halves(true));
	assert_eq!(halves(false), v);
	let mut u1 = u.clone();
	let d = u1.grow(&v, 1);
	let mut u2 = u.clone();
	assert_eq!(u2.grow(&v, 1), d, "growth is a pure function");
	assert_eq!(u1, u2);
	let g1 = g.remap(&d, env.unwritten);
	for (i, &k) in u.keys().iter().enumerate()
	{
		assert_eq!(g1.values[u1.index_of(k).unwrap()], g.values[i], "remap moved a value");
	}
	assert_eq!(g1.written(env.unwritten), g.written(env.unwritten), "new cells must enter unwritten");
	assert_eq!(env.score(&[&g1], &u1).unwrap()[0].to_bits(), before.to_bits(), "growth changed behaviour");
	// Pruning: cap binds; only unwritten-everywhere cells older than keep_rounds go.
	let mut u3 = u1.clone();
	let cap = g1.written(env.unwritten) + 1;
	let p = u3.prune(cap, 10, 3, |i| g1.values[i] == env.unwritten);
	assert!(p.dropped > 0 && u3.len() >= cap);
	let g3 = g1.remap(&p, env.unwritten);
	assert_eq!(g3.written(env.unwritten), g1.written(env.unwritten), "pruning dropped a written cell");
	assert_eq!(env.score(&[&g3], &u3).unwrap()[0].to_bits(), before.to_bits(), "pruning changed behaviour");
	let mut u4 = u1.clone();
	assert!(u4.prune(cap, 1, 3, |_| true).is_identity(), "cells visited in the last keep_rounds must stay");
}

#[test]
fn g_memory_ga_thread_invariant_per_mode()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let (d1, s1) = run(mode, 1, 9);
		let (d4, _) = run(mode, 4, 9);
		eprintln!("WNN15_G_TOY mode={mode} digest={d1:#018x} best {:.1} -> {:.1} universe {} -> {}", s1[0].best, s1.last().unwrap().best, s1[0].universe, s1.last().unwrap().universe);
		assert_eq!(d1, d4, "mode {mode}: 1 vs 4 threads differ");
		assert!(s1.last().unwrap().best > s1[0].best, "mode {mode}: the toy GA did not learn");
		assert!(s1.last().unwrap().universe > s1[0].universe, "mode {mode}: the universe never grew");
		assert!(s1.iter().all(|s| s.best >= s1[0].best), "elitism: the best fell below generation 0's");
	}
}
