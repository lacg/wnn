//! WNN-15 a2: arm G (GA-Memory v2) on the controller substrate.
//!
//!   * a seeded population + 2 generations + a growth round reproduce bit for bit at 1 and 4
//!     threads, in QUAD_WEIGHTED and BINARY (the controller FitnessEnv's capture and CPU score);
//!   * growth is behaviour-neutral on the controller: the same genome before and after a growth
//!     round materialises to the same cells and scores bit-identically on the CPU student flight
//!     AND on the Metal rollout scorer (FC_SF_REWARD);
//!   * the population scorer path (genome → controller → score_controllers_metal batch with the
//!     SimpleFlight sink) matches the CPU scorer per controller at the flights' own parity
//!     (ctrl147_metal_sf_tests' bound), and a batch row is bit-identical to the controller scored
//!     alone (batch independence: a genome's fitness does not depend on its neighbours).

use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::memory_ga_population::MemoryGaPopulation;
use ram_core::learn::MemoryGaParams;
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const STEPS: usize = 300;

fn params() -> MemoryGaParams
{
	MemoryGaParams { population: 4, elites: 1, k_init: 64.0, seed_random: 2, seed: 0x15a2, ..MemoryGaParams::default() }
}

fn population(mode: u8, threads: usize) -> MemoryGaPopulation
{
	MemoryGaPopulation::build(&rw_student(mode, 0x15a2), &rw_cfg(), params(), 2, STEPS, Some(10.0), threads).expect("population")
}

/// One generation on the CPU twin.
fn generation(p: &mut MemoryGaPopulation) -> ram_core::learn::MemoryGaStats
{
	let idx = p.ga().pending();
	let fit = p.score_cpu_core(&idx, 2, 77).expect("score");
	p.ga_mut().tell(&idx, &fit).expect("tell");
	p.ga_mut().breed().expect("breed")
}

fn digest(p: &MemoryGaPopulation, stats: &[ram_core::learn::MemoryGaStats]) -> u64
{
	let mut h = 0xcbf2_9ce4_8422_2325u64;
	let mut word = |w: u64| {
		for b in w.to_le_bytes()
		{
			h ^= b as u64;
			h = h.wrapping_mul(0x0000_0100_0000_01b3);
		}
	};
	for &(n, a) in p.ga().universe().keys()
	{
		word(n as u64);
		word(a);
	}
	for g in p.ga().population()
	{
		for &v in &g.values
		{
			word(v as u64);
		}
	}
	for s in stats
	{
		word(s.best.to_bits());
		word(s.mean.to_bits());
	}
	h
}

#[test]
fn wnn15_g_controller_thread_invariant_per_mode()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let mut out = Vec::new();
		for threads in [1usize, 4]
		{
			let mut p = population(mode, threads);
			let u0 = p.ga().universe().len();
			assert!(u0 > 0, "mode {mode}: U0 empty");
			let s = vec![generation(&mut p), generation(&mut p)];
			let (added, _) = p.grow_round_core().expect("grow");
			eprintln!("WNN15_G_CTRL mode={mode} threads={threads} U0={u0} grown+{added} best {:.2} {:.2} k {:.1}", s[0].best, s[1].best, p.ga().k());
			out.push(digest(&p, &s));
		}
		assert_eq!(out[0], out[1], "mode {mode}: 1 vs 4 threads differ");
	}
}

#[test]
fn wnn15_g_growth_neutral_on_the_controller_cpu_and_gpu()
{
	use crate::ctrl147_metal_sf_tests::{fig8, gpu, gpu_ok};
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let mut p = population(mode, 2);
		let fit = p.score_cpu_core(&p.ga().pending(), 2, 77).unwrap();
		let idx = p.ga().pending();
		p.ga_mut().tell(&idx, &fit).unwrap();
		let probe = (1..4).max_by_key(|&i| p.ga().population()[i].written(p.ga().unwritten_value())).unwrap();
		let before_cells = sorted_cells(&p.controller_of(probe));
		assert!(!before_cells.is_empty(), "vacuous: the probe genome writes nothing");
		let before_cpu = p.score_cpu_core(&[probe], 3, 91).unwrap()[0];
		let s1 = fig8(1.0);
		let before_gpu = gpu_ok().then(|| gpu(&[&p.controller_of(probe)], &s1, 5, true).2[0]);
		let (added, _) = p.grow_round_core().unwrap();
		assert!(added > 0, "mode {mode}: vacuous — the growth round added nothing");
		assert_eq!(sorted_cells(&p.controller_of(probe)), before_cells, "mode {mode}: growth changed the materialised cells");
		assert_eq!(p.score_cpu_core(&[probe], 3, 91).unwrap()[0].to_bits(), before_cpu.to_bits(), "mode {mode}: growth changed the CPU score");
		if let Some(b) = before_gpu
		{
			let a = gpu(&[&p.controller_of(probe)], &s1, 5, true).2[0];
			assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "mode {mode}: growth changed the Metal score");
		}
	}
}

fn sorted_cells(c: &crate::controller::WnnController) -> Vec<(usize, u64, u8)>
{
	let mut v = c.export_cells().1;
	v.sort_unstable();
	v
}

#[test]
fn cpu_fallback_matches_gpu_g_population()
{
	use crate::ctrl147_metal_sf_tests::{cpu_sf, fig8, gpu, gpu_ok};
	if !gpu_ok()
	{
		return;
	}
	let mut worst = 0.0f64;
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		let p = population(mode, 2);
		let cs: Vec<_> = (0..4).map(|i| p.controller_of(i)).collect();
		let refs: Vec<_> = cs.iter().collect();
		let s1 = fig8(1.0);
		let (_, _, batch, _) = gpu(&refs, &s1, 11, true);
		for (i, c) in cs.iter().enumerate()
		{
			let alone = gpu(&[c], &s1, 11, true).2[0];
			assert_eq!(batch[i].map(f64::to_bits), alone.map(f64::to_bits), "mode {mode} genome {i}: the batch moved a genome's Metal return");
			let cpu = cpu_sf(c, &s1, 11);
			assert_eq!(cpu[2], batch[i][2]);
			let rel = (cpu[0] - batch[i][0]).abs() / cpu[0].abs().max(1.0);
			worst = worst.max(rel);
			assert!(rel <= 0.02, "mode {mode} genome {i}: return cpu {} gpu {} (rel {rel:.4})", cpu[0], batch[i][0]);
			assert!((cpu[1] - batch[i][1]).abs() <= cpu[2], "mode {mode} genome {i}: decisions cpu {} gpu {}", cpu[1], batch[i][1]);
		}
		let distinct = batch.iter().map(|r| r[0].to_bits()).collect::<std::collections::BTreeSet<_>>().len();
		assert!(distinct > 1, "mode {mode}: vacuous — every genome scored the same");
	}
	eprintln!("[wnn15-g-parity] worst relative |Δ return| {worst:.2e}");
}
