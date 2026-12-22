//! WNN-15 slice a1: the BIT-IDENTITY pins of arm R across the ram_core::learn extraction
//! (docs/wnn15_learning_rule_plugs_design.md §6.3(i)).
//!
//! R-Q (QUAD_WEIGHTED) and R-B (BINARY): a fixed student seed and four reward-write iterations
//! (two uncapped, two under the D8 1 % cap), at 1 and at 4 threads. The digest covers the FULL
//! memory (every exported state and output cell, sorted) and every RwStats field after each
//! iteration. The expected values were taken on the pre-extraction tree (ctrl147-teacher-free
//! @ 82c90301f, controller ABI 91) and must never be re-pinned to make a refactor pass.

use crate::controller::WnnController;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::reward_writes::{reward_write_iteration_core, RwParams, RwStats};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const STEPS: usize = 600;
const ITERATIONS: u64 = 4;

/// FNV-1a over a stream of u64 words.
pub(crate) struct Fnv(pub(crate) u64);

impl Fnv
{
	pub(crate) fn new() -> Fnv
	{
		Fnv(0xcbf2_9ce4_8422_2325)
	}

	pub(crate) fn word(&mut self, w: u64)
	{
		for b in w.to_le_bytes()
		{
			self.0 ^= b as u64;
			self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
		}
	}
}

pub(crate) fn hash_memory(h: &mut Fnv, c: &WnnController)
{
	let (mut st, mut out) = c.export_cells();
	st.sort_unstable();
	out.sort_unstable();
	for (tag, cells) in [(1u64, &st), (2u64, &out)]
	{
		h.word(tag);
		h.word(cells.len() as u64);
		for &(n, a, v) in cells.iter()
		{
			h.word(n as u64);
			h.word(a);
			h.word(v as u64);
		}
	}
}

pub(crate) fn hash_stats(h: &mut Fnv, s: &RwStats)
{
	for f in [s.mean_return, s.mean_decisions, s.lost_frac, s.adv_sd]
	{
		h.word(f.to_bits());
	}
	for u in [s.keys, s.committed, s.changed, s.cap, s.capped]
	{
		h.word(u as u64);
	}
}

fn params(iteration: u64, threads: usize) -> RwParams
{
	let write_cap = if iteration < 2 { 1.0 } else { 0.01 };
	RwParams { iteration, seed: 0x15a1, n_ics: 3, eps: 0.25, gamma: 0.99, kappa: 4, w_scale: 4.0, w_max: 8, write_cap, steps: STEPS, tilt_rad: 10f64.to_radians(), threads }
}

/// The digest of `ITERATIONS` iterations from a fresh student in `mode`, and the cells changed.
fn run_digest(mode: u8, threads: usize) -> (u64, usize)
{
	let c = rw_student(mode, 0x15a1);
	let mut h = Fnv::new();
	let mut changed = 0usize;
	for it in 0..ITERATIONS
	{
		let st = reward_write_iteration_core(&c, &rw_cfg(), &params(it, threads)).expect("iteration");
		changed += st.changed;
		hash_stats(&mut h, &st);
		hash_memory(&mut h, &c);
	}
	(h.0, changed)
}

fn check(mode: u8, want: u64)
{
	for threads in [1usize, 4]
	{
		let (d, changed) = run_digest(mode, threads);
		eprintln!("WNN15_PIN mode={mode} threads={threads} digest={d:#018x} changed={changed}");
		assert!(changed > 0, "mode {mode}: vacuous pin — nothing committed");
		assert_eq!(d, want, "mode {mode} threads {threads}: the reward-write memory moved ({d:#018x} vs pinned {want:#018x})");
	}
}

/// R-Q: QUAD_WEIGHTED.
#[test]
fn wnn15_pin_rq_memory_bit_identical()
{
	check(QUAD_WEIGHTED, PIN_RQ);
}

/// R-B: BINARY.
#[test]
fn wnn15_pin_rb_memory_bit_identical()
{
	check(BINARY, PIN_RB);
}

// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0x6865_f819_df0d_f217
const PIN_RQ: u64 = 0xd9b3_b444_ea09_9205 /* main ABI 113: 0xb513_31a0_a706_72a3 */;
// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0x34b7_5e86_ef5b_a0ad
const PIN_RB: u64 = 0x3d6d_0397_734a_8087 /* main ABI 113: 0xfb4d_b43b_6bda_ec27 */;
