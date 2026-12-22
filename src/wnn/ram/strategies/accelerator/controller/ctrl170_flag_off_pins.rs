//! CTRL-170 (ABI 103): every CTRL-170 change is ADDITIVE — with its flags off, the existing training
//! paths are BIT-IDENTICAL to the pre-CTRL-170 tree (ctrl170-teacher-free branched from main 35be4e702,
//! controller ABI 102). The pinned digests were taken on that tree, BEFORE any CTRL-170 edit, and must
//! never be re-pinned to make a CTRL-170 change pass.
//!
//!   (a) the DAgger trainer (dagger_train_inplace_with, CPU walk) on QUAD_WEIGHTED (the nudge writer) and
//!       on BINARY under the CTRL-46 vote round (the writer route 1 reuses, output_visit_write.rs): the
//!       full memory and every TrainStats per-round field;
//!   (b) arm R2 (evidence_write_iteration: the TwinBatch / IterationEvidence code R3 shares): the full
//!       memory, the ledger and every statistic over four iterations (arm R's own pins: wnn15_learn_pins.rs);
//!   (c) the greedy evaluation flight (StudentFlight, which route 1 resumes from snapshots): every return,
//!       decision count and loss flag.

use crate::controller::WnnController;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::reward_evidence::evidence_write_iteration_core;
use crate::reward_writes::{greedy_eval_core, RwParams, RwStats};
use crate::wnn15_learn_pins::{hash_memory, hash_stats, Fnv};
use ram_core::learn::{EvidenceLedger, EvidenceParams};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

fn dagger_digest(mode: u8, vote: bool) -> (u64, usize)
{
	let mut cfg = rw_cfg();
	cfg.num_rounds = 2;
	cfg.episodes_per_round = 3;
	cfg.steps_per_episode = 400;
	cfg.write_vote = vote;
	let mut c: WnnController = rw_student(mode, 0x170d);
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 0x170d, false);
	let mut h = Fnv::new();
	for f in st.iter_fitness.iter().chain(&st.iter_mean_err_deg).chain(&st.iter_stable_rate).chain(&st.iter_tilt_deg)
	{
		h.word(f.to_bits());
	}
	for u in st.iter_n_trained.iter().chain(&st.iter_cells_written)
	{
		h.word(*u as u64);
	}
	hash_memory(&mut h, &c);
	(h.0, c.export_cells().1.len())
}

fn r2_digest(mode: u8) -> u64
{
	let c = rw_student(mode, 0x170e);
	let mut ledger = EvidenceLedger::new();
	let e = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: true, ..EvidenceParams::DECLARED };
	let mut h = Fnv::new();
	for it in 0..4u64
	{
		let p = RwParams { iteration: it, seed: 0x170e, n_ics: 3, eps: 0.25, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: 600, tilt_rad: 10f64.to_radians(), threads: 2 };
		let (st, ev) = evidence_write_iteration_core(&c, &rw_cfg(), &p, &e, &mut ledger).expect("R2 iteration");
		// the pre-R3-Q-fix `committed` = committed + saturated (ctrl170_r3q_fix_pins.rs), so the pin is unchanged
		hash_stats(&mut h, &RwStats { committed: st.committed + st.saturated, ..st.clone() });
		h.word(ev.ledger_cells as u64);
		h.word(ev.candidates as u64);
		h.word(ev.max_z.to_bits());
		let s = ev.split_half.expect("diag on");
		h.word(s.tests);
		h.word(s.agree);
		h.word(s.heldout_sum as u64);
		hash_memory(&mut h, &c);
	}
	for ((n, a), ce) in ledger.sorted()
	{
		h.word(n as u64);
		h.word(a);
		h.word(ce.sum as u64);
		h.word(ce.sq as u64);
		h.word(ce.iters as u64);
	}
	h.0
}

fn greedy_digest() -> u64
{
	let c = rw_student(QUAD_WEIGHTED, 0x170f);
	let mut h = Fnv::new();
	for o in greedy_eval_core(&c, &rw_cfg(), 6, 0x170f, 800, 10f64.to_radians(), 2).expect("greedy")
	{
		h.word(o.ret.to_bits());
		h.word(o.decisions as u64);
		h.word(o.lost as u64);
	}
	h.0
}

#[test]
fn ctrl170_pin_dagger_quad_nudge_bit_identical()
{
	let (d, cells) = dagger_digest(QUAD_WEIGHTED, false);
	eprintln!("CTRL170_PIN dagger quad digest={d:#018x} cells={cells}");
	assert!(cells > 0, "vacuous pin: DAgger wrote nothing");
	assert_eq!(d, PIN_DAGGER_QUAD, "the QUAD DAgger memory moved ({d:#018x})");
}

#[test]
fn ctrl170_pin_dagger_binary_vote_bit_identical()
{
	let (d, cells) = dagger_digest(BINARY, true);
	eprintln!("CTRL170_PIN dagger binary-vote digest={d:#018x} cells={cells}");
	assert!(cells > 0, "vacuous pin: DAgger wrote nothing");
	assert_eq!(d, PIN_DAGGER_BINARY_VOTE, "the BINARY vote DAgger memory moved ({d:#018x})");
}

#[test]
fn ctrl170_pin_r2_bit_identical()
{
	for (mode, want) in [(QUAD_WEIGHTED, PIN_R2_QUAD), (BINARY, PIN_R2_BINARY)]
	{
		let d = r2_digest(mode);
		eprintln!("CTRL170_PIN r2 mode={mode} digest={d:#018x}");
		assert_eq!(d, want, "mode {mode}: the R2 memory / ledger moved ({d:#018x})");
	}
}

#[test]
fn ctrl170_pin_greedy_flight_bit_identical()
{
	let d = greedy_digest();
	eprintln!("CTRL170_PIN greedy digest={d:#018x}");
	assert_eq!(d, PIN_GREEDY, "the greedy student flight moved ({d:#018x})");
}

// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0xb892_f0bc_81be_e450
const PIN_DAGGER_QUAD: u64 = 0x1d3a_daf4_0aa7_ee5e /* ABI 116: 0x84cb_200e_5f6a_92ed */;
// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0xab52_2e6b_329b_8d8b
const PIN_DAGGER_BINARY_VOTE: u64 = 0x0a60_7e12_896e_b8e1 /* ABI 116: 0x9221_f3d3_0608_ca8d */;
// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0xf24e_3cd1_fd09_e2e7
const PIN_R2_QUAD: u64 = 0xf14b_d8d9_c51d_14c8 /* main ABI 113: 0xc349_53f1_20d5_2109 */;
// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0x916a_57dc_a998_29a9
const PIN_R2_BINARY: u64 = 0x4256_4c99_e91e_1791 /* main ABI 113: 0x4118_5bb8_5764_d42d */;
// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0x2a9b_fe9d_6265_14c9
const PIN_GREEDY: u64 = 0x86ac_476b_59a9_b9ba /* main ABI 113: 0x03fe_ca77_a1ea_f6d0 */;
