//! CTRL-170 R3-Q fix (branch ctrl170-r3q-fix): the QUAD eligibility / saturated-count / step-evidence
//! changes are QUAD-only by construction — with them, the BINARY R3 path, the R2 / R2L rule (pinned in
//! ctrl170_flag_off_pins.rs) and route 1 (RPI, both modes) are BIT-IDENTICAL to main e0622ccb5
//! (controller ABI 109). The digests below were taken on that tree BEFORE any edit of this fix and
//! must never be re-pinned to make the fix pass.
//!
//! The fix splits the old `committed` count (passed the z test, changed OR already at the target) into
//! `committed` (passed and would change) + `saturated` (passed, already at the target); the digests
//! hash their SUM, which is exactly the old count, so the pins still cover it.
//! RE-PINNED 21/12/2026 CTRL-173 (ABI 114): CPU and Metal now run the same strict f32 arithmetic (det euler in the
//! legacy PID / allocator, f32 per-episode accumulation in the kernel's order), so these digests moved; each moved value
//! keeps the main-ABI-113 value beside it as `/* main ABI 113: … */`.

use crate::controller::WnnController;
use crate::ctrl147_tests::{rw_cfg, rw_student, rw_student_levels};
use crate::reward_bank::bank_write_iteration_core;
use crate::reward_writes::{RwParams, RwStats};
use crate::rollout_improvement::rollout_improvement_round_core;
use crate::rpi_params::RpiParams;
use crate::wnn15_learn_pins::{hash_memory, Fnv};
use ram_core::learn::{EvidenceLedger, EvidenceParams, EvidenceStats};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};
use ram_core::vote_share::VoteShare;

/// The R3 statistics with the pre-fix `committed` (passed the test: changed or already at the target).
pub(crate) fn hash_r3_stats(h: &mut Fnv, s: &RwStats, ev: &EvidenceStats)
{
	for f in [s.mean_return, s.mean_decisions, s.lost_frac, s.adv_sd, ev.max_z]
	{
		h.word(f.to_bits());
	}
	for u in [s.keys, s.committed + s.saturated, s.changed, s.cap, s.capped, ev.ledger_cells, ev.candidates]
	{
		h.word(u as u64);
	}
}

fn r3_binary_digest() -> u64
{
	let c: WnnController = rw_student(BINARY, 0x1710);
	let mut ledger = EvidenceLedger::new();
	let e = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: false, step: ram_core::learn::StepEvidence::Reset };
	let mut h = Fnv::new();
	for it in 0..4u64
	{
		let p = RwParams { iteration: it, seed: 0x1710, n_ics: 3, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: 600, tilt_rad: 10f64.to_radians(), threads: 2 };
		let (st, ev) = bank_write_iteration_core(&c, &rw_cfg(), &p, 0.25, &e, &mut ledger).expect("R3 iteration");
		hash_r3_stats(&mut h, &st, &ev);
		hash_memory(&mut h, &c);
	}
	for ((n, a), ce) in ledger.sorted()
	{
		for w in [n as u64, a, ce.sum as u64, ce.sq as u64, ce.iters as u64]
		{
			h.word(w);
		}
	}
	h.0
}

fn rpi_digest(mode: u8, vote: Option<VoteShare>) -> u64
{
	let mut c = rw_student_levels(mode, 0x1711, 32);
	let mut h = Fnv::new();
	for round in 0..3u64
	{
		let p = RpiParams { round, seed: 0x1711, points: 16, delta: 0.0625, hold: 30, horizon: 30, draws: 2, dead_band: 0.0, steps: 400, tilt_rad: 35f64.to_radians(), threads: 2, write_all_banks: false };
		let st = rollout_improvement_round_core(&mut c, &rw_cfg(), &p, vote).expect("round");
		for b in format!("{st:?}").bytes()
		{
			h.word(b as u64);
		}
		hash_memory(&mut h, &c);
	}
	h.0
}

#[test]
fn ctrl170_r3q_fix_pin_r3_binary_bit_identical()
{
	let d = r3_binary_digest();
	eprintln!("CTRL170_R3Q_PIN r3 binary digest={d:#018x}");
	assert_eq!(d, PIN_R3_BINARY, "the BINARY R3 memory / ledger / statistics moved ({d:#018x})");
}

#[test]
fn ctrl170_r3q_fix_pin_rpi_bit_identical()
{
	for (mode, vote, want) in [(QUAD_WEIGHTED, None, PIN_RPI_QUAD), (BINARY, Some(VoteShare::MAJORITY), PIN_RPI_BINARY)]
	{
		let d = rpi_digest(mode, vote);
		eprintln!("CTRL170_R3Q_PIN rpi mode={mode} digest={d:#018x}");
		assert_eq!(d, want, "mode {mode}: route 1 moved ({d:#018x})");
	}
}

const PIN_R3_BINARY: u64 = 0x5a11_409c_667f_f88c /* main ABI 113: 0x3665_6c62_ac6c_3a33 */;
const PIN_RPI_QUAD: u64 = 0x0668_b0ef_f407_9aef /* main ABI 113: 0xc7a7_ef16_f4c6_6e88 */;
const PIN_RPI_BINARY: u64 = 0x9109_f9c1_98c5_40ec /* main ABI 113: 0x490f_06c5_3949_bf0e */;
