//! CTRL-170 heading arm (23/12/2026): the opt-in heading term of the R3 training reward (sf_reward.rs
//! `heading_reward`). Weight 0 is the declared R3 bit for bit (also pinned by ctrl170_r3q_fix_pins.rs and
//! ctrl170_flag_off_pins.rs, which this change must not move); a weight pays more the closer the heading is to 0.

use crate::heading_term::HeadingTerm;
use crate::bank_reward_env::BankRewardEnv;
use crate::binary_credit::BinaryCredit;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::reward_bank::{bank_write_iteration_core, bank_write_iteration_heading};
use crate::reward_writes::{teacher_free_regime, RwParams, StudentFlight};
use crate::sf_reward::{heading, heading_reward, SfEpisode, SfSample};
use ram_core::learn::{EvidenceLedger, EvidenceParams, PerturbEnv, StepEvidence};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const STEPS: usize = 600;

fn yawed(psi: f32) -> [f32; 4]
{
	[(psi / 2.0).cos(), 0.0, 0.0, (psi / 2.0).sin()]
}

#[test]
fn ctrl170_heading_of_a_quaternion()
{
	for psi in [-3.0f32, -1.0, -0.1, 0.0, 0.3, 2.5]
	{
		assert!((heading(yawed(psi)) - psi).abs() < 1e-5, "{psi}");
	}
	// a pure roll and a pure pitch carry no heading; the sign of the quaternion does not matter
	assert!(heading([0.9f32.cos(), 0.9f32.sin(), 0.0, 0.0]).abs() < 1e-6);
	assert!(heading([0.3f32.cos(), 0.0, 0.3f32.sin(), 0.0]).abs() < 1e-6);
	assert!((heading(yawed(0.7).map(|v| -v)) - 0.7).abs() < 1e-5);
}

#[test]
fn ctrl170_heading_reward_hand_values()
{
	let close = |a: f32, b: f64| (a as f64 - b).abs() < 1e-5;
	assert!(close(heading_reward(0.0, 0.0, &HeadingTerm::plain(1.0)), 5.0));
	assert!(close(heading_reward(0.5, -0.4, &HeadingTerm::plain(1.0)), 5.0 * (-0.9f64).exp()));
	assert!(close(heading_reward(0.5, 0.4, &HeadingTerm::plain(2.0)), 10.0 * (-0.9f64).exp()));
	assert_eq!(heading_reward(0.2, 0.3, &HeadingTerm::plain(0.0)), 0.0);
}

fn paid(weight: f32, psi: f32) -> f32
{
	let mut e = SfEpisode::with_terms(1.0, HeadingTerm::plain(weight), None, None, None);
	e.decision([0.0; 4]);
	e.post_step(SfSample { d: 0.1, up_z: 1.0, yaw_rate: 0.0, heading: psi, rp_rate: 0.0, lean: 0.0, unstable: false, boundary: true }).expect("paid")
}

#[test]
fn ctrl170_heading_episode_pays_the_term_only_when_armed()
{
	assert_eq!(paid(0.0, 0.0).to_bits(), paid(0.0, 2.0).to_bits());
	assert!(paid(1.0, 0.0) > paid(1.0, 0.1) && paid(1.0, 0.1) > paid(1.0, 1.0));
	assert_eq!(paid(1.0, 0.1), paid(1.0, -0.1));
	assert_eq!(paid(1.0, 0.1), paid(0.0, 0.1) + heading_reward(0.1, 0.1, &HeadingTerm::plain(1.0)));
}

/// The memory and the statistics' bits after 4 loose iterations at one heading weight (None = the declared entry point).
fn run(mode: u8, weight: Option<f32>) -> (Vec<(usize, u64, u8)>, Vec<u64>)
{
	let c = rw_student(mode, 0x1720);
	let mut ledger = EvidenceLedger::new();
	let e = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: false, step: StepEvidence::Reset };
	let mut bits = Vec::new();
	for iteration in 0..4u64
	{
		let p = RwParams { iteration, seed: 0x1720, n_ics: 3, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: STEPS, tilt_rad: 10f64.to_radians(), threads: 2 };
		let (st, _) = match weight
		{
			None => bank_write_iteration_core(&c, &rw_cfg(), &p, 0.25, &e, &mut ledger),
			Some(w) => bank_write_iteration_heading(&c, &rw_cfg(), &p, 0.25, HeadingTerm::plain(w), None, None, None, BinaryCredit::Window, &e, &mut ledger),
		}
		.expect("R3 iteration");
		bits.extend([st.mean_return.to_bits(), st.adv_sd.to_bits(), st.changed as u64]);
	}
	(c.export_cells().1, bits)
}

#[test]
fn ctrl170_heading_weight_zero_is_the_declared_r3()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		assert_eq!(run(mode, Some(0.0)), run(mode, None), "mode {mode}");
		assert_ne!(run(mode, Some(1.0)).1, run(mode, None).1, "mode {mode}: vacuous, the term changed nothing");
	}
	let err = bank_write_iteration_heading(&rw_student(BINARY, 1), &rw_cfg(), &RwParams { iteration: 0, seed: 1, n_ics: 1, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: 10, tilt_rad: 0.1, threads: 1 }, 0.25, HeadingTerm::plain(-1.0), None, None, None, BinaryCredit::Window, &EvidenceParams::DECLARED, &mut EvidenceLedger::new()).unwrap_err();
	assert!(err.contains("heading_weight"), "{err}");
}

/// The flight pays the term on every decision: the same episode's return is higher by a positive, bounded amount.
#[test]
fn ctrl170_heading_flight_pays_the_term()
{
	let c = rw_student(QUAD_WEIGHTED, 0x1721);
	let free = teacher_free_regime(&c, &rw_cfg(), STEPS).unwrap();
	let fly = |heading_w: f32| BankRewardEnv { c: &c, flight: StudentFlight { cfg: &free, tilt_rad: 10f64.to_radians(), steps: STEPS, stop_at_loss: true, heading: HeadingTerm::plain(heading_w), rate: None, near: None, lean: None }, num_out: 4 * c.levels_per_motor(), delta: 0.25, credit: BinaryCredit::Window }.rollout(11, 22, 1).0;
	let (off, on) = (fly(0.0), fly(1.0));
	assert_eq!((off.decisions, off.lost), (on.decisions, on.lost), "the reward moved the flight");
	assert!(on.ret > off.ret && on.ret - off.ret <= 5.0 * on.decisions as f64 + 1e-3);
}
