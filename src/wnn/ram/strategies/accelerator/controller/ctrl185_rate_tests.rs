//! CTRL-185 (26/12/2026): the opt-in roll/pitch-rate term of the R3 training reward (sf_reward.rs `rate_reward`). Weight 0
//! is the declared R3 bit for bit, with and without the heading term; a weight pays more the lower the rate; the curve is
//! the GA fitness's (ram_core half_life_shape.rs), not a second formula.

use crate::heading_term::HeadingTerm;
use crate::bank_reward_env::BankRewardEnv;
use crate::binary_credit::BinaryCredit;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::rate_term::{RateAgainst, RateTerm};
use crate::reward_bank::bank_write_iteration_heading;
use crate::reward_writes::{teacher_free_regime, RwParams, StudentFlight};
use crate::sf_reward::{heading_reward, rate_reward, roll_pitch_rate, SfEpisode, SfSample};
use ram_core::fitness::desirability_combine_flat;
use ram_core::learn::{EvidenceLedger, EvidenceParams, PerturbEnv, StepEvidence};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const STEPS: usize = 600;

fn term(weight: f32, half: f32) -> Option<RateTerm>
{
	RateTerm::new(weight, half, RateAgainst::Rest).expect("a valid term")
}

#[test]
fn ctrl185_rate_reward_hand_values()
{
	let close = |a: f32, b: f64| (a as f64 - b).abs() < 1e-5;
	let t = term(1.0, 0.35).unwrap();
	assert_eq!(rate_reward(0.0, 0.0, &t), 5.0);
	assert!(close(rate_reward(0.0, 0.35, &t), 2.5) && close(rate_reward(0.0, 0.70, &t), 1.25));
	assert!(close(rate_reward(0.5, 0.175, &term(2.0, 0.35).unwrap()), 10.0 * (-0.5f64).exp() * 0.5f64.sqrt()));
	// bounded: a tumble earns (almost) nothing and is never charged; a non-finite rate earns nothing
	assert!(rate_reward(0.0, 1e6, &t) >= 0.0 && rate_reward(0.0, 1e6, &t) < 1e-5);
	assert_eq!((rate_reward(0.0, f32::NAN, &t), rate_reward(0.0, f32::INFINITY, &t)), (0.0, 0.0));
	// the yaw rate is not in it
	assert_eq!((roll_pitch_rate([3.0, -4.0, 9.0]), roll_pitch_rate([0.0, 0.0, 9.0])), (5.0, 0.0));
}

/// The reward's curve is the GA fitness's: 2^(−score) of a one-column desirability at the same anchor.
#[test]
fn ctrl185_the_curve_is_the_ga_fitness_curve()
{
	let t = term(1.0, 0.35).unwrap();
	for i in 0..=200
	{
		let rate = i as f64 * 0.02;
		let ga = (-desirability_combine_flat(&[rate], 1, &[1.0], &["exp"], &[0.35]).unwrap()[0]).exp2();
		let r3 = rate_reward(0.0, rate as f32, &t) as f64 / 5.0;
		assert!((r3 - ga).abs() <= 1e-5 * ga, "rate {rate}: R3 {r3}, GA {ga}");
	}
}

#[test]
fn ctrl185_rate_term_refusals()
{
	assert!(RateTerm::new(0.0, 0.0, RateAgainst::Rest).unwrap().is_none() && RateTerm::new(0.0, f32::NAN, RateAgainst::Rest).unwrap().is_none());
	for (w, h, what) in [(1.0, 0.0, "rate_half"), (1.0, -1.0, "rate_half"), (1.0, f32::NAN, "rate_half"), (1.0, f32::INFINITY, "rate_half"), (-1.0, 0.35, "rate_weight"), (f32::NAN, 0.35, "rate_weight")]
	{
		let err = RateTerm::new(w, h, RateAgainst::Rest).unwrap_err();
		assert!(err.contains(what), "{w} {h}: {err}");
	}
}

fn paid(heading_w: f32, rate: Option<RateTerm>, rp_rate: f32) -> f32
{
	let mut e = SfEpisode::with_terms(1.0, HeadingTerm::plain(heading_w), rate, None, None);
	e.decision([0.0; 4]);
	e.post_step(SfSample { d: 0.1, up_z: 1.0, yaw_rate: 0.0, heading: 0.2, rp_rate, lean: 0.0, unstable: false, boundary: true }).expect("paid")
}

#[test]
fn ctrl185_rate_episode_pays_the_term_only_when_armed()
{
	assert_eq!(paid(0.0, None, 0.0).to_bits(), paid(0.0, None, 3.0).to_bits());
	let t = term(1.0, 0.35);
	assert!(paid(0.0, t, 0.0) > paid(0.0, t, 0.1) && paid(0.0, t, 0.1) > paid(0.0, t, 1.0) && paid(0.0, t, 1.0) > paid(0.0, None, 1.0));
	assert_eq!(paid(0.0, t, 0.3), paid(0.0, None, 0.3) + rate_reward(0.1, 0.3, &t.unwrap()));
	// beside the heading term: both are added
	assert_eq!(paid(3.0, t, 0.3), paid(0.0, None, 0.3) + heading_reward(0.1, 0.2, &HeadingTerm::plain(3.0)) + rate_reward(0.1, 0.3, &t.unwrap()));
}

/// The memory and the statistics' bits after 4 loose iterations.
fn run(mode: u8, heading_w: f32, rate: Option<RateTerm>) -> (Vec<(usize, u64, u8)>, Vec<u64>)
{
	let c = rw_student(mode, 0x1850);
	let mut ledger = EvidenceLedger::new();
	let e = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: false, step: StepEvidence::Reset };
	let mut bits = Vec::new();
	for iteration in 0..4u64
	{
		let p = RwParams { iteration, seed: 0x1850, n_ics: 3, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: STEPS, tilt_rad: 10f64.to_radians(), threads: 2 };
		let (st, _) = bank_write_iteration_heading(&c, &rw_cfg(), &p, 0.25, HeadingTerm::plain(heading_w), rate, None, None, BinaryCredit::Window, &e, &mut ledger).expect("R3 iteration");
		bits.extend([st.mean_return.to_bits(), st.adv_sd.to_bits(), st.changed as u64]);
	}
	(c.export_cells().1, bits)
}

#[test]
fn ctrl185_rate_weight_zero_is_the_reward_without_it()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		for heading_w in [0.0, 3.0]
		{
			assert_eq!(run(mode, heading_w, term(0.0, 0.35)), run(mode, heading_w, None), "mode {mode} heading {heading_w}");
			assert_ne!(run(mode, heading_w, term(1.0, 0.35)).1, run(mode, heading_w, None).1, "mode {mode}: vacuous, the term changed nothing");
		}
	}
}

/// The flight pays the term and is not moved by it: same decisions, a higher and bounded return.
#[test]
fn ctrl185_rate_flight_pays_the_term()
{
	let c = rw_student(QUAD_WEIGHTED, 0x1851);
	let free = teacher_free_regime(&c, &rw_cfg(), STEPS).unwrap();
	let fly = |rate| BankRewardEnv { c: &c, flight: StudentFlight { cfg: &free, tilt_rad: 10f64.to_radians(), steps: STEPS, stop_at_loss: true, heading: HeadingTerm::OFF, rate, near: None, lean: None }, num_out: 4 * c.levels_per_motor(), delta: 0.25, credit: BinaryCredit::Window }.rollout(11, 22, 1).0;
	let (off, on) = (fly(None), fly(term(1.0, 0.35)));
	assert_eq!((off.decisions, off.lost), (on.decisions, on.lost), "the reward moved the flight");
	assert!(on.ret > off.ret && on.ret - off.ret <= 5.0 * on.decisions as f64 + 1e-3);
}
