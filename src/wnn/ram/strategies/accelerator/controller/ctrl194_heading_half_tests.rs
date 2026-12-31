//! CTRL-194: the heading term with its half-anchor (heading_term.rs). Half 0 is the first form bit for bit; the anchored curve
//! is the shared half_life_shape.rs one, worth 1 at 0, half at the anchor, the same on both sides, and steeper near 0.

use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::binary_credit::BinaryCredit;
use crate::heading_term::HeadingTerm;
use crate::reward_bank::bank_write_iteration_heading;
use crate::reward_writes::RwParams;
use crate::sf_reward::{heading_reward, SfEpisode, SfSample};
use ram_core::learn::{EvidenceLedger, EvidenceParams, StepEvidence};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const HALF: f32 = 0.17453293; // 10 deg

fn sharp() -> HeadingTerm
{
	HeadingTerm::new(3.0, HALF).unwrap()
}

#[test]
fn ctrl194_hand_values()
{
	let close = |a: f32, b: f64| (a as f64 - b).abs() < 2e-5;
	let deg = |d: f32| d.to_radians();
	assert!(close(heading_reward(0.0, 0.0, &sharp()), 15.0));
	assert!(close(heading_reward(0.0, deg(10.0), &sharp()), 7.5));
	assert!(close(heading_reward(0.0, deg(-20.0), &sharp()), 3.75));
	assert!(close(heading_reward(0.5, deg(5.0), &sharp()), 15.0 * (-0.5f64).exp() * 0.5f64.sqrt()));
	assert_eq!(heading_reward(0.1, f32::NAN, &sharp()), 0.0);
	// near 0 it separates better from good about four times as well as the first form
	let gain = |t: &HeadingTerm| heading_reward(0.0, deg(0.5), t) - heading_reward(0.0, deg(1.0), t);
	let ratio = gain(&sharp()) / gain(&HeadingTerm::plain(3.0));
	assert!((3.6..4.0).contains(&ratio), "{ratio}");
}

#[test]
fn ctrl194_refusals_and_the_default()
{
	for (w, h, what) in [(3.0, -0.1, "heading_half"), (3.0, f32::NAN, "heading_half"), (3.0, f32::INFINITY, "heading_half"), (0.0, 0.1, "heading_half"), (-1.0, 0.0, "heading_weight"), (f32::NAN, 0.0, "heading_weight")]
	{
		let err = HeadingTerm::new(w, h).unwrap_err();
		assert!(err.contains(what), "{w} {h}: {err}");
	}
	for psi in [0.0f32, 0.01, -0.3, 2.0]
	{
		assert_eq!(heading_reward(0.2, psi, &HeadingTerm::new(3.0, 0.0).unwrap()).to_bits(), heading_reward(0.2, psi, &HeadingTerm::plain(3.0)).to_bits());
	}
}

#[test]
fn ctrl194_episode_pays_the_anchored_term()
{
	let paid = |t: HeadingTerm| {
		let mut e = SfEpisode::with_terms(1.0, t, None, None, None);
		e.decision([0.0; 4]);
		e.post_step(SfSample { d: 0.1, up_z: 1.0, yaw_rate: 0.0, heading: 0.1, rp_rate: 0.0, lean: 0.0, unstable: false, boundary: true }).expect("paid")
	};
	assert_eq!(paid(sharp()), paid(HeadingTerm::OFF) + heading_reward(0.1, 0.1, &sharp()));
}

/// The memory and the statistics' bits after 4 loose iterations.
fn run(mode: u8, heading: HeadingTerm) -> (Vec<(usize, u64, u8)>, Vec<u64>)
{
	let c = rw_student(mode, 0x1940);
	let mut ledger = EvidenceLedger::new();
	let e = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: false, step: StepEvidence::Reset };
	let mut bits = Vec::new();
	for iteration in 0..4u64
	{
		let p = RwParams { iteration, seed: 0x1940, n_ics: 3, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: 600, tilt_rad: 10f64.to_radians(), threads: 2 };
		let (st, _) = bank_write_iteration_heading(&c, &rw_cfg(), &p, 0.25, heading, None, None, None, BinaryCredit::Window, &e, &mut ledger).expect("R3 iteration");
		bits.extend([st.mean_return.to_bits(), st.adv_sd.to_bits(), st.changed as u64]);
	}
	(c.export_cells().1, bits)
}

#[test]
fn ctrl194_half_zero_trains_the_same_memory_and_a_half_does_not()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		assert_eq!(run(mode, HeadingTerm::new(3.0, 0.0).unwrap()), run(mode, HeadingTerm::plain(3.0)), "mode {mode}");
		assert_ne!(run(mode, sharp()).1, run(mode, HeadingTerm::plain(3.0)).1, "mode {mode}: vacuous, the curve changed nothing");
	}
}
