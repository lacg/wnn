//! CTRL-209: the near-path term (near_term.rs, sf_reward.rs `near_reward`). Weight 0 is no term, bit for bit; with a weight it pays 5·weight on
//! the path and half of that (times the position gate) at the anchor, never below 0, and the scorers' SimpleFlight return never carries it.

use crate::binary_credit::BinaryCredit;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::heading_term::HeadingTerm;
use crate::near_term::NearTerm;
use crate::reward_bank::{bank_write_iteration_core, bank_write_iteration_heading};
use crate::reward_writes::RwParams;
use crate::sf_reward::{near_reward, sf_reward, SfEpisode, SfSample};
use ram_core::learn::{EvidenceLedger, EvidenceParams, StepEvidence};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const HALF: f32 = 0.08;

fn term() -> NearTerm
{
	NearTerm::new(1.0, HALF).unwrap().expect("a weight")
}

#[test]
fn ctrl209_hand_values_and_bounds()
{
	let close = |a: f32, b: f64| (a as f64 - b).abs() < 2e-5;
	assert_eq!(near_reward(0.0, &term()), 5.0);
	assert!(close(near_reward(0.08, &term()), 2.5 * (-0.08f64).exp()) && close(near_reward(0.16, &term()), 1.25 * (-0.16f64).exp()));
	assert!(close(near_reward(0.04, &NearTerm::new(2.0, HALF).unwrap().unwrap()), 10.0 * (-0.04f64).exp() * 0.5f64.sqrt()));
	assert_eq!((near_reward(f32::NAN, &term()), near_reward(f32::INFINITY, &term())), (0.0, 0.0));
	let mut last = f32::INFINITY;
	for i in 0..=2000
	{
		let r = near_reward(i as f32 * 1e-3, &term());
		assert!((0.0..=5.0).contains(&r) && r < last, "d {} mm: {r}", i);
		last = r;
	}
	assert!(near_reward(1.0, &term()) < 5e-4, "at the loss of track it pays nothing worth staying for");
}

#[test]
fn ctrl209_refusals_and_off()
{
	assert!(NearTerm::new(0.0, 0.0).unwrap().is_none());
	for (w, h, what) in [(-1.0, 0.08, "near_weight"), (f32::NAN, 0.08, "near_weight"), (1.0, 0.0, "near_half"), (1.0, -0.1, "near_half"), (1.0, f32::NAN, "near_half"), (0.0, 0.08, "near_half")]
	{
		let err = NearTerm::new(w, h).unwrap_err();
		assert!(err.contains(what), "{w} {h}: {err}");
	}
}

fn sample(d: f32) -> SfSample
{
	SfSample { d, up_z: 0.98, yaw_rate: 0.1, heading: 0.0, rp_rate: 0.0, lean: 0.0, unstable: false, boundary: true }
}

#[test]
fn ctrl209_an_episode_pays_it_on_top_and_the_scorers_reward_never_does()
{
	let paid = |mut e: SfEpisode| {
		e.decision([0.0; 4]);
		e.post_step(sample(0.05)).expect("paid")
	};
	let sf = sf_reward(0.05, 0.98, 0.1, 0.0, true);
	assert_eq!(paid(SfEpisode::new(1.0)).to_bits(), sf.to_bits(), "the scorers' episode is SimpleFlight's reward alone");
	assert_eq!(paid(SfEpisode::with_terms(1.0, HeadingTerm::OFF, None, Some(term()), None)), sf + near_reward(0.05, &term()));
}

/// The memory and the statistics' bits after 4 loose iterations; `None` = through the entry point without the opt-in terms.
fn run(mode: u8, near: Option<Option<NearTerm>>) -> (Vec<(usize, u64, u8)>, Vec<u64>)
{
	let c = rw_student(mode, 0x2090);
	let mut ledger = EvidenceLedger::new();
	let e = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: false, step: StepEvidence::Reset };
	let mut bits = Vec::new();
	for iteration in 0..4u64
	{
		let p = RwParams { iteration, seed: 0x2090, n_ics: 3, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: 600, tilt_rad: 10f64.to_radians(), threads: 2 };
		let (st, _) = match near
		{
			None => bank_write_iteration_core(&c, &rw_cfg(), &p, 0.25, &e, &mut ledger),
			Some(n) => bank_write_iteration_heading(&c, &rw_cfg(), &p, 0.25, HeadingTerm::OFF, None, n, None, BinaryCredit::Window, &e, &mut ledger),
		}
		.expect("R3 iteration");
		bits.extend([st.mean_return.to_bits(), st.adv_sd.to_bits(), st.changed as u64]);
	}
	(c.export_cells().1, bits)
}

#[test]
fn ctrl209_weight_zero_trains_the_same_memory_and_a_weight_does_not()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		assert_eq!(run(mode, None), run(mode, Some(NearTerm::new(0.0, 0.0).unwrap())), "mode {mode}");
		assert_ne!(run(mode, None).1, run(mode, Some(Some(term()))).1, "mode {mode}: vacuous, the term changed nothing");
	}
}
