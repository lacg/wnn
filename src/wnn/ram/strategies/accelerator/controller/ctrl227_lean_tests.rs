//! CTRL-227: the lean term (lean_term.rs, sf_reward.rs `lean_reward`). Weight 0 is no term, bit for bit; with a weight it pays 5·weight at the lean the
//! path needs and half of that (times the position gate) at the anchor, never below 0, and the scorers' SimpleFlight return never carries it.

use crate::bank_reward_env::BankRewardEnv;
use crate::binary_credit::BinaryCredit;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::heading_term::HeadingTerm;
use crate::lean_term::{lean_error, path_axis, LeanTerm};
use crate::ref_traj::{Fig8, RefTraj};
use crate::reward_bank::{bank_write_iteration_core, bank_write_iteration_heading};
use crate::reward_writes::{teacher_free_regime, RwParams, StudentFlight};
use crate::sf_reward::{lean_reward, sf_reward, SfEpisode, SfSample};
use ram_core::learn::{EvidenceLedger, EvidenceParams, PerturbEnv, StepEvidence};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};

const G: f32 = 9.81;

fn half() -> f32
{
	3f32.to_radians()
}

fn term() -> LeanTerm
{
	LeanTerm::new(1.0, half()).unwrap().expect("a weight")
}

fn quat(roll: f64, pitch: f64, yaw: f64) -> [f32; 4]
{
	let ((sr, cr), (sp, cp), (sy, cy)) = ((roll / 2.0).sin_cos(), (pitch / 2.0).sin_cos(), (yaw / 2.0).sin_cos());
	[cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy].map(|x| x as f32)
}

#[test]
fn ctrl227_hand_values_and_bounds()
{
	let close = |a: f32, b: f64| (a as f64 - b).abs() < 2e-5;
	assert_eq!(lean_reward(0.0, 0.0, &term()), 5.0);
	assert!(close(lean_reward(0.0, half(), &term()), 2.5) && close(lean_reward(0.1, 2.0 * half(), &term()), 1.25 * (-0.1f64).exp()));
	assert!(close(lean_reward(0.0, half(), &LeanTerm::new(2.0, half()).unwrap().unwrap()), 5.0));
	assert_eq!((lean_reward(0.0, f32::NAN, &term()), lean_reward(0.0, f32::INFINITY, &term())), (0.0, 0.0));
	let mut last = f32::INFINITY;
	for i in 0..=60
	{
		let r = lean_reward(0.0, (i as f32).to_radians(), &term());
		assert!((0.0..=5.0).contains(&r) && r < last, "{i} deg: {r}");
		last = r;
	}
}

#[test]
fn ctrl227_refusals_and_off()
{
	assert!(LeanTerm::new(0.0, 0.0).unwrap().is_none());
	for (w, h, what) in [(-1.0, 0.05, "lean_weight"), (f32::NAN, 0.05, "lean_weight"), (1.0, 0.0, "lean_half"), (1.0, -0.1, "lean_half"), (1.0, f32::NAN, "lean_half"), (0.0, 0.05, "lean_half")]
	{
		let err = LeanTerm::new(w, h).unwrap_err();
		assert!(err.contains(what), "{w} {h}: {err}");
	}
}

/// Level flight on a hold costs nothing at any heading, and a tilt from level is read as that tilt, down to a thousandth of a degree.
#[test]
fn ctrl227_on_a_hold_it_is_the_tilt_from_level()
{
	let level = path_axis([0.0; 2], [0.0; 2], 0.3, G);
	assert_eq!(level, [0.0, 0.0, 1.0]);
	for yaw in [0.0, 1.0, -2.5]
	{
		assert!(lean_error(quat(0.0, 0.0, yaw), level) < 1e-6);
		for deg in [0.001f64, 0.5, 3.0, 40.0]
		{
			assert!((lean_error(quat(deg.to_radians(), 0.0, yaw), level) as f64 / deg.to_radians() - 1.0).abs() < 1e-3, "roll {deg} yaw {yaw}");
			assert!((lean_error(quat(0.0, -deg.to_radians(), yaw), level) as f64 / deg.to_radians() - 1.0).abs() < 1e-3, "pitch {deg} yaw {yaw}");
		}
	}
}

/// On the figure-8, an aircraft leaning exactly as acceleration, drag and gravity ask (f64 definition) costs nothing, and one that stays level
/// costs the whole lean.
#[test]
fn ctrl227_the_paths_own_lean_costs_nothing()
{
	const DRAG: f64 = 0.3;
	for period in [3.5, 5.5, 15.0]
	{
		let (traj, mut top) = (RefTraj::Fig8(Fig8::test(period, 1.0).unwrap()), 0f64);
		for k in (1200..6000).step_by(37)
		{
			let s = traj.sample(k as f64 * 1e-3);
			let (x, y) = ((s.a[0] + DRAG * s.v[0]) / 9.81, (s.a[1] + DRAG * s.v[1]) / 9.81);
			let need = path_axis([s.v[0] as f32, s.v[1] as f32], [s.a[0] as f32, s.a[1] as f32], DRAG as f32, G);
			// thrust axis (x, y, 1) / n: pitch about world y, then roll about the body x
			let (roll, pitch) = ((-y / (1.0 + x * x + y * y).sqrt()).asin(), x.atan());
			assert!(lean_error(quat(roll, pitch, 0.0), need) < 2e-6 + 2e-4, "T {period} row {k}");
			let lean = (x * x + y * y).sqrt().atan();
			assert!((lean_error(quat(0.0, 0.0, 0.7), need) as f64 - lean).abs() < 1e-5);
			top = top.max(lean);
		}
		assert!(top > 0.01, "T {period}: vacuous, the path needs only {top} rad");
	}
}

fn sample(lean: f32) -> SfSample
{
	SfSample { d: 0.05, up_z: 0.98, yaw_rate: 0.1, heading: 0.0, rp_rate: 0.0, lean, unstable: false, boundary: true }
}

#[test]
fn ctrl227_an_episode_pays_it_on_top_and_the_scorers_reward_never_does()
{
	let paid = |mut e: SfEpisode| {
		e.decision([0.0; 4]);
		e.post_step(sample(0.02)).expect("paid")
	};
	let sf = sf_reward(0.05, 0.98, 0.1, 0.0, true);
	assert_eq!(paid(SfEpisode::new(1.0)).to_bits(), sf.to_bits(), "the scorers' episode is SimpleFlight's reward alone");
	assert_eq!(paid(SfEpisode::with_terms(1.0, HeadingTerm::OFF, None, None, Some(term()))), sf + lean_reward(0.05, 0.02, &term()));
}

/// The memory and the statistics' bits after 4 loose iterations; `None` = through the entry point without the opt-in terms.
fn run(mode: u8, lean: Option<Option<LeanTerm>>) -> (Vec<(usize, u64, u8)>, Vec<u64>)
{
	let c = rw_student(mode, 0x2270);
	let mut ledger = EvidenceLedger::new();
	let e = EvidenceParams { z_commit: 1.0, min_iters: 1, diag_z: 1.0, diag: false, step: StepEvidence::Reset };
	let mut bits = Vec::new();
	for iteration in 0..4u64
	{
		let p = RwParams { iteration, seed: 0x2270, n_ics: 3, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 4.0, w_max: 8, write_cap: 1.0, steps: 600, tilt_rad: 10f64.to_radians(), threads: 2 };
		let (st, _) = match lean
		{
			None => bank_write_iteration_core(&c, &rw_cfg(), &p, 0.25, &e, &mut ledger),
			Some(l) => bank_write_iteration_heading(&c, &rw_cfg(), &p, 0.25, HeadingTerm::OFF, None, None, l, BinaryCredit::Window, &e, &mut ledger),
		}
		.expect("R3 iteration");
		bits.extend([st.mean_return.to_bits(), st.adv_sd.to_bits(), st.changed as u64]);
	}
	(c.export_cells().1, bits)
}

#[test]
fn ctrl227_weight_zero_trains_the_same_memory_and_a_weight_does_not()
{
	for mode in [QUAD_WEIGHTED, BINARY]
	{
		assert_eq!(run(mode, None), run(mode, Some(LeanTerm::new(0.0, 0.0).unwrap())), "mode {mode}");
		assert_ne!(run(mode, None).1, run(mode, Some(Some(term()))).1, "mode {mode}: vacuous, the term changed nothing");
	}
}

/// The flight pays the term and is not moved by it: same decisions, a higher and bounded return.
#[test]
fn ctrl227_a_flight_pays_the_term()
{
	let c = rw_student(BINARY, 0x2271);
	let free = teacher_free_regime(&c, &rw_cfg(), 600).unwrap();
	let fly = |lean| BankRewardEnv { c: &c, flight: StudentFlight { cfg: &free, tilt_rad: 10f64.to_radians(), steps: 600, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean }, num_out: 4 * c.levels_per_motor(), delta: 0.25, credit: BinaryCredit::Window }.rollout(11, 22, 1).0;
	let (off, on) = (fly(None), fly(Some(term())));
	assert_eq!((off.decisions, off.lost), (on.decisions, on.lost), "the reward moved the flight");
	assert!(on.ret > off.ret && on.ret - off.ret <= 5.0 * on.decisions as f64 + 1e-3);
}
