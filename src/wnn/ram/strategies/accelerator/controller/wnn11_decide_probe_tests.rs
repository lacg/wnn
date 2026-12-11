//! WNN-11: the read-only decision probe (`decide_from_features`, decide_probe.rs).
//!
//! Over a short closed-loop rollout of a TRAINED student, at every decision step:
//!   * a clone taken BEFORE the step, probed with that step's features and observation,
//!     reproduces the step's action and output cells bit for bit;
//!   * the probe at the post-step_begin context (obs = None) reproduces step_decide;
//!   * the probed controller is untouched: stepping it afterwards flies the same action.
//! Hosts: the motor-level delta student (BINARY antagonist, recurrent state, action repeat 1
//! and 3), a QUAD_WEIGHTED student, a QSR student (stochastic decode — the coin index), and
//! the CTBR cascade (held setpoint + inner loop on the gyro).

use crate::abi38_pins::{prod_cfg, prod_student, ARM, DT, G, INERTIA, KD, KT, MASS};
use crate::controller::{AttitudeSim, StepBegin, WnnController};
use crate::dagger_train::dagger_train_inplace_rs;
use rand::{Rng, SeedableRng};

const STEPS: usize = 240;

/// prod_student's layout and connections, with `mode`'s cells and its default decode.
fn mode_student(sn: usize, ar: usize, mode: u8, delta: bool, seed: u64) -> WnnController
{
	let (levels, bpf, window, obpn, sbpn) = (8usize, 3usize, 2usize, 10usize, 6usize);
	let nf = 9 + 2 + 2 + 2 + 3 + 4;
	let frame_bits = nf * bpf;
	let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
	let thresholds: Vec<f32> = (0..frame_bits).map(|_| rng.gen_range(-0.4f32..0.4)).collect();
	let sconn: Vec<i64> = (0..sn * sbpn).map(|_| rng.gen_range(0..window * frame_bits + sn) as i64).collect();
	let oconn: Vec<i64> = (0..4 * levels * obpn).map(|_| rng.gen_range(0..frame_bits + sn) as i64).collect();
	WnnController::new_core(
		4, levels, bpf, window, sn, if sn > 0 { sbpn } else { 0 }, obpn, thresholds, sconn, oconn,
		delta, 0.1, 0.95, 1.0,
		false, false, true, true, false, false, true, true,
		0.99, 1.0, DT, false, ar,
		mode, None, None, 0.05, false, 0.30,
		true, true, true, true, true, false, 1,
	)
	.expect("probe student must construct")
}

fn trained(mut c: WnnController, teacher: u8) -> WnnController
{
	let st = dagger_train_inplace_rs(&mut c, &prod_cfg(0.0, teacher), [0.0; 3], 4243);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "probe student trainer wrote no cells");
	c
}

fn trained_ctbr() -> WnnController
{
	let mut c = prod_student(0, 1, false, 0xDEC1);
	c.enable_ctbr(crate::abi38_tests::spec()).expect("ctbr student");
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &crate::abi38_tests::l4c_cfg(0.0, 4), [0.0; 3], 23, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "ctbr trainer wrote nothing");
	c
}

/// A tilted, spinning start with a moving attitude target, so the features sweep.
fn plant() -> AttitudeSim
{
	let mut sim = AttitudeSim::new(DT, ARM, KT, KD, INERTIA, G);
	sim.reset(Some([0.995, 0.07, -0.05, 0.02]), Some([0.4, -0.3, 0.2]));
	sim.set_translation_core(MASS).expect("translation");
	sim
}

fn target(t: usize) -> [f32; 3]
{
	let ph = t as f32 * 0.02;
	[0.05 * ph.sin(), -0.04 * ph.cos(), 0.0]
}

fn bits(v: &[f32]) -> Vec<u32>
{
	v.iter().map(|x| x.to_bits()).collect()
}

/// The three probe identities at every decision step of a closed-loop rollout.
fn assert_probe_identities(c0: &WnnController, label: &str) -> usize
{
	let mut c = c0.clone();
	c.reset(0.0);
	let mut sim = plant();
	let ar = c.action_repeat_n();
	let mut decisions = 0;
	let mut actions = std::collections::HashSet::new();
	for t in 0..STEPS
	{
		let (gy, ac) = sim.read_imu();
		let tgt = target(t);
		let before = c.clone();
		check_post_begin(&before, gy, ac, tgt, label, t);
		let pwm = c.step(gy, ac, tgt);
		if ar <= 1 || t % ar == 0
		{
			check_pre_step(&before, &c, &pwm, gy, (gy, ac, tgt), label, t);
			decisions += 1;
			actions.insert(bits(&pwm));
		}
		sim.step([pwm[0], pwm[1], pwm[2], pwm[3]]);
	}
	assert!(actions.len() > decisions / 4, "{label}: only {} distinct actions in {decisions} decisions — vacuous", actions.len());
	decisions
}

/// Clone BEFORE the step + the step's own features and observation == the step's decision;
/// and the probed clone, stepped afterwards, flies the same action (the probe left it alone).
fn check_pre_step(before: &WnnController, after: &WnnController, pwm: &[f32], gy: [f32; 3], obs: ([f32; 3], [f32; 3], [f32; 3]), label: &str, t: usize)
{
	let feats = after.get_last_feature_vector();
	let p = before.decide_probe(&feats, gy, Some(obs)).expect("probe");
	assert_eq!(bits(&p.action), bits(pwm), "{label} t={t}: probe action != the step's");
	assert_eq!(p.output_cells, after.get_last_output_cells(), "{label} t={t}: probe cells != the step's");
	assert_eq!(p.setpoint, after.ctbr_held_setpoint(), "{label} t={t}: probe setpoint != the step's");
	let mut probed = before.clone();
	let _ = probed.decide_from_features(feats.clone(), gy, Some(obs)).expect("probe");
	let _ = probed.decide_from_features(feats, gy, None).expect("probe");
	assert_eq!(bits(&probed.step(obs.0, obs.1, obs.2)), bits(pwm), "{label} t={t}: probe mutated the controller");
}

/// The decide half alone: at the post-step_begin context, obs = None == step_decide.
fn check_post_begin(before: &WnnController, gy: [f32; 3], ac: [f32; 3], tgt: [f32; 3], label: &str, t: usize)
{
	let mut c = before.clone();
	if let StepBegin::Decide(feats) = c.step_begin(gy, ac, tgt)
	{
		let p = c.decide_probe(&feats, gy, None).expect("probe");
		let real = c.step_decide(gy, feats);
		assert_eq!(bits(&p.action), bits(&real), "{label} t={t}: post-begin probe != step_decide");
		assert_eq!(p.output_cells, c.get_last_output_cells(), "{label} t={t}: post-begin cells");
	}
}

#[test]
fn probe_reproduces_the_motor_student_decision()
{
	let (c, _) = crate::abi38_pins::train(8, 1, 0.0, 4, false);
	assert_eq!(assert_probe_identities(&c, "binary sn8"), STEPS);
}

#[test]
fn probe_reproduces_decisions_under_action_repeat()
{
	let (c, _) = crate::abi38_pins::train(8, 3, 0.0, 4, false);
	assert_eq!(assert_probe_identities(&c, "binary sn8 ar3"), STEPS.div_ceil(3));
}

#[test]
fn probe_reproduces_the_quad_weighted_student_decision()
{
	let c = trained(mode_student(8, 1, ram_core::neuron_memory::QUAD_WEIGHTED, true, 0xDEC2), 4);
	assert_eq!(assert_probe_identities(&c, "quad sn8"), STEPS);
}

/// QSR draws a per-step coin per level: the probe must decode on the SAME coin index as the
/// decision. Absolute motor decode ⇒ the action IS the raw decode, so the two must agree.
#[test]
fn probe_reproduces_the_stochastic_decode()
{
	let c = trained(mode_student(0, 1, ram_core::neuron_memory::QSR, false, 0xDEC3), 4);
	assert_eq!(assert_probe_identities(&c, "qsr"), STEPS);
	let mut f = c.clone();
	f.reset(0.0);
	let mut sim = plant();
	for t in 0..40
	{
		let (gy, ac) = sim.read_imu();
		let before = f.clone();
		let pwm = f.step(gy, ac, target(t));
		let p = before.decide_probe(&f.get_last_feature_vector(), gy, Some((gy, ac, target(t)))).expect("probe");
		assert_eq!(bits(&p.raw_decode), bits(&pwm), "qsr t={t}: raw decode != the absolute action");
		sim.step([pwm[0], pwm[1], pwm[2], pwm[3]]);
	}
}

#[test]
fn probe_reproduces_the_cascade_decision()
{
	let c = trained_ctbr();
	assert_eq!(assert_probe_identities(&c, "ctbr"), STEPS);
}

/// A different feature vector reaches different cells (the probe answers for ITS input),
/// and a wrong-length vector is refused.
#[test]
fn probe_answers_for_the_supplied_features_and_refuses_bad_lengths()
{
	let (c, _) = crate::abi38_pins::train(8, 1, 0.0, 4, false);
	let nf = c.num_features();
	assert!(c.decide_probe(&vec![0.0; nf + 1], [0.0; 3], None).is_err());
	let mut rng = rand::rngs::SmallRng::seed_from_u64(0xDEC4);
	let mut seen = std::collections::HashSet::new();
	for _ in 0..32
	{
		let f: Vec<f32> = (0..nf).map(|_| rng.gen_range(-0.5f32..0.5)).collect();
		seen.insert(c.decide_probe(&f, [0.0; 3], None).expect("probe").output_cells);
	}
	assert!(seen.len() > 1, "32 random feature vectors all read the same cells: the probe ignores its input");
}
