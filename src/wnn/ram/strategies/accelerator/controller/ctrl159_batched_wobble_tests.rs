//! CTRL-159 A2 (the batched VAL hold read): one scorer call over MANY genomes returns each member's
//! per-episode 1-10 Hz tilt wobble exactly as that member's solo call does.
//!
//!   (a) Metal: a member's wobble (and its episode rows) in a batch of DIFFERENT genomes, at any position,
//!       is bit-identical to its solo dispatch — the batch composition never reaches a member's flight;
//!   (b) CPU: score_controllers_cpu rolls each genome out on its own clone (rollout_one_sf, the shared
//!       weather seed, no genome index in the flight), so the same holds by construction; pinned here on the
//!       rollout the binding calls, for every member, against a second order;
//!   (c) CPU vs Metal on the batch: per member, the mean wobble agrees to the scorers' own parity (CTRL-54:
//!       relative 1 %, ctrl151 measured 8e-6) — the CPU fallback reads the same hold term.
//! The batch mixes the hold-trained control with two cell-perturbed copies (different decodes, same shape:
//! one uniform Metal dispatch, like a carried population's shape group).

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl147_metal_sf_tests::gpu_ok;
use crate::ctrl86_flag_off_pins::LAG;
use crate::ref_table::{RefTable, ScorerRef};
use crate::ref_traj::RefTraj;
use crate::stage1::Stage1Cfg;
use crate::tilt_wobble::WobbleSink;

const STEPS: usize = 1500;
const SEED: u64 = 777;

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

pub(crate) fn dist(seed: u64) -> crate::controller::Disturbance
{
	crate::controller::Disturbance {
		tau_bias: [0.0; 3],
		gust_sigma: 0.0,
		gust_tau_c: 0.1,
		motor_asym: ASYM,
		gyro_sigma: 0.0107,
		gyro_bias_walk: 0.0,
		accel_sigma: 0.0,
		dropout_prob: 0.0,
		dropout_len_steps: 0,
		obs_delay_steps: 0,
		torque_scale_jitter: 0.2,
		seed,
	}
}

/// The hold read on the zero table (a tracking-trained run's VAL hold read).
fn hold() -> Stage1Cfg
{
	let flat = RefTable::build(&RefTraj::Hold, STEPS, DT as f64, LEAD).flat();
	episodes(Some(ScorerRef::from_kwargs(&flat, false, EPS, STEPS, LEAD, 400, 1.0).unwrap()))
}

/// Three genomes of one shape: the hold-trained control and two copies with every k-th output neuron's
/// cells inverted (different decodes).
fn batch() -> Vec<WnnController>
{
	let (t0, _) = crate::ctrl86_flag_off_pins::trained_on(&crate::ctrl86_flag_off_pins::l2b_cfg(4, crate::ctrl86_flag_off_pins::Spelling::Legacy));
	let n_out = 4 * t0.levels_per_motor();
	let perturb = |k: usize| {
		let c = t0.clone();
		for n in (0..n_out).step_by(k)
		{
			for (addr, v) in c.output_entries(n)
			{
				c.set_output_cell(n, addr, 3 - v);
			}
		}
		c
	};
	vec![t0.clone(), perturb(5), perturb(3)]
}

fn gpu(cs: &[&WnnController], s1: &Stage1Cfg) -> (Vec<Vec<f64>>, Vec<[f64; 3]>)
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
	let (q0, w0) = ics();
	let (_agg, eps, wob) = ev
		.score_with_wobble(cs, &q0, &w0, EPS, STEPS, (DT, ARM, KT, INERTIA, G), KD, LAG, [0.0; 3], Some(dist(SEED)), None, None, None, Some(s1))
		.expect("gpu wobble");
	(eps, wob)
}

/// Member `g`'s wobble rows (episode order) out of a batch's [genome, episode, value] rows.
fn member(wob: &[[f64; 3]], g: usize) -> Vec<f64>
{
	let mut rows: Vec<&[f64; 3]> = wob.iter().filter(|w| w[0] as usize == g).collect();
	rows.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap());
	rows.iter().map(|w| w[2]).collect()
}

fn member_eps(eps: &[Vec<f64>], g: usize) -> Vec<Vec<f64>>
{
	let mut rows: Vec<&Vec<f64>> = eps.iter().filter(|r| r[0] as usize == g).collect();
	rows.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap());
	rows.into_iter().cloned().collect()
}

fn cpu_wobble(c: &WnnController, s1: &Stage1Cfg) -> Vec<f64>
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = Some(WobbleSink::default());
	let _ = crate::cpu_score::rollout_one_sf(
		&mut cc, &q0, &w0, EPS, STEPS, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, SEED,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None, None, None, None, None, sink.as_mut(),
		None,
	);
	sink.unwrap().into_values()
}

fn finite_mean(v: &[f64]) -> f64
{
	let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
	f.iter().sum::<f64>() / f.len().max(1) as f64
}

#[test]
fn ctrl159_metal_batch_member_equals_its_solo_dispatch()
{
	if !gpu_ok()
	{
		return;
	}
	let s1 = hold();
	let cs = batch();
	let solo: Vec<(Vec<f64>, Vec<Vec<f64>>)> = cs
		.iter()
		.map(|c| {
			let (e, w) = gpu(&[c], &s1);
			(member(&w, 0), member_eps(&e, 0))
		})
		.collect();
	assert!(bits(&solo[0].0) != bits(&solo[1].0) && bits(&solo[0].0) != bits(&solo[2].0), "vacuous: the perturbed genomes hold the same wobble");
	// Two orders of the same three genomes: every member, every position.
	for order in [[0usize, 1, 2], [2, 0, 1]]
	{
		let refs: Vec<&WnnController> = order.iter().map(|&i| &cs[i]).collect();
		let (e, w) = gpu(&refs, &s1);
		assert_eq!(w.len(), 3 * EPS);
		for (pos, &gi) in order.iter().enumerate()
		{
			assert_eq!(bits(&member(&w, pos)), bits(&solo[gi].0), "order {order:?}: genome {gi} at position {pos}: batched wobble != solo");
			for (a, b) in member_eps(&e, pos).iter().zip(&solo[gi].1)
			{
				assert_eq!(bits(&a[2..]), bits(&b[2..]), "order {order:?}: genome {gi}: batched episode row != solo");
			}
		}
	}
}

#[test]
fn ctrl159_cpu_batch_member_is_order_free_and_matches_metal()
{
	let s1 = hold();
	let cs = batch();
	let fwd: Vec<Vec<f64>> = cs.iter().map(|c| cpu_wobble(c, &s1)).collect();
	let rev: Vec<Vec<f64>> = cs.iter().rev().map(|c| cpu_wobble(c, &s1)).collect();
	for (i, w) in fwd.iter().enumerate()
	{
		assert_eq!(w.len(), EPS);
		assert_eq!(bits(w), bits(&rev[cs.len() - 1 - i]), "genome {i}: the CPU wobble depends on the order");
	}
	if !gpu_ok()
	{
		return;
	}
	let refs: Vec<&WnnController> = cs.iter().collect();
	let (_e, w) = gpu(&refs, &s1);
	let mut worst = 0.0f64;
	for (g, cw) in fwd.iter().enumerate()
	{
		let gw = member(&w, g);
		for (ep, (a, b)) in cw.iter().zip(&gw).enumerate()
		{
			assert_eq!(a.is_nan(), b.is_nan(), "genome {g} ep {ep}: diverged on one scorer only ({a} vs {b})");
		}
		let (mc, mg) = (finite_mean(cw), finite_mean(&gw));
		if mc > 0.0
		{
			let rel = (mc - mg).abs() / mc;
			worst = worst.max(rel);
			assert!(rel <= 0.01, "genome {g}: mean wobble cpu {mc:.6} gpu {mg:.6} (rel {rel:.4})");
		}
	}
	eprintln!("[ctrl159-batched-wobble] worst CPU vs Metal relative |d mean wobble| {worst:.2e}");
}
