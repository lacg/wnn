//! CTRL-162 (the batched VAL tracking screen, `--select-screen`): one Metal scorer call over MANY genomes on the
//! figure-8 TRACKING read returns, for each member, exactly the per-genome metric row AND the per-episode rows
//! its solo dispatch returns — at any position, in any batch composition. The screen ranks the pool on those
//! rows (fit from the metric row, p99 from the episode rows), so this is the identity the screen's pick rests on.
//! (The CTRL-159 test pins the same for the HOLD read's wobble; this one adds the metric row and the tracking
//! reference.)

use crate::abi38_pins::{ics, ARM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl147_metal_sf_tests::gpu_ok;
use crate::ctrl86_flag_off_pins::LAG;
use crate::ref_table::{RefTable, ScorerRef};
use crate::ref_traj::{Fig8, RefTraj};
use crate::stage1::Stage1Cfg;

const STEPS: usize = 1500;
const SEED: u64 = 4242;

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

/// The VAL tracking read: the figure-8 reference table (T = 5.5 s).
fn track() -> Stage1Cfg
{
	let flat = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), STEPS, DT as f64, LEAD).flat();
	episodes(Some(ScorerRef::from_kwargs(&flat, false, EPS, STEPS, LEAD, 400, 1.0).unwrap()))
}

/// Three genomes of one shape: a trained control and two copies with every k-th output neuron's cells inverted.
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

/// (per-genome metric rows, per-episode rows) of one Metal dispatch on the tracking read.
fn gpu(cs: &[&WnnController], s1: &Stage1Cfg) -> (Vec<Vec<f64>>, Vec<Vec<f64>>)
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
	let (q0, w0) = ics();
	let (agg, eps) = ev
		.score_with_episodes(cs, &q0, &w0, EPS, STEPS, (DT, ARM, KT, INERTIA, G), KD, LAG, [0.0; 3], Some(crate::ctrl159_batched_wobble_tests::dist(SEED)), None, None, None, Some(s1))
		.expect("gpu score");
	(agg, eps)
}

fn member_eps(eps: &[Vec<f64>], g: usize) -> Vec<Vec<f64>>
{
	let mut rows: Vec<&Vec<f64>> = eps.iter().filter(|r| r[0] as usize == g).collect();
	rows.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap());
	rows.into_iter().cloned().collect()
}

#[test]
fn ctrl162_metal_batch_member_metric_and_episode_rows_equal_solo()
{
	if !gpu_ok()
	{
		return;
	}
	let s1 = track();
	let cs = batch();
	let solo: Vec<(Vec<f64>, Vec<Vec<f64>>)> = cs
		.iter()
		.map(|c| {
			let (a, e) = gpu(&[c], &s1);
			(a[0].clone(), member_eps(&e, 0))
		})
		.collect();
	assert!(bits(&solo[0].0) != bits(&solo[1].0) && bits(&solo[0].0) != bits(&solo[2].0), "vacuous: the perturbed genomes score the same");
	for order in [[0usize, 1, 2], [2, 0, 1], [1, 2, 0]]
	{
		let refs: Vec<&WnnController> = order.iter().map(|&i| &cs[i]).collect();
		let (a, e) = gpu(&refs, &s1);
		for (pos, &gi) in order.iter().enumerate()
		{
			assert_eq!(bits(&a[pos]), bits(&solo[gi].0), "order {order:?}: genome {gi} at {pos}: batched metric row != solo");
			let rows = member_eps(&e, pos);
			assert_eq!(rows.len(), EPS);
			for (x, y) in rows.iter().zip(&solo[gi].1)
			{
				assert_eq!(bits(&x[1..]), bits(&y[1..]), "order {order:?}: genome {gi}: batched episode row != solo");
			}
		}
	}
}
