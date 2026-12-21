//! CTRL-168 (ABI 108): the DWC head in the MLP head slot.
//!
//! * FLAG-OFF: no DWC head ⇒ the ABI-107 lineage (the CTRL-86 cf21 digests, held since ABI 64, do not
//!   move), a dense MLP head flies exactly as before (its struct carries dwc = None), and a DWC head
//!   installed then cleared leaves the rollout bit-identical to the WNN's.
//! * PATH: a DWC head flies through WnnController::step (the head output IS DwcHead::forward of the
//!   head input), through the CPU scorer (deterministic), and through dagger_train_mlp_with (a
//!   fit closure returning DWC heads; the best-checkpoint keep restores a DWC head).
//! * METAL: no twin — the GPU scorer REFUSES a DWC population (never flies it as a WNN lookup).

use crate::abi38_tests::ctbr_student;
use crate::ctrl84_mlp_tests::{mlp_student, random_head};
use crate::ctrl86_flag_off_pins::{cpu_rows_on, digests, gpu_score_lag, l2b_cfg, real_life_plant, stage2_with, Spelling, ABI64_CF21, LAG};
use crate::dwc_head::{DwcHead, DwcParts};
use crate::mlp_dagger::dagger_train_mlp_with;
use crate::mlp_head::{MlpAct, MlpHead};
use crate::mlp_obs::MlpObsSpec;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

/// A random DWC over `in_dim` inputs (B 15, layers [64, 32], n 6), action tables a gentle band
/// around `neutral` so a rollout survives long enough to be informative.
pub(crate) fn random_dwc(in_dim: usize, neutral: f32, seed: u64) -> DwcHead
{
	let mut rng = SmallRng::seed_from_u64(seed);
	let (bits, n, sizes) = (15usize, 6usize, vec![64usize, 32]);
	let mut width = in_dim * bits;
	let mut wiring = Vec::new();
	let mut tables = Vec::new();
	for &s in &sizes
	{
		wiring.push((0..s * n).map(|_| rng.gen_range(0..width as u32)).collect());
		tables.push((0..s).map(|_| rng.gen::<u64>()).collect());
		width = s;
	}
	let g = sizes[sizes.len() - 1] / 4;
	let action_table = (0..4).flat_map(|_| (0..=g).map(move |p| (neutral + 0.1 * (p as f32 / g as f32 - 0.5)).clamp(0.0, 1.0))).collect();
	let thresholds = (0..bits).map(|b| (b as f32 - 7.0) * 0.4).collect();
	let p = DwcParts {
		bits,
		n,
		sizes,
		mean: (0..in_dim).map(|_| rng.gen_range(-0.1f32..0.1)).collect(),
		var: (0..in_dim).map(|_| rng.gen_range(0.05f32..2.0)).collect(),
		clip: 10.0,
		thresholds,
		wiring,
		tables,
		action_table,
	};
	DwcHead::new(in_dim, 4, p).expect("random dwc")
}

pub(crate) fn dwc_student(seed: u64) -> crate::controller::WnnController
{
	let mut c = ctbr_student(0, 10, 0x1680 + seed);
	let net = random_dwc(c.num_features(), c.neutral_pub(), seed);
	c.set_mlp_head_core(MlpHead::new_dwc(MlpObsSpec::default(), net)).expect("dwc student");
	c
}

#[test]
fn ctrl168_cf21_flag_off_bit_identical()
{
	assert_eq!(digests(Spelling::Legacy), ABI64_CF21, "the cf21 lineage moved with no DWC head installed");
}

#[test]
fn ctrl168_dense_heads_carry_no_dwc()
{
	let h = random_head(24, &[16], MlpAct::Relu, 0.1, 0.5, 9);
	assert!(h.dwc().is_none() && h.kind() == "relu");
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	let c = mlp_student(&[16], 5);
	let a = cpu_rows_on(&c, &s1, 400);
	let mut d = c.clone();
	d.set_mlp_head_core(MlpHead::new_dwc(MlpObsSpec::default(), random_dwc(d.num_features(), 0.5, 1))).unwrap();
	d.set_mlp_head_core(c.mlp_head_ref().unwrap().clone()).unwrap();
	assert_eq!(a.map(f64::to_bits), cpu_rows_on(&d, &s1, 400).map(f64::to_bits), "a dense head after a DWC head flies differently");
}

#[test]
fn ctrl168_dwc_set_then_cleared_is_the_wnn()
{
	let (c, _) = crate::ctrl86_flag_off_pins::trained_on(&l2b_cfg(4, Spelling::Legacy));
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	let plain = cpu_rows_on(&c, &s1, 400);
	let mut d = c.clone();
	d.set_mlp_head_core(MlpHead::new_dwc(MlpObsSpec::default(), random_dwc(d.num_features(), d.neutral_pub(), 3))).unwrap();
	let with_head = cpu_rows_on(&d, &s1, 400);
	d.clear_mlp_head();
	assert_eq!(plain.map(f64::to_bits), cpu_rows_on(&d, &s1, 400).map(f64::to_bits), "clearing the DWC head did not restore the WNN");
	assert_ne!(plain.map(f64::to_bits), with_head.map(f64::to_bits), "vacuous: the DWC head did not change the rollout");
}

#[test]
fn ctrl168_step_output_is_the_dwc_forward()
{
	let mut c = dwc_student(7);
	let mut checked = 0;
	for k in 0..200
	{
		let t = k as f32 * 0.01;
		c.step([0.1 * t.sin(), -0.05, 0.02], [0.0, 0.0, 9.81], [0.0; 3]);
		let (Some(x), Some(y)) = (c.mlp_last_input(), c.mlp_last_outputs())
		else
		{
			panic!("dwc head: no input/output recorded");
		};
		let mut want = [0.0f32; 4];
		c.mlp_head_ref().unwrap().dwc().unwrap().forward(&x, &mut want);
		assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "step {k}");
		checked += 1;
	}
	assert_eq!(checked, 200);
	assert_eq!(c.mlp_head_ref().unwrap().kind(), "dwc");
}

#[test]
fn ctrl168_dwc_scoring_is_deterministic_and_moves_with_the_head()
{
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	let c = dwc_student(21);
	let a = cpu_rows_on(&c, &s1, 500);
	assert_eq!(a.map(f64::to_bits), cpu_rows_on(&c.clone(), &s1, 500).map(f64::to_bits));
	assert_ne!(a.map(f64::to_bits), cpu_rows_on(&dwc_student(22), &s1, 500).map(f64::to_bits), "vacuous: two DWC heads score the same");
}

#[test]
fn ctrl168_metal_refuses_a_dwc_population()
{
	let c = dwc_student(4);
	assert!(c.mlp_head_ref().unwrap().gpu_fits().is_err());
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	if let Some(r) = gpu_score_lag(&c, &s1, 200, LAG)
	{
		let e = r.expect_err("the Metal scorer flew a DWC head");
		assert!(e.contains("DWC"), "refusal message: {e}");
	}
}

#[test]
fn ctrl168_dagger_loop_flies_and_keeps_dwc_heads()
{
	let mut cfg = l2b_cfg(4, Spelling::Legacy);
	cfg.num_rounds = 3;
	cfg.episodes_per_round = 3;
	cfg.eval_episodes = 2;
	cfg.keep_best_checkpoint = true;
	let mut c = dwc_student(31);
	let (in_dim, neutral) = (c.num_features(), c.neutral_pub());
	let mut heads = Vec::new();
	let mut seen = 0usize;
	let st = dagger_train_mlp_with(&mut c, &cfg, [0.0; 3], 168, &mut |rec, round| {
		assert_eq!(rec.feats.len(), rec.n * in_dim);
		seen += rec.n;
		let net = random_dwc(in_dim, neutral, 100 + round as u64);
		heads.push(net.clone());
		Ok(Some(MlpHead::new_dwc(MlpObsSpec::default(), net)))
	})
	.expect("dwc dagger");
	assert!(seen > 0, "no records reached the DWC fit");
	let best = st.iter_fitness.iter().enumerate().fold((0usize, f64::NEG_INFINITY), |b, (i, &f)| if f > b.1 { (i, f) } else { b }).0;
	assert_eq!(c.mlp_head_ref().unwrap().dwc(), Some(&heads[best]), "the kept head is not the best round's DWC");
}
