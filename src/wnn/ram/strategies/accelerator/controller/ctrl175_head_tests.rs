//! CTRL-175 (ABI 116): the MLP heads (ReLU, and the CTRL-110 kinds: ELU, LayerNorm, 3 to 4 hidden layers, every
//! observation block) fly bit for bit the same on the CPU twin and on Metal, on every cross-simulator plant.

use crate::ctrl110_tests::with_sf_head;
use crate::ctrl175_twin_tests::{student, twin};

const STEPS: usize = 1200;

#[test]
fn cpu_fallback_matches_gpu_ctrl175_relu_head_bit_identical()
{
	let c = crate::ctrl84_mlp_tests::mlp_student(&[64, 64], 21);
	twin(&c, "relu 2x64", false, STEPS);
	twin(&c, "relu 2x64", true, STEPS);
}

#[test]
fn cpu_fallback_matches_gpu_ctrl175_simpleflight_head_bit_identical()
{
	let c = with_sf_head(student(), "sf", &[32, 32, 32], 5);
	twin(&c, "sf elu+ln 3x32", false, STEPS);
	twin(&c, "sf elu+ln 3x32", true, STEPS);
}

#[test]
fn cpu_fallback_matches_gpu_ctrl175_mixed_observation_head_bit_identical()
{
	// The altitude alone, at a gain a real head has (a thermometer hides a one-ulp z, a head flies it).
	for obs in ["preview:1:0.05:world", "vel,anchor"]
	{
		twin(&with_sf_head(student(), obs, &[32, 32], 11), obs, false, STEPS);
	}
	let c = with_sf_head(student(), "rot,feat,preview:3:0.1:body,anchor,vel,uprev", &[24, 40, 16, 8], 6);
	twin(&c, "body preview + features, 4 hidden", true, STEPS);
}

/// CTRL-168: a DWC circuit in the same slot, the small test shape and the paper's (63 bits, 2 x 1024 LUT-6).
#[test]
fn cpu_fallback_matches_gpu_ctrl175_dwc_head_bit_identical()
{
	for (name, bits, sizes) in [("dwc small", 7usize, vec![32usize, 32]), ("dwc 2x1024", 63, vec![1024, 1024])]
	{
		let mut c = student();
		let net = crate::ctrl168_dwc_tests::random_dwc_shape(c.num_features(), bits, &sizes, c.neutral_pub(), 3);
		c.set_mlp_head_core(crate::mlp_head::MlpHead::new_dwc(Default::default(), net)).expect("dwc head");
		twin(&c, name, false, STEPS);
		twin(&c, name, true, STEPS);
	}
}

/// The forward alone on random inputs (all kinds), and expm1 over its whole negative range.
#[test]
fn ctrl175_ext_forward_cpu_gpu_bit_identical()
{
	use crate::mlp_head::{expm1_neg, param_count_ln, MlpAct, MlpHead};
	use rand::{rngs::SmallRng, Rng, SeedableRng};
	let Ok(ev) = crate::metal_controller::ControllerRolloutEvaluator::new()
	else
	{
		return;
	};
	let mut total = 0;
	let (n, n_in) = (60_000usize, 12usize);
	let mut rng = SmallRng::seed_from_u64(9);
	let feats: Vec<f32> = (0..n * n_in).map(|_| rng.gen_range(-9.0f32..9.0)).collect();
	for (act, ln, hidden, w) in [(MlpAct::Elu, false, vec![16usize], 0.3f32), (MlpAct::Relu, true, vec![16], 0.3), (MlpAct::Elu, true, vec![33, 20, 48], 0.3), (MlpAct::Elu, false, vec![32], 0.02), (MlpAct::Relu, true, vec![32], 0.02), (MlpAct::Elu, true, vec![32, 32, 32], 0.02)]
	{
		let np = param_count_ln(n_in, &hidden, 4, ln);
		let params: Vec<f32> = (0..np).map(|_| rng.gen_range(-w..w)).collect();
		let h = MlpHead::new_full(n_in, hidden, 4, act, ln, Default::default(), vec![0.1; n_in], vec![0.7; n_in], params).unwrap();
		let gpu = ev.mlpx_forward_gpu(&h, &feats, n).unwrap();
		let (mut bad, mut bad_e) = (0, 0);
		for r in 0..n
		{
			let x = &feats[r * n_in..(r + 1) * n_in];
			let mut want = [0.0f32; 4];
			h.forward(x, &mut want);
			bad += (0..4).filter(|&k| want[k].to_bits() != gpu[r * 5 + k].to_bits()).count();
			bad_e += (expm1_neg(-x[0].abs()).to_bits() != gpu[r * 5 + 4].to_bits()) as usize;
		}
		eprintln!("[ctrl175] {act:?} ln {ln} w {w}: {bad} / {} outputs differ, expm1 {bad_e}", 4 * n);
		total += bad + bad_e;
	}
	assert_eq!(total, 0, "the kernel's head forward differs from the CPU's (see the lines above)");
}

/// Every observation block on its own.
#[test]
fn cpu_fallback_matches_gpu_ctrl175_each_observation_block()
{
	let mut bad = 0;
	for (i, obs) in ["feat", "vel", "rot", "preview", "uprev,vel", "anchor,vel"].iter().enumerate()
	{
		let c = with_sf_head(student(), obs, &[32, 32], 7 + i as u64);
		let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| twin(&c, obs, true, STEPS)));
		eprintln!("[ctrl175-block] {obs}: {}", if r.is_ok() { "same" } else { "DIFFERS" });
		bad += r.is_err() as usize;
	}
	assert_eq!(bad, 0, "observation blocks that differ (see the lines above)");
}

/// An MLP head on the raw features and on the estimate's rotation: every traced step identical, the accelerometer and
/// the attitude estimate included.
#[test]
fn cpu_fallback_matches_gpu_ctrl175_head_trajectories_bit_identical()
{
	use crate::ctrl173_strict_fp_tests::{all_weather, allin_episodes, assert_identical, Fixture};
	for (i, obs) in ["feat", "rot"].iter().enumerate()
	{
		let c = with_sf_head(student(), obs, &[32, 32], 7 + 2 * i as u64);
		for seed in [777u64, 779, 4001]
		{
			assert_identical(&format!("{obs} s{seed}"), &c, &Fixture::abi38(allin_episodes(true, STEPS), all_weather(seed), STEPS));
		}
	}
}
