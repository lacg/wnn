//! CTRL-168 (ABI 109): the DWC head's Metal twin (controller_rollout.metal `dwc_forward`, FC_DWC(17)).
//!
//! * FORWARD: the kernel's dwc_forward == DwcHead::forward BIT FOR BIT, on the paper's circuit
//!   (41 inputs x 63 bits, 2 x 1024 LUT-6, 4 x 256 popcounts) and the small test circuit, over
//!   random rows, rows straddling every threshold by one ulp, clipped rows and NaN / inf inputs.
//! * ROLLOUT: the Metal scorer flies a DWC population; CPU == GPU under the CTRL-54 aggregate policy
//!   on stage 2 and on the golden joint-OOD plant (the plant itself is fast-math f32 on the GPU, so
//!   closed-loop parity is statistical for every head — controller_rollout.metal header).
//! * POPULATION: genome g reads blob g (a population of three scores each head as it scores alone).
//! * REFUSALS: a non-feature observation, a circuit wider than the kernel's buffers, mixed DWC /
//!   dense heads and mixed DWC shapes are refused before any dispatch — never approximated.
//! * FLAG-OFF: no new word in RolloutParams; FC_DWC is set only for a DWC population, so every
//!   other key is the ABI-108 pipeline (the ctrl84 / ctrl86 GPU pins and sweeps cover that).

use crate::ctrl168_dwc_tests::{dwc_student, random_dwc_shape};
use crate::ctrl86_flag_off_pins::{cpu_rows_on, gpu_rows_on, gpu_score_lag, gpu_score_population, real_life_plant, stage2_with, Spelling, LAG};
use crate::dwc_head::DwcHead;
use crate::metal_controller::{mlp_population, ControllerRolloutEvaluator};
use crate::mlp_head::MlpHead;
use crate::mlp_obs::MlpObsSpec;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

fn evaluator() -> Option<ControllerRolloutEvaluator>
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return None;
	}
	match ControllerRolloutEvaluator::new()
	{
		Ok(ev) => Some(ev),
		Err(e) =>
		{
			assert!(ram_core::mtl::Device::system_default().is_none(), "GPU present but the evaluator failed to build: {e}");
			None
		}
	}
}

/// Random rows, then for each input d a row whose z sits one ulp either side of each threshold,
/// then clipped, NaN and +-inf rows.
fn probe_rows(h: &DwcHead, in_dim: usize, n_random: usize, seed: u64) -> Vec<f32>
{
	let mut rng = SmallRng::seed_from_u64(seed);
	let mut rows: Vec<f32> = (0..n_random * in_dim).map(|_| rng.gen_range(-4.0f32..4.0)).collect();
	let p = h.parts();
	for (b, &t) in p.thresholds.iter().enumerate()
	{
		let base: Vec<f32> = (0..in_dim).map(|d| p.mean[d] + t * (p.var[d] + crate::dwc_head::DWC_VAR_EPS).sqrt()).collect();
		for step in [-1i32, 0, 1]
		{
			rows.extend(base.iter().map(|&x| f32::from_bits((x.to_bits() as i32 + step * (1 + (b as i32 % 2))) as u32)));
		}
	}
	for v in [1e9f32, -1e9, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
	{
		rows.extend((0..in_dim).map(|d| if d % 2 == 0 { v } else { 0.3 }));
	}
	rows
}

/// GPU forward == CPU forward on every row (bit patterns); returns the distinct outputs seen.
fn forward_parity(ev: &ControllerRolloutEvaluator, net: DwcHead, in_dim: usize, what: &str) -> usize
{
	let rows = probe_rows(&net, in_dim, 512, 0x168);
	let n = rows.len() / in_dim;
	let h = MlpHead::new_dwc(MlpObsSpec::default(), net);
	let gpu = ev.dwc_forward_gpu(&h, &rows, n).expect("gpu dwc forward");
	let mut seen = std::collections::BTreeSet::new();
	for r in 0..n
	{
		let mut cpu = [0.0f32; 4];
		h.forward(&rows[r * in_dim..(r + 1) * in_dim], &mut cpu);
		for k in 0..4
		{
			assert_eq!(gpu[r * 4 + k].to_bits(), cpu[k].to_bits(), "{what}: row {r} out {k}: gpu {} cpu {}", gpu[r * 4 + k], cpu[k]);
			seen.insert(cpu[k].to_bits());
		}
	}
	eprintln!("[ctrl168] metal forward {what}: {n} rows x 4 outputs bit-identical, {} distinct outputs", seen.len());
	seen.len()
}

#[test]
fn ctrl168_dwc_forward_cpu_gpu_bit_identical()
{
	let Some(ev) = evaluator()
	else
	{
		return;
	};
	let paper = random_dwc_shape(41, 63, &[1024, 1024], 0.5, 1);
	assert!(forward_parity(&ev, paper, 41, "paper 41x63 [1024,1024]") > 20, "vacuous: the paper circuit's outputs barely move");
	let small = random_dwc_shape(24, 15, &[64, 32], 0.5, 2);
	assert!(forward_parity(&ev, small, 24, "small 24x15 [64,32]") > 4, "vacuous: the small circuit's outputs barely move");
	let three = random_dwc_shape(9, 7, &[96, 40, 20], 0.5, 3);
	forward_parity(&ev, three, 9, "three layers 9x7 [96,40,20]");
}

fn rel(a: f64, b: f64) -> f64
{
	(a - b).abs() / a.abs().max(b.abs()).max(1e-12)
}

#[test]
fn cpu_fallback_matches_gpu_ctrl168_dwc_rollout()
{
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	for seed in [11u64, 12, 13]
	{
		let c = dwc_student(seed);
		let cpu = cpu_rows_on(&c, &s1, 600);
		let Some(gpu) = gpu_rows_on(&c, &s1, 600)
		else
		{
			return;
		};
		eprintln!("[ctrl168] metal rollout s{seed}: cpu err {:.6e} stable {} steady {:.6e} | gpu err {:.6e} stable {} steady {:.6e}", cpu[1], cpu[2], cpu[5], gpu[1], gpu[2], gpu[5]);
		assert_eq!(gpu[2], cpu[2], "s{seed}: stable rate");
		for (i, name) in [(0usize, "reward"), (1, "err"), (5, "steady")]
		{
			let r = rel(gpu[i], cpu[i]);
			assert!(r <= 2e-3, "s{seed} {name}: gpu {} cpu {} rel {r:.3e} > 2e-3 (CTRL-54 aggregate tolerance)", gpu[i], cpu[i]);
		}
	}
}

/// The golden joint-OOD plant (CTRL-87 lag spread + CTRL-89 inertia / latency): FC_MLP + FC_DWC
/// composed with FC_EP_LAG and FC_EP_JIT. Tolerances = cpu_fallback_matches_gpu_ctrl84_mlp_joint_ood.
#[test]
fn cpu_fallback_matches_gpu_ctrl168_dwc_joint_ood()
{
	use crate::plant_jitter::PlantJitter;
	let (dt, eps, steps) = (crate::abi38_pins::DT, crate::abi38_pins::EPS, 500usize);
	let off = stage2_with(real_life_plant(Spelling::Legacy));
	let mut joint = off.clone();
	joint.ep_plant = PlantJitter::new(0.20, Some((8.0, 12.0)), dt).unwrap().per_episode(777, eps);
	joint.ep_motor_lag = crate::train_lag_range::TrainLagRange::new(0.16, 0.24).unwrap().per_episode(777, eps);
	joint.validate(eps).expect("joint fixture");
	let close = |g: f64, c: f64, rel: f64, floor: f64, what: &str| {
		let tol = floor.max(c.abs() * rel);
		assert!((g - c).abs() <= tol, "{what}: gpu={g} cpu={c} tol={tol}");
	};
	for seed in [31u64, 32]
	{
		let c = dwc_student(seed);
		let cpu = cpu_rows_on(&c, &joint, steps);
		assert!(cpu_rows_on(&c, &off, steps).iter().zip(cpu.iter()).any(|(x, y)| (x - y).abs() > 1e-9), "s{seed}: the joint plant did not move the DWC row");
		let Some(gpu) = gpu_rows_on(&c, &joint, steps)
		else
		{
			return;
		};
		eprintln!("[ctrl168] metal joint-OOD s{seed}: cpu err {:.6} stable {} | gpu err {:.6} stable {}", cpu[1], cpu[2], gpu[1], gpu[2]);
		assert_eq!(gpu[2], cpu[2], "s{seed}: stable rate");
		close(gpu[1], cpu[1], 2e-2, 1e-4, &format!("s{seed} err"));
		close(gpu[0], cpu[0], 5e-2, 1e-3, &format!("s{seed} reward"));
		for (i, name) in [(13usize, "pos"), (14, "alt")]
		{
			close(gpu[i], cpu[i], 5e-2, 1e-3, &format!("s{seed} {name}"));
		}
	}
}

#[test]
fn ctrl168_dwc_population_reads_its_own_blob()
{
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	let cs: Vec<_> = (41u64..44).map(dwc_student).collect();
	let refs: Vec<&crate::controller::WnnController> = cs.iter().collect();
	let Some(pop) = gpu_score_population(&refs, &s1, 300, LAG)
	else
	{
		return;
	};
	let pop = pop.expect("gpu dwc population score");
	for (i, c) in cs.iter().enumerate()
	{
		let alone = gpu_score_lag(c, &s1, 300, LAG).unwrap().expect("gpu dwc score");
		assert_eq!(pop[i].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), alone[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "genome {i} of the population");
	}
	assert_ne!(pop[0], pop[1], "vacuous: two DWC heads score the same on the GPU");
}

#[test]
fn ctrl168_dwc_metal_refusals()
{
	let a = dwc_student(4);
	assert!(a.mlp_head_ref().unwrap().gpu_fits().is_ok(), "the test DWC must fit the kernel");
	let in_dim = a.num_features();
	let sf = MlpHead::new_dwc(MlpObsSpec::parse("feat,uprev").unwrap(), random_dwc_shape(in_dim + 4, 15, &[64, 32], 0.5, 1));
	assert!(sf.gpu_fits().unwrap_err().contains("feature vector"), "a non-feature DWC observation must be refused");
	let wide = MlpHead::new_dwc(MlpObsSpec::default(), random_dwc_shape(4, 7, &[8192, 32], 0.5, 1));
	assert!(wide.gpu_fits().unwrap_err().contains("8192"), "a layer wider than the kernel must be refused");
	let widest = MlpHead::new_dwc(MlpObsSpec::default(), random_dwc_shape(48, 255, &[64, 32], 0.5, 1));
	assert!(widest.gpu_fits().is_ok(), "48 inputs x 255 bits (every legal thermometer) must fit the kernel's buffer");
	let inputs = MlpHead::new_dwc(MlpObsSpec::default(), random_dwc_shape(49, 15, &[64, 32], 0.5, 1));
	assert!(inputs.gpu_fits().unwrap_err().contains("49 inputs"), "49 inputs exceed the kernel's MAX_FEATURES");
	let dense = crate::ctrl84_mlp_tests::mlp_student(&[8], 1);
	assert!(mlp_population(&[&a, &dense]).is_err(), "a mixed DWC / dense population must be refused");
	let mut b = a.clone();
	b.set_mlp_head_core(MlpHead::new_dwc(MlpObsSpec::default(), random_dwc_shape(in_dim, 15, &[64, 64], 0.5, 9))).unwrap();
	assert!(mlp_population(&[&a, &b]).is_err(), "mixed DWC shapes must be refused");
	let pop = mlp_population(&[&a, &a.clone()]).unwrap().unwrap();
	assert!(pop.dwc && pop.stride as usize * 2 == pop.blobs.len());
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	if let Some(r) = gpu_score_lag(&a, &s1, 50, LAG)
	{
		r.expect("the Metal scorer must fly a DWC population (ABI 109)");
	}
}
