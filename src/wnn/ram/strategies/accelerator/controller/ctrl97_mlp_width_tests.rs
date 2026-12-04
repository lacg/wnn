//! CTRL-97 Amendment 1 (ABI 74): the CPU MLP head accepts layer widths up to 4096 (was 1024)
//! so the activation-capped (b) head — 2x574 doubled by the exact cap construction to 2x1148 —
//! scores. The Metal kernel keeps its 1024-float private buffers and must REFUSE a wider head.
//!
//! * BOUNDS: 1148 / 4096 accepted, 4097 refused (hidden and in_dim).
//! * CPU FORWARD: a 2x1148 head's forward == an independent in-test reference of the same fma
//!   chain BIT FOR BIT, non-vacuous (unclamped outputs, live ReLUs), deterministic.
//! * CPU ROLLOUT: a controller flying the 2x1148 head scores on the CPU scorer (finite, moves vs a
//!   64x64 head, bit-identical twice).
//! * GPU: refused loudly by both GPU paths (the forward test kernel and the score dispatch);
//!   1024 (the kernel's full buffer) still CPU == GPU bit for bit. The shader's #define is pinned
//!   to MLP_GPU_MAX_WIDTH.

use crate::ctrl84_mlp_tests::{mlp_student, random_head};
use crate::ctrl86_flag_off_pins::{cpu_rows_on, gpu_score_lag, real_life_plant, stage2_with, Spelling};
use crate::mlp_head::{param_count, MlpAct, MlpHead, MLP_GPU_MAX_WIDTH, MLP_MAX_WIDTH};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const CAPPED_B: [usize; 2] = [1148, 1148];

fn zeros_head(in_dim: usize, hidden: Vec<usize>) -> Result<MlpHead, String>
{
	let n = param_count(in_dim, &hidden, 4);
	MlpHead::new(in_dim, hidden, 4, MlpAct::Relu, vec![0.0; in_dim], vec![1.0; in_dim], vec![0.0; n])
}

/// The forward written out independently of mlp_head.rs (same documented arithmetic: standardise,
/// acc = b; acc = fma(w_i, z_i, acc) ascending i; ReLU hidden; clamp the output to [0, 1]).
fn reference_forward(h: &MlpHead, x: &[f32]) -> Vec<f32>
{
	let mut cur: Vec<f32> = x.iter().zip(h.shift()).zip(h.scale()).map(|((v, s), k)| (v - s) * k).collect();
	let mut widths = vec![h.in_dim()];
	widths.extend_from_slice(h.hidden());
	widths.push(h.out_dim());
	let p = h.params();
	let mut base = 0usize;
	for l in 0..widths.len() - 1
	{
		let (ni, no) = (widths[l], widths[l + 1]);
		let last = l + 2 == widths.len();
		let mut nxt = Vec::with_capacity(no);
		for o in 0..no
		{
			let mut acc = p[base + ni * no + o];
			for i in 0..ni
			{
				acc = p[base + o * ni + i].mul_add(cur[i], acc);
			}
			nxt.push(if last { acc.clamp(0.0, 1.0) } else { acc.max(0.0) });
		}
		base += ni * no + no;
		cur = nxt;
	}
	assert_eq!(base, p.len());
	cur
}

#[test]
fn ctrl97_width_bounds()
{
	assert_eq!(MLP_MAX_WIDTH, 4096);
	assert_eq!(MLP_GPU_MAX_WIDTH, 1024);
	zeros_head(24, CAPPED_B.to_vec()).expect("2x1148 (capped b) must be accepted on ABI 74");
	zeros_head(24, vec![4096]).expect("4096 must be accepted");
	zeros_head(4096, vec![8]).expect("in_dim 4096 must be accepted");
	let e = zeros_head(24, vec![4097]).unwrap_err();
	assert!(e.contains("hidden width 4097 outside 1..=4096"), "{e}");
	let e = zeros_head(4097, vec![8]).unwrap_err();
	assert!(e.contains("in_dim 4097 > 4096"), "{e}");
	assert!(zeros_head(24, vec![1024, 1024]).unwrap().gpu_fits().is_ok());
	let e = zeros_head(24, CAPPED_B.to_vec()).unwrap().gpu_fits().unwrap_err();
	assert!(e.contains("1148 > the Metal kernel's 1024"), "{e}");
	assert!(zeros_head(1025, vec![8]).unwrap().gpu_fits().is_err(), "in_dim > 1024 must not fit the kernel's x/bufa");
}

#[test]
fn ctrl97_shader_width_define_matches_gpu_bound()
{
	let src = include_str!("shaders/controller_rollout.metal");
	let def = src.lines().find_map(|l| l.trim().strip_prefix("#define MLP_MAX_WIDTH ")).expect("#define MLP_MAX_WIDTH in the shader");
	assert_eq!(def.trim().parse::<usize>().unwrap(), MLP_GPU_MAX_WIDTH, "shader buffer width != MLP_GPU_MAX_WIDTH");
}

#[test]
fn ctrl97_capped_b_forward_cpu_matches_reference_bit_for_bit()
{
	let w = 0.6 / (1148f32).sqrt();
	let h = random_head(24, &CAPPED_B, MlpAct::Relu, w, 0.5, 97);
	assert_eq!(h.params().len(), 24 * 1148 + 1148 + 1148 * 1148 + 1148 + 1148 * 4 + 4);
	let n = 128usize;
	let mut rng = SmallRng::seed_from_u64(970);
	let feats: Vec<f32> = (0..n * 24).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
	let (mut moved, mut live) = (0usize, false);
	for r in 0..n
	{
		let x = &feats[r * 24..(r + 1) * 24];
		let mut out = [0.0f32; 4];
		h.forward(x, &mut out);
		let mut again = [0.0f32; 4];
		h.forward(x, &mut again);
		let want = reference_forward(&h, x);
		for k in 0..4
		{
			assert!(out[k].is_finite());
			assert_eq!(out[k].to_bits(), want[k].to_bits(), "row {r} out {k}: head {} reference {}", out[k], want[k]);
			assert_eq!(out[k].to_bits(), again[k].to_bits(), "row {r} out {k}: forward not deterministic");
			moved += usize::from(out[k] > 0.0 && out[k] < 1.0);
		}
		live |= out.iter().any(|v| (v - 0.5).abs() > 1e-4);
	}
	eprintln!("[ctrl97] 2x1148 forward: {moved}/{} unclamped outputs, bit-identical to the reference", n * 4);
	assert!(moved > n, "vacuous: the outputs are mostly clamped");
	assert!(live, "vacuous: every output sits at the bias (dead hidden layers)");
}

#[test]
fn ctrl97_capped_b_rollout_scores_on_cpu()
{
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	let wide = mlp_student(&CAPPED_B, 97);
	let a = cpu_rows_on(&wide, &s1, 300);
	let b = cpu_rows_on(&wide.clone(), &s1, 300);
	assert!(a.iter().all(|v| v.is_finite()), "non-finite CPU row {a:?}");
	assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "2x1148 CPU scoring not deterministic");
	let small = cpu_rows_on(&mlp_student(&[64, 64], 97), &s1, 300);
	assert!(a.iter().zip(small.iter()).any(|(x, y)| (x - y).abs() > 1e-9), "the 2x1148 head did not fly differently from 64x64");
	eprintln!("[ctrl97] 2x1148 CPU rollout: err {:.6e} stable {} steady {:.6e}", a[1], a[2], a[5]);
}

#[test]
fn ctrl97_gpu_refuses_wide_head_and_keeps_1024()
{
	// The score dispatch refuses BEFORE touching Metal (mlp_population), GPU or not.
	let wide = mlp_student(&CAPPED_B, 98);
	let e = crate::metal_controller::mlp_population(&[&wide]).err().expect("a 2x1148 population must be refused on the GPU");
	assert!(e.contains("Metal kernel's 1024"), "{e}");
	let s1 = stage2_with(real_life_plant(Spelling::Legacy));
	if let Some(r) = gpu_score_lag(&wide, &s1, 50, crate::ctrl86_flag_off_pins::LAG)
	{
		let e = r.err().expect("the Metal scorer must refuse a 2x1148 head");
		assert!(e.contains("Metal kernel's 1024"), "{e}");
	}
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return;
	}
	let Ok(ev) = crate::metal_controller::ControllerRolloutEvaluator::new()
	else
	{
		assert!(ram_core::mtl::Device::system_default().is_none(), "GPU present but the evaluator failed to build");
		return;
	};
	let h = random_head(24, &CAPPED_B, MlpAct::Relu, 0.02, 0.5, 98);
	let e = ev.mlp_forward_gpu(&h, &vec![0.0f32; 24], 1).err().expect("the forward kernel must refuse 2x1148");
	assert!(e.contains("Metal kernel's 1024"), "{e}");
	// The boundary: the kernel's full 1024 buffer, CPU == GPU bit for bit.
	let n = 128usize;
	let h = random_head(24, &[1024, 1024], MlpAct::Relu, 0.6 / 32.0, 0.5, 99);
	let mut rng = SmallRng::seed_from_u64(990);
	let feats: Vec<f32> = (0..n * 24).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
	let gpu = ev.mlp_forward_gpu(&h, &feats, n).expect("1024 must still run on the GPU");
	let mut moved = 0usize;
	for r in 0..n
	{
		let mut cpu = [0.0f32; 4];
		h.forward(&feats[r * 24..(r + 1) * 24], &mut cpu);
		for k in 0..4
		{
			assert_eq!(gpu[r * 4 + k].to_bits(), cpu[k].to_bits(), "1024x1024 row {r} out {k}");
			moved += usize::from(cpu[k] > 0.0 && cpu[k] < 1.0);
		}
	}
	assert!(moved > n, "vacuous: the 1024 outputs are mostly clamped");
	eprintln!("[ctrl97] GPU refuses 2x1148; 1024x1024 CPU == GPU bit for bit ({moved}/{} unclamped)", n * 4);
}
