//! CTRL-177 (ABI 118): the shared ideal tilt moved nothing, and its Metal twin is the CPU's bit for bit.
//! The wanted values are the pre-118 expressions of each caller, spelled out HERE on purpose: a test that called the
//! module would only compare it with itself.

use crate::ideal_tilt::{accel, exact_quat, TiltLaw};
use crate::mahony_f32::atan2_det;
use ram_core::mtl::*;
use rand::{Rng, SeedableRng};

const G: f32 = 9.81;
const MAX: f32 = 0.5236;

/// Accelerations from far inside to far past the clamp, exact zeros and signed zeros included.
fn accels() -> Vec<[f32; 2]>
{
	let mut rng = rand::rngs::SmallRng::seed_from_u64(0x177);
	let mut out = vec![[0.0, 0.0], [-0.0, 0.0], [0.0, -0.0], [-0.0, -0.0], [1e-6, -1e-6], [40.0, -40.0]];
	for scale in [1e-3f32, 0.1, 3.0, 30.0]
	{
		out.extend((0..512).map(|_| [scale * rng.gen_range(-1.0..1.0f32), scale * rng.gen_range(-1.0..1.0f32)]));
	}
	out
}

#[test]
fn f64_callers_keep_their_bits()
{
	let (g, m) = (G as f64, MAX as f64);
	for [x, y] in accels()
	{
		let (ax, ay) = (x as f64, y as f64);
		let simple = ((-ay / g).clamp(-m, m), (ax / g).clamp(-m, m));
		let exact = ((-ay / (ax * ax + ay * ay + g * g).sqrt()).asin().clamp(-m, m), ax.atan2(g).clamp(-m, m));
		for (law, want) in [(TiltLaw::Simple, simple), (TiltLaw::Exact, exact)]
		{
			let got = law.tilt(ax, ay, g, m);
			assert_eq!((got.0.to_bits(), got.1.to_bits()), (want.0.to_bits(), want.1.to_bits()), "{law:?} ({ax}, {ay})");
		}
	}
}

#[test]
fn f32_callers_keep_their_bits()
{
	for [ax, ay] in accels()
	{
		let simple = ((-ay / G).clamp(-MAX, MAX), (ax / G).clamp(-MAX, MAX));
		let h = (ax * ax + G * G).sqrt();
		let exact = (atan2_det(-ay, h).clamp(-MAX, MAX), atan2_det(ax, G).clamp(-MAX, MAX));
		for (law, want) in [(TiltLaw::Simple, simple), (TiltLaw::Exact, exact)]
		{
			let got = law.tilt(ax, ay, G, MAX);
			assert_eq!((got.0.to_bits(), got.1.to_bits()), (want.0.to_bits(), want.1.to_bits()), "{law:?} ({ax}, {ay})");
		}
	}
}

/// The hold laws subtracted 2ζωn·v; accel adds 2ζωn·(−v). Same bits, signed zeros included, in both precisions.
#[test]
fn the_acceleration_keeps_its_bits()
{
	let mut rng = rand::rngs::SmallRng::seed_from_u64(0x1770);
	let mut rows = vec![[0.0f32; 3], [-0.0, 0.0, 0.0], [0.0, -0.0, 0.0], [-0.0, -0.0, -0.0]];
	rows.extend((0..2048).map(|_| [rng.gen_range(-3.0..3.0f32), rng.gen_range(-3.0..3.0f32), rng.gen_range(-9.0..9.0f32)]));
	for [e, v, a] in rows
	{
		let (w, z) = (1.3f32, 0.9f32);
		let (w2, c2) = (w * w, 2.0 * z * w);
		assert_eq!(accel(w2, c2, e, -v, None).to_bits(), (w2 * e - c2 * v).to_bits(), "hold f32 {e} {v}");
		assert_eq!(accel(w2, c2, e, v, Some(a)).to_bits(), ((a + w2 * e) + c2 * v).to_bits(), "track f32 {e} {v} {a}");
		let (e, v, a, w, z) = (e as f64, v as f64, a as f64, 1.3f64, 0.9f64);
		let (w2, c2) = (w * w, 2.0 * z * w);
		assert_eq!(accel(w2, c2, e, -v, None).to_bits(), (w * w * e - 2.0 * z * w * v).to_bits(), "hold f64 {e} {v}");
		assert_eq!(accel(w2, c2, e, v, Some(a)).to_bits(), (a + w * w * e + 2.0 * z * w * v).to_bits(), "track f64 {e} {v} {a}");
	}
}

/// The quaternion encodes the Exact angles.
#[test]
fn the_quaternion_is_the_exact_law()
{
	let (cm, sm) = ((MAX as f64).cos() as f32, (MAX as f64).sin() as f32);
	for [ax, ay] in accels()
	{
		let q = exact_quat(ax, ay, G, cm, sm);
		let (roll, pitch) = TiltLaw::Exact.tilt(ax as f64, ay as f64, G as f64, MAX as f64);
		let ((sr, cr), (sp, cp)) = ((0.5 * roll).sin_cos(), (0.5 * pitch).sin_cos());
		for (got, want) in q.iter().zip([cr * cp, sr * cp, cr * sp, -sr * sp])
		{
			assert!((*got as f64 - want).abs() < 2e-7, "({ax}, {ay}): {q:?} vs roll {roll} pitch {pitch}");
		}
	}
}

#[test]
fn an_unknown_law_is_refused()
{
	assert!(TiltLaw::parse("linear").is_err());
	assert_eq!((TiltLaw::parse("simple"), TiltLaw::parse("exact")), (Ok(TiltLaw::Simple), Ok(TiltLaw::Exact)));
}

/// controller_ideal_tilt_probe over `a`: [simple roll, pitch, exact roll, pitch, quat w, x, y, z] per row.
fn gpu_probe(a: &[[f32; 2]], law: [f32; 4]) -> Vec<f32>
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
	let (dev, queue, lib) = ev.test_parts();
	let shared = MTLResourceOptions::StorageModeShared;
	let input = dev.new_buffer_with_data(a.as_ptr() as *const _, std::mem::size_of_val(a) as u64, shared);
	let consts = dev.new_buffer_with_data(law.as_ptr() as *const _, 16, shared);
	let out = dev.new_buffer((a.len() * 32) as u64, shared);
	let f = lib.get_function("controller_ideal_tilt_probe", Some(FunctionConstantValues::new())).expect("probe kernel");
	let pso = dev.new_compute_pipeline_state_with_function(&f).expect("probe pipeline");
	let cmd = queue.new_command_buffer();
	let enc = cmd.new_compute_command_encoder();
	enc.set_compute_pipeline_state(&pso);
	for (i, b) in [&input, &consts, &out].into_iter().enumerate()
	{
		enc.set_buffer(i as u64, Some(b), 0);
	}
	enc.dispatch_threads(MTLSize::new(a.len() as u64, 1, 1), MTLSize::new(32, 1, 1));
	enc.end_encoding();
	cmd.commit();
	cmd.wait_until_completed();
	assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
	unsafe { std::slice::from_raw_parts(out.contents() as *const f32, a.len() * 8) }.to_vec()
}

#[test]
fn metal_twin_is_bit_exact()
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok() || ram_core::mtl::Device::system_default().is_none()
	{
		return;
	}
	let (cm, sm) = ((MAX as f64).cos() as f32, (MAX as f64).sin() as f32);
	let a = accels();
	let got = gpu_probe(&a, [G, MAX, cm, sm]);
	for (i, [ax, ay]) in a.iter().copied().enumerate()
	{
		let (s, e) = (TiltLaw::Simple.tilt(ax, ay, G, MAX), TiltLaw::Exact.tilt(ax, ay, G, MAX));
		let q = exact_quat(ax, ay, G, cm, sm);
		let want = [s.0, s.1, e.0, e.1, q[0], q[1], q[2], q[3]];
		let gpu: [f32; 8] = got[i * 8..i * 8 + 8].try_into().unwrap();
		assert_eq!(want.map(f32::to_bits), gpu.map(f32::to_bits), "({ax}, {ay}): cpu {want:?} gpu {gpu:?}");
	}
}
