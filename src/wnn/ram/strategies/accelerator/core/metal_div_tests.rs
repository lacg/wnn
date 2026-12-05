//! `metal_div` against the live GPU (IDS-93, 05/12/2026).
//!
//! The kernels compile with the PRODUCTION options (`CompileOptions::new()`,
//! fast math on), so they divide exactly as the scorers do.
//!
//! Regenerate the table (only if a new GPU / compiler moves the reciprocal and
//! the parity test fails):
//!   cargo test -p ram_core --lib --release generate_metal_rcp_table -- --ignored

use crate::metal_div::{encode_rcp_table, metal_mean, metal_rcp, RCP_TABLE_ODD_BOUND};
use crate::mtl::{Buffer, CompileOptions, Device, MTLResourceOptions, MTLSize};

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void div_probe(device const float *a [[buffer(0)]], device const uint *n [[buffer(1)]],
	device float *out [[buffer(2)]], uint i [[thread_position_in_grid]])
{
	out[i] = a[i] / float(n[i]);
}
kernel void exp_log_probe(device const float *x [[buffer(0)]], device float *e [[buffer(1)]],
	device float *l [[buffer(2)]], uint i [[thread_position_in_grid]])
{
	e[i] = exp(x[i]);
	l[i] = log(x[i]);
}
"#;

fn shared<T>(device: &Device, v: &[T]) -> Buffer
{
	device.new_buffer_with_data(v.as_ptr() as *const _, std::mem::size_of_val(v) as u64, MTLResourceOptions::StorageModeShared)
}

/// Run `kernel` over `inputs` (one thread per element); returns `outputs` f32 arrays.
fn dispatch(device: &Device, kernel: &str, inputs: &[Buffer], outputs: usize, len: usize) -> Vec<Vec<f32>>
{
	let library = device.new_library_with_source(SRC, &CompileOptions::new()).expect("probe shader");
	let function = library.get_function(kernel, None).expect("probe kernel");
	let pipeline = device.new_compute_pipeline_state_with_function(&function).expect("probe pipeline");
	let outs: Vec<Buffer> =
		(0..outputs).map(|_| device.new_buffer((len * 4) as u64, MTLResourceOptions::StorageModeShared)).collect();
	let queue = device.new_command_queue();
	let command_buffer = queue.new_command_buffer();
	let encoder = command_buffer.new_compute_command_encoder();
	encoder.set_compute_pipeline_state(&pipeline);
	for (slot, buffer) in inputs.iter().chain(outs.iter()).enumerate()
	{
		encoder.set_buffer(slot as u64, Some(buffer), 0);
	}
	encoder.dispatch_threads(MTLSize::new(len as u64, 1, 1), MTLSize::new(256, 1, 1));
	encoder.end_encoding();
	command_buffer.commit();
	command_buffer.wait_until_completed();
	outs.iter().map(|b| unsafe { std::slice::from_raw_parts(b.contents() as *const f32, len).to_vec() }).collect()
}

/// GPU `a[i] / float(n[i])`.
fn gpu_div(device: &Device, a: &[f32], n: &[u32]) -> Vec<f32>
{
	dispatch(device, "div_probe", &[shared(device, a), shared(device, n)], 1, a.len()).remove(0)
}

/// The GPU's `1.0f / float(n)` for n in 1..=RCP_TABLE_ODD_BOUND.
fn gpu_rcp(device: &Device) -> Vec<f32>
{
	let n: Vec<u32> = (1..=RCP_TABLE_ODD_BOUND).collect();
	gpu_div(device, &vec![1.0f32; n.len()], &n)
}

/// Every quarter-valued sum a scorer can reach (0..=4n quarters) for n <= 2048,
/// four random ones per n above, up to the table bound.
fn quarter_sums() -> (Vec<f32>, Vec<u32>)
{
	let (mut a, mut n) = (Vec::new(), Vec::new());
	for d in 1u32..=2048
	{
		for q in 0..=4 * d
		{
			a.push(q as f32 / 4.0);
			n.push(d);
		}
	}
	let mut s = 0x1D5_93u64;
	for d in 2049u32..=RCP_TABLE_ODD_BOUND
	{
		for _ in 0..4
		{
			s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			a.push(((s >> 33) % (4 * d as u64 + 1)) as f32 / 4.0);
			n.push(d);
		}
	}
	(a, n)
}

/// THE parity contract: `metal_rcp` is the GPU's reciprocal for every count up
/// to 2^20, and `metal_mean` is the GPU's `sum / float(count)` on every
/// quarter-valued sum (exhaustive to 2048 neurons, sampled above).
#[test]
fn metal_mean_matches_gpu_division()
{
	let Some(device) = Device::system_default()
	else
	{
		eprintln!("skipping metal_div parity: no Metal device");
		return;
	};
	let rcp = gpu_rcp(&device);
	let wrong: Vec<u32> = (1..=RCP_TABLE_ODD_BOUND).filter(|&n| metal_rcp(n).to_bits() != rcp[n as usize - 1].to_bits()).collect();
	assert!(wrong.is_empty(), "metal_rcp differs from the GPU for {} counts, first {:?}", wrong.len(), &wrong[..wrong.len().min(8)]);
	let (a, n) = quarter_sums();
	let gpu = gpu_div(&device, &a, &n);
	let (mut mean_bad, mut ieee_bad) = (0usize, 0usize);
	for i in 0..a.len()
	{
		mean_bad += (metal_mean(a[i], n[i] as usize).to_bits() != gpu[i].to_bits()) as usize;
		ieee_bad += ((a[i] / n[i] as f32).to_bits() != gpu[i].to_bits()) as usize;
	}
	eprintln!("metal_mean: {} pairs, {mean_bad} differ from the GPU (an IEEE divide differs on {ieee_bad})", a.len());
	assert_eq!(mean_bad, 0, "metal_mean must be the GPU's division bit for bit");
	assert!(ieee_bad > 0, "the GPU divides exactly now — metal_mean may be retired");
}

/// Evidence for the one documented exception (the GPU CE kernels' exp/log):
/// Metal's fast-math exp / log are not Rust's correctly rounded f32::exp /
/// f32::ln, so a CPU twin of a CE kernel matches it only to a few ulps per
/// example. Asserts the gap exists, so a toolchain that closes it is noticed.
#[test]
fn metal_exp_log_are_not_rusts()
{
	let Some(device) = Device::system_default()
	else
	{
		return;
	};
	let x: Vec<f32> = (0..1_000_000u32).map(|i| -20.0 * i as f32 / 1_000_000.0).collect();
	let p: Vec<f32> = (1..=1_000_000u32).map(|i| i as f32 / 1_000_000.0).collect();
	let e = dispatch(&device, "exp_log_probe", &[shared(&device, &x)], 2, x.len()).remove(0);
	let l = dispatch(&device, "exp_log_probe", &[shared(&device, &p)], 2, p.len()).remove(1);
	let ulps = |a: f32, b: f32| (a.to_bits() as i64 - b.to_bits() as i64).abs();
	let exp_bad = (0..x.len()).filter(|&i| x[i].exp().to_bits() != e[i].to_bits()).count();
	let log_bad = (0..p.len()).filter(|&i| p[i].ln().to_bits() != l[i].to_bits()).count();
	let exp_max = (0..x.len()).map(|i| ulps(x[i].exp(), e[i])).max().unwrap_or(0);
	let log_max = (0..p.len()).map(|i| ulps(p[i].ln(), l[i])).max().unwrap_or(0);
	eprintln!("Metal exp vs f32::exp: {exp_bad}/1e6 differ (max {exp_max} ulp); Metal log vs f32::ln: {log_bad}/1e6 differ (max {log_max} ulp)");
	assert!(exp_bad > 0 && log_bad > 0);
}

/// Writes `metal_rcp_table.bin` from the live GPU (see the module doc).
#[test]
#[ignore]
fn generate_metal_rcp_table()
{
	let device = Device::system_default().expect("Metal device");
	let rcp = gpu_rcp(&device);
	for n in 1..=(RCP_TABLE_ODD_BOUND / 2)
	{
		assert_eq!(rcp[2 * n as usize - 1].to_bits(), (rcp[n as usize - 1] * 0.5).to_bits(), "rcp(2n) != rcp(n)/2 at n={n}");
	}
	let path = concat!(env!("CARGO_MANIFEST_DIR"), "/metal_rcp_table.bin");
	std::fs::write(path, encode_rcp_table(&rcp)).expect("write table");
	eprintln!("wrote {path}");
}
