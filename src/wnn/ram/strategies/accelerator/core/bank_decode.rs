//! Bank decode topology — the thermometer-bank read and target layout, independent of the cell format
//! (CTRL-171, moved verbatim from ram_controller `cell_mode.rs`, 20/12/2026).
//!
//! A BANK is one output dimension's `levels` neurons. Its raw decode lives in [0, 1]:
//!
//! - CUMULATIVE (`DECODE_CUMULATIVE`): decoded = mean cell weight — the classic thermometer, the
//!   historical QUAD / TERNARY path.
//! - ANTAGONIST (`DECODE_ANTAGONIST`): the bank splits into an excitatory half E (levels 0..L/2) and an
//!   inhibitory half I (levels L/2..L); decoded = 0.5 + (ΣE − ΣI)/levels — the classical RAM push-pull
//!   pair, the historical BINARY path. An untrained bank (both halves at the same weight) decodes exactly
//!   0.5 for ANY cell format.
//!
//! The topology is orthogonal to the memory mode (03/08/2026): BINARY must be antagonist (a 1-bit bank
//! reads 0.0 untrained, so a cumulative neutral would sit on the decode floor), every other mode defaults
//! to cumulative and may opt into antagonist (`--output-decode`).
//!
//! GPU TWINS (the single shader definition, prepended to every kernel): `core/shaders/common.metal`
//! `WNN_DECODE_CUMULATIVE` / `WNN_DECODE_ANTAGONIST`, `wnn_map_target_level`, `wnn_bank_target_bit`,
//! `wnn_bank_decode_from_sums`. `bank_decode_gpu_parity` below runs them against these functions.
//!
//! Cell weights are NOT read here: the caller sums its cells' weights (`neuron_memory::cell_to_weight`
//! with its own empty value) in its own order and hands the sums to `decode_from_sums`, so every caller
//! keeps its float summation order bit for bit.

use crate::neuron_memory::BINARY;

/// Cumulative thermometer: decoded = mean cell weight. The historical QUAD/TERNARY path.
pub const DECODE_CUMULATIVE: u8 = 0;
/// Antagonist E/I halves: decoded = 0.5 + (ΣE − ΣI)/levels. The historical BINARY path.
pub const DECODE_ANTAGONIST: u8 = 1;

/// The topology a mode uses when the caller does not override it. BINARY MUST be antagonist (a single
/// 1-bit bank cannot represent a two-sided neutral at all); every other mode keeps the cumulative
/// thermometer it has always used, so every cohort measured before 03/08/2026 reproduces exactly.
#[inline]
pub fn default_output_decode(mode: u8) -> u8
{
	if mode == BINARY
	{
		DECODE_ANTAGONIST
	}
	else
	{
		DECODE_CUMULATIVE
	}
}

/// Validate an output-decode topology, and refuse the one combination that is not merely unusual but
/// incoherent: BINARY cannot use the cumulative decode, because an untrained 1-bit bank reads all-FALSE
/// → decoded 0.0, i.e. the neutral would sit on the decode floor and hover becomes unlearnable.
pub fn validate_output_decode(decode: u8, mode: u8) -> Result<(), String>
{
	match decode
	{
		DECODE_CUMULATIVE if mode == BINARY => Err(
			"output_decode=cumulative is incoherent with memory_mode=BINARY: an untrained \
			 1-bit bank decodes to 0.0, putting the neutral on the floor. BINARY requires \
			 the antagonist E/I decode."
				.to_string(),
		),
		DECODE_CUMULATIVE | DECODE_ANTAGONIST => Ok(()),
		_ => Err(format!("unknown output_decode {decode} (CUMULATIVE=0, ANTAGONIST=1)")),
	}
}

/// Antagonist thermometer target for output neuron level `level_idx` (0..levels) of a bank whose desired
/// RAW decode is `d_target` ∈ [0,1]. Inverse of `decoded = 0.5 + (ΣE − ΣI)/levels`: net = d_target − 0.5;
/// net>0 lights the first net·levels excitatory cells (levels 0..L/2), net<0 the first −net·levels
/// inhibitory cells (levels L/2..L). At the neutral target everything is FALSE → untrained ≡ trained-hover
/// ≡ 0.5. Truncation matches the QUAD thermometer convention ((p·L) as usize > i).
#[inline]
pub fn antagonist_target(d_target: f32, level_idx: usize, levels: usize) -> bool
{
	let half = levels / 2;
	let net = d_target - 0.5;
	if level_idx < half
	{
		net > 0.0 && (net * levels as f32) as usize > level_idx
	}
	else
	{
		net < 0.0 && ((-net) * levels as f32) as usize > (level_idx - half)
	}
}

/// Boolean thermometer target for output neuron level `level_idx`. CUMULATIVE: the classic thermometer.
/// ANTAGONIST: E/I pairs. The memory mode is not consulted — topology alone decides the target layout;
/// callers that want the historical behaviour pass `default_output_decode(mode)`.
#[inline]
pub fn output_target_bit(d_target: f32, level_idx: usize, levels: usize, decode: u8) -> bool
{
	if decode == DECODE_ANTAGONIST
	{
		antagonist_target(d_target, level_idx, levels)
	}
	else
	{
		(d_target * levels as f32) as usize > level_idx
	}
}

/// TARGET-LEVELS redundancy (16/08/2026, Luiz's decoupling). The thermometer target couples population
/// size to threshold resolution: N neurons per bank means N thresholds spaced 1/N apart. This map breaks
/// the coupling on the TRAINING side only: N neurons share T (<N) distinct thresholds, R = N/T contiguous
/// neurons per threshold. The sum decode is untouched — it already aggregates the redundant group.
///
/// Returns (virtual_idx, effective_levels) to feed `output_target_bit`. target_levels == 0 or >= levels ⇒
/// identity (legacy, bit-for-bit). ANTAGONIST maps the E-half onto the first T/2 and the I-half onto the
/// last T/2, so the sign structure of the code is preserved.
///
/// The map is PROPORTIONAL (idx*T/N per half), not stride-based: the NEURONS stage mutates per-genome
/// output counts to arbitrary values, so requiring levels % T == 0 would kill mid-search offspring. When T
/// divides N this reduces exactly to R=N/T contiguous neurons per threshold; otherwise group sizes differ
/// by ±1. T even under ANTAGONIST is validated by the caller (set_target_levels), not here.
#[inline]
pub fn map_target_level(level_idx: usize, levels: usize, target_levels: usize, decode: u8) -> (usize, usize)
{
	if target_levels == 0 || target_levels >= levels
	{
		return (level_idx, levels);
	}
	if decode == DECODE_ANTAGONIST
	{
		let half = levels / 2;
		let t_half = target_levels / 2;
		if level_idx < half
		{
			(level_idx * t_half / half, target_levels)
		}
		else
		{
			(t_half + (level_idx - half) * t_half / half, target_levels)
		}
	}
	else
	{
		(level_idx * target_levels / levels, target_levels)
	}
}

/// A bank's raw decode from its weight sums. ANTAGONIST: `sum_e` = ΣE (levels 0..L/2), `sum_i` = ΣI
/// (levels L/2..L) → 0.5 + (ΣE − ΣI)/levels. CUMULATIVE: `sum_e` = the whole bank's weight sum (`sum_i`
/// is ignored) → mean weight. Clamped to [0, 1]. Weight-generic: any weight set in [0, 1] keeps the range.
#[inline]
pub fn decode_from_sums(sum_e: f32, sum_i: f32, levels: usize, decode: u8) -> f32
{
	if decode == DECODE_ANTAGONIST
	{
		(0.5 + (sum_e - sum_i) / levels as f32).clamp(0.0, 1.0)
	}
	else
	{
		(sum_e / levels as f32).clamp(0.0, 1.0)
	}
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::neuron_memory::{PLN, QSR, QUAD_BINARY, QUAD_WEIGHTED, TERNARY};

	#[test]
	fn map_target_level_semantics()
	{
		// Identity: 0 and >= levels are bit-for-bit legacy.
		for idx in 0..8
		{
			assert_eq!(map_target_level(idx, 8, 0, DECODE_ANTAGONIST), (idx, 8));
			assert_eq!(map_target_level(idx, 8, 8, DECODE_ANTAGONIST), (idx, 8));
			assert_eq!(map_target_level(idx, 8, 16, DECODE_CUMULATIVE), (idx, 8));
		}
		// CUMULATIVE N=8 T=4: contiguous pairs share a threshold, order kept.
		let virt: Vec<usize> = (0..8).map(|i| map_target_level(i, 8, 4, DECODE_CUMULATIVE).0).collect();
		assert_eq!(virt, vec![0, 0, 1, 1, 2, 2, 3, 3]);
		// ANTAGONIST N=8 T=4: E-half maps onto 0..2, I-half onto 2..4 — the sign
		// structure survives (an E neuron never lands on an I threshold).
		let virt_a: Vec<usize> = (0..8).map(|i| map_target_level(i, 8, 4, DECODE_ANTAGONIST).0).collect();
		assert_eq!(virt_a, vec![0, 0, 1, 1, 2, 2, 3, 3]);
		assert!(virt_a[..4].iter().all(|&v| v < 2) && virt_a[4..].iter().all(|&v| v >= 2));
		// NON-DIVISIBLE levels (GA offspring have arbitrary counts, e.g. on=72
		// => 18 levels/motor): proportional map stays total, ordered, and
		// half-preserving — never out of range, never an error.
		for idx in 0..18
		{
			let (v, l) = map_target_level(idx, 18, 4, DECODE_ANTAGONIST);
			assert_eq!(l, 4);
			assert!(v < 4, "virt {v} out of range");
			if idx < 9
			{
				assert!(v < 2);
			}
			else
			{
				assert!(v >= 2);
			}
		}
		let vs: Vec<usize> = (0..9).map(|i| map_target_level(i, 18, 4, DECODE_ANTAGONIST).0).collect();
		assert!(vs.windows(2).all(|w| w[0] <= w[1]), "E-half order broken: {vs:?}");
		// Redundancy group members get IDENTICAL targets across the pwm range,
		// and the coarse code stays monotone within each half.
		for d10 in 0..=10
		{
			let d = d10 as f32 / 10.0;
			for g in 0..4
			{
				let (v0, l0) = map_target_level(2 * g, 8, 4, DECODE_ANTAGONIST);
				let (v1, l1) = map_target_level(2 * g + 1, 8, 4, DECODE_ANTAGONIST);
				assert_eq!(
					output_target_bit(d, v0, l0, DECODE_ANTAGONIST),
					output_target_bit(d, v1, l1, DECODE_ANTAGONIST),
					"group {g} split at d={d}"
				);
			}
		}
	}

	#[test]
	fn neutral_target_writes_nothing_on()
	{
		for i in 0..256
		{
			assert!(!antagonist_target(0.5, i, 256));
		}
	}

	#[test]
	fn defaults_keep_every_pre_existing_topology()
	{
		assert_eq!(default_output_decode(BINARY), DECODE_ANTAGONIST);
		for mode in [TERNARY, QUAD_WEIGHTED, QUAD_BINARY, QSR, PLN]
		{
			assert_eq!(default_output_decode(mode), DECODE_CUMULATIVE, "mode {mode}");
		}
	}

	#[test]
	fn target_layout_depends_on_topology_not_mode()
	{
		let levels = 64usize;
		for i in 0..levels
		{
			for d in [0.0f32, 0.25, 0.5, 0.75, 1.0]
			{
				assert_eq!(output_target_bit(d, i, levels, DECODE_ANTAGONIST), antagonist_target(d, i, levels));
				assert_eq!(output_target_bit(d, i, levels, DECODE_CUMULATIVE), (d * levels as f32) as usize > i);
			}
		}
	}

	#[test]
	fn binary_may_not_use_the_cumulative_decode()
	{
		assert!(validate_output_decode(DECODE_CUMULATIVE, BINARY).is_err());
		assert!(validate_output_decode(DECODE_ANTAGONIST, BINARY).is_ok());
		assert!(validate_output_decode(DECODE_CUMULATIVE, QUAD_WEIGHTED).is_ok());
		assert!(validate_output_decode(DECODE_ANTAGONIST, QUAD_WEIGHTED).is_ok());
		assert!(validate_output_decode(7, QUAD_WEIGHTED).is_err());
	}

	#[test]
	fn decode_from_sums_formulas()
	{
		assert_eq!(decode_from_sums(24.0, 24.0, 64, DECODE_ANTAGONIST), 0.5);
		assert_eq!(decode_from_sums(32.0, 0.0, 64, DECODE_ANTAGONIST), 1.0);
		assert_eq!(decode_from_sums(0.0, 32.0, 64, DECODE_ANTAGONIST), 0.0);
		assert_eq!(decode_from_sums(48.0, 0.0, 64, DECODE_CUMULATIVE), 0.75);
		assert_eq!(decode_from_sums(80.0, 0.0, 64, DECODE_CUMULATIVE), 1.0);
	}

	/// common.metal carries the GPU twins under the shared names (no per-shader copy anywhere).
	#[test]
	fn common_metal_declares_the_bank_decode_twins()
	{
		let src = include_str!("shaders/common.metal");
		for decl in [
			format!("constant uint WNN_DECODE_CUMULATIVE = {DECODE_CUMULATIVE}u;"),
			format!("constant uint WNN_DECODE_ANTAGONIST = {DECODE_ANTAGONIST}u;"),
			"inline uint2 wnn_map_target_level(uint level_idx, uint levels, uint target_levels, uint decode)".to_string(),
			"inline bool wnn_bank_target_bit(float d, uint level_idx, uint levels, uint decode)".to_string(),
			"inline float wnn_bank_decode_from_sums(float sum_e, float sum_i, uint levels, uint decode)".to_string(),
		]
		{
			assert!(src.contains(&decl), "common.metal lacks `{decl}`");
		}
		for shader in [
			include_str!("../controller/shaders/controller_rollout.metal"),
			include_str!("../controller/shaders/controller_bptt.metal"),
			include_str!("../controller/shaders/controller_sep.metal"),
		]
		{
			for name in ["WNN_DECODE_CUMULATIVE 0u", "WNN_DECODE_ANTAGONIST 1u", "inline uint2 ctrl_map_target_level", "inline bool ctrl_output_target_bit"]
			{
				assert!(!shader.contains(name), "a controller shader re-declares `{name}` (the twin lives in common.metal)");
			}
		}
	}

	/// GPU twin probe over the target space: every (decode, levels, target_levels, level, d) point evaluates
	/// the common.metal twins and is compared against the Rust functions — exact (bits and decoded floats).
	#[cfg(target_os = "macos")]
	const GPU_PROBE: &str = r#"
struct BankProbeIn
{
	float d;
	float sum_e;
	float sum_i;
	uint level_idx;
	uint levels;
	uint target_levels;
	uint decode;
};
kernel void bank_decode_probe(device const BankProbeIn *in [[buffer(0)]], device uint *out [[buffer(1)]],
	constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]])
{
	if (i >= n)
		return;
	BankProbeIn p = in[i];
	uint2 vl = wnn_map_target_level(p.level_idx, p.levels, p.target_levels, p.decode);
	out[i * 4u + 0u] = vl.x;
	out[i * 4u + 1u] = vl.y;
	out[i * 4u + 2u] = wnn_bank_target_bit(p.d, vl.x, vl.y, p.decode) ? 1u : 0u;
	out[i * 4u + 3u] = as_type<uint>(wnn_bank_decode_from_sums(p.sum_e, p.sum_i, p.levels, p.decode));
}
"#;

	#[cfg(target_os = "macos")]
	#[repr(C)]
	#[derive(Clone, Copy)]
	struct BankProbeIn
	{
		d: f32,
		sum_e: f32,
		sum_i: f32,
		level_idx: u32,
		levels: u32,
		target_levels: u32,
		decode: u32,
	}

	#[cfg(target_os = "macos")]
	fn probe_points() -> Vec<BankProbeIn>
	{
		let mut v = Vec::new();
		for decode in [DECODE_CUMULATIVE, DECODE_ANTAGONIST]
		{
			for levels in [2u32, 4, 8, 16, 18, 24, 64]
			{
				for target_levels in [0u32, 2, 4, 6, 8, 64]
				{
					for level_idx in 0..levels
					{
						for k in 0..=40u32
						{
							let d = k as f32 / 40.0;
							let sum_e = (k as f32 * 0.37) % (levels as f32 * 0.5 + 1.0);
							let sum_i = ((40 - k) as f32 * 0.29) % (levels as f32 * 0.5 + 1.0);
							v.push(BankProbeIn { d, sum_e, sum_i, level_idx, levels, target_levels, decode: decode as u32 });
						}
					}
				}
			}
		}
		v
	}

	/// Run the probe over `pts`, compiled with Metal fast-math ON (the rollout library's options, the
	/// default `CompileOptions`) or OFF (strict IEEE). None = no Metal device.
	#[cfg(target_os = "macos")]
	fn run_probe(pts: &[BankProbeIn], fast_math: bool) -> Option<Vec<u32>>
	{
		use crate::mtl::{CompileOptions, Device, MTLResourceOptions, MTLSize};
		let device = Device::system_default()?;
		let n = pts.len() as u32;
		let src = [include_str!("shaders/common.metal"), GPU_PROBE].join("\n");
		let opts = CompileOptions::new();
		if !fast_math
		{
			opts.set_fast_math_enabled(false);
		}
		let lib = device.new_library_with_source(&src, &opts).expect("probe compiles with common.metal");
		let func = lib.get_function("bank_decode_probe", None).expect("probe kernel");
		let pipe = device.new_compute_pipeline_state_with_function(&func).expect("probe pipeline");
		let bytes = std::mem::size_of::<BankProbeIn>() * pts.len();
		let b_in = device.new_buffer_with_data(pts.as_ptr() as *const std::ffi::c_void, bytes as u64, MTLResourceOptions::StorageModeShared);
		let b_out = device.new_buffer((pts.len() * 4 * 4) as u64, MTLResourceOptions::StorageModeShared);
		let b_n = device.new_buffer_with_data(&n as *const u32 as *const std::ffi::c_void, 4, MTLResourceOptions::StorageModeShared);
		let queue = device.new_command_queue();
		let cmd = queue.new_command_buffer();
		let enc = cmd.new_compute_command_encoder();
		enc.set_compute_pipeline_state(&pipe);
		enc.set_buffer(0, Some(&b_in), 0);
		enc.set_buffer(1, Some(&b_out), 0);
		enc.set_buffer(2, Some(&b_n), 0);
		enc.dispatch_threads(MTLSize::new(n as u64, 1, 1), MTLSize::new(64, 1, 1));
		enc.end_encoding();
		cmd.commit();
		cmd.wait_until_completed();
		Some(unsafe { std::slice::from_raw_parts(b_out.contents() as *const u32, pts.len() * 4) }.to_vec())
	}

	/// The twins agree with the CPU functions: the target-level map and the target bit EXACTLY under both
	/// compile modes; the decode from sums bit for bit under strict FP, and within f32::EPSILON (one ulp of
	/// the [0, 1] decode range; the antagonist 0.5 + q cancellation can turn the divide's 1-ulp error into
	/// several ulps of a small result) under fast-math.
	///
	/// The fast-math allowance is the PRE-EXISTING behaviour of the rollout kernel (compiled fast-math, so
	/// `sum / (float)levels` is an approximate divide; exact only for power-of-two levels), measured here
	/// rather than hidden: it is part of the CTRL-54 CPU/Metal scorer floor (ctrl54_e2e_parity_tests.rs).
	/// Making the GPU decode bit-identical needs strict FP in `wnn_bank_decode_from_sums`, which changes
	/// GPU scores for non-power-of-two levels — raised on CTRL-171 for a gated ABI, not done silently.
	#[cfg(target_os = "macos")]
	#[test]
	fn bank_decode_gpu_parity()
	{
		let pts = probe_points();
		for fast_math in [false, true]
		{
			let Some(gpu) = run_probe(&pts, fast_math)
			else
			{
				eprintln!("skipping: no Metal device");
				return;
			};
			let mut inexact = 0usize;
			for (i, p) in pts.iter().enumerate()
			{
				let decode = p.decode as u8;
				let (v, l) = map_target_level(p.level_idx as usize, p.levels as usize, p.target_levels as usize, decode);
				let bit = output_target_bit(p.d, v, l, decode);
				let dec = decode_from_sums(p.sum_e, p.sum_i, p.levels as usize, decode).to_bits();
				let ctx = format!("fast_math {fast_math}, point {i}: decode {decode} levels {} T {} idx {} d {} sums ({}, {})",
					p.levels, p.target_levels, p.level_idx, p.d, p.sum_e, p.sum_i);
				assert_eq!(&gpu[i * 4..i * 4 + 3], &[v as u32, l as u32, bit as u32], "{ctx}");
				let g = gpu[i * 4 + 3];
				if fast_math
				{
					let (gf, cf) = (f32::from_bits(g), f32::from_bits(dec));
					assert!((gf - cf).abs() <= f32::EPSILON, "{ctx}: decode {gf} vs {cf}");
					inexact += (g != dec) as usize;
					if p.levels.is_power_of_two()
					{
						assert_eq!(g, dec, "{ctx}: a power-of-two divide is exact under fast-math too");
					}
				}
				else
				{
					assert_eq!(g, dec, "{ctx}: strict-FP decode must be bit-identical");
				}
			}
			if fast_math
			{
				eprintln!("fast-math decode: {inexact}/{} points differ (<= f32::EPSILON, non-power-of-two levels only)", pts.len());
			}
		}
	}
}
