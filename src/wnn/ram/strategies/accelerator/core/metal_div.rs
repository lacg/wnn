//! The Metal scorers' mean, reproduced bit for bit on the CPU (IDS-93, 05/12/2026).
//!
//! Every Metal scorer ends with `sum / float(count)` (sparse_forward.metal,
//! ramlm.metal, sparse_ce.metal; `count` = the cluster's neuron count). The
//! shaders compile with the default `MTLCompileOptions` — fast math ON — and
//! under fast math the Apple GPU lowers that division to `sum * rcp(count)`:
//! a hardware reciprocal followed by an IEEE f32 multiply. The reciprocal is
//! faithful but NOT correctly rounded: for about 10% of odd integers it is one
//! ulp off `RN(1/count)` (33, 41, 61, ...). An IEEE `sum / count` on the CPU
//! therefore differs from the GPU in the last bit of ~half the scores (e.g.
//! 187.5 / 250 = 0.75 on the CPU, 0.75 + 1 ulp on the GPU) — the CPU-fallback
//! drift of IDS-93.
//!
//! `metal_mean` computes `sum * metal_rcp(count)` with the GPU's reciprocal:
//! `RN(1/odd)` corrected by a per-odd-integer delta table measured on the GPU
//! (`metal_rcp_table.bin`, 2 bits per odd integer below 2^20), scaled by the
//! exact power of two `2^-tz` (the GPU's `rcp(2n) == rcp(n) / 2` for every
//! n <= 2^20 — checked by the parity test). The table and the product are
//! verified against the live GPU, for every count up to 2^20, by
//! `metal_div_tests::metal_mean_matches_gpu_division` — the test that fails if
//! a future GPU or compiler changes the reciprocal.

/// Odd integers below this bound carry a measured correction; a count whose
/// odd part is larger is computed as `RN(1/odd)` (never reached: a cluster of
/// 2^20 neurons does not fit in memory).
pub const RCP_TABLE_ODD_BOUND: u32 = 1 << 20;

/// 2 bits per odd n = 2i + 1 (i in 0..2^19), 4 per byte, low bits first:
/// 0 = RN(1/n), 1 = one ulp above, 2 = one ulp below.
static RCP_TABLE: &[u8; (RCP_TABLE_ODD_BOUND / 8) as usize] = include_bytes!("metal_rcp_table.bin");

/// The table code for odd `n` (< RCP_TABLE_ODD_BOUND).
fn rcp_code(n: u32) -> u8
{
	let i = (n >> 1) as usize;
	(RCP_TABLE[i >> 2] >> ((i & 3) * 2)) & 3
}

/// The Apple GPU's fast-math reciprocal of the integer `n` (`1.0f / float(n)`
/// in a shader). `n` must be exactly representable in f32 (n <= 2^24), which
/// every neuron count is.
pub fn metal_rcp(n: u32) -> f32
{
	if n == 0
	{
		return f32::INFINITY;
	}
	debug_assert!(n <= 1 << 24, "metal_rcp: {n} is not exact in f32");
	let tz = n.trailing_zeros();
	let odd = n >> tz;
	let rn = 1.0f32 / odd as f32;
	let base = if odd < RCP_TABLE_ODD_BOUND
	{
		match rcp_code(odd)
		{
			1 => f32::from_bits(rn.to_bits() + 1),
			2 => f32::from_bits(rn.to_bits() - 1),
			_ => rn,
		}
	}
	else
	{
		rn
	};
	// 2^-tz: exact (tz < 24), so the scaled value is the GPU's rcp(n).
	base * f32::from_bits((127 - tz) << 23)
}

/// `sum / float(count)` exactly as a Metal scorer computes it (fast math):
/// `sum * rcp(count)`. THE mean every CPU twin of a Metal scorer uses.
pub fn metal_mean(sum: f32, count: usize) -> f32
{
	sum * metal_rcp(count as u32)
}

/// The table bytes for `rcp` values measured on the GPU: `rcp[k]` is the GPU's
/// `1.0f / float(k + 1)` for k in 0..RCP_TABLE_ODD_BOUND. Used by the
/// (ignored) generator test; kept here next to the decoder it must invert.
pub fn encode_rcp_table(rcp: &[f32]) -> Vec<u8>
{
	assert_eq!(rcp.len(), RCP_TABLE_ODD_BOUND as usize, "one GPU reciprocal per integer below the bound");
	let mut out = vec![0u8; (RCP_TABLE_ODD_BOUND / 8) as usize];
	for n in (1..RCP_TABLE_ODD_BOUND).step_by(2)
	{
		let rn = (1.0f32 / n as f32).to_bits() as i64;
		let code = match rcp[n as usize - 1].to_bits() as i64 - rn
		{
			0 => 0u8,
			1 => 1,
			-1 => 2,
			d => panic!("GPU rcp({n}) is {d} ulps from RN(1/n): not a faithful reciprocal"),
		};
		let i = (n >> 1) as usize;
		out[i >> 2] |= code << ((i & 3) * 2);
	}
	out
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn powers_of_two_and_small_counts()
	{
		for k in 0..24
		{
			assert_eq!(metal_rcp(1 << k), 1.0 / (1u32 << k) as f32);
		}
		// Measured on the M4 Max: rcp(33) is one ulp below RN(1/33), and the
		// mean of 187.5 over 250 neurons is 0.75 + 1 ulp (IDS-93's first hit).
		assert_eq!(metal_rcp(33).to_bits(), (1.0f32 / 33.0).to_bits() - 1);
		assert_eq!(metal_mean(187.5, 250).to_bits(), 0.75f32.to_bits() + 1);
		assert!(metal_mean(0.0, 0).is_nan());
	}
}
