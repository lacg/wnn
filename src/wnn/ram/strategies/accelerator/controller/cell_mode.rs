//! Memory-mode-aware cell semantics for the controller (ABI 12).
//!
//! The controller substrate historically hardcoded QUAD_WEIGHTED (4-state
//! nudging cells). For the neuron-format granularity ablation (Luiz, approved
//! 12/07/2026) the controller now supports:
//!
//! - QUAD_WEIGHTED / QUAD_BINARY (2): the historical semantics —
//!   cells 0..3, weights [0, .25, .75, 1], neutral = QUAD_WEIGHTS[EMPTY_U8]
//!   = 0.75, one-step nudge training. Bit-identical to pre-ABI-12.
//! - TERNARY (0): cells FALSE(0)/TRUE(1)/EMPTY(2), weights
//!   [0, 1, TERNARY_EMPTY_VALUE=0.5] — the deterministic expected-value PLN
//!   convention (untrained cell ≡ a fair u-state coin). Neutral = 0.5.
//! - BINARY (3): classical WiSARD 1-bit cells, weight TRUE→1 else 0.
//!   Untrained decode is the FLOOR (0.0) — a single thermometer bank could
//!   only ever push one way. The controller therefore uses ANTAGONIST PAIRS
//!   (the classical RAM-network push-pull trick): each motor's `levels`
//!   output cells split into an excitatory half E (levels 0..L/2) and an
//!   inhibitory half I (levels L/2..L), decoded as
//!       decoded = 0.5 + (ΣE − ΣI) / levels ∈ [0, 1]
//!   so the EFFECTIVE neutral is 0.5 and an untrained bank decodes EXACTLY
//!   neutral. Genome layout is unchanged vs QUAD/TERNARY (same neuron count,
//!   same connection arrays) → seed-matched ablations stay clean, and at
//!   1 bit/cell vs QUAD's 2 the storage halves.
//!
//! CELL SEMANTICS LIVE IN ram_core (12/11/2026, Luiz: "they should reuse the
//! types of neurons, this should not be different codes"). Memory mode = what a
//! cell IS (`ram_core::cell_mode::CellMode`); write rule = how it is written
//! (`WriteRule`). The controller SELECTS its rule — the DAgger loop must correct
//! earlier labels as the teacher distribution shifts, so BINARY/TERNARY/PLN take
//! `WriteRule::LastWrite` (`CellMode::sequential_write_rule`; opt-in
//! `WriteRule::Vote` via --write-rule vote) and the 4-state family its nudge —
//! but the fire bit, nudge step, plants, nudge distance, coin probability and
//! the unwritten cell (`default_cell(UnwrittenLean::True)`) are the shared
//! ram_core cell_write.rs primitives (GPU: common.metal `wnn_*`).
//!
//! The bank decode TOPOLOGY (cumulative / antagonist, thermometer targets, the
//! target-levels map, the decode from weight sums) is shared substrate too:
//! `ram_core::bank_decode` (GPU twins in common.metal; CTRL-171 moved it out of
//! this file). What stays HERE is controller-specific: the fixed TERNARY empty
//! value, the neutral decode, and the cell-weight sums of a motor's cells.

use ram_core::bank_decode::{decode_from_sums, default_output_decode, DECODE_ANTAGONIST};
use ram_core::cell_mode::CellMode;
use ram_core::neuron_memory::EMPTY_U8;

/// TERNARY untrained-cell decode weight — the PLN expected-value convention
/// (Luiz rule 12/07/2026: the controller ALWAYS runs TERNARY at 0.5; with
/// 0.0 the neutral would sit at the decode floor and hover is unlearnable).
/// The same number as PLN's u-state expectation, so it is that constant.
pub const TERNARY_EMPTY_VALUE: f32 = ram_core::neuron_memory::PLN_U_EXPECTED;

// ---------------------------------------------------------------------------
// OUTPUT DECODE TOPOLOGY — orthogonal to the cell format (03/08/2026)
// ---------------------------------------------------------------------------
//
// Until now "antagonist E/I" was welded to BINARY, because BINARY *needs* it: a
// 1-bit cell reads 0 when untrained, so one thermometer bank could only ever push
// UP from the floor. The E/I split gives it a two-sided neutral.
//
// But that welded two independent things together, and it left a confound in the
// granularity ablation: BINARY beats QUAD in 4/4 dfa1l cells, and BINARY differs
// from QUAD in THREE ways at once — 1-bit vs 2-bit cells, antagonist vs cumulative
// decode, and a 0.5 vs 0.75 neutral. The ablation is labelled "granularity" but
// cannot currently distinguish which of the three is doing the work.
//
// QUAD does not NEED E/I, but that is not the same as not benefiting from it.
// QUAD's neutral is QUAD_WEIGHTS[EMPTY] = 0.75, which is not the middle: a cell can
// travel 0.75 downward (to 0.0) but only 0.25 upward (to 1.0) — a 3:1 asymmetry in
// control authority around hover, on a substrate whose whole job is symmetric
// push-pull. Under the antagonist decode an untrained QUAD bank has
// ΣE = ΣI = (L/2)·0.75, so ΣE−ΣI = 0 and the effective neutral is EXACTLY 0.5 with
// symmetric authority in both directions. The decode formula needs no change: it is
// already a weight sum, and its range stays [0,1] for any weight set in [0,1].
//
// So topology becomes a separate axis. Defaults preserve every existing result
// bit-for-bit (BINARY→antagonist, everything else→cumulative); `--output-decode`
// is what lets QUAD opt in and de-confound the ablation.
//
// The topology constants and functions live in ram_core::bank_decode (CTRL-171).

/// Validate a controller memory mode at construction — refuse unknown values
/// loudly instead of silently decoding garbage.
pub fn validate_mode(mode: u8) -> Result<(), String>
{
	CellMode::from_u8(mode).map(|_| ()).ok_or_else(|| {
		format!("unknown memory_mode {mode} (TERNARY=0, QUAD_BINARY=1, QUAD_WEIGHTED=2, BINARY=3, QSR=4, PLN=5)")
	})
}

/// The untrained-cell decode value — the delta-control neutral AND the
/// residual anchor (ABI 11 generalized). QUAD: QUAD_WEIGHTS[EMPTY_U8]=0.75.
/// TERNARY: the 0.5 PLN convention. BINARY: 0.5 — NOT the raw cell floor,
/// because the antagonist decode remaps ΣE−ΣI=0 (untrained) to 0.5.
///
/// Under the ANTAGONIST topology this is 0.5 for EVERY mode, and that is the
/// point: the two halves start at the same weight whatever that weight is, so
/// they cancel. `neutral_decode_for` is the topology-aware entry point; this
/// mode-only form is the cumulative answer and is kept for the callers that
/// legitimately have no topology in hand.
#[inline]
pub fn neutral_decode_for(mode: u8, decode: u8) -> f32
{
	if decode == DECODE_ANTAGONIST
	{
		0.5
	}
	else
	{
		neutral_decode(mode)
	}
}

///
/// DERIVED, never tabled: the decode of an untrained bank (every sparse read =
/// EMPTY_U8) under the mode's default topology — `cell_weight(EMPTY_U8, mode)`
/// for the cumulative modes, the 0.5 antagonist remap for BINARY. A table once
/// gave QUAD_BINARY 0.75 while its untrained cell reads 1.0 (WNN-3 #9).
#[inline]
pub fn neutral_decode(mode: u8) -> f32
{
	decode_motor_cells(&[EMPTY_U8; 2], mode, default_output_decode(mode))
}

/// Cell → forward weight. Delegates to the substrate's canonical
/// cell_to_weight with the controller's fixed TERNARY empty value.
#[inline]
pub fn cell_weight(cell: u8, mode: u8) -> f32
{
	ram_core::neuron_memory::cell_to_weight(cell as i64, mode, TERNARY_EMPTY_VALUE)
}

/// Decode one motor's output cells → raw decode value ∈ [0,1]: the cell-weight
/// sums (this order) through `ram_core::bank_decode::decode_from_sums`.
/// CUMULATIVE: mean cell weight. ANTAGONIST: 0.5 + (ΣE−ΣI)/levels.
///
/// The antagonist branch is weight-generic, not BINARY-specific: it sums
/// cell_weight() over each half, so it works for any weight set in [0,1]. For QUAD
/// an untrained bank gives ΣE = ΣI = (L/2)·0.75 → decoded exactly 0.5, and the
/// extremes still reach 0.0/1.0, so the range is unchanged.
#[inline]
pub fn decode_motor_cells(cells: &[u8], mode: u8, decode: u8) -> f32
{
	let levels = cells.len();
	if decode == DECODE_ANTAGONIST
	{
		let half = levels / 2;
		let sum_e: f32 = cells[..half].iter().map(|&c| cell_weight(c, mode)).sum();
		let sum_i: f32 = cells[half..].iter().map(|&c| cell_weight(c, mode)).sum();
		decode_from_sums(sum_e, sum_i, levels, decode)
	}
	else
	{
		let sum: f32 = cells.iter().map(|&c| cell_weight(c, mode)).sum();
		decode_from_sums(sum, 0.0, levels, decode)
	}
}

#[cfg(test)]
mod tests
{

	use super::*;
	use ram_core::bank_decode::{antagonist_target, DECODE_CUMULATIVE};
	use ram_core::neuron_memory::{BINARY, FALSE_U8, PLN, QSR, QUAD_BINARY, QUAD_WEIGHTED, TERNARY, TRUE_U8};

	#[test]
	fn neutral_per_mode()
	{
		assert_eq!(neutral_decode(QUAD_WEIGHTED), 0.75);
		// QUAD_BINARY reads the untrained cell (EMPTY_U8 = WEAK_TRUE) as 1.0.
		assert_eq!(neutral_decode(QUAD_BINARY), 1.0);
		assert_eq!(neutral_decode(QSR), 0.75);
		assert_eq!(neutral_decode(PLN), 0.5);
		assert_eq!(neutral_decode(TERNARY), 0.5);
		assert_eq!(neutral_decode(BINARY), 0.5);
	}

	#[test]
	fn fire_bit_semantics()
	{
		let fire = |c: u8, m: u8| CellMode::of(m).fire_bit(c);
		// QUAD MSB rule unchanged.
		for (c, want) in [(0u8, false), (1, false), (2, true), (3, true)]
		{
			assert_eq!(fire(c, QUAD_WEIGHTED), want);
		}
		// TERNARY: TRUE fires; EMPTY (untrained) and FALSE do not — the QUAD
		// MSB rule would invert this.
		assert!(fire(TRUE_U8, TERNARY));
		assert!(!fire(FALSE_U8, TERNARY));
		assert!(!fire(EMPTY_U8, TERNARY));
		// BINARY: unwritten reads EMPTY → not fired.
		assert!(fire(TRUE_U8, BINARY));
		assert!(!fire(EMPTY_U8, BINARY));
	}

	#[test]
	fn untrained_decodes_exactly_neutral_all_modes()
	{
		// The ABI-11 invariant, per mode: a bank of unwritten cells (sparse
		// read = EMPTY) decodes exactly to neutral_decode(mode).
		for mode in [TERNARY, QUAD_BINARY, QUAD_WEIGHTED, BINARY, QSR, PLN]
		{
			let cells = vec![EMPTY_U8; 256];
			assert_eq!(
				decode_motor_cells(&cells, mode, default_output_decode(mode)),
				neutral_decode(mode),
				"mode {mode}: untrained decode must equal neutral"
			);
		}
	}

	#[test]
	fn binary_antagonist_roundtrip()
	{
		// Train-target → decode inverse: for a grid of raw targets, lighting
		// exactly the antagonist target bits must decode back to ~the target.
		let levels = 256usize;
		for k in 0..=20
		{
			let d = k as f32 / 20.0;
			let cells: Vec<u8> = (0..levels)
				.map(|i| {
					if antagonist_target(d, i, levels)
					{
						TRUE_U8
					}
					else
					{
						FALSE_U8
					}
				})
				.collect();
			let decoded = decode_motor_cells(&cells, BINARY, DECODE_ANTAGONIST);
			assert!(
				(decoded - d).abs() <= 1.0 / levels as f32 + 1e-6,
				"target {d} decoded {decoded}"
			);
		}
	}

	#[test]
	fn ternary_binary_nudge_is_direct_set()
	{
		let nudge = |c: u8, t: bool, m: u8| CellMode::of(m).nudge_step(c, t);
		for mode in [TERNARY, BINARY, PLN]
		{
			assert_eq!(nudge(EMPTY_U8, true, mode), TRUE_U8);
			assert_eq!(nudge(EMPTY_U8, false, mode), FALSE_U8);
			assert_eq!(nudge(TRUE_U8, false, mode), FALSE_U8); // correctable
			assert_eq!(nudge(FALSE_U8, true, mode), TRUE_U8);
		}
		// QUAD unchanged: one step at a time.
		assert_eq!(nudge(1, true, QUAD_WEIGHTED), 2);
	}

	// ---- output-decode topology (03/08/2026) -------------------------------

	#[test]
	fn defaults_reproduce_every_pre_existing_cohort()
	{
		// The whole safety argument: with default topology, nothing moves.
		assert_eq!(default_output_decode(BINARY), DECODE_ANTAGONIST);
		for mode in [TERNARY, QUAD_WEIGHTED, QUAD_BINARY, QSR, PLN]
		{
			assert_eq!(
				default_output_decode(mode),
				DECODE_CUMULATIVE,
				"mode {mode}"
			);
		}
		// ...and the default path decodes identically to the old mode-only branch.
		for mode in [TERNARY, QUAD_WEIGHTED, BINARY]
		{
			for cells in [vec![EMPTY_U8; 64], vec![TRUE_U8; 64], vec![FALSE_U8; 64]]
			{
				let got = decode_motor_cells(&cells, mode, default_output_decode(mode));
				let want = if mode == BINARY
				{
					let h = cells.len() / 2;
					let e: f32 = cells[..h].iter().map(|&c| cell_weight(c, mode)).sum();
					let i: f32 = cells[h..].iter().map(|&c| cell_weight(c, mode)).sum();
					(0.5 + (e - i) / cells.len() as f32).clamp(0.0, 1.0)
				}
				else
				{
					let s: f32 = cells.iter().map(|&c| cell_weight(c, mode)).sum();
					(s / cells.len() as f32).clamp(0.0, 1.0)
				};
				assert_eq!(
					got, want,
					"mode {mode} default decode must match the old branch"
				);
			}
		}
	}

	#[test]
	fn quad_cumulative_neutral_is_asymmetric_and_antagonist_fixes_it()
	{
		// THE motivation, pinned as a test. Cumulative QUAD sits at 0.75, so it can
		// travel 0.75 down but only 0.25 up — 3:1 authority around hover.
		let n = neutral_decode(QUAD_WEIGHTED);
		assert_eq!(n, 0.75);
		let (down, up) = (n - 0.0, 1.0 - n);
		assert!(
			(down / up - 3.0).abs() < 1e-6,
			"expected a 3:1 asymmetry, got {down}:{up}"
		);

		// Under the antagonist decode an untrained QUAD bank cancels to EXACTLY 0.5,
		// with symmetric authority — and the range still spans the full [0,1].
		let levels = 64usize;
		let untrained = vec![EMPTY_U8; levels];
		assert_eq!(
			decode_motor_cells(&untrained, QUAD_WEIGHTED, DECODE_ANTAGONIST),
			0.5
		);
		assert_eq!(neutral_decode_for(QUAD_WEIGHTED, DECODE_ANTAGONIST), 0.5);

		// true_cell/false_cell, NOT the raw TRUE_U8/FALSE_U8: under QUAD the raw
		// TERNARY constants index QUAD_WEIGHTS[1]=0.25 and [0]=0.0, so hardcoding
		// them measures a 0.25-wide substrate. This is the exact trap CLAUDE.md
		// records as the inverted-QUAD multistage bug.
		let (on, off) = (CellMode::of(QUAD_WEIGHTED).true_cell(), CellMode::of(QUAD_WEIGHTED).false_cell());
		let mut full_up = vec![off; levels];
		for c in full_up[..levels / 2].iter_mut()
		{
			*c = on;
		}
		assert_eq!(
			decode_motor_cells(&full_up, QUAD_WEIGHTED, DECODE_ANTAGONIST),
			1.0
		);
		let mut full_down = vec![off; levels];
		for c in full_down[levels / 2..].iter_mut()
		{
			*c = on;
		}
		assert_eq!(
			decode_motor_cells(&full_down, QUAD_WEIGHTED, DECODE_ANTAGONIST),
			0.0
		);
	}

	#[test]
	fn quad_antagonist_roundtrips_like_binary_does()
	{
		// The inverse must hold for QUAD too, or the trainer cannot hit its target.
		let levels = 256usize;
		for k in 0..=20
		{
			let d = k as f32 / 20.0;
			let cells: Vec<u8> = (0..levels)
				.map(|i| {
					if antagonist_target(d, i, levels)
					{
						CellMode::of(QUAD_WEIGHTED).true_cell()
					}
					else
					{
						CellMode::of(QUAD_WEIGHTED).false_cell()
					}
				})
				.collect();
			let decoded = decode_motor_cells(&cells, QUAD_WEIGHTED, DECODE_ANTAGONIST);
			assert!(
				(decoded - d).abs() <= 1.0 / levels as f32 + 1e-6,
				"QUAD antagonist target {d} decoded {decoded}"
			);
		}
	}
}
