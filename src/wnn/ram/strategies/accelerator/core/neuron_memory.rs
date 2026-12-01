//! Unified Neuron Memory — single source of truth for all memory operations.
//!
//! This module consolidates constants, cell access functions, GPU export structs,
//! and memory mode definitions that were previously duplicated across:
//! - ramlm.rs (dense ternary + quad)
//! - bitwise_ramlm.rs (sequential per-genome)
//! - adaptive.rs (concurrent dense + sparse)
//! - sparse_memory.rs (DashMap sparse)
//!
//! Memory encoding (2-bit cells, 31 per 64-bit word):
//!   Ternary: FALSE=0, TRUE=1, EMPTY=2
//!   Quad:    QUAD_FALSE=0, QUAD_WEAK_FALSE=1, QUAD_WEAK_TRUE=2, QUAD_TRUE=3

use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicU32, Ordering};

// =============================================================================
// Cell Value Constants — Ternary Mode
// =============================================================================

pub const FALSE: i64 = 0;
pub const TRUE: i64 = 1;
pub const EMPTY: i64 = 2;

/// u8 variants for sparse storage (matches i64 encoding)
pub const FALSE_U8: u8 = 0;
pub const TRUE_U8: u8 = 1;
pub const EMPTY_U8: u8 = 2;

// =============================================================================
// Cell Value Constants — Quad Mode (4-state nudging)
// =============================================================================

pub const QUAD_FALSE: i64 = 0;
pub const QUAD_WEAK_FALSE: i64 = 1; // initial state for quad modes
pub const QUAD_WEAK_TRUE: i64 = 2;
pub const QUAD_TRUE: i64 = 3;

/// Weights for QUAD_WEIGHTED forward pass accumulation
pub const QUAD_WEIGHTS: [f32; 4] = [0.0, 0.25, 0.75, 1.0];

/// The EXPECTED read of an untrained 3-state u-cell under the PLN fair coin
/// (0.5). PLN's deterministic weight, its coin probability, and the drone
/// controller's fixed TERNARY empty value all name this one number. GPU twin:
/// common.metal `WNN_PLN_U_EXPECTED`.
pub const PLN_U_EXPECTED: f32 = 0.5;

// =============================================================================
// Bit-Packing Constants
// =============================================================================

pub const BITS_PER_CELL: usize = 2;
pub const CELLS_PER_WORD: usize = 31; // 62 bits / 2 = 31 cells per i64 word
pub const CELL_MASK: i64 = 0b11;

// =============================================================================
// Memory Mode Constants
// =============================================================================

pub const TERNARY: u8 = 0;
pub const QUAD_BINARY: u8 = 1;
pub const QUAD_WEIGHTED: u8 = 2;
/// Classical WiSARD/N-tuple RAM (Luiz 12/07/2026 — the IJCNN-2004 lineage arm
/// of the granularity ablation): SEMANTICALLY 1 bit per cell. Cells hold
/// FALSE(0)/TRUE(1) in the ternary encoding; training is one-shot own-class
/// set-TRUE (negatives IGNORED — per-discriminator classical training),
/// order-independent by construction. Unwritten → FALSE → weight 0
/// ("never seen → no vote"; empty_value unused). Physical packing stays the
/// shared 2-bit fabric — FPGA projections should count 1 bit/cell.
pub const BINARY: u8 = 3;
/// QSR (Luiz 14/07/2026): the STOCHASTIC sibling of QUAD_WEIGHTED — a 4-step
/// MPLN. Identical to QUAD in EVERY respect (4 states, nudge-lattice training,
/// WEAK_FALSE default, canonicalization) EXCEPT the read: instead of QUAD's
/// deterministic graded weight, a QSR read FIRES a seeded coin whose TRUE-
/// probability IS the QUAD weight — WEAK_FALSE(1)=25% TRUE, WEAK_TRUE(2)=75%
/// TRUE, FALSE/TRUE deterministic. In expectation QSR ≡ QUAD (linearity); the
/// ablation is the sampling variance (stochastic firing as implicit
/// regularisation). Reproducible: the coin is a hash-PRNG seeded per read, so a
/// fixed run_seed → identical output (parity holds) while varying the seed
/// across an n-run cohort gives genuine run-to-run variation.
pub const QSR: u8 = 4;
/// PLN (Luiz 14/07/2026): the STOCHASTIC sibling of TERNARY — the 3-state
/// (FALSE / u / TRUE) analogue of what QSR is to QUAD. Identical to TERNARY in
/// EVERY respect (3-state cells, same nudge/vote training, EMPTY default,
/// packing) EXCEPT the read: TERNARY decodes the untrained u-state (EMPTY)
/// deterministically to empty_value (0.5, its fair-coin EXPECTED value); a PLN
/// read instead FIRES a fair coin on the u-state — EMPTY → 50% TRUE, while
/// FALSE(0)/TRUE(1) stay deterministic. In expectation PLN ≡ TERNARY@0.5
/// (linearity); the ablation is the sampling variance (stochastic firing as
/// implicit regularisation). Reproducible via the same seeded hash-PRNG as QSR
/// (qsr_key/qsr_hash), so a fixed run_seed → identical output (parity holds).
pub const PLN: u8 = 5;

// =============================================================================
// Cell → Weight Conversion (forward-pass scoring)
// =============================================================================

/// Convert a raw cell value to a forward-pass weight based on memory mode.
///
/// - TERNARY: FALSE=0.0, TRUE=1.0, EMPTY=empty_value
/// - QUAD_WEIGHTED: QUAD_WEIGHTS[cell] = [0.0, 0.25, 0.75, 1.0]
///   (`empty_value` is unused — WEAK_FALSE=0.25 is the initial/baseline state)
/// - QUAD_BINARY: cell >= WEAK_TRUE → 1.0 else 0.0 (4-state cells, binary read)
/// - BINARY: TRUE(1)=1.0, everything else (FALSE/EMPTY/stray)=0.0 — the
///   classical 1-bit read; empty_value unused
///
/// This is THE single source of truth for CPU-side cell scoring. Never
/// hardcode `FALSE => 0.0, TRUE => 1.0` at a call site: ternary and quad
/// encodings agree only on cell 0, so a raw ternary match in QUAD mode
/// scores WEAK_FALSE as 1.0 and TRUE as 0.25 — silently inverted.
#[inline(always)]
pub fn cell_to_weight(cell: i64, memory_mode: u8, empty_value: f32) -> f32
{
	match memory_mode
	{
		// QSR shares QUAD's weights here — this is its EXPECTED value, the
		// deterministic fallback for any path that hasn't wired the stochastic
		// read (cell_to_weight_rng). Stochastic scoring paths call the _rng form.
		QUAD_WEIGHTED | QSR => QUAD_WEIGHTS[cell.clamp(0, 3) as usize],
		// QUAD_BINARY: 4-state nudging cells, BINARY read — WEAK_TRUE/TRUE fire,
		// WEAK_FALSE/FALSE do not (MemoryMode docs: "cell >= 2 → true"). Until
		// 12/09/2026 this arm shared QUAD_WEIGHTED's graded weight while
		// sparse_forward.metal thresholded, so the mode scored graded on CPU and
		// dense groups but thresholded on GPU sparse groups. Never flown; the
		// forward.rs parity sweep now covers every mode so it cannot recur.
		QUAD_BINARY =>
		{
			if cell >= QUAD_WEAK_TRUE
			{
				1.0
			}
			else
			{
				0.0
			}
		}
		BINARY =>
		{
			if cell == TRUE
			{
				1.0
			}
			else
			{
				0.0
			}
		}
		// PLN shares TERNARY's cells but its u-state read is a fair coin; this
		// deterministic form returns the coin's EXPECTED value (0.5), the
		// fallback for any path that hasn't wired the stochastic read
		// (cell_to_weight_rng). Stochastic scoring paths call the _rng form.
		PLN => match cell
		{
			FALSE => 0.0,
			TRUE => 1.0,
			_ => PLN_U_EXPECTED,
		},
		_ => match cell
		{
			FALSE => 0.0,
			TRUE => 1.0,
			_ => empty_value,
		},
	}
}

/// Deterministic hash-PRNG (splitmix64 finalizer). Fold a per-read key —
/// e.g. run_seed, neuron index, address, example index — into one u64, mix here,
/// and the top bits give a reproducible uniform. CPU and GPU compute the SAME
/// value from the same key, so QSR parity holds at a fixed seed.
#[inline(always)]
pub fn qsr_hash(key: u64) -> u64
{
	let mut x = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
	x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
	x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
	x ^ (x >> 31)
}

/// QSR stochastic read: fire TRUE (1.0) with probability = QUAD_WEIGHTS[cell],
/// else 0.0. `rng` is a mixed u64 (from `qsr_hash`); its top 24 bits form a
/// uniform in [0,1). WEAK_FALSE(1)→25% TRUE, WEAK_TRUE(2)→75% TRUE, FALSE(0) and
/// TRUE(3) deterministic. This is the ONLY behavioural difference from QUAD.
#[inline(always)]
pub fn qsr_coin(cell: i64, rng: u64) -> f32
{
	let p = QUAD_WEIGHTS[cell.clamp(0, 3) as usize];
	// Top 24 bits → uniform in [0,1); f32-precise and cheap on GPU too.
	let u = (rng >> 40) as f32 / (1u64 << 24) as f32;
	if u < p
	{
		1.0
	}
	else
	{
		0.0
	}
}

/// PLN stochastic read: the 3-state (FALSE/u/TRUE) stochastic sibling of
/// TERNARY. FALSE(0)→0.0, TRUE(1)→1.0 deterministic; the untrained u-state
/// EMPTY(2) fires a FAIR coin (50% TRUE). `rng` is a mixed u64 (from `qsr_key`);
/// its top 24 bits form a uniform in [0,1). Expected value on the u-state = 0.5
/// = TERNARY@0.5's deterministic read (so PLN ≡ TERNARY in expectation). The
/// coin probability is FIXED at 0.5 (independent of empty_value) by design.
#[inline(always)]
pub fn pln_coin(cell: i64, rng: u64) -> f32
{
	match cell
	{
		FALSE => 0.0,
		TRUE => 1.0,
		// u-state: fair coin. Same top-24-bit uniform extraction as qsr_coin,
		// so CPU and GPU draw identical coins from the same key.
		_ =>
		{
			let u = (rng >> 40) as f32 / (1u64 << 24) as f32;
			if u < PLN_U_EXPECTED
			{
				1.0
			}
			else
			{
				0.0
			}
		}
	}
}

/// cell → weight WITH stochastic support. For QSR/PLN, flips the seeded coin
/// (`qsr_coin`/`pln_coin`) using `rng`; every other mode ignores `rng` and
/// matches `cell_to_weight` exactly — so a call site can pass rng
/// unconditionally and non-stochastic behaviour is byte-identical.
#[inline(always)]
pub fn cell_to_weight_rng(cell: i64, memory_mode: u8, empty_value: f32, rng: u64) -> f32
{
	match memory_mode
	{
		QSR => qsr_coin(cell, rng),
		PLN => pln_coin(cell, rng),
		_ => cell_to_weight(cell, memory_mode, empty_value),
	}
}

/// Per-read QSR key: fold (run_seed, neuron, address, example) into one mixed
/// u64 for `qsr_coin`. Distinct odd multipliers decorrelate the components, then
/// the splitmix finalizer (`qsr_hash`) avalanches. MUST match common.metal
/// `wnn_qsr_key` so CPU and GPU draw the identical coin at a fixed seed.
#[inline(always)]
pub fn qsr_key(run_seed: u64, neuron_idx: u64, address: u64, example_idx: u64) -> u64
{
	let k = run_seed
		^ example_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)
		^ neuron_idx.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
		^ address.wrapping_mul(0x1656_67B1_9E37_79F9);
	qsr_hash(k)
}

// =============================================================================
// Per-call evaluation settings (D2: replaces the process-global atomics)
// =============================================================================

/// Per-call evaluation settings, threaded from the PyO3 boundary down the
/// train/eval call chain. Replaces the former process-global atomics
/// (EMPTY_VALUE_BITS, MEMORY_MODE, adaptive::NORMAL_CLASS / FITNESS_*) so two
/// evaluations with different settings can safely coexist and a call's
/// effective configuration is visible in its signature.
#[derive(Clone, Copy, Debug)]
pub struct EvalSettings
{
	/// Contribution of EMPTY cells in the TERNARY forward pass
	/// (ignored in QUAD modes — WEAK_FALSE=0.25 is the baseline).
	pub empty_value: f32,
	/// TERNARY / QUAD_BINARY / QUAD_WEIGHTED (project default: 2).
	pub memory_mode: u8,
	/// Which class index is "normal/benign" for FPR computation
	/// (1 when flip_labels is active).
	pub normal_class: usize,
	/// (w_ce, w_f1, w_fpr, w_acc): when Some, threshold sweeps maximize
	/// fitness instead of F1.
	pub fitness_weights: Option<(f32, f32, f32, f32)>,
	/// QSR per-run seed for the stochastic coin. Varies the seeded hash-PRNG
	/// across a cohort's runs while a fixed value stays reproducible (parity).
	/// Ignored by every non-QSR mode, so 0 keeps QUAD/TERNARY/BINARY byte-identical.
	pub run_seed: u64,
	/// Coverage-aware scoring (28/08/2026): a SPARSE lookup miss contributes
	/// weight 0.0 ("no evidence") instead of the mode's empty cell, which in
	/// QUAD is WEAK_FALSE = 0.25 and therefore outranks a LEARNED rejection
	/// (FALSE = 0.0). See `metal_sparse::default_cell_for_coverage` and
	/// docs/COVERAGE_AWARE_SCORER_SPEC.md. Dense groups are unaffected by
	/// construction. `false` is bit-exact today's behaviour.
	pub coverage_aware: bool,
	/// Per-flow MAJORITY-VOTE write rule (`ids_write_rule="vote"`): BINARY /
	/// TERNARY / PLN train through `WriteRule::Vote(share)` instead of Set /
	/// the TRUE-wins lattice. Ignored by the 4-state family. `None` is
	/// bit-exact the mode's own writer; `Some(VoteShare::MAJORITY)` is the
	/// plain vote (worker ABI 19); any other share is the IDS-56 min-share
	/// vote (`ids_vote_share` θ, worker ABI 28).
	pub write_vote: Option<crate::vote_share::VoteShare>,
	/// Two-cluster binary GA fitness (`ids_two_cluster_fitness_f1="attack"`):
	/// the K = 2 search reports the ATTACK class's F1 instead of the 2-class
	/// macro F1 (`adaptive::search_f1_fpr`). Ignored for K != 2; `false` is
	/// bit-exact today's behaviour.
	pub fitness_attack_f1: bool,
}

impl EvalSettings
{
	/// The writer every trainer under these settings applies.
	#[inline]
	pub fn write_rule(&self) -> crate::cell_mode::WriteRule
	{
		crate::cell_mode::WriteRule::resolve(self.memory_mode, self.write_vote)
	}
}

impl Default for EvalSettings
{
	fn default() -> Self
	{
		Self {
			empty_value: 0.0,
			memory_mode: QUAD_WEIGHTED,
			normal_class: 0,
			fitness_weights: None,
			run_seed: 0,
			coverage_aware: false,
			write_vote: None,
			fitness_attack_f1: false,
		}
	}
}

// D2 (11/06/2026): the EMPTY_VALUE_BITS / MEMORY_MODE process globals were
// deleted — empty_value and memory_mode now travel in EvalSettings (or as
// explicit parameters) from the PyO3 boundary down every call chain.

// =============================================================================
// GPU Export Struct (unified from adaptive.rs + sparse_memory.rs)
// =============================================================================

/// GPU-compatible sparse memory export — sorted arrays for binary search on Metal.
///
/// Per-neuron layout:
///   keys[offsets[n]..offsets[n]+counts[n]] — sorted addresses
///   values[offsets[n]..offsets[n]+counts[n]] — corresponding cell values
#[derive(Clone)]
pub struct SparseGpuExport
{
	/// Sorted keys for all neurons, concatenated
	pub keys: Vec<u64>,
	/// Values corresponding to keys (0=FALSE, 1=TRUE, 2=EMPTY for ternary;
	/// 0-3 for quad)
	pub values: Vec<u8>,
	/// Start offset for each neuron in keys array
	pub offsets: Vec<u32>,
	/// Number of entries for each neuron
	pub counts: Vec<u32>,
	/// Total number of neurons
	// KEPT-API: GPU-export contract completeness (mirrors offsets/counts shape)
	#[allow(dead_code)]
	pub num_neurons: usize,
}

impl SparseGpuExport
{
	/// CPU binary search lookup (for verification/fallback)
	#[inline]
	// KEPT-API: CPU verification twin of the Metal binary-search lookup (parity debugging)
	#[allow(dead_code)]
	pub fn lookup(&self, neuron_idx: usize, address: u64) -> u8
	{
		let start = self.offsets[neuron_idx] as usize;
		let count = self.counts[neuron_idx] as usize;

		if count == 0
		{
			return EMPTY_U8;
		}

		let end = start + count;
		let keys_slice = &self.keys[start..end];

		match keys_slice.binary_search(&address)
		{
			Ok(idx) => self.values[start + idx],
			Err(_) => EMPTY_U8,
		}
	}

	/// Total memory size in bytes
	// KEPT-API: export introspection (debug/telemetry symmetry)
	#[allow(dead_code)]
	pub fn memory_size(&self) -> usize
	{
		self.keys.len() * 8 + self.values.len() + self.offsets.len() * 4 + self.counts.len() * 4
	}

	/// Total number of entries across all neurons
	// KEPT-API: export introspection (debug/telemetry symmetry)
	#[allow(dead_code)]
	pub fn total_entries(&self) -> usize
	{
		self.keys.len()
	}
}

// =============================================================================
// Cell Access Functions — Sequential (non-atomic, single-thread per genome)
// =============================================================================

// =============================================================================
// GPU Training Metadata (shared with Metal shader)
// =============================================================================

/// Per-neuron metadata for GPU address computation during training.
/// Passed to Metal `train_compute_addresses` kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NeuronTrainMeta
{
	/// Number of address bits for this neuron
	pub bits: u32,
	/// Offset into the flat connections array for this neuron's connections
	pub conn_offset: u32,
}

/// Parameters for GPU training address computation kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TrainAddressParams
{
	/// Number of training examples
	pub num_examples: u32,
	/// Words per example in packed_input (ceil(total_input_bits / 64))
	pub words_per_example: u32,
	/// Total number of neurons across all clusters
	pub total_neurons: u32,
	/// Padding for 16-byte alignment
	pub _pad: u32,
}

// =============================================================================
// Address Computation
// =============================================================================
//
// A RAM neuron's address is a NAME for the tuple of input bits it observes: the
// only operation ever performed on it is equality (map lookup, sorted-key
// binary search). Any injective naming yields the identical neuron.
//
// Up to WIDE_ADDRESS_THRESHOLD bits the name is the tuple's MSB-first integer —
// exactly the historical value, so every run at <= 64 bits is bit-reproducible
// and the controller's structural address ops (cell_remap: A = P*2^w + S) keep
// working. Above it the shift `1 << (bits-1-i)` used to WRAP (release builds
// mask the shift count), so slots i and i+64 OR-folded onto one bit: a "96-bit"
// neuron was a 64-bit neuron with 32 input pairs merged, and the OR biased
// P(bit=1) from 0.5 to 0.75 so the folded addresses clustered. Confirmed
// 29/08/2026; 214 completed flows carried >64-bit winners (memory:
// project_bits_above_64_or_fold). Luiz: NO cap — b=1024 and beyond must work.
//
// Wide tuples are therefore named by a fixed 64-bit mix of their ceil(bits/64)
// words (compute_address_wide). Deterministic (same tuple -> same name, always),
// unbiased, and the key stays u64 so SparseMemory, export_for_gpu and the Metal
// binary search are untouched. The one fine print is a 64-bit birthday
// collision between two DIFFERENT tuples: ~K^2 / 2^65 per neuron, ~1e-9 at
// K=200k keys. `wnn_compute_address_u64` in core/shaders/common.metal is the
// GPU twin — same constants, same word layout; cargo parity tests hold them
// equal at 96 and 200 bits.

/// Widths at or below this are named by the raw MSB-first integer (identity).
pub const WIDE_ADDRESS_THRESHOLD: usize = 64;

/// splitmix64 finalizer — a bijection on u64 (Metal twin: wnn_mix64).
#[inline]
pub fn mix64(mut x: u64) -> u64
{
	x ^= x >> 30;
	x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
	x ^= x >> 27;
	x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
	x ^= x >> 31;
	x
}

/// Seed of the wide chain; folds `bits` in so equal tuples of different widths
/// still get different names.
#[inline]
fn wide_seed(bits_per_neuron: usize) -> u64
{
	0x9E37_79B9_7F4A_7C15 ^ (bits_per_neuron as u64)
}

/// Name a tuple wider than WIDE_ADDRESS_THRESHOLD. `bit_at(i)` is the value of
/// connection slot i (i in 0..bits). Slots are packed 64 per word, slot i at
/// bit (63 - i%64) (MSB-first within the word, like the raw path); each full
/// word — and the final partial one — is mixed into the running hash.
#[inline]
pub fn compute_address_wide(bits_per_neuron: usize, bit_at: impl Fn(usize) -> bool) -> u64
{
	let mut h = wide_seed(bits_per_neuron);
	let mut word: u64 = 0;
	for i in 0..bits_per_neuron
	{
		if bit_at(i)
		{
			word |= 1u64 << (63 - (i & 63));
		}
		if (i & 63) == 63 || i + 1 == bits_per_neuron
		{
			h = mix64(h ^ word);
			word = 0;
		}
	}
	h
}

/// THE address definition every CPU reader shares (GPU twin:
/// `wnn_compute_address_u64` in common.metal). Slot i holds `connections[i]`;
/// a NEGATIVE connection is padding — the -1 prefix-pad of a mixed-bits group
/// (`reorganize_connections_for_gpu`) — and contributes a 0 bit at its slot,
/// exactly as the Metal kernels skip it. Until 12/10/2026 the CPU readers cast
/// -1 to usize::MAX and read out of bounds (debug panic / release garbage) on
/// every mixed-bits group; the GPU scorers were right.
///
/// A neuron's name depends only on its OWN tuple: the leading -1 prefix-pad
/// slots are stripped before naming (30/11/2026). Up to 64 bits that is a
/// no-op (pads are leading zeros of the same integer). Above 64 bits the name
/// is a width-seeded hash, and the scorers name a narrower neuron from its
/// padded slots at the GROUP width while every trainer names it from its own
/// unpadded tuple — so before this every neuron narrower than its group's max
/// missed every trained cell whenever that max exceeded 64 bits (an 80b
/// neuron in a 160b group, a 48b one in a 100b group). Only LEADING negatives
/// are pads; an interior negative stays a 0 bit at its slot.
///
/// `read(idx)` returns input bit `idx` (idx >= 0 guaranteed). Narrow widths
/// stop at the end of `connections` (`take`, the historical reader contract).
#[inline(always)]
fn address_over(connections: &[i64], bits_per_neuron: usize, read: impl Fn(usize) -> bool) -> u64
{
	let bit = |conn: i64| conn >= 0 && read(conn as usize);
	if bits_per_neuron > WIDE_ADDRESS_THRESHOLD
	{
		let pad = connections[..bits_per_neuron].iter().take_while(|&&c| c < 0).count();
		let (own, own_bits) = (&connections[pad..bits_per_neuron], bits_per_neuron - pad);
		if own_bits > WIDE_ADDRESS_THRESHOLD
		{
			return compute_address_wide(own_bits, |i| bit(own[i]));
		}
		return own.iter().enumerate().fold(0u64, |a, (i, &c)| a | ((bit(c) as u64) << (own_bits - 1 - i)));
	}
	let mut address: u64 = 0;
	for (i, &conn) in connections.iter().take(bits_per_neuron).enumerate()
	{
		address |= (bit(conn) as u64) << (bits_per_neuron - 1 - i);
	}
	address
}

/// Input bit `idx` of a `PackedBits::packed_row` (LSB-first within byte).
#[inline(always)]
fn packed_byte_bit(packed_row: &[u8], idx: usize) -> bool
{
	(packed_row[idx >> 3] >> (idx & 7)) & 1 == 1
}

/// Compute memory address from boolean input bits (MSB-first).
#[inline]
pub fn compute_address(input_bits: &[bool], connections: &[i64], bits_per_neuron: usize) -> usize
{
	address_over(connections, bits_per_neuron, |idx| input_bits[idx]) as usize
}

/// Compute memory address from a bit-packed row (LSB-first within byte).
///
/// Identical semantics to `compute_address` but reads from `PackedBits::packed_row(i)`
/// output (a `&[u8]` of `bytes_per_row` bytes) instead of a `&[bool]` slice.
/// Used by adaptive.rs after the Phase 2 PackedBits migration.
#[inline]
pub fn compute_address_packed_bytes(
	packed_row: &[u8],
	connections: &[i64],
	bits_per_neuron: usize,
) -> usize
{
	address_over(connections, bits_per_neuron, |idx| packed_byte_bit(packed_row, idx)) as usize
}

/// Sparse variant of `compute_address_packed_bytes` (returns u64 for high-bit neurons).
#[inline]
// KEPT-API: canonical sparse twin of compute_address_packed_bytes (single source of truth API)
#[allow(dead_code)]
pub fn compute_address_packed_bytes_sparse(
	packed_row: &[u8],
	connections: &[i64],
	bits_per_neuron: usize,
) -> u64
{
	address_over(connections, bits_per_neuron, |idx| packed_byte_bit(packed_row, idx))
}

/// Compute memory address from packed u64 input bits (8x less memory bandwidth).
#[inline]
pub fn compute_address_packed(
	packed_words: &[u64],
	connections: &[i64],
	bits_per_neuron: usize,
) -> usize
{
	address_over(connections, bits_per_neuron, |idx| (packed_words[idx / 64] >> (idx % 64)) & 1 == 1) as usize
}

/// Compute address for sparse storage (returns u64 for high-bit neurons).
#[inline]
pub fn compute_address_sparse(
	input_bits: &[bool],
	connections: &[i64],
	bits_per_neuron: usize,
) -> u64
{
	address_over(connections, bits_per_neuron, |idx| input_bits[idx])
}

// =============================================================================
// Helper: Build empty word for initialization
// =============================================================================

/// Build a 64-bit word with all 31 cells set to the given 2-bit value.
pub fn build_empty_word(cell_value: i64) -> i64
{
	(0..31i64).fold(0i64, |acc, i| acc | (cell_value << (i * 2)))
}

/// Build the empty word for a given memory mode.
pub fn empty_word_for_mode(memory_mode: u8) -> i64
{
	match memory_mode
	{
		QUAD_BINARY | QUAD_WEIGHTED | QSR => build_empty_word(QUAD_WEAK_FALSE),
		// BINARY: unwritten = FALSE(0) → dense words are all-zero (a literal
		// bit-array semantically; "never seen → no vote").
		BINARY => build_empty_word(FALSE),
		_ => build_empty_word(EMPTY),
	}
}

// =============================================================================
// Helper: Words per neuron
// =============================================================================

/// Compute the number of 64-bit words needed per neuron for a given bit width.
#[inline]
pub fn words_per_neuron(bits: usize) -> usize
{
	let addresses = 1usize << bits;
	(addresses + CELLS_PER_WORD - 1) / CELLS_PER_WORD
}

// =============================================================================
// Packing: Bool → u64 (for GPU input)
// =============================================================================

/// PackedBits as the GPU's u64 words (LSB-first within u64), plus words per row.
///
/// Since 13/10/2026 this is a zero-copy BORROW: PackedBits stores its rows
/// 8-byte padded in a page-aligned buffer, so its memory already IS this
/// layout. Before, every call re-packed the whole matrix into a fresh Vec<u64>
/// (6.9 GB per k-fold call at 46M rows). The words are bit-identical to the old
/// re-pack (`packed_bits` test `word_view_equals_legacy_repack_for_every_width`).
pub fn pack_packed_to_u64(packed: &crate::packed_bits::PackedBits) -> (&[u64], usize)
{
	(packed.as_u64_words(), packed.words_per_row())
}

/// Pack flat bool slice into u64 words (LSB-first, matching Metal shader bit extraction).
/// Returns (packed_data, words_per_example).
pub fn pack_bools_to_u64(
	bools: &[bool],
	num_examples: usize,
	total_bits: usize,
) -> (Vec<u64>, usize)
{
	let words_per_example = (total_bits + 63) / 64;
	let mut packed = vec![0u64; num_examples * words_per_example];
	for ex in 0..num_examples
	{
		let bits_off = ex * total_bits;
		let pack_off = ex * words_per_example;
		for i in 0..total_bits
		{
			if bools[bits_off + i]
			{
				packed[pack_off + i / 64] |= 1u64 << (i % 64);
			}
		}
	}
	(packed, words_per_example)
}

// =============================================================================
// ClusterStorage — Per-Cluster Dense/Sparse Memory
// =============================================================================

/// Auto-compute the optimal sparse threshold for a genome to fit within target_bytes.
///
/// Tries thresholds from max_bits down to 0, returns the highest (= most dense = fastest)
/// threshold where the total estimated memory fits the budget.
/// Returns usize::MAX if all-dense fits.
pub fn auto_sparse_threshold(
	max_bits_per_cluster: &[usize],
	neurons_per_cluster: &[usize],
	target_bytes: u64,
	expected_train: usize,
) -> usize
{
	// Try all-dense first (fastest path)
	let all_dense: u64 = max_bits_per_cluster
		.iter()
		.zip(neurons_per_cluster.iter())
		.map(|(&b, &n)| {
			let wpn = words_per_neuron(b);
			(n * wpn * 8) as u64
		})
		.sum();
	if all_dense <= target_bytes
	{
		return usize::MAX;
	}

	// Find max bits in this genome
	let max_bits = *max_bits_per_cluster.iter().max().unwrap_or(&0);

	// Try thresholds from max_bits-1 down to 0
	// Each step makes one more bit-width level sparse
	for threshold in (0..max_bits).rev()
	{
		let est: u64 = max_bits_per_cluster
			.iter()
			.zip(neurons_per_cluster.iter())
			.map(|(&b, &n)| ClusterStorage::estimated_bytes(n, b, threshold, expected_train))
			.sum();
		if est <= target_bytes
		{
			return threshold;
		}
	}

	0 // all sparse as last resort
}

/// Per-cluster neuron memory — either dense (bit-packed) or sparse (HashMap).
///
/// Dense: bit-packed `Vec<i64>`, 31 cells per word. Fast for small address spaces.
/// Sparse: `Vec<FxHashMap<u32, u8>>`, one map per neuron. Compact for large address spaces.
///
/// Uses `FxHashMap` (non-concurrent) since `bitwise_ramlm.rs` trains sequentially per genome.
pub enum ClusterStorage
{
	Dense
	{
		words: Vec<i64>,
		words_per_neuron: usize,
		num_neurons: usize,
		empty_word: i64,
		/// OI training (QUAD only): parallel u32 packed counter per (neuron, address).
		/// Length = num_neurons * addresses_per_neuron. Lives only during an OI
		/// training pass; binned into `words` and freed at commit. Sequential
		/// (no atomics) — ClusterStorage is used single-thread per genome.
		oi_counters: Option<Vec<u32>>,
		/// TERNARY training vote buffer: parallel f32 vote per (neuron, address).
		/// Lives only during a TERNARY training pass; sign-binned into `words`
		/// and freed at commit. Replaces the function-local vote storage in
		/// bitwise_ramlm so all training paths share the init/accumulate/commit
		/// shape.
		ternary_votes: Option<Vec<f32>>,
		/// Number of addresses per neuron (= 1 << bits). Needed for OI counter
		/// and ternary-vote indexing since `words_per_neuron * CELLS_PER_WORD`
		/// can have rounding padding that doesn't match the actual address space.
		addresses_per_neuron: usize,
	},
	Sparse
	{
		neurons: Vec<FxHashMap<u32, u8>>,
		num_neurons: usize,
		/// Default cell value for unvisited addresses (EMPTY_U8 for ternary, 1 for quad).
		empty_cell: u8,
		/// OI training (QUAD only): per-neuron counter maps storing packed (obs, net) values.
		oi_counter_maps: Option<Vec<FxHashMap<u32, u32>>>,
		/// TERNARY training vote maps: per-neuron HashMap of f32 votes.
		ternary_vote_maps: Option<Vec<FxHashMap<u32, f32>>>,
	},
}

impl ClusterStorage
{
	/// Widest sparse cluster the u32-keyed maps can hold without aliasing.
	pub const MAX_SPARSE_BITS: usize = 32;

	/// IDS-81 guard (Luiz 27/11: refuse, do not rekey): the sparse maps key a
	/// cell by `u32`, so a sparse cluster wider than 32 bits would silently
	/// merge distinct addresses. The LM bitwise / multistage paths never fly
	/// such widths; refuse them loudly instead of training a corrupt memory.
	pub fn check_sparse_width(bits: usize) -> Result<(), String>
	{
		if bits > Self::MAX_SPARSE_BITS
		{
			return Err(format!(
				"ClusterStorage: a sparse LM cluster of {bits} bits is wider than 32 bits \
				 (u32-keyed cells would alias addresses) — refused (IDS-81)"
			));
		}
		Ok(())
	}

	/// Create storage for a cluster. Uses dense if `bits <= threshold`, sparse otherwise.
	/// Panics (`check_sparse_width`) on a sparse cluster wider than 32 bits.
	pub fn new(
		num_neurons: usize,
		bits: usize,
		threshold: usize,
		empty_word: i64,
		memory_mode: u8,
	) -> Self
	{
		if bits <= threshold
		{
			let wpn = words_per_neuron(bits);
			ClusterStorage::Dense {
				words: vec![empty_word; num_neurons * wpn],
				words_per_neuron: wpn,
				num_neurons,
				empty_word,
				oi_counters: None,
				ternary_votes: None,
				addresses_per_neuron: 1usize << bits,
			}
		}
		else
		{
			if let Err(e) = Self::check_sparse_width(bits)
			{
				panic!("{e}");
			}
			let empty_cell = match memory_mode
			{
				QUAD_BINARY | QUAD_WEIGHTED | QSR => 1, // QUAD_WEAK_FALSE
				BINARY => FALSE_U8,                     // classical: unwritten = FALSE
				_ => EMPTY_U8,
			};
			ClusterStorage::Sparse {
				neurons: (0..num_neurons).map(|_| FxHashMap::default()).collect(),
				num_neurons,
				empty_cell,
				oi_counter_maps: None,
				ternary_vote_maps: None,
			}
		}
	}

	/// Reset storage: refill dense with empty_word, clear all sparse maps.
	pub fn reset(&mut self)
	{
		match self
		{
			ClusterStorage::Dense {
				words,
				empty_word,
				oi_counters,
				ternary_votes,
				..
			} =>
			{
				words.fill(*empty_word);
				*oi_counters = None;
				*ternary_votes = None;
			}
			ClusterStorage::Sparse {
				neurons,
				oi_counter_maps,
				ternary_vote_maps,
				..
			} =>
			{
				for map in neurons.iter_mut()
				{
					map.clear();
				}
				*oi_counter_maps = None;
				*ternary_vote_maps = None;
			}
		}
	}

	/// Allocate the OI training counter buffer. Idempotent — no-op if already
	/// allocated. Called once before an OI training pass.
	pub fn init_oi_counters(&mut self)
	{
		match self
		{
			ClusterStorage::Dense {
				num_neurons,
				addresses_per_neuron,
				oi_counters,
				..
			} =>
			{
				if oi_counters.is_some()
				{
					return;
				}
				*oi_counters = Some(vec![OI_INITIAL; (*num_neurons) * (*addresses_per_neuron)]);
			}
			ClusterStorage::Sparse {
				num_neurons,
				oi_counter_maps,
				..
			} =>
			{
				if oi_counter_maps.is_some()
				{
					return;
				}
				*oi_counter_maps = Some((0..*num_neurons).map(|_| FxHashMap::default()).collect());
			}
		}
	}

	/// Order-independent nudge: accumulate ±weight into the packed counter.
	/// Must be called between `init_oi_counters()` and `commit_oi()`.
	/// Sequential, no atomics — ClusterStorage is used single-thread per genome.
	#[inline]
	pub fn nudge_cell_oi(&mut self, neuron_idx: usize, address: usize, target_true: bool, weight: u32)
	{
		let delta: i32 = if target_true
		{
			weight as i32
		}
		else
		{
			-(weight as i32)
		};
		match self
		{
			ClusterStorage::Dense {
				oi_counters,
				addresses_per_neuron,
				..
			} =>
			{
				let counters = oi_counters
					.as_mut()
					.expect("nudge_cell_oi called without init_oi_counters");
				let idx = neuron_idx * (*addresses_per_neuron) + address;
				counters[idx] = oi_apply_nudge(counters[idx], delta);
			}
			ClusterStorage::Sparse {
				oi_counter_maps, ..
			} =>
			{
				let maps = oi_counter_maps
					.as_mut()
					.expect("nudge_cell_oi called without init_oi_counters");
				let entry = maps[neuron_idx].entry(address as u32).or_insert(OI_INITIAL);
				*entry = oi_apply_nudge(*entry, delta);
			}
		}
	}

	/// Allocate the TERNARY training vote buffer. Idempotent.
	/// Used by `bitwise_ramlm::train_into` TERNARY branch in place of the
	/// previous function-local f32 vote arrays — same algorithm, just owned
	/// by ClusterStorage so the API mirrors QUAD's `init/nudge/commit_oi`.
	pub fn init_ternary_votes(&mut self)
	{
		match self
		{
			ClusterStorage::Dense {
				num_neurons,
				addresses_per_neuron,
				ternary_votes,
				..
			} =>
			{
				if ternary_votes.is_some()
				{
					return;
				}
				*ternary_votes = Some(vec![0.0f32; (*num_neurons) * (*addresses_per_neuron)]);
			}
			ClusterStorage::Sparse {
				num_neurons,
				ternary_vote_maps,
				..
			} =>
			{
				if ternary_vote_maps.is_some()
				{
					return;
				}
				*ternary_vote_maps = Some((0..*num_neurons).map(|_| FxHashMap::default()).collect());
			}
		}
	}

	/// Accumulate a signed f32 vote into the ternary vote buffer.
	/// Must be called between `init_ternary_votes()` and `commit_ternary()`.
	#[inline]
	pub fn add_ternary_vote(&mut self, neuron_idx: usize, address: usize, vote: f32)
	{
		match self
		{
			ClusterStorage::Dense {
				ternary_votes,
				addresses_per_neuron,
				..
			} =>
			{
				let votes = ternary_votes
					.as_mut()
					.expect("add_ternary_vote called without init_ternary_votes");
				let idx = neuron_idx * (*addresses_per_neuron) + address;
				votes[idx] += vote;
			}
			ClusterStorage::Sparse {
				ternary_vote_maps, ..
			} =>
			{
				let maps = ternary_vote_maps
					.as_mut()
					.expect("add_ternary_vote called without init_ternary_votes");
				*maps[neuron_idx].entry(address as u32).or_insert(0.0) += vote;
			}
		}
	}

	/// Commit ternary votes: write TRUE for v > 0, FALSE for v < 0, leave
	/// untouched (EMPTY/default) for v == 0 or no vote. Drops the vote buffer.
	pub fn commit_ternary(&mut self)
	{
		match self
		{
			ClusterStorage::Dense {
				words,
				words_per_neuron,
				num_neurons,
				addresses_per_neuron,
				ternary_votes,
				..
			} =>
			{
				let Some(votes) = ternary_votes.take()
				else
				{
					return;
				};
				for neuron_idx in 0..*num_neurons
				{
					let n_base = neuron_idx * (*addresses_per_neuron);
					for address in 0..*addresses_per_neuron
					{
						let v = votes[n_base + address];
						if v == 0.0
						{
							continue;
						}
						let cell = if v > 0.0 { TRUE } else { FALSE };
						let word_idx = address / CELLS_PER_WORD;
						let cell_idx = address % CELLS_PER_WORD;
						let word_offset = neuron_idx * (*words_per_neuron) + word_idx;
						let shift = cell_idx * BITS_PER_CELL;
						let mask = CELL_MASK << shift;
						words[word_offset] = (words[word_offset] & !mask) | (cell << shift);
					}
				}
			}
			ClusterStorage::Sparse {
				neurons,
				empty_cell,
				ternary_vote_maps,
				..
			} =>
			{
				let Some(vote_maps) = ternary_vote_maps.take()
				else
				{
					return;
				};
				for (neuron_idx, vmap) in vote_maps.into_iter().enumerate()
				{
					let cell_map = &mut neurons[neuron_idx];
					for (addr, v) in vmap.into_iter()
					{
						if v == 0.0
						{
							continue;
						}
						let cell = if v > 0.0 { TRUE as u8 } else { FALSE as u8 };
						if cell == *empty_cell
						{
							cell_map.remove(&addr);
						}
						else
						{
							cell_map.insert(addr, cell);
						}
					}
				}
			}
		}
	}

	/// Commit pass: bin every touched counter into its 2-bit cell, then drop
	/// the counter buffer. After commit, the storage layout is identical to
	/// a normally-trained cluster (eval/export paths unchanged).
	pub fn commit_oi(&mut self)
	{
		match self
		{
			ClusterStorage::Dense {
				words,
				words_per_neuron,
				num_neurons,
				addresses_per_neuron,
				oi_counters,
				..
			} =>
			{
				let Some(counters) = oi_counters.take()
				else
				{
					return;
				};
				for neuron_idx in 0..*num_neurons
				{
					let n_base = neuron_idx * (*addresses_per_neuron);
					for address in 0..*addresses_per_neuron
					{
						let packed = counters[n_base + address];
						if packed == OI_INITIAL
						{
							continue;
						}
						let cell = oi_bin_to_cell(packed);
						let word_idx = address / CELLS_PER_WORD;
						let cell_idx = address % CELLS_PER_WORD;
						let word_offset = neuron_idx * (*words_per_neuron) + word_idx;
						let shift = cell_idx * BITS_PER_CELL;
						let mask = CELL_MASK << shift;
						words[word_offset] = (words[word_offset] & !mask) | (cell << shift);
					}
				}
			}
			ClusterStorage::Sparse {
				neurons,
				empty_cell,
				oi_counter_maps,
				..
			} =>
			{
				let Some(counter_maps) = oi_counter_maps.take()
				else
				{
					return;
				};
				for (neuron_idx, ctr_map) in counter_maps.into_iter().enumerate()
				{
					let cell_map = &mut neurons[neuron_idx];
					for (addr, packed) in ctr_map.into_iter()
					{
						if packed == OI_INITIAL
						{
							continue;
						}
						let cell = oi_bin_to_cell(packed) as u8;
						if cell == *empty_cell
						{
							cell_map.remove(&addr);
						}
						else
						{
							cell_map.insert(addr, cell);
						}
					}
				}
			}
		}
	}

	/// Read a 2-bit cell value for a given neuron and address.
	#[inline]
	pub fn read_cell(&self, neuron_idx: usize, address: usize) -> i64
	{
		match self
		{
			ClusterStorage::Dense {
				words,
				words_per_neuron,
				..
			} =>
			{
				let word_idx = address / CELLS_PER_WORD;
				let cell_idx = address % CELLS_PER_WORD;
				let word_offset = neuron_idx * words_per_neuron + word_idx;
				(words[word_offset] >> (cell_idx * BITS_PER_CELL)) & CELL_MASK
			}
			ClusterStorage::Sparse {
				neurons,
				empty_cell,
				..
			} => *neurons[neuron_idx]
				.get(&(address as u32))
				.unwrap_or(empty_cell) as i64,
		}
	}

	/// Write a cell value unconditionally.
	#[inline]
	// KEPT-API: ClusterStorage API completeness (read/write/introspection symmetry)
	#[allow(dead_code)]
	pub fn write_cell(&mut self, neuron_idx: usize, address: usize, value: i64)
	{
		match self
		{
			ClusterStorage::Dense {
				words,
				words_per_neuron,
				..
			} =>
			{
				let word_idx = address / CELLS_PER_WORD;
				let cell_idx = address % CELLS_PER_WORD;
				let word_offset = neuron_idx * *words_per_neuron + word_idx;
				let shift = cell_idx * BITS_PER_CELL;
				let mask = CELL_MASK << shift;
				words[word_offset] = (words[word_offset] & !mask) | (value << shift);
			}
			ClusterStorage::Sparse {
				neurons,
				empty_cell,
				..
			} =>
			{
				if value == *empty_cell as i64
				{
					neurons[neuron_idx].remove(&(address as u32));
				}
				else
				{
					neurons[neuron_idx].insert(address as u32, value as u8);
				}
			}
		}
	}

	/// Nudge a cell one step toward target (quad mode 4-state nudging).
	/// target_true: cell = min(cell + 1, 3)
	/// target_false: cell = max(cell - 1, 0)
	#[inline]
	pub fn nudge_cell(&mut self, neuron_idx: usize, address: usize, target_true: bool)
	{
		match self
		{
			ClusterStorage::Dense {
				words,
				words_per_neuron,
				..
			} =>
			{
				let word_idx = address / CELLS_PER_WORD;
				let cell_idx = address % CELLS_PER_WORD;
				let word_offset = neuron_idx * *words_per_neuron + word_idx;
				let shift = cell_idx * BITS_PER_CELL;
				let old_cell = (words[word_offset] >> shift) & CELL_MASK;
				let new_cell = crate::cell_write::quad_step(old_cell as u8, target_true) as i64;
				let mask = CELL_MASK << shift;
				words[word_offset] = (words[word_offset] & !mask) | (new_cell << shift);
			}
			ClusterStorage::Sparse {
				neurons,
				empty_cell,
				..
			} =>
			{
				let old_cell = *neurons[neuron_idx]
					.get(&(address as u32))
					.unwrap_or(empty_cell) as i64;
				let new_cell = crate::cell_write::quad_step(old_cell as u8, target_true) as i64;
				if new_cell == *empty_cell as i64
				{
					neurons[neuron_idx].remove(&(address as u32));
				}
				else
				{
					neurons[neuron_idx].insert(address as u32, new_cell as u8);
				}
			}
		}
	}

	#[inline]
	pub fn is_dense(&self) -> bool
	{
		matches!(self, ClusterStorage::Dense { .. })
	}

	#[inline]
	// KEPT-API: ClusterStorage API symmetry
	#[allow(dead_code)]
	pub fn is_sparse(&self) -> bool
	{
		matches!(self, ClusterStorage::Sparse { .. })
	}

	// KEPT-API: ClusterStorage API symmetry
	#[allow(dead_code)]
	pub fn num_neurons(&self) -> usize
	{
		match self
		{
			ClusterStorage::Dense { num_neurons, .. } => *num_neurons,
			ClusterStorage::Sparse { num_neurons, .. } => *num_neurons,
		}
	}

	// KEPT-API: ClusterStorage API symmetry
	#[allow(dead_code)]
	pub fn wpn(&self) -> usize
	{
		match self
		{
			ClusterStorage::Dense {
				words_per_neuron, ..
			} => *words_per_neuron,
			ClusterStorage::Sparse { .. } => 0,
		}
	}

	/// Actual memory usage in bytes.
	// KEPT-API: ClusterStorage API symmetry
	#[allow(dead_code)]
	pub fn memory_bytes(&self) -> usize
	{
		match self
		{
			ClusterStorage::Dense { words, .. } => words.len() * 8,
			ClusterStorage::Sparse { neurons, .. } =>
			{
				// FxHashMap overhead: ~56 bytes base + 12 bytes per entry (key: 4, value: 1, hash+padding: 7)
				let base = neurons.len() * 56;
				let entries: usize = neurons.iter().map(|m| m.len()).sum();
				base + entries * 12
			}
		}
	}

	/// Estimated memory bytes for budget planning (static, before allocation).
	/// Caps sparse entries at min(expected, 2^bits) since a neuron can't have
	/// more unique addresses than its address space.
	pub fn estimated_bytes(
		num_neurons: usize,
		bits: usize,
		threshold: usize,
		expected_entries_per_neuron: usize,
	) -> u64
	{
		if bits <= threshold
		{
			let wpn = words_per_neuron(bits);
			(num_neurons * wpn * 8) as u64
		}
		else
		{
			let max_entries = 1usize << bits;
			let actual_entries = expected_entries_per_neuron.min(max_entries);
			(num_neurons as u64) * (56 + actual_entries as u64 * 12)
		}
	}

	/// Extract the dense memory slice for GPU (dense only).
	/// Returns the raw words slice for this cluster's neurons.
	pub fn dense_words(&self) -> &[i64]
	{
		match self
		{
			ClusterStorage::Dense { words, .. } => words,
			ClusterStorage::Sparse { .. } => panic!("dense_words() called on sparse storage"),
		}
	}

	/// Build GPU export from sparse storage (sorted arrays for binary search).
	pub fn export_sparse_gpu(&self) -> SparseGpuExport
	{
		match self
		{
			ClusterStorage::Sparse {
				neurons,
				num_neurons,
				..
			} =>
			{
				let mut keys = Vec::new();
				let mut values = Vec::new();
				let mut offsets = Vec::with_capacity(*num_neurons);
				let mut counts = Vec::with_capacity(*num_neurons);

				for map in neurons.iter()
				{
					offsets.push(keys.len() as u32);
					let mut entries: Vec<(u32, u8)> = map.iter().map(|(&k, &v)| (k, v)).collect();
					entries.sort_unstable_by_key(|(k, _)| *k);
					counts.push(entries.len() as u32);
					for (k, v) in entries
					{
						keys.push(k as u64);
						values.push(v);
					}
				}

				SparseGpuExport {
					keys,
					values,
					offsets,
					counts,
					num_neurons: *num_neurons,
				}
			}
			ClusterStorage::Dense { .. } => panic!("export_sparse_gpu() called on dense storage"),
		}
	}
}

// =============================================================================
// Order-Independent Training (OI) — packed (obs, net) counter
// =============================================================================
//
// Background: the original `nudge_cell_offset` is a clamped random walk on the
// 2-bit cell ∈ [0, 3]. The final cell depends on the *order* of training
// examples (see project_training_clamped_random_walk memory).
//
// OI training fixes this by accumulating a signed `net` and a saturating `obs`
// counter per cell during the training pass, then binning to a 4-state cell at
// commit time. Storage = i32 per touched cell during training (vs 2 bits at
// runtime); the counter buffer is freed after commit.
//
// Packed layout in u32:
//   bit 31:    obs_ge_2     — sticky once obs reaches 2
//   bit 30:    obs_ge_1     — set on any nudge
//   bits 29:0: net (signed 30-bit, range ±2^29 ≈ ±536M, saturating)
//
// Three reachable (obs_ge_2, obs_ge_1) states:
//   (0, 0): untouched (initial)
//   (0, 1): obs == 1 (single observation)
//   (1, 1): obs >= 2 (multiple observations)
// The (1, 0) combination is unreachable by construction.

/// Mask for the signed 30-bit `net` field within the packed counter.
pub const OI_NET_MASK: u32 = 0x3FFF_FFFF;
/// Bit position for `obs_ge_1`.
pub const OI_OBS_GE_1_BIT: u32 = 30;
/// Bit position for `obs_ge_2`.
pub const OI_OBS_GE_2_BIT: u32 = 31;
/// Saturation bounds for the 30-bit signed net.
pub const OI_NET_MAX: i32 = (1 << 29) - 1;
pub const OI_NET_MIN: i32 = -(1 << 29);

/// Initial value of a fresh counter (untouched cell: obs=0, net=0).
pub const OI_INITIAL: u32 = 0;

/// Decompose a packed counter into (net, obs_ge_1, obs_ge_2).
///
/// `net` is sign-extended from the 30-bit signed field to full i32.
#[inline]
pub fn oi_unpack(word: u32) -> (i32, bool, bool)
{
	let net30 = word & OI_NET_MASK;
	// Sign-extend 30-bit → 32-bit.
	let net = if net30 & (1 << 29) != 0
	{
		(net30 | !OI_NET_MASK) as i32
	}
	else
	{
		net30 as i32
	};
	let obs_ge_1 = (word >> OI_OBS_GE_1_BIT) & 1 != 0;
	let obs_ge_2 = (word >> OI_OBS_GE_2_BIT) & 1 != 0;
	(net, obs_ge_1, obs_ge_2)
}

/// Compose (net, obs_ge_1, obs_ge_2) back into a packed counter.
#[inline]
pub fn oi_pack(net: i32, obs_ge_1: bool, obs_ge_2: bool) -> u32
{
	let net30 = (net as u32) & OI_NET_MASK;
	let obs1 = (obs_ge_1 as u32) << OI_OBS_GE_1_BIT;
	let obs2 = (obs_ge_2 as u32) << OI_OBS_GE_2_BIT;
	obs2 | obs1 | net30
}

/// Apply one nudge to a packed counter. Pure function — returns the new packed value.
///
/// `delta` is the signed weight (±class_weight). The result saturates the net
/// at the 30-bit boundary and updates the obs state machine:
///   (0,0) → (0,1) → (1,1) → (1,1) → ...
#[inline]
pub fn oi_apply_nudge(old: u32, delta: i32) -> u32
{
	let (old_net, old_obs1, _old_obs2) = oi_unpack(old);
	let new_net = old_net.saturating_add(delta).clamp(OI_NET_MIN, OI_NET_MAX);
	// obs_ge_1 is always set after any nudge.
	// obs_ge_2 becomes true on the second nudge: it's true if it was already true,
	// or if obs_ge_1 was already true (meaning this isn't the first nudge).
	let new_obs1 = true;
	let new_obs2 = old_obs1; // sticky once set (since obs1 stays set after any nudge)
	oi_pack(new_net, new_obs1, new_obs2)
}

/// Merge two packed counters that accumulated nudges for the SAME address in
/// separate slots (duplicate-key inserts from concurrent GPU find-or-claim —
/// see marker_slots.metal). Exact because OI accumulation is commutative:
///   net    — sums (saturating, same bound as oi_apply_nudge)
///   obs≥1  — either side observed
///   obs≥2  — either side saw ≥2, or both sides saw ≥1
#[inline]
pub fn oi_merge(a: u32, b: u32) -> u32
{
	let (net_a, obs1_a, obs2_a) = oi_unpack(a);
	let (net_b, obs1_b, obs2_b) = oi_unpack(b);
	let net = net_a.saturating_add(net_b).clamp(OI_NET_MIN, OI_NET_MAX);
	let obs1 = obs1_a || obs1_b;
	let obs2 = obs2_a || obs2_b || (obs1_a && obs1_b);
	oi_pack(net, obs1, obs2)
}

/// Thread-safe nudge on an AtomicU32-packed counter (CAS loop).
///
/// Returns the previous packed value (for diagnostics; callers can ignore).
#[inline]
pub fn oi_nudge_atomic(counter: &AtomicU32, delta: i32) -> u32
{
	let mut old = counter.load(Ordering::Relaxed);
	loop
	{
		let new = oi_apply_nudge(old, delta);
		match counter.compare_exchange_weak(old, new, Ordering::Relaxed, Ordering::Relaxed)
		{
			Ok(_) => return old,
			Err(actual) => old = actual,
		}
	}
}

/// Bin a packed counter into the final 4-state cell value at commit time.
///
/// Rule (hybrid: option 1 + force-weak-at-obs=1):
///   obs == 0                  → QUAD_WEAK_FALSE (untouched, initial state)
///   obs == 1, net > 0         → QUAD_WEAK_TRUE  (single observation, positive)
///   obs == 1, net < 0         → QUAD_WEAK_FALSE (single observation, negative — symmetric)
///   obs >= 2, net <= -1       → QUAD_FALSE
///   obs >= 2, net == 0        → QUAD_WEAK_FALSE
///   obs >= 2, net == +1       → QUAD_WEAK_TRUE
///   obs >= 2, net >= +2       → QUAD_TRUE
///
/// Returns a value in {QUAD_FALSE, QUAD_WEAK_FALSE, QUAD_WEAK_TRUE, QUAD_TRUE}.
#[inline]
pub fn oi_bin_to_cell(packed: u32) -> i64
{
	let (net, obs_ge_1, obs_ge_2) = oi_unpack(packed);

	if !obs_ge_1
	{
		return QUAD_WEAK_FALSE; // untouched
	}
	if !obs_ge_2
	{
		// obs == 1: force WEAK based on sign of net (handles class-weighted cases).
		return if net > 0
		{
			QUAD_WEAK_TRUE
		}
		else
		{
			QUAD_WEAK_FALSE
		};
	}
	// obs >= 2: option 1 thresholds.
	if net <= -1
	{
		QUAD_FALSE
	}
	else if net == 0
	{
		QUAD_WEAK_FALSE
	}
	else if net == 1
	{
		QUAD_WEAK_TRUE
	}
	else
	{
		QUAD_TRUE
	}
}

/// Bin a packed counter accumulated under `WriteRule::Vote` (the net field is
/// the signed vote tally; the obs bits are ignored): net > 0 → TRUE, net < 0
/// → FALSE, net == 0 → `tie_cell` (the mode's untrained cell: EMPTY for
/// TERNARY/PLN, FALSE for BINARY). Ternary cell codes (FALSE=0, TRUE=1),
/// which BINARY shares. Twin of `train::SparseTrainer`'s TERNARY commit.
#[inline]
pub fn vote_bin_to_cell(packed: u32, tie_cell: u8) -> u8
{
	let (net, _, _) = oi_unpack(packed);
	crate::vote_share::vote_net_to_cell(net as i64, tie_cell)
}

/// Returns true iff order-independent training is enabled via env var.
///
/// Gated by `WNN_ORDER_INDEPENDENT_TRAIN=1`. Default off until the cohort delta
/// is measured (see project_training_clamped_random_walk).
pub fn order_independent_training_enabled() -> bool
{
	std::env::var("WNN_ORDER_INDEPENDENT_TRAIN")
		.map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
		.unwrap_or(false)
}

/// Returns true iff order-independent training is enabled AND `memory_mode`
/// is one that trains through the OI packed counters
/// (`CellMode::uses_oi_counters`: QUAD_WEIGHTED / QUAD_BINARY / QSR).
///
/// THE gate every trainer must use — never `order_independent_training_enabled()
/// && memory_mode == QUAD_WEIGHTED` inline (that literal shipped the 16/09/2026
/// QSR-falls-to-legacy defect). An unknown mode code is never OI.
pub fn order_independent_training_active(memory_mode: u8) -> bool
{
	order_independent_training_enabled()
		&& crate::cell_mode::CellMode::from_u8(memory_mode).map_or(false, |m| m.uses_oi_counters())
}

/// True iff the IDS trainers write every cell through a COMMUTATIVE update, so
/// the final memory does not depend on the order examples reach a neuron:
/// TERNARY / PLN (`WriteRule::Lattice`, the TRUE-wins join) and BINARY
/// (`WriteRule::Set`) always; the OI-counter modes (QUAD_WEIGHTED / QUAD_BINARY
/// / QSR, `WriteRule::Nudge`) only when the OI trainer is active — their legacy
/// clamped nudge is order-dependent. An unknown mode is never.
///
/// PLN was excluded until 12/10/2026: both IDS trainers sent it through the
/// clamped QUAD nudge (inverted on its ternary codes). It now takes TERNARY's
/// lattice writer on both trainers (`CellMode::write_rule`).
pub fn training_is_order_independent(memory_mode: u8) -> bool
{
	use crate::cell_mode::{CellMode, WriteRule};
	match CellMode::from_u8(memory_mode).map(|m| m.write_rule())
	{
		// Vote is never returned by `CellMode::write_rule` (it is selected per
		// flow) but is commutative too: an integer tally.
		Some(WriteRule::Lattice) | Some(WriteRule::Set) | Some(WriteRule::Vote(_)) => true,
		Some(WriteRule::Nudge) => order_independent_training_active(memory_mode),
		// Never returned by `CellMode::write_rule` (controller-only, order-dependent).
		Some(WriteRule::LastWrite) | None => false,
	}
}

/// THE multiplicity gate (docs/ids_multiplicity_layer_design.md §1.1): same-key
/// neurons train byte-identically iff no neuron is sub-sampled (rate >= 1.0
/// short-circuits `should_skip_sample` before it reads the neuron index) AND
/// the writes commute. Only then may duplicates be trained once and shared.
pub fn multiplicity_applies(neuron_sample_rate: f32, memory_mode: u8) -> bool
{
	neuron_sample_rate >= 1.0f32 && training_is_order_independent(memory_mode)
}

#[cfg(test)]
mod oi_tests
{
	use super::*;

	#[test]
	fn oi_pack_unpack_roundtrip()
	{
		for &net in &[-(1 << 29), -1, 0, 1, (1 << 29) - 1, 12345, -67890]
		{
			for &o1 in &[false, true]
			{
				for &o2 in &[false, true]
				{
					let packed = oi_pack(net, o1, o2);
					let (n, a, b) = oi_unpack(packed);
					assert_eq!(n, net, "net mismatch for ({}, {}, {})", net, o1, o2);
					assert_eq!(a, o1);
					assert_eq!(b, o2);
				}
			}
		}
	}

	#[test]
	fn oi_apply_nudge_state_machine()
	{
		// Untouched → first +1 nudge: obs=(0,1), net=+1
		let s1 = oi_apply_nudge(OI_INITIAL, 1);
		assert_eq!(oi_unpack(s1), (1, true, false));

		// Second nudge -1: obs=(1,1), net=0
		let s2 = oi_apply_nudge(s1, -1);
		assert_eq!(oi_unpack(s2), (0, true, true));

		// Third nudge +1: obs stays (1,1), net=+1
		let s3 = oi_apply_nudge(s2, 1);
		assert_eq!(oi_unpack(s3), (1, true, true));
	}

	#[test]
	fn oi_apply_nudge_saturating()
	{
		let near_max = oi_pack(OI_NET_MAX - 5, true, true);
		let saturated = oi_apply_nudge(near_max, 100);
		let (net, _, _) = oi_unpack(saturated);
		assert_eq!(net, OI_NET_MAX);

		let near_min = oi_pack(OI_NET_MIN + 5, true, true);
		let saturated = oi_apply_nudge(near_min, -100);
		let (net, _, _) = oi_unpack(saturated);
		assert_eq!(net, OI_NET_MIN);
	}

	#[test]
	fn oi_bin_to_cell_rule_table()
	{
		// Untouched
		assert_eq!(oi_bin_to_cell(oi_pack(0, false, false)), QUAD_WEAK_FALSE);

		// obs == 1
		assert_eq!(oi_bin_to_cell(oi_pack(1, true, false)), QUAD_WEAK_TRUE);
		assert_eq!(oi_bin_to_cell(oi_pack(-1, true, false)), QUAD_WEAK_FALSE);
		assert_eq!(oi_bin_to_cell(oi_pack(12, true, false)), QUAD_WEAK_TRUE);
		assert_eq!(oi_bin_to_cell(oi_pack(-12, true, false)), QUAD_WEAK_FALSE);

		// obs >= 2: option 1 thresholds
		assert_eq!(oi_bin_to_cell(oi_pack(-5, true, true)), QUAD_FALSE);
		assert_eq!(oi_bin_to_cell(oi_pack(-1, true, true)), QUAD_FALSE);
		assert_eq!(oi_bin_to_cell(oi_pack(0, true, true)), QUAD_WEAK_FALSE);
		assert_eq!(oi_bin_to_cell(oi_pack(1, true, true)), QUAD_WEAK_TRUE);
		assert_eq!(oi_bin_to_cell(oi_pack(2, true, true)), QUAD_TRUE);
		assert_eq!(oi_bin_to_cell(oi_pack(100, true, true)), QUAD_TRUE);
	}

	#[test]
	fn oi_atomic_nudge_concurrent()
	{
		use std::sync::Arc;
		use std::thread;

		let counter = Arc::new(AtomicU32::new(OI_INITIAL));
		let num_threads = 8;
		let nudges_per_thread = 1000;

		let handles: Vec<_> = (0..num_threads)
			.map(|_| {
				let c = counter.clone();
				thread::spawn(move || {
					for _ in 0..nudges_per_thread
					{
						oi_nudge_atomic(&c, 1);
					}
				})
			})
			.collect();
		for h in handles
		{
			h.join().unwrap();
		}

		let (net, o1, o2) = oi_unpack(counter.load(Ordering::Relaxed));
		assert_eq!(net, (num_threads * nudges_per_thread) as i32);
		assert!(o1 && o2);
	}

	// =========================================================================
	// ClusterStorage OI tests (LM single-threaded path)
	// =========================================================================

	/// IDS-81: the LM sparse ClusterStorage keys cells by u32, so a sparse
	/// cluster wider than 32 bits would alias distinct addresses. Refused (a
	/// guard, not a rekey — Luiz 27/11); 32 bits and any dense width pass.
	#[test]
	#[should_panic(expected = "wider than 32 bits")]
	fn sparse_lm_cluster_wider_than_32_bits_is_refused()
	{
		ClusterStorage::new(4, 33, 12, empty_word_for_mode(QUAD_WEIGHTED), QUAD_WEIGHTED);
	}

	#[test]
	fn sparse_lm_cluster_up_to_32_bits_is_accepted()
	{
		let s = ClusterStorage::new(4, 32, 12, empty_word_for_mode(QUAD_WEIGHTED), QUAD_WEIGHTED);
		assert!(matches!(s, ClusterStorage::Sparse { .. }));
		assert!(matches!(ClusterStorage::new(2, 8, 12, 0, TERNARY), ClusterStorage::Dense { .. }));
	}

	fn cluster_train_oi_dense(
		nudges: &[(usize, usize, bool, u32)],
		num_neurons: usize,
		bits: usize,
	) -> Vec<i64>
	{
		let empty_word = empty_word_for_mode(QUAD_WEIGHTED);
		let mut storage = ClusterStorage::new(num_neurons, bits, 12, empty_word, QUAD_WEIGHTED);
		storage.init_oi_counters();
		for &(n, a, t, w) in nudges
		{
			storage.nudge_cell_oi(n, a, t, w);
		}
		storage.commit_oi();
		let n_addrs = 1usize << bits;
		let mut snap = Vec::with_capacity(num_neurons * n_addrs);
		for n in 0..num_neurons
		{
			for a in 0..n_addrs
			{
				snap.push(storage.read_cell(n, a));
			}
		}
		snap
	}

	#[test]
	fn oi_cluster_dense_permutation_invariance()
	{
		use rand::rngs::StdRng;
		use rand::seq::SliceRandom;
		use rand::SeedableRng;

		let mut nudges: Vec<(usize, usize, bool, u32)> = Vec::new();
		for a in 0..8
		{
			for i in 0..(a + 1)
			{
				nudges.push((0, a, true, if i % 3 == 0 { 3 } else { 1 }));
			}
			for i in 0..(7 - a)
			{
				nudges.push((0, a, false, if i % 4 == 0 { 2 } else { 1 }));
			}
		}

		let baseline = cluster_train_oi_dense(&nudges, 1, 3);
		for seed in 0..6u64
		{
			let mut rng = StdRng::seed_from_u64(seed);
			let mut shuffled = nudges.clone();
			shuffled.shuffle(&mut rng);
			let snap = cluster_train_oi_dense(&shuffled, 1, 3);
			assert_eq!(
				snap, baseline,
				"ClusterStorage Dense permutation {} differed",
				seed
			);
		}
	}

	#[test]
	fn oi_cluster_dense_bin_oracle()
	{
		let nudges = vec![
			(0usize, 1usize, true, 1u32),
			(0, 2, false, 5),
			(0, 3, true, 1),
			(0, 3, true, 1),
			(0, 3, true, 1),
			(0, 3, true, 1),
			(0, 3, true, 1),
			(0, 3, false, 1),
			(0, 3, false, 1),
			(0, 3, false, 1),
		];
		let snap = cluster_train_oi_dense(&nudges, 1, 2);
		assert_eq!(snap[0], QUAD_WEAK_FALSE); // untouched
		assert_eq!(snap[1], QUAD_WEAK_TRUE); // single positive
		assert_eq!(snap[2], QUAD_WEAK_FALSE); // single negative (hybrid)
		assert_eq!(snap[3], QUAD_TRUE); // 5+ / 3-, net=+2
	}

	fn cluster_train_oi_sparse(
		nudges: &[(usize, u32, bool, u32)],
		num_neurons: usize,
	) -> Vec<(usize, u32, u8)>
	{
		let empty_word = empty_word_for_mode(QUAD_WEIGHTED);
		// Force sparse via threshold=4, bits=16.
		let mut storage = ClusterStorage::new(num_neurons, 16, 4, empty_word, QUAD_WEIGHTED);
		storage.init_oi_counters();
		for &(n, a, t, w) in nudges
		{
			storage.nudge_cell_oi(n, a as usize, t, w);
		}
		storage.commit_oi();
		let mut snap: Vec<(usize, u32, u8)> = Vec::new();
		if let ClusterStorage::Sparse { neurons, .. } = &storage
		{
			for (n, map) in neurons.iter().enumerate()
			{
				for (&k, &v) in map.iter()
				{
					snap.push((n, k, v));
				}
			}
		}
		snap.sort_unstable();
		snap
	}

	#[test]
	fn oi_cluster_sparse_permutation_invariance()
	{
		use rand::rngs::StdRng;
		use rand::seq::SliceRandom;
		use rand::SeedableRng;

		let mut nudges: Vec<(usize, u32, bool, u32)> = Vec::new();
		for i in 0..40
		{
			let addr = (i as u32) * 0x100;
			for _ in 0..(i % 4 + 1)
			{
				nudges.push((0, addr, true, 1));
			}
			for _ in 0..(i % 3 + 1)
			{
				nudges.push((0, addr, false, if i % 2 == 0 { 2 } else { 1 }));
			}
		}

		let baseline = cluster_train_oi_sparse(&nudges, 1);
		for seed in 0..5u64
		{
			let mut rng = StdRng::seed_from_u64(seed);
			let mut shuffled = nudges.clone();
			shuffled.shuffle(&mut rng);
			let snap = cluster_train_oi_sparse(&shuffled, 1);
			assert_eq!(
				snap, baseline,
				"ClusterStorage Sparse permutation {} differed",
				seed
			);
		}
	}
}

#[cfg(test)]
mod cell_weight_tests
{
	use super::*;

	/// Full mapping table for QUAD modes. Regression for the multistage
	/// CPU-fallback bug (10/06/2026): a raw ternary match scored
	/// WEAK_FALSE (cell 1) as 1.0 and TRUE (cell 3) as empty_value.
	#[test]
	fn quad_weighted_mapping()
	{
		// empty_value must be ignored in quad modes — pass a poison value.
		let poison = 99.0;
		let mode = QUAD_WEIGHTED;
		assert_eq!(cell_to_weight(QUAD_FALSE, mode, poison), 0.0);
		assert_eq!(cell_to_weight(QUAD_WEAK_FALSE, mode, poison), 0.25);
		assert_eq!(cell_to_weight(QUAD_WEAK_TRUE, mode, poison), 0.75);
		assert_eq!(cell_to_weight(QUAD_TRUE, mode, poison), 1.0);
		// Out-of-range cells clamp instead of panicking.
		assert_eq!(cell_to_weight(-1, mode, poison), 0.0);
		assert_eq!(cell_to_weight(7, mode, poison), 1.0);
	}

	/// QUAD_BINARY reads its 4-state cells through a THRESHOLD (WEAK_TRUE/TRUE
	/// fire), matching sparse_forward.metal's dedicated branch and the MemoryMode
	/// docs. Until 12/09/2026 this test pinned the graded table for it — i.e. it
	/// pinned the CPU/dense side of a CPU-vs-GPU-sparse disagreement.
	#[test]
	fn quad_binary_mapping_is_a_threshold()
	{
		let poison = 99.0;
		let mode = QUAD_BINARY;
		assert_eq!(cell_to_weight(QUAD_FALSE, mode, poison), 0.0);
		assert_eq!(cell_to_weight(QUAD_WEAK_FALSE, mode, poison), 0.0);
		assert_eq!(cell_to_weight(QUAD_WEAK_TRUE, mode, poison), 1.0);
		assert_eq!(cell_to_weight(QUAD_TRUE, mode, poison), 1.0);
		assert_eq!(cell_to_weight(-1, mode, poison), 0.0);
		assert_eq!(cell_to_weight(7, mode, poison), 1.0);
		// The _rng form ignores the coin for deterministic modes.
		assert_eq!(cell_to_weight_rng(QUAD_WEAK_FALSE, mode, poison, 0xDEAD), 0.0);
		assert_eq!(cell_to_weight_rng(QUAD_WEAK_TRUE, mode, poison, 0xDEAD), 1.0);
	}

	#[test]
	fn ternary_mapping()
	{
		let empty_value = 0.5;
		assert_eq!(cell_to_weight(FALSE, TERNARY, empty_value), 0.0);
		assert_eq!(cell_to_weight(TRUE, TERNARY, empty_value), 1.0);
		assert_eq!(cell_to_weight(EMPTY, TERNARY, empty_value), 0.5);
	}

	/// The exact inversion the bug produced: under QUAD_WEIGHTED, the buggy
	/// `FALSE => 0.0, TRUE => 1.0, _ => empty` match maps cell 1 to 1.0 and
	/// cell 3 to empty_value. Assert the correct helper disagrees with it.
	#[test]
	fn quad_disagrees_with_raw_ternary_match()
	{
		let empty_value = 0.25;
		let buggy = |cell: i64| -> f32 {
			match cell
			{
				FALSE => 0.0,
				TRUE => 1.0,
				_ => empty_value,
			}
		};
		assert_ne!(
			cell_to_weight(QUAD_WEAK_FALSE, QUAD_WEIGHTED, empty_value),
			buggy(QUAD_WEAK_FALSE)
		);
		assert_ne!(
			cell_to_weight(QUAD_WEAK_TRUE, QUAD_WEIGHTED, empty_value),
			buggy(QUAD_WEAK_TRUE)
		);
		assert_ne!(
			cell_to_weight(QUAD_TRUE, QUAD_WEIGHTED, empty_value),
			buggy(QUAD_TRUE)
		);
	}
}

#[cfg(test)]
mod coverage_aware_tests
{
	use super::*;
	use crate::metal_sparse::{default_cell_for_coverage, default_cell_for_mode};

	const ALL_MODES: [u8; 6] = [TERNARY, QUAD_BINARY, QUAD_WEIGHTED, BINARY, QSR, PLN];

	/// THE load-bearing invariant of the coverage-aware scorer
	/// (docs/COVERAGE_AWARE_SCORER_SPEC.md): resolving a sparse miss to cell 0
	/// must mean "no vote" in EVERY memory mode. If any mode gave cell 0 a
	/// non-zero weight, a miss would still cast a vote and the whole design
	/// would be silently wrong for that mode.
	#[test]
	fn cell_zero_is_weightless_in_every_mode()
	{
		for mode in ALL_MODES
		{
			// empty_value is deliberately 0.5 — a mode that (incorrectly) routed
			// cell 0 through the empty branch would show up as 0.5, not 0.0.
			let w = cell_to_weight(0, mode, 0.5);
			assert_eq!(w, 0.0, "cell 0 must weigh 0.0 in mode {mode}, got {w}");
		}
	}

	/// QSR/PLN read stochastically; cell 0 must stay deterministically silent
	/// for them too, at every coin value — otherwise a miss could randomly vote.
	#[test]
	fn cell_zero_is_weightless_under_stochastic_reads()
	{
		for mode in [QSR, PLN]
		{
			for seed in 0u64..64
			{
				let rng = qsr_hash(seed);
				let w = cell_to_weight_rng(0, mode, 0.5, rng);
				assert_eq!(w, 0.0, "cell 0 voted in stochastic mode {mode} at seed {seed}");
			}
		}
	}

	/// OFF must be bit-exact today's behaviour, for every mode.
	#[test]
	fn coverage_aware_off_is_bit_exact()
	{
		for mode in ALL_MODES
		{
			assert_eq!(
				default_cell_for_coverage(mode, false),
				default_cell_for_mode(mode),
				"coverage_aware=false changed the miss default for mode {mode}"
			);
		}
	}

	/// ON resolves a miss to cell 0 in every mode. BINARY is a no-op (it already
	/// treats an unwritten cell as no vote) — which is exactly why the BINARY
	/// arm is the falsification of the abstention mechanism.
	#[test]
	fn coverage_aware_on_is_no_vote_and_binary_is_a_noop()
	{
		for mode in ALL_MODES
		{
			assert_eq!(default_cell_for_coverage(mode, true), 0, "mode {mode}");
		}
		assert_eq!(
			default_cell_for_coverage(BINARY, true),
			default_cell_for_coverage(BINARY, false),
			"BINARY must be unaffected by coverage_aware"
		);
	}

	/// The defect itself, as an executable statement: in QUAD an UNTOUCHED cell
	/// outscores a LEARNED rejection, so an all-empty class beats a class that
	/// confidently said "not me". Coverage-aware inverts that ordering.
	#[test]
	fn abstention_beats_rejection_by_default_and_is_fixed_when_on()
	{
		let miss_default = default_cell_for_mode(QUAD_WEIGHTED) as i64;
		let ignorant = cell_to_weight(miss_default, QUAD_WEIGHTED, 0.0);
		let rejected = cell_to_weight(QUAD_FALSE, QUAD_WEIGHTED, 0.0);
		assert!(
			ignorant > rejected,
			"the documented defect should hold: ignorance {ignorant} vs rejection {rejected}"
		);
		assert_eq!(ignorant, 0.25, "QUAD miss default is WEAK_FALSE");

		let miss_cov = default_cell_for_coverage(QUAD_WEIGHTED, true) as i64;
		let ignorant_cov = cell_to_weight(miss_cov, QUAD_WEIGHTED, 0.0);
		assert_eq!(ignorant_cov, rejected, "coverage-aware ties ignorance with rejection at 0.0");
		assert!(ignorant_cov <= rejected, "ignorance must never outrank a learned rejection");
	}
}

#[cfg(test)]
mod wide_address_tests
{
	use super::*;
	use rand::rngs::SmallRng;
	use rand::{Rng, SeedableRng};

	/// The historical formula, verbatim, as the reference for the identity path.
	fn raw_msb_first(input_bits: &[bool], connections: &[i64], bits: usize) -> u64
	{
		let mut a: u64 = 0;
		for (i, &c) in connections.iter().take(bits).enumerate()
		{
			if input_bits[c as usize]
			{
				a |= 1 << (bits - 1 - i);
			}
		}
		a
	}

	fn fixture(bits: usize, n_in: usize, seed: u64) -> (Vec<bool>, Vec<i64>)
	{
		let mut rng = SmallRng::seed_from_u64(seed);
		let input: Vec<bool> = (0..n_in).map(|_| rng.gen()).collect();
		let conns: Vec<i64> = (0..bits).map(|_| rng.gen_range(0..n_in as i64)).collect();
		(input, conns)
	}

	fn pack_bytes(input: &[bool]) -> Vec<u8>
	{
		let mut v = vec![0u8; (input.len() + 7) / 8];
		for (i, &b) in input.iter().enumerate()
		{
			if b
			{
				v[i >> 3] |= 1 << (i & 7);
			}
		}
		v
	}

	fn pack_words(input: &[bool]) -> Vec<u64>
	{
		let mut v = vec![0u64; (input.len() + 63) / 64];
		for (i, &b) in input.iter().enumerate()
		{
			if b
			{
				v[i / 64] |= 1 << (i % 64);
			}
		}
		v
	}

	#[test]
	fn address_identity_at_or_below_64()
	{
		for &bits in &[1usize, 8, 12, 32, 48, 63, 64]
		{
			for seed in 0..20u64
			{
				let (input, conns) = fixture(bits, 256, seed);
				let want = raw_msb_first(&input, &conns, bits);
				assert_eq!(compute_address_sparse(&input, &conns, bits), want, "sparse b={bits}");
				assert_eq!(compute_address(&input, &conns, bits) as u64, want, "bool b={bits}");
				let pb = pack_bytes(&input);
				assert_eq!(compute_address_packed_bytes(&pb, &conns, bits) as u64, want, "pbytes b={bits}");
				assert_eq!(compute_address_packed_bytes_sparse(&pb, &conns, bits), want, "pbytes_sparse b={bits}");
				let pw = pack_words(&input);
				assert_eq!(compute_address_packed(&pw, &conns, bits) as u64, want, "pwords b={bits}");
			}
		}
	}

	/// A -1 prefix-pad (mixed-bits group) never changes a neuron's name in ANY
	/// reader: the padded name equals the name of the neuron's own unpadded
	/// tuple — the name every trainer writes under. Narrow: pads are the high
	/// zero bits. Wide (group width > 64): pads are stripped before naming
	/// (30/11/2026); until then the name was the GROUP-width hash of the padded
	/// tuple, which no trainer ever wrote, so narrower neurons of a >64b group
	/// read nothing. Before 12/10/2026 every CPU reader indexed the input with
	/// usize::MAX here.
	#[test]
	fn prefix_pad_never_changes_the_name_in_any_reader()
	{
		for &(real, pad) in
			&[(8usize, 6usize), (13, 1), (40, 24), (60, 40), (96, 8), (80, 80), (48, 52), (16, 114), (65, 1), (64, 1), (0, 70)]
		{
			let bits = real + pad;
			for seed in 0..10u64
			{
				let (input, real_conns) = fixture(real, 256, seed);
				let conns: Vec<i64> = std::iter::repeat(-1).take(pad).chain(real_conns.iter().copied()).collect();
				let want = compute_address_sparse(&input, &real_conns, real);
				if real <= WIDE_ADDRESS_THRESHOLD
				{
					assert_eq!(want, raw_msb_first(&input, &real_conns, real), "own name {real}");
				}
				else
				{
					assert_eq!(want, compute_address_wide(real, |i| input[real_conns[i] as usize]), "own name {real}");
				}
				let (pb, pw) = (pack_bytes(&input), pack_words(&input));
				assert_eq!(compute_address_sparse(&input, &conns, bits), want, "sparse {real}+{pad}");
				assert_eq!(compute_address(&input, &conns, bits) as u64, want, "bool {real}+{pad}");
				assert_eq!(compute_address_packed_bytes(&pb, &conns, bits) as u64, want, "pbytes {real}+{pad}");
				assert_eq!(compute_address_packed_bytes_sparse(&pb, &conns, bits), want, "pbytes_sparse {real}+{pad}");
				assert_eq!(compute_address_packed(&pw, &conns, bits) as u64, want, "pwords {real}+{pad}");
			}
		}
	}

	#[test]
	fn wide_slots_i_and_i_plus_64_do_not_alias()
	{
		// The OR-fold bug: slots i and i+64 landed on the same address bit.
		for &bits in &[65usize, 96, 100, 128, 200, 1024]
		{
			let conns: Vec<i64> = (0..bits as i64).collect();
			for i in 0..(bits - 64)
			{
				let mut a = vec![false; bits];
				a[i] = true;
				let mut b = vec![false; bits];
				b[i + 64] = true;
				let mut both = a.clone();
				both[i + 64] = true;
				let na = compute_address_sparse(&a, &conns, bits);
				let nb = compute_address_sparse(&b, &conns, bits);
				let nab = compute_address_sparse(&both, &conns, bits);
				assert_ne!(na, nb, "b={bits}: slot {i} aliases slot {}", i + 64);
				assert_ne!(na, nab, "b={bits}: OR-fold survives at slot {i}");
				assert_ne!(nb, nab, "b={bits}: OR-fold survives at slot {}", i + 64);
			}
		}
	}

	#[test]
	fn wide_is_deterministic_and_all_readers_agree()
	{
		for &bits in &[65usize, 96, 200, 1024]
		{
			for seed in 0..20u64
			{
				let (input, conns) = fixture(bits, 2048, seed);
				let a = compute_address_sparse(&input, &conns, bits);
				assert_eq!(a, compute_address_sparse(&input, &conns, bits), "deterministic");
				assert_eq!(compute_address(&input, &conns, bits) as u64, a, "bool reader b={bits}");
				let pb = pack_bytes(&input);
				assert_eq!(compute_address_packed_bytes(&pb, &conns, bits) as u64, a, "pbytes b={bits}");
				assert_eq!(compute_address_packed_bytes_sparse(&pb, &conns, bits), a, "pbytes_sparse b={bits}");
				let pw = pack_words(&input);
				assert_eq!(compute_address_packed(&pw, &conns, bits) as u64, a, "pwords b={bits}");
			}
		}
	}

	#[test]
	fn wide_names_are_unbiased_and_collision_free_on_a_sample()
	{
		// 20k random 96-bit tuples: no two share a name (birthday odds ~1e-11),
		// and the name bits are ~50% set (the OR-fold gave 75%).
		let bits = 96usize;
		let conns: Vec<i64> = (0..bits as i64).collect();
		let mut rng = SmallRng::seed_from_u64(7);
		let mut seen = std::collections::HashSet::new();
		let mut ones = 0u64;
		let n = 20_000usize;
		for _ in 0..n
		{
			let input: Vec<bool> = (0..bits).map(|_| rng.gen()).collect();
			let a = compute_address_sparse(&input, &conns, bits);
			assert!(seen.insert(a), "collision among {n} random 96-bit tuples");
			ones += a.count_ones() as u64;
		}
		let mean_ones = ones as f64 / n as f64;
		assert!((mean_ones - 32.0).abs() < 0.5, "mean popcount {mean_ones} (want ~32, OR-fold gave ~48)");
	}
}
