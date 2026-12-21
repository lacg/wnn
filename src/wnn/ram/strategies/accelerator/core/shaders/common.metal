// =============================================================================
// common.metal — single source of truth for cell semantics on the GPU.
//
// PREPENDED to every main-memory shader at compile time (see the concat!
// shader-load sites in metal_ramlm.rs / metal_stats.rs / marker_train.rs /
// metal_train.rs / metal_controller.rs). Mirrors neuron_memory.rs — if you
// change a constant or helper here, change it there too. Parity tests:
//   - cargo test cpu_fallback_matches_gpu   (dense + sparse scoring)
//   - cargo test metal_shaders_compile      (all shaders build with common)
//   - run_marker_train_parity_test          (training writes, from Python)
//
// History: per-shader copies of QUAD_WEIGHTS and compute_address caused the
// LSB-first marker_train bug (15/05/2026) and the u32-truncation bug
// (14/05/2026). Do NOT re-introduce local copies.
//
// NOTE: gating.metal / gating.rs deliberately use an LSB-first address
// convention (an internally-consistent pair, never mixed with main memory)
// — gating is NOT part of this family.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

// --- Ternary cell values ---
constant uint WNN_CELL_FALSE = 0;
constant uint WNN_CELL_TRUE = 1;
constant uint WNN_CELL_EMPTY = 2;

// --- Cell encoding (2-bit cells packed into i64 words) ---
constant uint WNN_BITS_PER_CELL = 2;
constant uint WNN_CELLS_PER_WORD = 31;
constant uint WNN_CELL_MASK = 0x3;

// --- Memory modes (must match neuron_memory.rs MODE_*) ---
constant uint WNN_MODE_TERNARY = 0;
constant uint WNN_MODE_QUAD_BINARY = 1;
constant uint WNN_MODE_QUAD_WEIGHTED = 2;
// Classical WiSARD 1-bit mode (ternary ENCODING: TRUE=1; unwritten=FALSE=0).
constant uint WNN_MODE_BINARY = 3;
constant uint WNN_MODE_QSR = 4; // stochastic 4-step MPLN (QUAD read → seeded coin)
constant uint WNN_MODE_PLN = 5; // stochastic TERNARY (u-state read → fair coin)

// --- Training write rule (twin of cell_mode.rs WriteRule) ---
// SET: BINARY one-shot TRUE. LATTICE: TERNARY/PLN TRUE-wins join (PLN shares
// TERNARY's cells AND writer). NUDGE: the 4-state family. Trainers dispatch on
// this, never on a mode literal (PLN fell to the QUAD nudge until 12/10/2026).
// VOTE (opt-in per flow, twin of WriteRule::resolve): BINARY/TERNARY/PLN
// accumulate a signed +-w majority tally in the OI packed counter (slot_nudge_oi)
// and the host bins its sign at export (vote_bin_to_cell). The 4-state family
// ignores the selector.
constant uint WNN_WRITE_SET = 0;
constant uint WNN_WRITE_LATTICE = 1;
constant uint WNN_WRITE_NUDGE = 2;
constant uint WNN_WRITE_VOTE = 3;

inline uint wnn_write_rule(uint memory_mode, uint vote)
{
	uint rule = WNN_WRITE_NUDGE;
	if (memory_mode == WNN_MODE_BINARY)
		rule = WNN_WRITE_SET;
	else if (memory_mode == WNN_MODE_TERNARY || memory_mode == WNN_MODE_PLN)
		rule = WNN_WRITE_LATTICE;
	if (vote != 0u && rule != WNN_WRITE_NUDGE)
		return WNN_WRITE_VOTE;
	return rule;
}

// --- QUAD_WEIGHTED forward weights: FALSE, WEAK_FALSE, WEAK_TRUE, TRUE ---
// (must match neuron_memory.rs QUAD_WEIGHTS)
constant float WNN_QUAD_WEIGHTS[4] = {0.0f, 0.25f, 0.75f, 1.0f};

// QUAD_WEIGHTED weight quantized x4 as an exact integer vote (F=0, wF=1, wT=3,
// T=4): DERIVED from WNN_QUAD_WEIGHTS, never a second table. votes/4.0 is the
// WNN_QUAD_WEIGHTS sum exactly (every quarter is exact in f32). The eval-in-place
// probe (marker_probe_eval.metal) accumulates these atomically; it is gated to
// QUAD_WEIGHTED only (IDS-81), so QUAD_BINARY/QSR reads never come through here.
inline uint wnn_quad_weight_x4(uint cell)
{
	return uint(WNN_QUAD_WEIGHTS[min(cell, 3u)] * 4.0f);
}

// Expected read of an untrained 3-state u-cell under the PLN fair coin — PLN's
// deterministic weight, its coin probability, and the controller's fixed TERNARY
// empty value (twin of neuron_memory.rs PLN_U_EXPECTED).
constant float WNN_PLN_U_EXPECTED = 0.5f;

// --- Per-cell WRITE semantics (twin of core/cell_write.rs; 12/11/2026) ---
// ONE implementation for the IDS worker and the drone controller: the 4-state
// lattice step, mode-native TRUE cell, recurrent fire bit, sequential writer and
// solver distance. Exhaustively pinned against the CPU by cargo test
// cell_write_gpu_parity. Never re-add per-shader copies (the controller's
// bw_* / ctrl_* twins drifted: controller_train sent PLN through the QUAD nudge).

inline bool wnn_is_quad_family(uint mode)
{
	return mode == WNN_MODE_QUAD_BINARY || mode == WNN_MODE_QUAD_WEIGHTED || mode == WNN_MODE_QSR;
}

// One lattice step FALSE(0) → WEAK_FALSE(1) → WEAK_TRUE(2) → TRUE(3), saturating.
inline uint wnn_quad_step(uint cell, bool target_true)
{
	uint c = cell & 3u;
	return target_true ? min(c + 1u, 3u) : (c == 0u ? 0u : c - 1u);
}

// One lattice step toward a specific 4-state value; holds once there.
inline uint wnn_quad_step_toward(uint cell, uint target)
{
	uint c = cell & 3u, t = target & 3u;
	return c == t ? c : wnn_quad_step(c, t > c);
}

// Mode-native fully-TRUE cell: 4-state TRUE(3), else ternary TRUE(1).
inline uint wnn_true_cell(uint mode)
{
	return wnn_is_quad_family(mode) ? 3u : WNN_CELL_TRUE;
}

// 1-bit "fired" read: 4-state MSB; every other mode fires on TRUE(1) only (the
// MSB rule would invert ternary — EMPTY=2 has MSB 1).
inline bool wnn_fire_bit(uint cell, uint mode)
{
	return wnn_is_quad_family(mode) ? ((cell >> 1) & 1u) != 0u : cell == WNN_CELL_TRUE;
}

// Sequential write toward a boolean target: 4-state nudge, else LastWrite.
inline uint wnn_nudge_step(uint cell, bool target_true, uint mode)
{
	if (wnn_is_quad_family(mode))
		return wnn_quad_step(cell, target_true);
	return target_true ? WNN_CELL_TRUE : WNN_CELL_FALSE;
}

// Sequential write toward a specific mode-native value.
inline uint wnn_nudge_toward_value(uint cell, uint target, uint mode)
{
	return wnn_is_quad_family(mode) ? wnn_quad_step_toward(cell, target) : target;
}

// Solver cost: 4-state lattice steps; else 0 target / 1 untrained / 2 opposite.
inline uint wnn_nudge_distance(uint cell, bool target_true, uint mode)
{
	if (wnn_is_quad_family(mode))
	{
		uint c = cell & 3u;
		return target_true ? (3u - c) : c;
	}
	uint want = target_true ? WNN_CELL_TRUE : WNN_CELL_FALSE;
	if (cell == want)
		return 0u;
	return cell == WNN_CELL_EMPTY ? 1u : 2u;
}

// --- Address naming (twin of neuron_memory.rs; keep the two in lockstep) ---
//
// <= WNN_WIDE_ADDRESS_THRESHOLD bits: the raw MSB-first integer (connection i
// contributes bit bits-1-i). 64-bit accumulator end-to-end — uint accumulation
// caused the u32-truncation bug for bits > 32.
// >  threshold: the shift used to wrap and OR-fold slots i and i+64 onto one
// bit (29/08/2026). Wide tuples are packed 64 slots per word (slot i at bit
// 63-i%64) and each word — plus the final partial — is mixed with splitmix64.
// Same seed/constants as Rust; the cargo parity tests hold CPU and GPU equal.
//
// ONE accumulator serves every address loop (WnnAddr): push a bit per slot,
// finish once. Loops that read bits from different sources (packed rows, the
// controller's thermometer ring, state fire-bits) share it instead of each
// carrying a copy of the shift.
constant uint WNN_WIDE_ADDRESS_THRESHOLD = 64u;

inline ulong wnn_mix64(ulong x)
{
	x ^= x >> 30;
	x *= 0xbf58476d1ce4e5b9uL;
	x ^= x >> 27;
	x *= 0x94d049bb133111ebuL;
	x ^= x >> 31;
	return x;
}

struct WnnAddr
{
	ulong acc;   // raw address (narrow) or running hash (wide)
	ulong word;  // wide only: the word being filled
	uint bits;
};

inline WnnAddr wnn_addr_begin(uint bits)
{
	WnnAddr a;
	a.bits = bits;
	a.word = 0uL;
	a.acc = (bits > WNN_WIDE_ADDRESS_THRESHOLD)
		? (0x9E3779B97F4A7C15uL ^ (ulong)bits)
		: 0uL;
	return a;
}

inline void wnn_addr_push(thread WnnAddr &a, uint i, bool bit)
{
	if (a.bits <= WNN_WIDE_ADDRESS_THRESHOLD)
	{
		if (bit)
			a.acc |= (1uL << (ulong)(a.bits - 1u - i));
		return;
	}
	if (bit)
		a.word |= (1uL << (ulong)(63u - (i & 63u)));
	if ((i & 63u) == 63u || i + 1u == a.bits)
	{
		a.acc = wnn_mix64(a.acc ^ a.word);
		a.word = 0uL;
	}
}

inline ulong wnn_addr_finish(thread const WnnAddr &a)
{
	return a.acc;
}

inline ulong wnn_compute_address_u64(
		device const ulong *packed_input, // [words_per_example] for this example
		device const int *connections,		// [bits] for this neuron
		uint bits)
{
	// A name depends only on the neuron's OWN tuple: the leading -1 prefix-pad
	// of a mixed-width group is stripped first (30/11/2026, twin of
	// neuron_memory.rs address_over). A no-op up to 64 bits (pads = leading
	// zeros); above 64 the hash is width-seeded, and naming the padded tuple at
	// the group width missed every cell the trainer wrote under the neuron's
	// own width.
	uint pad = 0u;
	if (bits > WNN_WIDE_ADDRESS_THRESHOLD)
	{
		while (pad < bits && connections[pad] < 0)
			pad++;
	}
	uint own_bits = bits - pad;
	WnnAddr a = wnn_addr_begin(own_bits);
	for (uint i = 0; i < own_bits; i++)
	{
		int conn_idx = connections[pad + i];
		bool bit = false;
		if (conn_idx >= 0)
		{
			uint word_idx = uint(conn_idx) / 64;
			uint bit_idx = uint(conn_idx) % 64;
			bit = ((packed_input[word_idx] >> bit_idx) & 1uL) != 0uL;
		}
		wnn_addr_push(a, i, bit);
	}
	return wnn_addr_finish(a);
}

// Dense variant — safe to truncate: dense memory caps bits at the sparse
// threshold (well below 32).
inline uint wnn_compute_address(
		device const ulong *packed_input,
		device const int *connections,
		uint bits)
{
	return uint(wnn_compute_address_u64(packed_input, connections, bits));
}

// Read a 2-bit cell from dense packed memory words.
inline uint wnn_read_cell(
		device const long *memory_words,
		uint neuron_idx,
		uint address,
		uint words_per_neuron)
{
	uint word_idx = address / WNN_CELLS_PER_WORD;
	uint cell_idx = address % WNN_CELLS_PER_WORD;
	uint word_offset = neuron_idx * words_per_neuron + word_idx;
	long word = memory_words[word_offset];
	// Shift in 64-bit first, then truncate (uint(word) would drop upper bits)
	return uint(word >> (cell_idx * WNN_BITS_PER_CELL)) & WNN_CELL_MASK;
}

// Cell → forward-pass weight (mirrors neuron_memory.rs cell_to_weight).
// TERNARY: FALSE=0, TRUE=1, EMPTY=empty_value.
// QUAD modes: table lookup — ternary and quad encodings agree only on cell 0.
inline float wnn_cell_weight(uint cell, uint memory_mode, float empty_value)
{
	if (memory_mode == WNN_MODE_TERNARY)
	{
		if (cell == 0u)
		{
			return 0.0f;
		}
		if (cell == 1u)
		{
			return 1.0f;
		}
		return empty_value;
	}
	if (memory_mode == WNN_MODE_PLN)
	{
		// PLN shares TERNARY's cells; deterministic form = fair-coin EXPECTED
		// value on the u-state (0.5, fixed). Stochastic read → wnn_pln_coin.
		if (cell == 0u)
		{
			return 0.0f;
		}
		if (cell == 1u)
		{
			return 1.0f;
		}
		return WNN_PLN_U_EXPECTED;
	}
	if (memory_mode == WNN_MODE_BINARY)
	{
		// Classical 1-bit read: TRUE(1) → 1, everything else → 0.
		return cell == 1u ? 1.0f : 0.0f;
	}
	if (memory_mode == WNN_MODE_QUAD_BINARY)
	{
		// 4-state cells, binary read: WEAK_TRUE(2)/TRUE(3) fire. Mirrors
		// neuron_memory.rs cell_to_weight and the dedicated branch in
		// sparse_forward.metal accumulate_sparse (12/09/2026 — this function
		// used to return the graded weight here, disagreeing with both).
		return cell >= 2u ? 1.0f : 0.0f;
	}
	return WNN_QUAD_WEIGHTS[min(cell, 3u)];
}

// ---------------------------------------------------------------------------
// Bank decode topology — twins of ram_core bank_decode.rs (CTRL-171: the ONE
// shader definition; controller_rollout.metal carried per-shader copies before).
// A bank = one output dimension's `levels` neurons. CUMULATIVE: decoded = mean
// cell weight. ANTAGONIST: E half (levels 0..L/2) | I half (L/2..L), decoded =
// 0.5 + (ΣE − ΣI)/levels. Orthogonal to the memory mode. Parity:
// bank_decode.rs bank_decode_gpu_parity (cargo test -p ram_core).
// ---------------------------------------------------------------------------
constant uint WNN_DECODE_CUMULATIVE = 0u;
constant uint WNN_DECODE_ANTAGONIST = 1u;

// bank_decode::map_target_level twin: N neurons share T coarse thresholds,
// R = N/T contiguous per threshold; ANTAGONIST maps halves to halves.
// Returns (virtual_idx, effective_levels). Divisibility validated host-side.
inline uint2 wnn_map_target_level(uint level_idx, uint levels, uint target_levels, uint decode)
{
	if (target_levels == 0u || target_levels >= levels)
		return uint2(level_idx, levels);
	if (decode == WNN_DECODE_ANTAGONIST)
	{
		uint half_ = levels / 2u;
		uint t_half = target_levels / 2u;
		return (level_idx < half_)
							 ? uint2(level_idx * t_half / half_, target_levels)
							 : uint2(t_half + (level_idx - half_) * t_half / half_, target_levels);
	}
	return uint2(level_idx * target_levels / levels, target_levels);
}

// bank_decode::output_target_bit twin: the thermometer target bit per level.
// CUMULATIVE: classic thermometer. ANTAGONIST: E/I halves (net>0 lights the
// first net·levels excitatory cells; net<0 the inhibitory ones). Branches on
// TOPOLOGY only — the memory mode is not consulted.
inline bool wnn_bank_target_bit(float d, uint level_idx, uint levels, uint decode)
{
	if (decode == WNN_DECODE_ANTAGONIST)
	{
		uint half_l = levels / 2u;
		float net = d - 0.5f;
		if (level_idx < half_l)
			return net > 0.0f && (uint)(net * (float)levels) > level_idx;
		return net < 0.0f && (uint)(-net * (float)levels) > (level_idx - half_l);
	}
	return (uint)(d * (float)levels) > level_idx;
}

// bank_decode::decode_from_sums twin: ANTAGONIST 0.5 + (ΣE − ΣI)/levels;
// CUMULATIVE ΣE/levels (sum_i ignored); clamped to [0, 1]. The caller sums the
// cell weights in its own order (so the float sums stay bit-identical).
// STRICT FP in this scope only (CTRL-171, controller ABI 105): the rollout library
// is compiled fast-math, whose approximate divide made the decode differ from the
// CPU for every non-power-of-two `levels` (≤ f32::EPSILON). math_mode(safe) gives
// the correctly rounded IEEE divide; contract(off) keeps the subtract, divide and
// add as three separately rounded ops, exactly the CPU's expression.
inline float wnn_bank_decode_from_sums(float sum_e, float sum_i, uint levels, uint decode)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	if (decode == WNN_DECODE_ANTAGONIST)
		return clamp(0.5f + (sum_e - sum_i) / (float)levels, 0.0f, 1.0f);
	return clamp(sum_e / (float)levels, 0.0f, 1.0f);
}

// Deterministic hash-PRNG (splitmix64 finalizer) — MUST match neuron_memory.rs
// qsr_hash so CPU and GPU produce identical QSR coins from the same key.
inline ulong wnn_qsr_hash(ulong key)
{
	ulong x = key + 0x9E3779B97F4A7C15uL;
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9uL;
	x = (x ^ (x >> 27)) * 0x94D049BB133111EBuL;
	return x ^ (x >> 31);
}

// QSR stochastic read: fire 1.0 with probability WNN_QUAD_WEIGHTS[cell], else 0.
// `rng` is a mixed ulong (wnn_qsr_hash); top 24 bits → uniform in [0,1).
// Matches neuron_memory.rs qsr_coin exactly.
inline float wnn_qsr_coin(uint cell, ulong rng)
{
	float p = WNN_QUAD_WEIGHTS[min(cell, 3u)];
	float u = float(uint(rng >> 40)) / float(1u << 24);
	return u < p ? 1.0f : 0.0f;
}

// PLN stochastic read: fair coin on the u-state (mirrors neuron_memory.rs
// pln_coin). FALSE(0)→0, TRUE(1)→1 deterministic; EMPTY(2)/u → 50% TRUE.
// Same top-24-bit uniform extraction as wnn_qsr_coin → identical CPU/GPU coins.
inline float wnn_pln_coin(uint cell, ulong rng)
{
	if (cell == 0u)
	{
		return 0.0f;
	}
	if (cell == 1u)
	{
		return 1.0f;
	}
	float u = float(uint(rng >> 40)) / float(1u << 24);
	return u < WNN_PLN_U_EXPECTED ? 1.0f : 0.0f;
}

// Cell → weight WITH stochastic support (mirrors cell_to_weight_rng).
// QSR/PLN flip the seeded coin; every other mode ignores `rng` and equals
// wnn_cell_weight, so a kernel can pass rng unconditionally.
inline float wnn_cell_weight_rng(uint cell, uint memory_mode, float empty_value, ulong rng)
{
	if (memory_mode == WNN_MODE_QSR)
	{
		return wnn_qsr_coin(cell, rng);
	}
	if (memory_mode == WNN_MODE_PLN)
	{
		return wnn_pln_coin(cell, rng);
	}
	return wnn_cell_weight(cell, memory_mode, empty_value);
}

// Per-read QSR key: fold (run_seed, neuron, address, example) into one mixed
// u64 for wnn_qsr_coin. Distinct odd multipliers decorrelate the components; the
// splitmix finalizer (wnn_qsr_hash) then avalanches the result. MUST match
// neuron_memory.rs qsr_key so CPU and GPU draw the identical coin at a fixed seed.
inline ulong wnn_qsr_key(ulong run_seed, uint neuron_idx, ulong address, uint example_idx)
{
	ulong k = run_seed ^ (ulong(example_idx) * 0x9E3779B97F4A7C15uL) ^ (ulong(neuron_idx) * 0xC2B2AE3D27D4EB4FuL) ^ (address * 0x165667B19E3779F9uL);
	return wnn_qsr_hash(k);
}

// ---------------------------------------------------------------------------
// Dense coverage (28/08/2026) — docs/COVERAGE_AWARE_SCORER_SPEC.md
// ---------------------------------------------------------------------------
// A dense word array cannot express "this cell was never addressed": the commit
// lattice maps obs==0, a single negative, and a learned tie all onto
// WEAK_FALSE, so a trained weak-negative and an untouched cell read identically.
// The coverage bitmap is that missing bit — 1 per (neuron, address), set iff
// the cell was written during training. `has_coverage == 0` means the bitmap
// was not tracked, and everything reads as covered so the caller degrades to
// the default behaviour instead of zeroing every genome.
//
// MUST stay byte-identical to `dense_is_covered` on the CPU side
// (adaptive/eval_export.rs) — parity is asserted by the dense coverage tests.
inline bool wnn_is_covered(
		device const ulong *coverage,
		uint has_coverage,
		uint neuron_idx,
		uint address,
		uint addresses_per_neuron)
{
	if (has_coverage == 0u)
		return true;
	uint idx = neuron_idx * addresses_per_neuron + address;
	return ((coverage[idx >> 6] >> (idx & 63u)) & 1ul) == 1ul;
}

// ---------------------------------------------------------------------------
// Multiplicity sources for the accumulators (duplicate-aware scoring,
// worker ABI 23). A slot counts `mult(neuron_idx)` times toward its cluster:
// WnnUnitMult is the logical layout (every slot once; `float(1u) * w == w`
// and `count += 1u`, so the plain kernels compute exactly what they always
// did); WnnSlotMult reads a per-slot multiplicity buffer — a DISTINCT-slot
// layout where a unit stands for its m logical copies. The host only takes
// the weighted path for deterministic modes whose weights are exact quarters
// (adaptive/distinct_scoring.rs), where every partial sum is exact in f32.
// Used by accumulate_sparse_m (sparse_forward.metal) and accumulate_dense_m
// (shaders/ramlm.metal).
// ---------------------------------------------------------------------------
struct WnnUnitMult
{
	inline uint operator()(uint) const { return 1u; }
};

struct WnnSlotMult
{
	device const uint *m;
	inline uint operator()(uint i) const { return m[i]; }
};

// =============================================================================
// Deterministic f32 transcendentals — BIT-IDENTICAL twins of ram_core det_math.rs
// (CTRL-173, controller ABI 114; atan01 / atan2 moved here from controller_rollout.metal,
// where they were ABI 61's). IEEE basic ops only, in the CPU's order; every function carries
// its own strict scope (math_mode(safe), contract(off), precise:: divide / sqrt) so it is the
// same function in a fast-math library too. Metal's own sin / cos / log / atan2 / asin / acos
// round differently from Apple's libm (neither is correctly rounded), so the controller rollout
// never calls them. Accuracy and the exhaustive CPU == GPU sweeps: det_math.rs tests and
// ctrl173_strict_fp_tests.rs.
// =============================================================================
inline float wnn_det_atan01(float a)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float base = 0.0f, t = a;
	if (a > 0.41421357f)
	{
		base = 0.7853982f;
		t = precise::divide(a - 1.0f, a + 1.0f);
	}
	float s = t * t;
	float p = ((((((-0.06666667f * s + 0.07692308f) * s + -0.09090909f) * s + 0.11111111f) * s + -0.14285715f) * s + 0.2f) * s)
		+ -0.33333334f;
	return base + (t + (t * s) * p);
}

inline float wnn_det_atan2(float y, float x)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float ax = fabs(x), ay = fabs(y);
	if (ax == 0.0f && ay == 0.0f)
		return 0.0f;
	bool swap = ay > ax;
	float a = swap ? precise::divide(ax, ay) : precise::divide(ay, ax);
	float r = wnn_det_atan01(a);
	if (swap)
		r = 1.5707964f - r;
	if (x < 0.0f)
		r = 3.1415927f - r;
	if (y < 0.0f)
		r = -r;
	return r;
}

inline float wnn_det_asin(float s)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	return wnn_det_atan2(s, precise::sqrt((1.0f - s) * (1.0f + s)));
}

inline float wnn_det_acos(float c)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	return wnn_det_atan2(precise::sqrt((1.0f - c) * (1.0f + c)), c);
}

// ln for a positive normal finite x (fdlibm logf kernel after an exact 2^k·m split).
inline float wnn_det_ln(float x)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	uint bits = as_type<uint>(x);
	int k = (int)((bits >> 23) & 0xffu) - 127;
	float m = as_type<float>((bits & 0x007fffffu) | 0x3f800000u);
	if (m > 1.41421356f)
	{
		m = m * 0.5f;
		k += 1;
	}
	float f = m - 1.0f;
	float s = precise::divide(f, 2.0f + f);
	float z = s * s;
	float w = z * z;
	float t1 = w * (0.40000972f + w * 0.24279079f);
	float t2 = z * (0.6666666f + w * 0.28498787f);
	float r = t2 + t1;
	float hfsq = 0.5f * f * f;
	float kf = (float)k;
	return kf * 0.69313812f - ((hfsq - (s * (hfsq + r) + kf * 9.0580006e-6f)) - f);
}

// CTRL-173 (ABI 114): e^x, det_math.rs exp_det twin (fdlibm expf; + − × ÷ and bit moves; a result that
// would be subnormal is flushed to 0 on BOTH sides).
inline float wnn_det_exp(float x)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	if (isnan(x))
		return x;
	if (x > 88.72283f)
		return INFINITY;
	if (x < -87.33654f)
		return 0.0f;
	int k = (int)(x * 1.442695f + (x < 0.0f ? -0.5f : 0.5f));
	float kf = (float)k;
	float hi = x - kf * 6.9314575e-1f;
	float lo = kf * 1.4286068e-6f;
	float r = hi - lo;
	float t = r * r;
	float c = r - t * (1.6666625e-1f + t * -2.7667333e-3f);
	float y = 1.0f - ((lo - precise::divide(r * c, 2.0f - c)) - hi);
	int h = k / 2;
	return y * as_type<float>((uint)(h + 127) << 23) * as_type<float>((uint)(k - h + 127) << 23);
}

// CTRL-173 (ABI 114): a^g for a ≥ 0, g > 0 — det_math.rs pow_det twin.
inline float wnn_det_pow(float a, float g)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	if (a < 1.17549435e-38f)
		return 0.0f;
	if (a == 1.0f)
		return 1.0f;
	return wnn_det_exp(g * wnn_det_ln(a));
}

// x = j·π/2 + r (3-part Cody-Waite, |x| < 2^11); sin / cos Taylor kernels on [−π/4, π/4].
inline float wnn_det_reduce_pio2(float x, thread int &j)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float jf = floor(x * 0.63661975f + 0.5f);
	j = (int)jf;
	return ((x - jf * 1.5703125f) - jf * 4.837512969970703e-4f) - jf * 7.549790126e-8f;
}

inline float wnn_det_sin_kernel(float r)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float z = r * r;
	return r + (r * z) * (-0.16666667f + z * (8.3333335e-3f + z * (-1.984127e-4f + z * (2.7557319e-6f + z * -2.5052108e-8f))));
}

inline float wnn_det_cos_kernel(float r)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float z = r * r;
	float hz = 0.5f * z;
	float w = 1.0f - hz;
	return w + (((1.0f - w) - hz) + (z * z) * (4.1666668e-2f + z * (-1.3888889e-3f + z * (2.4801588e-5f + z * -2.755732e-7f))));
}

inline float wnn_det_sin(float x)
{
	int j;
	float r = wnn_det_reduce_pio2(x, j);
	switch (j & 3)
	{
		case 0: return wnn_det_sin_kernel(r);
		case 1: return wnn_det_cos_kernel(r);
		case 2: return -wnn_det_sin_kernel(r);
		default: return -wnn_det_cos_kernel(r);
	}
}

inline float wnn_det_cos(float x)
{
	int j;
	float r = wnn_det_reduce_pio2(x, j);
	switch (j & 3)
	{
		case 0: return wnn_det_cos_kernel(r);
		case 1: return -wnn_det_sin_kernel(r);
		case 2: return -wnn_det_cos_kernel(r);
		default: return wnn_det_sin_kernel(r);
	}
}

// Box-Muller standard normal (u1 ∈ [1e-7, 1], clamped by the caller; u2 ∈ [0, 1)).
inline float wnn_det_box_muller(float u1, float u2)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	return precise::sqrt(-2.0f * wnn_det_ln(u1)) * wnn_det_cos(6.2831855f * u2);
}
