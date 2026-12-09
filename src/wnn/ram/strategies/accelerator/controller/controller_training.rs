//! BPTT/EDRA training for WnnController — Rust implementation.
//!
//! This is the Rust port of the Python BPTT/EDRA reference in
//! `src/wnn/control/bptt_trainer.py`. The Rust port is needed because
//! (a) Python uses TRINARY memory but the WnnController uses
//! QUAD_WEIGHTED — only a native Rust trainer can write the WEAK_FALSE
//! and WEAK_TRUE values that give QSR its partial-confidence semantics;
//! (b) inference + training share the same SparseLayerMemory backing
//! store; (c) per-step training of a 1 kHz control loop benefits
//! enormously from avoiding the Python/torch round trip.
//!
//! ## Status: SCAFFOLD with a SIMPLIFIED solver
//!
//! The full beam-search constraint solver from
//! `src/wnn/ram/core/Memory.py::_solve_partial_connectivity` is a
//! significant port (500+ LOC of careful Rust). This file currently has:
//!
//!   - `train_step_greedy`: single-step write that nudges output cells
//!     toward the target with QSR semantics. NO state-layer back-prop
//!     yet (single-step EDRA: only output supervised, state is whatever
//!     the controller's current forward pass produces).
//!   - `train_episode`: outer loop that runs sim + PID + train_step_greedy
//!     for a single training episode. Mirrors the Python `train_bptt`
//!     outer loop but stays in Rust end-to-end.
//!
//! TODO (left to a follow-up commit):
//!
//!   - `solve_constraints_sparse`: per-neuron beam search over candidate
//!     input bit assignments. Faithful port of
//!     `_solve_partial_connectivity` from Memory.py:673. ~300-500 LOC.
//!   - `bptt_train_window`: K-step BPTT-through-time using the above
//!     solver to propagate desired state targets backward across K
//!     consecutive sim steps. ~150 LOC.
//!
//! The simplified `train_step_greedy` is enough to validate the
//! end-to-end pipeline + start collecting data on whether single-step
//! EDRA is sufficient for attitude stabilization. The decision on
//! whether to invest in full BPTT-through-time will be data-driven from
//! the simplified-trainer results.

use ram_core::cell_mode::CellMode;
use pyo3::prelude::*;
use rayon::prelude::*;

// ============================================================================
// EDRA constraint solver — faithful Rust port of
// Memory._solve_partial_connectivity (src/wnn/ram/core/Memory.py:673-819).
//
// Given the current input bits + a desired per-neuron output (target_bits),
// search for a NEW input-bit assignment whose addresses, when written to the
// neurons' memory, produce the target outputs — at minimum cost. This is the
// core EDRA primitive: it answers "what input would have produced the right
// answer?" so we can write memory at that address (commit) and/or propagate
// the desired input backward (BPTT).
//
// TRINARY value space (matches Memory.py): FALSE=0, TRUE=1, EMPTY=2.
// Cost function (Garcia 2003): CONFLICT=20, EMPTY=10, HAMMING=1, SATURATION=15.
//
// This port targets the DENSE-addressable regime (memory_size = 2^bits with
// bits small enough to enumerate, ≲ 2^16). Each neuron's full address space
// is scanned for candidate addresses; that matches how the Python solver
// works and how the controller's small state/output layers (b ≤ ~12) are
// configured. Large-b sparse memories would need a touched-addresses-only
// variant (future work).
// ============================================================================

/// TRINARY memory values (mirrors wnn.ram.core.MemoryVal).
pub const TRI_FALSE: u8 = 0;
pub const TRI_TRUE: u8 = 1;
pub const TRI_EMPTY: u8 = 2;

const CONFLICT_COST: f64 = 20.0;
const EMPTY_COST: f64 = 10.0;
const HAMMING_COST: f64 = 1.0;
const SATURATION_COST: f64 = 15.0;
const MAX_BEAM_WIDTH: usize = 64;
// Hard cap on addresses EXAMINED per neuron when hunting low-Hamming untrained
// candidates (reachable_topk_for_neuron part b). Without it, a densely-trained
// neuron — e.g. TERNARY, which writes hard TRUE/FALSE across most reachable
// addresses so nothing low-Hamming is untrained — makes the radius climb and each
// extra radius enumerates C(n_bits, h) combos (hundreds of millions at 30 bits),
// ballooning the candidate Vec to tens of GB (the 14/07 TERNARY grid OOM: 35GB RSS
// vs QUAD's 1.5GB on the identical config). Bounding the scan is prediction-
// preserving for any non-saturated neuron: a normal solve reaches k_top within a
// few radii and breaks FAR below this budget, so its result is bit-identical; only
// the pathological dense case is capped, and the far-Hamming untrained cells it
// would have found carry high HAMMING_COST and get truncated below anyway.
const MAX_REACH_SCAN: usize = 1_000_000;

/// Decode an integer address into its `n_bits` bits, MSB-first.
/// Matches Memory.decode_addresses_bits: bit i = (addr >> (n_bits-1-i)) & 1.
#[inline]
fn address_bit(addr: usize, i: usize, n_bits: usize) -> bool
{
	((addr >> (n_bits - 1 - i)) & 1) != 0
}

/// WNN-11: the address-bit mask of a neuron's `-1` pad slots (MSB-first, the `address_bit`
/// order). A pad is a FORCED 0 bit (ram_core `address_over`: a narrow neuron right-aligned in a
/// wider stride), never a free variable and never an index: a candidate address with a 1 on a pad
/// slot is unreachable, and the solver never writes a pad back into the input. No pads (every
/// genome before WNN-11) => 0, which every caller treats as a no-op.
#[inline]
pub(crate) fn pad_mask(conn: &[i64], n_bits: usize) -> usize
{
	conn[..n_bits].iter().enumerate().filter(|&(_, &c)| c < 0).fold(0usize, |m, (k, _)| m | (1usize << (n_bits - 1 - k)))
}

/// The address space a neuron really owns: 2^(n_bits - pads). Its occupancy (the saturation
/// term) is measured against THIS, so a padded neuron costs exactly as its narrow self.
#[inline]
fn own_memory_size(pad: usize, n_bits: usize) -> usize
{
	1usize << (n_bits - pad.count_ones() as usize)
}

/// Occupancy of a neuron's OWN space from its written entries: (QSR count = unwritten cells read
/// EMPTY + written cells != WEAK_FALSE, TRINARY count = written cells != EMPTY). An entry with a
/// 1 on a pad slot is outside the own space and is not counted (no pads: every entry counts).
#[inline]
fn own_occupancy(entries: &[(u64, u8)], pad: usize, own: usize) -> (usize, usize)
{
	let mine = || entries.iter().filter(|&&(a, _)| a as usize & pad == 0);
	let written = mine().count();
	let qsr = (own - written) + mine().filter(|&&(_, v)| v != WEAK_FALSE).count();
	(qsr, mine().filter(|&&(_, v)| v != TRI_EMPTY).count())
}

/// The non-pad slots of a neuron, ascending: the only positions a Hamming hunt may flip.
#[inline]
fn free_positions(pad: usize, n_bits: usize) -> Vec<usize>
{
	(0..n_bits).filter(|&k| (pad >> (n_bits - 1 - k)) & 1 == 0).collect()
}

/// A candidate partial assignment of input bits during the beam search.
/// `bits[j]` is -1 (unset), 0 (FALSE), or 1 (TRUE) for input bit j.
#[derive(Clone)]
struct Candidate
{
	bits: Vec<i8>,
	cost: f64,
}

/// Faithful port of `_solve_partial_connectivity`.
///
/// Args mirror the Python signature:
///   - `read_cell(neuron, addr)`: closure returning the TRINARY cell value.
///   - `connections`: flat `num_neurons * n_bits_per_neuron` input-bit indices.
///   - `input_bits`: current input pattern (length `total_input_bits`).
///   - `target_bits`: desired output per neuron (length `num_neurons`).
///   - `allow_override`: if true, conflicting cells are allowed (validity = all).
///   - `n_immutable_bits`: leading input bits that cannot change.
///   - `topk_per_neuron`: top-K candidate addresses considered per neuron.
///
/// Returns the solved input bits (length `total_input_bits`) or None if no
/// satisfiable assignment exists. Uses ARGMIN selection (deterministic) to
/// match the parity-test configuration.
pub fn solve_partial_connectivity_trinary<F: Fn(usize, usize) -> u8>(
	read_cell: F,
	connections: &[i64],
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: &[bool],
	target_bits: &[bool],
	allow_override: bool,
	n_immutable_bits: usize,
	topk_per_neuron: usize,
) -> Option<Vec<bool>>
{
	let memory_size = 1usize << n_bits_per_neuron;
	let beam_width = MAX_BEAM_WIDTH.min((8 * num_neurons).max(16));
	let k_top = topk_per_neuron.min(memory_size);

	// ---- Precompute per-neuron per-address cost + validity ----
	// per_neuron_cost[n][addr], valid[n][addr].
	let mut per_neuron_cost = vec![vec![0.0f64; memory_size]; num_neurons];
	let mut valid = vec![vec![true; memory_size]; num_neurons];

	for n in 0..num_neurons
	{
		let conn = &connections[n * n_bits_per_neuron..(n + 1) * n_bits_per_neuron];
		let desired = if target_bits[n] { TRI_TRUE } else { TRI_FALSE };
		let pad = pad_mask(conn, n_bits_per_neuron);

		// Occupancy → saturation penalty (fraction of non-empty cells of the OWN space).
		let mut occupied = 0usize;
		for addr in (0..memory_size).filter(|a| a & pad == 0)
		{
			if read_cell(n, addr) != TRI_EMPTY
			{
				occupied += 1;
			}
		}
		let saturation_penalty =
			SATURATION_COST * (occupied as f64 / own_memory_size(pad, n_bits_per_neuron) as f64);

		// Current address bits for this neuron (the input projected onto conn).
		// Used for the Hamming term.
		// current[k] = input_bits[conn[k]]
		// hamming(addr) = count of k where address_bit(addr,k) != current[k]

		// Duplicate-connection consistency pre-filter: if conn has duplicates,
		// addresses where the duplicated positions disagree are unreachable.
		// We detect duplicates once.
		let mut has_dupes = false;
		{
			let mut seen = std::collections::HashMap::new();
			for &c in conn.iter().filter(|&&c| c >= 0)
			{
				*seen.entry(c).or_insert(0usize) += 1;
				if seen[&c] > 1
				{
					has_dupes = true;
				}
			}
		}

		for addr in 0..memory_size
		{
			let cell = read_cell(n, addr);
			let conflict = cell != TRI_EMPTY && cell != desired;
			let empty = cell == TRI_EMPTY;

			// validity (a 1 on a pad slot is unreachable: pads are forced 0s)
			let mut ok = (if allow_override { true } else { !conflict }) && addr & pad == 0;

			// duplicate-index consistency
			if ok && has_dupes
			{
				// For each set of duplicate connection positions, all the
				// address bits at those positions must agree.
				// Group conn positions by their input-bit index.
				// (Recomputed per address — cheap for small memory_size.)
				let mut groups: std::collections::HashMap<i64, Vec<usize>> =
					std::collections::HashMap::new();
				for (k, &c) in conn.iter().enumerate().filter(|&(_, &c)| c >= 0)
				{
					groups.entry(c).or_default().push(k);
				}
				'dup: for (_idx, positions) in groups.iter()
				{
					if positions.len() > 1
					{
						let first = address_bit(addr, positions[0], n_bits_per_neuron);
						for &p in &positions[1..]
						{
							if address_bit(addr, p, n_bits_per_neuron) != first
							{
								ok = false;
								break 'dup;
							}
						}
					}
				}
			}

			valid[n][addr] = ok;

			// hamming
			let mut hamming = 0u32;
			for k in 0..n_bits_per_neuron
			{
				let abit = address_bit(addr, k, n_bits_per_neuron);
				let cbit = conn[k] >= 0 && input_bits[conn[k] as usize];
				if abit != cbit
				{
					hamming += 1;
				}
			}

			let cost = CONFLICT_COST * (conflict as u32 as f64)
				+ EMPTY_COST * (empty as u32 as f64)
				+ HAMMING_COST * (hamming as f64)
				+ saturation_penalty;
			per_neuron_cost[n][addr] = if ok { cost } else { f64::INFINITY };
		}
	}

	run_beam_search(
		&per_neuron_cost,
		connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		input_bits,
		n_immutable_bits,
		k_top,
		beam_width,
	)
}

/// Shared beam search over neurons, parameterized by a precomputed
/// `per_neuron_cost[neuron][addr]` matrix (INFINITY = invalid address).
/// Both the TRINARY and QSR solvers feed their own cost matrices here.
fn run_beam_search(
	per_neuron_cost: &[Vec<f64>],
	connections: &[i64],
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: &[bool],
	n_immutable_bits: usize,
	k_top: usize,
	beam_width: usize,
) -> Option<Vec<bool>>
{
	let memory_size = 1usize << n_bits_per_neuron;
	// Exhaustive top-k per neuron from the full cost vector. Stable sort by
	// cost over ascending-address input => ties broken by ascending address.
	let top_k: Vec<Vec<(usize, f64)>> = (0..num_neurons)
		.map(|n| {
			let mut addr_cost: Vec<(usize, f64)> = (0..memory_size)
				.map(|a| (a, per_neuron_cost[n][a]))
				.filter(|&(_, c)| c.is_finite())
				.collect();
			addr_cost.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
			addr_cost.truncate(k_top);
			addr_cost
		})
		.collect();
	run_beam_search_from_topk(
		&top_k,
		connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		input_bits,
		n_immutable_bits,
		beam_width,
	)
}

/// Beam search over neurons given a PRECOMPUTED top-k address list per neuron.
/// `top_k_per_neuron[n]` must be sorted ascending by (cost, address) — both the
/// exhaustive `run_beam_search` and the reachable solver produce that order, so
/// the beam expansion (and its exact-cost tie-breaking) is identical for both.
fn run_beam_search_from_topk(
	top_k_per_neuron: &[Vec<(usize, f64)>],
	connections: &[i64],
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: &[bool],
	n_immutable_bits: usize,
	beam_width: usize,
) -> Option<Vec<bool>>
{
	let mut beam: Vec<Candidate> = vec![Candidate {
		bits: vec![-1i8; total_input_bits],
		cost: 0.0,
	}];
	if n_immutable_bits > 0
	{
		for j in 0..n_immutable_bits.min(total_input_bits)
		{
			beam[0].bits[j] = input_bits[j] as i8;
		}
	}

	for n in 0..num_neurons
	{
		let conn = &connections[n * n_bits_per_neuron..(n + 1) * n_bits_per_neuron];

		let addr_cost = &top_k_per_neuron[n];
		if addr_cost.is_empty()
		{
			return None;
		}

		// Expand beam × addresses. PERF: the old path cloned a full
		// Vec<i8>[total_input_bits] for EVERY (beam × addr) pair (incl. conflicts
		// and soon-truncated ones) — hundreds of K allocations/window dominated
		// runtime for these tiny nets. Instead: (1) conflict-check against the
		// parent's bits WITHOUT cloning, recording only (parent_idx, addr, cost);
		// (2) stable-sort by cost + truncate to beam_width; (3) materialize bit
		// vectors for the SURVIVORS only. Rust's sort_by is stable and `refs` is
		// built in the same parent-major/addr-minor order the old `expanded` was,
		// so the surviving set, order, and argmin are bit-identical.
		let mut refs: Vec<(usize, u64, f64)> = Vec::with_capacity(beam.len() * addr_cost.len());
		for (pi, cand) in beam.iter().enumerate()
		{
			for &(addr, acost) in addr_cost
			{
				let mut conflict = false;
				for k in (0..n_bits_per_neuron).filter(|&k| conn[k] >= 0)
				{
					let pos = conn[k] as usize;
					let abit = address_bit(addr, k, n_bits_per_neuron) as i8;
					let cur = cand.bits[pos];
					if cur != -1 && cur != abit
					{
						conflict = true;
						break;
					}
				}
				if !conflict
				{
					refs.push((pi, addr as u64, cand.cost + acost));
				}
			}
		}

		if refs.is_empty()
		{
			return None;
		}

		refs.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());
		refs.truncate(beam_width);

		let mut next: Vec<Candidate> = Vec::with_capacity(refs.len());
		for (pi, addr, cost) in refs
		{
			let mut bits = beam[pi].bits.clone();
			for k in (0..n_bits_per_neuron).filter(|&k| conn[k] >= 0)
			{
				let pos = conn[k] as usize;
				bits[pos] = address_bit(addr as usize, k, n_bits_per_neuron) as i8;
			}
			next.push(Candidate { bits, cost });
		}
		beam = next;
	}

	// ARGMIN — first minimum (matches torch.argmin / Python cost_calculator).
	let mut best_idx = 0usize;
	let mut best_cost = beam[0].cost;
	for (i, c) in beam.iter().enumerate().skip(1)
	{
		if c.cost < best_cost
		{
			best_cost = c.cost;
			best_idx = i;
		}
	}
	if !best_cost.is_finite()
	{
		return None;
	}
	let best = &beam[best_idx];
	let solved: Vec<bool> = (0..total_input_bits)
		.map(|j| {
			if best.bits[j] == -1
			{
				input_bits[j]
			}
			else
			{
				best.bits[j] == 1
			}
		})
		.collect();
	Some(solved)
}

// ============================================================================
// Reachable-address top-k (avoids the O(2^n_bits) exhaustive scan).
//
// The exhaustive solvers compute a cost for ALL 2^n_bits addresses but only the
// top-k cheapest VALID ones are used. The cheapest addresses are always either
// (a) a trained (written) cell, or (b) an untrained cell with low Hamming
// distance from the "projected" address (the one whose address bits equal the
// current input projected onto the neuron's connections). Untrained cells all
// share the same base cost, so their cost is monotonic in Hamming distance ⇒
// the k cheapest untrained are the k lowest-Hamming ones. Therefore the set
//   {all trained valid cells} ∪ {k_top lowest-Hamming untrained cells}
// provably CONTAINS the global top-k, and sorting it by (cost, address) — the
// same order the exhaustive stable-sort produces — yields the identical top-k.
// This is O(num_trained + k_top·n_bits) instead of O(2^n_bits).
//
// Verified exact against the exhaustive path by tests/test_controller_solver_reachable.py.
// ============================================================================

/// Advance `combo` (h ascending distinct positions chosen from 0..n) to the
/// next combination in lexicographic order. Returns false when exhausted.
fn next_combination(combo: &mut [usize], n: usize) -> bool
{
	let h = combo.len();
	if h == 0
	{
		return false;
	}
	let mut i = h;
	loop
	{
		if i == 0
		{
			return false;
		}
		i -= 1;
		if combo[i] != i + n - h
		{
			combo[i] += 1;
			for j in (i + 1)..h
			{
				combo[j] = combo[j - 1] + 1;
			}
			return true;
		}
	}
}

/// Top-k (addr, cost) for ONE neuron without scanning 2^n_bits.
/// cost(addr) = base_and_valid(cell_value(addr)) + HAMMING_COST·hamming + saturation.
/// `entries`: written cells (addr, val). `default_val`: value of unwritten cells.
/// `base_and_valid(val)`: per-cell base cost, or None if the address is invalid.
/// `dup_groups`: connection-position groups (len>1) for trinary duplicate-index
/// consistency; empty for QSR (every address valid). Result sorted (cost, addr).
/// Integer ranking key for a phase-1 candidate: `QSR_DISTANCE_COST*d + HAMMING_COST*h`
/// with `d = nudge_distance(val, target)` and `h = popcount(addr ^ proj)`.
///
/// WHY AN INTEGER KEY EXISTS AT ALL — this is what makes the GPU port possible. The
/// solver ranks candidates by `7.0*d + 1.0*h + saturation` in f64, and **Metal has no
/// f64**, so a naive port could not reproduce the ordering. But `saturation` is computed
/// ONCE PER NEURON (outside the candidate loop) and added identically to every candidate
/// of that neuron, so within a neuron's top-k it is a constant offset that cannot change
/// any comparison. What remains, `7*d + 1*h`, is a small integer — d ∈ 0..3, h ∈ 0..n_bits
/// — exactly representable, so ordering by this key is IDENTICAL to ordering by the f64
/// cost, and ties fall through to the address on both sides exactly as before.
///
/// This does NOT extend to phase 2: the beam sums costs ACROSS neurons, where the
/// per-neuron saturation constants differ and genuinely participate. f32-vs-f64 there is
/// an open question, not a solved one.
#[inline]
pub(crate) fn candidate_rank(val: u8, target_true: bool, mode: u8, addr: usize, proj: usize)
	-> u32
{
	let d = CellMode::of(mode).nudge_distance(val, target_true) as u32;
	let h = (addr ^ proj).count_ones();
	QSR_DISTANCE_COST as u32 * d + HAMMING_COST as u32 * h
}

/// The address a neuron's connections project the CURRENT input onto:
/// `address_bit(proj, k) == input_bits[conn[k]]`, **MSB-first** — bit k of the address
/// sits at position `n_bits-1-k`, not `k`.
///
/// Promoted out of `reachable_topk_for_neuron` (04/08/2026) so the GPU twin has a single
/// CPU definition to be proven against, rather than a copy that can drift. Bit order is
/// exactly the kind of detail that drifts silently — an LSB-first twin produces perfectly
/// plausible addresses that are simply the wrong ones (cf. the 27dabcf8 MSB-first bug).
#[inline]
pub(crate) fn projected_address(conn: &[i64], input_bits: &[bool], n_bits: usize) -> usize
{
	// The beam/Hamming trainer DECODES address bits (see reachable_topk_for_neuron),
	// which only means something while the address IS the tuple. Above ram_core's
	// WIDE_ADDRESS_THRESHOLD it is a hash: wide state layers must drop-and-relearn
	// (genome_cells.rs), never beam. Loud, not silent-garbage.
	assert!(
		n_bits <= ram_core::neuron_memory::WIDE_ADDRESS_THRESHOLD,
		"projected_address: {n_bits}-bit layer exceeds the 64-bit raw-address regime; \
		 wide layers cannot use the beam trainer (drop-and-relearn instead)"
	);
	// ONE address definition (ram_core::neuron_memory::address_over): a `-1` pad reads as a 0
	// bit (WNN-11: `input_bits[-1 as usize]` panicked in debug and read garbage in release).
	ram_core::neuron_memory::compute_address(input_bits, conn, n_bits)
}

pub(crate) fn reachable_topk_for_neuron(
	entries: &[(u64, u8)],
	default_val: u8,
	conn: &[i64],
	input_bits: &[bool],
	n_bits: usize,
	k_top: usize,
	saturation: f64,
	base_and_valid: &dyn Fn(u8) -> Option<f64>,
	dup_groups: &[Vec<usize>],
) -> Vec<(usize, f64)>
{
	let proj = projected_address(conn, input_bits, n_bits);
	let dup_ok = |addr: usize| -> bool {
		for g in dup_groups
		{
			let first = (addr >> (n_bits - 1 - g[0])) & 1;
			for &p in &g[1..]
			{
				if (addr >> (n_bits - 1 - p)) & 1 != first
				{
					return false;
				}
			}
		}
		true
	};
	let trained: std::collections::HashSet<usize> =
		entries.iter().map(|&(a, _)| a as usize).collect();
	reachable_topk_core(
		entries,
		&|a: usize| trained.contains(&a),
		default_val,
		proj,
		pad_mask(conn, n_bits),
		&dup_ok,
		n_bits,
		k_top,
		saturation,
		base_and_valid,
	)
}

/// The body of `reachable_topk_for_neuron` with the "is this address written?" test
/// supplied by the caller (ABI 35 B): the bptt walk answers it from a window-lived
/// SolverView instead of rebuilding a HashSet of the neuron per record.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reachable_topk_core(
	entries: &[(u64, u8)],
	trained: &dyn Fn(usize) -> bool,
	default_val: u8,
	proj: usize,
	pad: usize,
	dup_ok: &dyn Fn(usize) -> bool,
	n_bits: usize,
	k_top: usize,
	saturation: f64,
	base_and_valid: &dyn Fn(u8) -> Option<f64>,
) -> Vec<(usize, f64)>
{
	let mut cands: Vec<(usize, f64)> = Vec::new();

	// (a) Trained cells (never one with a 1 on a pad slot: unreachable).
	for &(addr, val) in entries
	{
		let a = addr as usize;
		if !dup_ok(a) || a & pad != 0
		{
			continue;
		}
		if let Some(base) = base_and_valid(val)
		{
			let h = (a ^ proj).count_ones() as f64;
			cands.push((a, base + HAMMING_COST * h + saturation));
		}
	}

	// (b) k_top lowest-Hamming untrained cells (value = default_val), flipping only the
	// non-pad slots (a pad is a forced 0, so `proj` already holds it at 0). No pads => the
	// free slots are 0..n_bits and the enumeration is the historical one.
	if let Some(base_def) = base_and_valid(default_val)
	{
		let free = free_positions(pad, n_bits);
		let nf = free.len();
		let mut collected = 0usize;
		let mut examined = 0usize;
		let mut h = 0usize;
		'radius: while h <= nf
		{
			let mut combo: Vec<usize> = (0..h).collect();
			loop
			{
				let mut addr = proj;
				for &q in &combo
				{
					addr ^= 1usize << (n_bits - 1 - free[q]);
				}
				if !trained(addr) && dup_ok(addr)
				{
					cands.push((addr, base_def + HAMMING_COST * (h as f64) + saturation));
					collected += 1;
				}
				examined += 1;
				// Bounded scan (see MAX_REACH_SCAN): stop the whole hunt once we've
				// examined the budget of addresses without reaching k_top. Prevents
				// the C(n_bits, h) radius-climb blow-up on densely-trained neurons.
				if examined >= MAX_REACH_SCAN
				{
					break 'radius;
				}
				if !next_combination(&mut combo, nf)
				{
					break;
				}
			}
			if collected >= k_top
			{
				break;
			}
			h += 1;
		}
	}

	// (cost, addr) is a TOTAL order here (addresses are unique: written cells are
	// distinct and the untrained hunt skips written ones), so selecting the k_top
	// smallest and sorting only those equals a full sort + truncate — bit-identical,
	// O(n) instead of O(n log n) for the ~thousands of written cells per neuron.
	let cmp = |a: &(usize, f64), b: &(usize, f64)| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0));
	if k_top == 0
	{
		cands.clear();
		return cands;
	}
	if cands.len() > k_top
	{
		cands.select_nth_unstable_by(k_top - 1, cmp);
		cands.truncate(k_top);
	}
	cands.sort_by(cmp);
	cands
}

/// ABI 35 (B): `solve_partial_connectivity_qsr_reachable` reading a window-lived
/// SolverView (no per-record clone / HashSet). `base` is the first view neuron of
/// this solve (motor m's bank starts at m*levels). Same phase 1 + beam, so the
/// result is bit-identical.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_qsr_reachable_view(
	view: &crate::solver_view::SolverView,
	base: usize,
	connections: &[i64],
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: &[bool],
	target_bits: &[bool],
	n_immutable_bits: usize,
	topk_per_neuron: usize,
	memory_mode: u8,
) -> Option<Vec<bool>>
{
	let memory_size = 1usize << n_bits_per_neuron;
	let beam_width = MAX_BEAM_WIDTH.min((8 * num_neurons).max(16));
	let k_top = topk_per_neuron.min(memory_size);
	let top_k: Vec<Vec<(usize, f64)>> = (0..num_neurons)
		.into_par_iter()
		.map(|n| {
			let conn = &connections[n * n_bits_per_neuron..(n + 1) * n_bits_per_neuron];
			let target_true = target_bits[n];
			let entries = view.entries(base + n);
			let pad = pad_mask(conn, n_bits_per_neuron);
			let own = own_memory_size(pad, n_bits_per_neuron);
			let (occupied, _) = own_occupancy(entries, pad, own);
			let saturation = SATURATION_COST * (occupied as f64 / own as f64);
			let base_cost = |val: u8| -> Option<f64> {
				Some(
					QSR_DISTANCE_COST
						* CellMode::of(memory_mode).nudge_distance(val, target_true) as f64,
				)
			};
			let proj = projected_address(conn, input_bits, n_bits_per_neuron);
			reachable_topk_core(
				entries,
				&|a: usize| view.contains(base + n, a as u64),
				ram_core::neuron_memory::EMPTY_U8,
				proj,
				pad,
				&|_a: usize| true,
				n_bits_per_neuron,
				k_top,
				saturation,
				&base_cost,
			)
		})
		.collect();
	run_beam_search_from_topk(
		&top_k,
		connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		input_bits,
		n_immutable_bits,
		beam_width,
	)
}

/// Reachable-address TRINARY solver — exact drop-in for
/// `solve_partial_connectivity_trinary`, but enumerates candidates from the
/// sparse `entries_fn` instead of scanning 2^n_bits. Per-neuron top-k runs in
/// parallel (rayon). `default_val` is the unwritten-cell value (TRI_EMPTY).
pub fn solve_partial_connectivity_trinary_reachable<G: Fn(usize) -> Vec<(u64, u8)> + Sync>(
	entries_fn: G,
	default_val: u8,
	connections: &[i64],
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: &[bool],
	target_bits: &[bool],
	allow_override: bool,
	n_immutable_bits: usize,
	topk_per_neuron: usize,
) -> Option<Vec<bool>>
{
	let memory_size = 1usize << n_bits_per_neuron;
	let beam_width = MAX_BEAM_WIDTH.min((8 * num_neurons).max(16));
	let k_top = topk_per_neuron.min(memory_size);

	let top_k: Vec<Vec<(usize, f64)>> = (0..num_neurons)
		.into_par_iter()
		.map(|n| {
			let conn = &connections[n * n_bits_per_neuron..(n + 1) * n_bits_per_neuron];
			let desired = if target_bits[n] { TRI_TRUE } else { TRI_FALSE };
			let entries = entries_fn(n);
			// Occupancy: written cells != EMPTY (untrained == EMPTY don't count).
			let pad = pad_mask(conn, n_bits_per_neuron);
			let own = own_memory_size(pad, n_bits_per_neuron);
			let (_, occupied) = own_occupancy(&entries, pad, own);
			let saturation = SATURATION_COST * (occupied as f64 / own as f64);
			// Duplicate connection-position groups (consistency filter).
			let mut groups: std::collections::HashMap<i64, Vec<usize>> = std::collections::HashMap::new();
			for (k, &c) in conn.iter().enumerate().filter(|&(_, &c)| c >= 0)
			{
				groups.entry(c).or_default().push(k);
			}
			let dup_groups: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() > 1).collect();
			let base = |val: u8| -> Option<f64> {
				let conflict = val != TRI_EMPTY && val != desired;
				if !allow_override && conflict
				{
					return None;
				}
				let empty = val == TRI_EMPTY;
				Some(CONFLICT_COST * (conflict as u32 as f64) + EMPTY_COST * (empty as u32 as f64))
			};
			reachable_topk_for_neuron(
				&entries,
				default_val,
				conn,
				input_bits,
				n_bits_per_neuron,
				k_top,
				saturation,
				&base,
				&dup_groups,
			)
		})
		.collect();

	run_beam_search_from_topk(
		&top_k,
		connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		input_bits,
		n_immutable_bits,
		beam_width,
	)
}

/// Reachable-address QSR solver — exact drop-in for
/// `solve_partial_connectivity_qsr`. Every address is valid (graded nudge cost);
/// untrained cells read as `default_val` (EMPTY). Per-neuron top-k via rayon.
pub fn solve_partial_connectivity_qsr_reachable<G: Fn(usize) -> Vec<(u64, u8)> + Sync>(
	entries_fn: G,
	default_val: u8,
	connections: &[i64],
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: &[bool],
	target_bits: &[bool],
	n_immutable_bits: usize,
	topk_per_neuron: usize,
	memory_mode: u8,
) -> Option<Vec<bool>>
{
	let memory_size = 1usize << n_bits_per_neuron;
	let beam_width = MAX_BEAM_WIDTH.min((8 * num_neurons).max(16));
	let k_top = topk_per_neuron.min(memory_size);

	let top_k: Vec<Vec<(usize, f64)>> = (0..num_neurons)
		.into_par_iter()
		.map(|n| {
			let conn = &connections[n * n_bits_per_neuron..(n + 1) * n_bits_per_neuron];
			let target_true = target_bits[n];
			let entries = entries_fn(n);
			// Occupancy: read_cell != WEAK_FALSE. Untrained read as EMPTY(2) != 1
			// ⇒ all untrained occupied; plus written cells != WEAK_FALSE.
			let pad = pad_mask(conn, n_bits_per_neuron);
			let own = own_memory_size(pad, n_bits_per_neuron);
			let (occupied, _) = own_occupancy(&entries, pad, own);
			let saturation = SATURATION_COST * (occupied as f64 / own as f64);
			// Mode-aware graded cost (ABI 12): QUAD = lattice steps 0..3;
			// TERNARY/BINARY = 0 match / 1 untrained / 2 explicit flip.
			let base = |val: u8| -> Option<f64> {
				Some(
					QSR_DISTANCE_COST
						* CellMode::of(memory_mode).nudge_distance(val, target_true) as f64,
				)
			};
			reachable_topk_for_neuron(
				&entries,
				default_val,
				conn,
				input_bits,
				n_bits_per_neuron,
				k_top,
				saturation,
				&base,
				&[],
			)
		})
		.collect();

	run_beam_search_from_topk(
		&top_k,
		connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		input_bits,
		n_immutable_bits,
		beam_width,
	)
}

// ============================================================================
// QSR (QUAD_WEIGHTED) constraint solver.
//
// The controller's memory is QUAD_WEIGHTED (FALSE=0, WEAK_FALSE=1,
// WEAK_TRUE=2, TRUE=3), not TRINARY. There is no hard EMPTY sentinel and no
// binary conflict: any cell can be NUDGED toward any target (the QSR training
// rule moves a cell one step per write). So the TRINARY binary CONFLICT/EMPTY
// costs become a GRADED nudge-distance: how many QSR steps a cell is from the
// target side.
//
// Per-neuron cost(addr) for a target bit:
//   nudge_distance = steps to move the cell to the target extreme
//       target TRUE  → 3 - cell   (FALSE=3 steps, ..., TRUE=0 steps)
//       target FALSE → cell        (TRUE=3 steps, ..., FALSE=0 steps)
//   cost = QSR_DISTANCE_COST * nudge_distance
//        + HAMMING_COST      * hamming(addr, current_input_projection)
//        + SATURATION_COST   * occupancy   (fraction of non-default cells)
//
// No address is ever invalid (every cell is nudgeable), so the QSR solver
// never returns None from validity — only from merge conflicts on shared
// input bits (same as TRINARY). The default/untrained cell is WEAK_FALSE(1);
// "occupancy" counts cells != WEAK_FALSE.
// ============================================================================

const QSR_DISTANCE_COST: f64 = 7.0; // per nudge-step; ~half the TRINARY CONFLICT so a
																		// 3-step move (~21) ≈ a hard TRINARY conflict (20).

/// QSR analog of solve_partial_connectivity_trinary. Same beam search, graded
/// nudge-distance cost. `read_cell` returns QSR values 0..3. Default/untrained
/// cell value is WEAK_FALSE(1).
pub fn solve_partial_connectivity_qsr<F: Fn(usize, usize) -> u8>(
	read_cell: F,
	connections: &[i64],
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: &[bool],
	target_bits: &[bool],
	n_immutable_bits: usize,
	topk_per_neuron: usize,
) -> Option<Vec<bool>>
{
	let memory_size = 1usize << n_bits_per_neuron;
	let beam_width = MAX_BEAM_WIDTH.min((8 * num_neurons).max(16));
	let k_top = topk_per_neuron.min(memory_size);

	let mut per_neuron_cost = vec![vec![0.0f64; memory_size]; num_neurons];
	for n in 0..num_neurons
	{
		let conn = &connections[n * n_bits_per_neuron..(n + 1) * n_bits_per_neuron];
		let target_true = target_bits[n];
		let pad = pad_mask(conn, n_bits_per_neuron);

		// Occupancy: fraction of the OWN cells differing from the WEAK_FALSE default.
		let mut occupied = 0usize;
		for addr in (0..memory_size).filter(|a| a & pad == 0)
		{
			if read_cell(n, addr) != WEAK_FALSE
			{
				occupied += 1;
			}
		}
		let saturation_penalty =
			SATURATION_COST * (occupied as f64 / own_memory_size(pad, n_bits_per_neuron) as f64);

		for addr in 0..memory_size
		{
			if addr & pad != 0
			{
				per_neuron_cost[n][addr] = f64::INFINITY; // a 1 on a pad slot: unreachable
				continue;
			}
			let cell = read_cell(n, addr);
			let dist = CellMode::QuadWeighted.nudge_distance(cell, target_true) as f64;
			let mut hamming = 0u32;
			for k in 0..n_bits_per_neuron
			{
				if address_bit(addr, k, n_bits_per_neuron) != (conn[k] >= 0 && input_bits[conn[k] as usize])
				{
					hamming += 1;
				}
			}
			per_neuron_cost[n][addr] =
				QSR_DISTANCE_COST * dist + HAMMING_COST * (hamming as f64) + saturation_penalty;
		}
	}

	run_beam_search(
		&per_neuron_cost,
		connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		input_bits,
		n_immutable_bits,
		k_top,
		beam_width,
	)
}

/// The 4-state untrained cell (occupancy baseline of the QSR solver). The QUAD
/// lattice step itself is ram_core `cell_write::quad_step` (12/11/2026: the
/// nudge_toward / nudge_toward_value copies that lived here were removed).
const WEAK_FALSE: u8 = ram_core::neuron_memory::QUAD_WEAK_FALSE as u8;

// ============================================================================
// Python bindings
// ============================================================================

/// PyO3 wrapper for `solve_partial_connectivity_trinary` — used by the
/// parity test that checks the Rust port matches Python's
/// `Memory._solve_partial_connectivity` exactly.
///
/// Memory state is passed as a flat `num_neurons * memory_size` array of
/// TRINARY cell values (row-major: cell (n, addr) at index n*memory_size+addr).
/// Returns the solved input bits, or None if unsatisfiable.
#[pyfunction]
#[pyo3(signature = (
	cells_flat,
	connections,
	num_neurons,
	n_bits_per_neuron,
	total_input_bits,
	input_bits,
	target_bits,
	allow_override = false,
	n_immutable_bits = 0,
	topk_per_neuron = 4,
))]
#[allow(clippy::too_many_arguments)]
pub fn solve_partial_trinary_py(
	cells_flat: Vec<u8>,
	connections: Vec<i64>,
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: Vec<bool>,
	target_bits: Vec<bool>,
	allow_override: bool,
	n_immutable_bits: usize,
	topk_per_neuron: usize,
) -> PyResult<Option<Vec<bool>>>
{
	let memory_size = 1usize << n_bits_per_neuron;
	let expected = num_neurons * memory_size;
	if cells_flat.len() != expected
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"cells_flat length {} != num_neurons * 2^bits = {}",
			cells_flat.len(),
			expected
		)));
	}
	if connections.len() != num_neurons * n_bits_per_neuron
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"connections length {} != num_neurons * n_bits_per_neuron = {}",
			connections.len(),
			num_neurons * n_bits_per_neuron
		)));
	}
	let read = |n: usize, addr: usize| cells_flat[n * memory_size + addr];
	Ok(solve_partial_connectivity_trinary(
		read,
		&connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		&input_bits,
		&target_bits,
		allow_override,
		n_immutable_bits,
		topk_per_neuron,
	))
}

/// PyO3 wrapper for `solve_partial_connectivity_qsr`. Cells are QSR values
/// 0..3 (default/untrained = WEAK_FALSE=1). Returns the solved input bits.
/// The QSR solver always finds a solution unless shared-bit merge conflicts
/// make the beam empty, so None is rare.
#[pyfunction]
#[pyo3(signature = (
	cells_flat,
	connections,
	num_neurons,
	n_bits_per_neuron,
	total_input_bits,
	input_bits,
	target_bits,
	n_immutable_bits = 0,
	topk_per_neuron = 4,
))]
#[allow(clippy::too_many_arguments)]
pub fn solve_partial_qsr_py(
	cells_flat: Vec<u8>,
	connections: Vec<i64>,
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: Vec<bool>,
	target_bits: Vec<bool>,
	n_immutable_bits: usize,
	topk_per_neuron: usize,
) -> PyResult<Option<Vec<bool>>>
{
	let memory_size = 1usize << n_bits_per_neuron;
	if cells_flat.len() != num_neurons * memory_size
	{
		return Err(pyo3::exceptions::PyValueError::new_err(format!(
			"cells_flat length {} != num_neurons * 2^bits = {}",
			cells_flat.len(),
			num_neurons * memory_size
		)));
	}
	let read = |n: usize, addr: usize| cells_flat[n * memory_size + addr];
	Ok(solve_partial_connectivity_qsr(
		read,
		&connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		&input_bits,
		&target_bits,
		n_immutable_bits,
		topk_per_neuron,
	))
}

/// PyO3 wrapper for the reachable-address TRINARY solver. Cells are passed
/// SPARSELY as parallel (neuron, addr, val) entry arrays + the unwritten-cell
/// `default_val`, so the test can verify the low-Hamming untrained enumeration
/// against the exhaustive `solve_partial_trinary_py` fed the equivalent dense
/// array.
#[pyfunction]
pub fn solve_partial_trinary_reachable_py(
	entry_neurons: Vec<usize>,
	entry_addrs: Vec<u64>,
	entry_vals: Vec<u8>,
	default_val: u8,
	connections: Vec<i64>,
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: Vec<bool>,
	target_bits: Vec<bool>,
	allow_override: bool,
	n_immutable_bits: usize,
	topk_per_neuron: usize,
) -> PyResult<Option<Vec<bool>>>
{
	let mut per_neuron: Vec<Vec<(u64, u8)>> = vec![Vec::new(); num_neurons];
	for i in 0..entry_neurons.len()
	{
		per_neuron[entry_neurons[i]].push((entry_addrs[i], entry_vals[i]));
	}
	let entries_fn = |n: usize| per_neuron[n].clone();
	Ok(solve_partial_connectivity_trinary_reachable(
		entries_fn,
		default_val,
		&connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		&input_bits,
		&target_bits,
		allow_override,
		n_immutable_bits,
		topk_per_neuron,
	))
}

/// PyO3 wrapper for the reachable-address QSR solver (sparse entry arrays).
#[pyfunction]
pub fn solve_partial_qsr_reachable_py(
	entry_neurons: Vec<usize>,
	entry_addrs: Vec<u64>,
	entry_vals: Vec<u8>,
	default_val: u8,
	connections: Vec<i64>,
	num_neurons: usize,
	n_bits_per_neuron: usize,
	total_input_bits: usize,
	input_bits: Vec<bool>,
	target_bits: Vec<bool>,
	n_immutable_bits: usize,
	topk_per_neuron: usize,
) -> PyResult<Option<Vec<bool>>>
{
	let mut per_neuron: Vec<Vec<(u64, u8)>> = vec![Vec::new(); num_neurons];
	for i in 0..entry_neurons.len()
	{
		per_neuron[entry_neurons[i]].push((entry_addrs[i], entry_vals[i]));
	}
	let entries_fn = |n: usize| per_neuron[n].clone();
	Ok(solve_partial_connectivity_qsr_reachable(
		entries_fn,
		default_val,
		&connections,
		num_neurons,
		n_bits_per_neuron,
		total_input_bits,
		&input_bits,
		&target_bits,
		n_immutable_bits,
		topk_per_neuron,
		ram_core::neuron_memory::QUAD_WEIGHTED,
	))
}

#[cfg(test)]
mod tests
{
	#[test]
	fn nudge_up_chain()
	{
		use ram_core::cell_write::quad_step;
		// FALSE → WEAK_FALSE → WEAK_TRUE → TRUE → TRUE
		assert_eq!([0u8, 1, 2, 3].map(|c| quad_step(c, true)), [1, 2, 3, 3]);
	}

	#[test]
	fn nudge_down_chain()
	{
		use ram_core::cell_write::quad_step;
		// TRUE → WEAK_TRUE → WEAK_FALSE → FALSE → FALSE
		assert_eq!([3u8, 2, 1, 0].map(|c| quad_step(c, false)), [2, 1, 0, 0]);
	}
}
