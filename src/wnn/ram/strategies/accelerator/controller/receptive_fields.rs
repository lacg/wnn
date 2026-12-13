//! Axis receptive fields (CTRL-45, docs/ctrl45_axis_receptive_fields_design.md).
//!
//! A CONSTRAINT on the output layer's connectivity map, not a new neuron type: an
//! output neuron of bank b (CTBR [T, p, q, r] — one control axis per bank) may hold
//! at most `max_cross` connections to input features OUTSIDE its bank's axis family.
//! It is ONE idempotent re-projection applied after every genome operator that can
//! create or move an output connection (init, mutate, both crossovers, genesis) —
//! the `rebalance_features` pattern — so no operator has to know about families.
//!
//! Host-side GA operator: the runtime (CPU step, Metal kernels, trainers, MCU
//! exporter) only ever sees connection INDICES, so there is no GPU twin to keep in
//! parity. Families are bitmasks (a feature may serve several axes); the masks come
//! from Python's feature_layout.py, the single name/family table.
//!
//! EXCLUDED FEATURES (CTRL-48, ABI 45, `--drop-features` / `--drop-constant-features`):
//! a feature whose mask is 0 belongs to no family and is never allowed, not even as
//! a cross connection — every connection on it is redrawn (in-family first, then any
//! allowed bit). With receptive fields off the host passes one all-axes bank and a
//! cross budget = width, so the projection only clears excluded features. The frame
//! layout (and therefore every kernel, the thresholds and the MCU export) is
//! unchanged: an excluded feature is still encoded, no neuron reads it.
//!
//! TWIN SHARE (CTRL-150, ABI 96, `--rf-twin-share`): the CTRL-132 outer-twin rows are
//! open to only the first ceil(F_b x levels) neurons (by rank) of bank b; for the other
//! neurons a twin row is an EXCLUDED feature (mask 0 for that neuron only: never in
//! family, never as a cross connection), so their address bits fall on the base rows.
//! A permission, not a quota: a twin-open neuron is never forced onto a twin. Off (no
//! twin rows or no shares given, or every F_b = 1) takes the exact pre-ABI-96 path, draw
//! for draw.
//!
//! Draw coordinates (index, sub) = (0x4000 + neuron, t) — disjoint from every other
//! operator in arch_ops.rs (0x10, 0x2000+j, 0x30, 0xF0, per-position j).

use ram_core::counter_rng;

/// The fixed geometry one projection works over.
#[derive(Clone, Copy)]
pub struct RfLayout<'a>
{
	pub space: usize,            // output input space (frames x frame_bits)
	pub frame_bits: usize,       // one frame = num_features x bpf
	pub bpf: usize,              // thermometer bits per feature
	pub levels: usize,           // output neurons per bank: bank = n / levels
	pub bank_family: &'a [u8],   // per bank
	pub feature_family: &'a [u8], // per feature (len = frame_bits / bpf)
	pub max_cross: usize,        // out-of-family connections allowed per neuron
	pub twin: TwinShare<'a>,     // CTRL-150 (ABI 96): TwinShare::OFF = the pre-ABI-96 projection
}

/// CTRL-150 (ABI 96): which rows are outer twins and, per bank, the share F_b of its neurons that may wire them.
#[derive(Clone, Copy)]
pub struct TwinShare<'a>
{
	pub feature: &'a [bool], // per feature: true = an outer-twin row; empty = off
	pub share: &'a [f64],    // per bank: F_b in [0, 1], 1 = every neuron; empty = off
}

impl TwinShare<'_>
{
	pub const OFF: TwinShare<'static> = TwinShare { feature: &[], share: &[] };

	fn active(&self) -> bool
	{
		self.share.iter().any(|&f| f < 1.0) && self.feature.iter().any(|&t| t)
	}
}

/// Twin-open neurons per bank: ceil(F x levels) (the epsilon keeps 0.5 x 64 at 32), clamped to [0, levels].
pub fn twin_open_neurons(share: f64, levels: usize) -> usize
{
	((share * levels as f64 - 1e-9).ceil().max(0.0) as usize).min(levels)
}

/// The counter-RNG coordinates of one call.
#[derive(Clone, Copy)]
pub struct RfDraw
{
	pub seed: u64,
	pub generation: u64,
	pub genome: u64,
	pub layer: u64,
}

const RF_INDEX: u64 = 0x4000;
const RF_POOL_SUB: u64 = 0x10_0000;
const RF_ANY_SUB: u64 = 0x20_0000;

impl RfLayout<'_>
{
	fn validate(&self, n_neurons: usize) -> Result<(), String>
	{
		if self.levels == 0 || self.bpf == 0 || self.frame_bits == 0 || self.frame_bits % self.bpf != 0
		{
			return Err(format!(
				"receptive fields: bad geometry levels={} bpf={} frame_bits={}",
				self.levels, self.bpf, self.frame_bits
			));
		}
		if self.feature_family.len() != self.frame_bits / self.bpf
		{
			return Err(format!(
				"receptive fields: {} feature masks for {} features",
				self.feature_family.len(),
				self.frame_bits / self.bpf
			));
		}
		if !self.twin.feature.is_empty() && self.twin.feature.len() != self.feature_family.len()
		{
			return Err(format!(
				"twin share: {} twin flags for {} features",
				self.twin.feature.len(),
				self.feature_family.len()
			));
		}
		if !self.twin.share.is_empty() && self.twin.share.len() != self.bank_family.len()
		{
			return Err(format!(
				"twin share: {} bank shares for {} banks",
				self.twin.share.len(),
				self.bank_family.len()
			));
		}
		if let Some(f) = self.twin.share.iter().find(|f| !(0.0..=1.0).contains(*f))
		{
			return Err(format!("twin share: F = {f} is not in [0, 1]"));
		}
		if n_neurons.div_ceil(self.levels) > self.bank_family.len()
		{
			return Err(format!(
				"receptive fields: {n_neurons} neurons at {} per bank need more than {} bank masks",
				self.levels,
				self.bank_family.len()
			));
		}
		Ok(())
	}

	#[inline]
	fn mask_of(&self, bit: i64) -> u8
	{
		self.feature_family[(bit as usize % self.frame_bits) / self.bpf]
	}

	#[inline]
	fn in_family(&self, bit: i64, family: u8) -> bool
	{
		self.mask_of(bit) & family != 0
	}
}

/// Re-project every output neuron onto its bank's family + cross budget, in place.
/// Returns the indices of the neurons whose map changed (their cells must go).
///
/// Per neuron: if it holds more than `max_cross` out-of-family connections, keep a
/// counter-RNG-chosen `max_cross` of them and redraw the rest uniformly from the
/// family's unused bits, in the same slots. Valid neurons are untouched and draw
/// nothing (idempotent). When the family pool is too small for the excess (only
/// after a large BITS grow), the remaining excess stays out-of-family — a
/// deterministic, documented fallback, as in arch_ops::sample_min_per_cluster.
pub fn project_receptive_fields(
	sampled: &mut [i64],
	offsets: &[usize],
	layout: &RfLayout,
	draw: RfDraw,
) -> Result<Vec<u32>, String>
{
	let n_neurons = offsets.len().saturating_sub(1);
	layout.validate(n_neurons)?;
	let closed_family = twin_closed_family(layout);
	let closed = closed_family.as_deref().map(|f| RfLayout { feature_family: f, twin: TwinShare::OFF, ..*layout });
	let mut changed = Vec::new();
	for n in 0..n_neurons
	{
		let family = layout.bank_family[n / layout.levels];
		let view = match &closed
		{
			Some(c) if n % layout.levels >= twin_open_neurons(layout.twin.share[n / layout.levels], layout.levels) => c,
			_ => layout,
		};
		if project_neuron(&mut sampled[offsets[n]..offsets[n + 1]], n, family, view, draw)?
		{
			changed.push(n as u32);
		}
	}
	Ok(changed)
}

/// CTRL-150: the feature masks a twin-CLOSED neuron sees (every twin row at 0 = excluded), or None when the
/// twin share is off — then every neuron takes `layout` itself, the pre-ABI-96 path.
fn twin_closed_family(layout: &RfLayout) -> Option<Vec<u8>>
{
	if !layout.twin.active()
	{
		return None;
	}
	Some(layout.feature_family.iter().zip(layout.twin.feature).map(|(&m, &t)| if t { 0 } else { m }).collect())
}

/// One neuron. Returns true when any connection was replaced. Excluded slots are
/// redrawn first (so they win the family pool); with no excluded feature this is the
/// ABI-44 projection draw for draw.
fn project_neuron(suffix: &mut [i64], n: usize, family: u8, layout: &RfLayout, draw: RfDraw) -> Result<bool, String>
{
	let excluded: Vec<usize> = (0..suffix.len()).filter(|&j| layout.mask_of(suffix[j]) == 0).collect();
	let mut cross: Vec<usize> = (0..suffix.len())
		.filter(|&j| layout.mask_of(suffix[j]) != 0 && !layout.in_family(suffix[j], family))
		.collect();
	if excluded.is_empty() && cross.len() <= layout.max_cross
	{
		return Ok(false);
	}
	let index = RF_INDEX + n as u64;
	let keep = layout.max_cross.min(cross.len());
	shuffle_prefix(&mut cross, keep, index, 0, draw);
	let mut redraw = excluded.clone();
	redraw.extend_from_slice(&cross[keep..]);
	let fresh = draw_family_bits(suffix, family, redraw.len(), layout, index, draw);
	for (&slot, &bit) in redraw.iter().zip(fresh.iter())
	{
		suffix[slot] = bit;
	}
	if fresh.len() < excluded.len()
	{
		fill_excluded_anywhere(suffix, &excluded[fresh.len()..], layout, index, draw)?;
	}
	Ok(!fresh.is_empty() || !excluded.is_empty())
}

/// Family pool exhausted: the remaining excluded slots take any allowed (mask != 0)
/// bit the neuron does not hold. Refuses when even that cannot clear them.
fn fill_excluded_anywhere(suffix: &mut [i64], slots: &[usize], layout: &RfLayout, index: u64, draw: RfDraw)
	-> Result<(), String>
{
	let fresh = draw_family_bits(suffix, 0xFF, slots.len(), layout, index, RfDraw { layer: draw.layer ^ RF_ANY_SUB, ..draw });
	if fresh.len() < slots.len()
	{
		return Err(format!(
			"excluded features: a {}-bit neuron cannot be wired without them ({} allowed bits left)",
			suffix.len(),
			fresh.len()
		));
	}
	for (&slot, &bit) in slots.iter().zip(fresh.iter())
	{
		suffix[slot] = bit;
	}
	Ok(())
}

/// Partial Fisher-Yates: after it, v[..k] is a uniform k-subset of v. Draw t uses
/// sub = sub0 + t.
fn shuffle_prefix<T>(v: &mut [T], k: usize, index: u64, sub0: u64, draw: RfDraw)
{
	for t in 0..k.min(v.len())
	{
		let pick = t
			+ counter_rng::below(
				(v.len() - t) as u64,
				draw.seed,
				draw.generation,
				draw.genome,
				draw.layer,
				index,
				sub0 + t as u64,
			) as usize;
		v.swap(t, pick);
	}
}

/// Up to `k` distinct in-family bits the suffix does not already hold, uniform
/// without replacement (fewer if the pool is smaller).
fn draw_family_bits(suffix: &[i64], family: u8, k: usize, layout: &RfLayout, index: u64, draw: RfDraw)
	-> Vec<i64>
{
	let held: std::collections::HashSet<i64> = suffix.iter().copied().collect();
	let mut pool: Vec<i64> = (0..layout.space as i64)
		.filter(|&b| layout.in_family(b, family) && !held.contains(&b))
		.collect();
	let k = k.min(pool.len());
	shuffle_prefix(&mut pool, k, index, RF_POOL_SUB, draw);
	pool.truncate(k);
	pool
}

#[cfg(test)]
mod tests
{
	use super::*;

	// 6 features x 4 bits, one frame; feature families R R P P Y T (bitmask).
	const BPF: usize = 4;
	const FRAME: usize = 24;
	const FEAT: [u8; 6] = [1, 1, 2, 2, 4, 8];
	const BANKS: [u8; 4] = [8, 1, 2, 4]; // T, roll, pitch, yaw

	fn layout(max_cross: usize) -> RfLayout<'static>
	{
		RfLayout {
			space: FRAME,
			frame_bits: FRAME,
			bpf: BPF,
			levels: 2,
			bank_family: &BANKS,
			feature_family: &FEAT,
			max_cross,
			twin: TwinShare::OFF,
		}
	}

	const DRAW: RfDraw = RfDraw { seed: 9, generation: 0, genome: 0, layer: 0 };

	/// 8 neurons (2 per bank), width 6, every neuron spread over all features.
	fn genome() -> (Vec<i64>, Vec<usize>)
	{
		let flat: Vec<i64> = (0..8).flat_map(|n| (0..6).map(move |f| (f * BPF + (n % BPF)) as i64)).collect();
		(flat, (0..=8).map(|n| n * 6).collect())
	}

	fn out_of_family(flat: &[i64], off: &[usize], l: &RfLayout) -> Vec<usize>
	{
		(0..off.len() - 1)
			.map(|n| {
				let fam = l.bank_family[n / l.levels];
				flat[off[n]..off[n + 1]].iter().filter(|&&b| !l.in_family(b, fam)).count()
			})
			.collect()
	}

	#[test]
	fn invariant_holds_and_maps_stay_distinct()
	{
		let (mut flat, off) = genome();
		let l = layout(1);
		let changed = project_receptive_fields(&mut flat, &off, &l, DRAW).unwrap();
		assert_eq!(changed.len(), 8, "every spread neuron exceeds a budget of 1");
		// Roll/pitch own 2 features (8 bits): 1 cross + 5 in-family fits. T and yaw own
		// ONE feature (4 bits, 1 already held): only 3 fresh in-family bits exist for 4
		// excess slots, so the documented fallback leaves one extra out-of-family.
		assert_eq!(out_of_family(&flat, &off, &l), vec![2, 2, 1, 1, 1, 1, 2, 2]);
		for n in 0..8
		{
			let s: std::collections::HashSet<i64> = flat[off[n]..off[n + 1]].iter().copied().collect();
			assert_eq!(s.len(), 6, "neuron {n} lost distinctness");
			assert!(s.iter().all(|&b| (0..FRAME as i64).contains(&b)));
		}
	}

	#[test]
	fn idempotent_and_deterministic()
	{
		let (mut a, off) = genome();
		let (mut b, _) = genome();
		let l = layout(2);
		project_receptive_fields(&mut a, &off, &l, DRAW).unwrap();
		project_receptive_fields(&mut b, &off, &l, DRAW).unwrap();
		assert_eq!(a, b, "same coordinates must give the same projection");
		let again = a.clone();
		let changed = project_receptive_fields(&mut a, &off, &l, RfDraw { seed: 77, ..DRAW }).unwrap();
		assert!(changed.is_empty() && a == again, "a valid genome must be a fixed point");
	}

	#[test]
	fn budget_zero_is_pure_family_and_full_budget_is_a_no_op()
	{
		let (mut flat, off) = genome();
		let mut l = layout(0);
		l.feature_family = &[1, 1, 2, 2, 4, 4]; // every family owns 8 bits: room for all 6
		l.bank_family = &[1, 1, 2, 4];
		project_receptive_fields(&mut flat, &off, &l, DRAW).unwrap();
		assert_eq!(out_of_family(&flat, &off, &l), vec![0; 8], "budget 0 must leave only in-family bits");
		let (mut g, _) = genome();
		let before = g.clone();
		assert!(project_receptive_fields(&mut g, &off, &layout(6), DRAW).unwrap().is_empty());
		assert_eq!(g, before, "budget = width must not touch anything");
	}

	#[test]
	fn excluded_features_are_cleared_even_with_a_full_budget()
	{
		// RF off shape: one all-axes bank, budget = width; feature 5 (T) excluded.
		let (mut flat, off) = genome();
		let feat = [1u8, 1, 2, 2, 4, 0];
		let l = RfLayout { levels: 8, bank_family: &[0xFF], feature_family: &feat, ..layout(6) };
		let changed = project_receptive_fields(&mut flat, &off, &l, DRAW).unwrap();
		assert_eq!(changed.len(), 8, "every neuron held a bit of the excluded feature");
		assert!(flat.iter().all(|&b| (b as usize) / BPF != 5), "an excluded bit survived");
		for n in 0..8
		{
			let s: std::collections::HashSet<i64> = flat[off[n]..off[n + 1]].iter().copied().collect();
			assert_eq!(s.len(), 6, "neuron {n} lost distinctness");
		}
		let again = flat.clone();
		assert!(project_receptive_fields(&mut flat, &off, &l, DRAW).unwrap().is_empty() && flat == again);
		// With receptive fields on: excluded never survives as a cross connection.
		let (mut flat, off) = genome();
		let feat = [1u8, 1, 2, 2, 0, 8];
		let l = RfLayout { feature_family: &feat, ..layout(6) };
		project_receptive_fields(&mut flat, &off, &l, DRAW).unwrap();
		assert!(flat.iter().all(|&b| (b as usize) / BPF != 4), "excluded kept as cross");
		// No allowed bit left for a full-width neuron -> refused, never silently kept.
		let (mut flat, off) = genome();
		let feat = [0u8, 0, 0, 0, 0, 8];
		let l = RfLayout { levels: 8, bank_family: &[0xFF], feature_family: &feat, ..layout(6) };
		assert!(project_receptive_fields(&mut flat, &off, &l, DRAW).is_err());
	}

	// CTRL-150 (ABI 96) twin share. 8 features x 4 bits, banks R / P (4 neurons each), width 6:
	// roll family = features 0, 1 (base) + 6 (twin); pitch = 2, 3 (base) + 7 (twin); 4, 5 belong to neither.
	const TW_FEAT: [u8; 8] = [1, 1, 2, 2, 4, 8, 1, 2];
	const TW_IS_TWIN: [bool; 8] = [false, false, false, false, false, false, true, true];

	fn twin_layout(share: &'static [f64], twins: &'static [bool]) -> RfLayout<'static>
	{
		RfLayout {
			space: 32,
			frame_bits: 32,
			bpf: BPF,
			levels: 4,
			bank_family: &[1, 2],
			feature_family: &TW_FEAT,
			max_cross: 2,
			twin: TwinShare { feature: twins, share },
		}
	}

	/// 8 neurons, width 6, each spread over features 0..5 plus BOTH twin rows (so every neuron starts on a twin).
	fn twin_genome() -> (Vec<i64>, Vec<usize>)
	{
		let flat: Vec<i64> = (0..8)
			.flat_map(|n| [0usize, 2, 4, 5, 6, 7].map(move |f| (f * BPF + (n % BPF)) as i64))
			.collect();
		(flat, (0..=8).map(|n| n * 6).collect())
	}

	fn twin_bits(flat: &[i64], off: &[usize], n: usize) -> usize
	{
		flat[off[n]..off[n + 1]].iter().filter(|&&b| TW_IS_TWIN[(b as usize) / BPF]).count()
	}

	#[test]
	fn twin_share_off_is_the_old_projection_draw_for_draw()
	{
		let (base, off) = twin_genome();
		let mut legacy = base.clone();
		let lc = project_receptive_fields(&mut legacy, &off, &twin_layout(&[], &[]), DRAW).unwrap();
		let offs: [(&'static [f64], &'static [bool]); 4] =
			[(&[1.0, 1.0], &TW_IS_TWIN), (&[], &TW_IS_TWIN), (&[0.0, 0.0], &[false; 8]), (&[0.5, 0.5], &[])];
		for (share, twins) in offs
		{
			let mut v = base.clone();
			let c = project_receptive_fields(&mut v, &off, &twin_layout(share, twins), DRAW).unwrap();
			assert_eq!((v, c), (legacy.clone(), lc.clone()), "off ({share:?}) must equal the pre-ABI-96 projection");
		}
	}

	#[test]
	fn twin_share_closes_the_twins_to_the_late_ranks_only()
	{
		let (base, off) = twin_genome();
		let mut legacy = base.clone();
		project_receptive_fields(&mut legacy, &off, &twin_layout(&[], &[]), DRAW).unwrap();
		let mut v = base.clone();
		let l = twin_layout(&[0.5, 0.5], &TW_IS_TWIN);
		project_receptive_fields(&mut v, &off, &l, DRAW).unwrap();
		for n in 0..8
		{
			let (rank, s) = (n % 4, &v[off[n]..off[n + 1]]);
			if rank < 2
			{
				assert_eq!(s, &legacy[off[n]..off[n + 1]], "twin-open neuron {n} must project as with the share off");
			}
			else
			{
				assert_eq!(twin_bits(&v, &off, n), 0, "twin-closed neuron {n} kept a twin bit");
				let fam = l.bank_family[n / l.levels];
				let cross = s.iter().filter(|&&b| TW_FEAT[(b as usize) / BPF] & fam == 0).count();
				assert!(cross <= l.max_cross, "neuron {n}: cross budget broken ({cross})");
			}
			let u: std::collections::HashSet<i64> = s.iter().copied().collect();
			assert_eq!(u.len(), 6, "neuron {n} lost distinctness");
		}
		assert!((0..8).filter(|n| n % 4 < 2).any(|n| twin_bits(&v, &off, n) > 0), "the open ranks keep their twins");
		let again = v.clone();
		let c = project_receptive_fields(&mut v, &off, &l, RfDraw { seed: 5, ..DRAW }).unwrap();
		assert!(c.is_empty() && v == again, "a valid twin-share genome must be a fixed point");
		let mut w = base.clone();
		project_receptive_fields(&mut w, &off, &l, DRAW).unwrap();
		assert_eq!(w, again, "same coordinates must give the same projection");
	}

	#[test]
	fn twin_share_zero_closes_every_neuron_and_counts_round_up()
	{
		let (mut v, off) = twin_genome();
		project_receptive_fields(&mut v, &off, &twin_layout(&[0.0, 0.0], &TW_IS_TWIN), DRAW).unwrap();
		assert!((0..8).all(|n| twin_bits(&v, &off, n) == 0));
		assert_eq!(twin_open_neurons(0.5, 64), 32);
		assert_eq!(twin_open_neurons(0.5, 4), 2);
		assert_eq!(twin_open_neurons(0.3, 64), 20); // ceil(19.2)
		assert_eq!(twin_open_neurons(0.25, 64), 16);
		assert_eq!(twin_open_neurons(1.0, 64), 64);
		assert_eq!(twin_open_neurons(0.0, 64), 0);
		assert_eq!(twin_open_neurons(0.5, 1), 1);
	}

	#[test]
	fn twin_share_is_per_bank()
	{
		// Bank R closed entirely, bank P untouched: P must project exactly as with the share off.
		let (base, off) = twin_genome();
		let mut legacy = base.clone();
		project_receptive_fields(&mut legacy, &off, &twin_layout(&[], &[]), DRAW).unwrap();
		let mut v = base.clone();
		project_receptive_fields(&mut v, &off, &twin_layout(&[0.0, 1.0], &TW_IS_TWIN), DRAW).unwrap();
		assert!((0..4).all(|n| twin_bits(&v, &off, n) == 0), "bank R (F=0) kept a twin bit");
		assert_eq!(&v[off[4]..], &legacy[off[4]..], "bank P (F=1) must be the off projection");
	}

	#[test]
	fn twin_share_refuses_bad_input()
	{
		let (mut v, off) = twin_genome();
		assert!(project_receptive_fields(&mut v, &off, &twin_layout(&[0.5, 0.5], &[true, false]), DRAW).is_err());
		assert!(project_receptive_fields(&mut v, &off, &twin_layout(&[0.5], &TW_IS_TWIN), DRAW).is_err());
		assert!(project_receptive_fields(&mut v, &off, &twin_layout(&[1.5, 0.5], &TW_IS_TWIN), DRAW).is_err());
		assert!(project_receptive_fields(&mut v, &off, &twin_layout(&[0.5, -0.1], &TW_IS_TWIN), DRAW).is_err());
	}

	#[test]
	fn refuses_bad_geometry()
	{
		let (mut flat, off) = genome();
		let mut l = layout(1);
		l.feature_family = &[1, 2];
		assert!(project_receptive_fields(&mut flat, &off, &l, DRAW).is_err());
		let mut l = layout(1);
		l.levels = 1; // 8 banks needed, 4 masks
		assert!(project_receptive_fields(&mut flat, &off, &l, DRAW).is_err());
	}
}
