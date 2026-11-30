//! The neuron vote cache is BIT-IDENTICAL to the uncached K-fold fitness.
//!
//! Every case scores the same genome batch three ways on the same data —
//! cache off, cache on cold, cache on warm — plus a re-ordered / re-composed
//! batch against a warm cache, on every fold, and compares the `to_bits()` of
//! (ce, acc, f1, fpr, threshold) per genome. Fixtures share neurons ACROSS
//! genomes and repeat neurons INSIDE a genome (ordinals), mix bit widths
//! across genomes (direct-addressed 13 b regions, hashed 16-20 b, > 64 b
//! addresses), and cover both scoring tails: equal cluster sizes (the single-
//! group CE kernel) and unequal ones (forward-to-buffer + CE reduce).
//! Genomes of 120+ neurons take the batched GPU dispatch when uncached while
//! their few uncached neurons train as one small synthetic genome — so the
//! comparison also crosses training routes.

use crate::ids_cache::{
	evaluate_genomes_ids_kfold_hybrid, evaluate_genomes_ids_kfold_mean_hybrid, try_evaluate_genomes_ids_kfold_hybrid,
	try_evaluate_genomes_ids_kfold_mean_hybrid, IDSCache,
};
use ram_core::neuron_memory::{BINARY, PLN, QSR, QUAD_WEIGHTED, TERNARY};
use ram_core::packed_bits::PackedBits;
use ram_core::vote_share::VoteShare;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const TIB: usize = 96;
const PARTS: usize = 5;
const SEED: u64 = 20431;
/// Connections draw from the first inputs, where the label signal lives.
const SIGNAL_INPUTS: usize = 40;
/// Neurons wider than 32 bits draw from this few inputs (with repeats), so
/// their > 64-bit addresses recur on held-out rows and they really vote.
const WIDE_INPUTS: usize = 12;
/// 4/5 of the rows x rate 0.25 x 2 >= 2^13: 13-bit neurons are direct-addressed.
const TRAIN_ROWS: usize = 11_000;
const CAP: usize = 1 << 30;

type Row = (f64, f64, f64, f64, f64, u32);

/// One flat genome batch.
#[derive(Clone)]
struct Batch
{
	bits: Vec<usize>,
	npc: Vec<usize>,
	conns: Vec<i64>,
	genomes: usize,
}

/// One genome's shape: bit width + neurons per cluster.
#[derive(Clone)]
struct Shape
{
	bits: usize,
	npc: Vec<usize>,
}

fn shape(bits: usize, npc: &[usize]) -> Shape
{
	Shape { bits, npc: npc.to_vec() }
}

fn split(n: usize, classes: usize, rng: &mut SmallRng) -> (PackedBits, Vec<i64>)
{
	let mut bools = Vec::with_capacity(n * TIB);
	let mut labels = Vec::with_capacity(n);
	for _ in 0..n
	{
		let row: Vec<bool> = (0..TIB).map(|_| rng.gen_bool(0.5)).collect();
		let signal = (row[0] && row[7]) as usize + (row[13] && row[29] && !row[31]) as usize + row[3] as usize;
		labels.push(if rng.gen_bool(0.85) { (signal % classes) as i64 } else { rng.gen_range(0..classes) as i64 });
		bools.extend(row);
	}
	(PackedBits::from_bool_slice(&bools, TIB), labels)
}

/// The IDS cache of one case; `neuron_cache` = Some(byte cap) turns it on.
fn ids_cache(classes: usize, theta: f64, balance: bool, neuron_cache: Option<usize>) -> IDSCache
{
	let mut rng = SmallRng::seed_from_u64(0xCAC4E ^ classes as u64);
	let (train, eval) = (split(TRAIN_ROWS, classes, &mut rng), split(400, classes, &mut rng));
	let mut cache = IDSCache::new(
		train.0, train.1, eval.0, eval.1, None, None, classes, TIB, PARTS, classes - 1, SEED, balance, false, false,
		1.0,
	);
	cache.memory_mode = BINARY;
	cache.write_vote = Some(VoteShare::from_theta(theta).expect("theta"));
	cache.fitness_weights = Some((0.1, 0.35, 0.35, 0.2));
	cache.set_neuron_cache(neuron_cache).expect("in scope");
	cache
}

/// Genomes drawn from per-(cluster, width) neuron POOLS smaller than the
/// clusters they fill: a neuron repeats inside a genome and across genomes.
fn population(shapes: &[Shape], seed: u64) -> Batch
{
	let mut rng = SmallRng::seed_from_u64(seed);
	let mut pools: std::collections::HashMap<(usize, usize), Vec<Vec<i64>>> = std::collections::HashMap::new();
	let mut batch = Batch { bits: Vec::new(), npc: Vec::new(), conns: Vec::new(), genomes: shapes.len() };
	for s in shapes
	{
		for (c, &n) in s.npc.iter().enumerate()
		{
			let inputs = if s.bits > 32 { WIDE_INPUTS } else { SIGNAL_INPUTS };
			let pool = pools.entry((c, s.bits)).or_insert_with(|| {
				(0..(n * 2 / 3).max(2)).map(|_| (0..s.bits).map(|_| rng.gen_range(0..inputs) as i64).collect()).collect()
			});
			for _ in 0..n
			{
				batch.conns.extend(&pool[rng.gen_range(0..pool.len())]);
				batch.bits.push(s.bits);
			}
		}
		batch.npc.extend(&s.npc);
	}
	batch
}

impl Batch
{
	/// The genomes `order` (indices into this batch), as a new batch.
	fn pick(&self, order: &[usize]) -> Batch
	{
		let k = self.npc.len() / self.genomes;
		let genomes = ram_core::super_genome::FlatGenome::split_batch(&self.bits, &self.npc, &self.conns, self.genomes, k);
		let mut out = Batch { bits: Vec::new(), npc: Vec::new(), conns: Vec::new(), genomes: order.len() };
		for &g in order
		{
			out.bits.extend(genomes[g].bits);
			out.npc.extend(genomes[g].neurons_per_cluster);
			out.conns.extend(genomes[g].connections);
		}
		out
	}

	/// (neurons, distinct per genome summed, distinct over the batch): the
	/// fixture's evidence of repeats inside a genome and sharing across genomes.
	fn sharing(&self) -> (usize, usize, usize)
	{
		use ram_core::neuron_key::NeuronKey;
		let k = self.npc.len() / self.genomes;
		let genomes = ram_core::super_genome::FlatGenome::split_batch(&self.bits, &self.npc, &self.conns, self.genomes, k);
		let keys: Vec<Vec<NeuronKey>> =
			genomes.iter().map(|g| NeuronKey::genome_keys(g.bits, g.neurons_per_cluster, g.connections).collect()).collect();
		let distinct = |v: &mut dyn Iterator<Item = &NeuronKey>| v.collect::<std::collections::HashSet<_>>().len();
		let per_genome: usize = keys.iter().map(|g| distinct(&mut g.iter())).sum();
		(self.bits.len(), per_genome, distinct(&mut keys.iter().flatten()))
	}
}

fn fold(cache: &IDSCache, b: &Batch, held_out: usize, rate: f32) -> Vec<Row>
{
	evaluate_genomes_ids_kfold_hybrid(cache, &b.bits, &b.npc, &b.conns, b.genomes, held_out, 0.0, rate, 0)
}

fn mean(cache: &IDSCache, b: &Batch, rate: f32) -> Vec<Row>
{
	let folds: Vec<usize> = (0..PARTS).collect();
	evaluate_genomes_ids_kfold_mean_hybrid(cache, &b.bits, &b.npc, &b.conns, b.genomes, &folds, 0.0, rate, 0)
}

/// Everything of a result row except the wall-clock ms.
fn bits_of(rows: &[Row]) -> Vec<[u64; 5]>
{
	rows.iter().map(|r| [r.0.to_bits(), r.1.to_bits(), r.2.to_bits(), r.3.to_bits(), r.4.to_bits()]).collect()
}

fn metal() -> bool
{
	let ok = crate::marker_train::batched_path::trainer_available();
	if !ok
	{
		eprintln!("[neuron_cache] no Metal device — skipping");
	}
	ok
}

/// Off == cold == warm == re-composed warm, on every fold and for the mean.
fn assert_parity(name: &str, classes: usize, theta: f64, balance: bool, shapes: &[Shape], cap: usize)
{
	let (off, on) = (ids_cache(classes, theta, balance, None), ids_cache(classes, theta, balance, Some(cap)));
	let batch = population(shapes, SEED ^ shapes.len() as u64);
	let (neurons, per_genome, overall) = batch.sharing();
	assert!(per_genome < neurons, "{name}: the fixture must repeat neurons inside a genome");
	assert!(overall < per_genome, "{name}: the fixture must share neurons across genomes");
	// A different composition and order: reversed, one genome dropped, one twice.
	let mut order: Vec<usize> = (0..batch.genomes).rev().collect();
	order.remove(1);
	order.push(0);
	let recomposed = batch.pick(&order);
	for held_out in 0..PARTS
	{
		let reference = bits_of(&fold(&off, &batch, held_out, 0.25));
		let distinct: std::collections::HashSet<&[u64; 5]> = reference.iter().collect();
		assert_eq!(distinct.len(), reference.len(), "{name}: every genome must score differently (none degenerate)");
		assert_eq!(bits_of(&fold(&on, &batch, held_out, 0.25)), reference, "{name} fold {held_out}: cold");
		let before = on.neuron_cache_stats().expect("on");
		assert_eq!(bits_of(&fold(&on, &batch, held_out, 0.25)), reference, "{name} fold {held_out}: warm");
		let after = on.neuron_cache_stats().expect("on");
		if cap == CAP
		{
			assert_eq!((after.misses, after.genomes_trained), (before.misses, before.genomes_trained), "{name}: a warm call trains nothing");
		}
		let expected = bits_of(&fold(&off, &recomposed, held_out, 0.25));
		assert_eq!(bits_of(&fold(&on, &recomposed, held_out, 0.25)), expected, "{name} fold {held_out}: re-composed");
	}
	assert_eq!(bits_of(&mean(&on, &batch, 0.25)), bits_of(&mean(&off, &batch, 0.25)), "{name}: 5-fold mean");
	eprintln!("[neuron_cache] {name}: {:?}", on.neuron_cache_stats().expect("on"));
}

/// Equal cluster sizes: one sparse group, the CE kernel tail.
fn equal_shapes() -> Vec<Shape>
{
	vec![shape(16, &[9, 9]), shape(16, &[9, 9]), shape(80, &[12, 12]), shape(13, &[7, 7]), shape(20, &[120, 120]), shape(20, &[120, 120])]
}

/// Unequal cluster sizes: one group per cluster, forward-to-buffer + CE reduce.
fn unequal_shapes() -> Vec<Shape>
{
	vec![shape(16, &[9, 5]), shape(16, &[4, 11]), shape(80, &[12, 7]), shape(13, &[6, 9]), shape(20, &[130, 110]), shape(20, &[130, 110])]
}

#[test]
fn parity_equal_cluster_sizes()
{
	if metal()
	{
		assert_parity("equal", 2, 0.02, false, &equal_shapes(), CAP);
	}
}

#[test]
fn parity_unequal_cluster_sizes()
{
	if metal()
	{
		assert_parity("unequal", 2, 0.02, false, &unequal_shapes(), CAP);
	}
}

/// Four same-shape 120-neuron genomes: uncached they train as ONE batched GPU
/// dispatch (or its CPU + GPU hybrid split); cached, their neurons train as
/// differently shaped synthetic genomes.
#[test]
fn parity_against_the_batched_dispatch()
{
	if metal()
	{
		assert_parity("batched equal", 2, 0.02, false, &vec![shape(20, &[60, 60]); 4], CAP);
		assert_parity("batched unequal", 2, 0.02, false, &vec![shape(18, &[70, 50]); 4], CAP);
	}
}

/// Three clusters (multiclass), class-balanced weights, the plain vote.
#[test]
fn parity_multiclass_balanced_majority()
{
	if !metal()
	{
		return;
	}
	let equal = vec![shape(16, &[8, 8, 8]), shape(18, &[10, 10, 10]), shape(18, &[10, 10, 10]), shape(70, &[6, 6, 6])];
	let unequal = vec![shape(16, &[8, 5, 11]), shape(18, &[10, 12, 7]), shape(18, &[9, 12, 7]), shape(70, &[6, 9, 6])];
	assert_parity("multi equal", 3, 0.5, true, &equal, CAP);
	assert_parity("multi unequal", 3, 0.1, true, &unequal, CAP);
}

/// A cap far below one call's working set: entries are evicted while the
/// call still scores them, and every later call retrains — same bits.
#[test]
fn parity_survives_eviction()
{
	if !metal()
	{
		return;
	}
	let cap = 6_000;
	assert_parity("evicting equal", 2, 0.02, false, &equal_shapes()[..4], cap);
	assert_parity("evicting unequal", 2, 0.02, false, &unequal_shapes()[..4], cap);
	let on = ids_cache(2, 0.02, false, Some(cap));
	let batch = population(&equal_shapes()[..4], SEED);
	fold(&on, &batch, 0, 0.25);
	let stats = on.neuron_cache_stats().expect("on");
	assert!(stats.evictions > 0 && stats.bytes as usize <= cap, "the cap must bite: {stats:?}");
}

/// Changing what a neuron trains under (vote share, sample rate, seed) on a
/// WARM cache returns the new configuration's results, never the old bits.
#[test]
fn a_changed_configuration_never_returns_stale_bits()
{
	if !metal()
	{
		return;
	}
	let batch = population(&equal_shapes()[..4], SEED);
	let mut on = ids_cache(2, 0.02, false, Some(CAP));
	let base = bits_of(&fold(&on, &batch, 1, 0.25));
	assert_eq!(base, bits_of(&fold(&ids_cache(2, 0.02, false, None), &batch, 1, 0.25)));

	on.write_vote = Some(VoteShare::from_theta(0.5).expect("theta"));
	let majority = bits_of(&fold(&ids_cache(2, 0.5, false, None), &batch, 1, 0.25));
	assert_ne!(majority, base, "the fixture must tell the vote shares apart");
	assert_eq!(bits_of(&fold(&on, &batch, 1, 0.25)), majority, "vote share");

	let half = bits_of(&fold(&ids_cache(2, 0.5, false, None), &batch, 1, 0.5));
	assert_ne!(half, majority, "the fixture must tell the rates apart");
	assert_eq!(bits_of(&fold(&on, &batch, 1, 0.5)), half, "sample rate");

	let off = ids_cache(2, 0.5, false, None);
	let reseeded = |c: &IDSCache| bits_of(&evaluate_genomes_ids_kfold_hybrid(c, &batch.bits, &batch.npc, &batch.conns, batch.genomes, 1, 0.0, 0.5, 77));
	assert_ne!(reseeded(&off), half, "the fixture must tell the seeds apart");
	assert_eq!(reseeded(&on), reseeded(&off), "rng seed");
	assert_eq!(on.neuron_cache_stats().expect("on").invalidations, 3);

	// Back to the first configuration: retrained, equal to the first answer.
	on.write_vote = Some(VoteShare::from_theta(0.02).expect("theta"));
	assert_eq!(bits_of(&fold(&on, &batch, 1, 0.25)), base, "restored");
}

/// A rotated fold partition is refused (and its bits could not be reused:
/// the fold seed is part of the cache context); generation 0 serves again.
#[test]
fn fold_rotation_is_refused_and_generation_zero_restores()
{
	if !metal()
	{
		return;
	}
	let batch = population(&equal_shapes()[..3], SEED);
	let mut on = ids_cache(2, 0.02, false, Some(CAP));
	let base = bits_of(&fold(&on, &batch, 0, 0.25));
	assert!(on.set_fold_generation(4));
	let refusal = on.neuron_cache_admits(&batch.bits, &batch.npc, &batch.conns, batch.genomes, 0.25).expect_err("rotated");
	assert!(refusal.contains("ids_fold_rotation"), "{refusal}");
	assert!(on.set_fold_generation(0));
	assert_eq!(bits_of(&fold(&on, &batch, 0, 0.25)), base);
}

fn refusal_of(cache: &IDSCache, b: &Batch, rate: f32) -> String
{
	cache.neuron_cache_admits(&b.bits, &b.npc, &b.conns, b.genomes, rate).expect_err("must be refused")
}

/// Turning the cache on outside the proven configuration is an error.
#[test]
fn out_of_scope_caches_are_refused()
{
	let build = |mode: u8, vote: Option<f64>, single: bool, coverage: bool| {
		let mut rng = SmallRng::seed_from_u64(5);
		let (train, eval) = (split(200, 2, &mut rng), split(50, 2, &mut rng));
		let mut cache = IDSCache::new(train.0, train.1, eval.0, eval.1, None, None, 2, TIB, PARTS, 1, SEED, false, single, false, 1.0);
		cache.memory_mode = mode;
		cache.write_vote = vote.map(|t| VoteShare::from_theta(t).expect("theta"));
		cache.coverage_aware = coverage;
		cache
	};
	let refused = |mut cache: IDSCache, what: &str| {
		let e = cache.set_neuron_cache(Some(CAP)).expect_err(what);
		assert!(e.starts_with("ids_neuron_cache: ") && e.contains(what), "{what}: {e}");
		assert!(!cache.neuron_cache_enabled(), "{what}: a refused cache stays off");
	};
	for mode in [TERNARY, QUAD_WEIGHTED, ram_core::neuron_memory::QUAD_BINARY, QSR, PLN]
	{
		refused(build(mode, None, false, false), "memory_mode");
	}
	refused(build(TERNARY, Some(0.5), false, false), "memory_mode");
	refused(build(PLN, Some(0.5), false, false), "memory_mode");
	refused(build(BINARY, None, false, false), "write rule");
	refused(build(BINARY, Some(0.02), true, false), "single-cluster");
	refused(build(BINARY, Some(0.02), false, true), "coverage-aware");
	let mut rotated = build(BINARY, Some(0.02), false, false);
	rotated.set_fold_generation(2);
	refused(rotated, "ids_fold_rotation");
	let mut ok = build(BINARY, Some(0.02), false, false);
	ok.set_neuron_cache(Some(CAP)).expect("the proven configuration is admitted");
	// A cache switched out of scope AFTER it was turned on refuses its calls.
	ok.coverage_aware = true;
	assert!(refusal_of(&ok, &population(&[shape(16, &[3, 3])], 1), 0.25).contains("coverage-aware"));
	ok.coverage_aware = false;
	ok.set_neuron_cache(None).expect("off");
	assert!(!ok.neuron_cache_enabled() && ok.neuron_cache_stats().is_none());
}

/// In-scope cache, out-of-scope call: each one is refused by name.
#[test]
fn out_of_scope_calls_are_refused()
{
	let on = {
		let mut rng = SmallRng::seed_from_u64(5);
		let (train, eval) = (split(200, 2, &mut rng), split(50, 2, &mut rng));
		let mut cache = IDSCache::new(train.0, train.1, eval.0, eval.1, None, None, 2, TIB, PARTS, 1, SEED, false, false, false, 1.0);
		cache.memory_mode = BINARY;
		cache.write_vote = Some(VoteShare::from_theta(0.02).expect("theta"));
		cache.set_neuron_cache(Some(CAP)).expect("in scope");
		cache
	};
	let good = population(&[shape(16, &[3, 3]), shape(20, &[4, 2])], 1);
	on.neuron_cache_admits(&good.bits, &good.npc, &good.conns, good.genomes, 0.25).expect("in scope");
	for rate in [1.0f32, 1.5, 0.0, -0.25, f32::NAN]
	{
		assert!(refusal_of(&on, &good, rate).contains("neuron_sample_rate"), "rate {rate}");
	}
	let mut mixed = good.clone();
	mixed.bits[1] = 18;
	mixed.conns.extend([1, 2]);
	assert!(refusal_of(&on, &mixed, 0.25).contains("mixes bit widths"));
	let dense = population(&[shape(16, &[3, 3]), shape(12, &[4, 2])], 1);
	assert!(refusal_of(&on, &dense, 0.25).contains("dense widths"));
	let random_wiring = Batch { conns: Vec::new(), ..good.clone() };
	assert!(refusal_of(&on, &random_wiring, 0.25).contains("no connections"));
	let mut hollow = population(&[shape(16, &[6, 1])], 1);
	hollow.npc = vec![7, 0];
	assert!(refusal_of(&on, &hollow, 0.25).contains("cluster without neurons"));
	// The cache off admits everything (it is never consulted).
	let off = ids_cache(2, 0.02, false, None);
	off.neuron_cache_admits(&mixed.bits, &mixed.npc, &mixed.conns, mixed.genomes, 1.0).expect("off");
}

/// An out-of-scope genome reaching the evaluation itself (bred inside a Rust
/// search, so no entry point vetted it) is an `Err` — not a panic, and not a
/// silent uncached score — on the single-fold and the K-fold-mean paths.
#[test]
fn an_out_of_scope_evaluation_is_an_error_not_a_panic()
{
	let on = ids_cache(2, 0.02, false, Some(CAP));
	let mut mixed = population(&[shape(16, &[3, 3])], 1);
	mixed.bits[1] = 18;
	mixed.conns.extend([1, 2]);
	let one = try_evaluate_genomes_ids_kfold_hybrid(&on, &mixed.bits, &mixed.npc, &mixed.conns, 1, 0, 0.0, 0.25, 0);
	assert_eq!(one.expect_err("refused"), "ids_neuron_cache: genome 0 mixes bit widths (one width per genome only)");
	let folds: Vec<usize> = (0..PARTS).collect();
	let mean = try_evaluate_genomes_ids_kfold_mean_hybrid(&on, &mixed.bits, &mixed.npc, &mixed.conns, 1, &folds, 0.0, 0.25, 0);
	assert!(mean.expect_err("refused").contains("mixes bit widths"));
	let dense = population(&[shape(10, &[3, 3])], 1);
	let refused = try_evaluate_genomes_ids_kfold_hybrid(&on, &dense.bits, &dense.npc, &dense.conns, 1, 0, 0.0, 0.25, 0);
	assert!(refused.expect_err("refused").contains("dense widths"));
	let bad_fold = try_evaluate_genomes_ids_kfold_hybrid(&on, &dense.bits, &dense.npc, &dense.conns, 1, PARTS, 0.0, 0.25, 0);
	assert!(bad_fold.expect_err("refused").contains("held-out fold"));
	assert_eq!(on.neuron_cache_stats().expect("on").calls, 0, "a refused call never touches the cache");
}

/// The Rust search's evaluation closure (pyapi search_offspring /
/// search_neighbors): a batch holding an out-of-scope bred genome scores as
/// refused rows, the refusal is carried out, and the search trains nothing more.
#[test]
fn a_refused_search_evaluation_is_carried_out_of_the_closure()
{
	if !metal()
	{
		return;
	}
	let on = ids_cache(2, 0.02, false, Some(CAP));
	let good = population(&[shape(16, &[3, 3])], 1);
	let mut mixed = good.clone();
	mixed.bits[1] = 18;
	mixed.conns.extend([1, 2]);
	let refusal = super::SearchRefusal::default();
	let eval = |b: &Batch| {
		refusal.rows(b.genomes, || try_evaluate_genomes_ids_kfold_hybrid(&on, &b.bits, &b.npc, &b.conns, b.genomes, 0, 0.0, 0.25, 0))
	};
	assert!(eval(&good)[0].0.is_finite(), "an in-scope genome is scored");
	assert_eq!(eval(&mixed), vec![super::search_refusal::REFUSED_ROW]);
	let calls = on.neuron_cache_stats().expect("on").calls;
	assert_eq!(eval(&good), vec![super::search_refusal::REFUSED_ROW], "after a refusal the search evaluates nothing");
	assert_eq!(on.neuron_cache_stats().expect("on").calls, calls);
	assert!(refusal.into_refusal().expect("carried").contains("mixes bit widths"));
}

/// Wall-clock of one GA-like generation step: a population scored cold, then
/// the next "generation" (1 in 50 neurons re-wired) scored uncached vs warm.
///   cargo test -p ram_accelerator --lib --no-default-features neuron_cache_timing -- --ignored --nocapture
#[test]
#[ignore = "timing print, not an assertion: run alone (shares the GPU)"]
fn neuron_cache_timing()
{
	if !metal()
	{
		return;
	}
	let shapes = vec![shape(20, &[150, 150]); 12];
	let gen0 = population(&shapes, 7);
	let mut gen1 = gen0.clone();
	let mut rng = SmallRng::seed_from_u64(99);
	for n in (0..gen1.bits.len()).filter(|n| n % 50 == 0)
	{
		(0..20).for_each(|i| gen1.conns[n * 20 + i] = rng.gen_range(0..SIGNAL_INPUTS) as i64);
	}
	let (off, on) = (ids_cache(2, 0.02, false, None), ids_cache(2, 0.02, false, Some(CAP)));
	let timed = |cache: &IDSCache, b: &Batch| {
		let t = std::time::Instant::now();
		let rows = bits_of(&mean(cache, b, 0.25));
		(rows, t.elapsed().as_secs_f64())
	};
	let (_, cold) = timed(&on, &gen0);
	let s0 = on.neuron_cache_stats().expect("on");
	let (warm_rows, warm) = timed(&on, &gen1);
	let s1 = on.neuron_cache_stats().expect("on");
	let (off_rows, uncached) = timed(&off, &gen1);
	assert_eq!(warm_rows, off_rows);
	let genome_folds = (gen1.genomes * PARTS) as u64;
	eprintln!(
		"[neuron_cache_timing] {} genomes x {} folds, {} rows: uncached {:.2}s | cache cold {:.2}s | cache warm {:.2}s ({:.1}x)",
		gen1.genomes, PARTS, TRAIN_ROWS, uncached, cold, warm, uncached / warm
	);
	eprintln!(
		"[neuron_cache_timing] warm generation: {} genome-fold train dispatches -> {} synthetic genomes ({} avoided); \
		 {} slots hit, {} missed, {} neurons trained",
		genome_folds,
		s1.genomes_trained - s0.genomes_trained,
		genome_folds - (s1.genomes_trained - s0.genomes_trained),
		s1.hits - s0.hits,
		s1.misses - s0.misses,
		s1.neurons_trained - s0.neurons_trained
	);
}
