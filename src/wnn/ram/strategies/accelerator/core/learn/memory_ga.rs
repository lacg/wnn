//! `MemoryGa` — GA-Memory v2 (arm G, design §3), written ONCE over a `FitnessEnv`:
//!
//!   seed      U₀ = the cells the all-unwritten genome visits, ∪ those `seed_random` random-cell
//!             genomes on that universe visit (growth round 0). Population = 1 all-unwritten genome
//!             + (population − 1) sparse visit-weighted perturbations of it.
//!   generation  score the genomes without a fitness (elites keep theirs: the env's pool is fixed,
//!             CRN, and growth is behaviour-neutral), then `breed`: rank (fitness desc, index asc),
//!             carry the elites, fill with offspring = tournament parents → uniform crossover
//!             (p = crossover_p) → visit-weighted mutation of round(k) cells; the 1/5 rule adapts k.
//!   grow      every N generations (the caller's schedule): fly the elites on the round's fresh
//!             draws with capture, union the visits into U (new cells unwritten in every genome),
//!             prune above max_cells, rebuild the visit sampler from THIS capture's visits.
//!
//! Every draw is counter-RNG keyed (VariationKey: seed, generation, genome, cell), the env's
//! batches are order-free, so a run is a pure function of (params, env) whatever the thread count.

use super::address_universe::AddressUniverse;
use super::fitness_env::FitnessEnv;
use super::memory_ga_params::MemoryGaParams;
use super::memory_ga_stats::MemoryGaStats;
use super::memory_genome::MemoryGenome;
use super::memory_variation::{crossover_uniform, mutate_visit_weighted, random_genome, variation_mode};
use super::variation_key::VariationKey;
use super::visit_counts::VisitCounts;
use super::visit_sampler::VisitSampler;
use crate::cell_mode::CellMode;

#[derive(Clone, Debug)]
pub struct MemoryGa
{
	params: MemoryGaParams,
	mode: CellMode,
	unwritten: u8,
	universe: AddressUniverse,
	sampler: VisitSampler,
	pop: Vec<MemoryGenome>,
	fitness: Vec<Option<f64>>,
	/// The better parent's fitness of an offspring (None for elites and generation 0).
	parent_fitness: Vec<Option<f64>>,
	/// Cells mutated into each genome this generation.
	mutated: Vec<usize>,
	generation: u64,
	k: f64,
	round: u32,
}

impl MemoryGa
{
	/// The seeded GA (module doc): U₀ from `env`'s captures, the population around the unwritten genome.
	pub fn seed(params: MemoryGaParams, memory_mode: u8, unwritten: u8, env: &impl FitnessEnv) -> Result<MemoryGa, String>
	{
		params.validate()?;
		let mode = variation_mode(memory_mode)?;
		let mut u = AddressUniverse::new();
		let empty = MemoryGenome::unwritten(0, unwritten);
		let v_empty = env.capture(&[&empty], &u, 0)?;
		u.grow(&v_empty, 0);
		let randoms: Vec<MemoryGenome> = (0..params.seed_random).map(|i| random_genome(u.len(), mode, VariationKey::new(params.seed, 0, (params.population + i) as u64))).collect();
		let refs: Vec<&MemoryGenome> = randoms.iter().collect();
		let v_random = if refs.is_empty() { VisitCounts::default() } else { env.capture(&refs, &u, 0)? };
		// U₀ = the union; its visit weights are the sum of both captures.
		let mut u0 = AddressUniverse::new();
		u0.grow(&VisitCounts::from_parts([v_empty.to_map(), v_random.to_map()]), 0);
		Ok(MemoryGa::from_universe(params, mode, unwritten, u0))
	}

	/// The GA on a given universe (the population around the unwritten genome).
	pub fn from_universe(params: MemoryGaParams, mode: CellMode, unwritten: u8, universe: AddressUniverse) -> MemoryGa
	{
		let sampler = VisitSampler::new(&universe);
		let n = universe.len();
		let mut pop = vec![MemoryGenome::unwritten(n, unwritten)];
		let mut mutated = vec![0usize];
		for i in 1..params.population
		{
			let mut g = MemoryGenome::unwritten(n, unwritten);
			let m = mutate_visit_weighted(&mut g, &sampler, params.k_init.round() as usize, mode, VariationKey::new(params.seed, 0, i as u64));
			mutated.push(m.len());
			pop.push(g);
		}
		let p = params.population;
		MemoryGa { params, mode, unwritten, universe, sampler, pop, fitness: vec![None; p], parent_fitness: vec![None; p], mutated, generation: 0, k: params.k_init, round: 0 }
	}

	pub fn params(&self) -> &MemoryGaParams
	{
		&self.params
	}

	pub fn mode(&self) -> CellMode
	{
		self.mode
	}

	pub fn unwritten_value(&self) -> u8
	{
		self.unwritten
	}

	pub fn universe(&self) -> &AddressUniverse
	{
		&self.universe
	}

	pub fn population(&self) -> &[MemoryGenome]
	{
		&self.pop
	}

	pub fn fitness(&self) -> &[Option<f64>]
	{
		&self.fitness
	}

	pub fn generation(&self) -> u64
	{
		self.generation
	}

	pub fn round(&self) -> u32
	{
		self.round
	}

	pub fn k(&self) -> f64
	{
		self.k
	}

	/// Genomes still to score, ascending.
	pub fn pending(&self) -> Vec<usize>
	{
		(0..self.pop.len()).filter(|&i| self.fitness[i].is_none()).collect()
	}

	/// Record the fitness of `idx` (finite only: a NaN would make the ranking meaningless).
	pub fn tell(&mut self, idx: &[usize], fit: &[f64]) -> Result<(), String>
	{
		if idx.len() != fit.len()
		{
			return Err(format!("GA-Memory v2 tell: {} indices vs {} fitness values", idx.len(), fit.len()));
		}
		for (&i, &f) in idx.iter().zip(fit)
		{
			if i >= self.pop.len() || !f.is_finite()
			{
				return Err(format!("GA-Memory v2 tell: genome {i} fitness {f} (population {})", self.pop.len()));
			}
			self.fitness[i] = Some(f);
		}
		Ok(())
	}

	/// Indices by fitness descending, ties by index ascending (every genome must be scored).
	pub fn ranking(&self) -> Result<Vec<usize>, String>
	{
		if let Some(i) = self.fitness.iter().position(|f| f.is_none())
		{
			return Err(format!("GA-Memory v2: genome {i} has no fitness yet"));
		}
		let mut r: Vec<usize> = (0..self.pop.len()).collect();
		r.sort_by(|&a, &b| self.fitness[b].unwrap().total_cmp(&self.fitness[a].unwrap()).then(a.cmp(&b)));
		Ok(r)
	}

	/// The scored generation's statistics, then the next generation (module doc).
	pub fn breed(&mut self) -> Result<MemoryGaStats, String>
	{
		let rank = self.ranking()?;
		let st = self.stats(&rank);
		self.k = st.k_next;
		let p = &self.params;
		let mut pop = Vec::with_capacity(p.population);
		let mut fitness = Vec::with_capacity(p.population);
		for &i in &rank[..p.elites]
		{
			pop.push(self.pop[i].clone());
			fitness.push(self.fitness[i]);
		}
		let gen = self.generation + 1;
		let mut parent_fitness = vec![None; p.elites];
		let mut mutated = vec![0usize; p.elites];
		for o in p.elites..p.population
		{
			let key = VariationKey::new(p.seed, gen, o as u64);
			let pa = rank[self.tournament(&key, 0)];
			let pb = rank[self.tournament(&key, 1)];
			let cross = pa != pb && key.uniform(VariationKey::LAYER_CROSS_GATE, 0) < p.crossover_p;
			let mut child = if cross { crossover_uniform(&self.pop[pa], &self.pop[pb], key) } else { self.pop[pa].clone() };
			let pf = if cross { self.fitness[pa].unwrap().max(self.fitness[pb].unwrap()) } else { self.fitness[pa].unwrap() };
			mutated.push(mutate_visit_weighted(&mut child, &self.sampler, self.k.round() as usize, self.mode, key).len());
			parent_fitness.push(Some(pf));
			pop.push(child);
			fitness.push(None);
		}
		self.pop = pop;
		self.fitness = fitness;
		self.parent_fitness = parent_fitness;
		self.mutated = mutated;
		self.generation = gen;
		Ok(st)
	}

	/// The tournament's winner as a RANK position (lowest of `tournament` uniform rank draws).
	fn tournament(&self, key: &VariationKey, which: u64) -> usize
	{
		let n = self.pop.len() as u64;
		(0..self.params.tournament as u64).map(|t| key.below(n, VariationKey::LAYER_SELECT, which * 1024 + t) as usize).min().unwrap_or(0)
	}

	fn stats(&self, rank: &[usize]) -> MemoryGaStats
	{
		let f = |i: usize| self.fitness[i].unwrap();
		let n = self.pop.len();
		let (mut succ, mut off) = (0usize, 0usize);
		for i in 0..n
		{
			if let Some(pf) = self.parent_fitness[i]
			{
				off += 1;
				succ += (f(i) > pf) as usize;
			}
		}
		let elites = &rank[..self.params.elites];
		let total_mut: usize = (0..n).filter(|&i| self.parent_fitness[i].is_some() || self.generation == 0).map(|i| self.mutated[i]).sum();
		let elite_mut: usize = elites.iter().map(|&i| self.mutated[i]).sum();
		let success_rate = if off == 0 { f64::NAN } else { succ as f64 / off as f64 };
		let mut k_next = self.k;
		if self.params.one_fifth && off > 0
		{
			if success_rate > 0.2
			{
				k_next *= self.params.one_fifth_factor;
			}
			else if success_rate < 0.2
			{
				k_next /= self.params.one_fifth_factor;
			}
			k_next = k_next.clamp(self.params.k_min, self.params.k_max);
		}
		MemoryGaStats {
			generation: self.generation,
			best: f(rank[0]),
			mean: (0..n).map(f).sum::<f64>() / n as f64,
			best_index: rank[0],
			best_written: self.pop[rank[0]].written(self.unwritten),
			success_rate,
			elite_offspring: elites.iter().filter(|&&i| self.mutated[i] > 0).count(),
			mutation_survival: if total_mut == 0 { f64::NAN } else { elite_mut as f64 / total_mut as f64 },
			k_next,
			universe: self.universe.len(),
		}
	}

	/// Union a capture into U (module doc). Returns (cells added, cells pruned).
	pub fn grow(&mut self, v: &VisitCounts) -> (usize, usize)
	{
		self.round += 1;
		let d = self.universe.grow(v, self.round);
		self.remap(&d);
		let (pop, unw) = (&self.pop, self.unwritten);
		let p = self.universe.prune(self.params.max_cells, self.round, self.params.keep_rounds, |i| pop.iter().all(|g| g.values[i] == unw));
		if !p.is_identity()
		{
			self.remap(&p);
		}
		self.sampler = VisitSampler::new(&self.universe);
		(d.added, p.dropped)
	}

	fn remap(&mut self, d: &super::grow_delta::GrowDelta)
	{
		let unw = self.unwritten;
		for g in self.pop.iter_mut()
		{
			*g = g.remap(d, unw);
		}
	}

	/// Score every pending genome through `env`.
	pub fn score_pending(&mut self, env: &impl FitnessEnv) -> Result<(), String>
	{
		let idx = self.pending();
		let refs: Vec<&MemoryGenome> = idx.iter().map(|&i| &self.pop[i]).collect();
		let fit = env.score(&refs, &self.universe)?;
		self.tell(&idx, &fit)
	}

	/// One generation through `env`: score the pending genomes, then breed.
	pub fn step(&mut self, env: &impl FitnessEnv) -> Result<MemoryGaStats, String>
	{
		self.score_pending(env)?;
		self.breed()
	}

	/// One growth round through `env`: capture the current elites (by fitness; every genome must
	/// be scored), then grow. Returns (cells added, cells pruned).
	pub fn grow_round(&mut self, env: &impl FitnessEnv) -> Result<(usize, usize), String>
	{
		let elites = self.elite_indices()?;
		let refs: Vec<&MemoryGenome> = elites.iter().map(|&i| &self.pop[i]).collect();
		let v = env.capture(&refs, &self.universe, self.round + 1)?;
		Ok(self.grow(&v))
	}

	/// The elites of the scored genomes (ranking order). Unscored offspring are skipped, so this
	/// works right after `breed` (the elites are then the carried genomes 0..elites).
	pub fn elite_indices(&self) -> Result<Vec<usize>, String>
	{
		let mut r: Vec<usize> = (0..self.pop.len()).filter(|&i| self.fitness[i].is_some()).collect();
		if r.is_empty()
		{
			return Err("GA-Memory v2: no scored genome to capture".into());
		}
		r.sort_by(|&a, &b| self.fitness[b].unwrap().total_cmp(&self.fitness[a].unwrap()).then(a.cmp(&b)));
		r.truncate(self.params.elites);
		Ok(r)
	}
}
