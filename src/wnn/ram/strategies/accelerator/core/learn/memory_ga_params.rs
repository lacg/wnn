//! `MemoryGaParams` — arm G's knobs (design §3; the declared budget, ruling D4, lives with the
//! caller that runs the generations).

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemoryGaParams
{
	/// Genomes per generation (design: 50 = 1 all-unwritten + 49 sparse perturbations).
	pub population: usize,
	/// Genomes carried unchanged into the next generation (and flown by every growth capture).
	pub elites: usize,
	/// Tournament size of parent selection.
	pub tournament: usize,
	/// Probability that an offspring is a uniform-crossover child (else a mutated clone).
	pub crossover_p: f64,
	/// Cells mutated per offspring at the start (design: 64), adapted by the 1/5 rule.
	pub k_init: f64,
	pub k_min: f64,
	pub k_max: f64,
	/// Rechenberg's 1/5 success rule on k (success = an offspring beats its better parent).
	pub one_fifth: bool,
	/// The 1/5 rule's multiplicative step.
	pub one_fifth_factor: f64,
	/// Random-cell genomes flown (with the unwritten one) to seed U₀ (design: 8).
	pub seed_random: usize,
	/// |U| cap; above it, pruning of cells unwritten everywhere and unvisited for `keep_rounds`.
	pub max_cells: usize,
	pub keep_rounds: u32,
	/// Counter-RNG seed of every variation draw.
	pub seed: u64,
}

impl Default for MemoryGaParams
{
	fn default() -> MemoryGaParams
	{
		MemoryGaParams {
			population: 50,
			elites: 5,
			tournament: 2,
			crossover_p: 0.5,
			k_init: 64.0,
			k_min: 1.0,
			k_max: 4096.0,
			one_fifth: true,
			one_fifth_factor: 1.22,
			seed_random: 8,
			max_cells: 2_000_000,
			keep_rounds: 3,
			seed: 0,
		}
	}
}

impl MemoryGaParams
{
	pub fn validate(&self) -> Result<(), String>
	{
		if self.population < 2 || self.elites == 0 || self.elites >= self.population
		{
			return Err(format!("GA-Memory v2: need population >= 2 and 1 <= elites < population (got {} / {})", self.population, self.elites));
		}
		if self.tournament == 0
		{
			return Err("GA-Memory v2: tournament must be >= 1".into());
		}
		if !(0.0..=1.0).contains(&self.crossover_p)
		{
			return Err(format!("GA-Memory v2: crossover_p {} must be in [0, 1]", self.crossover_p));
		}
		if !(self.k_min >= 1.0 && self.k_min <= self.k_init && self.k_init <= self.k_max && self.k_max.is_finite())
		{
			return Err(format!("GA-Memory v2: need 1 <= k_min <= k_init <= k_max (got {} / {} / {})", self.k_min, self.k_init, self.k_max));
		}
		if !(self.one_fifth_factor > 1.0 && self.one_fifth_factor.is_finite())
		{
			return Err(format!("GA-Memory v2: one_fifth_factor {} must be > 1", self.one_fifth_factor));
		}
		if self.max_cells == 0
		{
			return Err("GA-Memory v2: max_cells must be > 0".into());
		}
		Ok(())
	}
}
