//! WNN-15 a2 (ABI 92): arm G's population as a Python object — `ram_core::learn::MemoryGa` (the
//! substrate-neutral GA: genomes over a growing address universe, per-CellMode variation, the 1/5
//! rule, counter-RNG keyed) held in Rust, so 10⁶-cell genomes never become Python lists (design §3).
//!
//! Python ORCHESTRATES (wnn/control/memory_ga_trainer.py): per generation it asks for the pending
//! genomes as controllers (`controllers`), scores them on the paired run's CRN pool through the
//! evaluator's Rust scorer (score_controllers_metal on the GPU, its rayon-CPU twin otherwise, with
//! the SimpleFlight sink sf_out), hands the returns back (`tell`) and `breed`s; every N generations
//! `grow_round` flies the elites on fresh training draws with the CTRL-147 student-driven recorder
//! (memory_ga_env.rs StudentFitnessEnv::capture) and grows the universe.
//!
//! Teacher-free by construction: the template's packed config passes `teacher_guard::teacher_free`
//! (teacher_free_regime) and every flight here is a StudentFlight; no teacher can be built.

use crate::heading_term::HeadingTerm;
use crate::controller::WnnController;
use crate::dagger_train::RewardGatedConfigPacked;
use crate::memory_ga_env::{genome_controller, StudentFitnessEnv};
use crate::reward_writes::{teacher_free_regime, ExploreDecode, StudentFlight};
use pyo3::prelude::*;
use ram_core::learn::{MemoryGa, MemoryGaParams, MemoryGaStats};

fn verr(e: String) -> PyErr
{
	pyo3::exceptions::PyValueError::new_err(e)
}

#[pyclass(module = "ram_controller")]
pub struct MemoryGaPopulation
{
	ga: MemoryGa,
	template: WnnController,
	cfg: RewardGatedConfigPacked,
	steps: usize,
	tilt_rad: f64,
	capture_episodes: usize,
	capture_seed: u64,
	threads: usize,
}

impl MemoryGaPopulation
{
	/// The student-driven env over this population's template (score draws from `score_seed`).
	fn env(&self, score_seed: u64, score_episodes: usize) -> StudentFitnessEnv<'_>
	{
		self.env_with(self.ga.unwritten_value(), score_seed, score_episodes)
	}

	fn env_with(&self, unwritten: u8, score_seed: u64, score_episodes: usize) -> StudentFitnessEnv<'_>
	{
		StudentFitnessEnv {
			template: &self.template,
			flight: StudentFlight { cfg: &self.cfg, tilt_rad: self.tilt_rad, steps: self.steps, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None },
			unwritten,
			score_seed,
			score_episodes,
			capture_seed: self.capture_seed,
			capture_episodes: self.capture_episodes,
			threads: self.threads,
		}
	}

	/// The checks and the seeded GA (core of `new`, callable from Rust tests).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn build(template: &WnnController, cfg: &RewardGatedConfigPacked, params: MemoryGaParams, capture_episodes: usize, episode_steps: usize, tilt_deg: Option<f64>, threads: usize) -> Result<MemoryGaPopulation, String>
	{
		if template.state_neurons_pub() != 0
		{
			return Err("GA-Memory v2: v1 evolves the OUTPUT layer only (sn = 0, the frozen base shape)".into());
		}
		let (st, out) = template.export_cells();
		if !st.is_empty() || !out.is_empty()
		{
			return Err(format!("GA-Memory v2: the template must be EMPTY (teacher-free, ruling D3: fresh cells) — it carries {} cells", st.len() + out.len()));
		}
		ExploreDecode::new(0.0, 0).validate(template.memory_mode_u8(), template.output_decode_u8())?;
		if capture_episodes == 0
		{
			return Err("GA-Memory v2: capture_episodes must be > 0".into());
		}
		let free = teacher_free_regime(template, cfg, episode_steps)?;
		let mut pop = MemoryGaPopulation {
			ga: MemoryGa::from_universe(params, ram_core::learn::variation_mode(template.memory_mode_u8())?, 0, Default::default()),
			template: template.clone(),
			tilt_rad: tilt_deg.unwrap_or(free.full_tilt_deg).to_radians(),
			cfg: free,
			steps: episode_steps,
			capture_episodes,
			capture_seed: params.seed,
			threads: threads.max(1),
		};
		// The unwritten value = what the empty template's output layer reads on a miss.
		let unwritten = pop.template.output_cell_or_default(0, 0);
		let ga = MemoryGa::seed(params, pop.template.memory_mode_u8(), unwritten, &pop.env_with(unwritten, 0, 1))?;
		pop.ga = ga;
		Ok(pop)
	}

	pub(crate) fn ga(&self) -> &MemoryGa
	{
		&self.ga
	}

	pub(crate) fn ga_mut(&mut self) -> &mut MemoryGa
	{
		&mut self.ga
	}

	/// The controller of genome `i`.
	pub(crate) fn controller_of(&self, i: usize) -> WnnController
	{
		genome_controller(&self.template, self.ga.universe(), &self.ga.population()[i], self.ga.unwritten_value())
	}

	/// The CPU student-flight score of `idx` (fixed draws from `seed`).
	pub(crate) fn score_cpu_core(&self, idx: &[usize], episodes: usize, seed: u64) -> Result<Vec<f64>, String>
	{
		use ram_core::learn::FitnessEnv;
		let refs: Vec<_> = idx.iter().map(|&i| &self.ga.population()[i]).collect();
		self.env(seed, episodes).score(&refs, self.ga.universe())
	}

	/// One growth round (capture the elites, grow).
	pub(crate) fn grow_round_core(&mut self) -> Result<(usize, usize), String>
	{
		let env = StudentFitnessEnv {
			template: &self.template,
			flight: StudentFlight { cfg: &self.cfg, tilt_rad: self.tilt_rad, steps: self.steps, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None },
			unwritten: self.ga.unwritten_value(),
			score_seed: 0,
			score_episodes: 1,
			capture_seed: self.capture_seed,
			capture_episodes: self.capture_episodes,
			threads: self.threads,
		};
		self.ga.grow_round(&env)
	}
}

fn stats_dict<'py>(py: Python<'py>, s: &MemoryGaStats) -> PyResult<Bound<'py, pyo3::types::PyDict>>
{
	let d = pyo3::types::PyDict::new(py);
	d.set_item("generation", s.generation)?;
	d.set_item("best", s.best)?;
	d.set_item("mean", s.mean)?;
	d.set_item("best_index", s.best_index)?;
	d.set_item("best_written", s.best_written)?;
	d.set_item("success_rate", s.success_rate)?;
	d.set_item("elite_offspring", s.elite_offspring)?;
	d.set_item("mutation_survival", s.mutation_survival)?;
	d.set_item("k_next", s.k_next)?;
	d.set_item("universe", s.universe)?;
	Ok(d)
}

#[pymethods]
impl MemoryGaPopulation
{
	/// Seed U₀ (the EMPTY template + `seed_random` random-cell genomes flown on training draws)
	/// and the population around the unwritten genome. `template` = the run's EMPTY controller
	/// (frozen base shape, sn 0, QUAD_WEIGHTED + antagonist or BINARY), `cfg` = its packed
	/// training config (flown teacher-free).
	#[new]
	#[pyo3(signature = (template, cfg, seed, population = 50, elites = 5, tournament = 2, crossover_p = 0.5, k_init = 64.0, k_min = 1.0, k_max = 4096.0, one_fifth = true, seed_random = 8, max_cells = 2_000_000, keep_rounds = 3, capture_episodes = 8, episode_steps = 5000, tilt_deg = None, threads = 2))]
	#[allow(clippy::too_many_arguments)]
	fn new(
		py: Python<'_>,
		template: PyRef<'_, WnnController>,
		cfg: RewardGatedConfigPacked,
		seed: u64,
		population: usize,
		elites: usize,
		tournament: usize,
		crossover_p: f64,
		k_init: f64,
		k_min: f64,
		k_max: f64,
		one_fifth: bool,
		seed_random: usize,
		max_cells: usize,
		keep_rounds: u32,
		capture_episodes: usize,
		episode_steps: usize,
		tilt_deg: Option<f64>,
		threads: usize,
	) -> PyResult<MemoryGaPopulation>
	{
		let params = MemoryGaParams { population, elites, tournament, crossover_p, k_init, k_min, k_max, one_fifth, one_fifth_factor: 1.22, seed_random, max_cells, keep_rounds, seed };
		let t: &WnnController = &template;
		py.allow_threads(|| MemoryGaPopulation::build(t, &cfg, params, capture_episodes, episode_steps, tilt_deg, threads)).map_err(verr)
	}

	/// Genome indices still to score.
	fn pending(&self) -> Vec<usize>
	{
		self.ga.pending()
	}

	/// The controllers of genomes `idx` (fresh objects; each carries its genome's output cells).
	fn controllers(&self, py: Python<'_>, idx: Vec<usize>) -> PyResult<Vec<Py<WnnController>>>
	{
		let n = self.ga.population().len();
		if let Some(&i) = idx.iter().find(|&&i| i >= n)
		{
			return Err(verr(format!("controllers: genome {i} (population {n})")));
		}
		let cs: Vec<WnnController> = py.allow_threads(|| ram_core::learn::map_indexed(self.threads, idx.len(), |j| self.controller_of(idx[j]))).map_err(verr)?;
		cs.into_iter().map(|c| Py::new(py, c)).collect()
	}

	/// Record the fitness (mean SimpleFlight return per episode) of genomes `idx`.
	fn tell(&mut self, idx: Vec<usize>, fitness: Vec<f64>) -> PyResult<()>
	{
		self.ga.tell(&idx, &fitness).map_err(verr)
	}

	/// The scored generation's statistics; the population becomes the next generation.
	fn breed<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>>
	{
		let s = py.allow_threads(|| self.ga.breed()).map_err(verr)?;
		stats_dict(py, &s)
	}

	/// One growth round: (cells added, cells pruned, universe size).
	fn grow_round(&mut self, py: Python<'_>) -> PyResult<(usize, usize, usize)>
	{
		let (a, d) = py.allow_threads(|| self.grow_round_core()).map_err(verr)?;
		Ok((a, d, self.ga.universe().len()))
	}

	/// CPU student-flight greedy mean returns of genomes `idx` on `episodes` fixed draws of `seed`
	/// (the Rust-only fitness twin; the search fitness is the evaluator's scorer).
	fn score_cpu(&self, py: Python<'_>, idx: Vec<usize>, episodes: usize, seed: u64) -> PyResult<Vec<f64>>
	{
		py.allow_threads(|| self.score_cpu_core(&idx, episodes, seed)).map_err(verr)
	}

	/// Fitness per genome (None = not scored yet).
	fn fitness(&self) -> Vec<Option<f64>>
	{
		self.ga.fitness().to_vec()
	}

	/// The scored genomes' ranking (fitness desc, index asc); refuses while any is unscored.
	fn ranking(&self) -> PyResult<Vec<usize>>
	{
		self.ga.ranking().map_err(verr)
	}

	/// The written cells of genome `i`: (neurons, addresses, values).
	fn export(&self, i: usize) -> PyResult<(Vec<u32>, Vec<u64>, Vec<u8>)>
	{
		let g = self.ga.population().get(i).ok_or_else(|| verr(format!("export: genome {i}")))?;
		let unw = self.ga.unwritten_value();
		let mut out = (Vec::new(), Vec::new(), Vec::new());
		for (&(n, a), &v) in self.ga.universe().keys().iter().zip(&g.values)
		{
			if v != unw
			{
				out.0.push(n);
				out.1.push(a);
				out.2.push(v);
			}
		}
		Ok(out)
	}

	#[getter]
	fn universe_len(&self) -> usize
	{
		self.ga.universe().len()
	}

	#[getter]
	fn generation(&self) -> u64
	{
		self.ga.generation()
	}

	#[getter]
	fn k(&self) -> f64
	{
		self.ga.k()
	}

	#[getter]
	fn round(&self) -> u32
	{
		self.ga.round()
	}

	#[getter]
	fn unwritten(&self) -> u8
	{
		self.ga.unwritten_value()
	}
}
