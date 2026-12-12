//! WNN-15 a2: the controller's `ram_core::learn::FitnessEnv` for arm G (GA-Memory v2) — the
//! student-driven flights of CTRL-147 (reward_writes.rs StudentFlight: teacher-free episode,
//! SimpleFlight's reward under THE RETURN RULE) on controllers materialised from memory genomes.
//!
//!   * `capture` — the CTRL-147 student-driven recorder (FlightSink::Visits) on growth round
//!     `round`'s FRESH training draws: every genome flies `capture_episodes` of its own draws; the
//!     visits are merged order-free (VisitCounts). This is how the universe grows from the
//!     elites' OWN closed-loop visits, never a teacher's.
//!   * `score` — the greedy mean SimpleFlight return over `score_episodes` FIXED draws (CRN across
//!     genomes and generations), on CPU rayon. The production search fitness is the Metal rollout
//!     scorer on the paired run's CRN pool (score_controllers_metal sf_out through the evaluator,
//!     wnn/control/memory_ga_trainer.py); this CPU env is the Rust-only twin the unit tests and the
//!     thread-invariance proof drive.
//!
//! `genome_controller` is the one materialisation both paths use: a clone of the EMPTY template
//! with the genome's informative cells written into its output layer (OutputCellStore).

use crate::controller::WnnController;
use crate::output_cell_store::OutputCellStore;
use crate::reward_writes::{FlightSink, StudentFlight, LAYER_IC};
use ram_core::counter_rng::draw_u64;
use ram_core::learn::{map_indexed, AddressUniverse, FitnessEnv, MemoryGenome, VisitCounts};
use rustc_hash::FxHashMap;

/// Index (counter_rng `index` coordinate on LAYER_IC) of G's capture draws.
const DRAW_CAPTURE: u64 = 4;
/// Index of G's CPU score draws.
const DRAW_SCORE: u64 = 5;

/// A clone of the EMPTY `template` carrying `g`'s informative cells in its output layer.
pub(crate) fn genome_controller(template: &WnnController, u: &AddressUniverse, g: &MemoryGenome, unwritten: u8) -> WnnController
{
	let c = template.clone();
	g.apply(u, &mut OutputCellStore { c: &c }, unwritten);
	c
}

pub(crate) struct StudentFitnessEnv<'a>
{
	pub(crate) template: &'a WnnController,
	pub(crate) flight: StudentFlight<'a>,
	pub(crate) unwritten: u8,
	pub(crate) score_seed: u64,
	pub(crate) score_episodes: usize,
	pub(crate) capture_seed: u64,
	pub(crate) capture_episodes: usize,
	pub(crate) threads: usize,
}

impl StudentFitnessEnv<'_>
{
	fn controllers(&self, genomes: &[&MemoryGenome], u: &AddressUniverse) -> Result<Vec<WnnController>, String>
	{
		map_indexed(self.threads, genomes.len(), |i| genome_controller(self.template, u, genomes[i], self.unwritten))
	}
}

impl FitnessEnv for StudentFitnessEnv<'_>
{
	fn score(&self, genomes: &[&MemoryGenome], u: &AddressUniverse) -> Result<Vec<f64>, String>
	{
		let cs = self.controllers(genomes, u)?;
		let e = self.score_episodes.max(1);
		let rets = map_indexed(self.threads, cs.len() * e, |j| {
			let mut cc = cs[j / e].clone();
			cc.set_explore(None).expect("disarm");
			self.flight.fly(&mut cc, draw_u64(self.score_seed, 0, (j % e) as u64, LAYER_IC, DRAW_SCORE, 0), FlightSink::None).ret
		})?;
		Ok(rets.chunks(e).map(|r| r.iter().sum::<f64>() / e as f64).collect())
	}

	fn capture(&self, genomes: &[&MemoryGenome], u: &AddressUniverse, round: u32) -> Result<VisitCounts, String>
	{
		let cs = self.controllers(genomes, u)?;
		let e = self.capture_episodes.max(1);
		let parts = map_indexed(self.threads, cs.len() * e, |j| {
			let mut cc = cs[j / e].clone();
			cc.set_explore(None).expect("disarm");
			let mut v: FxHashMap<(u32, u64), u32> = FxHashMap::default();
			self.flight.fly(&mut cc, draw_u64(self.capture_seed, round as u64, j as u64, LAYER_IC, DRAW_CAPTURE, 0), FlightSink::Visits(&mut v));
			v
		})?;
		Ok(VisitCounts::from_parts(parts))
	}
}
