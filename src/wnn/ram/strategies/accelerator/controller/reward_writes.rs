//! CTRL-147 (ABI 91): the TEACHER-FREE controller paths — arm R's reward-modulated writes and the
//! shared groundwork every teacher-free arm reads (docs/ctrl147_teacher_free_wnn_design.md §2, §4).
//!
//! ONE student-driven episode loop (`StudentFlight`), no teacher anywhere: every entry point applies
//! `teacher_guard::teacher_free` to the run's packed config, so a teacher call inside would panic
//! (teacher_guard.rs). The loop is the PPO env's (ppo_env.rs, CTRL-110): the shared episode start
//! (episode_regime::start_student_episode), the live observation feed, step_begin / step_decide, the
//! plant step, and SimpleFlight's return under THE RETURN RULE (sf_reward.rs SfEpisode). Its users:
//!
//!   * `reward_write_iteration` — ARM R (A_R-P, Barto & Anandan 1985, on the RAM output cells as
//!     stochastic binary units). WNN-15 a1: the RULE (explore read, credit, tally, κ/cap commit)
//!     lives in `ram_core::learn` (substrate-neutral, written once); this file is its controller
//!     ADAPTER — `StudentRewardEnv` (student_reward_env.rs: one explored StudentFlight per
//!     episode) and `OutputCellStore` (output_cell_store.rs: the output layer as the CellStore).
//!     What the rule does, on this substrate: fly `n_ics` initial conditions as antithetic TWINS (same IC,
//!     reference, weather and plant draw; different exploration coins) with the exploration decode
//!     (ExploreDecode); per decision record the output layer's addresses and fired bits and the
//!     paid reward; returns G_t = Σ γ^k r_{t+k} (a loss of track ends the sum; truncation is not
//!     bootstrapped — design D5's stated bias); advantage A_t = G_t − G_t(twin) normalised by the
//!     batch SD (the twin IS the baseline, no critic — ruling D5). Tally, ORDER-INDEPENDENT: every
//!     visited (neuron, address) gets VoteShare::MAJORITY.delta(toward, w) with toward = fired bit
//!     XOR (A < 0), w = clamp(round(w_scale·|A|), 0, w_max) — an integer sum, so the pair order,
//!     the thread count and the decision order cannot move it. Commit ONCE per iteration, only where
//!     |net| ≥ κ (hysteresis): QUAD_WEIGHTED nudges one lattice step toward sign(net)
//!     (ram_core quad_step); BINARY sets the cell to sign(net) (the 1-bit overwrite). D8 (pre-approved
//!     12/12): at most floor(write_cap · cells visited this iteration) cells change (default 1 %); when
//!     the cap binds, the largest |tally| win, ties by (neuron, address) ascending.
//!     OUTPUT LAYER ONLY (exact credit for sn = 0: there is no hidden RAM layer); sn > 0 refused.
//!   * `reward_write_greedy_eval` — the same flight with the normal deterministic read, on fixed
//!     seeds: the trainer's logged learning curve (mean return, decisions, losses).
//!   * `sample_self_flown_features` — calibration regime `self` (ruling D2): the EMPTY student flies
//!     the training draws; every physical step's feature vector (the teacher sampler's convention).
//!   * `record_student_addresses` — the STUDENT-driven address universe (design T2): the visited
//!     (neuron, address) set and visit counts of the student's own closed-loop flights (arm G).
//!
//! Exploration decode (`ExploreDecode`, set on the trainer's rollout clones only — controller.rs
//! raw_bank_decode): per output cell and decision a counter-RNG coin u = uniform(seed, step, 0,
//! DIST_CH_RW_EXPLORE, neuron) (step = the controller's decode_step = the physical step index).
//!   * QUAD_WEIGHTED: fire iff u < clamp(weight(cell), ε, 1 − ε) — the 2-bit pRAM read with an
//!     ε-floor so saturated cells keep exploring;
//!   * BINARY: fire iff fire_bit(cell) XOR (u < ε) — the ε-flip on read;
//! and the bank decodes the fired bits through the ANTAGONIST formula 0.5 + (ΣE − ΣI)/levels, the
//! production decode with each cell's weight replaced by its fired bit. ε = 0 on BINARY is the
//! greedy read bit for bit; on QUAD E[decode] = the greedy decode while no cell is clamped.

use crate::heading_term::HeadingTerm;
use crate::binary_credit::{whole_bank_eligibility, BinaryCredit};
use crate::controller::{AttitudeSim, StepBegin, WnnController};
use crate::dagger_train::{sim_default, validate_train_regime, RewardGatedConfigPacked};
use crate::episode_regime::{feed_live_obs, start_student_episode, AltitudeSensing};
use crate::lean_term::LeanTerm;
use crate::near_term::NearTerm;
use crate::output_cell_store::OutputCellStore;
use crate::rate_term::RateTerm;
use crate::sf_reward::{SfEpisode, SfSample, SF_RESET_THRES_M};
use crate::student_reward_env::StudentRewardEnv;
use pyo3::prelude::*;
use ram_core::counter_rng::draw_u64;
use ram_core::neuron_memory::BINARY;
use ram_core::learn::{map_indexed, EpisodeOutcome, ExploreRead, RewardTrace, RewardWriteParams, RewardWriteStats};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rustc_hash::FxHashMap;

/// counter_rng layer of the exploration coin (the controller.rs DIST_CH_* table: 13).
pub(crate) const DIST_CH_RW_EXPLORE: u64 = 13;
/// counter_rng layer of the trainer's episode draws (the rule's per-(iteration, pair) layer; the
/// greedy evaluation, the self-flown sampler and the recorder use index 1, 2, 3 on it).
pub(crate) const LAYER_IC: u64 = RewardWriteParams::LAYER_EPISODE;
/// The trainer's attitude target (level, yaw 0: the tracking reference is planar) — ppo_env's.
const TARGET: [f32; 3] = [0.0; 3];

/// One flight's outcome (the rule's substrate-neutral episode outcome).
pub(crate) type FlightOut = EpisodeOutcome;
/// One iteration's statistics (the rule's).
pub(crate) type RwStats = RewardWriteStats;

/// The reward-write trainer's exploration decode (module doc): the rule's stochastic read on the
/// controller's coin layer, plus the antagonist bank decode of the fired bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExploreDecode
{
	pub(crate) read: ExploreRead,
}

impl ExploreDecode
{
	/// The decode at exploration ε with coin seed `seed` (coin layer DIST_CH_RW_EXPLORE).
	pub(crate) fn new(eps: f32, seed: u64) -> ExploreDecode
	{
		ExploreDecode { read: ExploreRead { eps, seed, channel: DIST_CH_RW_EXPLORE } }
	}

	/// The decode's substrate: QUAD_WEIGHTED or BINARY and ε ∈ [0, 0.5] (the rule's read), the
	/// antagonist topology (the controller's decode).
	pub(crate) fn validate(&self, mode: u8, decode: u8) -> Result<(), String>
	{
		self.read.validate(mode)?;
		if decode != ram_core::bank_decode::DECODE_ANTAGONIST
		{
			return Err("explore decode: needs the antagonist output decode (--output-decode antagonist; BINARY forces it)".into());
		}
		Ok(())
	}

	/// Whether output neuron `neuron` (cell value `cell`) fires at decision coin index `step`.
	#[inline]
	pub(crate) fn fired(&self, cell: u8, mode: u8, step: u32, neuron: usize) -> bool
	{
		self.read.fired(cell, mode, step, neuron)
	}

	/// One bank's raw decode from its cells (`first_neuron` = the bank's first output neuron).
	pub(crate) fn bank_decode(&self, cells: &[u8], first_neuron: usize, step: u32, mode: u8) -> f32
	{
		let levels = cells.len();
		let half = levels / 2;
		let mut net = 0i32;
		for (l, &c) in cells.iter().enumerate()
		{
			if self.fired(c, mode, step, first_neuron + l)
			{
				net += if l < half { 1 } else { -1 };
			}
		}
		(0.5 + net as f32 / levels as f32).clamp(0.0, 1.0)
	}
}

/// What one flight records at its decisions (the four users' sinks).
pub(crate) enum FlightSink<'a>
{
	/// Nothing beyond the return (greedy evaluation).
	None,
	/// Per decision: the output addresses + fired bits and the paid reward (arm R's trace; a row =
	/// one decision, units = the output neurons).
	Trace(&'a mut RewardTrace),
	/// Every physical step's feature vector (calibration regime `self`).
	Features(&'a mut Vec<Vec<f32>>),
	/// Visited (neuron, address) → visits (the student-driven universe).
	Visits(&'a mut FxHashMap<(u32, u64), u32>),
	/// CTRL-170 route 1: the paid rewards only (a branch's return over its horizon).
	Rewards(&'a mut Vec<f32>),
	/// CTRL-170 R3: per decision the output addresses + each output cell's SIGNED eligibility under
	/// the armed bank perturbation (`bank_eligibility`) and the paid reward.
	/// The second field = the cells a BINARY decision credits.
	BankTrace(&'a mut RewardTrace, BinaryCredit),
}

/// One student-driven training episode (module doc). `stop_at_loss` ends the flight when the
/// return rule ends the episode (arm R, greedy eval); the calibration sampler flies on to the
/// episode's end (the teacher sampler's convention: only instability stops it).
pub(crate) struct StudentFlight<'a>
{
	pub(crate) cfg: &'a RewardGatedConfigPacked,
	pub(crate) tilt_rad: f64,
	pub(crate) steps: usize,
	pub(crate) stop_at_loss: bool,
	/// CTRL-170 heading arm: the heading term of the paid reward (sf_reward.rs `heading_reward`); OFF = SimpleFlight's.
	pub(crate) heading: HeadingTerm,
	/// CTRL-185: the roll/pitch-rate term of the paid reward (sf_reward.rs `rate_reward`); None = no term.
	pub(crate) rate: Option<RateTerm>,
	/// CTRL-209: the near-path term of the paid reward (sf_reward.rs `near_reward`); None = no term.
	pub(crate) near: Option<NearTerm>,
	/// CTRL-227: the lean term of the paid reward (sf_reward.rs `lean_reward`); None = no term.
	pub(crate) lean: Option<LeanTerm>,
}

impl StudentFlight<'_>
{
	/// Fly the episode drawn from `ep_seed` (the draw: initial state, plant, reference, weather).
	pub(crate) fn fly(&self, c: &mut WnnController, ep_seed: u64, mut sink: FlightSink<'_>) -> FlightOut
	{
		let mut st = self.start(c, ep_seed);
		while st.advance(self, c, &mut sink).is_some() {}
		st.finish(&mut sink)
	}

	/// The episode's start state (CTRL-170: resumable, so route 1 can branch it): the drawn initial
	/// state, plant, reference and weather on `c` and a fresh sim.
	pub(crate) fn start(&self, c: &mut WnnController, ep_seed: u64) -> FlightState
	{
		let cfg = self.cfg;
		let mut sim: AttitudeSim = sim_default(cfg);
		c.set_observer_actuator_core(sim.actuator());
		let mut rng = SmallRng::seed_from_u64(ep_seed);
		let coll = start_student_episode(c, &mut sim, &mut rng, cfg, self.tilt_rad);
		FlightState {
			sim,
			alt: AltitudeSensing::for_cfg(cfg),
			sf: SfEpisode::with_terms(SF_RESET_THRES_M, self.heading, self.rate, self.near, self.lean),
			coll,
			t: 0,
			out: FlightOut::default(),
			ended: false,
		}
	}
}

/// One student flight in progress (CTRL-170): everything the episode loop carries except the
/// controller (the caller owns it, so a branch = a clone of both). `Clone` is the route-1 snapshot.
#[derive(Clone)]
pub(crate) struct FlightState
{
	pub(crate) sim: AttitudeSim,
	alt: AltitudeSensing,
	sf: SfEpisode,
	coll: f32,
	t: usize,
	out: FlightOut,
	ended: bool,
}

impl FlightState
{
	/// One physical step of the episode loop. None when the flight is over (the step budget, an
	/// instability, or — with `stop_at_loss` — the return rule's loss); else Some(whether the step
	/// was a decision whose reward the return rule pays).
	pub(crate) fn advance(&mut self, f: &StudentFlight<'_>, c: &mut WnnController, sink: &mut FlightSink<'_>) -> Option<bool>
	{
		if self.ended || self.t >= f.steps
		{
			self.ended = true;
			return None;
		}
		let (cfg, t) = (f.cfg, self.t);
		let sim = &mut self.sim;
		if sim.is_unstable()
		{
			self.sf.end_unpaid();
			self.ended = true;
			return None;
		}
		let ar = c.action_repeat_n();
		let num_out = c.num_motors() * c.levels_per_motor();
		let (gyro, accel) = sim.read_imu();
		let a = self.alt.sense(sim, cfg.target_altitude);
		feed_live_obs(c, sim, cfg, self.coll, a.obs);
		let mut paid_decision = false;
		let pwm = match c.step_begin(gyro, accel, TARGET)
		{
			StepBegin::Hold(p) => p,
			StepBegin::Decide(feats) =>
			{
				let p = c.step_decide(gyro, feats);
				if self.sf.alive()
				{
					self.sf.decision(c.ctbr_setpoint_norm().expect("validated: CTBR controller"));
					record_decision(c, sink, num_out);
					paid_decision = true;
				}
				p
			}
		};
		if let FlightSink::Features(cols) = sink
		{
			for (i, col) in cols.iter_mut().enumerate()
			{
				col.push(c.last_feature_vector_ref()[i]);
			}
		}
		sim.step([pwm[0], pwm[1], pwm[2], pwm[3]]);
		let e = sim.ref_error_truth(cfg.target_altitude);
		let sample = SfSample {
			d: (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt(),
			up_z: crate::sf_reward::up_z(sim.quaternion()),
			yaw_rate: sim.omega_rs()[2],
			heading: if f.heading.on() { crate::sf_reward::heading(sim.quaternion()) } else { 0.0 },
			rp_rate: f.rate.map_or(0.0, |t| t.measure(sim)),
			lean: f.lean.map_or(0.0, |t| t.measure(sim)),
			unstable: sim.is_unstable(),
			boundary: ar <= 1 || (t + 1) % ar == 0 || t + 1 == f.steps,
		};
		let was_alive = self.sf.alive();
		if let Some(r) = self.sf.post_step(sample)
		{
			match sink
			{
				FlightSink::Trace(tr) | FlightSink::BankTrace(tr, _) => tr.rewards.push(r),
				FlightSink::Rewards(v) => v.push(r),
				_ => (),
			}
		}
		self.t += 1;
		if was_alive && !self.sf.alive()
		{
			self.out.lost = true;
			if f.stop_at_loss
			{
				self.ended = true;
				return None;
			}
		}
		Some(paid_decision)
	}

	/// The physical step index the next `advance` flies.
	pub(crate) fn step_index(&self) -> usize
	{
		self.t
	}

	/// The flight's outcome (settles a trace sink).
	pub(crate) fn finish(&self, sink: &mut FlightSink<'_>) -> FlightOut
	{
		if let FlightSink::Trace(tr) | FlightSink::BankTrace(tr, _) = sink
		{
			tr.settle();
		}
		let (ret, paid) = self.sf.result();
		let mut out = self.out;
		out.ret = ret;
		out.decisions = paid;
		out
	}
}

/// A decision's record into the flight's sink.
fn record_decision(c: &WnnController, sink: &mut FlightSink<'_>, num_out: usize)
{
	match sink
	{
		FlightSink::Trace(tr) =>
		{
			let x = c.explore_ref().expect("an explored flight arms the exploration decode");
			let mode = c.memory_mode_u8();
			let (cells, step) = c.last_decision_cells();
			tr.visits.addrs.extend(c.diag_output_addresses());
			tr.visits.fired.extend((0..num_out).map(|n| x.fired(cells[n], mode, step, n)));
		}
		FlightSink::Visits(v) =>
		{
			for (n, a) in c.diag_output_addresses().into_iter().enumerate()
			{
				*v.entry((n as u32, a)).or_insert(0) += 1;
			}
		}
		FlightSink::BankTrace(tr, credit) =>
		{
			tr.visits.addrs.extend(c.diag_output_addresses());
			bank_eligibility(c, *credit, &mut tr.visits.elig);
		}
		FlightSink::None | FlightSink::Features(_) | FlightSink::Rewards(_) => (),
	}
}

/// CTRL-170 R3: the LAST decision's signed eligibility per output cell (bank-major, level-minor) under
/// the armed bank perturbation (direction σ = ±1, magnitude δ, bank greedy raw decode d). The E cells of
/// a bank are credited +σ and its I cells −σ (coherent opposite directions), mean 0 under the null (σ is
/// the coin). Which cells, per mode:
///   * BINARY (`window_eligibility`): e = σ · (target(d + δ) − target(d − δ)) — the antagonist-target
///     vote toward d + σδ minus the vote toward d − σδ: the cells between the two labels' thermometer
///     boundaries, i.e. the 1-bit flips that realise the shift from a thermometer state. Opt-in
///     `BinaryCredit::Bank` (binary_credit.rs): every cell of the bank instead.
///   * the QUAD family (`movable_eligibility`, CTRL-170 R3-Q fix 21/12/2026): every cell of the bank
///     that one commit can still move its credited way (ram_core::learn::can_move, by cell WEIGHT), 0 for
///     cells saturated that way, and 0 for the whole bank when the perturbed decode is clamped (the coin
///     moved nothing). The antagonist decode is linear in every cell weight (∂d/∂w = ±1/levels for all
///     levels), so the coin's directional evidence belongs to every movable cell; the boolean window
///     assumed untouched cells are FALSE (QUAD's are WEAK_FALSE, 0.25) and, with the decode pinned near
///     neutral, credited only levels 0–7, already saturated (docs/ctrl170_prereg.md erratum E1).
pub(crate) fn bank_eligibility(c: &WnnController, credit: BinaryCredit, elig: &mut Vec<i8>)
{
	let p = c.bank_perturb_ref().expect("a bank-traced flight arms the bank perturbation");
	let (cells, step) = c.last_decision_cells();
	let (levels, mode) = (c.levels_per_motor(), c.memory_mode_u8());
	for m in 0..c.num_motors()
	{
		let d = c.greedy_bank_decode(m);
		let (dir, delta) = (p.direction(m, step), p.offset(m, step).abs());
		if mode == BINARY && credit == BinaryCredit::Bank
		{
			whole_bank_eligibility(levels, dir, elig);
		}
		else if mode == BINARY
		{
			window_eligibility(c, d, dir, delta, elig);
		}
		else
		{
			let moved = (d + dir as f32 * delta).clamp(0.0, 1.0) != d;
			movable_eligibility(&cells[m * levels..(m + 1) * levels], mode, if moved { dir } else { 0 }, elig);
		}
	}
}

/// BINARY: the antagonist-target window of one bank (`bank_eligibility`), pushed level by level.
fn window_eligibility(c: &WnnController, d: f32, dir: i8, delta: f32, elig: &mut Vec<i8>)
{
	for l in 0..c.levels_per_motor()
	{
		let up = c.output_target_bit_for((d + delta).clamp(0.0, 1.0), l) as i8;
		let dn = c.output_target_bit_for((d - delta).clamp(0.0, 1.0), l) as i8;
		elig.push(dir * (up - dn));
	}
}

/// The QUAD family: one bank's cells credited E +`dir`, I −`dir`, each only if it can still move that
/// way (`bank_eligibility`); `dir` 0 credits nothing.
pub(crate) fn movable_eligibility(bank: &[u8], mode: u8, dir: i8, elig: &mut Vec<i8>)
{
	let half = bank.len() / 2;
	for (l, &cell) in bank.iter().enumerate()
	{
		let s = if l < half { dir } else { -dir };
		elig.push(if ram_core::learn::can_move(cell, mode, s) { s } else { 0 });
	}
}

/// Validated teacher-free regime for `c` on `cfg` (with `steps` per episode).
pub(crate) fn teacher_free_regime(c: &WnnController, cfg: &RewardGatedConfigPacked, steps: usize) -> Result<RewardGatedConfigPacked, String>
{
	if c.ctbr_ref().is_none()
	{
		return Err("CTRL-147: the teacher-free paths fly a CTBR controller (the reward differences its setpoint)".into());
	}
	if c.mlp_head_ref().is_some()
	{
		return Err("CTRL-147: the teacher-free paths fly the RAM controller, not an MLP head".into());
	}
	if !cfg.translation
	{
		return Err("CTRL-147: the SimpleFlight reward reads the position — needs translation".into());
	}
	if steps == 0
	{
		return Err("CTRL-147: episode_steps must be > 0".into());
	}
	let mut free = crate::teacher_guard::teacher_free(cfg);
	free.steps_per_episode = steps;
	validate_train_regime(c, &free)?;
	Ok(free)
}

/// Arm R's parameters (one iteration): the rule's (`RewardWriteParams`, `n_ics` = its twin pairs)
/// plus the flight's (episode steps, initial tilt).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RwParams
{
	pub(crate) iteration: u64,
	pub(crate) seed: u64,
	pub(crate) n_ics: usize,
	pub(crate) eps: f32,
	pub(crate) gamma: f64,
	pub(crate) kappa: i64,
	pub(crate) w_scale: f64,
	pub(crate) w_max: u32,
	/// D8 (pre-approved 12/12): at most this fraction of the cells VISITED in the iteration may change.
	pub(crate) write_cap: f64,
	pub(crate) steps: usize,
	pub(crate) tilt_rad: f64,
	pub(crate) threads: usize,
}

impl RwParams
{
	/// The substrate-neutral rule parameters.
	pub(crate) fn rule(&self) -> RewardWriteParams
	{
		RewardWriteParams {
			iteration: self.iteration,
			seed: self.seed,
			n_pairs: self.n_ics,
			eps: self.eps,
			gamma: self.gamma,
			kappa: self.kappa,
			w_scale: self.w_scale,
			w_max: self.w_max,
			write_cap: self.write_cap,
			threads: self.threads,
		}
	}

	fn validate(&self) -> Result<(), String>
	{
		self.rule().validate()?;
		if !(self.tilt_rad.is_finite() && self.tilt_rad >= 0.0)
		{
			return Err("reward writes: tilt must be finite and >= 0".into());
		}
		Ok(())
	}
}

/// Arm R, one iteration (module doc): `ram_core::learn`'s rule over the student flights committing
/// into `c`'s output layer (`OutputCellStore`).
pub(crate) fn reward_write_iteration_core(c: &WnnController, cfg: &RewardGatedConfigPacked, p: &RwParams) -> Result<RwStats, String>
{
	with_reward_env(c, cfg, p, |env| ram_core::learn::reward_write_iteration(env, &mut OutputCellStore { c }, &p.rule()))
}

/// The checked substrate of one reward-write iteration (arms R and R2): the controller's checks,
/// then `f` over the student flights (`StudentRewardEnv`, reading the frozen `c`).
pub(crate) fn with_reward_env<T>(c: &WnnController, cfg: &RewardGatedConfigPacked, p: &RwParams, f: impl FnOnce(&StudentRewardEnv) -> Result<T, String>) -> Result<T, String>
{
	checked_output_trainer(c, p)?;
	ExploreDecode::new(p.eps, 0).validate(c.memory_mode_u8(), c.output_decode_u8())?;
	let free = teacher_free_regime(c, cfg, p.steps)?;
	let env = StudentRewardEnv {
		c,
		flight: StudentFlight { cfg: &free, tilt_rad: p.tilt_rad, steps: p.steps, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None },
		num_out: c.num_motors() * c.levels_per_motor(),
	};
	f(&env)
}

/// The checks every output-layer reward trainer shares (arms R, R2, CTRL-170 R3): its parameters,
/// and sn = 0 (the rules train the OUTPUT layer only).
pub(crate) fn checked_output_trainer(c: &WnnController, p: &RwParams) -> Result<(), String>
{
	p.validate()?;
	if c.state_neurons_pub() != 0
	{
		return Err("reward writes: v1 trains the OUTPUT layer only (sn = 0); state cells would need their own coin (design §4)".into());
	}
	Ok(())
}

/// Greedy evaluation: `n` flights on seeds derived from `seed` (fixed ⇒ common random numbers
/// across iterations). Returns one FlightOut per episode.
pub(crate) fn greedy_eval_core(c: &WnnController, cfg: &RewardGatedConfigPacked, n: usize, seed: u64, steps: usize, tilt_rad: f64, threads: usize) -> Result<Vec<FlightOut>, String>
{
	let free = teacher_free_regime(c, cfg, steps)?;
	let flight = StudentFlight { cfg: &free, tilt_rad, steps, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None };
	map_indexed(threads, n, |i| {
		let mut cc = c.clone();
		cc.set_explore(None).expect("disarm");
		flight.fly(&mut cc, draw_u64(seed, 0, i as u64, LAYER_IC, 1, 0), FlightSink::None)
	})
}

/// Calibration regime `self` (ruling D2): per-feature samples of the EMPTY student's own flights.
pub(crate) fn self_flown_features_core(c: &WnnController, cfg: &RewardGatedConfigPacked, n: usize, seed: u64) -> Result<Vec<Vec<f32>>, String>
{
	let (st, out) = c.export_cells();
	if !st.is_empty() || !out.is_empty()
	{
		return Err(format!("sample_self_flown_features: calibration regime `self` flies the UNTRAINED student (D2) — this one carries {} cells", st.len() + out.len()));
	}
	let free = teacher_free_regime(c, cfg, cfg.steps_per_episode)?;
	let flight = StudentFlight { cfg: &free, tilt_rad: free.full_tilt_deg.to_radians(), steps: free.steps_per_episode, stop_at_loss: false, heading: HeadingTerm::OFF, rate: None, near: None, lean: None };
	let mut cols: Vec<Vec<f32>> = vec![Vec::new(); c.num_features()];
	for i in 0..n
	{
		if ram_core::cancel::check_cancel()
		{
			break;
		}
		let mut cc = c.clone();
		flight.fly(&mut cc, draw_u64(seed, 0, i as u64, LAYER_IC, 2, 0), FlightSink::Features(&mut cols));
	}
	Ok(cols)
}

/// The student-driven address universe: sorted (neuron, address, visits).
pub(crate) fn student_addresses_core(c: &WnnController, cfg: &RewardGatedConfigPacked, n: usize, seed: u64, steps: usize, stop_at_loss: bool, threads: usize) -> Result<Vec<(u32, u64, u32)>, String>
{
	let free = teacher_free_regime(c, cfg, steps)?;
	let flight = StudentFlight { cfg: &free, tilt_rad: free.full_tilt_deg.to_radians(), steps, stop_at_loss, heading: HeadingTerm::OFF, rate: None, near: None, lean: None };
	let parts = map_indexed(threads, n, |i| {
		let mut cc = c.clone();
		cc.set_explore(None).expect("disarm");
		let mut v = FxHashMap::default();
		flight.fly(&mut cc, draw_u64(seed, 0, i as u64, LAYER_IC, 3, 0), FlightSink::Visits(&mut v));
		v
	})?;
	let mut all: FxHashMap<(u32, u64), u32> = FxHashMap::default();
	for m in parts
	{
		for (k, v) in m
		{
			*all.entry(k).or_insert(0) += v;
		}
	}
	let mut rows: Vec<(u32, u64, u32)> = all.into_iter().map(|((n, a), v)| (n, a, v)).collect();
	rows.sort_unstable();
	Ok(rows)
}

// ---------------------------------------------------------------------------------------------
// PyO3 surface (registered in lib.rs). Python orchestrates (wnn/control/reward_write_trainer.py);
// every flight, tally and commit is here. The GIL is released around the work.
// ---------------------------------------------------------------------------------------------

fn verr(e: String) -> PyErr
{
	pyo3::exceptions::PyValueError::new_err(e)
}

/// ARM R: one reward-write iteration on `controller` (its output cells are written in place).
/// Returns a dict of the iteration's statistics.
#[pyfunction]
#[pyo3(signature = (controller, cfg, iteration, seed, n_ics = 32, eps = 0.25, gamma = 0.99, kappa = 8, w_scale = 4.0, w_max = 8, episode_steps = 5000, tilt_deg = None, threads = 2, write_cap = 0.01))]
#[allow(clippy::too_many_arguments)]
pub fn reward_write_iteration<'py>(
	py: Python<'py>,
	controller: PyRef<'py, WnnController>,
	cfg: RewardGatedConfigPacked,
	iteration: u64,
	seed: u64,
	n_ics: usize,
	eps: f32,
	gamma: f64,
	kappa: i64,
	w_scale: f64,
	w_max: u32,
	episode_steps: usize,
	tilt_deg: Option<f64>,
	threads: usize,
	write_cap: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>>
{
	let tilt_rad = tilt_deg.unwrap_or(cfg.full_tilt_deg).to_radians();
	let p = RwParams { iteration, seed, n_ics, eps, gamma, kappa, w_scale, w_max, write_cap, steps: episode_steps, tilt_rad, threads };
	let c: &WnnController = &controller;
	let st = py.allow_threads(|| reward_write_iteration_core(c, &cfg, &p)).map_err(verr)?;
	let d = pyo3::types::PyDict::new(py);
	d.set_item("mean_return", st.mean_return)?;
	d.set_item("mean_decisions", st.mean_decisions)?;
	d.set_item("lost_frac", st.lost_frac)?;
	d.set_item("adv_sd", st.adv_sd)?;
	d.set_item("keys", st.keys)?;
	d.set_item("committed", st.committed)?;
	d.set_item("changed", st.changed)?;
	d.set_item("cap", st.cap)?;
	d.set_item("capped", st.capped)?;
	Ok(d)
}

/// Greedy (deterministic-read) flights of `controller`: (returns, decisions, lost) per episode.
#[pyfunction]
#[pyo3(signature = (controller, cfg, n_episodes, seed, episode_steps = 5000, tilt_deg = None, threads = 2))]
#[allow(clippy::too_many_arguments)]
pub fn reward_write_greedy_eval(
	py: Python<'_>,
	controller: PyRef<'_, WnnController>,
	cfg: RewardGatedConfigPacked,
	n_episodes: usize,
	seed: u64,
	episode_steps: usize,
	tilt_deg: Option<f64>,
	threads: usize,
) -> PyResult<(Vec<f64>, Vec<u32>, Vec<bool>)>
{
	let tilt_rad = tilt_deg.unwrap_or(cfg.full_tilt_deg).to_radians();
	let c: &WnnController = &controller;
	let outs = py.allow_threads(|| greedy_eval_core(c, &cfg, n_episodes, seed, episode_steps, tilt_rad, threads.max(1))).map_err(verr)?;
	Ok((outs.iter().map(|o| o.ret).collect(), outs.iter().map(|o| o.decisions).collect(), outs.iter().map(|o| o.lost).collect()))
}

/// Calibration regime `self`: per-feature samples (outer = feature) of `num_episodes` flights of
/// the UNTRAINED `controller` on the run's training draws (cfg.steps_per_episode, cfg.full_tilt_deg).
#[pyfunction]
pub fn sample_self_flown_features(py: Python<'_>, controller: PyRef<'_, WnnController>, cfg: RewardGatedConfigPacked, num_episodes: usize, seed: u64) -> PyResult<Vec<Vec<f32>>>
{
	let c: &WnnController = &controller;
	py.allow_threads(|| self_flown_features_core(c, &cfg, num_episodes, seed)).map_err(verr)
}

/// The student-driven address universe: (neurons, addresses, visits), sorted by (neuron, address).
#[pyfunction]
#[pyo3(signature = (controller, cfg, num_episodes, seed, episode_steps = 5000, stop_at_loss = true, threads = 2))]
#[allow(clippy::too_many_arguments)]
pub fn record_student_addresses(
	py: Python<'_>,
	controller: PyRef<'_, WnnController>,
	cfg: RewardGatedConfigPacked,
	num_episodes: usize,
	seed: u64,
	episode_steps: usize,
	stop_at_loss: bool,
	threads: usize,
) -> PyResult<(Vec<u32>, Vec<u64>, Vec<u32>)>
{
	let c: &WnnController = &controller;
	let rows = py.allow_threads(|| student_addresses_core(c, &cfg, num_episodes, seed, episode_steps, stop_at_loss, threads.max(1))).map_err(verr)?;
	Ok((rows.iter().map(|r| r.0).collect(), rows.iter().map(|r| r.1).collect(), rows.iter().map(|r| r.2).collect()))
}
