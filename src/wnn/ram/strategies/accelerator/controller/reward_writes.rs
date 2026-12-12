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
//!     stochastic binary units). Fly `n_ics` initial conditions as antithetic TWINS (same IC,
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

use crate::controller::{AttitudeSim, StepBegin, WnnController};
use crate::dagger_train::{sim_default, validate_train_regime, RewardGatedConfigPacked};
use crate::episode_regime::{feed_live_obs, start_student_episode, AltitudeSensing};
use crate::sf_reward::{SfEpisode, SfSample, SF_RESET_THRES_M};
use pyo3::prelude::*;
use ram_core::cell_mode::CellMode;
use ram_core::counter_rng::{draw_u64, uniform};
use ram_core::neuron_memory::{BINARY, QUAD_WEIGHTED};
use ram_core::vote_share::VoteShare;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// counter_rng layer of the exploration coin (the controller.rs DIST_CH_* table: 13).
pub(crate) const DIST_CH_RW_EXPLORE: u64 = 13;
/// counter_rng layers of the trainer's per-(iteration, pair) seeds (host-side only; any value
/// distinct from the coin's).
const LAYER_IC: u64 = 0x4943;
const LAYER_COIN: u64 = 0x434e;
/// The trainer's attitude target (level, yaw 0: the tracking reference is planar) — ppo_env's.
const TARGET: [f32; 3] = [0.0; 3];

/// The reward-write trainer's exploration decode (module doc).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExploreDecode
{
	pub(crate) eps: f32,
	pub(crate) seed: u64,
}

impl ExploreDecode
{
	/// The decode's substrate: QUAD_WEIGHTED or BINARY, the antagonist topology, ε ∈ [0, 0.5].
	pub(crate) fn validate(&self, mode: u8, decode: u8) -> Result<(), String>
	{
		if mode != QUAD_WEIGHTED && mode != BINARY
		{
			return Err(format!("explore decode: memory_mode {mode} — CTRL-147 arm R is QUAD_WEIGHTED (2) or BINARY (3)"));
		}
		if decode != crate::cell_mode::DECODE_ANTAGONIST
		{
			return Err("explore decode: needs the antagonist output decode (--output-decode antagonist; BINARY forces it)".into());
		}
		if !(self.eps.is_finite() && (0.0..=0.5).contains(&self.eps))
		{
			return Err(format!("explore decode: eps {} must be in [0, 0.5]", self.eps));
		}
		Ok(())
	}

	#[inline]
	fn coin(&self, step: u32, neuron: usize) -> f32
	{
		uniform(self.seed, step as u64, 0, DIST_CH_RW_EXPLORE, neuron as u64, 0) as f32
	}

	/// Whether output neuron `neuron` (cell value `cell`) fires at decision coin index `step`.
	#[inline]
	pub(crate) fn fired(&self, cell: u8, mode: u8, step: u32, neuron: usize) -> bool
	{
		let u = self.coin(step, neuron);
		let cm = CellMode::of(mode);
		if cm.is_quad_family()
		{
			u < crate::cell_mode::cell_weight(cell, mode).clamp(self.eps, 1.0 - self.eps)
		}
		else
		{
			cm.fire_bit(cell) ^ (u < self.eps)
		}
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
	/// Per decision: the output addresses + fired bits (arm R's trace).
	Trace(&'a mut Trace),
	/// Every physical step's feature vector (calibration regime `self`).
	Features(&'a mut Vec<Vec<f32>>),
	/// Visited (neuron, address) → visits (the student-driven universe).
	Visits(&'a mut FxHashMap<(u32, u64), u32>),
}

/// One explored flight's per-decision record.
#[derive(Default)]
pub(crate) struct Trace
{
	/// decisions × num_out addresses.
	pub(crate) addrs: Vec<u64>,
	/// decisions × num_out fired bits.
	pub(crate) fired: Vec<bool>,
	/// The reward paid to each decision (a decision left unpaid by the loop's end pays 0).
	pub(crate) rewards: Vec<f32>,
}

impl Trace
{
	fn decisions(&self, num_out: usize) -> usize
	{
		self.addrs.len() / num_out.max(1)
	}
}

/// One flight's outcome.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FlightOut
{
	pub(crate) ret: f64,
	pub(crate) decisions: u32,
	pub(crate) lost: bool,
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
}

impl StudentFlight<'_>
{
	/// Fly the episode drawn from `ep_seed` (the draw: initial state, plant, reference, weather).
	pub(crate) fn fly(&self, c: &mut WnnController, ep_seed: u64, mut sink: FlightSink<'_>) -> FlightOut
	{
		let cfg = self.cfg;
		let mut sim: AttitudeSim = sim_default(cfg);
		c.set_observer_actuator_core(sim.actuator());
		let mut rng = SmallRng::seed_from_u64(ep_seed);
		let coll = start_student_episode(c, &mut sim, &mut rng, cfg, self.tilt_rad);
		let mut alt = AltitudeSensing::for_cfg(cfg);
		let mut sf = SfEpisode::new(SF_RESET_THRES_M);
		let ar = c.action_repeat_n();
		let num_out = c.num_motors() * c.levels_per_motor();
		let mut out = FlightOut::default();
		for t in 0..self.steps
		{
			if sim.is_unstable()
			{
				sf.end_unpaid();
				break;
			}
			let (gyro, accel) = sim.read_imu();
			let a = alt.sense(&sim, cfg.target_altitude);
			feed_live_obs(c, &sim, cfg, coll, a.obs);
			let pwm = match c.step_begin(gyro, accel, TARGET)
			{
				StepBegin::Hold(p) => p,
				StepBegin::Decide(feats) =>
				{
					let p = c.step_decide(gyro, feats);
					if sf.alive()
					{
						sf.decision(c.ctbr_setpoint_norm().expect("validated: CTBR controller"));
						record_decision(c, &mut sink, num_out);
					}
					p
				}
			};
			if let FlightSink::Features(cols) = &mut sink
			{
				for (f, col) in cols.iter_mut().enumerate()
				{
					col.push(c.last_feature_vector_ref()[f]);
				}
			}
			sim.step([pwm[0], pwm[1], pwm[2], pwm[3]]);
			let e = sim.ref_error_truth(cfg.target_altitude);
			let sample = SfSample {
				d: (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt(),
				up_z: crate::sf_reward::up_z(sim.quaternion()),
				yaw_rate: sim.omega_rs()[2],
				unstable: sim.is_unstable(),
				boundary: ar <= 1 || (t + 1) % ar == 0 || t + 1 == self.steps,
			};
			let was_alive = sf.alive();
			if let Some(r) = sf.post_step(sample)
			{
				if let FlightSink::Trace(tr) = &mut sink
				{
					tr.rewards.push(r);
				}
			}
			if was_alive && !sf.alive()
			{
				out.lost = true;
				if self.stop_at_loss
				{
					break;
				}
			}
		}
		if let FlightSink::Trace(tr) = &mut sink
		{
			let n = tr.decisions(num_out);
			tr.rewards.resize(n, 0.0);
		}
		let (ret, paid) = sf.result();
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
			tr.addrs.extend(c.diag_output_addresses());
			tr.fired.extend((0..num_out).map(|n| x.fired(cells[n], mode, step, n)));
		}
		FlightSink::Visits(v) =>
		{
			for (n, a) in c.diag_output_addresses().into_iter().enumerate()
			{
				*v.entry((n as u32, a)).or_insert(0) += 1;
			}
		}
		FlightSink::None | FlightSink::Features(_) => (),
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

/// Run `f(i)` for i in 0..n: sequentially on THIS thread when `threads == 1` (the teacher-call
/// counter is per thread), else on a private pool of `threads` workers. Results in index order.
fn map_indexed<T: Send>(threads: usize, n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Result<Vec<T>, String>
{
	if threads <= 1
	{
		return Ok((0..n).map(f).collect());
	}
	let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| format!("CTRL-147 thread pool: {e}"))?;
	Ok(pool.install(|| (0..n).into_par_iter().map(f).collect()))
}

/// Arm R's parameters (one iteration).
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
	fn validate(&self) -> Result<(), String>
	{
		if self.n_ics == 0 || self.n_ics > 65_536 || self.threads == 0 || self.threads > 64
		{
			return Err(format!("reward writes: n_ics {} (1..=65536), threads {} (1..=64)", self.n_ics, self.threads));
		}
		if !(self.gamma.is_finite() && (0.0..=1.0).contains(&self.gamma))
		{
			return Err(format!("reward writes: gamma {} must be in [0, 1]", self.gamma));
		}
		if self.kappa < 1 || self.w_max == 0 || !(self.w_scale.is_finite() && self.w_scale > 0.0)
		{
			return Err(format!("reward writes: kappa {} >= 1, w_max {} >= 1, w_scale {} > 0", self.kappa, self.w_max, self.w_scale));
		}
		if !(self.write_cap.is_finite() && self.write_cap > 0.0 && self.write_cap <= 1.0)
		{
			return Err(format!("reward writes: write_cap {} must be in (0, 1]", self.write_cap));
		}
		if !(self.tilt_rad.is_finite() && self.tilt_rad >= 0.0)
		{
			return Err("reward writes: tilt must be finite and >= 0".into());
		}
		Ok(())
	}

	/// The episode draw seed of pair `i` (both twins).
	fn ic_seed(&self, i: usize) -> u64
	{
		draw_u64(self.seed, self.iteration, i as u64, LAYER_IC, 0, 0)
	}

	/// The exploration coin seed of pair `i`, twin `k`.
	fn coin_seed(&self, i: usize, k: usize) -> u64
	{
		draw_u64(self.seed, self.iteration, i as u64, LAYER_COIN, k as u64, 0)
	}
}

/// One iteration's statistics.
#[derive(Clone, Debug, Default)]
pub(crate) struct RwStats
{
	pub(crate) mean_return: f64,
	pub(crate) mean_decisions: f64,
	pub(crate) lost_frac: f64,
	pub(crate) adv_sd: f64,
	pub(crate) keys: usize,
	pub(crate) committed: usize,
	pub(crate) changed: usize,
	/// D8: changes the cap allowed / changes it withheld.
	pub(crate) cap: usize,
	pub(crate) capped: usize,
}

/// Discounted returns of one reward sequence (a loss already ended it).
pub(crate) fn discounted_returns(r: &[f32], gamma: f64) -> Vec<f64>
{
	let mut g = vec![0.0f64; r.len()];
	let mut acc = 0.0f64;
	for t in (0..r.len()).rev()
	{
		acc = r[t] as f64 + gamma * acc;
		g[t] = acc;
	}
	g
}

/// The twin advantages of one pair: A_a[t] = G_a[t] − G_b[t] (0 past the twin's end), and back.
pub(crate) fn twin_advantages(ga: &[f64], gb: &[f64]) -> (Vec<f64>, Vec<f64>)
{
	let at = |g: &[f64], t: usize| g.get(t).copied().unwrap_or(0.0);
	(
		(0..ga.len()).map(|t| ga[t] - at(gb, t)).collect(),
		(0..gb.len()).map(|t| gb[t] - at(ga, t)).collect(),
	)
}

/// The integer vote weight of a normalised advantage.
#[inline]
pub(crate) fn vote_weight(a_norm: f64, w_scale: f64, w_max: u32) -> u32
{
	(w_scale * a_norm.abs()).round().clamp(0.0, w_max as f64) as u32
}

/// Tally one trace into `tally` (signed integer sums — order-independent).
pub(crate) fn tally_trace(tally: &mut FxHashMap<(u32, u64), i64>, tr: &Trace, adv: &[f64], sd: f64, p: &RwParams, num_out: usize)
{
	for (t, &a) in adv.iter().enumerate()
	{
		let w = vote_weight(a / sd, p.w_scale, p.w_max);
		let row = t * num_out;
		for n in 0..num_out
		{
			// D8: every VISITED cell is a key (a zero-weight visit adds 0), so tally.len() = cells visited.
			let e = tally.entry((n as u32, tr.addrs[row + n])).or_insert(0);
			if w > 0
			{
				let toward = tr.fired[row + n] ^ (a < 0.0);
				*e += VoteShare::MAJORITY.delta(toward, w) as i64;
			}
		}
	}
}

/// The commit of one tallied cell (None = below the hysteresis κ, unchanged).
#[inline]
pub(crate) fn committed_cell(cell: u8, net: i64, kappa: i64, mode: u8) -> Option<u8>
{
	if net.abs() < kappa
	{
		return None;
	}
	let cm = CellMode::of(mode);
	Some(if cm.is_quad_family() { ram_core::cell_write::quad_step(cell, net > 0) } else if net > 0 { cm.true_cell() } else { cm.false_cell() })
}

/// D8: the write cap of an iteration that visited `visited` cells — floor(cap · visited) changes.
#[inline]
pub(crate) fn write_cap_cells(visited: usize, cap: f64) -> usize
{
	(cap * visited as f64).floor() as usize
}

/// The commit plan of a tally against the current cells `read(n, addr)`: the changes to make, the
/// cells at/above κ, and how many changes the D8 cap withheld. When the cap binds the kept changes
/// are the largest |tally| first, ties by (neuron, address) ascending — a pure function of the
/// tally (an integer sum), so the thread count and the pair order cannot move it.
pub(crate) fn commit_plan(
	tally: &FxHashMap<(u32, u64), i64>,
	read: impl Fn(u32, u64) -> u8,
	kappa: i64,
	mode: u8,
	cap: usize,
) -> (Vec<(u32, u64, u8)>, usize, usize)
{
	let mut committed = 0usize;
	let mut changes: Vec<(i64, u32, u64, u8)> = Vec::new();
	for (&(n, addr), &net) in tally
	{
		let cur = read(n, addr);
		if let Some(v) = committed_cell(cur, net, kappa, mode)
		{
			committed += 1;
			if v != cur
			{
				changes.push((net.abs(), n, addr, v));
			}
		}
	}
	changes.sort_unstable_by(|a, b| b.0.cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
	let withheld = changes.len().saturating_sub(cap);
	changes.truncate(cap);
	(changes.into_iter().map(|(_, n, a, v)| (n, a, v)).collect(), committed, withheld)
}

/// Commit the tally into `c`'s output layer under κ and the D8 cap (`write_cap` of the visited
/// cells): (cells committed, cells changed, the cap, changes withheld).
pub(crate) fn commit_tally(c: &WnnController, tally: &FxHashMap<(u32, u64), i64>, kappa: i64, write_cap: f64) -> (usize, usize, usize, usize)
{
	let cap = write_cap_cells(tally.len(), write_cap);
	let (plan, committed, withheld) = commit_plan(tally, |n, a| c.output_cell_or_default(n as usize, a), kappa, c.memory_mode_u8(), cap);
	for &(n, addr, v) in &plan
	{
		c.write_output_cell_internal(n as usize, addr, v);
	}
	(committed, plan.len(), cap, withheld)
}

/// Arm R, one iteration (module doc). `c` is read by the rollout clones and written at the commit.
pub(crate) fn reward_write_iteration_core(c: &WnnController, cfg: &RewardGatedConfigPacked, p: &RwParams) -> Result<RwStats, String>
{
	p.validate()?;
	if c.state_neurons_pub() != 0
	{
		return Err("reward writes: v1 trains the OUTPUT layer only (sn = 0); state cells would need their own coin (design §4)".into());
	}
	ExploreDecode { eps: p.eps, seed: 0 }.validate(c.memory_mode_u8(), c.output_decode_u8())?;
	let free = teacher_free_regime(c, cfg, p.steps)?;
	let flight = StudentFlight { cfg: &free, tilt_rad: p.tilt_rad, steps: p.steps, stop_at_loss: true };
	let num_out = c.num_motors() * c.levels_per_motor();
	// 1. Fly the twins (each a fresh clone of the frozen memory).
	let flights = map_indexed(p.threads, p.n_ics * 2, |j| {
		let (i, k) = (j / 2, j % 2);
		let mut cc = c.clone();
		cc.set_explore(Some(ExploreDecode { eps: p.eps, seed: p.coin_seed(i, k) })).expect("validated above");
		let mut tr = Trace::default();
		let out = flight.fly(&mut cc, p.ic_seed(i), FlightSink::Trace(&mut tr));
		(out, tr)
	})?;
	// 2. Returns and twin advantages; the batch SD.
	let returns: Vec<Vec<f64>> = flights.iter().map(|(_, tr)| discounted_returns(&tr.rewards, p.gamma)).collect();
	let mut advs: Vec<Vec<f64>> = vec![Vec::new(); flights.len()];
	for i in 0..p.n_ics
	{
		let (a, b) = twin_advantages(&returns[2 * i], &returns[2 * i + 1]);
		advs[2 * i] = a;
		advs[2 * i + 1] = b;
	}
	let all: Vec<f64> = advs.iter().flatten().copied().collect();
	let n = all.len().max(1) as f64;
	let mean = all.iter().sum::<f64>() / n;
	let sd = (all.iter().map(|a| (a - mean) * (a - mean)).sum::<f64>() / n).sqrt();
	let mut stats = RwStats {
		mean_return: flights.iter().map(|(o, _)| o.ret).sum::<f64>() / flights.len() as f64,
		mean_decisions: flights.iter().map(|(o, _)| o.decisions as f64).sum::<f64>() / flights.len() as f64,
		lost_frac: flights.iter().filter(|(o, _)| o.lost).count() as f64 / flights.len() as f64,
		adv_sd: sd,
		..RwStats::default()
	};
	if !(sd > 1e-12)
	{
		return Ok(stats); // zero advantage everywhere: nothing to learn, the memory is unchanged
	}
	// 3. Tally (per-flight maps, merged by integer addition — order-independent).
	let parts = map_indexed(p.threads, flights.len(), |j| {
		let mut m = FxHashMap::default();
		tally_trace(&mut m, &flights[j].1, &advs[j], sd, p, num_out);
		m
	})?;
	let mut tally: FxHashMap<(u32, u64), i64> = FxHashMap::default();
	for m in parts
	{
		for (k, v) in m
		{
			*tally.entry(k).or_insert(0) += v;
		}
	}
	stats.keys = tally.len();
	// 4. Commit once, under the hysteresis κ and the D8 write cap.
	let (committed, changed, cap, capped) = commit_tally(c, &tally, p.kappa, p.write_cap);
	stats.committed = committed;
	stats.changed = changed;
	stats.cap = cap;
	stats.capped = capped;
	Ok(stats)
}

/// Greedy evaluation: `n` flights on seeds derived from `seed` (fixed ⇒ common random numbers
/// across iterations). Returns one FlightOut per episode.
pub(crate) fn greedy_eval_core(c: &WnnController, cfg: &RewardGatedConfigPacked, n: usize, seed: u64, steps: usize, tilt_rad: f64, threads: usize) -> Result<Vec<FlightOut>, String>
{
	let free = teacher_free_regime(c, cfg, steps)?;
	let flight = StudentFlight { cfg: &free, tilt_rad, steps, stop_at_loss: true };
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
	let flight = StudentFlight { cfg: &free, tilt_rad: free.full_tilt_deg.to_radians(), steps: free.steps_per_episode, stop_at_loss: false };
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
	let flight = StudentFlight { cfg: &free, tilt_rad: free.full_tilt_deg.to_radians(), steps, stop_at_loss };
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
