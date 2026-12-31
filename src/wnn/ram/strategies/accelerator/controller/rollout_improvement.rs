//! CTRL-170 route 1 (ABI 103): ROLLOUT POLICY IMPROVEMENT, written through the DAgger write path —
//! "the student is its own teacher" (docs/ctrl170_teacher_free_design.md Rank 1; prereg
//! docs/ctrl170_prereg.md). One round, over the FROZEN memory:
//!
//!   1. per branch point i (in parallel; every draw keyed by i, so the thread count cannot move it) the
//!      student flies its TRAIN draw greedily (StudentFlight: the teacher-free episode, SimpleFlight's
//!      return), and a decision t* is drawn uniformly among the decisions it flew: a STUDENT-VISITED
//!      state. The flight is replayed to t* and snapshotted (FlightState + the controller: the
//!      simulator, the altitude sensing, the return rule, the controller's integrators and delta
//!      accumulator — AttitudeSim is Clone, its noise a counter RNG, so a clone is a common-random-
//!      numbers twin);
//!   2. one bank b is drawn; three branches k ∈ {0, −1, +1} hold b's raw decode at u_b + δ·k for W
//!      decisions (bank_perturb.rs `Hold`) and fly on greedily for H decisions (or to the end: a loss
//!      inside H is the strongest signal). R_k = the rewards paid over the branch. With K_draw = 2 the
//!      three branches fly a second future (the per-step noise re-keyed, the same key for all three);
//!   3. the label (self_rollout_label.rs): bank b at u_b + δ·argmax_k R_k when that k ≠ 0 beats k = 0
//!      by more than ε_R in every draw and the draws agree; ties keep the current action;
//!   4. then, in POINT ORDER (sequential, so deterministic), each label is written at the branch
//!      state's output addresses through THE DAgger output writer (output_visit_write.rs): the mode's
//!      nudge toward the antagonist target of the label, or — given a vote share (BINARY / TERNARY /
//!      PLN) — one CTRL-46 vote round committed at the end. Labels are written only from the current
//!      round (no cross-round tally: the stale-label risk of the design is closed by construction).
//!
//! The label source is NOT a teacher: no `Teacher` is built anywhere on this path (teacher_guard
//! counts 0; the regime is teacher_guard::teacher_free, so a stray teacher call would panic).
//! Stated assumption (design Rank 1 "Sim resets"): the trainer restores simulator states.

use crate::heading_term::HeadingTerm;
use crate::bank_perturb::BankPerturb;
use crate::controller::WnnController;
use crate::dagger_train::RewardGatedConfigPacked;
use crate::reward_writes::{checked_output_trainer, teacher_free_regime, FlightOut, FlightSink, FlightState, RwParams, StudentFlight};
use crate::rpi_params::RpiParams;
use crate::self_rollout_label::SelfRolloutLabel;
use pyo3::prelude::*;
use ram_core::learn::map_indexed;

/// The branch order: k = 0 first (ties keep the current action), then −1, then +1.
const BRANCH_K: [i8; 3] = [0, -1, 1];

/// One branch point's outcome.
#[derive(Clone, Debug, Default)]
pub(crate) struct RpiPoint
{
	/// The greedy pass (the round's free learning-curve sample on fresh TRAIN draws).
	pub(crate) greedy: FlightOut,
	/// The label verdict (None: the greedy flight paid no decision, or the replay misaligned).
	pub(crate) label: Option<SelfRolloutLabel>,
	/// Decisions flown for this point (greedy pass + replay + branches).
	pub(crate) decisions: u64,
}

/// One round's statistics.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RpiStats
{
	pub(crate) points: usize,
	/// Points with a branch state (the greedy flight paid ≥ 1 decision and the replay aligned).
	pub(crate) branched: usize,
	/// Points that produced a label.
	pub(crate) labels: usize,
	/// Points whose FIRST draw alone would label (best k ≠ 0 above the dead band).
	pub(crate) improved_first: usize,
	/// Of those (K_draw = 2), the points whose second draw agreed (same k, above the dead band).
	pub(crate) agree: usize,
	pub(crate) cells_changed: usize,
	/// Mean first-draw gain R_best − R_0 over the labels.
	pub(crate) mean_gain: f64,
	pub(crate) greedy_return: f64,
	pub(crate) greedy_decisions: f64,
	pub(crate) greedy_lost: f64,
	pub(crate) decisions_flown: u64,
}

impl RpiStats
{
	/// The label sign agreement across the two CRN draws (NaN without a first-draw improvement).
	pub(crate) fn agreement(&self) -> f64
	{
		if self.improved_first == 0
		{
			return f64::NAN;
		}
		self.agree as f64 / self.improved_first as f64
	}

	/// The label acceptance rate over the branched points.
	pub(crate) fn acceptance(&self) -> f64
	{
		self.labels as f64 / self.branched.max(1) as f64
	}
}

/// The greedy pass of point `i`: its outcome and paid decisions.
fn greedy_pass(c: &WnnController, flight: &StudentFlight<'_>, ep: u64) -> (FlightOut, u32)
{
	let mut cc = c.clone();
	let mut st = flight.start(&mut cc, ep);
	let mut sink = FlightSink::None;
	let mut decisions = 0u32;
	while let Some(d) = st.advance(flight, &mut cc, &mut sink)
	{
		decisions += d as u32;
	}
	(st.finish(&mut sink), decisions)
}

/// The flight replayed to the physical step of decision `t_star` (decisions every `ar` steps from 0),
/// or None when it ended first.
pub(crate) fn replay_to(c: &WnnController, flight: &StudentFlight<'_>, ep: u64, t_star: u32) -> Option<(FlightState, WnnController)>
{
	let mut cc = c.clone();
	let mut st = flight.start(&mut cc, ep);
	let target = t_star as usize * cc.action_repeat_n().max(1);
	let mut sink = FlightSink::None;
	while st.step_index() < target
	{
		st.advance(flight, &mut cc, &mut sink)?;
	}
	Some((st, cc))
}

/// One branch from the snapshot: (R_k, the branch-state addresses and greedy decodes when `capture`,
/// decisions flown), or None when the snapshot's next step is not a paid decision (misaligned).
#[allow(clippy::type_complexity)]
pub(crate) fn branch(snap: &(FlightState, WnnController), flight: &StudentFlight<'_>, p: &RpiParams, bank: usize, k: i8, noise: Option<u64>, capture: bool) -> Option<(f64, Option<(Vec<u64>, Vec<f32>)>, u64)>
{
	let (mut st, mut cc) = (snap.0.clone(), snap.1.clone());
	if let Some(seed) = noise
	{
		st.sim.reseed_step_noise(seed);
	}
	let ar = cc.action_repeat_n().max(1);
	if k != 0
	{
		let from = cc.decode_step_now();
		let hold = BankPerturb::Hold { bank, offset: p.delta * k as f32, from, until: from + (p.hold * ar) as u32 };
		cc.set_bank_perturb(Some(hold)).expect("validated by the round");
	}
	let mut rewards: Vec<f32> = Vec::new();
	let mut sink = FlightSink::Rewards(&mut rewards);
	if st.advance(flight, &mut cc, &mut sink) != Some(true)
	{
		return None;
	}
	let seen = capture.then(|| (cc.diag_output_addresses(), (0..cc.num_motors()).map(|m| cc.greedy_bank_decode(m)).collect()));
	let end = st.step_index() - 1 + p.horizon * ar;
	let mut decisions = 1u64;
	while st.step_index() < end
	{
		match st.advance(flight, &mut cc, &mut sink)
		{
			Some(d) => decisions += d as u64,
			None => break,
		}
	}
	Some((rewards.iter().map(|&r| r as f64).sum(), seen, decisions))
}

/// Branch point `i` (module doc steps 1-3) on the frozen `c`.
pub(crate) fn rpi_point(c: &WnnController, flight: &StudentFlight<'_>, p: &RpiParams, i: usize) -> RpiPoint
{
	let ep = p.episode_seed(i);
	let (greedy, d) = greedy_pass(c, flight, ep);
	let mut out = RpiPoint { greedy, label: None, decisions: d as u64 };
	if d == 0
	{
		return out;
	}
	let t_star = p.branch_decision(i, d);
	let bank = p.branch_bank(i, c.num_motors());
	let Some(snap) = replay_to(c, flight, ep, t_star) else { return out };
	out.decisions += t_star as u64;
	let mut label = SelfRolloutLabel { bank, ..SelfRolloutLabel::default() };
	for draw in 0..p.draws
	{
		let noise = (draw == 1).then(|| p.noise_seed(i));
		let mut r = [0.0f64; 3];
		for (j, &k) in BRANCH_K.iter().enumerate()
		{
			let Some((ret, seen, dec)) = branch(&snap, flight, p, bank, k, noise, draw == 0 && k == 0) else { return out };
			r[j] = ret;
			out.decisions += dec;
			if let Some((addrs, decode)) = seen
			{
				label.addrs = addrs;
				label.decode = decode;
			}
		}
		let mut bj = 0usize;
		for j in 1..3
		{
			if r[j] > r[bj]
			{
				bj = j;
			}
		}
		label.draw_best.push(BRANCH_K[bj]);
		label.gain.push(r[bj] - r[0]);
	}
	let first = label.draw_best[0];
	let ok = first != 0 && label.draw_best.iter().zip(&label.gain).all(|(&k, &g)| k == first && g > p.dead_band);
	label.best_k = if ok { first } else { 0 };
	out.label = Some(label);
	out
}

/// The checks of a round on `c` (route 1 trains the OUTPUT layer of a CTBR antagonist controller).
fn checked_round(c: &WnnController, p: &RpiParams) -> Result<(), String>
{
	p.validate()?;
	let as_rw = RwParams { iteration: p.round, seed: p.seed, n_ics: 1, eps: 0.0, gamma: 0.99, kappa: 1, w_scale: 1.0, w_max: 1, write_cap: 1.0, steps: p.steps, tilt_rad: p.tilt_rad, threads: p.threads };
	checked_output_trainer(c, &as_rw)?;
	if c.output_decode_u8() != ram_core::bank_decode::DECODE_ANTAGONIST
	{
		return Err("rollout improvement: needs the antagonist output decode (labels are antagonist targets)".into());
	}
	if (p.delta * c.levels_per_motor() as f32) < 1.0
	{
		return Err(format!("rollout improvement: delta {} is below one decode step (1 / {} levels): the label would not move the target", p.delta, c.levels_per_motor()));
	}
	c.clone().set_bank_perturb(Some(BankPerturb::Hold { bank: 0, offset: p.delta, from: 0, until: 1 }))
}

/// One round (module doc) on `c`, written in place. `vote` = the CTRL-46 vote share for the 2-state
/// modes (None = the mode's nudge, the only QUAD writer).
pub(crate) fn rollout_improvement_round_core(c: &mut WnnController, cfg: &RewardGatedConfigPacked, p: &RpiParams, vote: Option<ram_core::vote_share::VoteShare>) -> Result<RpiStats, String>
{
	checked_round(c, p)?;
	let free = teacher_free_regime(c, cfg, p.steps)?;
	let flight = StudentFlight { cfg: &free, tilt_rad: p.tilt_rad, steps: p.steps, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None };
	let frozen: &WnnController = c;
	let pts = map_indexed(p.threads, p.points, |i| rpi_point(frozen, &flight, p, i))?;
	let mut st = round_stats(&pts, p);
	if let Some(share) = vote
	{
		c.vote_begin_round(share)?;
	}
	for l in pts.iter().filter_map(|pt| pt.label.as_ref()).filter(|l| l.is_label())
	{
		st.cells_changed += c.write_output_label(&l.addrs, &l.target(p.delta), &l.banks(p.write_all_banks));
	}
	if vote.is_some()
	{
		st.cells_changed += c.vote_commit_round().1;
	}
	Ok(st)
}

/// The round's statistics over its points (the write count is added by the caller).
fn round_stats(pts: &[RpiPoint], p: &RpiParams) -> RpiStats
{
	let n = pts.len().max(1) as f64;
	let mut st = RpiStats {
		points: pts.len(),
		greedy_return: pts.iter().map(|x| x.greedy.ret).sum::<f64>() / n,
		greedy_decisions: pts.iter().map(|x| x.greedy.decisions as f64).sum::<f64>() / n,
		greedy_lost: pts.iter().filter(|x| x.greedy.lost).count() as f64 / n,
		decisions_flown: pts.iter().map(|x| x.decisions).sum(),
		..RpiStats::default()
	};
	let mut gain = 0.0;
	for l in pts.iter().filter_map(|x| x.label.as_ref())
	{
		st.branched += 1;
		let first = l.draw_best[0] != 0 && l.gain[0] > p.dead_band;
		st.improved_first += first as usize;
		st.agree += (first && l.draw_best.len() == 2 && l.draw_best[1] == l.draw_best[0] && l.gain[1] > p.dead_band) as usize;
		if l.is_label()
		{
			st.labels += 1;
			gain += l.gain[0];
		}
	}
	st.mean_gain = gain / st.labels.max(1) as f64;
	st
}

// ---------------------------------------------------------------------------------------------
// PyO3 surface (registered in lib.rs). Python orchestrates (wnn/control/rollout_improvement_trainer.py).
// ---------------------------------------------------------------------------------------------

/// ROUTE 1: one rollout-policy-improvement round on `controller` (its output cells are written in
/// place). Returns a dict of the round's statistics (round_* = the greedy passes of the round's own fresh draws).
#[pyfunction]
#[pyo3(signature = (controller, cfg, round, seed, points = 2000, delta = 0.0625, hold = 10, horizon = 50, draws = 2, dead_band = 0.0, episode_steps = 5000, tilt_deg = None, threads = 2, write_all_banks = false, vote_share = None))]
#[allow(clippy::too_many_arguments)]
pub fn rollout_improvement_round<'py>(
	py: Python<'py>,
	mut controller: PyRefMut<'py, WnnController>,
	cfg: RewardGatedConfigPacked,
	round: u64,
	seed: u64,
	points: usize,
	delta: f32,
	hold: usize,
	horizon: usize,
	draws: usize,
	dead_band: f64,
	episode_steps: usize,
	tilt_deg: Option<f64>,
	threads: usize,
	write_all_banks: bool,
	vote_share: Option<f64>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>>
{
	let verr = pyo3::exceptions::PyValueError::new_err;
	let tilt_rad = tilt_deg.unwrap_or(cfg.full_tilt_deg).to_radians();
	let p = RpiParams { round, seed, points, delta, hold, horizon, draws, dead_band, steps: episode_steps, tilt_rad, threads, write_all_banks };
	let vote = vote_share.map(ram_core::vote_share::VoteShare::from_theta).transpose().map_err(verr)?;
	let c: &mut WnnController = &mut controller;
	let st = py.allow_threads(|| rollout_improvement_round_core(c, &cfg, &p, vote)).map_err(verr)?;
	let d = pyo3::types::PyDict::new(py);
	d.set_item("points", st.points)?;
	d.set_item("branched", st.branched)?;
	d.set_item("labels", st.labels)?;
	d.set_item("acceptance", st.acceptance())?;
	d.set_item("improved_first", st.improved_first)?;
	d.set_item("agree", st.agree)?;
	d.set_item("agreement", st.agreement())?;
	d.set_item("cells_changed", st.cells_changed)?;
	d.set_item("mean_gain", st.mean_gain)?;
	d.set_item("round_return", st.greedy_return)?;
	d.set_item("round_decisions", st.greedy_decisions)?;
	d.set_item("round_lost", st.greedy_lost)?;
	d.set_item("decisions_flown", st.decisions_flown)?;
	Ok(d)
}
