//! CTRL-147 (ABI 91): SimpleFlight's CODE reward as ONE shared definition — the per-decision
//! reward (moved verbatim from ppo_env.rs, where CTRL-110 introduced it for the PPO rival) and
//! the per-episode RETURN rule every consumer accumulates it by:
//!   * ppo_env.rs (the PPO rival's env: per decision, to Python),
//!   * cpu_score.rs (opt-in `sf_out`: the scorer's per-controller return, measurement only),
//!   * controller_rollout.metal (FC_SF_REWARD(15): the GPU twin, measurement only),
//!   * reward_writes.rs (the teacher-free trainer's traced rollouts and its greedy evaluation).
//!
//! REWARD (thu-uav/SimpleFlight @ f5ae8fc3, see the ppo_env.rs module doc for every citation):
//!   r = r_pos + r_pos·(r_up + r_spin) + r_smooth
//!   r_pos = 5·exp(−d), r_up = 0.5/(1 + tiltage²), r_spin = 0.5/(1 + spin²), spin = ω_z²,
//!   r_smooth = 2·exp(−‖a_t − a_{t−1}‖₂), not on the episode's first decision.
//!
//! THE RETURN RULE (SfEpisode), stated once — it is exactly the PPO env's episode:
//!   * one reward per DECISION, measured at the state where that decision's interval ENDS: the
//!     post-step state of the last physical step before the next decision, or of the step that
//!     ended the episode (ppo_env: `advance` runs to the next decision, then `reward()`);
//!   * the episode ENDS (and later decisions earn nothing) at the first post-step state with
//!     d non-finite, d > crash_m (SimpleFlight reset_thres = 1 m) or the sim unstable — that
//!     terminal decision is STILL paid (track.py computes it before `done`);
//!   * the time limit truncates (the last decision is paid at the final state, no bootstrap);
//!   * a non-finite reward pays 0.
//! The scorers fly their episodes on regardless (every other metric reads the whole episode):
//! the return is MEASUREMENT ONLY and never feeds back.

use crate::heading_term::HeadingTerm;
use crate::lean_term::LeanTerm;
use crate::near_term::NearTerm;
use crate::rate_term::RateTerm;

/// SimpleFlight's code reward constants (see the ppo_env.rs module doc for each citation).
/// reward_distance_scale (track.py L479; Track.yaml L56).
pub(crate) const SF_DISTANCE_SCALE: f32 = 5.0;
/// reward_up_weight (track.py L483; Track.yaml L32); the 0.5 is track.py L483's literal.
pub(crate) const SF_UP_WEIGHT: f32 = 1.0;
/// reward_spin_weight (track.py L506; Track.yaml L34); the 0.5 is track.py L506's literal.
pub(crate) const SF_SPIN_WEIGHT: f32 = 1.0;
/// reward_action_smoothness weight = min(init 2.0 + lr·count, max 2.0) = 2.0 (track.py L490; Track.yaml L48-50).
pub(crate) const SF_SMOOTH_WEIGHT: f32 = 2.0;
/// reset_thres (track.py L536; Track.yaml L20) — also our D7 loss-of-track distance.
/// Metal twin: controller_rollout.metal SF_RESET_THRES_M.
pub(crate) const SF_RESET_THRES_M: f32 = 1.0;
/// Floats per controller of the scorers' `sf_out` record: [Σ episode return, Σ decisions paid,
/// episodes].
pub(crate) const SF_FLOATS: usize = 3;
/// Floats per (genome, episode) of the Metal kernel's SF region: [return, decisions paid].
pub(crate) const SF_KERNEL_SLOTS: usize = 2;

/// SimpleFlight's per-decision code reward (track.py L473-515) from the state it reads:
/// `d` = 3-D distance to the reference (m), `up_z` = world z of the body z axis, `yaw_rate` = body z
/// rate (rad/s), `du` = ‖a_t − a_{t−1}‖₂, `first` = the episode's first decision (no smoothness term).
pub(crate) fn sf_reward(d: f32, up_z: f32, yaw_rate: f32, du: f32, first: bool) -> f32
{
	// CTRL-173 (ABI 114): the det exp (ram_core::det_math ↔ common.metal wnn_det_exp).
	let r_pos = SF_DISTANCE_SCALE * ram_core::det_math::exp_det(-d);
	let tiltage = (1.0 - up_z).abs();
	let r_up = SF_UP_WEIGHT * 0.5 / (1.0 + tiltage * tiltage);
	let spin = yaw_rate * yaw_rate;
	let r_spin = SF_SPIN_WEIGHT * 0.5 / (1.0 + spin * spin);
	let r_smooth = if first { 0.0 } else { SF_SMOOTH_WEIGHT * ram_core::det_math::exp_det(-du) };
	r_pos + r_pos * (r_up + r_spin) + r_smooth
}

/// CTRL-170 heading arm (23/12/2026, OPT-IN, training reward only): the term SimpleFlight's reward does not have.
/// `weight` · e^{−|ψ|}, gated by the position term like r_up and r_spin (ψ = the heading error in rad, the target heading
/// is 0): the same e^{−x} shape as the position term, so at weight 1 near the setpoint 0.17 rad (10°) of heading costs
/// about what 0.1 m of position costs. CTRL-194: `HeadingTerm` may carry the half-anchored curve instead of e^{−|ψ|}. Added to `sf_reward`, never inside it: the scorers' `sf_out` stays SimpleFlight's.
pub(crate) fn heading_reward(d: f32, heading: f32, term: &HeadingTerm) -> f32
{
	SF_DISTANCE_SCALE * ram_core::det_math::exp_det(-d) * term.weight * term.utility(heading)
}

/// CTRL-185 (26/12/2026, OPT-IN, training reward only): pay for a low roll/pitch rate, which SimpleFlight's reward does not
/// have. `weight` · 2^(−rate / half), gated by the position term like `heading_reward` (`rate` = `RateTerm::measure`, rad/s: ω_rp, the
/// norm of the TRUE body roll and pitch rates, or CTRL-187's distance from the rate the path needs; the curve is the GA fitness's, ram_core half_life_shape.rs). A bounded utility, never a
/// cost: a crash never earns more than flying on. Added to `sf_reward`, never inside it. A non-finite rate earns nothing.
pub(crate) fn rate_reward(d: f32, rate: f32, term: &RateTerm) -> f32
{
	if !rate.is_finite()
	{
		return 0.0;
	}
	SF_DISTANCE_SCALE * ram_core::det_math::exp_det(-d) * term.weight * term.curve.utility(rate)
}

/// CTRL-209 (28/12/2026, OPT-IN, training reward only): pay for the last centimetres, where the position term is nearly flat.
/// `weight` · 2^(−d / half), under the position term like `heading_reward` (`d` = the TRUE 3-D distance to the path, m; the curve is the GA
/// fitness's, ram_core half_life_shape.rs). In [0, 5·weight], never a cost: a crash never earns more than flying on. Added to `sf_reward`,
/// never inside it. A non-finite distance earns nothing.
pub(crate) fn near_reward(d: f32, term: &NearTerm) -> f32
{
	if !d.is_finite()
	{
		return 0.0;
	}
	SF_DISTANCE_SCALE * ram_core::det_math::exp_det(-d) * term.weight * term.curve.utility(d)
}

/// CTRL-227 (31/12/2026, OPT-IN, training reward only): pay for the lean the path needs, which no other term does.
/// `weight` · 2^(−lean / half), gated by the position term like `heading_reward` (`lean` = `LeanTerm::measure`, rad). In [0, 5·weight], never a
/// cost: a crash never earns more than flying on. Added to `sf_reward`, never inside it. A non-finite angle earns nothing.
pub(crate) fn lean_reward(d: f32, lean: f32, term: &LeanTerm) -> f32
{
	if !lean.is_finite()
	{
		return 0.0;
	}
	SF_DISTANCE_SCALE * ram_core::det_math::exp_det(-d) * term.weight * term.curve.utility(lean)
}

/// ω_rp: the norm of the body roll and pitch rates (rad/s).
#[inline]
pub(crate) fn roll_pitch_rate(omega: [f32; 3]) -> f32
{
	(omega[0] * omega[0] + omega[1] * omega[1]).sqrt()
}

/// The heading (yaw, rad, in (−π, π]) of a (w, x, y, z) quaternion.
#[inline]
pub(crate) fn heading(q: [f32; 4]) -> f32
{
	let [w, x, y, z] = q;
	ram_core::det_math::atan2_det(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
}

/// World z of the body z axis of a (w, x, y, z) quaternion (OmniDrones drone.up[..., 2]).
#[inline]
pub(crate) fn up_z(q: [f32; 4]) -> f32
{
	let [_, x, y, _] = q;
	1.0 - 2.0 * (x * x + y * y)
}

/// ‖a − b‖₂ of two normalised CTBR setpoints (the smoothness term's operand).
#[inline]
pub(crate) fn action_change(a: [f32; 4], b: [f32; 4]) -> f32
{
	a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()
}

/// What one post-step sample reads (the TRUE state; the scorer's own operands).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SfSample
{
	/// 3-D distance of the true position from the reference row (or the hold setpoint), m.
	pub(crate) d: f32,
	pub(crate) up_z: f32,
	/// Body z rate (rad/s).
	pub(crate) yaw_rate: f32,
	/// The heading error (rad); read only by the CTRL-170 heading arm (0 = not measured).
	pub(crate) heading: f32,
	/// `RateTerm::measure` (rad/s); read only by the CTRL-185 rate term (0 = not measured).
	pub(crate) rp_rate: f32,
	/// `LeanTerm::measure` (rad); read only by the CTRL-227 lean term (0 = not measured).
	pub(crate) lean: f32,
	/// The sim's own instability verdict on this post-step state.
	pub(crate) unstable: bool,
	/// The next physical step is a decision, or this was the episode's last step.
	pub(crate) boundary: bool,
}

/// One episode's return under THE RETURN RULE (module doc).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SfEpisode
{
	crash_m: f32,
	/// CTRL-170 heading arm: the heading term; OFF = SimpleFlight's reward, bit-identical.
	heading: HeadingTerm,
	/// CTRL-185: the rate term; None = no term, bit-identical.
	rate: Option<RateTerm>,
	/// CTRL-209: the near-path term; None = no term, bit-identical.
	near: Option<NearTerm>,
	/// CTRL-227: the lean term; None = no term, bit-identical.
	lean: Option<LeanTerm>,
	// CTRL-173 (ABI 114): f32, the kernel's sf_ret (the episode return was f64 on the CPU only).
	ret: f32,
	paid: u32,
	alive: bool,
	pending: bool,
	pending_first: bool,
	du: f32,
	u_prev: [f32; 4],
}

impl SfEpisode
{
	pub(crate) fn new(crash_m: f32) -> Self
	{
		SfEpisode::with_terms(crash_m, HeadingTerm::OFF, None, None, None)
	}

	/// The episode of a training reward with the opt-in terms (`heading_reward`, `rate_reward`, `near_reward`, `lean_reward`);
	/// OFF and None = `new`.
	pub(crate) fn with_terms(crash_m: f32, heading: HeadingTerm, rate: Option<RateTerm>, near: Option<NearTerm>, lean: Option<LeanTerm>) -> Self
	{
		SfEpisode { crash_m, heading, rate, near, lean, ret: 0.0, paid: 0, alive: true, pending: false, pending_first: false, du: 0.0, u_prev: [0.0; 4] }
	}

	/// A decision with normalised setpoint `u` (ctbr_setpoint_norm) was just made.
	#[inline]
	pub(crate) fn decision(&mut self, u: [f32; 4])
	{
		if !self.alive
		{
			return;
		}
		self.pending_first = self.paid == 0;
		self.du = action_change(u, self.u_prev);
		self.u_prev = u;
		self.pending = true;
	}

	/// One post-step sample; returns the reward paid on it (None when nothing is due).
	#[inline]
	pub(crate) fn post_step(&mut self, s: SfSample) -> Option<f32>
	{
		if !self.alive
		{
			return None;
		}
		let lost = !s.d.is_finite() || s.d > self.crash_m || s.unstable;
		if lost
		{
			self.alive = false;
		}
		if !(self.pending && (lost || s.boundary))
		{
			return None;
		}
		let r = sf_reward(s.d, s.up_z, s.yaw_rate, self.du, self.pending_first);
		let r = if self.heading.on() { r + heading_reward(s.d, s.heading, &self.heading) } else { r };
		let r = match &self.rate { Some(t) => r + rate_reward(s.d, s.rp_rate, t), None => r };
		let r = match &self.near { Some(t) => r + near_reward(s.d, t), None => r };
		let r = match &self.lean { Some(t) => r + lean_reward(s.d, s.lean, t), None => r };
		let r = if r.is_finite() { r } else { 0.0 };
		self.ret += r;
		self.paid += 1;
		self.pending = false;
		Some(r)
	}

	/// The sim went unstable before the next step was flown (the scorers' top-of-step check):
	/// the episode ends; its pending decision was already paid on the post-step sample.
	#[inline]
	pub(crate) fn end_unpaid(&mut self)
	{
		self.alive = false;
		self.pending = false;
	}

	pub(crate) fn alive(&self) -> bool
	{
		self.alive
	}

	/// (return, decisions paid).
	pub(crate) fn result(&self) -> (f64, u32)
	{
		(self.ret as f64, self.paid)
	}
}

/// Per-controller sums over a scorer call (the `sf_out` record).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SfSum
{
	crash_m: f32,
	ret: f64,
	paid: u64,
	episodes: usize,
	cur: Option<SfEpisode>,
}

impl SfSum
{
	pub(crate) fn new(crash_m: f32) -> Self
	{
		SfSum { crash_m, ret: 0.0, paid: 0, episodes: 0, cur: None }
	}

	pub(crate) fn begin_episode(&mut self)
	{
		self.cur = Some(SfEpisode::new(self.crash_m));
	}

	#[inline]
	pub(crate) fn episode(&mut self) -> &mut SfEpisode
	{
		self.cur.as_mut().expect("SfSum: begin_episode first")
	}

	pub(crate) fn end_episode(&mut self)
	{
		let e = self.cur.take().expect("SfSum: begin_episode first");
		let (r, n) = e.result();
		self.add(r, n);
	}

	/// One finished episode's (return, decisions) — the Metal host's reduction.
	pub(crate) fn add(&mut self, ret: f64, paid: u32)
	{
		self.ret += ret;
		self.paid += paid as u64;
		self.episodes += 1;
	}

	pub(crate) fn flat(&self) -> [f64; SF_FLOATS]
	{
		[self.ret, self.paid as f64, self.episodes as f64]
	}
}

/// The `sf_out` refusals shared by both scorers: the reward reads the position (translation) and
/// the smoothness term the CTBR setpoint.
pub(crate) fn require_sf(translation: bool, ctbr: bool, who: &str) -> Result<(), String>
{
	if !translation
	{
		return Err(format!("{who}: sf_out (SimpleFlight return) reads the position — needs translation=True"));
	}
	if !ctbr
	{
		return Err(format!("{who}: sf_out (SimpleFlight return) differences the CTBR setpoint — needs CTBR controllers"));
	}
	Ok(())
}

#[cfg(test)]
mod tests
{
	use super::*;

	fn s(d: f32, boundary: bool) -> SfSample
	{
		SfSample { d, up_z: 1.0, yaw_rate: 0.0, heading: 0.0, rp_rate: 0.0, lean: 0.0, unstable: false, boundary }
	}

	/// The hand values of the reward (CTRL-110's pins, kept with the definition).
	#[test]
	fn sf_reward_pins_hand_values()
	{
		let close = |a: f32, b: f64| ((a as f64) - b).abs() < 1e-5 * b.abs().max(1.0);
		assert!(close(sf_reward(0.0, 1.0, 0.0, 0.0, false), 12.0));
		assert!(close(sf_reward(0.0, 1.0, 0.0, 0.0, true), 10.0));
		assert!(close(sf_reward(0.5, 0.8, 1.0, 0.3, false), 6.7304594581));
		assert!(close(sf_reward(1.0, -1.0, -2.0, 9.0, true), 2.0774368443));
		assert_eq!(up_z([1.0, 0.0, 0.0, 0.0]), 1.0);
		assert_eq!(action_change([0.0; 4], [0.0, 3.0, 4.0, 0.0]), 5.0);
	}

	/// THE RETURN RULE on a hand sequence: decisions every 2 steps, paid at the boundary state;
	/// the first decision has no smoothness term; a crash mid-interval pays the pending decision
	/// at the crash state and ends the episode.
	#[test]
	fn sf_episode_return_rule_hand_sequence()
	{
		let mut e = SfEpisode::new(1.0);
		// decision 0 at t=0 (u = 0), hold at t=1: paid at the post-step state of t=1.
		e.decision([0.0; 4]);
		assert_eq!(e.post_step(s(0.0, false)), None, "t=0 is not a boundary (t=1 is a hold)");
		let r0 = e.post_step(s(0.0, true)).unwrap();
		assert!((r0 - 10.0).abs() < 1e-6, "first decision: 5 + 5 = 10, got {r0}");
		// decision 1 at t=2 with a setpoint change 0.3: paid with the smoothness term.
		e.decision([0.3, 0.0, 0.0, 0.0]);
		assert_eq!(e.post_step(s(0.2, false)), None);
		let r1 = e.post_step(s(0.5, true)).unwrap();
		assert!((r1 - sf_reward(0.5, 1.0, 0.0, 0.3, false)).abs() < 1e-7);
		// decision 2 at t=4: lost at t=4's post-step (d > 1 m) — paid there, then nothing.
		e.decision([0.3, 0.0, 0.0, 0.0]);
		let r2 = e.post_step(s(1.5, false)).unwrap();
		assert!((r2 - sf_reward(1.5, 1.0, 0.0, 0.0, false)).abs() < 1e-7);
		assert!(!e.alive());
		e.decision([0.9; 4]);
		assert_eq!(e.post_step(s(0.0, true)), None, "a lost episode earns nothing more");
		let (ret, n) = e.result();
		assert_eq!(n, 3);
		assert_eq!(ret, ((r0 + r1) + r2) as f64); // CTRL-173: the f32 episode return (the kernel's sf_ret)
		// a non-finite distance is a loss; the paid reward of a non-finite state is 0.
		let mut f = SfEpisode::new(1.0);
		f.decision([0.0; 4]);
		assert_eq!(f.post_step(s(f32::NAN, false)), Some(0.0));
		assert!(!f.alive());
		// instability ends the episode exactly like a loss of track.
		let mut u = SfEpisode::new(1.0);
		u.decision([0.0; 4]);
		assert!(u.post_step(SfSample { unstable: true, ..s(0.1, false) }).is_some());
		assert!(!u.alive());
		let mut sum = SfSum::new(1.0);
		sum.begin_episode();
		sum.episode().decision([0.0; 4]);
		sum.episode().post_step(s(0.0, true));
		sum.end_episode();
		sum.add(2.5, 4);
		assert_eq!(sum.flat(), [12.5, 5.0, 2.0]);
		assert!(require_sf(false, true, "t").is_err() && require_sf(true, false, "t").is_err() && require_sf(true, true, "t").is_ok());
	}
}
