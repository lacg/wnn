//! CTRL-173 (ABI 112): ONE episode's scorer metrics, accumulated in f32 in the Metal kernel's op
//! order (controller_rollout.metal, the per-step block after the sim step and the episode-end
//! writes). The CPU scorer (cpu_score.rs rollout_one_sf) feeds it the same per-step values the kernel
//! sees, so its `EpisodeOut` is the kernel's per-episode f32 output bit for bit; `RowAgg` then turns
//! either side's `EpisodeOut`s into the scorer row with the SAME f64 host code. Before ABI 112 the CPU
//! accumulated in f64 and the kernel in f32: identical trajectories, rows ~1e-7 apart.
//!
//! STRICT f32: every operation is one IEEE op, in the kernel's order (no fused multiply-add on either
//! side: Rust never contracts, the rollout library is `fp contract(off)`).

/// The kernel's per-episode outputs (out_reward .. out_ise + the 8 effort slots).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct EpisodeOut
{
	pub reward: f32,
	pub sum_err: f32,
	pub steps: u32,
	pub diverged: bool,
	pub jerk: f32,
	pub mono: f32,
	pub steady: f32,
	pub rise: f32,
	pub settle_abs: f32,
	pub settle_rel: f32,
	pub itae: f32,
	pub iae: f32,
	pub ise: f32,
	/// [effort, pos_err, alt_err, |dx|, |dy|, hold pos (−1 = not reached), hold |dz|, mid err].
	pub effort: [f32; 8],
}

/// The kernel's `ceil((float)steps * 0.80f)`: the first step of the hold (steady) window.
pub(crate) fn tail_start(steps: usize) -> usize
{
	((steps as f32) * 0.80f32).ceil() as usize
}

/// The kernel's band_abs literal, radians(2.0) as f32.
const BAND_ABS: f32 = 0.034_906_585;

/// One episode's running sums (the kernel's thread-local metric state).
#[derive(Clone, Debug)]
pub(crate) struct EpisodeAcc
{
	dt: f32,
	full_dur: f32,
	tail_start: usize,
	mid_start: usize,
	cum_reward: f32,
	sum_err: f32,
	tail_sum_err: f32,
	tail_cnt: u32,
	mid_sum_err: f32,
	mid_cnt: u32,
	sum_jerk: f32,
	jerk_count: u32,
	sum_effort: f32,
	sum_alterr: f32,
	sum_dx: f32,
	sum_dy: f32,
	tail_pos: f32,
	tail_dz: f32,
	sum_poserr: f32,
	mono_last: f32,
	init_err: f32,
	band_rel: f32,
	rise_s: f32,
	rise_done: bool,
	last_exc_abs: f32,
	last_exc_rel: f32,
	itae: f32,
	iae: f32,
	ise: f32,
	steps: u32,
}

impl EpisodeAcc
{
	pub(crate) fn new(steps: usize, dt: f32) -> Self
	{
		let full_dur = steps as f32 * dt;
		EpisodeAcc {
			dt,
			full_dur,
			tail_start: tail_start(steps),
			mid_start: crate::cpu_score::mid_window_start(steps),
			cum_reward: 0.0,
			sum_err: 0.0,
			tail_sum_err: 0.0,
			tail_cnt: 0,
			mid_sum_err: 0.0,
			mid_cnt: 0,
			sum_jerk: 0.0,
			jerk_count: 0,
			sum_effort: 0.0,
			sum_alterr: 0.0,
			sum_dx: 0.0,
			sum_dy: 0.0,
			tail_pos: 0.0,
			tail_dz: 0.0,
			sum_poserr: 0.0,
			mono_last: 0.0,
			init_err: -1.0,
			band_rel: 0.0,
			rise_s: full_dur,
			rise_done: false,
			last_exc_abs: 0.0,
			last_exc_rel: 0.0,
			itae: 0.0,
			iae: 0.0,
			ise: 0.0,
			steps: 0,
		}
	}

	/// The step's motor jerk, `sqrt(Σ_m (pwm − prev)²)` (the kernel skips the first step).
	pub(crate) fn jerk(&mut self, pwm: &[f32], prev: &[f32])
	{
		let mut dj = 0.0f32;
		for (p, q) in pwm.iter().zip(prev)
		{
			let d = p - q;
			dj += d * d;
		}
		self.sum_jerk += dj.sqrt();
		self.jerk_count += 1;
	}

	/// The raw allocation effort `Σ_m pwm²` of the applied command.
	pub(crate) fn effort_raw(&mut self, pwm: &[f32])
	{
		let mut se = 0.0f32;
		for p in pwm
		{
			se += p * p;
		}
		self.sum_effort += se;
	}

	/// The alloc-run effort (excess over the pinv optimum), computed by the caller in f32.
	pub(crate) fn effort_value(&mut self, se: f32)
	{
		self.sum_effort += se;
	}

	pub(crate) fn mono(&mut self, violations: f32)
	{
		self.mono_last = violations;
	}

	/// The reward terms, each added on its own as the kernel does: −err², then (translation only,
	/// each guarded by its lambda ≠ 0) −λ_alt·a·a and −λ_pos·(hx² + hy²).
	pub(crate) fn reward(&mut self, err: f32, alt: Option<(f32, f32)>, pos: Option<(f32, f32, f32)>)
	{
		self.cum_reward += -(err * err);
		if let Some((lambda_alt, a)) = alt.filter(|(l, _)| *l != 0.0)
		{
			self.cum_reward += -(lambda_alt * a * a);
		}
		if let Some((lambda_pos, hx, hy)) = pos.filter(|(l, ..)| *l != 0.0)
		{
			self.cum_reward += -(lambda_pos * (hx * hx + hy * hy));
		}
	}

	/// The position columns of step `t` (translation on): hx, hy relative to the reference, `ae` =
	/// target − z. Returns the step's 3-D error (the value the literature sink reads).
	pub(crate) fn position(&mut self, t: usize, hx: f32, hy: f32, ae: f32) -> f32
	{
		let pos3d = (hx * hx + hy * hy + ae * ae).sqrt();
		self.sum_poserr += pos3d;
		if t >= self.tail_start
		{
			self.tail_pos += pos3d;
			self.tail_dz += ae.abs();
		}
		self.sum_alterr += ae.abs();
		self.sum_dx += hx.abs();
		self.sum_dy += hy.abs();
		pos3d
	}

	/// The attitude error of step `t`: the sums, the windows and the transient metrics.
	pub(crate) fn err(&mut self, t: usize, err: f32)
	{
		self.sum_err += err;
		if t >= self.tail_start
		{
			self.tail_sum_err += err;
			self.tail_cnt += 1;
		}
		else if t >= self.mid_start
		{
			self.mid_sum_err += err;
			self.mid_cnt += 1;
		}
		let t_s = t as f32 * self.dt;
		if self.init_err < 0.0
		{
			self.init_err = err;
			self.band_rel = 0.05 * self.init_err;
		}
		self.iae += err * self.dt;
		self.ise += err * err * self.dt;
		self.itae += t_s * err * self.dt;
		if !self.rise_done && err <= 0.10 * self.init_err
		{
			self.rise_s = t_s;
			self.rise_done = true;
		}
		if err >= BAND_ABS
		{
			self.last_exc_abs = t_s + self.dt;
		}
		if err >= self.band_rel
		{
			self.last_exc_rel = t_s + self.dt;
		}
		self.steps = t as u32 + 1;
	}

	/// The kernel's episode-end writes.
	pub(crate) fn finish(&self, diverged: bool) -> EpisodeOut
	{
		let st = self.steps as f32;
		let per_step = |s: f32| if self.steps > 0 { s / st } else { 0.0 };
		let tc = self.tail_cnt as f32;
		let whole = per_step(self.sum_err);
		let (rise, sab, sre) = if diverged
		{
			(self.full_dur, self.full_dur, self.full_dur)
		}
		else
		{
			(self.rise_s, self.last_exc_abs.min(self.full_dur), self.last_exc_rel.min(self.full_dur))
		};
		EpisodeOut {
			reward: self.cum_reward,
			sum_err: self.sum_err,
			steps: self.steps,
			diverged,
			jerk: if self.jerk_count > 0 { self.sum_jerk / self.jerk_count as f32 } else { 0.0 },
			mono: self.mono_last,
			steady: if self.tail_cnt > 0 { self.tail_sum_err / tc } else { whole },
			rise,
			settle_abs: sab,
			settle_rel: sre,
			itae: self.itae,
			iae: self.iae,
			ise: self.ise,
			effort: [
				per_step(self.sum_effort),
				per_step(self.sum_poserr),
				per_step(self.sum_alterr),
				per_step(self.sum_dx),
				per_step(self.sum_dy),
				if self.tail_cnt > 0 { self.tail_pos / tc } else { crate::cpu_score::HOLD_NOT_REACHED },
				if self.tail_cnt > 0 { self.tail_dz / tc } else { crate::cpu_score::HOLD_NOT_REACHED },
				if self.tail_cnt > 0 && self.mid_cnt > 0 { self.mid_sum_err / self.mid_cnt as f32 } else { whole },
			],
		}
	}
}
