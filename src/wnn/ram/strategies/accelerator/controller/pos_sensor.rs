//! CTRL-100 (ABI 75): the POSITION SENSOR — what a controller actually measures of the
//! translational state, instead of the simulator's truth.
//!
//! Until ABI 74 every controller read (x, y, z, vx, vy, vz) straight from the sim at the
//! start-of-step snapshot. This module puts a measurement model between the truth and
//! EVERY consumer that flies on it (the WNN student's alt_err / vz / e_x / e_y / v_x / v_y
//! inputs — and through v_x / v_y its Mahony-bias predictor — the CPU and Metal scorers, the
//! classical rivals' position loop / altitude PD / bias compensation). The DAgger teachers
//! keep the truth in training (a privileged LABELLER; see episode_regime::feed_live_obs).
//! Metrics (pos error, reward, the G5 tilt reference) always read the truth.
//!
//! THE MODEL (docs/position_sensor_params_sources.md: lab mocap, onboard Flow deck):
//!   * DELAY: every channel reads the truth of `delay_steps` physics steps ago (the episode's
//!     first state before then).
//!   * ZERO-ORDER HOLD: the horizontal group (x, y, vx, vy) refreshes every `hold_xy` steps,
//!     the altitude group (z, vz) every `hold_z` steps (from step 0); between refreshes the
//!     last measurement is held.
//!   * DROPS: at a refresh, with probability `drop_prob` per group the measurement is lost
//!     and the last one is held (a fresh one when none exists yet).
//!   * VELOCITY: vx_m = scale_x·vx + σ_vel·ξ (scale_a ~ U(1 − k, 1 + k) per episode and axis,
//!     k = vel_scale_err; 1 when off); vz_m = vz + σ_vz·ξ.
//!   * POSITION, mode WHITE: x_m = x + σ_pos·ξ.
//!     mode INTEGRATED (dead reckoning, the Flow deck): a per-axis drift state accumulates
//!     the velocity measurement's error over each horizontal refresh period,
//!     d ← d + (vx_m − vx)·hold_xy·dt (also on a dropped refresh — the onboard estimator
//!     integrates regardless), and x_m = x + d (+ σ_pos·ξ when σ_pos > 0).
//!   * ALTITUDE: z_m = z + o + σ_alt·ξ, o ~ U(−a, a) per episode (a = alt_offset; 0 when off).
//!
//! RNG. Pure counter hashes of the episode's seed (the scorers' disturbance_episode_seed
//! (dist_seed, e) — the same per-episode seed the Metal kernel derives on channel 15 — or
//! the trainer's weather seed), on their own channel DIST_CH_POS_SENSOR (11): no loop rng or
//! existing stream moves. Per-stream seeds are hashed first (pos_seed), so the six noise
//! axes are not the neighbouring-axis linear mixes train_motor_asym warns about.
//!
//! OFF (kwarg None, or every field at its off value) ⇒ no PosSensor exists, AttitudeSim::
//! pos_obs() returns the truth, and every rollout is the ABI-74 one bit for bit.
//! Expressions `a·b + c` are explicit fused multiply-adds here and in the Metal twin
//! (controller_rollout.metal, FC_POS_SENSOR) so the two paths share the arithmetic.

use crate::controller::{dist_hash_u32, dist_seed32, DIST_CH_POS_SENSOR};

/// The kwarg layout (a flat list, so a later field extends it without a new signature):
/// [σ_pos m, σ_vel m/s, σ_alt m, σ_vz m/s, delay ms, rate_xy Hz, rate_z Hz,
///  pos_mode (0 white, 1 integrated), vel_scale_err, alt_offset m, drop_prob].
/// Rates 0 ⇒ every physics step.
pub const POS_SENSOR_KW_LEN: usize = 11;
/// The Metal kernel's per-thread delay ring (PS_RING); the delay must be < it.
pub const POS_SENSOR_RING: u32 = 128;

/// [x, y, z, vx, vy, vz], world frame.
pub type PosState = [f32; 6];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PosErrMode
{
	White = 0,
	Integrated = 1,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PosSensorSpec
{
	pub sigma_pos: f32,
	pub sigma_vel: f32,
	pub sigma_alt: f32,
	pub sigma_vz: f32,
	pub delay_steps: u32,
	pub hold_xy: u32,
	pub hold_z: u32,
	pub mode: PosErrMode,
	pub vel_scale_err: f32,
	pub alt_offset: f32,
	pub drop_prob: f32,
	/// The physics step (s) — the drift integrates over hold_xy·dt.
	pub dt: f32,
}

fn unit(h: u32) -> f32
{
	(h >> 8) as f32 / 16_777_216.0
}

/// MurmurHash3's 32-bit finalizer. The shared counter hash (dist_hash_u32) is ONE xorshift
/// round over a LINEAR mix of the step index: fine for white noise read once, but its draws
/// at steps t, t + 10, t + 20, … are visibly correlated — summed into the integrated drift
/// they gave a random walk ~25 % too narrow at 4 s (pos_sensor_tests). One avalanche round
/// on top removes it. Kernel twin: ps_fmix.
fn fmix32(mut h: u32) -> u32
{
	h ^= h >> 16;
	h = h.wrapping_mul(0x85eb_ca6b);
	h ^= h >> 13;
	h = h.wrapping_mul(0xc2b2_ae35);
	h ^= h >> 16;
	h
}

/// Uniform [0, 1) of stream `seed` at step `t`, sub-draw `k` (kernel twin: ps_uniform).
fn ps_uniform(seed: u32, t: u32, k: u32) -> f32
{
	unit(fmix32(dist_hash_u32(seed, t, 0, DIST_CH_POS_SENSOR, k)))
}

/// Standard normal (Box-Muller, the dist_gauss constants and clamp; kernel twin: ps_gauss).
fn ps_gauss(seed: u32, t: u32) -> f32
{
	let u1 = ps_uniform(seed, t, 0).max(1e-7);
	let u2 = ps_uniform(seed, t, 1);
	ram_core::det_math::box_muller_det(u1, u2) // CTRL-173 (ABI 114): the kernel's wnn_det_box_muller bit for bit
}

/// The per-stream seed of stream `k` (0..6 noise axes, 6..8 drop groups, 8..10 velocity
/// scale, 10 altitude offset) for episode seed `ep_seed` — kernel twin `ps_seed`.
pub fn pos_seed(ep_seed: u64, k: u32) -> u32
{
	dist_hash_u32(dist_seed32(ep_seed), 0, k, DIST_CH_POS_SENSOR, 2)
}

fn rate_to_hold(hz: f32, dt: f32, what: &str) -> Result<u32, String>
{
	if !(hz.is_finite() && hz >= 0.0)
	{
		return Err(format!("pos_sensor: {what} rate must be finite and >= 0 Hz, got {hz}"));
	}
	if hz == 0.0
	{
		return Ok(1);
	}
	let h = (1.0 / (hz as f64 * dt as f64)).round();
	if h < 1.0
	{
		return Err(format!("pos_sensor: {what} rate {hz} Hz exceeds the physics rate {} Hz", 1.0 / dt));
	}
	Ok(h as u32)
}

impl PosSensorSpec
{
	/// The kwarg → a validated spec; None (or every field off) ⇒ Ok(None), the ABI-74 path.
	pub fn from_kwarg(kw: Option<&[f32]>, dt: f32) -> Result<Option<Self>, String>
	{
		let Some(v) = kw
		else
		{
			return Ok(None);
		};
		if v.len() != POS_SENSOR_KW_LEN
		{
			return Err(format!(
				"pos_sensor: expected {POS_SENSOR_KW_LEN} values [sigma_pos, sigma_vel, sigma_alt, sigma_vz, delay_ms, \
				 rate_xy_hz, rate_z_hz, pos_mode, vel_scale_err, alt_offset, drop_prob], got {}",
				v.len()
			));
		}
		if !(dt.is_finite() && dt > 0.0)
		{
			return Err(format!("pos_sensor: needs a physics step dt > 0, got {dt}"));
		}
		Self::check_ranges(v)?;
		let delay = ((v[4] as f64) * 1e-3 / dt as f64).round() as u32;
		if delay >= POS_SENSOR_RING
		{
			return Err(format!("pos_sensor: delay {} ms = {delay} steps exceeds the ring ({} steps)", v[4], POS_SENSOR_RING - 1));
		}
		let spec = PosSensorSpec {
			sigma_pos: v[0],
			sigma_vel: v[1],
			sigma_alt: v[2],
			sigma_vz: v[3],
			delay_steps: delay,
			hold_xy: rate_to_hold(v[5], dt, "rate_xy")?,
			hold_z: rate_to_hold(v[6], dt, "rate_z")?,
			mode: if v[7] == 1.0 { PosErrMode::Integrated } else { PosErrMode::White },
			vel_scale_err: v[8],
			alt_offset: v[9],
			drop_prob: v[10],
			dt,
		};
		Ok((!spec.is_off()).then_some(spec))
	}

	fn check_ranges(v: &[f32]) -> Result<(), String>
	{
		if let Some(bad) = v.iter().find(|x| !x.is_finite())
		{
			return Err(format!("pos_sensor: every value must be finite, got {bad}"));
		}
		if v[..5].iter().any(|&x| x < 0.0) || v[9] < 0.0
		{
			return Err(format!("pos_sensor: sigmas, delay and alt_offset must be >= 0, got {v:?}"));
		}
		if v[7] != 0.0 && v[7] != 1.0
		{
			return Err(format!("pos_sensor: pos_mode must be 0 (white) or 1 (integrated), got {}", v[7]));
		}
		if !(0.0..1.0).contains(&v[8]) || !(0.0..1.0).contains(&v[10])
		{
			return Err(format!("pos_sensor: vel_scale_err and drop_prob must be in [0, 1), got {} / {}", v[8], v[10]));
		}
		Ok(())
	}

	/// Every field at its off value: the truth, exactly.
	pub fn is_off(&self) -> bool
	{
		self.sigma_pos == 0.0
			&& self.sigma_vel == 0.0
			&& self.sigma_alt == 0.0
			&& self.sigma_vz == 0.0
			&& self.delay_steps == 0
			&& self.hold_xy == 1
			&& self.hold_z == 1
			&& self.vel_scale_err == 0.0
			&& self.alt_offset == 0.0
			&& self.drop_prob == 0.0
	}

	/// Whether the model draws anything random (a trainer must then have a weather seed).
	pub fn is_random(&self) -> bool
	{
		self.sigma_pos > 0.0
			|| self.sigma_vel > 0.0
			|| self.sigma_alt > 0.0
			|| self.sigma_vz > 0.0
			|| self.vel_scale_err > 0.0
			|| self.alt_offset > 0.0
			|| self.drop_prob > 0.0
	}

	/// The Metal Params block: [σ_pos, σ_vel, σ_alt, σ_vz, scale_err, alt_offset, drop_prob,
	/// hold_xy·dt] and [delay, hold_xy, hold_z, mode].
	pub fn gpu_fields(spec: Option<&Self>) -> ([f32; 8], [u32; 4])
	{
		match spec
		{
			None => ([0.0; 8], [0, 1, 1, 0]),
			Some(s) => (
				[s.sigma_pos, s.sigma_vel, s.sigma_alt, s.sigma_vz, s.vel_scale_err, s.alt_offset, s.drop_prob, s.hold_xy as f32 * s.dt],
				[s.delay_steps, s.hold_xy, s.hold_z, s.mode as u32],
			),
		}
	}
}

/// The scorers' entry (WNN CPU / Metal and the classical rivals, one spelling): the kwarg →
/// the validated spec; refused without translation (there is no position to measure), and a
/// RANDOM model without the weather (the Metal scorer keys its per-episode seed on the weather
/// seed it is handed only when the weather is on; delay / hold alone draw nothing).
pub fn scorer_spec(
	kw: Option<&[f32]>,
	dt: f32,
	translation: bool,
	dist_enabled: bool,
	site: &str,
) -> Result<Option<PosSensorSpec>, String>
{
	let spec = PosSensorSpec::from_kwarg(kw, dt).map_err(|e| format!("{site}: {e}"))?;
	if spec.is_some() && !translation
	{
		return Err(format!("{site}: pos_sensor needs translation=True (there is no position to measure)"));
	}
	if spec.is_some_and(|s| s.is_random()) && !dist_enabled
	{
		return Err(format!("{site}: a random pos_sensor (noise / scale / offset / drops) needs the weather on (its per-episode seed)"));
	}
	Ok(spec)
}

/// One episode's sensor state (lives in AttitudeSim; episode-scoped).
#[derive(Clone, Debug)]
pub struct PosSensor
{
	spec: PosSensorSpec,
	noise_seed: [u32; 6],
	drop_seed: [u32; 2],
	scale: [f32; 2],
	alt_off: f32,
	ring: Vec<PosState>,
	ring_steps: Vec<u64>,
	held: PosState,
	have_held: [bool; 2],
	drift: [f32; 2],
}

/// One group's measurement at a refresh step: the values and the drift after it.
struct Fresh
{
	vals: PosState,
	drift: [f32; 2],
}

impl PosSensor
{
	pub fn new(spec: PosSensorSpec, ep_seed: u64) -> Self
	{
		let s = |k| pos_seed(ep_seed, k);
		let k = spec.vel_scale_err;
		// U(1 − k, 1 + k) / U(−a, a) as one fused multiply-add each (the kernel's fma).
		let scale = if k > 0.0 { [8u32, 9].map(|i| (2.0 * k).mul_add(unit(s(i)), 1.0 - k)) } else { [1.0; 2] };
		let a = spec.alt_offset;
		let alt_off = if a > 0.0 { (2.0 * a).mul_add(unit(s(10)), -a) } else { 0.0 };
		let n = spec.delay_steps as usize + 1;
		PosSensor {
			spec,
			noise_seed: [0u32, 1, 2, 3, 4, 5].map(s),
			drop_seed: [s(6), s(7)],
			scale,
			alt_off,
			ring: vec![[0.0; 6]; n],
			ring_steps: vec![u64::MAX; n],
			held: [0.0; 6],
			have_held: [false; 2],
			drift: [0.0; 2],
		}
	}

	/// Episode start: forget the history, the held values and the drift (draws persist).
	pub fn clear(&mut self)
	{
		self.ring_steps.iter_mut().for_each(|t| *t = u64::MAX);
		self.held = [0.0; 6];
		self.have_held = [false; 2];
		self.drift = [0.0; 2];
	}

	/// What the controller reads at step `t` given the CURRENT truth (pure).
	pub fn observe(&self, t: u64, truth: PosState) -> PosState
	{
		let src = self.delayed(t, truth);
		let mut out = self.held;
		for g in 0..2
		{
			if let Some(f) = self.refresh(g, t, &src)
			{
				if !(self.dropped(g, t) && self.have_held[g])
				{
					Self::copy_group(g, &f.vals, &mut out);
				}
			}
		}
		out
	}

	/// The top of AttitudeSim::step (before physics, before step_idx moves): commit this
	/// step's held values and drift, then record the truth for the delay ring.
	pub fn advance(&mut self, t: u64, truth: PosState)
	{
		let src = self.delayed(t, truth);
		for g in 0..2
		{
			if let Some(f) = self.refresh(g, t, &src)
			{
				if g == 0
				{
					self.drift = f.drift;
				}
				if !(self.dropped(g, t) && self.have_held[g])
				{
					Self::copy_group(g, &f.vals, &mut self.held);
					self.have_held[g] = true;
				}
			}
		}
		let slot = (t % self.ring.len() as u64) as usize;
		self.ring[slot] = truth;
		self.ring_steps[slot] = t;
	}

	fn copy_group(g: usize, from: &PosState, to: &mut PosState)
	{
		let idx: &[usize] = if g == 0 { &[0, 1, 3, 4] } else { &[2, 5] };
		for &i in idx
		{
			to[i] = from[i];
		}
	}

	/// The truth `delay_steps` ago (the episode's first state before then).
	fn delayed(&self, t: u64, truth: PosState) -> PosState
	{
		let ts = t.saturating_sub(self.spec.delay_steps as u64);
		if ts == t
		{
			return truth;
		}
		let slot = (ts % self.ring.len() as u64) as usize;
		if self.ring_steps[slot] != ts
		{
			return truth; // the host stepped without the sensor (cannot happen via step())
		}
		self.ring[slot]
	}

	fn dropped(&self, g: usize, t: u64) -> bool
	{
		self.spec.drop_prob > 0.0 && ps_uniform(self.drop_seed[g], t as u32, 0) < self.spec.drop_prob
	}

	fn xi(&self, a: usize, t: u64) -> f32
	{
		ps_gauss(self.noise_seed[a], t as u32)
	}

	/// Group g's fresh measurement when step t refreshes it, else None.
	fn refresh(&self, g: usize, t: u64, src: &PosState) -> Option<Fresh>
	{
		let hold = if g == 0 { self.spec.hold_xy } else { self.spec.hold_z } as u64;
		if t % hold != 0
		{
			return None;
		}
		Some(if g == 0 { self.fresh_xy(t, src) } else { self.fresh_z(t, src) })
	}

	fn fresh_xy(&self, t: u64, src: &PosState) -> Fresh
	{
		let s = &self.spec;
		let mut vals = *src;
		let mut drift = self.drift;
		for a in 0..2
		{
			let v = src[3 + a];
			let mut vm = if s.vel_scale_err > 0.0 { self.scale[a] * v } else { v };
			if s.sigma_vel > 0.0
			{
				vm = s.sigma_vel.mul_add(self.xi(3 + a, t), vm);
			}
			let mut xm = src[a];
			if s.mode == PosErrMode::Integrated
			{
				drift[a] = (vm - v).mul_add(s.hold_xy as f32 * s.dt, drift[a]);
				xm += drift[a];
			}
			if s.sigma_pos > 0.0
			{
				xm = s.sigma_pos.mul_add(self.xi(a, t), xm);
			}
			vals[a] = xm;
			vals[3 + a] = vm;
		}
		Fresh { vals, drift }
	}

	fn fresh_z(&self, t: u64, src: &PosState) -> Fresh
	{
		let s = &self.spec;
		let mut vals = *src;
		if s.alt_offset > 0.0
		{
			vals[2] += self.alt_off;
		}
		if s.sigma_alt > 0.0
		{
			vals[2] = s.sigma_alt.mul_add(self.xi(2, t), vals[2]);
		}
		if s.sigma_vz > 0.0
		{
			vals[5] = s.sigma_vz.mul_add(self.xi(5, t), vals[5]);
		}
		Fresh { vals, drift: self.drift }
	}
}

#[cfg(test)]
#[path = "pos_sensor_tests.rs"]
mod pos_sensor_tests;
