//! T/W-tail training mix (ABI 89, story "T/W-tail training", Luiz 10/12/2026): a TRAINING-only
//! SAMPLER lever. Nothing about the plant, the student, the teachers or any scorer changes;
//! only WHICH training episodes are drawn.
//!
//! WHY. The CTRL-144 crash-onset read (logs/controller/ctrl144/onset/report_base.txt) puts the
//! T=3.5 failures at the thrust-to-weight extremes, which are rare in the training population:
//! the memory barely writes addresses there. This mix gives a configurable share of training
//! episodes a unit from a T/W tail.
//!
//! THE MIX `(p_lo, lo, p_hi, hi)`. Per training episode one coin u ~ U(0, 1):
//!   u < p_lo                 -> the episode's plant is drawn from the LOW tail  (T/W < lo)
//!   p_lo <= u < p_lo + p_hi  -> the episode's plant is drawn from the HIGH tail (T/W > hi)
//!   otherwise                -> the episode keeps its ordinary draw (which may itself be a tail one)
//! A tail plant is REJECTION-SAMPLED from the training plant prior itself — mass
//! af_mass·(1 + U(−j, j)) and per-motor wear base_m·(1 + U(−mag, mag)) iid (the trainer's
//! jitter_sym / controller::train_motor_asym distributions, j = the TRAINING mass_jitter, mag =
//! the TRAINING dist_motor_asym_mag) — so within a tail every other marginal and the joint stay
//! the prior's, conditioned on the tail. T/W is the equal-thrust ratio the stress cell and the
//! onset read use: 4·k_thrust·min_m(wear_m) / (mass·g).
//!
//! THE STREAM. The coin and the candidates are pure functions of ONE per-episode tail seed on
//! ram_core::counter_rng (layer DIST_CH_TW_TAIL; generation 0 = the coin, generation k >= 1 =
//! candidate k: index 0..3 its motor wear, index 4 its mass). The trainer hosts draw that seed
//! as one extra u64 of their loop rng — ONLY when the mix is on, so a mix-off config consumes
//! exactly the draws it always did (byte-identical, pinned by twtail_tests). The MEMORY recorder
//! (no loop rng) keys it on its own salted episode stream.
//!
//! Reach: the constructor refuses a side whose tail lies outside the prior's T/W support or whose
//! acceptance is below MIN_ACCEPTANCE (a side so rare that rejection sampling would stall). The
//! base TRPL2H5OTB10 prior (mass ±15 %, wear ±20 %) spans T/W ≈ [1.44, 2.93]: the test's
//! T/W > 2.93 light units are outside it, whatever this mix does (widen the prior with
//! --train-mass-jitter / --train-motor-asym-range to reach them; the mix composes).

use ram_core::counter_rng::uniform;

/// counter_rng layer of the tail stream (the controller.rs DIST_CH_* table: 12 is unused).
pub const DIST_CH_TW_TAIL: u64 = 12;
/// A side must accept at least this share of prior draws (≈ 10 000 candidates per tail episode).
pub const MIN_ACCEPTANCE: f64 = 1e-4;
/// Candidates per tail episode before the draw gives up (unreachable after the acceptance check:
/// P(miss) <= (1 − 1e-4)^(2^20) ≈ e^-105).
const MAX_ATTEMPTS: u64 = 1 << 20;
/// Prior draws used to estimate a side's acceptance at construction (a fixed seed: deterministic).
const ACCEPT_PROBE_DRAWS: u64 = 200_000;
const ACCEPT_PROBE_SEED: u64 = 0x7717_7A11_0089_0001;

/// One training episode's plant draw: its mass (kg) and per-motor thrust factors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TailPlant
{
	pub mass: f32,
	pub wear: [f32; 4],
}

/// The TRAINING plant prior the mix rejection-samples (the trainer's own draw distributions).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantPrior
{
	pub nominal_mass: f32,
	pub mass_jitter: f32,
	pub wear_base: [f32; 4],
	pub wear_mag: f32,
	pub k_thrust: f32,
	pub gravity: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailSide
{
	Low,
	High,
}

impl PlantPrior
{
	/// The equal-thrust thrust-to-weight ratio 4·k·min(wear) / (m·g).
	pub fn tw(&self, p: &TailPlant) -> f32
	{
		let w = p.wear.iter().copied().fold(f32::INFINITY, f32::min);
		4.0 * self.k_thrust * w / (p.mass * self.gravity)
	}

	/// Candidate `k` (>= 1) of tail seed `seed`: the prior's mass and wear expressions.
	pub fn candidate(&self, seed: u64, k: u64) -> TailPlant
	{
		let u = |i: u64| uniform(seed, k, 0, DIST_CH_TW_TAIL, i, 0) as f32;
		let (j, mag) = (self.mass_jitter, self.wear_mag);
		let mut wear = self.wear_base;
		for (m, w) in wear.iter_mut().enumerate()
		{
			*w *= 1.0 + (-mag + 2.0 * mag * u(m as u64));
		}
		TailPlant { mass: self.nominal_mass * (1.0 + (-j + 2.0 * j * u(4))), wear }
	}

	/// The prior's T/W support [min, max] (all motors at −mag / +mag, the heaviest / lightest mass).
	pub fn tw_bounds(&self) -> (f32, f32)
	{
		let b = self.wear_base.iter().copied().fold(f32::INFINITY, f32::min);
		let at = |w: f32, m: f32| 4.0 * self.k_thrust * w / (m * self.gravity);
		let (j, mag, m0) = (self.mass_jitter, self.wear_mag, self.nominal_mass);
		(at(b * (1.0 - mag), m0 * (1.0 + j)), at(b * (1.0 + mag), m0 * (1.0 - j)))
	}
}

/// `--train-tw-tail-mix PLO:LO:PHI:HI` (see the module doc).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwTailMix
{
	p_lo: f32,
	lo: f32,
	p_hi: f32,
	hi: f32,
}

impl TwTailMix
{
	pub fn new(p_lo: f32, lo: f32, p_hi: f32, hi: f32) -> Result<Self, String>
	{
		let fin = [p_lo, lo, p_hi, hi].iter().all(|v| v.is_finite());
		let probs = (0.0..=1.0).contains(&p_lo) && (0.0..=1.0).contains(&p_hi) && p_lo + p_hi <= 1.0;
		if !(fin && probs && lo > 0.0 && lo <= hi && p_lo + p_hi > 0.0)
		{
			return Err(format!(
				"train_tw_tail = ({p_lo}, {lo}, {p_hi}, {hi}) must be finite with p_lo, p_hi in [0, 1], \
				 0 < p_lo + p_hi <= 1 and 0 < lo <= hi"
			));
		}
		Ok(TwTailMix { p_lo, lo, p_hi, hi })
	}

	pub fn from_kwarg(v: Option<(f32, f32, f32, f32)>) -> Result<Option<Self>, String>
	{
		v.map(|(a, b, c, d)| Self::new(a, b, c, d)).transpose()
	}

	pub fn kwarg(&self) -> (f32, f32, f32, f32)
	{
		(self.p_lo, self.lo, self.p_hi, self.hi)
	}

	/// The side tail seed `seed` sends its episode to (None = keep the ordinary draw).
	pub fn side(&self, seed: u64) -> Option<TailSide>
	{
		let u = uniform(seed, 0, 0, DIST_CH_TW_TAIL, 0, 0) as f32;
		if u < self.p_lo
		{
			return Some(TailSide::Low);
		}
		(u < self.p_lo + self.p_hi).then_some(TailSide::High)
	}

	pub fn accepts(&self, side: TailSide, tw: f32) -> bool
	{
		match side
		{
			TailSide::Low => tw < self.lo,
			TailSide::High => tw > self.hi,
		}
	}

	/// This episode's tail plant, or None when its coin keeps the ordinary draw.
	pub fn draw(&self, prior: &PlantPrior, seed: u64) -> Option<TailPlant>
	{
		let side = self.side(seed)?;
		Some(self.sample(prior, side, seed))
	}

	fn sample(&self, prior: &PlantPrior, side: TailSide, seed: u64) -> TailPlant
	{
		(1..=MAX_ATTEMPTS)
			.map(|k| prior.candidate(seed, k))
			.find(|p| self.accepts(side, prior.tw(p)))
			.unwrap_or_else(|| panic!("train_tw_tail: no {side:?} tail plant in {MAX_ATTEMPTS} prior draws (seed {seed})"))
	}

	/// The share of prior draws side `side` accepts (a deterministic probe).
	pub fn acceptance(&self, prior: &PlantPrior, side: TailSide) -> f64
	{
		let hits = (1..=ACCEPT_PROBE_DRAWS)
			.filter(|&k| self.accepts(side, prior.tw(&prior.candidate(ACCEPT_PROBE_SEED, k))))
			.count();
		hits as f64 / ACCEPT_PROBE_DRAWS as f64
	}

	/// Refuse a side with a non-zero share whose tail the prior (almost) never reaches.
	pub fn validate_reach(&self, prior: &PlantPrior) -> Result<(), String>
	{
		let (lo_tw, hi_tw) = prior.tw_bounds();
		for (side, p) in [(TailSide::Low, self.p_lo), (TailSide::High, self.p_hi)]
		{
			let a = if p > 0.0 { self.acceptance(prior, side) } else { 1.0 };
			if a < MIN_ACCEPTANCE
			{
				return Err(format!(
					"train_tw_tail: the {side:?} tail (lo {}, hi {}) holds {a:.2e} of the training plant prior \
					 (< {MIN_ACCEPTANCE:e}; its T/W support is [{lo_tw:.3}, {hi_tw:.3}]) — widen the prior \
					 (--train-mass-jitter / --train-motor-asym-range) or move the cut",
					self.lo, self.hi
				));
			}
		}
		Ok(())
	}
}
