//! CTRL-110 Step 2 (ABI 84): a VECTORISED reinforcement-learning environment around the Rust
//! rollout — SimpleFlight's PPO (Chen et al. 2025 RA-L §IV-C, §V-A.2) on OUR plant, sensor,
//! CTBR interface and training references. Python (wnn/control/ppo_trainer.py) owns the policy
//! and the PPO update; this module owns every physical step.
//!
//! ONE ENV STEP = ONE DECISION (100 Hz: the controller's action_repeat physical steps at 1 kHz).
//! The action is the head's per-bank raw decode in [0, 1] (each bank clamped, exactly what the
//! deterministic head's forward emits), flown through the SAME controller path a scored MLP
//! flies: WnnController::step_decide with the PPO action override (the delta law, the CTBR
//! alphabet, the inner firmware rate loop), the SAME plant (AirframeRs::sim, motor lag, rotor
//! drag), the SAME position sensor and the SAME episode draw as the DAgger trainer (initial
//! state, translation starts, weather, the TrackSpec reference mix with the preview tail). The
//! observation is the head's input (mlp_obs.rs) — the vector the deployed head reads.
//!
//! REWARD = SimpleFlight's CODE reward, verbatim (thu-uav/SimpleFlight @ f5ae8fc3689edc7c982e07cbfd587eeeab72f279,
//! fetched 04/12/2026; experiment-design ruling docs/ctrl110_ppo_selection_ruling.md §3.2), per decision:
//!   r = r_pos + r_pos·(r_up + r_spin) + r_smooth                        (track.py L508-515)
//!   r_pos    = 5.0 · exp(−d), d = ‖p_ref − p‖₃                         (track.py L475, L479; Track.yaml L56)
//!   r_up     = 1.0 · 0.5 / (1 + tiltage²), tiltage = |1 − up_z|        (track.py L482-483; Track.yaml L32)
//!   r_spin   = 1.0 · 0.5 / (1 + spin²), spin = ω_z,body²               (track.py L505-506; Track.yaml L34)
//!   r_smooth = 2.0 · exp(−‖a_t − a_{t−1}‖₂) · [not the episode's first decision]
//!                                                                      (track.py L490-492; Track.yaml L48-50;
//!                                                                       transforms.py L430-443; isaac_env.py L237/L240)
//! The other code terms (action norm, acc, jerk, snap) have weight cap 0.0 (Track.yaml L36-46, L52-54) and are
//! omitted. Paper λ = 0.4 = 2.0 / 5.0: the paper's eq. (4) is this reward divided by the distance scale. No
//! teacher-attitude or heading term (none in the code).
//! d is the TRUE position (privileged, as in the code) against the reference row at the current physical step
//! and the run's altitude target; up_z / ω_z are the sim's true attitude and body rate.
//! OUR READINGS where the code does not transfer 1:1 (stated, not hidden):
//!   * a = the decoded CTBR setpoint per bank / its range (each bank in [−1, 1] at full scale); SimpleFlight's a
//!     is the tanh'd policy output in [−1, 1] (thrust bank mapped (a+1)/2 to its thrust ratio, rates scaled to
//!     180°/s·target_clip). Same role, different full scales per bank.
//!   * SimpleFlight low-pass filters a before differencing (LPF_coef, a controller-config value we did not
//!     resolve); our policy output has no such filter, so LPF_coef = 1 (none).
//! TERMINATION (track.py L533-537; Track.yaml L10, L20): d > 1.0 m (reset_thres) or the episode length; the
//! terminal decision is STILL paid its reward (the code computes it before `done`). Our check runs at every
//! physical step (the code: once per decision). SimpleFlight's ground rule z < 0.1 m has no analogue here (our z
//! is relative to the episode reference, no ground plane); a 1 m fall is caught by the distance rule. A sim
//! instability (non-finite state) ⇒ reward 0 for that step. The time-aware critic (Factor 2: the critic reads t)
//! makes treating the time limit as terminal consistent: `t_frac` is returned for it.
//!
//! THREADS: a private rayon pool of `threads` workers (default 2, the CTRL-108 light budget)
//! and the GIL released, so the env shares the box with the IDS worker at whatever niceness the
//! Python process carries. No GPU: the sim is CPU; the policy's device is the trainer's choice.

use crate::controller::{yaw_from_quat_rs, AttitudeSim, StepBegin, WnnController};
use crate::dagger_train::{apply_cfg_disturbance, sample_initial_state, sim_default, validate_train_regime, RewardGatedConfigPacked};
use crate::episode_regime::{anchor_controller, draw_translation_episode, feed_live_obs, AltitudeSensing};
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::prelude::*;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;

/// SimpleFlight's code reward constants (see the module doc for each citation).
/// reward_distance_scale (track.py L479; Track.yaml L56).
pub(crate) const SF_DISTANCE_SCALE: f32 = 5.0;
/// reward_up_weight (track.py L483; Track.yaml L32); the 0.5 is track.py L483's literal.
pub(crate) const SF_UP_WEIGHT: f32 = 1.0;
/// reward_spin_weight (track.py L506; Track.yaml L34); the 0.5 is track.py L506's literal.
pub(crate) const SF_SPIN_WEIGHT: f32 = 1.0;
/// reward_action_smoothness weight = min(init 2.0 + lr·count, max 2.0) = 2.0 (track.py L490; Track.yaml L48-50).
pub(crate) const SF_SMOOTH_WEIGHT: f32 = 2.0;
/// reset_thres (track.py L536; Track.yaml L20) — also our D7 loss-of-track distance.
pub(crate) const SF_RESET_THRES_M: f32 = 1.0;

/// SimpleFlight's per-decision code reward (track.py L473-515) from the state it reads:
/// `d` = 3-D distance to the reference (m), `up_z` = world z of the body z axis, `yaw_rate` = body z
/// rate (rad/s), `du` = ‖a_t − a_{t−1}‖₂, `first` = the episode's first decision (no smoothness term).
pub(crate) fn sf_reward(d: f32, up_z: f32, yaw_rate: f32, du: f32, first: bool) -> f32
{
	let r_pos = SF_DISTANCE_SCALE * (-d).exp();
	let tiltage = (1.0 - up_z).abs();
	let r_up = SF_UP_WEIGHT * 0.5 / (1.0 + tiltage * tiltage);
	let spin = yaw_rate * yaw_rate;
	let r_spin = SF_SPIN_WEIGHT * 0.5 / (1.0 + spin * spin);
	let r_smooth = if first { 0.0 } else { SF_SMOOTH_WEIGHT * (-du).exp() };
	r_pos + r_pos * (r_up + r_spin) + r_smooth
}

/// The termination constant (the reward itself is fixed: sf_reward).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PpoReward
{
	pub(crate) crash_m: f32,
}

/// How one env's advance to its next decision ended.
enum Advance
{
	Decision(Vec<f32>),
	Crashed,
	Truncated,
}

/// One env step's outcome.
#[derive(Default)]
pub(crate) struct StepOut
{
	pub(crate) obs: Vec<f32>,
	pub(crate) t_frac: f32,
	pub(crate) reward: f32,
	pub(crate) done: bool,
	/// The finished episode's return / decisions (when done).
	pub(crate) ep_return: f64,
	pub(crate) ep_len: u32,
}

/// One environment: a controller (the head defines the observation), a plant, its rng.
pub(crate) struct PpoEnv
{
	c: WnnController,
	sim: AttitudeSim,
	rng: SmallRng,
	alt: AltitudeSensing,
	coll: f32,
	t: usize,
	pending: Option<([f32; 3], Vec<f32>)>,
	u_prev: [f32; 4],
	ep_return: f64,
	ep_len: u32,
}

/// The trainer's attitude target (level, yaw 0: the tracking reference is planar).
const TARGET: [f32; 3] = [0.0; 3];

impl PpoEnv
{
	pub(crate) fn new(template: &WnnController, cfg: &RewardGatedConfigPacked, seed: u64) -> Self
	{
		let mut c = template.clone();
		let sim = sim_default(cfg);
		c.set_observer_actuator_core(sim.actuator());
		PpoEnv {
			c,
			sim,
			rng: SmallRng::seed_from_u64(seed),
			alt: AltitudeSensing::for_cfg(cfg),
			coll: 0.0,
			t: 0,
			pending: None,
			u_prev: [0.0; 4],
			ep_return: 0.0,
			ep_len: 0,
		}
	}

	/// The trainer's episode start (rollout_and_label_inner's sequence, no teacher).
	fn begin_episode(&mut self, cfg: &RewardGatedConfigPacked, tilt_rad: f64)
	{
		let (q, w) = sample_initial_state(
			&mut self.rng,
			tilt_rad,
			cfg.max_initial_yaw_rad,
			cfg.max_initial_body_rate,
			cfg.max_initial_yaw_rate,
			[cfg.active_roll, cfg.active_pitch, cfg.active_yaw],
		);
		self.sim.reset(Some(q), Some(w));
		self.coll = draw_translation_episode(&mut self.sim, cfg, &mut self.rng);
		apply_cfg_disturbance(&mut self.sim, cfg, &mut self.rng);
		self.c.reset(yaw_from_quat_rs(q));
		self.c.seed_att_estimator(q);
		anchor_controller(&mut self.c, cfg, self.coll);
		self.alt = AltitudeSensing::for_cfg(cfg);
		self.t = 0;
		self.pending = None;
		self.u_prev = self.c.ctbr_setpoint_norm().unwrap_or([0.0; 4]);
		self.ep_return = 0.0;
		self.ep_len = 0;
	}

	/// 3-D distance of the TRUE position from the reference at the current step (the hold
	/// target, the origin at the altitude target, when no reference is armed).
	fn track_error(&self, z_ref: f32) -> f32
	{
		let p = self.sim.pos_truth();
		let (rx, ry) = match self.sim.reference()
		{
			Some((tab, k)) =>
			{
				let r = tab.p_ref(k);
				(r[0], r[1])
			}
			None => (0.0, 0.0),
		};
		let (dx, dy, dz) = (rx - p[0], ry - p[1], z_ref - p[2]);
		(dx * dx + dy * dy + dz * dz).sqrt()
	}

	/// Fly one physical step; false at the loss of track / a non-finite state.
	fn fly(&mut self, pwm: &[f32], cfg: &RewardGatedConfigPacked, rw: &PpoReward) -> bool
	{
		self.sim.step([pwm[0], pwm[1], pwm[2], pwm[3]]);
		self.t += 1;
		let e = self.track_error(cfg.target_altitude);
		e.is_finite() && e <= rw.crash_m && !self.sim.is_unstable()
	}

	/// Fly physical steps until the next DECISION (its observation), a crash or the episode end.
	fn advance(&mut self, cfg: &RewardGatedConfigPacked, rw: &PpoReward, episode_steps: usize) -> Advance
	{
		loop
		{
			if self.t >= episode_steps
			{
				return Advance::Truncated;
			}
			if self.sim.is_unstable()
			{
				return Advance::Crashed;
			}
			let (gyro, accel) = self.sim.read_imu();
			let a = self.alt.sense(&self.sim, cfg.target_altitude);
			feed_live_obs(&mut self.c, &self.sim, cfg, self.coll, a.obs);
			match self.c.step_begin(gyro, accel, TARGET)
			{
				StepBegin::Hold(pwm) =>
				{
					if !self.fly(&pwm, cfg, rw)
					{
						return Advance::Crashed;
					}
				}
				StepBegin::Decide(feats) =>
				{
					let mut obs = Vec::new();
					self.c.mlp_input_into(&feats, self.c.mlp_extra_last().unwrap_or(&[]), &mut obs);
					self.pending = Some((gyro, feats));
					return Advance::Decision(obs);
				}
			}
		}
	}

	/// Start an episode and run to its first decision (a start that is already lost is redrawn).
	fn reset_to_decision(&mut self, cfg: &RewardGatedConfigPacked, rw: &PpoReward, episode_steps: usize, tilt_rad: f64) -> Vec<f32>
	{
		for _ in 0..64
		{
			self.begin_episode(cfg, tilt_rad);
			if let Advance::Decision(obs) = self.advance(cfg, rw, episode_steps)
			{
				return obs;
			}
		}
		panic!("CTRL-110 PPO env: 64 consecutive episode starts were lost before their first decision (crash_m too small?)");
	}

	pub(crate) fn reset(&mut self, cfg: &RewardGatedConfigPacked, rw: &PpoReward, episode_steps: usize, tilt_rad: f64) -> StepOut
	{
		let obs = self.reset_to_decision(cfg, rw, episode_steps, tilt_rad);
		StepOut { obs, ..StepOut::default() }
	}

	/// Fly `action` at the pending decision, run to the next one; auto-resets on done (the
	/// returned obs is then the NEW episode's first, t_frac 0).
	pub(crate) fn step(&mut self, action: &[f32], cfg: &RewardGatedConfigPacked, rw: &PpoReward, episode_steps: usize, tilt_rad: f64) -> Result<StepOut, String>
	{
		let (gyro, feats) = self.pending.take().ok_or("PPO env: step() before reset() (no pending decision)")?;
		self.c.set_mlp_action_override(action)?;
		let pwm = self.c.step_decide(gyro, feats);
		let u = self.c.ctbr_setpoint_norm().unwrap_or([0.0; 4]);
		let du = u.iter().zip(&self.u_prev).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
		self.u_prev = u;
		self.ep_len += 1;
		let alive = self.fly(&pwm, cfg, rw);
		let next = if alive { self.advance(cfg, rw, episode_steps) } else { Advance::Crashed };
		// The code pays the terminal decision its reward too (track.py computes it before `done`);
		// a non-finite state (sim instability) pays 0.
		let r = self.reward(cfg, du);
		let r = if r.is_finite() { r } else { 0.0 };
		let (reward, done, obs) = match next
		{
			Advance::Decision(obs) => (r, false, obs),
			Advance::Truncated | Advance::Crashed => (r, true, Vec::new()),
		};
		self.ep_return += reward as f64;
		if !done
		{
			let t_frac = self.t as f32 / episode_steps as f32;
			return Ok(StepOut { obs, t_frac, reward, done, ep_return: 0.0, ep_len: 0 });
		}
		let (ep_return, ep_len) = (self.ep_return, self.ep_len);
		let obs = self.reset_to_decision(cfg, rw, episode_steps, tilt_rad);
		Ok(StepOut { obs, t_frac: 0.0, reward, done, ep_return, ep_len })
	}

	fn reward(&self, cfg: &RewardGatedConfigPacked, du: f32) -> f32
	{
		let [_, x, y, _] = self.sim.quaternion();
		let up_z = 1.0 - 2.0 * (x * x + y * y);   // world z of the body z axis (OmniDrones drone.up[..., 2])
		let yaw_rate = self.sim.omega_rs()[2];     // body-frame z rate (OmniDrones drone.vel_b[..., -1])
		sf_reward(self.track_error(cfg.target_altitude), up_z, yaw_rate, du, self.ep_len == 1)
	}
}

/// N envs + their shared config and thread pool — the PyO3 surface.
#[pyclass(module = "ram_controller")]
pub struct PpoEnvBatch
{
	envs: Vec<PpoEnv>,
	cfg: RewardGatedConfigPacked,
	rw: PpoReward,
	episode_steps: usize,
	tilt_rad: f64,
	pool: rayon::ThreadPool,
	obs_dim: usize,
	act_dim: usize,
}

impl PpoEnvBatch
{
	/// Validated construction (the PyO3 #[new] and the cargo tests share it).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn build(
		controller: &WnnController,
		cfg: &RewardGatedConfigPacked,
		n_envs: usize,
		seed: u64,
		episode_steps: usize,
		tilt_deg: Option<f64>,
		rw: PpoReward,
		threads: usize,
	) -> Result<Self, String>
	{
		let head = controller.mlp_head_ref().ok_or("PpoEnvBatch: the controller carries no MLP head (its observation spec defines the env's)")?;
		if controller.ctbr_spec().is_none()
		{
			return Err("PpoEnvBatch: needs a CTBR controller (the action is the CTBR head's per-bank raw decode)".into());
		}
		if !cfg.translation
		{
			return Err("PpoEnvBatch: needs translation (the reward and the preview read the position)".into());
		}
		if n_envs == 0 || n_envs > 65_536 || episode_steps == 0 || threads == 0 || threads > 64
		{
			return Err(format!("PpoEnvBatch: n_envs {n_envs} (1..=65536), episode_steps {episode_steps} (> 0), threads {threads} (1..=64)"));
		}
		if !(rw.crash_m.is_finite() && rw.crash_m > 0.0)
		{
			return Err(format!("PpoEnvBatch: crash_m {} must be finite and > 0", rw.crash_m));
		}
		let mut cfg = cfg.clone();
		cfg.steps_per_episode = episode_steps;
		if let (Some(p), Some(t)) = (head.obs().preview(), cfg.track.as_mut())
		{
			t.set_tail_s(p.points() as f64 * p.stride_s(), cfg.dt)?;
		}
		validate_train_regime(controller, &cfg)?;
		let obs_dim = head.in_dim();
		let act_dim = controller.num_motors();
		let tilt_rad = tilt_deg.unwrap_or(cfg.full_tilt_deg).to_radians();
		let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| format!("PpoEnvBatch: thread pool: {e}"))?;
		let envs = (0..n_envs).map(|i| PpoEnv::new(controller, &cfg, crate::controller::disturbance_episode_seed(seed, i as u64))).collect();
		Ok(PpoEnvBatch { envs, cfg, rw, episode_steps, tilt_rad, pool, obs_dim, act_dim })
	}

	pub(crate) fn reset_all(&mut self) -> Vec<StepOut>
	{
		let (cfg, rw, n, tilt) = (&self.cfg, &self.rw, self.episode_steps, self.tilt_rad);
		let envs = &mut self.envs;
		self.pool.install(|| envs.par_iter_mut().map(|e| e.reset(cfg, rw, n, tilt)).collect())
	}

	pub(crate) fn step_all(&mut self, actions: &[f32]) -> Result<Vec<StepOut>, String>
	{
		if actions.len() != self.envs.len() * self.act_dim
		{
			return Err(format!("PpoEnvBatch.step: {} actions, need n_envs {} × {}", actions.len(), self.envs.len(), self.act_dim));
		}
		let (cfg, rw, n, tilt, k) = (&self.cfg, &self.rw, self.episode_steps, self.tilt_rad, self.act_dim);
		let envs = &mut self.envs;
		self.pool.install(|| envs.par_iter_mut().zip(actions.par_chunks(k)).map(|(e, a)| e.step(a, cfg, rw, n, tilt)).collect())
	}
}

type StepArrays<'py> = (
	Bound<'py, numpy::PyArray1<f32>>,
	Bound<'py, numpy::PyArray1<f32>>,
	Bound<'py, numpy::PyArray1<f32>>,
	Bound<'py, numpy::PyArray1<u8>>,
	Bound<'py, numpy::PyArray1<f64>>,
	Bound<'py, numpy::PyArray1<u32>>,
);

fn to_arrays(py: Python<'_>, outs: Vec<StepOut>) -> StepArrays<'_>
{
	let n = outs.len();
	let mut obs = Vec::with_capacity(n * outs.first().map_or(0, |o| o.obs.len()));
	let (mut t, mut r, mut d, mut er, mut el) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
	for o in outs
	{
		obs.extend_from_slice(&o.obs);
		t.push(o.t_frac);
		r.push(o.reward);
		d.push(o.done as u8);
		er.push(o.ep_return);
		el.push(o.ep_len);
	}
	(obs.into_pyarray(py), t.into_pyarray(py), r.into_pyarray(py), d.into_pyarray(py), er.into_pyarray(py), el.into_pyarray(py))
}

#[pymethods]
impl PpoEnvBatch
{
	/// `controller` = a CTBR controller carrying the head whose observation the env emits (its
	/// weights are never read: the actions come from Python); `cfg` = the paired run's packed
	/// training config (plant, sensor, weather, tracking mix); `tilt_deg` = the initial-tilt
	/// magnitude (default the config's full tilt); `crash_m` = the loss-of-track distance (SimpleFlight
	/// reset_thres = 1.0, SF_RESET_THRES_M). The reward is SimpleFlight's code reward (sf_reward).
	#[new]
	#[pyo3(signature = (controller, cfg, n_envs, seed, episode_steps = 5000, tilt_deg = None, crash_m = SF_RESET_THRES_M, threads = 2))]
	#[allow(clippy::too_many_arguments)]
	fn new(
		controller: &WnnController,
		cfg: RewardGatedConfigPacked,
		n_envs: usize,
		seed: u64,
		episode_steps: usize,
		tilt_deg: Option<f64>,
		crash_m: f32,
		threads: usize,
	) -> PyResult<Self>
	{
		let rw = PpoReward { crash_m };
		Self::build(controller, &cfg, n_envs, seed, episode_steps, tilt_deg, rw, threads).map_err(pyo3::exceptions::PyValueError::new_err)
	}

	#[getter]
	fn obs_dim(&self) -> usize
	{
		self.obs_dim
	}

	#[getter]
	fn act_dim(&self) -> usize
	{
		self.act_dim
	}

	#[getter]
	fn n_envs(&self) -> usize
	{
		self.envs.len()
	}

	/// The physical steps per decision (the controller's action repeat) and per episode.
	#[getter]
	fn episode_steps(&self) -> usize
	{
		self.episode_steps
	}

	/// Start every env: (obs [n·obs_dim], t_frac [n], reward, done, ep_return, ep_len) — the
	/// last four zero.
	fn reset<'py>(&mut self, py: Python<'py>) -> StepArrays<'py>
	{
		let outs = py.allow_threads(|| self.reset_all());
		to_arrays(py, outs)
	}

	/// One decision for every env. `actions` float32 [n·act_dim] (each bank clamped to [0, 1]).
	/// Returns (obs, t_frac, reward, done, ep_return, ep_len); a done env has auto-reset (obs
	/// and t_frac are its new episode's) and reports its finished episode's return / length.
	fn step<'py>(&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, f32>) -> PyResult<StepArrays<'py>>
	{
		let a = actions.as_slice().map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("PpoEnvBatch.step: actions not contiguous float32: {e}")))?.to_vec();
		let outs = py.allow_threads(|| self.step_all(&a)).map_err(pyo3::exceptions::PyValueError::new_err)?;
		Ok(to_arrays(py, outs))
	}
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::ctrl101_phase_a_tests::{track_cfg, SPEC_MIX, SPEC_RAMP_FIG8};
	use crate::ctrl110_tests::sf_student;

	const RW: PpoReward = PpoReward { crash_m: SF_RESET_THRES_M };

	fn batch(n: usize, seed: u64, threads: usize, spec: &[f32; 7]) -> PpoEnvBatch
	{
		let c = sf_student("sf", 7);
		PpoEnvBatch::build(&c, &track_cfg(spec), n, seed, 1500, Some(10.0), RW, threads).expect("ppo env")
	}

	/// The PPO action path (override) == the deterministic head's forward path, bit for bit:
	/// an env fed the head's own output flies exactly the trajectory the head flies itself.
	#[test]
	fn ppo_override_flies_exactly_the_head_forward()
	{
		let cfg = track_cfg(&SPEC_RAMP_FIG8);
		let c = sf_student("sf", 8);
		let b = PpoEnvBatch::build(&c, &cfg, 1, 5, 1500, Some(10.0), RW, 1).unwrap();
		let (mut a, mut f) = (PpoEnv::new(&c, &b.cfg, 99), PpoEnv::new(&c, &b.cfg, 99));
		let head = c.mlp_head_ref().unwrap().clone();
		let mut oa = a.reset(&b.cfg, &RW, 1500, 0.1).obs;
		let of = f.reset(&b.cfg, &RW, 1500, 0.1).obs;
		assert_eq!(oa, of);
		let mut decisions = 0;
		for _ in 0..120
		{
			let mut act = [0.0f32; 4];
			head.forward(&oa, &mut act);
			// A: the PPO override with the head's own output.
			let ra = a.step(&act, &b.cfg, &RW, 1500, 0.1).unwrap();
			// F: the forward path (no override) on the identical pending decision.
			let (g, feats) = f.pending.take().unwrap();
			let pwm = f.c.step_decide(g, feats);
			assert_eq!(f.c.mlp_last_outputs().unwrap(), act.to_vec(), "the forward is the action A flew");
			let alive = f.fly(&pwm, &b.cfg, &RW);
			assert_eq!(alive, !ra.done || ra.ep_len > 0);
			if ra.done
			{
				break;
			}
			let Advance::Decision(next) = f.advance(&b.cfg, &RW, 1500) else { panic!("F ended where A did not") };
			assert_eq!(ra.obs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), next.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
			assert_eq!(a.sim.pos_truth().map(f32::to_bits), f.sim.pos_truth().map(f32::to_bits));
			oa = ra.obs;
			decisions += 1;
		}
		assert!(decisions > 50, "vacuous: only {decisions} decisions flown");
	}

	/// Shapes, reward range, auto-reset, determinism, and thread-count independence.
	#[test]
	fn ppo_batch_steps_deterministically_and_resets()
	{
		let run = |threads: usize| {
			let mut b = batch(6, 11, threads, &SPEC_MIX);
			let r0 = b.reset_all();
			assert!(r0.iter().all(|o| o.obs.len() == b.obs_dim && o.t_frac == 0.0));
			let mut rng = SmallRng::seed_from_u64(3);
			let mut log = Vec::new();
			let mut dones = 0;
			for _ in 0..400
			{
				let acts: Vec<f32> = (0..6 * 4).map(|_| rand::Rng::gen_range(&mut rng, 0.35f32..0.65)).collect();
				let out = b.step_all(&acts).unwrap();
				for o in &out
				{
					assert_eq!(o.obs.len(), b.obs_dim);
					assert!(o.obs.iter().all(|v| v.is_finite()));
					assert!((0.0..=12.0 + 1e-5).contains(&o.reward), "reward {}", o.reward);
					if o.done
					{
						dones += 1;
						assert!(o.t_frac == 0.0 && o.ep_len > 0, "a done env auto-resets");
					}
					log.push((o.reward.to_bits(), o.done, o.t_frac.to_bits()));
				}
			}
			(log, dones)
		};
		let (a, dones) = run(1);
		let (b, _) = run(3);
		assert!(dones > 0, "vacuous: no episode ended in 400 decisions");
		assert_eq!(a, b, "the thread count changed the rollout");
		let mut bad = batch(2, 1, 1, &SPEC_MIX);
		bad.reset_all();
		assert!(bad.step_all(&[0.5; 7]).is_err(), "wrong action width");
	}

	/// SimpleFlight's code reward against hand-computed values (track.py L479-515, Track.yaml weights).
	#[test]
	fn ppo_sf_reward_pins_hand_values()
	{
		let close = |a: f32, b: f64| ((a as f64) - b).abs() < 1e-5 * b.abs().max(1.0);
		// On the reference, level, no spin, no action change, past the first decision:
		// r_pos = 5, r_up = 0.5, r_spin = 0.5 -> 5 + 5·1 + 2 = 12 (the maximum).
		assert!(close(sf_reward(0.0, 1.0, 0.0, 0.0, false), 12.0));
		// First decision: no smoothness term -> 10.
		assert!(close(sf_reward(0.0, 1.0, 0.0, 0.0, true), 10.0));
		// d = 0.5 m, up_z = 0.8 (tiltage 0.2), yaw rate 1 rad/s (spin 1), du = 0.3:
		// r_pos = 5e^-0.5 = 3.0326532986; r_up = 0.5/1.04 = 0.4807692308; r_spin = 0.5/2 = 0.25;
		// r_smooth = 2e^-0.3 = 1.4816364413 -> 3.0326532986·1.7307692308 + 1.4816364413 = 6.7304594581.
		assert!(close(sf_reward(0.5, 0.8, 1.0, 0.3, false), 6.7304594581));
		// Yaw rate enters as rate^4: 2 rad/s -> spin 4, r_spin = 0.5/17; d = 1 -> r_pos = 5/e;
		// upside down (up_z = −1, tiltage 2) -> r_up = 0.5/5 = 0.1; first decision.
		// 1.8393972059·(1 + 0.1 + 0.0294117647) = 2.0774368443.
		assert!(close(sf_reward(1.0, -1.0, -2.0, 9.0, true), 2.0774368443));
		// The yaw-rate term is even in the rate; the bonus terms are gated by r_pos.
		assert_eq!(sf_reward(0.3, 0.9, 1.5, 0.1, false), sf_reward(0.3, 0.9, -1.5, 0.1, false));
		assert!(sf_reward(50.0, 1.0, 0.0, 0.0, true) < 1e-20);
	}

	#[test]
	fn ppo_refusals()
	{
		let cfg = track_cfg(&SPEC_MIX);
		let plain = crate::abi38_tests::ctbr_student(0, 10, 3);
		assert!(PpoEnvBatch::build(&plain, &cfg, 2, 1, 100, None, RW, 1).err().is_some_and(|e| e.contains("no MLP head")));
		let c = sf_student("sf", 9);
		assert!(PpoEnvBatch::build(&c, &cfg, 0, 1, 100, None, RW, 1).is_err());
		assert!(PpoEnvBatch::build(&c, &cfg, 2, 1, 100, None, PpoReward { crash_m: 0.0 }, 1).is_err());
		let mut e = PpoEnv::new(&c, &cfg, 1);
		assert!(e.step(&[0.5; 4], &cfg, &RW, 100, 0.1).is_err(), "step before reset");
	}
}
