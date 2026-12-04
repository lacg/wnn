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
//! REWARD (per decision, SimpleFlight eq. 4: r = r_task + λ·r_smooth, both in [0, 1]):
//!   r_task   = exp(−k_task · ‖p_ref − p‖₃) on the TRUE position after the decision's physical
//!              steps, against the reference row at that step and the run's altitude target
//!              (the reward is privileged, as in every sim RL setup);
//!   r_smooth = exp(−‖u_t − u_{t−1}‖₂), u = the decoded CTBR setpoint per bank / its range
//!              (SimpleFlight: r_aux = e^(−A), A = the action difference — Table I).
//! The paper does not print r_task; exp(−k·distance) with k_task = 1.2 is the OmniDrones tracking
//! reward SimpleFlight is built on [hypothesis, not verified against their code]. λ = 0.4 (paper).
//! TERMINATION: the D7 loss of track (3-D error > crash_m, the TEST rule) or a sim instability ⇒
//! done with reward 0 for that step (positive rewards make the early end the penalty); the
//! episode length ⇒ done too. The time-aware critic (SimpleFlight Factor 2: the critic reads
//! t) makes treating the time limit as terminal consistent: `t_frac` is returned for it.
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

/// The reward / termination constants.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PpoReward
{
	pub(crate) k_task: f32,
	pub(crate) lambda_smooth: f32,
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
		let (reward, done, obs) = match next
		{
			Advance::Decision(obs) => (self.reward(cfg, rw, du), false, obs),
			Advance::Truncated => (self.reward(cfg, rw, du), true, Vec::new()),
			Advance::Crashed => (0.0, true, Vec::new()),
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

	fn reward(&self, cfg: &RewardGatedConfigPacked, rw: &PpoReward, du: f32) -> f32
	{
		let r_task = (-rw.k_task * self.track_error(cfg.target_altitude)).exp();
		let r_smooth = (-du).exp();
		r_task + rw.lambda_smooth * r_smooth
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
		if !(rw.k_task.is_finite() && rw.k_task > 0.0 && rw.lambda_smooth.is_finite() && rw.lambda_smooth >= 0.0 && rw.crash_m.is_finite() && rw.crash_m > 0.0)
		{
			return Err(format!("PpoEnvBatch: reward constants {rw:?} must be finite, k_task > 0, lambda >= 0, crash_m > 0"));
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
	/// magnitude (default the config's full tilt).
	#[new]
	#[pyo3(signature = (controller, cfg, n_envs, seed, episode_steps = 5000, tilt_deg = None, k_task = 1.2, lambda_smooth = 0.4, crash_m = 1.0, threads = 2))]
	#[allow(clippy::too_many_arguments)]
	fn new(
		controller: &WnnController,
		cfg: RewardGatedConfigPacked,
		n_envs: usize,
		seed: u64,
		episode_steps: usize,
		tilt_deg: Option<f64>,
		k_task: f32,
		lambda_smooth: f32,
		crash_m: f32,
		threads: usize,
	) -> PyResult<Self>
	{
		let rw = PpoReward { k_task, lambda_smooth, crash_m };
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

	const RW: PpoReward = PpoReward { k_task: 1.2, lambda_smooth: 0.4, crash_m: 1.0 };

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
					assert!((0.0..=1.4 + 1e-6).contains(&o.reward), "reward {}", o.reward);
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

	#[test]
	fn ppo_refusals()
	{
		let cfg = track_cfg(&SPEC_MIX);
		let plain = crate::abi38_tests::ctbr_student(0, 10, 3);
		assert!(PpoEnvBatch::build(&plain, &cfg, 2, 1, 100, None, RW, 1).err().is_some_and(|e| e.contains("no MLP head")));
		let c = sf_student("sf", 9);
		assert!(PpoEnvBatch::build(&c, &cfg, 0, 1, 100, None, RW, 1).is_err());
		assert!(PpoEnvBatch::build(&c, &cfg, 2, 1, 100, None, PpoReward { k_task: 0.0, ..RW }, 1).is_err());
		let mut e = PpoEnv::new(&c, &cfg, 1);
		assert!(e.step(&[0.5; 4], &cfg, &RW, 100, 0.1).is_err(), "step before reset");
	}
}
