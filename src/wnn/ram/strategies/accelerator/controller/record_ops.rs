//! Reference-rollout RECORDERS, in Rust.
//!
//! Ports the last two per-STEP Python loops in the controller stack:
//!
//!   ga_memory.record_address_universe   -> record_address_universe
//!   arch_adaptation.record_input_entropy -> record_input_entropy
//!
//! Both drove a PID reference rollout from Python — 12 eps x 1500 steps and
//! 6 eps x 800 steps respectively — with a PyO3 `c.step()` per step, and then
//! either materialised a Python tuple per visited address per step, or ran a
//! Python loop over every sensor BIT per step (~10^6 interpreter operations).
//!
//! Initial conditions are INJECTED, not drawn here: `_sample_initial_state` runs
//! on numpy's PCG64 in Python and the (q0, omega0) pairs are passed in. That is
//! this codebase's established parity convention for episode ICs (see
//! dagger_train's pre-drawn ICs) and it is appropriate at this volume — a dozen
//! episodes, drawn once, not 10^9 per-cell draws. So these two ports are
//! BIT-EXACT: same ICs, same sim, same controller, same accumulation.

use crate::controller::{yaw_from_quat_rs, AttitudePidRs, AttitudeSim, WnnController};
use crate::dagger_train::RewardGatedConfigPacked;
use crate::episode_regime::OuterLoops;
use crate::optimal::{AllocLqrRs, Teacher};
use crate::stage1::Stage1Cfg;

/// SCOPE C STAGE 1: what the recorder needs to fly the VERTICAL channel.
///
/// WHY THE RECORDER NEEDS THIS AT ALL (13/08/2026). The MEMORY phase evolves
/// cells over the address universe this module records. With translation off,
/// obs_collective_cmd sits at the anchor and obs_alt_err/obs_vz sit at zero for
/// every step — so the recorded universe covers ONE degenerate slice of the
/// vertical feature space, and every address the controller actually visits
/// once altitude moves is MISSING from it. The memory GA then cannot reach the
/// cells that decide stage-1 behaviour. Same failure shape as the degenerate
/// thermometer ladder (ed921bac) and the L2 GPU plant omission: a rollout that
/// silently flies a different aircraft than the one being optimised.
///
/// `gravity`/`k_thrust` come from the airframe and are only used to derive the
/// per-episode hover collective (Stage1Cfg::collective_pwm), exactly as
/// cpu_score does — one implementation of that formula, not two.
pub struct RecorderStage1<'a>
{
	pub cfg: &'a Stage1Cfg,
	pub gravity: f32,
	pub k_thrust: f32,
}

/// Shannon entropy of a Bernoulli(p), in bits. Mirrors
/// arch_adaptation._binary_entropy including its 0/1 short-circuit.
#[inline]
fn binary_entropy(p: f64) -> f64
{
	if p <= 0.0 || p >= 1.0
	{
		return 0.0;
	}
	-(p * p.log2() + (1.0 - p) * (1.0 - p).log2())
}

/// Drive one episode of a PID reference rollout, calling `on_step` after each
/// controller step. Returns the number of steps actually taken (an episode ends
/// early if the sim goes unstable).
///
/// The ORDER matters and mirrors the Python exactly: read IMU, read quaternion,
/// step the CONTROLLER (which caches its layer inputs/addresses), observe, then
/// advance the sim with the PID's action.
/// The reference driver that holds the sim in its operating region while the
/// controller runs forward at each visited state. PID for the quad path;
/// allocator-LQR on the TRUE rotor table for the overactuated path (which must
/// go through step_n, not the 4-motor step).
pub enum Driver<'a>
{
	Pid(&'a mut AttitudePidRs),
	Alloc(&'a mut AllocLqrRs),
	/// CTRL-17 G2 (26/09/2026): the TRAINING teacher inside the training outer
	/// loops (altitude PD, and the position loop when xy is armed), built from the
	/// run's own packed config. The translating recorder used to drive the legacy
	/// 0.5-hover attitude PID with no outer loop — on a real airframe that does not
	/// even hover, so the universe was recorded on a climbing/falling vehicle.
	Cascade(CascadeDriver<'a>),
}

/// The training cascade as a reference driver (see Driver::Cascade).
pub struct CascadeDriver<'a>
{
	pub teacher: &'a mut Teacher,
	pub loops: OuterLoops,
	pub cfg: &'a RewardGatedConfigPacked,
	/// The action applied last step, for the mpcof observer (rollout twin).
	pub last_applied: [f32; 4],
	/// CTRL-155 A2 (ABI 101): the teacher's last CTBR label (the setpoint that flew), lent to a
	/// CTBR student with a5 / delta labels (WnnController::lend_ctbr_setpoint). 0 at reset.
	pub last_label: [f32; 4],
	/// ABI 38: the teacher's cascade as it FLIES — its motor command, or for a CTBR
	/// student its CTBR label through the student's own inner stage.
	pub pilot: crate::episode_regime::ExpertPilot,
	/// L3 (ABI 51): the episode's altitude integrators (OFF unless cfg.alt_integral) and
	/// this step's reads, sensed once at the start-of-step snapshot (`sense`): the flown
	/// cascade's on the truth, the student's alt_err observation on its sensed z (ABI 80).
	alt_int: crate::episode_regime::AltitudeSensing,
	alt: crate::episode_regime::AltSense,
}

impl<'a> CascadeDriver<'a>
{
	/// `student` is the controller being recorded: a CTBR student's teacher flies
	/// through the student's inner stage (ExpertPilot).
	pub fn new(teacher: &'a mut Teacher, cfg: &'a RewardGatedConfigPacked, student: &WnnController) -> Self
	{
		CascadeDriver {
			teacher,
			loops: OuterLoops::for_cfg(cfg),
			cfg,
			last_applied: [0.5; 4],
			last_label: [0.0; 4],
			pilot: crate::episode_regime::ExpertPilot::for_controller(student),
			alt_int: crate::episode_regime::AltitudeSensing::for_cfg(cfg),
			alt: crate::episode_regime::AltSense { law: (0.0, 0.0), obs: 0.0 },
		}
	}

	/// L3: sense this step's altitude reads (advances both integrators once).
	fn sense(&mut self, sim: &AttitudeSim) -> crate::episode_regime::AltSense
	{
		self.alt = self.alt_int.sense(sim, self.cfg.target_altitude);
		self.alt
	}

	fn drive(&mut self, sim: &mut AttitudeSim, q: [f32; 4], gyro: [f32; 3], target: [f32; 3]) -> [f32; 4]
	{
		self.teacher.observe(gyro, self.last_applied.map(|v| v as f64));
		let (label, flown) = self.pilot.command(&self.loops, self.teacher, sim, q, gyro, target, self.alt.law);
		let pwm = flown.map(|v| v as f32);
		self.last_label = label.map(|v| v as f32);
		sim.step(pwm);
		self.last_applied = pwm;
		pwm
	}
}

/// The MEMORY recorder's weather stream salt (ABI 38): a recorder episode's seed is
/// disturbance_episode_seed(RECORDER_WEATHER_SALT, ep) — a stream of its own,
/// disjoint from the trainer's loop rng and from every scorer pool.
const RECORDER_WEATHER_SALT: u64 = 0x7EC0_4DE5_A5A3_0038;
/// CTRL-101 (ABI 78): the recorder's per-episode reference draw (Driver::arm_reference).
const RECORDER_TRACK_SALT: u64 = 0x7EC0_4DE5_C101_0078;
/// ABI 89: the recorder's per-episode T/W-tail stream (Driver::tw_tail).
const RECORDER_TW_TAIL_SALT: u64 = 0x7EC0_4DE5_7717_0089;

impl Driver<'_>
{
	/// ABI 38: with per-episode training asymmetry on (dist_motor_asym_mag > 0) the
	/// training-cascade recorder flies the training weather — the per-episode ±mag
	/// airframe and the config's other weather — so the universe it records is the
	/// one the asymmetric trainer writes. With mag 0 the recorder stays the ABI-37
	/// clean-plant recorder, bit-identically (that the recorder flies NO weather at
	/// all is a pre-existing gap, a lineage decision left to Luiz).
	fn arm_weather(&self, sim: &mut AttitudeSim, ep: usize, tail: Option<crate::tw_tail::TailPlant>)
	{
		if let Driver::Cascade(c) = self
		{
			// CTRL-87 (ABI 68): a training lag spread also needs the training weather — its
			// draw is keyed on the episode's weather seed (arm_cfg_disturbance).
			// CTRL-89 (ABI 70): so does the training plant jitter (inertia / latency).
			// CTRL-100 (ABI 75): so does the student's position sensor (armed there).
			if c.cfg.dist_enabled
				&& (c.cfg.dist_motor_asym_mag > 0.0
					|| c.cfg.train_motor_lag_range.is_some()
					|| !c.cfg.plant_jitter().is_off()
					|| c.cfg.pos_sensor.is_some()
					|| c.cfg.train_tw_tail.is_some()
					|| c.cfg.ordinary_day.is_some())
			{
				// ABI 89: a T/W-tail episode flies the mix's wear (None ⇒ the seed's draw).
				let seed = crate::controller::disturbance_episode_seed(RECORDER_WEATHER_SALT, ep as u64);
				crate::dagger_train::arm_cfg_disturbance_wear(sim, c.cfg, seed, tail.map(|t| t.wear));
			}
		}
	}

	/// CTRL-219: the attitude recorder episode `ep` starts from as measured (the day arm_weather arms); `q` without one.
	fn measured_attitude(&self, ep: usize, q: [f32; 4]) -> [f32; 4]
	{
		match self
		{
			Driver::Cascade(c) => c.cfg.ordinary_day.map_or(q, |d| {
				d.draw(crate::controller::disturbance_episode_seed(RECORDER_WEATHER_SALT, ep as u64)).measured_attitude(q)
			}),
			_ => q,
		}
	}

	/// ABI 89: the T/W-tail mix's plant for recorder episode `ep` (training cascade only, keyed on
	/// its own salted stream — the recorder has no loop rng). Mix off ⇒ None.
	fn tw_tail(&self, ep: usize) -> Option<crate::tw_tail::TailPlant>
	{
		match self
		{
			Driver::Cascade(c) => c.cfg.tw_tail_for_seed(crate::controller::disturbance_episode_seed(RECORDER_TW_TAIL_SALT, ep as u64)),
			_ => None,
		}
	}

	/// ABI 89: whether the collective anchor follows the TRUE mass (a tail mass moves it) — false
	/// under anchor_nominal_mass, whose Stage1Cfg draws are already rebased onto the nominal hover.
	fn anchor_follows_mass(&self) -> bool
	{
		matches!(self, Driver::Cascade(c) if !c.cfg.anchor_nominal_mass)
	}

	/// CTRL-101 (ABI 78): on a tracking training config the cascade recorder flies the
	/// TRAINING reference mix (track_spec.rs), one draw per episode from its own salted seed
	/// (the recorder has no loop rng). Call after the episode's starts are set. No-op else.
	fn arm_reference(&self, sim: &mut AttitudeSim, ep: usize)
	{
		if let Driver::Cascade(c) = self
		{
			if let Some(spec) = c.cfg.track.as_ref()
			{
				use rand::SeedableRng;
				let seed = crate::controller::disturbance_episode_seed(RECORDER_TRACK_SALT, ep as u64);
				let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
				crate::episode_regime::arm_track_episode(sim, c.cfg, spec, &mut rng);
			}
		}
	}

	fn reset(&mut self)
	{
		match self
		{
			Driver::Pid(p) => p.reset(),
			Driver::Cascade(c) =>
			{
				c.teacher.reset();
				c.pilot.reset();
				c.alt_int.reset();
				c.last_applied = [0.5; 4];
				c.last_label = [0.0; 4];
			}
			Driver::Alloc(_) => {}
		}
	}
	/// L3: the training cascade senses its altitude-law inputs once per step, BEFORE
	/// the student's observation is set and before `drive`. Some(the STUDENT's sensed,
	/// integrator-shaped alt_err) only when its integrator is on; None keeps the
	/// recorder's own (target − measured z), bit-identically.
	fn sense_altitude(&mut self, sim: &AttitudeSim) -> Option<f32>
	{
		match self
		{
			Driver::Cascade(c) =>
			{
				let alt = c.sense(sim);
				c.alt_int.is_on().then_some(alt.obs)
			}
			_ => None,
		}
	}
	/// CTRL-92: arm the cascade driver's privileged teacher on the episode's true plant
	/// (no-op unless its cfg has teacher_privileged; the teacher flies — inner hover).
	fn arm_privileged(&mut self, sim: &AttitudeSim)
	{
		if let Driver::Cascade(c) = self
		{
			let _ = crate::privileged::arm_training_episode(c.teacher, sim, c.cfg, None);
		}
	}
	/// Whether this driver is the training cascade (it seeds the yaw anchor from
	/// the episode's true yaw, as the trainer and scorer do).
	fn is_cascade(&self) -> bool
	{
		matches!(self, Driver::Cascade(_))
	}
	/// CTRL-155 A2: the teacher's last CTBR label (zeros for the legacy drivers).
	fn last_ctbr_label(&self) -> [f32; 4]
	{
		match self
		{
			Driver::Cascade(d) => d.last_label,
			_ => [0.0; 4],
		}
	}
	/// CTRL-38 a1: lend the student the rate loop that flies (Cascade driver only —
	/// the other drivers have none; run_episode refuses rate-I with them).
	fn lend_flown_rate_stage(&self, c: &mut WnnController)
	{
		if let Driver::Cascade(d) = self
		{
			d.pilot.lend_flown_rate_stage(c);
		}
	}
	/// Advance the sim one step with the driver's action; returns the command that
	/// FLEW (every rotor) — what the student's applied-actuator state must read.
	fn drive(&mut self, sim: &mut AttitudeSim, q: [f32; 4], gyro: [f32; 3], target: [f32; 3]) -> Vec<f32>
	{
		match self
		{
			Driver::Pid(p) =>
			{
				let pwm = p.step_pub(q, gyro, target);
				sim.step(pwm);
				pwm.to_vec()
			}
			Driver::Alloc(a) =>
			{
				let pwm: Vec<f32> = a
					.step_alloc_rs(q, gyro, target)
					.into_iter()
					.map(|x| x as f32)
					.collect();
				let _ = sim.step_n_core(&pwm);
				pwm
			}
			Driver::Cascade(c) => c.drive(sim, q, gyro, target).to_vec(),
		}
	}

	/// CTRL-39: whether the flown command is a MOTOR command the student's own
	/// accumulator would hold in deploy (Pid/Cascade). The allocator path flies
	/// base + residual — the student's accumulator is the residual there, in deploy
	/// too — so it gets the applied command (observe) but no accumulator proxy.
	fn flies_student_coordinates(&self) -> bool
	{
		!matches!(self, Driver::Alloc(_))
	}
}

fn run_episode<F: FnMut(&WnnController, &[f32])>(
	c: &mut WnnController,
	sim: &mut AttitudeSim,
	driver: &mut Driver<'_>,
	q0: [f32; 4],
	om0: [f32; 3],
	target: [f32; 3],
	steps: usize,
	ep: usize,
	s1: Option<&RecorderStage1<'_>>,
	mut on_step: F,
) -> usize
{
	// CTRL-38 a1: only the training cascade has a flown rate loop to lend; the
	// legacy drivers would leave the rate-I feature integrating the untrained
	// student's zero setpoint — a universe deploy never visits. Refuse loudly.
	assert!(
		!c.cascade_reads_flown_rate() || driver.is_cascade(),
		"record_address_universe: obs_rate_i / obs_rate_err need the training-cascade recorder (pass reference_cfg) — \
		 the legacy PID/allocator drivers fly no firmware rate loop to read the integrator from"
	);
	sim.reset(Some(q0), Some(om0));
	driver.reset();
	// The cascade (translating) recorder seeds the heading from the episode's true
	// yaw like the trainer and scorer; the legacy drivers keep the 0.0 seed.
	let seen = driver.measured_attitude(ep, q0);
	c.reset(if driver.is_cascade() { yaw_from_quat_rs(seen) } else { 0.0 });
	c.seed_att_estimator(seen); // ABI 32: warm-start like the rivals (no-op when off)
	// STAGE 1: per-episode PLANT draw + vertical ICs, in cpu_score::score_one's
	// EXACT order — set_translation AFTER reset (reset zeroes z/vz), then the
	// anchor AFTER c.reset (which seeds the accumulators from the current
	// anchor). None ⇒ none of this runs ⇒ bit-identical to attitude-only.
	// ABI 89: the T/W-tail mix's plant (translating cascade recorder only; off ⇒ None).
	let tail = if s1.is_some() { driver.tw_tail(ep) } else { None };
	if let Some(s) = s1
	{
		sim
			.set_translation_core(tail.map_or(s.cfg.mass[ep], |t| t.mass))
			.expect("validated stage1 mass");
		sim.set_vertical_state(s.cfg.init_z[ep], s.cfg.init_vz[ep]);
		// CTRL-17 G2: the horizontal start (displaced at rest), which the recorder
		// was handed but never applied — x/y stayed 0 and the guard said green.
		if s.cfg.has_horizontal()
		{
			sim.set_horizontal_state(s.cfg.init_x[ep], s.cfg.init_y[ep], 0.0, 0.0);
		}
		let coll = match tail
		{
			Some(t) if driver.anchor_follows_mass() => s.cfg.collective_pwm_at(ep, t.mass, s.gravity, s.k_thrust),
			_ => s.cfg.collective_pwm(ep, s.gravity, s.k_thrust),
		};
		c.set_collective_anchor(coll);
		// CTRL-101: the training reference mix (cascade recorder on a tracking config).
		driver.arm_reference(sim, ep);
	}
	driver.arm_weather(sim, ep, tail);
	// CTRL-92: the privileged teacher flies this episode's true plant (translating
	// cascade recorder only: the mass draw is the stage-1 one).
	if s1.is_some()
	{
		driver.arm_privileged(sim);
	}
	// CTRL-39: the command that flew last step, as the student's applied-actuator
	// state must read it (the calibration sampler's protocol): at t = 0 the anchor.
	let mut flown_prev = [c.collective_anchor(); 4];
	let proxy_pwm = c.obs_pwm_flag() && driver.flies_student_coordinates();
	// CTRL-155 A2: only the training cascade flies a CTBR label to lend.
	assert!(
		!c.needs_ctbr_setpoint_proxy() || driver.is_cascade(),
		"record_address_universe: obs_sp_prev / CTBR delta labels need the training-cascade recorder (pass \
		 reference_cfg) — the legacy drivers fly no CTBR setpoint for the student's accumulator"
	);
	let proxy_sp = c.needs_ctbr_setpoint_proxy();
	let mut n = 0usize;
	for _ in 0..steps
	{
		if sim.is_unstable()
		{
			break;
		}
		let (gyro, accel) = sim.read_imu();
		// L3: the cascade's altitude-law inputs for this step (integrator advanced once).
		let alt_err_eff = driver.sense_altitude(sim);
		// STAGE 1: same start-of-step snapshot the IMU is read at, matching
		// cpu_score::score_one so the recorded addresses are the ones scoring
		// will actually visit.
		if let Some(s) = s1
		{
			// CTRL-100: the student's MEASURED state (the truth without a sensor).
			let [hx, hy, hz, hvx, hvy, hvz] = sim.pos_obs();
			c.set_vertical_obs(
				s.cfg.collective_pwm(ep, s.gravity, s.k_thrust),
				alt_err_eff.unwrap_or(s.cfg.target_altitude - hz),
				hvz,
			);
			// G2: the live horizontal observation (zeros while xy is unarmed —
			// the sim never leaves the origin), the scorer's exact expression.
			// CTRL-101: against the armed reference when tracking.
			crate::episode_regime::feed_horizontal_obs(c, sim, [hx, hy, hz, hvx, hvy, hvz], s.cfg.target_altitude);
		}
		let q = sim.quaternion();
		driver.lend_flown_rate_stage(c); // CTRL-38 a1 (no-op unless obs_rate_i)
		// CTRL-39: under obs_pwm the student's accumulator holds the command that
		// FLEW, as it does in deploy (the teacher flies here, not the student).
		if proxy_pwm
		{
			c.set_pwm_accumulator(flown_prev);
		}
		if proxy_sp
		{
			c.lend_ctbr_setpoint(driver.last_ctbr_label());
		}
		c.step(gyro, accel, target);
		n += 1;
		let flown = driver.drive(sim, q, gyro, target);
		// CTRL-39 (was CTRL-38 for the cascade d̂ only): every applied-actuator state
		// of the student — the motor-level d̂ observer, the lagged obs_pwm actuator
		// twin, the cascade d̂ — reads what the plant ACTUALLY received, exactly as
		// in DAgger and calibration. Before ABI 42 the recorder left pwm_applied at
		// the student's own (discarded) command: train ≠ deploy.
		c.observe_applied_slice(&flown);
		if flown.len() >= 4
		{
			flown_prev = [flown[0], flown[1], flown[2], flown[3]];
		}
		// After observe: step()'s cached layer inputs/addresses are untouched by it,
		// and the hook sees the command that flew this step.
		on_step(c, &flown);
	}
	n
}

/// CTRL-39 test hook: one recorder episode's per-step (feature vector, command that
/// flew) — the regression test checks the student's applied-actuator features
/// against the flown stream.
#[cfg(test)]
pub(crate) fn record_feature_stream(
	c: &mut WnnController,
	sim: &mut AttitudeSim,
	driver: &mut Driver<'_>,
	q0: [f32; 4],
	om0: [f32; 3],
	steps: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>)
{
	let (mut feats, mut flown) = (Vec::new(), Vec::new());
	run_episode(c, sim, driver, q0, om0, [0.0; 3], steps, 0, None, |c, f| {
		feats.push(c.last_feature_vector_ref().to_vec());
		flown.push(f.to_vec());
	});
	(feats, flown)
}

/// Cells the controller VISITS along reference rollouts, as sorted-unique
/// (neuron, address) pairs per layer.
///
/// Mirrors `record_address_universe`: the universe is what a MEMORY-phase genome
/// evolves over, so it must be deterministic — the returned vectors are sorted,
/// exactly as the Python `sorted(state_set)` was.
pub fn record_address_universe(
	c: &mut WnnController,
	sim: &mut AttitudeSim,
	driver: &mut Driver<'_>,
	init_q: &[[f32; 4]],
	init_om: &[[f32; 3]],
	target: [f32; 3],
	steps: usize,
	s1: Option<&RecorderStage1<'_>>,
) -> (Vec<(usize, u64)>, Vec<(usize, u64)>)
{
	use std::collections::HashSet;
	// ABI 35: the student's d̂ observer subtracts the plant's LAGGED actuator — same T as the plant.
	c.set_observer_actuator_core(sim.actuator());
	let mut state_set: HashSet<(usize, u64)> = HashSet::new();
	let mut out_set: HashSet<(usize, u64)> = HashSet::new();

	for ep in 0..init_q.len().min(init_om.len())
	{
		run_episode(
			c,
			sim,
			driver,
			init_q[ep],
			init_om[ep],
			target,
			steps,
			ep,
			s1,
			|c, _| {
				state_set.extend(c.last_state_addresses_pub());
				out_set.extend(c.last_output_addresses_pub());
			},
		);
	}
	let mut s: Vec<(usize, u64)> = state_set.into_iter().collect();
	let mut o: Vec<(usize, u64)> = out_set.into_iter().collect();
	s.sort_unstable();
	o.sort_unstable();
	(s, o)
}

/// Per-input-bit activation ENTROPY over a PID reference rollout.
///
/// Mirrors `record_input_entropy`, including the empty-rollout contract: if no
/// step ran, return all-zero entropies rather than dividing by zero.
pub fn record_input_entropy(
	c: &mut WnnController,
	init_q: &[[f32; 4]],
	init_om: &[[f32; 3]],
	target: [f32; 3],
	steps: usize,
	sensor_window: usize,
	sensor_frame: usize,
) -> (Vec<f64>, Vec<f64>)
{
	let mut sim = AttitudeSim::new(0.001, 0.075, 2.4, 0.05, [0.0023, 0.0023, 0.0046], 9.81);
	let mut pid = AttitudePidRs::new_default();
	let mut driver = Driver::Pid(&mut pid);
	let mut s_act = vec![0usize; sensor_window];
	let mut o_act = vec![0usize; sensor_frame];
	let mut nsteps = 0usize;

	for ep in 0..init_q.len().min(init_om.len())
	{
		// Entropy profiling is attitude-only by construction (it ranks SENSOR bits
		// on the legacy plant); no stage-1 channel ⇒ None keeps it bit-identical.
		nsteps += run_episode(
			c,
			&mut sim,
			&mut driver,
			init_q[ep],
			init_om[ep],
			target,
			steps,
			ep,
			None,
			|c, _| {
				let si = c.last_state_layer_input_ref();
				for i in 0..sensor_window.min(si.len())
				{
					if si[i]
					{
						s_act[i] += 1;
					}
				}
				let oi = c.last_output_layer_input_ref();
				for i in 0..sensor_frame.min(oi.len())
				{
					if oi[i]
					{
						o_act[i] += 1;
					}
				}
			},
		);
	}
	if nsteps == 0
	{
		return (vec![0.0; sensor_window], vec![0.0; sensor_frame]);
	}
	let n = nsteps as f64;
	(
		s_act
			.iter()
			.map(|&a| binary_entropy(a as f64 / n))
			.collect(),
		o_act
			.iter()
			.map(|&a| binary_entropy(a as f64 / n))
			.collect(),
	)
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// SCOPE C STAGE 1 regression (13/08/2026). The MEMORY phase evolves cells
	/// over the universe this module records. Before the fix the recorder flew a
	/// NON-TRANSLATING plant, so obs_collective_cmd sat at the anchor and
	/// obs_alt_err/obs_vz sat at zero for every step of every episode: the
	/// universe covered ONE degenerate slice, and every address reached once
	/// altitude moved was missing from it.
	///
	/// The assertion is the property that matters, not a golden count: turning
	/// the vertical channel on must CHANGE which addresses are visited. If these
	/// two universes were ever equal again, the channel would be dead and the
	/// memory stage silently blind to it.
	#[test]
	fn stage1_vertical_channel_changes_the_recorded_universe()
	{
		let (mass, g, k) = (0.0393f32, 9.81f32, 0.2f32);
		let eps = 3usize;
		let cfg = Stage1Cfg {
			target_altitude: 0.0,
			lambda_alt: 0.0,
			// Start each episode OFF the target with vertical motion, which is
			// exactly what a degenerate recorder never sees.
			init_z: vec![0.5, -0.5, 0.0],
			init_vz: vec![0.0, 0.0, 0.4],
			mass: vec![mass; eps],
			collective_frac: vec![0.0, 0.1, -0.1],
			lambda_pos: 0.0,
			init_x: vec![],
			init_y: vec![],
			plant: crate::plant_opts::PlantOpts::OFF,
			att_ref: crate::att_err_ref::AttErrRef::LEVEL,
			alt_int: crate::altitude_integrator::AltitudeIntegrator::OFF,
			stress: crate::stress_opts::StressOpts::OFF,
			ep_motor_lag: Vec::new(),
			ep_plant: crate::plant_jitter::EpisodePlant::OFF,
			pos_sensor: None,
			track: None,
		};
		cfg.validate(eps).expect("fixture must be well-formed");

		let init_q: Vec<[f32; 4]> = vec![[1.0, 0.0, 0.0, 0.0]; eps];
		let init_om: Vec<[f32; 3]> = vec![[0.05, -0.05, 0.0]; eps];

		let record = |s1: Option<&RecorderStage1<'_>>| {
			let mut c = stage1_recorder_controller();
			let mut sim = AttitudeSim::new(0.001, 0.0707, k, 0.0057, [1.66e-5, 1.66e-5, 2.93e-5], g);
			let mut pid = AttitudePidRs::new_default();
			let mut d = Driver::Pid(&mut pid);
			record_address_universe(
				&mut c, &mut sim, &mut d, &init_q, &init_om, [0.0; 3], 400, s1,
			)
		};

		let (s_off, o_off) = record(None);
		let s1 = RecorderStage1 {
			cfg: &cfg,
			gravity: g,
			k_thrust: k,
		};
		let (s_on, o_on) = record(Some(&s1));

		assert!(
			!o_off.is_empty() && !o_on.is_empty(),
			"both rollouts must actually visit addresses, got {} / {}",
			o_off.len(),
			o_on.len()
		);
		assert_ne!(
			o_on, o_off,
			"the stage-1 vertical channel must change the recorded OUTPUT universe \
			 — identical means the recorder is flying a non-translating plant again, \
			 which is the bug that made the MEMORY phase meaningless for stage 1"
		);
		// sn=0 here, so the state universe is empty on both sides; assert that
		// rather than let a future sn>0 change slip past unnoticed.
		assert!(
			s_off.is_empty() && s_on.is_empty(),
			"fixture is sn=0; a non-empty state universe means the fixture changed"
		);
	}

	/// sn=0, 12-feature (9 base + the three vertical) controller for the
	/// recorder test. Thresholds straddle the vertical ranges or the thermometer
	/// saturates and the test goes blind — same care as the Metal parity fixture.
	fn stage1_recorder_controller() -> WnnController
	{
		let (num_motors, levels, bpf, window, obpn) = (4usize, 4usize, 3usize, 2usize, 8usize);
		let frame_bits = 12 * bpf;
		let thresholds: Vec<f32> = (0..frame_bits)
			.map(|i| {
				let f = i / bpf;
				let step = (i % bpf) as f32 - 1.0;
				if f >= 9
				{
					step * 0.2
				}
				else
				{
					step * 2.0
				}
			})
			.collect();
		let output_connections: Vec<i64> = (0..num_motors * levels * obpn)
			.map(|i| (i * 7 % frame_bits) as i64)
			.collect();
		WnnController::new_core(
			num_motors,
			levels,
			bpf,
			window,
			0,
			0,
			obpn,
			thresholds,
			Vec::new(),
			output_connections,
			false,
			0.15,
			0.98,
			1.0,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			0.99,
			1.0,
			0.001,
			false,
			1,
			ram_core::neuron_memory::BINARY,
			None,
			None,
			0.05,
			false,
			0.30,
			true,
			true,
			true, // stage-1 vertical channel ON
			false,
			false, // stage-2 horizontal channel OFF
			false, // arm D output_full_window OFF (legacy)
			1,     // frame_stride = 1 (legacy every-step window)
		)
		.expect("recorder fixture must construct")
	}

	#[test]
	fn binary_entropy_endpoints_and_peak()
	{
		assert_eq!(binary_entropy(0.0), 0.0);
		assert_eq!(binary_entropy(1.0), 0.0);
		assert_eq!(binary_entropy(-0.5), 0.0, "out-of-range must clamp to 0");
		assert!(
			(binary_entropy(0.5) - 1.0).abs() < 1e-12,
			"p=0.5 must be exactly 1 bit"
		);
		// symmetric
		assert!((binary_entropy(0.25) - binary_entropy(0.75)).abs() < 1e-12);
	}
}
