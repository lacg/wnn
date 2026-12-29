//! The per-episode REGIME every trainer-side rollout flies (CTRL-17, 26/09/2026).
//!
//! WHY THIS FILE EXISTS. The DAgger training rollout (`rollout_and_label_rs`) was
//! the only rollout that set up a translating episode correctly: the mass draw,
//! the vertical and horizontal starts, the collective anchor, the live per-step
//! observations and the full outer-loop cascade on the teacher. The three rollouts
//! AROUND it — the per-round checkpoint eval, the threshold-calibration sampler and
//! the MEMORY address recorder — each carried their own partial copy (or none), so
//! they flew a different world than the one the student is trained and scored in
//! (docs/ctrl17_stage2_trainer_audit.md G1-G4). Every one of them now calls these
//! helpers, so there is ONE definition of "a training episode" and a new channel
//! cannot reach one rollout and miss the others.
//!
//! Every helper is inert when `cfg.translation` is off: no rng draw, no call on
//! the sim or controller. Attitude-only runs are therefore byte-identical.

use crate::altitude_integrator::AltitudeIntegrator;
use crate::altitude_pd::AltitudePd;
use crate::att_err_ref::AttErrRef;
use crate::controller::{compute_reward, compute_reward_stage2, AttitudeSim, WnnController};
use crate::dagger_train::RewardGatedConfigPacked;
use crate::optimal::Teacher;
use crate::position_loop::PositionLoop;
use rand::rngs::SmallRng;
use rand::Rng;

/// A symmetric jitter draw, U(-mag, +mag). mag == 0 draws NOTHING from the rng —
/// that is what keeps a translation-off run's random sequence untouched.
#[inline]
pub(crate) fn jitter_sym(rng: &mut SmallRng, mag: f32) -> f32
{
	if mag == 0.0
	{
		return 0.0;
	}
	rng.gen_range(-mag..mag)
}

/// The teacher's outer position loop. None unless the config arms the horizontal
/// channel (translation && xy_offset > 0), keeping every stage-1 teacher identical.
/// CTRL-152 (ABI 97): its ω_n is the TEACHER's (cfg.teacher_omega(): teacher_pos_omega, else
/// pos_omega); the G5 reference (att_err_ref_for) keeps pos_omega.
pub(crate) fn pos_loop_for(cfg: &RewardGatedConfigPacked) -> Option<PositionLoop>
{
	if !cfg.translation || cfg.xy_offset <= 0.0
	{
		return None;
	}
	Some(
		PositionLoop::from_plant(
			cfg.af_gravity as f64,
			cfg.teacher_omega() as f64,
			cfg.pos_zeta as f64,
			cfg.pos_max_tilt_rad as f64,
		)
		.expect("stage-2 position loop must derive from the config's plant"),
	)
}

/// The teacher's outer altitude PD, derived from the config's own plant (never
/// guessed). None when translation is off.
pub(crate) fn alt_pd_for(cfg: &RewardGatedConfigPacked) -> Option<AltitudePd>
{
	if !cfg.translation
	{
		return None;
	}
	AltitudePd::from_plant(
		cfg.af_mass as f64,
		cfg.af_gravity as f64,
		cfg.af_k_thrust as f64,
		cfg.alt_pd_omega as f64,
		cfg.alt_pd_zeta as f64,
		cfg.alt_pd_max_delta as f64,
	)
	.ok()
}

/// L3 (ABI 51): the episode's altitude integrator for a config — built on the SAME
/// altitude PD the teacher's outer loop uses (alt_pd_for), so the label, the rivals
/// and the student's observation share one law. OFF when cfg.alt_integral == 0 or
/// translation is off (validate_alt_integral refuses the second with a mode set).
pub(crate) fn alt_integrator_for(cfg: &RewardGatedConfigPacked) -> AltitudeIntegrator
{
	let (Some(pd), Ok(mode)) = (alt_pd_for(cfg), crate::altitude_integrator::AltIntegralMode::from_u8(cfg.alt_integral))
	else
	{
		return AltitudeIntegrator::OFF;
	};
	AltitudeIntegrator::new(mode, &pd, cfg.af_gravity as f64, cfg.dt as f32)
		.expect("alt_integral validated at construction (validate_alt_integral)")
}

/// L3: THIS step's TRUE altitude-law inputs (alt_err_eff, vz_eff), at the start-of-step
/// snapshot — what the teacher's altitude PD reads (OuterLoops::expert / expert_ctbr).
/// Advances `alt_int`: call exactly once per physical step. With the integrator off this
/// is the raw (target − z, vz) every host computed before ABI 51, bit-for-bit. Training
/// hosts go through `AltitudeSensing`, which pairs it with the student's sensed twin.
#[inline]
pub(crate) fn sense_altitude(alt_int: &mut AltitudeIntegrator, sim: &AttitudeSim, target_altitude: f32) -> (f32, f32)
{
	alt_int.shape(target_altitude - sim.altitude_rs(), sim.vertical_velocity_rs())
}

/// ABI 80 (CTRL-103): one step's altitude reads for a training host.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AltSense
{
	/// The TEACHER's altitude-law inputs (alt_err_eff, vz_eff) on the TRUE state.
	pub law: (f32, f32),
	/// The STUDENT's `alt_err` observation: its own integrator's shaping of the MEASURED
	/// error (target − pos_obs z, pos_obs vz) — the cpu_score / Metal scorers' expression.
	pub obs: f32,
}

/// ABI 80 (CTRL-103): a training episode's TWO altitude integrators. The privileged teacher
/// labels on the truth; the student integrates what its position sensor MEASURES (the same
/// law the scorers already shape on `pos_obs`). Both are built from the one config
/// (alt_integrator_for), so with no sensor armed `pos_obs` IS the truth and the two run on
/// identical inputs — `obs == law.0` bit for bit, the ABI-79 single-integrator rollout. With
/// the integrator off both are the identity: `obs` = target − measured z, the ABI-75 sensor
/// expression.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AltitudeSensing
{
	truth: AltitudeIntegrator,
	sensed: AltitudeIntegrator,
}

impl AltitudeSensing
{
	/// Fresh per episode (both integrals zero).
	pub(crate) fn for_cfg(cfg: &RewardGatedConfigPacked) -> Self
	{
		let i = alt_integrator_for(cfg);
		AltitudeSensing { truth: i, sensed: i }
	}

	pub(crate) fn reset(&mut self)
	{
		self.truth.reset();
		self.sensed.reset();
	}

	pub(crate) fn is_on(&self) -> bool
	{
		self.truth.is_on()
	}

	/// The teacher's integral and the student's (m·s), as they stand.
	#[cfg(test)]
	pub(crate) fn integrals(&self) -> (f32, f32)
	{
		(self.truth.integral(), self.sensed.integral())
	}

	/// This physical step's reads at the start-of-step snapshot; advances BOTH integrators
	/// once. Call exactly once per step, before the student's observation and the label.
	#[inline]
	pub(crate) fn sense(&mut self, sim: &AttitudeSim, target_altitude: f32) -> AltSense
	{
		let law = sense_altitude(&mut self.truth, sim, target_altitude);
		let m = sim.pos_obs();
		let (obs, _) = self.sensed.shape(target_altitude - m[2], m[5]);
		AltSense { law, obs }
	}
}

/// This episode's translation PLANT draw and starts, taken from the loop rng in the
/// order the trainer has always used (mass, z0, vz0, [x0, y0], collective jitter).
/// Call AFTER `sim.reset` (reset zeroes the translational state). Returns the
/// episode's commanded collective in ABSOLUTE pwm — 0.0 when translation is off,
/// in which case nothing is drawn and the sim is untouched.
/// Test-only since ABI 89: every host draws through draw_training_episode (the mix-off identity
/// with this + apply_cfg_disturbance is pinned by twtail_tests).
#[cfg(test)]
pub(crate) fn draw_translation_episode(
	sim: &mut AttitudeSim,
	cfg: &RewardGatedConfigPacked,
	rng: &mut SmallRng,
) -> f32
{
	draw_translation_episode_at(sim, cfg, rng, None)
}

/// A TRAINING episode's plant + starts + weather, in the trainer's draw order: the T/W-tail
/// mix's verdict (ABI 89; mix off ⇒ no draw), draw_translation_episode, then the weather
/// (dagger_train::apply_cfg_disturbance). A tail episode flies the mix's mass and wear in place
/// of the ordinary draws (which are still consumed, so every other draw keeps its slot).
/// Returns the episode's commanded collective, as draw_translation_episode.
pub(crate) fn draw_training_episode(sim: &mut AttitudeSim, cfg: &RewardGatedConfigPacked, rng: &mut SmallRng) -> f32
{
	let tail = cfg.tw_tail_draw(rng);
	let collective = draw_translation_episode_at(sim, cfg, rng, tail.map(|t| t.mass));
	crate::dagger_train::apply_cfg_disturbance_wear(sim, cfg, rng, tail.map(|t| t.wear));
	collective
}

/// draw_translation_episode with the episode's mass optionally fixed (the T/W-tail mix): the
/// mass draw is consumed either way; `mass` (when Some) is the plant's and the true anchor's.
pub(crate) fn draw_translation_episode_at(
	sim: &mut AttitudeSim,
	cfg: &RewardGatedConfigPacked,
	rng: &mut SmallRng,
	mass: Option<f32>,
) -> f32
{
	if !cfg.translation
	{
		return 0.0;
	}
	let drawn = crate::train_mass_range::draw_mass(cfg, rng);
	let m = mass.unwrap_or(drawn);
	sim
		.set_translation_core(m)
		.expect("stage-1 mass must be positive");
	sim.set_vertical_state(
		jitter_sym(rng, cfg.alt_offset),
		jitter_sym(rng, cfg.init_vz),
	);
	// STAGE 2: displaced, at rest unless init_vxy > 0. Gated on xy_offset > 0 so a
	// stage-1 config draws nothing here and its rng sequence is untouched.
	if cfg.xy_offset > 0.0
	{
		let x0 = jitter_sym(rng, cfg.xy_offset);
		let y0 = jitter_sym(rng, cfg.xy_offset);
		// ABI 48: initial horizontal velocity (training-only, idea #4). Drawn AFTER
		// x0/y0; init_vxy == 0 draws nothing, so the ABI-47 sequence is intact.
		let vx0 = jitter_sym(rng, cfg.init_vxy);
		let vy0 = jitter_sym(rng, cfg.init_vxy);
		sim.set_horizontal_state(x0, y0, vx0, vy0);
	}
	// CTRL-83 D2: the anchor's mass — the true draw (ABI 65), or the nominal one when the
	// lineage trains on what a real outer loop knows (anchor_nominal_mass).
	let m_anchor = if cfg.anchor_nominal_mass { cfg.af_mass } else { m };
	let hover = (m_anchor * cfg.af_gravity / (4.0 * cfg.af_k_thrust)).sqrt();
	let collective = (hover * (1.0 + jitter_sym(rng, cfg.collective_jitter))).clamp(0.0, 1.0);
	// CTRL-101 (ABI 78): the episode's reference, drawn AFTER the collective jitter (track
	// off ⇒ nothing drawn, nothing armed — the ABI-76 sequence).
	if let Some(spec) = cfg.track.as_ref()
	{
		arm_track_episode(sim, cfg, spec, rng);
	}
	collective
}

/// CTRL-101 (ABI 78): draw this TRAINING episode's reference (track_spec.rs), build its
/// table and arm it on the sim. An at-speed start adds v_ref(0) to the drawn velocity (the
/// drawn x0 / y0 are the offset from p_ref(0) = 0, so they stand).
pub(crate) fn arm_track_episode(sim: &mut AttitudeSim, cfg: &RewardGatedConfigPacked, spec: &crate::track_spec::TrackSpec, rng: &mut SmallRng)
{
	let draw = spec.draw(rng, false);
	let lead = crate::ref_table::RefTable::lead_steps(spec.lead_s(), cfg.dt).expect("track lead validated by TrackSpec");
	// CTRL-110: + the preview tail (0 ⇒ the ABI-83 table, row for row).
	let tail = crate::ref_table::RefTable::tail_steps(spec.tail_s(), cfg.dt).expect("track tail validated by TrackSpec::set_tail_s");
	let tab = crate::ref_table::RefTable::build_tail(&draw.traj, cfg.steps_per_episode, cfg.dt, lead, tail);
	if draw.at_speed
	{
		let [x, y, _, vx, vy, _] = sim.pos_truth();
		let r = tab.row(0);
		sim.set_horizontal_state(x, y, vx + r[2], vy + r[3]);
	}
	sim.arm_reference(Some(std::sync::Arc::new(tab)));
}

/// CTRL-147 (ABI 91): the start of a STUDENT-driven training episode — the PPO env's (CTRL-110)
/// and the teacher-free trainer's (reward_writes.rs) — in the trainer's draw order: the initial
/// state, the plant / reference / weather draw (draw_training_episode), the controller reset, its
/// estimator seed and the collective anchor. No teacher exists here. Returns the episode's
/// commanded collective (0.0 without translation).
pub(crate) fn start_student_episode(
	c: &mut WnnController,
	sim: &mut AttitudeSim,
	rng: &mut SmallRng,
	cfg: &RewardGatedConfigPacked,
	tilt_rad: f64,
) -> f32
{
	let (q, w) = crate::dagger_train::sample_initial_state(
		rng,
		tilt_rad,
		cfg.max_initial_yaw_rad,
		cfg.max_initial_body_rate,
		cfg.max_initial_yaw_rate,
		[cfg.active_roll, cfg.active_pitch, cfg.active_yaw],
	);
	sim.reset(Some(q), Some(w));
	let coll = draw_training_episode(sim, cfg, rng);
	let seen = sim.measured_attitude(q); // CTRL-219: `q` without an ordinary day
	c.reset(crate::controller::yaw_from_quat_rs(seen));
	c.seed_att_estimator(seen);
	anchor_controller(c, cfg, coll);
	coll
}

/// Anchor the delta accumulator at the episode's commanded collective. Call AFTER
/// `controller.reset` (reset seeds the accumulators from the current anchor).
pub(crate) fn anchor_controller(
	controller: &mut WnnController,
	cfg: &RewardGatedConfigPacked,
	collective_pwm: f32,
)
{
	if cfg.translation
	{
		controller.set_collective_anchor(collective_pwm);
	}
}

/// Hand the controller THIS step's live vertical and horizontal observation, read
/// at the same start-of-step snapshot as the IMU — the exact twin of the scorers.
/// Target is the origin at `target_altitude`, so the errors are target − state.
/// `alt_err` is this step's `AltitudeSensing::sense(..).obs` — the STUDENT's altitude
/// error (L3: its own integrator's shaping of the measured error when on, target −
/// measured z otherwise). The vz observation stays the raw (measured) velocity. CTRL-100:
/// with a position sensor armed the student reads the MEASURED state; the teacher
/// (OuterLoops) keeps the truth.
pub(crate) fn feed_live_obs(
	controller: &mut WnnController,
	sim: &AttitudeSim,
	cfg: &RewardGatedConfigPacked,
	collective_pwm: f32,
	alt_err: f32,
)
{
	if !cfg.translation
	{
		return;
	}
	// CTRL-100 (ABI 75): the student reads its position SENSOR (the truth, bit for bit,
	// when none is armed). ABI 80: `alt_err` is already the student's sensed (and, under L3,
	// its own integrator-shaped) error — AltitudeSensing::sense.
	let m = sim.pos_obs();
	controller.set_vertical_obs(collective_pwm, alt_err, m[5]);
	feed_horizontal_obs(controller, sim, m, cfg.target_altitude);
}

/// The student's horizontal (and, CTRL-101, reference) observation at THIS step from its
/// measured state `m`: the origin target (e = −p) on the hold task — the ABI-76 expression
/// — or the armed reference's row (e = p_ref − p, ev = v_ref − v, ar = a_ref(t + τ)). The one
/// definition every CPU host (trainer, calibration, recorder, scorers) feeds through.
/// CTRL-110 (ABI 84): when the controller's MLP head reads a reference PREVIEW, this also feeds
/// the world-frame block (ref_preview.rs) against `z_ref`, the run's altitude target; nothing is
/// computed otherwise (every other controller: the ABI-83 feed, bit for bit).
#[inline]
pub(crate) fn feed_horizontal_obs(controller: &mut WnnController, sim: &AttitudeSim, m: [f32; 6], z_ref: f32)
{
	match sim.reference()
	{
		None => controller.set_horizontal_obs(-m[0], -m[1], m[3], m[4]),
		Some((tab, k)) =>
		{
			let (h, r) = tab.student_obs(k, m);
			controller.set_horizontal_obs(h[0], h[1], h[2], h[3]);
			controller.set_reference_obs(r);
		}
	}
	if let Some(p) = controller.mlp_preview()
	{
		let stride = p.stride_steps(controller.physical_dt() as f64).expect("preview stride validated at head install");
		let mut v = Vec::with_capacity(p.dim());
		p.compute_into(sim.reference(), m, z_ref, stride, &mut v);
		controller.set_preview_obs_world(&v);
	}
}

/// The teacher's outer loops for a config: the altitude PD under translation and
/// the position loop when the horizontal channel is armed.
pub(crate) struct OuterLoops
{
	alt_pd: Option<AltitudePd>,
	pos: Option<PositionLoop>,
	/// CTRL-101 (ABI 78): the tracking law, flown whenever the sim carries a reference
	/// (hold-kind episodes included: their table is zero). None ⇒ the ABI-76 teacher.
	track: Option<crate::track_law::TrackLaw>,
}

/// CTRL-101: the training teacher's tracking law for a config (None unless `cfg.track`):
/// the config's position loop, the TRUE plant's drag (Amendment 1), the nominal hover.
pub(crate) fn track_law_for(cfg: &RewardGatedConfigPacked) -> Option<crate::track_law::TrackLaw>
{
	cfg.track.as_ref()?;
	let pl = pos_loop_for(cfg)?;
	let anchor = crate::dagger_train::nominal_hover_pwm(cfg.af_pid_hover_n, cfg.af_mass, cfg.af_gravity, cfg.af_k_thrust);
	Some(crate::track_law::TrackLaw::new(pl, cfg.track_drag_k(), anchor).expect("track law derives from the validated config"))
}

impl OuterLoops
{
	pub(crate) fn for_cfg(cfg: &RewardGatedConfigPacked) -> Self
	{
		OuterLoops {
			alt_pd: alt_pd_for(cfg),
			pos: pos_loop_for(cfg),
			track: track_law_for(cfg),
		}
	}

	/// CTRL-101: this step's tracking command on the TRUE state, when tracking is armed.
	fn track_cmd(&self, sim: &AttitudeSim, yaw_ref: f32) -> Option<crate::track_law::TrackCmd>
	{
		let (law, (tab, k)) = (self.track.as_ref()?, sim.reference()?);
		Some(law.command(tab, k, sim.pos_truth(), yaw_ref))
	}

	/// The teacher's command at the current sim state: the full disclosed cascade
	/// (position → tilt ref → attitude law, collective on top) when both loops
	/// exist, the stage-1 cascade with only the altitude PD, else the attitude law.
	/// `alt_law` = this step's `sense_altitude` (alt_err_eff, vz_eff).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn expert(
		&self,
		teacher: &mut Teacher,
		sim: &AttitudeSim,
		q: [f32; 4],
		gyro: [f32; 3],
		target: [f32; 3],
		alt_law: (f32, f32),
	) -> [f64; 4]
	{
		let alt_err = alt_law.0 as f64;
		let vz = alt_law.1 as f64;
		if let (Some(c), Some(pd)) = (self.track_cmd(sim, target[2]), self.alt_pd.as_ref())
		{
			return teacher.step_full_state_track(q, gyro, c.target, pd, alt_err, vz, c.coll_ff);
		}
		match (self.pos.as_ref(), self.alt_pd.as_ref())
		{
			(Some(pl), Some(pd)) =>
			{
				let [hx, hy] = sim.position_xy_rs();
				let [hvx, hvy] = sim.velocity_xy_rs();
				teacher.step_full_state(
					q,
					gyro,
					target[2],
					pl,
					pd,
					(-hx) as f64,
					hvx as f64,
					(-hy) as f64,
					hvy as f64,
					alt_err,
					vz,
				)
			}
			(None, Some(pd)) => teacher.step_with_collective(q, gyro, target, pd, alt_err, vz),
			_ => teacher.step_rs(q, gyro, target),
		}
	}

	/// ABI 38 (CTRL-27): the CTBR twin of `expert` — the same outer loops (position
	/// → tilt reference, altitude PD → collective deviation), with the attitude
	/// teacher's OUTER decision as the label instead of its motor command:
	/// [collective deviation, p, q, r] (Teacher::ctbr_label). `outer_steps` is the
	/// student's outer period in physical ticks (its action_repeat).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn expert_ctbr(
		&self,
		teacher: &mut Teacher,
		sim: &AttitudeSim,
		q: [f32; 4],
		gyro: [f32; 3],
		target: [f32; 3],
		alt_law: (f32, f32),
		outer_steps: usize,
	) -> [f64; 4]
	{
		let alt_err = alt_law.0 as f64;
		let vz = alt_law.1 as f64;
		let coll = self.alt_pd.as_ref().map_or(0.0, |pd| pd.delta(alt_err, vz));
		if let Some(c) = self.track_cmd(sim, target[2]).filter(|_| self.alt_pd.is_some())
		{
			return teacher
				.ctbr_label(q, gyro, c.target, outer_steps, coll + c.coll_ff)
				.expect("CTBR teacher validated before the first episode (validate_train_regime)");
		}
		let tgt = match self.pos.as_ref()
		{
			// The full cascade: step_full_state's tilt reference, verbatim.
			Some(pl) if self.alt_pd.is_some() =>
			{
				let [hx, hy] = sim.position_xy_rs();
				let [hvx, hvy] = sim.velocity_xy_rs();
				let (roll_ref, pitch_ref) = pl.tilt_ref((-hx) as f64, hvx as f64, (-hy) as f64, hvy as f64);
				[roll_ref as f32, pitch_ref as f32, target[2]]
			}
			_ => target,
		};
		teacher
			.ctbr_label(q, gyro, tgt, outer_steps, coll)
			.expect("CTBR teacher validated before the first episode (validate_train_regime)")
	}
}

/// ABI 38 (CTRL-27): what a training-cascade rollout FLIES when the teacher drives
/// it — expert_drives (pure BC), the threshold-calibration sampler and the MEMORY
/// recorder. On the motor path, the teacher's own motor command (`expert`). For a
/// CTBR student, the teacher's CTBR label flown through the student's OWN inner
/// stage at the student's outer rate (ctbr::CtbrOverRate) — so the cascade the
/// student is calibrated, recorded and cloned on is the one it flies.
pub(crate) struct ExpertPilot
{
	ctbr: Option<(crate::ctbr::CtbrOverRate, usize)>,
}

impl ExpertPilot
{
	pub(crate) fn for_controller(controller: &WnnController) -> Self
	{
		ExpertPilot {
			ctbr: controller.ctbr_ref().map(|c| {
				let hold = controller.action_repeat_n().max(1);
				(crate::ctbr::CtbrOverRate::new(c.spec.rate_stage(), hold), hold)
			}),
		}
	}

	/// Episode start (the inner stage forgets its integrals, filters and clocks).
	pub(crate) fn reset(&mut self)
	{
		if let Some((p, _)) = self.ctbr.as_mut()
		{
			p.reset();
		}
	}

	/// CTRL-38 a1: before the student's step(), hand it the rate loop that is
	/// FLYING the vehicle (this pilot's), so its rate-I feature reads the vehicle's
	/// integrator — what it reads from its own loop when it flies (deploy). Called
	/// by every host where the teacher drives (calibration, recorder,
	/// expert_drives). No-op on the motor path and with obs_rate_i off.
	pub(crate) fn lend_flown_rate_stage(&self, controller: &mut WnnController)
	{
		if let Some((p, _)) = self.ctbr.as_ref()
		{
			controller.ctbr_adopt_flown_rate_stage(p.rate());
		}
	}

	/// The teacher's LABEL for this step (motor command, or CTBR bank vector) and
	/// the pwm the teacher's cascade puts on the motors.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn command(
		&mut self,
		loops: &OuterLoops,
		teacher: &mut Teacher,
		sim: &AttitudeSim,
		q: [f32; 4],
		gyro: [f32; 3],
		target: [f32; 3],
		alt_law: (f32, f32),
	) -> ([f64; 4], [f64; 4])
	{
		match self.ctbr.as_mut()
		{
			Some((pilot, hold)) =>
			{
				let label = loops.expert_ctbr(teacher, sim, q, gyro, target, alt_law, *hold);
				(label, pilot.fly(label, gyro))
			}
			None =>
			{
				let pwm = loops.expert(teacher, sim, q, gyro, target, alt_law);
				(pwm, pwm)
			}
		}
	}
}

/// ABI 38: the refusals a CTBR student adds to a training config — run BEFORE the
/// first episode so no rollout can hit an undefined label mid-run.
///   * every teacher the config can select must define a rate-level decision
///     (Teacher::supports_ctbr: the firmware PID cascade, or mpcof);
///   * the student's inner stage must BE the airframe's firmware rate loop — the
///     config's own af_pid_* cascade (gains, saturation, hover, k_thrust, rate,
///     filter): a student trained over one rate loop and labelled by a teacher
///     whose cascade is another would imitate a controller it does not fly.
pub(crate) fn validate_ctbr_regime(controller: &WnnController, cfg: &RewardGatedConfigPacked) -> Result<(), String>
{
	validate_privileged_regime(controller, cfg)?;
	let Some(c) = controller.ctbr_ref()
	else
	{
		return Ok(());
	};
	let s = &c.spec;
	let main_hz = (1.0 / cfg.dt.max(1e-9)).round() as u32;
	let same = s.rate_gains == cfg.af_pid_rate
		&& s.out_limit_n == cfg.af_pid_out_limit_n
		&& s.hover_n == cfg.af_pid_hover_n
		// the packed config carries k_thrust as f32 (the plant's own precision)
		&& s.k_thrust as f32 == cfg.af_k_thrust
		&& s.attitude_hz == cfg.af_pid_attitude_hz
		&& s.lpf_hz == cfg.af_pid_lpf_hz
		&& s.main_loop_hz == main_hz;
	if !same
	{
		return Err(format!(
			"CTBR: the student's inner rate loop ({}) is not the training config's firmware cascade \
			 (af_pid_rate/out_limit/hover_n/k_thrust/attitude_hz/lpf_hz, main loop {main_hz} Hz) — build the \
			 CtbrSpec from the SAME airframe cascade the config carries",
			s.provenance_line()
		));
	}
	// CTRL-48: the residual block's observer must fly the same airframe too.
	if let Some(p) = s.obs_dhat_plant.or(s.obs_dhat_residual_plant)
	{
		let cfg_plant = [
			cfg.af_arm_length as f64,
			cfg.af_k_drag as f64,
			cfg.af_inertia[0] as f64,
			cfg.af_inertia[1] as f64,
			cfg.af_inertia[2] as f64,
		];
		// f32 compare: the packed config carries the plant at f32 precision.
		if p.map(|v| v as f32) != cfg_plant.map(|v| v as f32)
		{
			return Err(format!(
				"CTBR: the student's d̂ observer plant {p:?} [arm, k_drag, Ixx, Iyy, Izz] is not the training \
				 config's airframe {cfg_plant:?} — the student would estimate a vehicle it is not flying"
			));
		}
	}
	let af = crate::dagger_train::AirframeRs::from_cfg(cfg);
	let mut ids: Vec<u8> = vec![cfg.teacher];
	ids.extend(cfg.teacher_schedule.iter().copied());
	ids.extend(cfg.teacher_blend.iter().copied());
	ids.sort_unstable();
	ids.dedup();
	for id in ids
	{
		// CTRL-147 (ABI 91): a teacher-free config (teacher_guard::teacher_free) has no teacher to
		// check — it never builds one (any later teacher call panics in teacher_guard::on_build).
		if id == crate::teacher_guard::TEACHER_NONE
		{
			continue;
		}
		if !af.teacher(id).supports_ctbr()
		{
			return Err(format!(
				"CTBR: teacher id {id} has no rate-level decision — the cascade's outer teachers are \
				 0 (the firmware attitude PID, needs af_pid_* cascade gains) and 4 (mpcof)"
			));
		}
	}
	Ok(())
}

/// CTRL-92 (ABI 72): the privileged teacher labels the CASCADE banks, so it needs a CTBR
/// student (the config-level refusals — every teacher mpcof, translation, weather — ran at
/// construction and are re-checked here).
pub(crate) fn validate_privileged_regime(controller: &WnnController, cfg: &RewardGatedConfigPacked) -> Result<(), String>
{
	if !cfg.teacher_privileged
	{
		return Ok(());
	}
	if controller.ctbr_ref().is_none()
	{
		return Err("teacher_privileged: the privileged teacher labels the cascade banks — needs a CTBR student (--output-mode ctbr)".into());
	}
	// ABI 73: under expert_drives the TEACHER flies its own label, so a privileged teacher would
	// FLY the true plant (a cheating pilot, not a cheating labeller) and the student would only
	// ever see states no deployable controller reaches. Refused, not silently downgraded.
	if cfg.expert_drives
	{
		return Err("teacher_privileged refuses expert_drives: the teacher would fly the true plant itself \
		            (privileged LABELS only; the student must drive — DAgger)".into());
	}
	// The teacher ids (all mpcof) were refused at construction (validate_privileged).
	cfg.validate_privileged()
}

/// G5 (ABI 32): the attitude-error reference a config scores against — the
/// position loop's tilt reference at cfg.pos_omega (= the teacher's own loop, pos_loop_for,
/// unless CTRL-152's teacher_pos_omega moves the TEACHER only; the reference stays) when
/// cfg.att_err_tilt_ref, else LEVEL. validate_abi32 guarantees the horizontal
/// channel is armed whenever the flag is on. CTRL-117 (ABI 85): under tracking its
/// feed-forward row is cfg.track_att_ref's (validate_track: Now only with the tilt reference).
pub(crate) fn att_err_ref_for(cfg: &RewardGatedConfigPacked) -> AttErrRef
{
	if !cfg.att_err_tilt_ref
	{
		return AttErrRef::LEVEL;
	}
	AttErrRef::tilt(
		cfg.af_gravity as f64,
		cfg.pos_omega as f64,
		cfg.pos_zeta as f64,
		cfg.pos_max_tilt_rad as f64,
	)
	.and_then(|r| r.with_track(cfg.track_att_ref))
	.expect("att_err_tilt_ref: the position-loop shape must derive from the config's plant")
}

/// G5: the per-step attitude error (rad) the gate, checkpoint and L4 priority
/// read. LEVEL is the legacy `sim.attitude_error(None)`, bit-for-bit.
#[inline]
pub(crate) fn scored_att_err(sim: &AttitudeSim, cfg: &RewardGatedConfigPacked) -> f32
{
	if cfg.att_err_tilt_ref
	{
		att_err_ref_for(cfg).error(sim)
	}
	else
	{
		sim.attitude_error(None)
	}
}

/// G4: the per-step reward the DAgger gate AND the per-round checkpoint rank on.
/// Attitude² plus λ_alt·alt_err² plus λ_pos·(e_x²+e_y²) under translation; the
/// attitude-only reward otherwise. compute_reward_stage2 short-circuits each term
/// at λ = 0, so a run with both lambdas 0 is bit-identical to the legacy reward.
/// Call on the POST-step sim state (the reward the legacy loop computed).
pub(crate) fn step_reward(sim: &AttitudeSim, cfg: &RewardGatedConfigPacked, attitude_err: f32) -> f64
{
	if !cfg.translation
	{
		return compute_reward(attitude_err, 0.0, 0, 0.0, 0.0) as f64;
	}
	// target = origin ⇒ err = −pos; squared, so the sign is moot. CTRL-101: with a
	// reference armed, the error to p_ref (post-step row).
	let [hx, hy] = match sim.reference()
	{
		None => sim.position_xy_rs(),
		Some(_) =>
		{
			let e = sim.ref_error_truth(cfg.target_altitude);
			[e[0], e[1]]
		}
	};
	compute_reward_stage2(
		attitude_err,
		0.0,
		0,
		0.0,
		0.0,
		cfg.target_altitude - sim.altitude_rs(),
		cfg.lambda_alt,
		hx,
		hy,
		cfg.lambda_pos,
	) as f64
}
