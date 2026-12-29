//! CTRL-172 (ABI 110): a classical rival's per-episode start and per-step decision, shared by the
//! rival scorer (dagger_train::score_classical_baseline_core) and the flight stack
//! (FlightStackBatch). One code path for PID (firmware cascade), LQI, MPCOF (motor-level or the
//! cascade over the firmware rate PID, est-fed or oracle-fed, rows A / B / B88 / C through the
//! RivalProbe) — moved verbatim out of the scorer's episode loop.
//!
//! What the decision reads of the sim: the IMU, the position sensor, the armed reference and (an
//! ORACLE-fed row only) the true quaternion. A shadow sim holding an external plant's imported
//! truth (AttitudeSim::import_truth) therefore decides like the scorer's own plant.

use crate::altitude_integrator::AltitudeIntegrator;
use crate::altitude_pd::AltitudePd;
use crate::controller::AttitudeSim;
use crate::ctbr::CtbrOverRate;
use crate::mahony_f32::MahonyF32;
use crate::optimal::Teacher;
use crate::position_loop::PositionLoop;
use crate::rival_probe::RivalProbe;
use crate::stage1::Stage1Cfg;
use crate::track_law::TrackLaw;

/// The rival's outer loops and composition, fixed for a call (shared by every episode / world).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RivalLaw
{
	/// The altitude PD at the NOMINAL mass (translation only).
	pub(crate) alt_pd: Option<AltitudePd>,
	/// The position loop (the horizontal channel armed).
	pub(crate) pos_loop: Option<PositionLoop>,
	/// The Amendment-1 tracking law (a reference armed).
	pub(crate) track_law: Option<TrackLaw>,
	/// > 0 ⇒ the cascade: the teacher's CTBR decision held this many ticks over the firmware rate PID.
	pub(crate) ctbr_outer_hold: usize,
	/// The attitude target of the hold task without a position loop (level).
	pub(crate) target: [f32; 3],
}

/// One step's decision and the trace's pre-step context.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RivalDecision
{
	pub(crate) pwm: [f32; 4],
	/// The altitude law's input alt_err_eff (0 without translation).
	pub(crate) alt_err_eff: f32,
	/// The altitude the outer loops measured this step.
	pub(crate) z_meas: f32,
}

/// The per-flight state of one rival: its teacher, the cascade's rate stage, the on-board
/// estimator (est-fed rows), the altitude integrator and the last applied command.
pub(crate) struct RivalPilot
{
	pub(crate) teacher: Teacher,
	pub(crate) over_rate: Option<CtbrOverRate>,
	pub(crate) est: Option<MahonyF32>,
	alt_int0: AltitudeIntegrator,
	alt_int: AltitudeIntegrator,
	/// The command applied LAST step (the MPCOF observer's input; 0.5 hover on step 0, the training
	/// loop's init). The host replaces it after the plant step.
	pub(crate) last_applied: [f32; 4],
}

impl RivalPilot
{
	pub(crate) fn new(teacher: Teacher, over_rate: Option<CtbrOverRate>, est: Option<MahonyF32>, alt_int0: AltitudeIntegrator) -> Self
	{
		Self { teacher, over_rate, est, alt_int0, alt_int: alt_int0, last_applied: [0.5; 4] }
	}

	/// Start an episode: the teacher, the rate stage and the integrator restart, the estimator
	/// warm-starts on the initial attitude (converged-filter assumption, the WNN's yaw anchor).
	/// Independent of the sim's arming; the privileged arm (needs the armed plant) comes after.
	pub(crate) fn begin_episode(&mut self, init_q: [f32; 4])
	{
		self.teacher.reset();
		if let Some(o) = self.over_rate.as_mut()
		{
			o.reset();
		}
		self.alt_int = self.alt_int0;
		if let Some(e) = self.est.as_mut()
		{
			e.reset(init_q);
		}
		self.last_applied = [0.5; 4];
	}

	/// The cascade's held CTBR label (None ⇒ motor-level): the trace's setpoint columns.
	pub(crate) fn held(&self) -> Option<[f64; 4]>
	{
		self.over_rate.as_ref().map(|o| o.held())
	}

	/// One physical step's command on the sim's start-of-step state (the scorer's episode-loop
	/// body, verbatim): the IMU → the estimate (or the truth, oracle-fed) → the MEASURED position
	/// → the altitude-law input → the offset-free observer on last step's command → the tracking
	/// command → the cascade (outer CTBR over the firmware rate PID) or the motor-level law.
	pub(crate) fn decide(&mut self, law: &RivalLaw, s1: Option<&Stage1Cfg>, sim: &AttitudeSim, mut probe: Option<&mut RivalProbe>, t: usize) -> Result<RivalDecision, String>
	{
		let (gyro, accel) = sim.read_imu();
		let q = match self.est.as_mut()
		{
			Some(e) => e.update(gyro, accel),
			None => sim.measured_attitude(sim.quaternion()),
		};
		if let Some(p) = probe.as_deref_mut()
		{
			p.observe_feed(q, sim.quaternion());
		}
		// CTRL-100: what the rival MEASURES of the translational state (the truth without a sensor).
		let [mx, my, mz, mvx, mvy, mvz] = sim.pos_obs();
		// L3: the altitude-law inputs (alt_err_eff, vz_eff); integrator off ⇒ (target − z, vz).
		let alt_law = match s1
		{
			Some(cfg) => self.alt_int.shape(cfg.target_altitude - mz, mvz),
			None => (0.0, 0.0),
		};
		// CTRL-204: a fair rival on the probe decides on the same measurements, in the teacher's place.
		if let (Some(p), Some(cfg)) = (probe.as_deref_mut().filter(|p| p.flies_fair()), s1)
		{
			let m = crate::fair_pilot::Measured { q, gyro, s: [mx, my, mz, mvx, mvy, mvz], alt: alt_law, alt_err: cfg.target_altitude - mz, tilt_bias: [0.0; 2] };
			let c = p.fair_command(law, sim, m)?.expect("armed");
			return Ok(RivalDecision { pwm: c.map(|v| v as f32), alt_err_eff: alt_law.0, z_meas: mz });
		}
		let la = self.last_applied;
		self.teacher.observe(gyro, [la[0] as f64, la[1] as f64, la[2] as f64, la[3] as f64]);
		// CTRL-101 (Amendment 1): the tracking command on what it MEASURES (None on the hold task).
		let trk_cmd = law.track_law.as_ref().and_then(|l| sim.reference().map(|(tab, k)| l.command(tab, k, [mx, my, mz, mvx, mvy, mvz], 0.0)));
		// Probe only (CTRL-220): the same outer law with the sideways position integral, the hold's too (its coll_ff is then 0).
		let trk_cmd = probe.as_deref_mut().and_then(|p| p.sideways_command(law, sim, [mx, my, mz, mvx, mvy, mvz], t)).or(trk_cmd);
		let cmd = match self.over_rate.as_mut()
		{
			Some(o) =>
			{
				// ABI 38: the outer loops, the teacher's CTBR decision, the firmware rate PID underneath.
				let (coll, tgt) = match (s1, law.alt_pd.as_ref())
				{
					(Some(_), Some(pd)) if trk_cmd.is_some() =>
					{
						let c = trk_cmd.expect("guarded");
						(pd.delta(alt_law.0 as f64, alt_law.1 as f64) + c.coll_ff, c.target)
					}
					(Some(_), Some(pd)) =>
					{
						let coll = pd.delta(alt_law.0 as f64, alt_law.1 as f64);
						let tgt = match law.pos_loop.as_ref()
						{
							Some(pl) =>
							{
								let (r, p) = pl.tilt_ref(-(mx as f64), mvx as f64, -(my as f64), mvy as f64);
								[r as f32, p as f32, 0.0]
							}
							None => law.target,
						};
						(coll, tgt)
					}
					_ => (0.0, law.target),
				};
				// Probe only (CTRL-215): the wrong hover thrust guess, on the thrust feed-forward.
				let coll = probe.as_deref().map_or(coll, |p| p.erred_collective(coll, trk_cmd.map_or(0.0, |c| c.coll_ff)));
				// Probe only (F1): the reference shifted by the predicted Mahony bias.
				let tgt = match probe.as_deref_mut()
				{
					Some(p) => p.compensated_target(tgt, [mvx, mvy], q),
					None => tgt,
				};
				let label = self.teacher.ctbr_label(q, gyro, tgt, law.ctbr_outer_hold, coll)?;
				// Probe only: the label through the student's output alphabet.
				let label = match probe.as_deref_mut()
				{
					Some(p) => p.flown_label(t, law.ctbr_outer_hold, label),
					None => label,
				};
				o.fly(label, gyro)
			}
			None => match (s1, law.alt_pd.as_ref(), law.pos_loop.as_ref())
			{
				// CTRL-101: the tracking cascade (the teacher's law, the rival's k_d).
				(Some(_), Some(pd), Some(_)) if trk_cmd.is_some() =>
				{
					let c = trk_cmd.expect("guarded");
					self.teacher.step_full_state_track(q, gyro, c.target, pd, alt_law.0 as f64, alt_law.1 as f64, c.coll_ff)
				}
				// STAGE 2: the FULL cascade — the position loop sets the tilt reference.
				(Some(_), Some(pd), Some(pl)) => self.teacher.step_full_state(
					q,
					gyro,
					0.0,
					pl,
					pd,
					-(mx as f64),
					mvx as f64,
					-(my as f64),
					mvy as f64,
					alt_law.0 as f64,
					alt_law.1 as f64,
				),
				(Some(_), Some(pd), None) => self.teacher.step_with_collective(q, gyro, law.target, pd, alt_law.0 as f64, alt_law.1 as f64),
				_ => self.teacher.step_rs(q, gyro, law.target),
			},
		};
		Ok(RivalDecision { pwm: [cmd[0] as f32, cmd[1] as f32, cmd[2] as f32, cmd[3] as f32], alt_err_eff: alt_law.0, z_meas: mz })
	}
}

/// CTRL-172: how a rival scorer call builds its pilot, kept so the flight stack can build one per
/// world: the teacher on the DESIGN airframe (CTRL-83 D1), the probe armed on it (rows B / B88:
/// bias compensation, the CTRL-88 knobs), the cascade's rate stage, the estimator and the
/// integrator prototypes. The scorer builds its own teacher the same way (recipe_af.teacher).
#[derive(Clone)]
pub(crate) struct RivalRecipe
{
	pub(crate) designed_af: crate::dagger_train::AirframeRs,
	pub(crate) teacher_id: u8,
	/// The Mahony (kp, ki) of an est-fed row (the probe's bias predictor reads them).
	pub(crate) est_kpki: Option<(f64, f64)>,
	pub(crate) over_rate: Option<CtbrOverRate>,
	pub(crate) est: Option<MahonyF32>,
	pub(crate) alt_int0: AltitudeIntegrator,
	/// The call's probe (None = the shipped row); re-armed on every world's teacher.
	pub(crate) probe: Option<RivalProbe>,
	/// CTRL-92: the privileged teacher (armed per episode on the true plant).
	pub(crate) privileged: bool,
}

impl RivalRecipe
{
	/// A fresh pilot (and its probe, armed on the pilot's teacher) for one flight.
	pub(crate) fn pilot(&self, dt: f32) -> Result<(RivalPilot, Option<RivalProbe>), String>
	{
		let mut teacher = self.designed_af.teacher(self.teacher_id);
		let mut probe = self.probe.clone();
		if let Some(p) = probe.as_mut()
		{
			p.arm(&mut teacher, self.est_kpki, dt)?;
		}
		Ok((RivalPilot::new(teacher, self.over_rate.clone(), self.est.clone(), self.alt_int0), probe))
	}
}
