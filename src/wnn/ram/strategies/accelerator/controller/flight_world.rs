//! CTRL-172 (ABI 110): one world of a FlightStackBatch — a SHADOW sim (the scorer's plant as armed
//! for the episode, whose dynamics never run: it holds the external plant's imported truth and
//! advances only its sensor state), the controller flying it, and the measurement.
//!
//! One `act` = one physical step of the scorers' episode loop, with the plant step outside:
//!   import the truth → the post-step sample of the step before (the scorers' metric instant) →
//!   the end checks (horizon reached / the scorers' instability break) → the decision on the
//!   start-of-step state → the sensor head + noise tail (AttitudeSim::advance_sensing, what step()
//!   does around its integrator) → the control latency ring → the command the plant receives.

use crate::altitude_integrator::AltitudeIntegrator;
use crate::controller::{AttitudeSim, WnnController};
use crate::flight_recorder::FlightRecorder;
use crate::flight_stack_shared::{StackKind, StackShared};
use crate::rival_pilot::RivalPilot;
use crate::rival_probe::RivalProbe;
use crate::setpoint_delay::{SetpointDelay, SETPOINT_LEN};
use crate::track_trace::{TraceCtrl, TracePre};

/// The controller a world flies.
pub(crate) enum StackPilot
{
	Wnn
	{
		c: WnnController,
		alt_int: AltitudeIntegrator,
	},
	Rival
	{
		p: RivalPilot,
		probe: Option<RivalProbe>,
	},
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum WorldPhase
{
	Idle,
	Flying,
	Done,
}

pub(crate) struct StackWorld
{
	sim: AttitudeSim,
	pilot: StackPilot,
	ep: usize,
	t: usize,
	phase: WorldPhase,
	/// The command decided last step (the trace's pwm column; pre-latency, as the scorers record it).
	cmd: [f32; 4],
	pre: TracePre,
	/// The BODY disturbance torque of the plant step this act() commands: the shadow's τ-bias +
	/// gust captured BEFORE its noise tail draws the next innovation (the plant draws it after use).
	dist_next: [f32; 3],
	rec: FlightRecorder,
	/// Report-only arm B: the held CTBR setpoint behind the control latency (setpoint_delay.rs).
	sp_delay: SetpointDelay,
	/// Report-only outside anchor: the reference row of the step this act() commands
	/// [p_x, p_y, v_x, v_y, a_x, a_y, z_target] (WORLD; zeros + z_target on the hold task).
	ref_now: [f32; REFERENCE_LEN],
}

/// Floats per world in FlightStackBatch.reference_now.
pub(crate) const REFERENCE_LEN: usize = 7;

impl StackWorld
{
	pub(crate) fn new(shared: &StackShared) -> Result<Self, String>
	{
		let (pilot, ctrl, rival) = match &shared.kind
		{
			StackKind::Wnn { controller, ctrl_index, alt_int0, .. } => (StackPilot::Wnn { c: controller.clone(), alt_int: *alt_int0 }, *ctrl_index, false),
			StackKind::Rival { recipe, .. } =>
			{
				let (p, probe) = recipe.pilot(shared.dt)?;
				(StackPilot::Rival { p, probe }, 0, true)
			}
		};
		Ok(Self {
			sim: shared.sim.clone(),
			pilot,
			ep: 0,
			t: 0,
			phase: WorldPhase::Idle,
			cmd: [f32::NAN; 4],
			pre: TracePre { alt_err_obs: f32::NAN, z_meas: f32::NAN },
			dist_next: [0.0; 3],
			rec: FlightRecorder::new(ctrl, shared.steps, shared.stable_deg, rival),
			sp_delay: SetpointDelay::default(),
			ref_now: [f32::NAN; REFERENCE_LEN],
		})
	}

	/// Arm episode `ep`: the shadow exactly as the scorer arms its plant, the controller's episode
	/// start (and, CTRL-92, the privileged rival on the armed plant), the recorder.
	pub(crate) fn begin(&mut self, shared: &StackShared, ep: usize, keep_rows: bool) -> Result<(), String>
	{
		let s1 = shared.s1.as_ref().expect("StackShared requires translation");
		let (q, om) = crate::episode_arm::episode_ic(&shared.q0, &shared.omega0, ep);
		crate::episode_arm::arm_sim_episode(&mut self.sim, Some(s1), ep, q, om, shared.dist.as_ref(), shared.dist_seed);
		match (&mut self.pilot, &shared.kind)
		{
			(StackPilot::Wnn { c, alt_int }, StackKind::Wnn { anchor, alt_int0, .. }) =>
			{
				crate::wnn_pilot::begin_wnn_episode(c, Some(s1), ep, q, shared.dist_seed, *anchor);
				*alt_int = *alt_int0;
			}
			(StackPilot::Rival { p, probe }, StackKind::Rival { recipe, .. }) =>
			{
				p.begin_episode(q);
				if recipe.privileged
				{
					p.teacher.arm_privileged(&self.sim.true_plant(), None)?;
				}
				if let Some(pr) = probe.as_mut()
				{
					pr.begin_episode();
					pr.begin_hover_error(s1.collective_frac[ep]);
				}
			}
			_ => unreachable!("a world's pilot always matches its stack's kind"),
		}
		self.ep = ep;
		self.t = 0;
		self.cmd = [f32::NAN; 4];
		self.pre = TracePre { alt_err_obs: f32::NAN, z_meas: f32::NAN };
		self.rec.begin(ep, s1, keep_rows);
		self.sp_delay.begin(self.sim.episode_plant_row()[11] as usize);
		self.ref_now = [f32::NAN; REFERENCE_LEN];
		self.phase = WorldPhase::Flying;
		Ok(())
	}

	pub(crate) fn phase(&self) -> WorldPhase
	{
		self.phase
	}

	/// The shadow's current truth (after begin: the episode's initial state).
	pub(crate) fn truth(&self) -> [f32; crate::controller::TRUTH_LEN]
	{
		self.sim.export_truth()
	}

	/// This episode's drawn plant (flight_stack_shared EPISODE_PLANT layout).
	/// The BODY disturbance torque of the step the plant flies next (the shadow's gust + bias).
	pub(crate) fn disturbance_torque_body(&self) -> [f32; 3]
	{
		self.dist_next
	}

	pub(crate) fn episode_plant(&self) -> [f64; crate::flight_stack_shared::EPISODE_PLANT_LEN]
	{
		self.sim.episode_plant_row()
	}

	pub(crate) fn recorder(&mut self) -> &mut FlightRecorder
	{
		&mut self.rec
	}

	pub(crate) fn recorder_ref(&self) -> &FlightRecorder
	{
		&self.rec
	}

	fn trace_ctrl(&self, shared: &StackShared) -> TraceCtrl
	{
		match (&self.pilot, &shared.kind)
		{
			(StackPilot::Wnn { c, .. }, _) => TraceCtrl::of_student(c),
			(StackPilot::Rival { p, .. }, StackKind::Rival { hover_anchor, .. }) => TraceCtrl::of_rival(p.held(), *hover_anchor),
			_ => unreachable!("a world's pilot always matches its stack's kind"),
		}
	}

	/// One physical step (module doc). Returns the command the plant receives this step, NaN once
	/// the episode has ended (the horizon reached, or the scorers' instability break).
	pub(crate) fn act(&mut self, shared: &StackShared, truth: &[f32]) -> Result<[f32; 4], String>
	{
		match self.phase
		{
			WorldPhase::Idle => return Err("FlightStackBatch.act: reset() the worlds first".into()),
			WorldPhase::Done => return Ok([f32::NAN; 4]),
			WorldPhase::Flying => (),
		}
		let s1 = shared.s1.as_ref().expect("StackShared requires translation");
		self.sim.import_truth(truth);
		if self.t > 0
		{
			let ctl = self.trace_ctrl(shared);
			self.rec.post_step(self.t - 1, shared.dt, &self.sim, &s1.att_ref, s1.target_altitude, ctl, &self.cmd, self.pre);
		}
		if self.t == shared.steps
		{
			self.end_episode();
			return Ok([f32::NAN; 4]);
		}
		if self.sim.is_unstable()
		{
			self.rec.crash(self.t);
			self.end_episode();
			return Ok([f32::NAN; 4]);
		}
		self.ref_now = self.reference_row(s1.target_altitude);
		let cmd = self.decide(shared)?;
		self.cmd = cmd;
		let ctl = self.trace_ctrl(shared);
		self.sp_delay.push(SetpointDelay::from_held(ctl.sp, ctl.anchor));
		self.dist_next = self.sim.disturbance_torque_body();
		self.sim.advance_sensing();
		self.t += 1;
		Ok(self.sim.delay_only(cmd))
	}

	fn decide(&mut self, shared: &StackShared) -> Result<[f32; 4], String>
	{
		let s1 = shared.s1.as_ref();
		match (&mut self.pilot, &shared.kind)
		{
			(StackPilot::Wnn { c, alt_int }, StackKind::Wnn { target, anchor, .. }) =>
			{
				let (pwm, pre) = crate::wnn_pilot::wnn_decide(c, &self.sim, s1, self.ep, alt_int, *target, *anchor);
				self.pre = pre;
				if pwm.len() != 4
				{
					return Err(format!("FlightStackBatch: the controller emits {} motor commands (the flight stack flies a quad)", pwm.len()));
				}
				Ok([pwm[0], pwm[1], pwm[2], pwm[3]])
			}
			(StackPilot::Rival { p, probe }, StackKind::Rival { law, .. }) =>
			{
				let d = p.decide(law, s1, &self.sim, probe.as_mut(), self.t)?;
				self.pre = TracePre { alt_err_obs: d.alt_err_eff, z_meas: d.z_meas };
				p.last_applied = d.pwm;
				Ok(d.pwm)
			}
			_ => unreachable!("a world's pilot always matches its stack's kind"),
		}
	}

	/// The start-of-step reference row (the row the decision reads) + the target altitude.
	fn reference_row(&self, z_target: f32) -> [f32; REFERENCE_LEN]
	{
		let r = self.sim.reference().map_or([0.0; 6], |(t, k)| t.row(k));
		[r[0], r[1], r[2], r[3], r[4], r[5], z_target]
	}

	/// Report-only arm B: the delayed held setpoint [p, q, r, collective pwm] of the last act();
	/// NaN once the episode has ended or for a motor-level controller (no CTBR setpoint).
	pub(crate) fn setpoint(&self) -> [f64; SETPOINT_LEN]
	{
		if self.phase == WorldPhase::Done { [f64::NAN; SETPOINT_LEN] } else { self.sp_delay.current() }
	}

	/// Report-only outside anchor: the reference row of the last act() (NaN once ended).
	pub(crate) fn reference_now(&self) -> [f32; REFERENCE_LEN]
	{
		if self.phase == WorldPhase::Done { [f32::NAN; REFERENCE_LEN] } else { self.ref_now }
	}

	fn end_episode(&mut self)
	{
		self.rec.end();
		self.phase = WorldPhase::Done;
	}
}
