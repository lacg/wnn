//! CTRL-204: one flight of a fair rival (fair_rival.rs), hung on the rival probe (rival_probe.rs) so the shipped scorer and the
//! flight stack fly it through rival_pilot.rs, on the measurements every rival reads: the Mahony attitude, the gyro, the position
//! sensor, the altitude integral, the path table and, on the PID and geometric rows, the predicted tilt-sensor error.
//!
//! Model knowledge: the NOMINAL plant only (mass, inertia, arm, k_thrust, k_drag, rotor drag), as MPCOF has it.

use crate::fair_outer::{FairOuter, OuterCmd};
use crate::fair_rival::{CascadeGains, FairLaw, FairRival, GeometricGains};
use crate::firmware_position::{FirmwarePosition, EVERY_S};
use crate::hover_error::HoverError;
use crate::geometric_att::{errors, rot_zyx, GeometricAtt, Mat3};
use crate::pid_firmware::{quat_to_euler_f32, AttitudePidFirmwareRs, RateStageFw};
use crate::ref_table::RefTable;
use crate::rival_pilot::RivalLaw;

/// The nominal airframe, from the scorer call's own af_* arguments.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NominalPlant
{
	pub(crate) dt: f64,
	pub(crate) gravity: f64,
	pub(crate) hover_n: f64,
	pub(crate) hover_pwm: f64,
	pub(crate) k_thrust: f64,
	pub(crate) k_drag: f64,
	pub(crate) arm: f64,
	pub(crate) inertia: [f64; 3],
	pub(crate) rotor_drag: f64,
	pub(crate) max_tilt: f64,
	pub(crate) pid_att: [f64; 12],
	pub(crate) pid_rate: [f64; 12],
	pub(crate) pid_out_limit_n: f64,
	pub(crate) pid_hz: f64,
	pub(crate) pid_lpf_hz: f64,
}

/// What one tick measured.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Measured
{
	pub(crate) q: [f32; 4],
	pub(crate) gyro: [f32; 3],
	/// [x, y, z, vx, vy, vz] of the position sensor, WORLD.
	pub(crate) s: [f32; 6],
	/// The altitude law's (error, velocity) after the shared integral, and the raw altitude error.
	pub(crate) alt: (f32, f32),
	pub(crate) alt_err: f32,
	/// Predicted (estimate − truth) of Euler roll, pitch; 0 without the tilt correction.
	pub(crate) tilt_bias: [f32; 2],
}

/// The attitude half in flight.
#[derive(Clone, Copy, Debug)]
enum Attitude
{
	Pid(AttitudePidFirmwareRs),
	Moment(GeometricAtt),
	/// Rate setpoint = −K·e_R − K_i·∫e_R.
	Rate { k: [f64; 3], ki: [f64; 3], integral: [f64; 3] },
	Firmware(AttitudePidFirmwareRs, FirmwarePosition),
}

#[derive(Clone, Debug)]
pub(crate) struct FairPilot
{
	plant: NominalPlant,
	outer: FairOuter,
	every: usize,
	att: Attitude,
	rate: RateStageFw,
	tick: usize,
	att_every: usize,
	cmd: Option<OuterCmd>,
	/// The held collective (pwm around hover), the held rate setpoint and, on the moment law, the held motors.
	coll: f64,
	rate_sp: [f64; 3],
	motors: [f64; 4],
	target: [f32; 2],
	/// CTRL-215: the wrong hover thrust guess of this flight; None = the exact nominal hover.
	hover_error: Option<HoverError>,
}

/// The most the rate setpoint's integral may ask for (rad/s): the firmware's attitude integral limit, 20 deg·s × ki 3.
const RATE_I_MAX: f64 = 1.05;

impl NominalPlant
{
	fn cascade(&self, g: CascadeGains) -> Result<AttitudePidFirmwareRs, String>
	{
		let mut att = self.pid_att;
		for i in 0..3
		{
			att[4 * i] *= if i == 2 { g.yaw_kp } else { g.att_kp };
			att[4 * i + 1] *= if i == 2 { g.yaw_kp } else { g.att_ki };
		}
		att[10] *= g.yaw_kp;   // the yaw kd
		let mut rate = self.pid_rate;
		for i in 0..3
		{
			for j in 0..3
			{
				rate[4 * i + j] *= g.rate;
			}
		}
		let hz = (1.0 / self.dt).round() as u32;
		AttitudePidFirmwareRs::from_si_arrays(att, rate, self.pid_out_limit_n, self.hover_n, self.k_thrust, hz, self.pid_hz, self.pid_lpf_hz)
			.ok_or_else(|| "FairRival needs the af_pid_* firmware cascade".into())
	}

	/// The moment the attitude integral may hold: one motor's hover thrust on the arm, two motors' on the yaw lever.
	fn integral_moment(&self) -> [f64; 3]
	{
		let rp = self.hover_n * self.arm;
		[rp, rp, 2.0 * self.hover_n * self.k_drag / self.k_thrust]
	}

	/// Force per motor f/4 plus the moment, '+' order (AttitudeSim::body_torque's signs) → pwm. Yaw gives way first when a motor saturates.
	fn motors(&self, total_n: f64, m: [f64; 3]) -> [f64; 4]
	{
		let (r, p, y) = (m[0] / (2.0 * self.arm), m[1] / (2.0 * self.arm), m[2] * self.k_thrust / (4.0 * self.k_drag));
		let base = [total_n / 4.0 - p, total_n / 4.0 - r, total_n / 4.0 + p, total_n / 4.0 + r];
		let room = base.iter().map(|b| b.min(self.k_thrust - b)).fold(f64::INFINITY, f64::min).max(0.0);
		let y = y.clamp(-room, room);
		let sign = [1.0, -1.0, 1.0, -1.0];
		std::array::from_fn(|i| ((base[i] + sign[i] * y).clamp(0.0, self.k_thrust) / self.k_thrust).sqrt())
	}
}

fn rate_gains(g: GeometricGains) -> ([f64; 3], [f64; 3])
{
	let w = [g.omega, g.omega, g.yaw_omega];
	(w, w.map(|w| g.ki_ratio * w * w))
}

impl FairPilot
{
	pub(crate) fn new(cfg: FairRival, plant: NominalPlant) -> Result<FairPilot, String>
	{
		let own = CascadeGains { att_kp: 1.0, att_ki: 1.0, yaw_kp: 1.0, rate: 1.0 };
		let att_every = (1.0 / (plant.dt * plant.pid_hz)).round().max(1.0) as usize;
		let (cascade, att) = match cfg.law
		{
			FairLaw::Pid(g) => (plant.cascade(g)?, Attitude::Pid(plant.cascade(g)?)),
			FairLaw::GeometricMoment(g) => (plant.cascade(own)?, Attitude::Moment(GeometricAtt::new(g, plant.inertia, plant.integral_moment(), att_every as f64 * plant.dt))),
			FairLaw::GeometricRate(g, rate) =>
			{
				let (k, ki) = rate_gains(g);
				(plant.cascade(CascadeGains { rate, ..own })?, Attitude::Rate { k, ki, integral: [0.0; 3] })
			}
			FairLaw::Firmware => (plant.cascade(own)?, Attitude::Firmware(plant.cascade(own)?, FirmwarePosition::default())),
		};
		let every = if cfg.law == FairLaw::Firmware { (EVERY_S / plant.dt).round() as usize } else { cfg.outer.every };
		Ok(FairPilot {
			outer: FairOuter::new(cfg.outer, plant.gravity, plant.max_tilt, plant.rotor_drag, plant.dt)?,
			plant, every, att, rate: cascade.rate_stage(), tick: 0, att_every, cmd: None, coll: 0.0, rate_sp: [0.0; 3], motors: [plant.hover_pwm; 4], target: [0.0; 2], hover_error: None,
		})
	}

	pub(crate) fn reset(&mut self)
	{
		self.outer.reset();
		self.rate.reset();
		match &mut self.att
		{
			Attitude::Pid(p) => p.reset(),
			Attitude::Moment(g) => g.reset(),
			Attitude::Rate { integral, .. } => *integral = [0.0; 3],
			Attitude::Firmware(p, f) =>
			{
				p.reset();
				f.reset();
			}
		}
		(self.tick, self.cmd, self.coll, self.rate_sp, self.motors, self.target) = (0, None, 0.0, [0.0; 3], [self.plant.hover_pwm; 4], [0.0; 2]);
	}

	/// This episode's hover thrust error, set after reset (RivalProbe::begin_hover_error).
	pub(crate) fn set_hover_error(&mut self, e: Option<HoverError>)
	{
		self.hover_error = e;
	}

	/// The collective (pwm around the inner stage's hover) this rival believes delivers specific thrust `n`.
	fn feed_forward(&self, n: f64) -> f64
	{
		let ff = self.outer.collective(self.plant.hover_pwm, n);
		self.hover_error.map_or(ff, |e| ff + e.shift(ff))
	}

	/// One physical tick → 4 pwm.
	pub(crate) fn decide(&mut self, law: &RivalLaw, reference: Option<(&RefTable, usize)>, m: &Measured) -> Result<[f64; 4], String>
	{
		if let Some((tab, _)) = reference
		{
			if self.outer.lead() > tab.lead()
			{
				return Err(format!("FairRival: lead {} steps is further ahead than the task gives ({} steps)", self.outer.lead(), tab.lead()));
			}
		}
		if self.tick % self.every == 0
		{
			self.outer_decision(law, reference, m)?;
		}
		let att_tick = self.tick % self.att_every == 0;
		self.tick += 1;
		let gyro = m.gyro.map(|g| g as f64);
		if let Attitude::Moment(_) = self.att
		{
			if att_tick
			{
				self.motors = self.moment_motors(m);
			}
			return Ok(self.motors);
		}
		self.update_rate_setpoint(m, att_tick);
		Ok(self.rate.step(self.rate_sp, gyro, self.coll))
	}

	fn outer_decision(&mut self, law: &RivalLaw, reference: Option<(&RefTable, usize)>, m: &Measured) -> Result<(), String>
	{
		let pd = law.alt_pd.as_ref().ok_or("FairRival needs translation (the altitude loop)")?;
		if let Attitude::Firmware(_, f) = &mut self.att
		{
			let (e, _) = reference.map_or(([-(m.s[0] as f64), -(m.s[1] as f64)], [0.0; 2]), |(tab, k)| tab.errors(k, m.s));
			let yaw = quat_to_euler_f32(m.q)[2] as f64;
			let (tilt, force) = f.decide([e[0], e[1], m.alt_err as f64], [m.s[3] as f64, m.s[4] as f64, m.s[5] as f64], yaw, self.plant.k_thrust);
			self.target = tilt.map(|x| x as f32);
			self.coll = (force / self.plant.k_thrust).sqrt() - self.plant.hover_pwm;
			return Ok(());
		}
		if matches!(self.att, Attitude::Pid(_))
		{
			let c = self.outer.decide(reference, m.s, 0.0);
			self.coll = pd.delta(m.alt.0 as f64, m.alt.1 as f64) + self.feed_forward(c.tilt.n);
			self.target = [c.tilt.roll as f32, c.tilt.pitch as f32];
			self.cmd = Some(c);
			return Ok(());
		}
		// The geometric thrust vector: the altitude law's acceleration is part of it.
		let (w, zeta, limit) = pd.law();
		let az = (w * w * m.alt.0 as f64 - 2.0 * zeta * w * m.alt.1 as f64).clamp(-limit, limit);
		self.cmd = Some(self.outer.decide(reference, m.s, az));
		Ok(())
	}

	/// (R, R_d, specific thrust along the drone's own axis): the attitude is the estimate minus its predicted error.
	fn geometry(&self, m: &Measured) -> (Mat3, Mat3, f64)
	{
		let e = quat_to_euler_f32(m.q);
		let r = rot_zyx((e[0] - m.tilt_bias[0]) as f64, (e[1] - m.tilt_bias[1]) as f64, e[2] as f64);
		let t = self.cmd.expect("the outer loop decides on tick 0").tilt;
		let r_d = rot_zyx(t.roll, t.pitch, 0.0);
		let along: f64 = (0..3).map(|i| r[i][2] * r_d[i][2]).sum();
		(r, r_d, (t.n * along).max(0.0))
	}

	fn moment_motors(&mut self, m: &Measured) -> [f64; 4]
	{
		let (r, r_d, n) = self.geometry(m);
		let w_d = self.cmd.expect("decided").rate;
		let Attitude::Moment(g) = &mut self.att
		else
		{
			unreachable!("moment_motors is the moment law's")
		};
		let moment = g.moment(&r, &r_d, w_d, m.gyro.map(|x| x as f64));
		self.plant.motors(4.0 * self.plant.hover_n / self.plant.gravity * n, moment)
	}

	fn update_rate_setpoint(&mut self, m: &Measured, att_tick: bool)
	{
		let ff = self.cmd.map_or([0.0; 3], |c| c.rate);
		match &mut self.att
		{
			Attitude::Pid(p) | Attitude::Firmware(p, _) =>
			{
				let target = [(self.target[0] + m.tilt_bias[0]) as f64, (self.target[1] + m.tilt_bias[1]) as f64, 0.0];
				let sp = p.att_stage_step(m.q.map(|x| x as f64), target);
				self.rate_sp = std::array::from_fn(|i| sp[i] + ff[i]);
			}
			Attitude::Rate { .. } if att_tick => self.geometric_rate(m, ff),
			_ => {}
		}
	}

	fn geometric_rate(&mut self, m: &Measured, ff: [f64; 3])
	{
		let (r, r_d, n) = self.geometry(m);
		let (e_r, w_d) = errors(&r, &r_d, ff);
		let h = self.att_every as f64 * self.plant.dt;
		if let Attitude::Rate { k, ki, integral } = &mut self.att
		{
			for i in 0..3
			{
				integral[i] = (integral[i] + ki[i] * e_r[i] * h).clamp(-RATE_I_MAX, RATE_I_MAX);
				self.rate_sp[i] = w_d[i] - k[i] * e_r[i] - integral[i];
			}
		}
		self.coll = self.feed_forward(n);
	}
}
