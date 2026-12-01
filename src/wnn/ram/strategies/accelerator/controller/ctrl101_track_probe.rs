//! CTRL-101 Stage 0 (docs/ctrl101_trajectory_tracking_design.md §9): the teacher / rival
//! probe on NOMINAL figure-8 tracking. Test-only (cargo test); nothing here is on a
//! shipped path and the installed wheel is never touched.
//!
//! THE NOMINAL CELL (§1.4, §6.2): the CF2.1 Brushless airframe of every CTRL-83 fixture
//! (af_* keys of logs/controller/ctrl93/data/fixtures/*), the real-life plant (specific-force
//! IMU, rotor drag 0.78, motor lag T = 0.20 s), nominal mass, NO perturbation (motor factors
//! 1, no torque jitter, no gust, no latency, no inertia jitter, no lag draw), sensor noise
//! at ×1 (the `nom` cell's ADIS16448 sigmas) and lab-mocap position sensing
//! (pos_sensor_config.PRESETS["mocap"]). Episodes differ in their sensor seeds only.
//! Every episode starts at hover ON the reference (p = v = 0, level, at rest) and flies the
//! TEST reference (phase 0, d = +1, ψ_r = 0, 1 s smoothstep ramp) for 1 s + 4 laps.
//!
//! ROWS (§4). Every row flies the TT-0 outer law (`PositionLoop::tilt_ref_track` +
//! `collective_ff`, tilt clamp 40° = D5) and the altitude PD (target 0):
//!   * TT-0 teacher — the PRIVILEGED MPCOF cascade (CTRL-92; shipped planner weights, the
//!     true plant), reading the TRUE state (quaternion, position, velocity), as the
//!     DAgger expert does;
//!   * row B — THE comparator: the CTRL-88 TUNED MPCOF cascade (frozen.json winner
//!     T_d 0.25, q_att 100, q_rate 0.125, l 0.02), Mahony-fed + bias compensation,
//!     position/velocity from the mocap sensor;
//!   * row A — the same tuned MPCOF cascade, Mahony-fed, no bias compensation;
//!   * LQI — motor-level, Mahony-fed, mocap-fed (cells.py RIVALS: id 3, hold 0, est);
//!   * PID — the firmware POSITION controller port (D10, Phase B): NOT flown here.
//!
//! METRICS (§6.1): TRUE position after each plant step, window W = (t_r, t_r + 4T] at
//! 1 kHz (exactly 4T·1000 samples; the half-open end keeps the count exact). Crash (D7) = is_unstable
//! OR a 3-D tracking error > 1.0 m at any step of the episode (ramp included). RMSE and
//! max are per episode, then the mean over SUCCESSFUL episodes; the pooled RMSE pools
//! the squared errors of the successful episodes.

use rayon::prelude::*;

use crate::altitude_pd::AltitudePd;
use crate::controller::{disturbance_episode_seed, AttitudeSim};
use crate::dagger_train::AirframeRs;
use crate::optimal::Teacher;
use crate::position_loop::PositionLoop;
use crate::ref_traj::Fig8;
use crate::rival_probe::RivalProbe;

/// The CF2.1 Brushless airframe + nominal sensing, verbatim from the CTRL-83 fixtures.
pub(crate) mod cf21
{
	pub(crate) const DT: f32 = 0.001;
	pub(crate) const ARM: f32 = 0.07071067811865477;
	pub(crate) const KT: f32 = 0.2;
	pub(crate) const KD: f32 = 0.00569278844371417;
	pub(crate) const INERTIA: [f32; 3] = [3.0039824567715368e-05, 3.019189704319525e-05, 5.304310132397547e-05];
	pub(crate) const G: f32 = 9.81;
	pub(crate) const PID_ATT: [f64; 12] =
		[6.0, 3.0, 0.0, 0.3490658503988659, 6.0, 3.0, 0.0, 0.3490658503988659, 6.0, 1.0, 0.35, 6.283185307179586];
	pub(crate) const PID_RATE: [f64; 12] = [
		0.03497110216713654, 0.06994220433427308, 0.00043713877708920673, 0.5811946409141117,
		0.03497110216713654, 0.06994220433427308, 0.00043713877708920673, 0.5811946409141117,
		0.02098266130028192, 0.002920087030955901, 0.0, 2.909463863074547,
	];
	pub(crate) const PID_OUT_LIMIT_N: f64 = 0.09999847409781033;
	pub(crate) const PID_HOVER_N: f64 = 0.09638325;
	pub(crate) const PID_ATT_HZ: f64 = 500.0;
	pub(crate) const PID_LPF_HZ: f64 = 30.0;
	pub(crate) const MOTOR_LAG_S: f32 = 0.2;
	pub(crate) const ROTOR_DRAG: f32 = 0.78;
	pub(crate) const EST_KP: f64 = 2.0;
	pub(crate) const EST_KI: f64 = 0.1;
	pub(crate) const CTBR_HOLD: usize = 10;
	pub(crate) const ALT_PD: (f64, f64, f64) = (2.0, 1.0, 0.25);
	/// ADIS16448 at ×1 (the `nom` cell): gyro sigma, gyro bias walk, accel sigma.
	pub(crate) const IMU_NOISE: (f32, f32, f32) = (0.01073277832, 3.8785e-05, 0.1264912);
	/// pos_sensor_config.PRESETS["mocap"] as the scorer kwarg (the ctrl93 fixtures' line).
	pub(crate) const MOCAP: [f32; 11] = [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07];
}

/// logs/controller/ctrl88/frozen.json "winner": (T_d, q_att, q_rate, l).
pub(crate) const CTRL88_TUNED: (f64, f64, f64, f64) = (0.25, 100.0, 0.125, 0.02);

/// One row of the Stage-0 table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrackRow
{
	Teacher,
	RowB,
	RowA,
	Lqi,
}

impl TrackRow
{
	pub(crate) const ALL: [TrackRow; 4] = [TrackRow::Teacher, TrackRow::RowB, TrackRow::RowA, TrackRow::Lqi];

	pub(crate) fn label(self) -> &'static str
	{
		match self
		{
			TrackRow::Teacher => "TT-0 teacher (privileged MPCOF)",
			TrackRow::RowB => "row B: tuned MPCOF est+biascomp",
			TrackRow::RowA => "row A: tuned MPCOF est-fed",
			TrackRow::Lqi => "LQI (motor-level, est-fed)",
		}
	}

	fn teacher_id(self) -> u8
	{
		if self == TrackRow::Lqi { 3 } else { 4 }
	}

	/// True state (privileged) vs the Mahony estimate + the mocap sensor.
	fn privileged(self) -> bool
	{
		self == TrackRow::Teacher
	}

	fn cascade(self) -> bool
	{
		self != TrackRow::Lqi
	}

	/// The CTRL-88 tuned knobs (rows A / B) as the rival probe arms them.
	fn probe(self) -> Option<RivalProbe>
	{
		let (_, qa, qr, l) = CTRL88_TUNED;
		let tuned = || RivalProbe::measure_only().with_mpc_weights(qa, qr, 1.0).with_observer_gain(l);
		match self
		{
			TrackRow::RowB => Some(tuned().with_bias_comp()),
			TrackRow::RowA => Some(tuned()),
			_ => None,
		}
	}

	fn design_lag(self) -> Option<f32>
	{
		match self
		{
			TrackRow::RowA | TrackRow::RowB => Some(CTRL88_TUNED.0 as f32),
			_ => None,
		}
	}
}

/// Probe knobs (§9 Stage 0; D5, D7).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrackCfg
{
	pub(crate) max_tilt_deg: f64,
	pub(crate) laps: f64,
	pub(crate) ramp_s: f64,
	pub(crate) crash_m: f64,
	pub(crate) base_seed: u64,
	/// The plant's rotor drag (1/s); the nominal CF2.1 cell flies 0.78.
	pub(crate) rotor_drag: f32,
	/// DIAGNOSTIC, NOT §3: the flown row adds k·v_ref to its feed-forward (the rotor-drag
	/// deceleration at the reference speed; k = the airframe constant). 0 = TT-0 as designed.
	pub(crate) drag_ff: f64,
	/// DIAGNOSTIC, NOT §3: single-time lead τ (s) — the FEED-FORWARD terms read a_ref and
	/// v_ref at t + τ; the error terms (e, ev) stay at t. 0 = TT-0 as designed.
	pub(crate) lead_s: f64,
}

impl TrackCfg
{
	pub(crate) const STAGE0: TrackCfg =
		TrackCfg { max_tilt_deg: 40.0, laps: 4.0, ramp_s: 1.0, crash_m: 1.0, base_seed: 31337101, rotor_drag: cf21::ROTOR_DRAG, drag_ff: 0.0, lead_s: 0.0 };
}

/// One episode's tracking record.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct EpisodeOut
{
	pub(crate) crashed: bool,
	pub(crate) crash_step: Option<usize>,
	pub(crate) sum_e3_sq: f64,
	pub(crate) sum_exy_sq: f64,
	pub(crate) max_e3: f64,
	pub(crate) n_w: usize,
}

impl EpisodeOut
{
	pub(crate) fn rmse3(&self) -> f64
	{
		(self.sum_e3_sq / self.n_w.max(1) as f64).sqrt()
	}

	pub(crate) fn rmse_xy(&self) -> f64
	{
		(self.sum_exy_sq / self.n_w.max(1) as f64).sqrt()
	}

	fn crash(&mut self, step: usize)
	{
		self.crashed = true;
		self.crash_step = Some(step);
	}

	fn record(&mut self, dxy2: f64, dz2: f64)
	{
		self.sum_exy_sq += dxy2;
		self.sum_e3_sq += dxy2 + dz2;
		self.max_e3 = self.max_e3.max((dxy2 + dz2).sqrt());
		self.n_w += 1;
	}
}

/// The nominal pwm that delivers g (nominal mass, k_thrust) — every row's anchor.
pub(crate) fn hover_pwm() -> f64
{
	crate::dagger_train::nominal_hover_pwm(cf21::PID_HOVER_N, 0.0, cf21::G, cf21::KT)
}

fn nominal_mass() -> f32
{
	crate::dagger_train::nominal_mass_kg(cf21::PID_HOVER_N, 0.0, cf21::G)
}

fn airframe(rotor_drag: f32) -> Result<AirframeRs, String>
{
	use cf21::*;
	let (plant, _) = crate::stage1::stage1_extras(true, rotor_drag, false, G, 1.0, 1.0, 0.5236)?;
	let plant = plant.with_actuator(MOTOR_LAG_S, 0.0, 0.0)?;
	let pid_fw = crate::pid_firmware::AttitudePidFirmwareRs::from_si_arrays(
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, KT as f64, (1.0 / DT).round() as u32, PID_ATT_HZ, PID_LPF_HZ,
	);
	Ok(AirframeRs {
		dt: DT,
		arm_length: ARM,
		k_thrust: KT,
		k_drag: KD,
		inertia: INERTIA,
		gravity: G,
		pid_fw,
		teacher_hover: Some(hover_pwm()),
		motor_lag_s: MOTOR_LAG_S,
		plant,
	})
}

/// One controller flying one episode.
struct Rig
{
	row: TrackRow,
	sim: AttitudeSim,
	teacher: Teacher,
	over_rate: Option<crate::ctbr::CtbrOverRate>,
	est: Option<crate::mahony_f32::MahonyF32>,
	probe: Option<RivalProbe>,
	pd: AltitudePd,
	pl: PositionLoop,
	anchor: f64,
	drag_ff: f64,
	lead_s: f64,
	last: [f32; 4],
}

impl Rig
{
	fn new(row: TrackRow, cfg: &TrackCfg) -> Result<Rig, String>
	{
		let af = airframe(cfg.rotor_drag)?;
		let design = crate::design_model::DesignModel { motor_lag_s: row.design_lag() };
		let mut teacher = af.designed(design).teacher(row.teacher_id());
		let mut probe = row.probe();
		if let Some(p) = probe.as_mut()
		{
			p.arm(&mut teacher, Some((cf21::EST_KP, cf21::EST_KI)), cf21::DT)?;
		}
		let rate = af.pid_fw.as_ref().ok_or("CTRL-101 probe: the airframe has no firmware cascade")?.rate_stage();
		let (wn, z, md) = cf21::ALT_PD;
		Ok(Rig {
			row,
			sim: af.sim(),
			teacher,
			over_rate: row.cascade().then(|| crate::ctbr::CtbrOverRate::new(rate, cf21::CTBR_HOLD)),
			est: crate::mahony_f32::rival_estimator(!row.privileged(), cf21::DT, cf21::EST_KP, cf21::EST_KI),
			probe,
			pd: AltitudePd::from_plant(nominal_mass() as f64, cf21::G as f64, cf21::KT as f64, wn, z, md)?,
			pl: PositionLoop::from_plant(cf21::G as f64, 1.0, 1.0, cfg.max_tilt_deg.to_radians())?,
			anchor: hover_pwm(),
			drag_ff: cfg.drag_ff,
			lead_s: cfg.lead_s,
			last: [0.5; 4],
		})
	}

	/// Episode start: hover on the reference start, the nominal weather, this seed.
	fn begin(&mut self, ep_seed: u64) -> Result<(), String>
	{
		let q0 = [1.0f32, 0.0, 0.0, 0.0];
		self.teacher.reset();
		self.sim.reset(Some(q0), Some([0.0; 3]));
		self.sim.set_translation_core(nominal_mass())?;
		self.sim.set_vertical_state(0.0, 0.0);
		self.sim.set_horizontal_state(0.0, 0.0, 0.0, 0.0);
		self.sim.arm_pos_sensor(crate::pos_sensor::PosSensorSpec::from_kwarg(Some(&cf21::MOCAP), cf21::DT)?, ep_seed);
		if let Some(e) = self.est.as_mut()
		{
			e.reset(q0);
		}
		let (gs, gw, acc) = cf21::IMU_NOISE;
		self.sim.set_disturbance([0.0; 3], 0.0, 0.1, [1.0; 4], gs, gw, acc, ep_seed, 0.0, 0, 0, 0.0);
		self.arm_episode()
	}

	fn arm_episode(&mut self) -> Result<(), String>
	{
		if self.row.privileged()
		{
			self.teacher.arm_privileged(&self.sim.true_plant(), None)?;
		}
		if let Some(o) = self.over_rate.as_mut()
		{
			o.reset();
		}
		if let Some(p) = self.probe.as_mut()
		{
			p.begin_episode();
		}
		self.last = [0.5; 4];
		Ok(())
	}

	/// What this row reads of [x, y, z, vx, vy, vz]: the truth (privileged) or the sensor.
	fn translational(&self) -> [f32; 6]
	{
		if self.row.privileged() { self.sim.pos_truth() } else { self.sim.pos_obs() }
	}

	/// This step's pwm at time `t_s` against `traj`.
	fn control(&mut self, t_s: f64, traj: &Fig8) -> Result<[f32; 4], String>
	{
		let (gyro, accel) = self.sim.read_imu();
		let q = match self.est.as_mut()
		{
			Some(e) => e.update(gyro, accel),
			None => self.sim.quaternion(),
		};
		let s = self.translational();
		let r = traj.sample(t_s);
		self.teacher.observe(gyro, self.last.map(|v| v as f64));
		let coll = self.pd.delta((0.0f32 - s[2]) as f64, s[5] as f64);
		let e = [r.p[0] - s[0] as f64, r.p[1] - s[1] as f64];
		let ev = [r.v[0] - s[3] as f64, r.v[1] - s[4] as f64];
		let tt = self.pl.tilt_ref_track(e, ev, self.feed_forward(t_s, traj), 0.0);
		let coll = coll + self.pl.collective_ff(self.anchor, tt.n);
		let tgt = [tt.roll as f32, tt.pitch as f32, 0.0];
		let pwm = self.command(q, gyro, tgt, [s[3], s[4]], coll)?;
		Ok(pwm.map(|v| v as f32))
	}

	/// The feed-forward acceleration: a_ref (+ k·v_ref), both read at t + lead. With
	/// drag_ff = lead_s = 0 it is a_ref(t), the §3 term, operand for operand.
	fn feed_forward(&self, t_s: f64, traj: &Fig8) -> [f64; 2]
	{
		let f = traj.sample(t_s + self.lead_s);
		if self.drag_ff == 0.0
		{
			return f.a;
		}
		[f.a[0] + self.drag_ff * f.v[0], f.a[1] + self.drag_ff * f.v[1]]
	}

	/// The cascade (label → firmware rate loop) or the motor-level law + collective.
	fn command(&mut self, q: [f32; 4], gyro: [f32; 3], tgt: [f32; 3], v_meas: [f32; 2], coll: f64) -> Result<[f64; 4], String>
	{
		let Some(o) = self.over_rate.as_mut()
		else
		{
			let base = self.teacher.step_rs(q, gyro, tgt);
			return Ok(base.map(|b| (b + coll).clamp(0.0, 1.0)));
		};
		let tgt = match self.probe.as_mut()
		{
			Some(p) => p.compensated_target(tgt, v_meas, q),
			None => tgt,
		};
		let label = self.teacher.ctbr_label(q, gyro, tgt, cf21::CTBR_HOLD, coll)?;
		Ok(o.fly(label, gyro))
	}

	/// Step the plant; record the TRUE error against the reference at the new time.
	fn advance(&mut self, pwm: [f32; 4]) -> [f32; 3]
	{
		self.sim.step(pwm);
		self.last = pwm;
		let [x, y, z, ..] = self.sim.pos_truth();
		[x, y, z]
	}
}

/// Fly one episode of `row` on `traj`; `ep` keys the sensor seeds.
pub(crate) fn fly_episode(row: TrackRow, traj: &Fig8, cfg: &TrackCfg, ep: u64) -> Result<EpisodeOut, String>
{
	let dt = cf21::DT as f64;
	let steps = (traj.episode_s(cfg.laps) / dt).round() as usize;
	let w0 = (traj.ramp_s() / dt).round() as usize;
	let mut rig = Rig::new(row, cfg)?;
	rig.begin(disturbance_episode_seed(cfg.base_seed, ep))?;
	let mut out = EpisodeOut::default();
	for k in 0..steps
	{
		if rig.sim.is_unstable()
		{
			out.crash(k);
			break;
		}
		let pwm = rig.control(k as f64 * 1e-3, traj)?;
		let p = rig.advance(pwm);
		if !score_step(&mut out, traj.sample((k + 1) as f64 * 1e-3).p, p, k + 1 > w0, cfg.crash_m)
		{
			out.crash(k + 1);
			break;
		}
	}
	if !out.crashed && rig.sim.is_unstable()
	{
		out.crash(steps);
	}
	Ok(out)
}

/// Accumulate one step; false = the D7 crash (non-finite or 3-D error > crash_m).
fn score_step(out: &mut EpisodeOut, p_ref: [f64; 2], p: [f32; 3], in_window: bool, crash_m: f64) -> bool
{
	let (dx, dy, dz) = (p_ref[0] - p[0] as f64, p_ref[1] - p[1] as f64, -(p[2] as f64));
	let (dxy2, dz2) = (dx * dx + dy * dy, dz * dz);
	let e3 = (dxy2 + dz2).sqrt();
	if !e3.is_finite() || e3 > crash_m
	{
		return false;
	}
	if in_window
	{
		out.record(dxy2, dz2);
	}
	true
}

/// `episodes` episodes of `row` at period `period_s` (rayon over episodes; deterministic:
/// every episode owns its rig and its seed, results in episode order).
pub(crate) fn fly_cell(row: TrackRow, period_s: f64, cfg: &TrackCfg, episodes: usize) -> Result<Vec<EpisodeOut>, String>
{
	let traj = Fig8::test(period_s, cfg.ramp_s)?;
	(0..episodes as u64).into_par_iter().map(|ep| fly_episode(row, &traj, cfg, ep)).collect()
}

/// §6.1 aggregation of one (row, T) cell.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CellSummary
{
	pub(crate) episodes: usize,
	pub(crate) successes: usize,
	pub(crate) rmse_xy: f64,
	pub(crate) rmse3: f64,
	pub(crate) rmse_xy_pooled: f64,
	pub(crate) max_e3: f64,
	pub(crate) max_e3_worst: f64,
}

impl CellSummary
{
	pub(crate) fn of(eps: &[EpisodeOut]) -> CellSummary
	{
		let ok: Vec<&EpisodeOut> = eps.iter().filter(|e| !e.crashed).collect();
		let n = ok.len().max(1) as f64;
		let mean = |f: &dyn Fn(&EpisodeOut) -> f64| ok.iter().map(|e| f(e)).sum::<f64>() / n;
		let (sq, cnt) = ok.iter().fold((0.0, 0usize), |(s, c), e| (s + e.sum_exy_sq, c + e.n_w));
		let nan_if_none = |v: f64| if ok.is_empty() { f64::NAN } else { v };
		CellSummary {
			episodes: eps.len(),
			successes: ok.len(),
			rmse_xy: nan_if_none(mean(&|e| e.rmse_xy())),
			rmse3: nan_if_none(mean(&|e| e.rmse3())),
			rmse_xy_pooled: nan_if_none((sq / cnt.max(1) as f64).sqrt()),
			max_e3: nan_if_none(mean(&|e| e.max_e3)),
			max_e3_worst: nan_if_none(ok.iter().map(|e| e.max_e3).fold(0.0, f64::max)),
		}
	}

	/// The house flooring: one fail never prints 100 %.
	pub(crate) fn success_pct(&self) -> f64
	{
		let p = 100.0 * self.successes as f64 / self.episodes.max(1) as f64;
		if self.successes < self.episodes { p.min(99.9) } else { p }
	}

	pub(crate) fn crashes(&self) -> usize
	{
		self.episodes - self.successes
	}
}
