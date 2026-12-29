//! CTRL-202: the two starts the scorers do not fly (nominal: 5 deg; upset: 60 deg, 8 rad/s), flown by EVERY controller from the same episodes (added by
//! record_ticks.py to the workspace COPY only). The drone, the initial state and the weather of an episode come from the regime's
//! seed and its number alone (nothing is drawn while flying), so each controller meets the same 20 ($C202_START_EPISODES = more of them, CTRL-211: the first 20 stay the same). Every flight lasts 10 s; the
//! first RECORDED ticks are written as tick_rec rows, and how the flight went goes to $C202_RIVAL_DIR/starts.yaml.
//!
//! Cost recordings, not a TEST read: these are CTRL-51's episodes, on no TEST unit.

use std::io::Write;

use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::controller::{AttitudeSim, WnnController};
use crate::ctrl51_export::cfg;
use crate::dagger_train::{AirframeRs, RewardGatedConfigPacked};
use crate::episode_regime::{alt_pd_for, draw_translation_episode};
use crate::fair_pilot::{FairPilot, Measured};
use crate::stage1::Stage1Cfg;

const STEPS: usize = 10_000;
const RECORDED: usize = 2_000;
/// CTRL-202's flights per start, and how many of them are recorded tick by tick.
const EPISODES: usize = 20;
/// Name, largest tilt (deg), largest body rate (rad/s; None = the config's), seed.
const STARTS: [(&str, f64, Option<f64>, u64); 2] = [("nominal", 5.0, None, 0xC751_0001), ("upset", 60.0, Some(8.0), 0xC751_0003)];
pub(crate) const EST: (f32, f32) = (2.0, 0.1);

fn var(k: &str) -> String
{
	std::env::var(k).unwrap_or_default()
}

fn count(k: &str) -> usize
{
	let v = var(k);
	if v.is_empty() { EPISODES } else { v.parse().expect(k) }
}

fn episodes() -> usize
{
	count("C202_START_EPISODES")
}

pub(crate) trait StartPilot
{
	/// `collective` = the episode's commanded collective (pwm).
	fn begin(&mut self, ep: usize, sim: &mut AttitudeSim, collective: f32);
	fn decide(&mut self, ep: usize, sim: &AttitudeSim) -> [f32; 4];
}

pub(crate) fn config() -> RewardGatedConfigPacked
{
	let mut c = cfg(RECORDED);
	// The scorers' cf21_brushless at full precision (Python Airframe.cf21_brushless; l4c_cfg carries rounded copies).
	c.af_arm_length = 0.07071067811865477;
	c.af_k_drag = 0.00569278844371417;
	c.af_inertia = [3.0039824567715368e-05, 3.019189704319525e-05, 5.304310132397547e-05];
	c
}

/// How one flight went: the table's rule (never further than 1 m from the hover point) and its last 2 s.
#[derive(Default)]
struct Outcome
{
	lost_at: Option<usize>,
	crashed_at: Option<usize>,
	start_tilt: f64,
	max_dist: f64,
	dist: f64,
	tilt: f64,
}

impl Outcome
{
	fn sample(&mut self, t: usize, sim: &AttitudeSim, target_z: f32)
	{
		let [x, y] = sim.position_xy_rs().map(|v| v as f64);
		let dz = (target_z - sim.altitude_rs()) as f64;
		let d = (x * x + y * y + dz * dz).sqrt();
		if !(d <= crate::track_fail::TRACK_FAIL_M)
		{
			self.lost_at.get_or_insert(t);
		}
		self.max_dist = self.max_dist.max(d);
		if t >= STEPS - RECORDED
		{
			self.dist += d / RECORDED as f64;
			self.tilt += tilt_deg(sim) / RECORDED as f64;
		}
	}

	fn yaml(&self, ep: usize) -> String
	{
		let ms = |t: Option<usize>| t.map_or("null".into(), |t| t.to_string());
		format!("  - {{episode: {ep}, start_tilt_deg: {:.2}, lost_at_ms: {}, crashed_at_ms: {}, max_distance_m: {:.4}, last_2s_distance_m: {:.4}, last_2s_tilt_deg: {:.4}}}\n",
			self.start_tilt, ms(self.lost_at), ms(self.crashed_at), self.max_dist, self.dist, self.tilt)
	}
}

fn tilt_deg(sim: &AttitudeSim) -> f64
{
	crate::track_fail::tilt_angle(None, sim.quaternion()).to_degrees() as f64
}

/// A drone, its start and its weather for the next episode; returns the commanded collective.
fn arm(c: &RewardGatedConfigPacked, af: &AirframeRs, rng: &mut SmallRng, tilt: f64, rate: f64) -> (AttitudeSim, f32)
{
	let mut sim = af.sim();
	let (q0, w0) = crate::dagger_train::sample_initial_state(rng, tilt.to_radians(), c.max_initial_yaw_rad, rate, c.max_initial_yaw_rate, [true; 3]);
	sim.reset(Some(q0), Some(w0));
	let collective = draw_translation_episode(&mut sim, c, rng);
	crate::dagger_train::apply_cfg_disturbance(&mut sim, c, rng);
	(sim, collective)
}

fn fly(p: &mut dyn StartPilot, ep: usize, sim: &mut AttitudeSim, collective: f32, target_z: f32) -> Outcome
{
	let mut out = Outcome { start_tilt: tilt_deg(sim), ..Default::default() };
	p.begin(ep, sim, collective);
	for t in 0..STEPS
	{
		if sim.is_unstable()
		{
			out.crashed_at = Some(t);
			out.lost_at.get_or_insert(t);
			break;
		}
		if t == RECORDED
		{
			crate::tick_rec::stop();
		}
		let pwm = p.decide(ep, sim);
		sim.step(pwm);
		out.sample(t, sim, target_z);
	}
	crate::tick_rec::stop();
	out
}

/// Both starts, all episodes, into $C202_RIVAL_DIR/<name>_<start>.f64 and starts.yaml. `nominal_anchor`: the commanded collective
/// is the hover of the NOMINAL mass (the same draws either way).
pub(crate) fn fly_all(name: &str, p: &mut dyn StartPilot, nominal_anchor: bool)
{
	let (dir, eps, file) = (var("C202_RIVAL_DIR"), var("C202_EPS"), var("C202_FILE"));
	std::env::set_var("C202_EPS", count("C202_START_RECORDS").to_string());
	let mut c = config();
	c.anchor_nominal_mass = nominal_anchor;
	let af = AirframeRs::from_cfg(&c);
	let mut report = String::new();
	for (start, tilt, rate, seed) in STARTS
	{
		let path = format!("{dir}/{name}_{start}.f64");
		let _ = std::fs::remove_file(&path);
		std::env::set_var("C202_FILE", &path);
		report += &format!("---\ncontroller: {name}\nstart: {start}\nflights:\n");
		let mut rng = SmallRng::seed_from_u64(seed);
		for ep in 0..episodes()
		{
			let (mut sim, collective) = arm(&c, &af, &mut rng, tilt, rate.unwrap_or(c.max_initial_body_rate));
			report += &fly(p, ep, &mut sim, collective, c.target_altitude).yaml(ep);
		}
		crate::tick_rec::c202_flush();
	}
	std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/starts.yaml")).unwrap().write_all(report.as_bytes()).unwrap();
	std::env::set_var("C202_EPS", eps);
	std::env::set_var("C202_FILE", file);
}

/// The name a scorer call was asked to fly from the starts first (fly_ticks.py), once.
fn asked() -> Option<String>
{
	let name = var("C202_START");
	std::env::set_var("C202_START", "");
	(!name.is_empty()).then_some(name)
}

/// The WNN as its scorer built it, on the scorer's own inputs, with these episodes' anchors.
struct WnnStart
{
	c: WnnController,
	s1: Stage1Cfg,
	/// The scorer's own hold path (all zero): R3-B reads its velocity error through it.
	hold: std::sync::Arc<crate::ref_table::RefTable>,
	anchor: crate::wnn_pilot::WnnAnchor,
	target: [f32; 3],
	alt_int: crate::altitude_integrator::AltitudeIntegrator,
}

impl StartPilot for WnnStart
{
	fn begin(&mut self, ep: usize, sim: &mut AttitudeSim, collective: f32)
	{
		// collective_pwm(ep) = hover(mass) x (1 + frac): the nominal hover and the fraction that gives `collective`.
		let hover = (self.s1.mass[ep] * self.anchor.gravity / (4.0 * self.anchor.k_thrust)).sqrt();
		self.s1.collective_frac[ep] = collective / hover - 1.0;
		self.alt_int = self.s1.alt_int;
		sim.arm_reference(Some(self.hold.clone()));
		crate::wnn_pilot::begin_wnn_episode(&mut self.c, Some(&self.s1), ep, sim.quaternion(), 0, self.anchor);
	}

	fn decide(&mut self, ep: usize, sim: &AttitudeSim) -> [f32; 4]
	{
		let p = crate::wnn_pilot::wnn_decide(&mut self.c, sim, Some(&self.s1), ep, &mut self.alt_int, self.target, self.anchor).0;
		[p[0], p[1], p[2], p[3]]
	}
}

pub(crate) fn wnn_starts(c: &WnnController, s1: Option<&Stage1Cfg>, target: [f32; 3], anchor: crate::wnn_pilot::WnnAnchor)
{
	let Some(name) = asked()
	else
	{
		return;
	};
	let cfg = config();
	let mut s1 = s1.expect("a translating scorer call").clone();
	s1.target_altitude = cfg.target_altitude;
	s1.mass = vec![cfg.af_mass; episodes()];
	s1.collective_frac = vec![0.0; episodes()];
	let hold = s1.track.take().expect("R3-B's hold carries a path").for_episode(0);
	assert!((0..hold.len()).all(|k| hold.row(k) == [0.0; 6]), "the starts are flown from a hold call");
	let alt_int = s1.alt_int;
	fly_all(&name, &mut WnnStart { c: c.clone(), s1, hold, anchor, target, alt_int }, var("C202_NOMINAL_ANCHOR") == "1");
}

/// A fair rival as its scorer built it: the Mahony attitude, the altitude integral and the tilt correction of its row.
struct FairStart
{
	f: FairPilot,
	law: crate::rival_pilot::RivalLaw,
	est: crate::mahony_f32::MahonyF32,
	abp: crate::att_bias_pred::AttBiasPredictor,
	alt_int0: crate::altitude_integrator::AltitudeIntegrator,
	alt_int: crate::altitude_integrator::AltitudeIntegrator,
	target_z: f32,
}

impl StartPilot for FairStart
{
	fn begin(&mut self, _ep: usize, sim: &mut AttitudeSim, _collective: f32)
	{
		self.f.reset();
		self.est.reset(sim.quaternion());
		self.abp.reset();
		self.alt_int = self.alt_int0;
		crate::tick_rec::rival_begin(sim.quaternion());
	}

	fn decide(&mut self, _ep: usize, sim: &AttitudeSim) -> [f32; 4]
	{
		let (gyro, accel) = sim.read_imu();
		let (q, s) = (self.est.update(gyro, accel), sim.pos_obs());
		let alt_err = self.target_z - s[2];
		let m = Measured { q, gyro, s, alt: self.alt_int.shape(alt_err, s[5]), alt_err, tilt_bias: self.abp.step([s[3], s[4]], q) };
		let pwm = self.f.decide(&self.law, None, &m).unwrap();
		fair_tick(&self.f, None, &m, &pwm);
		pwm.map(|v| v as f32)
	}
}

pub(crate) fn fair_starts(f: Option<&FairPilot>, alt_pd: (f64, f64, f64), mass: f32, alt_integral: u8, est: (f64, f64))
{
	let (Some(f), Some(name)) = (f, if f.is_some() { asked() } else { None })
	else
	{
		return;
	};
	let c = config();
	let dt = c.dt as f32;
	let pd = crate::altitude_pd::AltitudePd::from_plant(mass as f64, c.af_gravity as f64, c.af_k_thrust as f64, alt_pd.0, alt_pd.1, alt_pd.2).unwrap();
	let mode = crate::altitude_integrator::AltIntegralMode::from_u8(alt_integral).unwrap();
	let alt_int0 = crate::altitude_integrator::AltitudeIntegrator::new(mode, &pd, c.af_gravity as f64, dt).unwrap();
	let law = crate::rival_pilot::RivalLaw { alt_pd: Some(pd), pos_loop: None, track_law: None, ctbr_outer_hold: 0, target: [0.0; 3] };
	let mut p = FairStart {
		f: f.clone(),
		law,
		est: crate::mahony_f32::rival_estimator(true, dt, est.0, est.1).unwrap(),
		abp: crate::att_bias_pred::AttBiasPredictor::new(est.0 as f32, est.1 as f32, dt),
		alt_int0,
		alt_int: alt_int0,
		target_z: c.target_altitude,
	};
	fly_all(&name, &mut p, false);
}

/// One tick of a fair rival, as a rival row: `applied` holds its rate setpoint and collective, `track` its errors and
/// feed-forward, `label` the feed-forward one decision ago.
pub(crate) fn fair_tick(f: &FairPilot, reference: Option<(&crate::ref_table::RefTable, usize)>, m: &Measured, pwm: &[f64; 4])
{
	let (target, sp, coll) = f.rec_state();
	let track = reference.map(|(tab, k)| {
		let ((e, ev), [ff, _]) = (tab.errors(k, m.s), f.rec_feed_forward(tab, k));
		[e[0], e[1], ev[0], ev[1], ff[0], ff[1]]
	});
	let before = reference.map_or([0.0; 2], |(tab, k)| f.rec_feed_forward(tab, k)[1]);
	let out = [sp[0] as f32, sp[1] as f32, sp[2] as f32, coll as f32];
	crate::tick_rec::rival_tick(crate::tick_rec::RivalTick {
		f32s: [&m.gyro[..], &[0.0; 3][..], &m.q[..], &out[..], &[m.alt_err, m.s[5], m.s[0], m.s[1], m.s[3], m.s[4]][..]].concat(),
		track,
		target: [target[0], target[1], 0.0],
		label: [before[0], before[1], 0.0, 0.0],
		pwm: pwm.map(|v| v as f32),
		alt_shaped: m.alt.0,
	});
}

/// The tuned MPCOF row. First recording (28/12/2026): the true attitude and the config's 30 deg tilt limit. With `est`: the row
/// of the tables, on the Mahony estimate and with the scorers' 40 deg.
pub(crate) struct MpcofStart
{
	pub(crate) teacher: crate::optimal::Teacher,
	pub(crate) pilot: crate::ctbr::CtbrOverRate,
	pub(crate) abp: crate::att_bias_pred::AttBiasPredictor,
	pub(crate) est: Option<crate::mahony_f32::MahonyF32>,
	pub(crate) pos: crate::position_loop::PositionLoop,
	pub(crate) c: RewardGatedConfigPacked,
	pub(crate) alt_int: crate::altitude_integrator::AltitudeIntegrator,
	pub(crate) last: [f32; 4],
}

impl MpcofStart
{
	pub(crate) fn new(design: &crate::ctrl51_export::Design, estimated: bool) -> Self
	{
		let c = config();
		let af = AirframeRs::from_cfg(&c);
		let mut teacher = AirframeRs { motor_lag_s: design.lag_s, ..af.clone() }.teacher(4);
		teacher.set_ctbr_mpc_weights(design.weights).unwrap();
		teacher.set_ctbr_observer_gain(design.l_gain).unwrap();
		MpcofStart {
			teacher,
			pilot: crate::ctbr::CtbrOverRate::new(af.pid_fw.as_ref().unwrap().rate_stage(), crate::ctrl51_export::N_O),
			abp: crate::att_bias_pred::AttBiasPredictor::new(EST.0, EST.1, af.dt),
			est: crate::mahony_f32::rival_estimator(estimated, af.dt, EST.0 as f64, EST.1 as f64),
			alt_int: Self::integrator(&c, af.dt),
			pos: if estimated { crate::position_loop::PositionLoop::from_plant(c.af_gravity as f64, 1.0, 1.0, 40f64.to_radians()).unwrap() } else { crate::episode_regime::pos_loop_for(&c).unwrap() },
			c,
			last: [0.5; 4],
		}
	}

	fn integrator(c: &RewardGatedConfigPacked, dt: f32) -> crate::altitude_integrator::AltitudeIntegrator
	{
		crate::altitude_integrator::AltitudeIntegrator::new(crate::altitude_integrator::AltIntegralMode::Pi, &alt_pd_for(c).unwrap(), c.af_gravity as f64, dt).unwrap()
	}
}

impl StartPilot for MpcofStart
{
	fn begin(&mut self, _ep: usize, sim: &mut AttitudeSim, _collective: f32)
	{
		self.teacher.reset();
		self.pilot.reset();
		self.abp.reset();
		self.alt_int = Self::integrator(&self.c, self.c.dt as f32);
		self.last = [0.5; 4];
		if let Some(e) = self.est.as_mut()
		{
			e.reset(sim.quaternion());
		}
		crate::tick_rec::rival_begin(sim.quaternion());
	}

	fn decide(&mut self, _ep: usize, sim: &AttitudeSim) -> [f32; 4]
	{
		let (pd, pl) = (alt_pd_for(&self.c).unwrap(), &self.pos);
		let (gyro, accel) = sim.read_imu();
		let q = self.est.as_mut().map_or_else(|| sim.quaternion(), |e| e.update(gyro, accel));
		let ([x, y], [vx, vy]) = (sim.position_xy_rs(), sim.velocity_xy_rs());
		let (raw, vz) = (self.c.target_altitude - sim.altitude_rs(), sim.vertical_velocity_rs());
		let shaped = self.alt_int.shape(raw, vz);
		self.teacher.observe(gyro, self.last.map(|v| v as f64));
		let coll = pd.delta(shaped.0 as f64, shaped.1 as f64);
		let (r, p) = pl.tilt_ref(-(x as f64), vx as f64, -(y as f64), vy as f64);
		let b = self.abp.step([vx, vy], q);
		let target = [r as f32 + b[0], p as f32 + b[1], 0.0];
		let label = self.teacher.ctbr_label(q, gyro, target, crate::ctrl51_export::N_O, coll).unwrap();
		let pwm = self.pilot.fly(label, gyro).map(|v| v as f32);
		crate::tick_rec::rival_tick(crate::tick_rec::RivalTick {
			f32s: [&gyro[..], &accel[..], &q[..], &self.last[..], &[raw, vz, x, y, vx, vy][..]].concat(),
			track: None,
			target,
			label,
			pwm,
			alt_shaped: shaped.0,
		});
		self.last = pwm;
		pwm
	}
}
