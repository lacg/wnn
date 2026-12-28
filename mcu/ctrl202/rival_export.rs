//! CTRL-202: what the C ports of the tables' rivals need, from the Rust rivals themselves (added by record_ticks.py to
//! the workspace COPY only). $C202_RIVAL_DIR/tables.txt: the tuned MPCOF row's offline tables (ctrl51_export::tables on
//! its design: lag 0.25 s, weights 100 / 0.125 / 1, observer gain 0.02), the outer loops' constants and the firmware
//! attitude stage's gains. And the two CTRL-51 regimes the scorers do not fly (nominal: 5 deg; upset: 60 deg, 8 rad/s),
//! flown by the same tuned MPCOF with the same outer laws, written as tick_rec rows.

use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::ctbr_axis_mpc::AxisWeights;
use crate::ctrl51_export::{cfg, line, tables, Design, N_O};
use crate::dagger_train::{AirframeRs, RewardGatedConfigPacked};
use crate::episode_regime::{alt_pd_for, draw_translation_episode, pos_loop_for};

const TUNED: Design = Design { lag_s: 0.25, weights: AxisWeights { q_att: 100.0, q_rate: 0.125, r: 1.0 }, l_gain: 0.02 };
const EST: (f32, f32) = (2.0, 0.1);

/// The scorer's own outer-loop constants (dagger_train::score_classical_baseline_core), in outer_init's order.
fn outer_constants(c: &RewardGatedConfigPacked, dt: f32) -> Vec<f64>
{
	let mass = crate::dagger_train::nominal_mass_kg(c.af_pid_hover_n, c.af_mass, c.af_gravity);
	let anchor = crate::dagger_train::nominal_hover_pwm(c.af_pid_hover_n, c.af_mass, c.af_gravity, c.af_k_thrust);
	vec![mass as f64, c.af_gravity as f64, c.af_k_thrust as f64, 2.0, 1.0, 0.25, 1.0, 1.0, 40f64.to_radians(), anchor, dt as f64]
}

/// The same for the two regimes' config (alt_pd_for / pos_loop_for).
fn regime_constants(c: &RewardGatedConfigPacked, dt: f32) -> Vec<f64>
{
	let f = [c.af_mass, c.af_gravity, c.af_k_thrust, c.alt_pd_omega, c.alt_pd_zeta, c.alt_pd_max_delta, c.teacher_omega(), c.pos_zeta, c.pos_max_tilt_rad, 0.0, dt];
	f.map(|v| v as f64).to_vec()
}

fn fly(c: &RewardGatedConfigPacked, af: &AirframeRs, rng: &mut SmallRng, tilt_deg: f64, rate0: f64)
{
	let mut sim = af.sim();
	let mut teacher = AirframeRs { motor_lag_s: TUNED.lag_s, ..af.clone() }.teacher(4);
	teacher.set_ctbr_mpc_weights(TUNED.weights).unwrap();
	teacher.set_ctbr_observer_gain(TUNED.l_gain).unwrap();
	let mut pilot = crate::ctbr::CtbrOverRate::new(af.pid_fw.as_ref().unwrap().rate_stage(), N_O);
	let mut abp = crate::att_bias_pred::AttBiasPredictor::new(EST.0, EST.1, af.dt);
	let (pd, pl) = (alt_pd_for(c).unwrap(), pos_loop_for(c).unwrap());
	let mut alt = crate::altitude_integrator::AltitudeIntegrator::new(crate::altitude_integrator::AltIntegralMode::Pi, &pd, c.af_gravity as f64, af.dt).unwrap();
	let (q0, w0) = crate::dagger_train::sample_initial_state(rng, tilt_deg.to_radians(), c.max_initial_yaw_rad, rate0, c.max_initial_yaw_rate, [true; 3]);
	sim.reset(Some(q0), Some(w0));
	draw_translation_episode(&mut sim, c, rng);
	crate::dagger_train::apply_cfg_disturbance(&mut sim, c, rng);
	teacher.reset();
	crate::tick_rec::rival_begin(sim.quaternion());
	let mut last = [0.5f32; 4];
	for _ in 0..c.steps_per_episode
	{
		if sim.is_unstable()
		{
			break;
		}
		let (gyro, accel) = sim.read_imu();
		let q = sim.quaternion();
		let ([x, y], [vx, vy]) = (sim.position_xy_rs(), sim.velocity_xy_rs());
		let (raw, vz) = (c.target_altitude - sim.altitude_rs(), sim.vertical_velocity_rs());
		let shaped = alt.shape(raw, vz);
		teacher.observe(gyro, last.map(|v| v as f64));
		let coll = pd.delta(shaped.0 as f64, shaped.1 as f64);
		let (r, p) = pl.tilt_ref(-(x as f64), vx as f64, -(y as f64), vy as f64);
		let b = abp.step([vx, vy], q);
		let target = [r as f32 + b[0], p as f32 + b[1], 0.0];
		let label = teacher.ctbr_label(q, gyro, target, N_O, coll).unwrap();
		let pwm = pilot.fly(label, gyro).map(|v| v as f32);
		crate::tick_rec::rival_tick(crate::tick_rec::RivalTick {
			f32s: [&gyro[..], &accel[..], &q[..], &last[..], &[raw, vz, x, y, vx, vy][..]].concat(),
			track: None,
			target,
			label,
			pwm,
			alt_shaped: shaped.0,
		});
		last = pwm;
		sim.step(last);
	}
}

#[test]
fn c202_export_rivals()
{
	let dir = std::env::var("C202_RIVAL_DIR").expect("C202_RIVAL_DIR");
	let mut c = cfg(2000);
	// The scorers' cf21_brushless at full precision (Python Airframe.cf21_brushless; l4c_cfg carries rounded copies).
	c.af_arm_length = 0.07071067811865477;
	c.af_k_drag = 0.00569278844371417;
	c.af_inertia = [3.0039824567715368e-05, 3.019189704319525e-05, 5.304310132397547e-05];
	let af = AirframeRs::from_cfg(&c);
	let rate = af.pid_fw.as_ref().expect("cf21 firmware cascade").rate_stage();
	let mut s = tables(&af, &rate, &TUNED);
	line(&mut s, "outer", &outer_constants(&c, af.dt));
	line(&mut s, "outer_regime", &regime_constants(&c, af.dt));
	line(&mut s, "att_gains", &c.af_pid_att);
	line(&mut s, "est", &[EST.0 as f64, EST.1 as f64]);
	line(&mut s, "hover_n", &[c.af_pid_hover_n]);
	std::fs::write(format!("{dir}/tables.txt"), s).unwrap();
	for (name, eps, tilt, rate0, seed) in [("nominal", 20, 5.0, c.max_initial_body_rate, 0xC751_0001u64), ("upset", 20, 60.0, 8.0, 0xC751_0003)]
	{
		let mut rng = SmallRng::seed_from_u64(seed);
		let path = format!("{dir}/mpcof_{name}.f64");
		let _ = std::fs::remove_file(&path);
		std::env::set_var("C202_FILE", &path);
		for _ in 0..eps
		{
			fly(&c, &af, &mut rng, tilt, rate0);
		}
		crate::tick_rec::c202_flush();
	}
}
