//! CTRL-202: what the C ports of the tables' rivals need, from the Rust rivals themselves (added by record_ticks.py to
//! the workspace COPY only). $C202_RIVAL_DIR/tables.txt: the tuned MPCOF row's offline tables (ctrl51_export::tables on
//! its design: lag 0.25 s, weights 100 / 0.125 / 1, observer gain 0.02), the outer loops' constants and the firmware
//! attitude stage's gains. And the tuned MPCOF's flights from the two starts of start_flights.rs, as first recorded and as its table row flies.

use crate::ctbr_axis_mpc::AxisWeights;
use crate::ctrl51_export::{line, tables, Design};
use crate::dagger_train::{AirframeRs, RewardGatedConfigPacked};
use crate::start_flights::{config, fly_all, MpcofStart, EST};

const TUNED: Design = Design { lag_s: 0.25, weights: AxisWeights { q_att: 100.0, q_rate: 0.125, r: 1.0 }, l_gain: 0.02 };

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

#[test]
fn c202_export_rivals()
{
	let dir = std::env::var("C202_RIVAL_DIR").expect("C202_RIVAL_DIR");
	let c = config();
	let af = AirframeRs::from_cfg(&c);
	let rate = af.pid_fw.as_ref().expect("cf21 firmware cascade").rate_stage();
	let mut s = tables(&af, &rate, &TUNED);
	line(&mut s, "outer", &outer_constants(&c, af.dt));
	line(&mut s, "outer_regime", &regime_constants(&c, af.dt));
	line(&mut s, "att_gains", &c.af_pid_att);
	line(&mut s, "est", &[EST.0 as f64, EST.1 as f64]);
	line(&mut s, "hover_n", &[c.af_pid_hover_n]);
	std::fs::write(format!("{dir}/tables.txt"), s).unwrap();
	fly_all("mpcof", &mut MpcofStart::new(&TUNED, false), false);
	fly_all("mpcofest", &mut MpcofStart::new(&TUNED, true), false);
}
