//! CTRL-219: the ordinary day (ordinary_day.rs, day_plant.rs, battery.rs, shaders/ordinary_day.metal).
//!
//! Off = the earlier rollouts bit for bit: the flag-off pins (abi38 / ctrl86 / ctrl173 ...) run untouched on this build.

use crate::abi38_pins::{DT, EPS, KT};
use crate::battery::Battery;
use crate::controller::{disturbance_episode_seed, AttitudeSim};
use crate::ctrl173_strict_fp_tests::{all_weather, allin_episodes, cpu_traces, gpu_traces, report, Fixture};
use crate::ctrl86_flag_off_pins::{l2b_cfg, trained_on, Spelling};
use crate::day_plant::DayPlant;
use crate::ordinary_day::{scorer_days, OrdinaryDay, DAY_FIELDS};

const SEED: u64 = 777;

/// The kwarg from its named non-zero fields.
fn fields(set: &[(&str, f32)]) -> Vec<f32>
{
	let mut v = vec![0.0f32; DAY_FIELDS.len()];
	for (name, x) in set
	{
		v[DAY_FIELDS.iter().position(|f| f == name).expect("field name")] = *x;
	}
	v
}

/// Every field on at once, at or above the ordinary day's sizes.
fn everything() -> Vec<f32>
{
	fields(&[
		("thrust_shared", 0.05), ("thrust_motor", 0.03), ("gain_shared", 0.03), ("gain_motor", 0.02), ("torque_shared", 0.20), ("torque_motor", 0.05),
		("lag_shared", 0.20), ("lag_motor", 0.05), ("wear_max", 0.15), ("cog_x_m", 0.004), ("cog_y_m", 0.004), ("drag_x", 0.136), ("drag_y", 0.143),
		("att_mean_roll", 0.3), ("att_std_roll", 0.8), ("att_std_pitch", 0.6), ("att_std_yaw", 6.0), ("att_clip_roll", 1.8), ("att_clip_pitch", 1.5),
		("att_clip_yaw", 10.0), ("vel_mean_z", -0.051), ("vel_std_x", 0.02), ("vel_std_y", 0.02), ("vel_std_z", 0.005),
		("battery", 1.0), ("v_reset_lo", 3.45), ("v_reset_hi", 4.2),
	])
}

fn days(kw: &[f32], n: usize) -> Vec<DayPlant>
{
	scorer_days(Some(kw), DT, KT, true, true, SEED, n, "t").expect("a valid day")
}

fn span(v: impl Iterator<Item = f32>) -> (f32, f32)
{
	v.fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)))
}

fn near(got: f32, want: f32, tol: f32, what: &str)
{
	assert!((got - want).abs() <= tol, "{what}: {got} vs {want}");
}

#[test]
fn ctrl219_the_kwarg_is_checked()
{
	assert!(OrdinaryDay::from_kwarg(None, DT, KT).unwrap().is_none());
	assert!(OrdinaryDay::from_kwarg(Some(&[0.0; 3]), DT, KT).is_err(), "length");
	for (name, x) in [("thrust_shared", -0.1), ("wear_max", 1.0), ("cog_x_m", 0.5), ("att_std_yaw", f32::NAN)]
	{
		assert!(OrdinaryDay::from_kwarg(Some(&fields(&[(name, x)])), DT, KT).is_err(), "{name} = {x}");
	}
	assert!(OrdinaryDay::from_kwarg(Some(&fields(&[("battery", 1.0), ("v_reset_lo", 4.0), ("v_reset_hi", 3.5)])), DT, KT).is_err(), "lo > hi");
	assert!(OrdinaryDay::from_kwarg(Some(&everything()), DT, 2.4).is_err(), "the battery belongs to one vehicle");
	assert!(scorer_days(Some(&everything()), DT, KT, false, true, SEED, 2, "t").is_err(), "no translation");
	assert!(scorer_days(Some(&everything()), DT, KT, true, false, SEED, 2, "t").is_err(), "no weather");
	assert!(scorer_days(None, DT, KT, false, false, SEED, 2, "t").unwrap().is_empty());
}

#[test]
fn ctrl219_the_draws_fill_their_ranges_and_repeat()
{
	let only = |set: &[(&str, f32)]| days(&fields(set), 20_000);
	let (lo, hi) = span(only(&[("thrust_shared", 0.05)]).iter().map(|d| d.thrust[0]));
	near(lo, 0.95, 1e-3, "thrust lo");
	near(hi, 1.05, 1e-3, "thrust hi");
	assert!(only(&[("thrust_shared", 0.05)])[..50].iter().all(|d| d.thrust.iter().all(|t| *t == d.thrust[0])), "shared by the motors");
	assert!(only(&[("thrust_motor", 0.03)])[..50].iter().all(|d| d.thrust[0] != d.thrust[1]), "one per motor");
	let worn = only(&[("wear_max", 0.15)]);
	let (lo, hi) = span(worn.iter().flat_map(|d| d.thrust));
	near(lo, 0.85, 1e-3, "wear lo");
	near(hi, 1.0, 1e-3, "wear hi");
	let mean = worn.iter().map(|d| d.thrust[2] as f64).sum::<f64>() / worn.len() as f64;
	assert!((mean - 0.925).abs() < 2e-3, "an even draw: mean {mean}");
	assert!(worn.iter().all(|d| d.torque == d.thrust), "the wear is in the reaction torque too");
	let (lo, hi) = span(only(&[("cog_x_m", 0.01)]).iter().map(|d| d.cog[0]));
	near(lo, -0.01, 1e-4, "cog lo");
	near(hi, 0.01, 1e-4, "cog hi");
	let v = only(&[("vel_mean_z", -0.051), ("vel_std_z", 0.005)]);
	let m = v.iter().map(|d| d.velocity[2] as f64).sum::<f64>() / v.len() as f64;
	let s = (v.iter().map(|d| (d.velocity[2] as f64 - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
	assert!((m + 0.051).abs() < 2e-4 && (s - 0.005).abs() < 2e-4, "velocity {m} +- {s}");
	let deg = |d: &DayPlant| crate::controller::quat_to_euler_f64(d.measured_attitude([1.0, 0.0, 0.0, 0.0])).0.to_degrees() as f32;
	let (lo, hi) = span(only(&[("att_mean_roll", 0.3), ("att_std_roll", 0.8), ("att_clip_roll", 1.8)]).iter().map(deg));
	near(lo, -1.8, 1e-3, "roll error clip lo");
	near(hi, 1.8, 1e-3, "roll error clip hi");
	let a = days(&everything(), 8);
	assert_eq!(a, days(&everything(), 8));
	assert_eq!(a[..4], days(&everything(), 4)[..], "episode e does not depend on the pool");
	assert_ne!(a[0], a[1]);
}

/// The published equations, written again in f64 with their own constants, on a varying command: the f32 battery follows them.
#[test]
fn ctrl219_the_battery_follows_the_published_equations()
{
	let b = Battery::new(DT).unwrap();
	let mut s = b.start(3.9);
	let v_full = (0.7811f64 * 2900.0 / 880.35).powf(1.0 / 0.802);
	let (mut q, mut z, mut v, mut vc) = ((4.2 - 3.9) / 7.0212e-4f64, [0.0f64; 4], 3.9f64, 3.9f64);
	let a = [0.10f64, 0.02, 6.0, 0.30].map(|t| (-0.01 / t).exp());
	let mut w = [0.0f32; 4];
	let mut low = f64::MAX;
	for t in 0..10_000
	{
		let swing = if (t / 700) % 2 == 0 { 0.62 } else { 0.97 };
		let cmd: [f32; 4] = std::array::from_fn(|m| swing - 0.03 * m as f32);
		let want_u: Vec<f64> = cmd.iter().map(|c| v_full * (*c as f64).powf(1.0 / 0.802) / vc).collect();
		let excess = (want_u.iter().cloned().fold(0.0, f64::max) - 1.0).max(0.0);
		let u: Vec<f64> = want_u.iter().map(|x| (x - excess).clamp(0.0, 1.0)).collect();
		if t % 10 == 0
		{
			let speeds = if t == 0 { cmd } else { w };
			let load: f64 = u.iter().map(|x| x.powf(1.25)).sum();
			let rotor: f64 = speeds.iter().map(|x| (*x as f64 * 0.7811).powi(2)).sum();
			q += 0.01 * load;
			for (j, x) in [load, rotor, load, load * load].into_iter().enumerate()
			{
				z[j] = a[j] * z[j] + (1.0 - a[j]) * x;
			}
			v = (4.2 - 7.0212e-4 * q - 0.03955847 * z[0] - 0.10180777 * z[1] - 0.0419863 * z[2] - 0.02943918 * (load * load - z[3]).max(0.0)).clamp(2.8, 4.25);
		}
		let got = b.step(&mut s, cmd, (t > 0).then_some(w));
		for m in 0..4
		{
			let want = (u[m] * v / v_full).powf(0.802);
			assert!((got[m] as f64 - want).abs() < 2e-4, "step {t} motor {m}: {} vs {want}", got[m]);
		}
		assert!((s.volts() as f64 - v).abs() < 1e-3, "step {t}: {} V vs {v} V", s.volts());
		vc = 0.99f64.powf(0.5) * vc + (1.0 - 0.99f64.powf(0.5)) * v;
		low = low.min(v);
		w = got;
	}
	assert!(low < 3.5, "the pack never sagged ({low} V)");
}

/// Steady hover: the compensation holds the speed asked for; near full thrust on a tired pack it cannot.
#[test]
fn ctrl219_compensation_hides_the_battery_until_the_duty_is_full()
{
	let b = Battery::new(DT).unwrap();
	let settle = |v_reset: f32, c: f32| {
		let mut s = b.start(v_reset);
		let mut w = [c; 4];
		for _ in 0..3000
		{
			w = b.step(&mut s, [c; 4], Some(w));
		}
		(w[0], s.volts())
	};
	let hover = (0.0393f32 * 9.81 / 0.8).sqrt();
	for v in [3.45, 3.7, 4.2]
	{
		let (w, volts) = settle(v, hover);
		near(w, hover, 2e-3, "hover speed");
		eprintln!("[ctrl219] reset {v} V: hover on {volts:.3} V");
		assert!(volts < v - 0.15);
	}
	assert!(settle(3.45, 1.0).0 < 0.95, "a tired pack cannot give full thrust: {}", settle(3.45, 1.0).0);
	assert!(settle(4.2, 1.0).0 > settle(3.45, 1.0).0);
}

fn sim_on(d: DayPlant) -> AttitudeSim
{
	let mut sim = crate::dagger_train::AirframeRs::from_cfg(&l2b_cfg(4, Spelling::Legacy)).sim();
	sim.reset(None, None);
	sim.set_translation_core(0.0393).unwrap();
	sim.arm_day(d);
	sim
}

/// The signs: a centre of gravity ahead of the motors' centre pitches the nose down (+pitch), one to the left rolls left side down (-roll);
/// the errors sit on the measurements and not on the truth.
#[test]
fn ctrl219_signs_and_measurements()
{
	let neutral = days(&fields(&[]), 1)[0];
	let mut d = neutral;
	d.cog = [0.005, 0.0];
	let mut sim = sim_on(d);
	sim.step([0.69; 4]);
	assert!(sim.omega_rs()[1] > 0.0 && sim.omega_rs()[0] == 0.0, "{:?}", sim.omega_rs());
	d.cog = [0.0, 0.005];
	let mut sim = sim_on(d);
	sim.step([0.69; 4]);
	assert!(sim.omega_rs()[0] < 0.0 && sim.omega_rs()[1] == 0.0, "{:?}", sim.omega_rs());

	let err = days(&fields(&[("att_mean_roll", 2.0), ("att_mean_yaw", 7.0), ("vel_mean_z", -0.05), ("vel_mean_x", 0.02)]), 1)[0];
	let mut sim = sim_on(err);
	let q = sim.quaternion();
	assert_eq!(q, [1.0, 0.0, 0.0, 0.0]);
	let (roll, pitch, yaw) = crate::controller::quat_to_euler_f64(sim.measured_attitude(q));
	near(roll.to_degrees() as f32, 2.0, 1e-3, "measured roll");
	near(pitch.to_degrees() as f32, 0.0, 1e-3, "measured pitch");
	near(yaw.to_degrees() as f32, 7.0, 1e-3, "measured heading");
	let (truth, seen) = (sim.pos_truth(), sim.pos_obs());
	assert_eq!(truth[..3], seen[..3]);
	near(seen[5] - truth[5], -0.05, 1e-6, "vz");
	near(seen[3] - truth[3], 0.02, 1e-6, "vx");
	// The specific force of a level hover, seen by a frame rolled by +2 deg: +y component g sin 2, as an attitude of +2 deg would give.
	let (_, a) = sim.read_imu();
	near(a[1], 9.81 * 2.0f32.to_radians().sin(), 2e-3, "measured force y");
	// The filter fed with it stays on the measured attitude while the drone stays level.
	let mut est = crate::mahony_f32::MahonyF32::new(DT, 2.0, 0.1);
	est.reset(sim.measured_attitude(q));
	let mut e = q;
	for _ in 0..3000
	{
		let (g, a) = sim.read_imu();
		e = est.update(g, a);
		sim.step([(0.0393f32 * 9.81 / (4.0 * KT)).sqrt(); 4]);
	}
	let (r, _, y) = crate::controller::quat_to_euler_f64(e);
	near(r.to_degrees() as f32, 2.0, 0.02, "the filter's roll after 3 s");
	near(y.to_degrees() as f32, 7.0, 0.02, "the filter's heading after 3 s");
}

fn fixture(kw: Option<&[f32]>, track: bool) -> Fixture
{
	const STEPS: usize = 2000;
	let mut s1 = allin_episodes(track, STEPS);
	s1.ep_plant.days = kw.map_or(Vec::new(), |k| days(k, EPS));
	s1.validate(EPS).unwrap();
	Fixture::abi38(s1, all_weather(SEED), STEPS)
}

/// CPU == GPU bit for bit, every item on together with every weather channel, the plant draws and the position sensor; hold and tracking.
#[test]
fn ctrl219_cpu_and_gpu_fly_the_same_ordinary_day()
{
	let (c, _) = trained_on(&l2b_cfg(4, Spelling::Legacy));
	for track in [false, true]
	{
		let off = fixture(None, track);
		let on = fixture(Some(&everything()), track);
		let (cpu, row) = cpu_traces(&c, &on);
		assert_ne!(row, cpu_traces(&c, &off).1, "the day moved nothing");
		if let Some((gpu, gpu_row)) = gpu_traces(&c, &on)
		{
			assert_eq!(report(if track { "day, tracking" } else { "day, hold" }, &cpu, &gpu), 0);
			assert_eq!(row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), gpu_row.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
		}
	}
}

/// The same with the slower spin-down and the idle floor, and with each item alone (which names the culprit when the first fails).
#[test]
fn ctrl219_cpu_and_gpu_agree_item_by_item()
{
	let (c, _) = trained_on(&l2b_cfg(4, Spelling::Legacy));
	let e = everything();
	let pick = |names: &[&str]| -> Vec<f32> { DAY_FIELDS.iter().zip(&e).map(|(n, x)| if names.iter().any(|p| n.starts_with(p)) { *x } else { 0.0 }).collect() };
	for names in [&["battery", "v_reset"][..], &["att_"], &["vel_"], &["cog_", "drag_"], &["thrust", "gain", "torque", "lag", "wear"], &["none"]]
	{
		let f = fixture(Some(&pick(names)), false);
		let (cpu, _) = cpu_traces(&c, &f);
		if let Some((gpu, _)) = gpu_traces(&c, &f)
		{
			assert_eq!(report(names[0], &cpu, &gpu), 0);
		}
	}
	let mut f = fixture(Some(&e), false);
	f.s1.plant = f.s1.plant.with_actuator(f.lag, 0.3, 0.05).unwrap();
	f.s1.ep_motor_lag = Vec::new();
	let (cpu, _) = cpu_traces(&c, &f);
	if let Some((gpu, _)) = gpu_traces(&c, &f)
	{
		assert_eq!(report("spin-down + idle floor", &cpu, &gpu), 0);
	}
}

/// A trainer's episode of weather seed s flies the day a scorer draws for the same seed; the off config arms nothing.
#[test]
fn ctrl219_the_trainers_draw_the_scorers_day()
{
	let mut cfg = l2b_cfg(4, Spelling::Legacy);
	let arm = |cfg: &crate::dagger_train::RewardGatedConfigPacked| {
		let mut sim = crate::dagger_train::AirframeRs::from_cfg(cfg).sim();
		sim.reset(None, None);
		sim.set_translation_core(0.0393).unwrap();
		crate::dagger_train::arm_cfg_disturbance(&mut sim, cfg, disturbance_episode_seed(SEED, 3));
		sim
	};
	let id = [1.0f32, 0.0, 0.0, 0.0];
	assert_eq!(arm(&cfg).measured_attitude(id), id);
	cfg.ordinary_day = OrdinaryDay::from_kwarg(Some(&everything()), DT, cfg.af_k_thrust).unwrap();
	let (day, sim) = (days(&everything(), 4)[3], arm(&cfg));
	assert_eq!(sim.measured_attitude(id), day.measured_attitude(id));
	assert_eq!(sim.pos_obs()[3..], day.velocity);
	let (_, off) = trained_on(&l2b_cfg(4, Spelling::Legacy));
	assert_ne!(off, trained_on(&cfg).1, "the day reaches the trainer's memory");
}

/// The privileged teacher's plant is the one that flies: its hover command, and not the nominal one, neither climbs nor sinks.
#[test]
fn ctrl219_the_privileged_teacher_reads_the_days_motors()
{
	let climb = |day: DayPlant, cmd: f32| {
		let mut sim = sim_on(day);
		(0..1500).for_each(|_| sim.step([cmd; 4]));
		let v = sim.pos_truth()[5];
		(0..100).for_each(|_| sim.step([cmd; 4]));
		(sim.pos_truth()[5] - v) / (100.0 * DT)
	};
	let shared = fields(&[("thrust_shared", 0.05), ("gain_shared", 0.03), ("torque_shared", 0.20), ("lag_shared", 0.20)]);
	let nominal = (0.0393f32 * 9.81 / (4.0 * KT)).sqrt();
	for day in days(&shared, 6)
	{
		let truth = sim_on(day).true_plant();
		let (own, blind) = (climb(day, truth.hover_pwm() as f32), climb(day, nominal));
		assert!(own.abs() < 0.01 && blind.abs() > own.abs(), "climb rate change {own} against {blind} m/s2");
		assert!((truth.torque_scale[2] - (day.torque[0] / day.thrust[0]) as f64).abs() < 1e-6 && truth.torque_scale[..2] == [1.0, 1.0]);
		assert_eq!(truth.actuator.lag_up_s, sim_on(days(&fields(&[]), 1)[0]).true_plant().actuator.lag_up_s * day.lag[0]);
	}
	let each = days(&everything(), 1)[0];
	let factor = sim_on(each).true_plant().factor;
	assert!((0..4).all(|m| (factor[m] - (each.thrust[m] * each.gain[m] * each.gain[m]) as f64).abs() < 1e-6));
	let mut sim = sim_on(each);
	sim.reset(None, None);
	assert_eq!(sim.true_plant().factor, [1.0; 4], "a reset forgets the day");
}
