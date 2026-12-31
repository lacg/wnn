//! CTRL-207: the varied training drones. The uneven mass range (train_mass_range.rs) moves the mass and nothing else; off it is the symmetric
//! draw bit for bit; mass, lag and command delay stay inside their ranges, spread evenly, and the two flights of an antithetic pair share them.

use crate::bank_perturb::BankPerturb;
use crate::controller::AttitudeSim;
use crate::ctrl147_tests::{rw_cfg, rw_student};
use crate::dagger_train::{sim_default, RewardGatedConfigPacked};
use crate::episode_regime::{draw_training_episode, jitter_sym};
use crate::heading_term::HeadingTerm;
use crate::reward_writes::{teacher_free_regime, StudentFlight};
use crate::train_mass_range::{draw_mass, TrainMassRange};
use ram_core::neuron_memory::BINARY;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const MASS: (f32, f32) = (0.5, 1.6);
const LAG: (f32, f32) = (0.20, 0.80);
const DELAY_MS: (f32, f32) = (0.0, 24.0);

fn parent() -> RewardGatedConfigPacked
{
	let mut c = rw_cfg();
	c.mass_jitter = 0.38;
	c.anchor_nominal_mass = true; // as the R3 recipe: the thrust anchor never carries the drawn mass
	c
}

fn varied() -> RewardGatedConfigPacked
{
	let mut c = parent();
	c.train_mass_range = Some(TrainMassRange::new(MASS.0, MASS.1).unwrap());
	c.train_motor_lag_range = Some(LAG);
	c.train_latency_ms = Some(DELAY_MS);
	c.train_lag_delay_trade = true;
	c.validate_lag_range().unwrap();
	c.validate_plant_jitter().unwrap();
	c
}

fn drawn(cfg: &RewardGatedConfigPacked, seed: u64) -> (AttitudeSim, f32, u64)
{
	let mut rng = SmallRng::seed_from_u64(seed);
	let mut sim = sim_default(cfg);
	sim.reset(None, None);
	let coll = draw_training_episode(&mut sim, cfg, &mut rng);
	(sim, coll, rng.gen())
}

#[test]
fn ctrl207_refusals()
{
	for (lo, hi) in [(0.0, 1.6), (-0.5, 1.6), (1.6, 0.5), (1.0, 1.0), (f32::NAN, 1.6), (0.5, f32::INFINITY)]
	{
		assert!(TrainMassRange::new(lo, hi).unwrap_err().contains("train_mass_range"), "{lo} {hi}");
	}
}

#[test]
fn ctrl207_off_is_the_symmetric_draw_bit_for_bit()
{
	let cfg = parent();
	for seed in 0..200u64
	{
		let (mut a, mut b) = (SmallRng::seed_from_u64(seed), SmallRng::seed_from_u64(seed));
		let old = cfg.af_mass * (1.0 + jitter_sym(&mut b, cfg.mass_jitter));
		assert_eq!(draw_mass(&cfg, &mut a).to_bits(), old.to_bits());
		assert_eq!(a.gen::<u64>(), b.gen::<u64>());
	}
}

/// Against the parent's episode of the same seed only the drone moves: the same starts, thrust offset, reference and weather, the same rng after it.
#[test]
fn ctrl207_only_the_drone_of_an_episode_moves()
{
	let (p, v) = (parent(), varied());
	for seed in 0..100u64
	{
		let ((s0, c0, n0), (s1, c1, n1)) = (drawn(&p, seed), drawn(&v, seed));
		assert_eq!((c0.to_bits(), n0), (c1.to_bits(), n1), "seed {seed}");
		assert_eq!(s0.pos_truth().map(f32::to_bits), s1.pos_truth().map(f32::to_bits));
		let row = |s: &AttitudeSim| s.reference().map(|(t, _)| t.row(700).map(f32::to_bits));
		assert_eq!(row(&s0), row(&s1));
		assert_ne!(s0.episode_plant_row()[0].to_bits(), s1.episode_plant_row()[0].to_bits(), "seed {seed}: the mass");
	}
}

#[test]
fn ctrl207_the_draws_fill_their_ranges_evenly()
{
	let mut v = varied();
	v.train_lag_delay_trade = false;
	let (n, mut mass, mut lag, mut delay) = (4000usize, Vec::new(), Vec::new(), Vec::new());
	for seed in 0..n as u64
	{
		let row = drawn(&v, seed).0.episode_plant_row();
		mass.push(row[0] / v.af_mass as f64);
		lag.push(row[4]);
		delay.push(row[11]);
	}
	let check = |x: &[f64], lo: f64, hi: f64, what: &str| {
		assert!(x.iter().all(|v| (lo - 1e-6..=hi + 1e-6).contains(v)), "{what} leaves {lo} to {hi}");
		for q in 0..4
		{
			let (a, b) = (lo + (hi - lo) * q as f64 / 4.0, lo + (hi - lo) * (q + 1) as f64 / 4.0);
			let share = x.iter().filter(|v| (a..b).contains(*v)).count() as f64 / n as f64;
			assert!((share - 0.25).abs() < 0.03, "{what} {a} to {b}: {share}");
		}
	};
	check(&mass, 0.5, 1.6, "mass");
	check(&lag, 0.20, 0.80, "lag");
	assert!(delay.iter().all(|d| d.fract() == 0.0), "whole physics steps");
	assert!((0..=24).all(|k| (delay.iter().filter(|d| **d == k as f64).count() as f64 / n as f64 - 0.04).abs() < 0.015));
}

/// Under the trade every pair lies under the line, evenly; the mass keeps its value and a pair already under the line is not touched.
#[test]
fn ctrl207_slow_motors_come_with_short_delays()
{
	let v = varied();
	let mut free = varied();
	free.train_lag_delay_trade = false;
	let (n, mut slow, mut late, mut moved) = (4000usize, 0usize, 0usize, 0usize);
	for seed in 0..n as u64
	{
		let (a, b) = (drawn(&v, seed).0.episode_plant_row(), drawn(&free, seed).0.episode_plant_row());
		let (x, y) = ((a[4] - 0.20) / 0.60, a[11] / 24.0);
		assert!((-1e-6..=1.0 + 1e-6).contains(&x) && (0.0..=1.0).contains(&y) && x + y <= 1.0 + 1e-6, "seed {seed}: {x} {y}");
		assert_eq!(a[0], b[0]);
		if (a[4], a[11]) != (b[4], b[11])
		{
			assert!((b[4] - 0.20) / 0.60 + b[11] / 24.0 > 1.0 - 1e-6, "seed {seed}: moved from under the line");
			moved += 1;
		}
		slow += (x > 0.5) as usize;
		late += (y > 0.5) as usize;
	}
	let share = |k: usize| k as f64 / n as f64;
	assert!((share(moved) - 0.5).abs() < 0.04 && (share(slow) - 0.25).abs() < 0.03 && (share(late) - 0.25).abs() < 0.04, "{} {} {}", share(moved), share(slow), share(late));
	let mut none = parent();
	assert!(crate::lag_delay_trade::validate(none.lag_range(), &none.plant_jitter()).is_err());
	none.train_motor_lag_range = Some(LAG);
	assert!(crate::lag_delay_trade::validate(none.lag_range(), &none.plant_jitter()).is_err());
}

/// The two flights of a pair (opposite coins) fly one drone.
#[test]
fn ctrl207_the_twins_share_the_drone()
{
	let c = rw_student(BINARY, 0x2070);
	let free = teacher_free_regime(&c, &varied(), 600).unwrap();
	let flight = StudentFlight { cfg: &free, tilt_rad: 0.1, steps: 600, stop_at_loss: true, heading: HeadingTerm::OFF, rate: None, near: None, lean: None };
	let mut plants = Vec::new();
	for ep in 0..20u64
	{
		let start = |sign: i8| {
			let mut cc = c.clone();
			cc.set_bank_perturb(Some(BankPerturb::Coin { delta: 0.25, seed: 5, sign })).unwrap();
			let st = flight.start(&mut cc, ep);
			(st.sim.episode_plant_row().map(f64::to_bits), st.sim.actuator())
		};
		let (plus, minus) = (start(1), start(-1));
		assert!(plus.0 == minus.0 && plus.1 == minus.1, "episode {ep}");
		plants.push(plus.0);
	}
	assert!(plants.windows(2).any(|w| w[0] != w[1]), "vacuous: every episode flies one drone");
}
