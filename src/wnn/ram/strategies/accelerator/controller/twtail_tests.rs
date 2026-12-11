//! ABI 89 (story "T/W-tail training", Luiz 10/12/2026): the T/W-tail training mix (tw_tail.rs).
//!
//!   * MIX OFF = the ABI-88 draw bit for bit: draw_training_episode == draw_translation_episode +
//!     apply_cfg_disturbance (mass, wear, starts, collective, the loop rng's next draw). The
//!     trainer / calibration / recorder flag-off pins (abi38_pins, ctrl17_pins, ctrl86 / 87 / 103 /
//!     117 pins) are the end-to-end half: they hold on this build with the field at None.
//!   * MIX ON consumes exactly ONE extra loop-rng u64 (the tail seed), so every other draw of the
//!     episode keeps its slot; a non-tail episode flies the ordinary plant.
//!   * the training T/W histogram shifts as specified (≈ p_side + (1 − p_lo − p_hi)·base share);
//!     tail plants stay inside the prior's support; the trainer digest moves (the mix reaches it).
//!   * refusals: bad shares / cuts, an unreachable tail, no translation / weather.

use crate::abi38_pins::stage2;
use crate::abi38_tests::l4c_cfg;
use crate::controller::AttitudeSim;
use crate::ctrl86_flag_off_pins::{l2b_cfg, trained_on, Spelling, LAG};
use crate::dagger_train::{apply_cfg_disturbance, sim_default, RewardGatedConfigPacked};
use crate::episode_regime::{draw_training_episode, draw_translation_episode};
use crate::tw_tail::{TailSide, TwTailMix};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

/// The suggested arm: no extra low tail, 30 % of episodes from T/W > 2.5.
const HIGH_ONLY: (f32, f32, f32, f32) = (0.0, 1.7, 0.3, 2.5);
const BOTH: (f32, f32, f32, f32) = (0.15, 1.7, 0.15, 2.5);
const N_HIST: usize = 20_000;
const EDGES: [f32; 8] = [0.0, 1.6, 1.7, 1.9, 2.2, 2.5, 2.8, f32::INFINITY];

/// The base TRPL2H5OTB10 training prior: cf21 brushless, mass ±15 %, L4C wear ±20 %.
fn base_cfg(mix: Option<(f32, f32, f32, f32)>) -> RewardGatedConfigPacked
{
	let mut c = l4c_cfg(LAG, 4);
	c.train_tw_tail = TwTailMix::from_kwarg(mix).expect("fixture mix");
	c.validate_tw_tail().expect("the base prior reaches the fixture tails");
	c
}

/// One episode's (collective, mass, wear, starts) after `draw` on a fresh reset.
fn flown(sim: &mut AttitudeSim, draw: impl FnOnce(&mut AttitudeSim) -> f32) -> (f32, f64, [f64; 4], [f32; 6])
{
	sim.reset(None, None);
	let coll = draw(sim);
	let p = sim.true_plant();
	(coll, p.mass, p.factor, sim.pos_truth())
}

fn tw(plant: (f32, f64, [f64; 4], [f32; 6]), cfg: &RewardGatedConfigPacked) -> f32
{
	let w = plant.2.iter().copied().fold(f64::INFINITY, f64::min);
	(4.0 * cfg.af_k_thrust as f64 * w / (plant.1 * cfg.af_gravity as f64)) as f32
}

#[test]
fn mix_off_is_the_abi88_draw_bit_for_bit()
{
	let cfg = base_cfg(None);
	let (mut sa, mut sb) = (sim_default(&cfg), sim_default(&cfg));
	let (mut ra, mut rb) = (SmallRng::seed_from_u64(89), SmallRng::seed_from_u64(89));
	for ep in 0..500
	{
		let a = flown(&mut sa, |s| draw_training_episode(s, &cfg, &mut ra));
		let b = flown(&mut sb, |s| {
			let c = draw_translation_episode(s, &cfg, &mut rb);
			apply_cfg_disturbance(s, &cfg, &mut rb);
			c
		});
		assert_eq!(format!("{a:?}"), format!("{b:?}"), "episode {ep}: the mix-off draw moved");
	}
	assert_eq!(ra.gen::<u64>(), rb.gen::<u64>(), "the mix-off draw consumed a different number of draws");
}

#[test]
fn mix_on_takes_one_extra_draw_and_keeps_every_other_slot()
{
	let (on, off) = (base_cfg(Some(HIGH_ONLY)), base_cfg(None));
	let (mut sa, mut sb) = (sim_default(&on), sim_default(&off));
	let (mut ra, mut rb) = (SmallRng::seed_from_u64(7), SmallRng::seed_from_u64(7));
	let mut tails = 0;
	for ep in 0..400
	{
		let tail = on.train_tw_tail.unwrap().draw(&on.tw_plant_prior(), ra.clone().gen::<u64>());
		let a = flown(&mut sa, |s| draw_training_episode(s, &on, &mut ra));
		let _ = rb.gen::<u64>(); // the tail seed slot
		let b = flown(&mut sb, |s| draw_training_episode(s, &off, &mut rb));
		assert_eq!(a.3, b.3, "episode {ep}: the starts moved");
		match tail
		{
			None => assert_eq!(format!("{a:?}"), format!("{b:?}"), "episode {ep}: a non-tail episode moved"),
			Some(t) =>
			{
				tails += 1;
				assert_eq!((a.1 as f32, a.2.map(|v| v as f32)), (t.mass, t.wear), "episode {ep}: not the tail plant");
				assert!(tw(a, &on) > 2.5, "episode {ep}: a high-tail episode at T/W {}", tw(a, &on));
			}
		}
	}
	assert_eq!(ra.gen::<u64>(), rb.gen::<u64>(), "the mix took more than one extra draw per episode");
	assert!((90..150).contains(&tails), "{tails} tail episodes of 400 at p_hi 0.3");
}

/// The training T/W histogram over `N_HIST` episodes (shares per EDGES bin).
fn histogram(cfg: &RewardGatedConfigPacked) -> Vec<f64>
{
	let mut sim = sim_default(cfg);
	let mut rng = SmallRng::seed_from_u64(0x7717);
	let mut h = vec![0usize; EDGES.len() - 1];
	for _ in 0..N_HIST
	{
		let t = tw(flown(&mut sim, |s| draw_training_episode(s, cfg, &mut rng)), cfg);
		h[EDGES.windows(2).position(|e| t >= e[0] && t < e[1]).unwrap()] += 1;
	}
	h.iter().map(|&c| c as f64 / N_HIST as f64).collect()
}

fn share(h: &[f64], from: usize, to: usize) -> f64
{
	h[from..to].iter().sum()
}

fn print_hist(tag: &str, h: &[f64])
{
	let bins: Vec<String> = EDGES.windows(2).zip(h).map(|(e, v)| format!("[{},{}) {:.4}", e[0], e[1], v)).collect();
	println!("[twtail hist] {tag}: {}", bins.join(" | "));
}

#[test]
fn mix_on_shifts_the_training_tw_histogram()
{
	let off = histogram(&base_cfg(None));
	let hi = histogram(&base_cfg(Some(HIGH_ONLY)));
	let both = histogram(&base_cfg(Some(BOTH)));
	print_hist("off", &off);
	print_hist("0:1.7:0.3:2.5", &hi);
	print_hist("0.15:1.7:0.15:2.5", &both);
	// high tail T/W >= 2.5 = bins 5.., low tail T/W < 1.7 = bins ..2
	let (off_hi, off_lo) = (share(&off, 5, 7), share(&off, 0, 2));
	assert!(off_hi < 0.01, "the base prior's high tail is {off_hi} (expected rare)");
	let near = |got: f64, want: f64, what: &str| assert!((got - want).abs() < 0.015, "{what}: {got:.4} vs {want:.4}");
	near(share(&hi, 5, 7), 0.3 + 0.7 * off_hi, "high-only: high tail");
	near(share(&hi, 0, 2), 0.7 * off_lo, "high-only: low tail");
	near(share(&both, 5, 7), 0.15 + 0.7 * off_hi, "both: high tail");
	near(share(&both, 0, 2), 0.15 + 0.7 * off_lo, "both: low tail");
}

#[test]
fn tail_plants_stay_in_the_prior_support()
{
	let cfg = base_cfg(Some(BOTH));
	let (prior, mix) = (cfg.tw_plant_prior(), cfg.train_tw_tail.unwrap());
	let (m0, j, mag) = (cfg.af_mass, cfg.mass_jitter, cfg.dist_motor_asym_mag);
	for seed in 0..5_000u64
	{
		let (Some(side), Some(p)) = (mix.side(seed), mix.draw(&prior, seed)) else { continue };
		assert!(p.mass >= m0 * (1.0 - j) && p.mass <= m0 * (1.0 + j), "seed {seed}: mass {}", p.mass);
		assert!(p.wear.iter().all(|&w| (1.0 - mag..=1.0 + mag).contains(&w)), "seed {seed}: wear {:?}", p.wear);
		assert!(mix.accepts(side, prior.tw(&p)), "seed {seed}: {side:?} plant at T/W {}", prior.tw(&p));
	}
	let (lo, hi) = prior.tw_bounds();
	assert!((lo - 1.4435).abs() < 1e-3 && (hi - 2.9295).abs() < 1e-3, "base prior T/W support [{lo}, {hi}]");
	assert!(mix.acceptance(&prior, TailSide::High) > 1e-3, "high tail acceptance");
}

#[test]
fn the_mix_reaches_the_trainer()
{
	let with = |mix| {
		let mut c = l2b_cfg(4, Spelling::Legacy);
		c.train_tw_tail = TwTailMix::from_kwarg(mix).unwrap();
		c.validate_tw_tail().expect("l2b reaches the fixture tail");
		c
	};
	let (_, d_off) = trained_on(&with(None));
	let (_, d_on) = trained_on(&with(Some(HIGH_ONLY)));
	assert_ne!(d_off, d_on, "the T/W-tail mix did not reach the DAgger trainer");
}

#[test]
fn recorder_collective_at_its_own_mass_is_collective_pwm()
{
	let s1 = stage2();
	for ep in 0..s1.mass.len()
	{
		let (a, b) = (s1.collective_pwm(ep, 9.81, 0.2), s1.collective_pwm_at(ep, s1.mass[ep], 9.81, 0.2));
		assert_eq!(a.to_bits(), b.to_bits(), "episode {ep}");
	}
}

#[test]
fn refusals()
{
	for bad in [(-0.1, 1.7, 0.3, 2.5), (0.6, 1.7, 0.6, 2.5), (0.0, 2.6, 0.3, 2.5), (0.0, 1.7, 0.0, 2.5), (0.0, 0.0, 0.3, 2.5)]
	{
		assert!(TwTailMix::from_kwarg(Some(bad)).is_err(), "{bad:?} must be refused");
	}
	let mut c = l4c_cfg(LAG, 4);
	c.train_tw_tail = TwTailMix::from_kwarg(Some((0.0, 1.7, 0.3, 2.95))).unwrap();
	let e = c.validate_tw_tail().unwrap_err();
	assert!(e.contains("High tail"), "an unreachable high tail must be refused: {e}");
	c.train_tw_tail = TwTailMix::from_kwarg(Some(HIGH_ONLY)).unwrap();
	c.translation = false;
	assert!(c.validate_tw_tail().is_err(), "no translation must be refused");
	c.translation = true;
	c.dist_enabled = false;
	assert!(c.validate_tw_tail().is_err(), "no weather must be refused");
}
