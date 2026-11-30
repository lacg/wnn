//! pos_sensor.rs (CTRL-100, ABI 75) — the measurement model on its own: kwarg validation,
//! exact delay / zero-order hold / drop semantics, noise statistics, the integrated
//! (dead-reckoning) drift, the per-episode scale and altitude offset, determinism, and the
//! AttitudeSim wiring (pos_obs is the truth without a sensor; one step of delay through the
//! sim). The CPU/GPU parity and the host plumbing live in ctrl100_pos_sensor_tests.rs.

use super::*;
use crate::controller::AttitudeSim;

const DT: f32 = 0.001;

/// [σ_pos, σ_vel, σ_alt, σ_vz, delay ms, rate_xy, rate_z, mode, scale, alt_offset, drop].
fn kw(v: [f32; POS_SENSOR_KW_LEN]) -> PosSensorSpec
{
	PosSensorSpec::from_kwarg(Some(&v), DT).unwrap().expect("an ON spec")
}

const OFF: [f32; POS_SENSOR_KW_LEN] = [0.0; POS_SENSOR_KW_LEN];

fn with(i: &[(usize, f32)]) -> [f32; POS_SENSOR_KW_LEN]
{
	let mut v = OFF;
	for &(k, x) in i
	{
		v[k] = x;
	}
	v
}

#[test]
fn kwarg_validation_and_quantization()
{
	assert_eq!(PosSensorSpec::from_kwarg(None, DT).unwrap(), None);
	assert_eq!(PosSensorSpec::from_kwarg(Some(&OFF), DT).unwrap(), None, "all-off spelled out is the truth");
	assert_eq!(PosSensorSpec::from_kwarg(Some(&with(&[(4, 0.4)])), DT).unwrap(), None, "0.4 ms rounds to 0 steps: off");
	assert!(PosSensorSpec::from_kwarg(Some(&OFF[..10]), DT).is_err(), "wrong length");
	assert!(PosSensorSpec::from_kwarg(Some(&with(&[(0, -0.1)])), DT).is_err(), "negative sigma");
	assert!(PosSensorSpec::from_kwarg(Some(&with(&[(0, f32::NAN)])), DT).is_err(), "NaN");
	assert!(PosSensorSpec::from_kwarg(Some(&with(&[(7, 2.0)])), DT).is_err(), "bad mode");
	assert!(PosSensorSpec::from_kwarg(Some(&with(&[(10, 1.0)])), DT).is_err(), "drop 1.0");
	assert!(PosSensorSpec::from_kwarg(Some(&with(&[(8, 1.0)])), DT).is_err(), "scale error 1.0");
	assert!(PosSensorSpec::from_kwarg(Some(&with(&[(4, 128.0)])), DT).is_err(), "delay beyond the ring");
	assert!(PosSensorSpec::from_kwarg(Some(&with(&[(5, 2000.0)])), DT).is_err(), "rate above the physics rate");
	let s = kw(with(&[(4, 11.0), (5, 100.0), (6, 40.0), (7, 1.0)]));
	assert_eq!((s.delay_steps, s.hold_xy, s.hold_z, s.mode), (11, 10, 25, PosErrMode::Integrated));
	assert!(!s.is_random(), "delay / hold / mode alone draw nothing");
	assert!(kw(with(&[(10, 0.07)])).is_random());
	assert!(scorer_spec(Some(&with(&[(4, 10.0)])), DT, false, true, "t").is_err(), "no translation");
	assert!(scorer_spec(Some(&with(&[(0, 0.001)])), DT, true, false, "t").is_err(), "random without weather");
	assert!(scorer_spec(Some(&with(&[(4, 10.0)])), DT, true, false, "t").unwrap().is_some(), "delay alone needs no weather");
	assert_eq!(scorer_spec(None, DT, false, false, "t").unwrap(), None);
}

/// A deterministic truth trajectory (every channel distinct and moving).
fn truth_at(t: u64) -> PosState
{
	let x = t as f32 * 1e-3;
	[x.sin(), 0.5 * x.cos(), -0.3 * x, 0.2 + x, -0.1 * x, 0.05 * (3.0 * x).sin()]
}

/// Drive a sensor through `n` steps the way AttitudeSim does (observe, then advance).
fn run(s: &mut PosSensor, n: u64) -> Vec<PosState>
{
	(0..n)
		.map(|t| {
			let o = s.observe(t, truth_at(t));
			assert_eq!(o, s.observe(t, truth_at(t)), "observe must be pure");
			s.advance(t, truth_at(t));
			o
		})
		.collect()
}

#[test]
fn delay_is_exact_and_clamps_to_the_first_state()
{
	for d in [1u64, 10, 127]
	{
		let mut s = PosSensor::new(kw(with(&[(4, d as f32)])), 7);
		for (t, o) in run(&mut s, 400).into_iter().enumerate()
		{
			assert_eq!(o, truth_at((t as u64).saturating_sub(d)), "delay {d}, step {t}");
		}
		// A new episode starts with an empty history.
		s.clear();
		assert_eq!(s.observe(0, truth_at(99)), truth_at(99));
	}
}

#[test]
fn zero_order_hold_refreshes_each_group_at_its_own_rate()
{
	let mut s = PosSensor::new(kw(with(&[(5, 100.0), (6, 40.0)])), 7);
	for (t, o) in run(&mut s, 300).into_iter().enumerate()
	{
		let (rx, rz) = ((t / 10 * 10) as u64, (t / 25 * 25) as u64);
		let (a, b) = (truth_at(rx), truth_at(rz));
		assert_eq!([o[0], o[1], o[3], o[4]], [a[0], a[1], a[3], a[4]], "xy step {t}");
		assert_eq!([o[2], o[5]], [b[2], b[5]], "z step {t}");
	}
}

fn stats(v: &[f64]) -> (f64, f64)
{
	let n = v.len() as f64;
	let m = v.iter().sum::<f64>() / n;
	(m, (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n).sqrt())
}

/// White noise: per-axis σ, zero mean, independent axes, independent episodes.
#[test]
fn white_noise_statistics()
{
	let sig = [0.004f32, 0.03, 0.02, 0.075];
	let spec = kw(with(&[(0, sig[0]), (1, sig[1]), (2, sig[2]), (3, sig[3])]));
	let mut err: Vec<Vec<f64>> = vec![Vec::new(); 6];
	for ep in 0..20u64
	{
		let mut s = PosSensor::new(spec, crate::controller::disturbance_episode_seed(0xC100, ep));
		for (t, o) in run(&mut s, 2000).into_iter().enumerate()
		{
			let tr = truth_at(t as u64);
			for a in 0..6
			{
				err[a].push((o[a] - tr[a]) as f64);
			}
		}
	}
	let want = [sig[0], sig[0], sig[2], sig[1], sig[1], sig[3]];
	for a in 0..6
	{
		let (m, sd) = stats(&err[a]);
		assert!((sd / want[a] as f64 - 1.0).abs() < 0.03, "axis {a}: sd {sd} vs {}", want[a]);
		assert!(m.abs() < 0.03 * want[a] as f64, "axis {a}: mean {m}");
	}
	for (a, b) in [(0, 1), (3, 4), (0, 3), (2, 5), (1, 2)]
	{
		let (ma, sa) = stats(&err[a]);
		let (mb, sb) = stats(&err[b]);
		let rho = err[a].iter().zip(&err[b]).map(|(x, y)| (x - ma) * (y - mb)).sum::<f64>() / (err[a].len() as f64 * sa * sb);
		assert!(rho.abs() < 0.02, "axes {a}/{b} correlated: rho {rho}");
	}
}

/// INTEGRATED: the position error IS the running sum of the velocity measurement's error
/// over the refresh period; its spread grows like sqrt(time) (a random walk).
#[test]
fn integrated_position_error_is_the_velocity_error_integral()
{
	let spec = kw(with(&[(1, 0.075), (5, 100.0), (7, 1.0)]));
	let h = 10usize;
	let mut at_1s = Vec::new();
	let mut at_4s = Vec::new();
	for ep in 0..200u64
	{
		let mut s = PosSensor::new(spec, crate::controller::disturbance_episode_seed(0xD71F, ep));
		let obs = run(&mut s, 4001);
		let mut drift = [0.0f32; 2];
		for (t, o) in obs.iter().enumerate()
		{
			let tr = truth_at((t / h * h) as u64);
			if t % h == 0
			{
				for a in 0..2
				{
					drift[a] = (o[3 + a] - tr[3 + a]).mul_add(h as f32 * DT, drift[a]);
				}
			}
			for a in 0..2
			{
				assert_eq!(o[a], tr[a] + drift[a], "ep {ep} step {t} axis {a}: x_m != x + drift");
			}
		}
		at_1s.push((obs[1000][0] - truth_at(1000)[0]) as f64);
		at_4s.push((obs[4000][0] - truth_at(4000)[0]) as f64);
	}
	// σ_x(t) = σ_v·Δ·sqrt(t/Δ) = σ_v·sqrt(Δ·t): 0.075·sqrt(0.01·1) = 7.5 mm at 1 s, 15 mm at 4 s.
	let (s1, s4) = (stats(&at_1s).1, stats(&at_4s).1);
	assert!((s1 / 0.0075 - 1.0).abs() < 0.15 && (s4 / 0.015 - 1.0).abs() < 0.15, "random walk sd {s1} @1 s, {s4} @4 s");
}

/// Per-episode velocity SCALE error and ALTITUDE offset: constant within an episode, inside
/// their ranges, covering them across episodes; the scale error drifts an integrated position.
#[test]
fn per_episode_scale_and_offset()
{
	let spec = kw(with(&[(7, 1.0), (8, 0.10), (9, 0.10)]));
	let (mut smin, mut smax, mut omin, mut omax) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
	for ep in 0..2000u64
	{
		let mut s = PosSensor::new(spec, crate::controller::disturbance_episode_seed(0x5CA1, ep));
		let obs = run(&mut s, 50);
		let k = obs[1][3] / truth_at(1)[3];
		let off = obs[1][2] - truth_at(1)[2];
		for t in 1..50
		{
			let tr = truth_at(t);
			assert!((obs[t as usize][3] / tr[3] - k).abs() < 1e-5, "scale not constant in episode {ep}");
			assert!((obs[t as usize][2] - tr[2] - off).abs() < 1e-6, "offset not constant in episode {ep}");
		}
		assert!(obs[49][0] != truth_at(49)[0], "a scale error must drift the integrated position");
		(smin, smax, omin, omax) = (smin.min(k), smax.max(k), omin.min(off), omax.max(off));
	}
	assert!(smin >= 0.9 - 1e-5 && smax <= 1.1 + 1e-5 && smin < 0.905 && smax > 1.095, "scale [{smin}, {smax}]");
	assert!(omin >= -0.1 - 1e-6 && omax <= 0.1 + 1e-6 && omin < -0.095 && omax > 0.095, "offset [{omin}, {omax}]");
}

/// Drops: a dropped refresh holds the last delivered value; the drop fraction is p; the
/// first refresh of an episode is always delivered.
#[test]
fn drops_hold_the_last_measurement()
{
	let p = 0.07f32;
	let spec = kw(with(&[(10, p)]));
	let (mut dropped, mut total) = (0usize, 0usize);
	for ep in 0..20u64
	{
		let mut s = PosSensor::new(spec, crate::controller::disturbance_episode_seed(0xD209, ep));
		let obs = run(&mut s, 2000);
		assert_eq!(obs[0], truth_at(0), "the first measurement must be delivered");
		for t in 1..2000usize
		{
			let tr = truth_at(t as u64);
			let xy_fresh = [obs[t][0], obs[t][1], obs[t][3], obs[t][4]] == [tr[0], tr[1], tr[3], tr[4]];
			if !xy_fresh
			{
				let prev = obs[t - 1];
				assert_eq!([obs[t][0], obs[t][1], obs[t][3], obs[t][4]], [prev[0], prev[1], prev[3], prev[4]], "a drop must hold (t {t}, truth {tr:?})");
				dropped += 1;
			}
			total += 1;
		}
	}
	let frac = dropped as f64 / total as f64;
	assert!((frac - p as f64).abs() < 0.01, "drop fraction {frac} vs {p}");
}

/// Same episode seed ⇒ same stream; another seed ⇒ another stream.
#[test]
fn deterministic_per_episode_seed()
{
	let spec = kw([0.001, 0.075, 0.02, 0.075, 10.0, 100.0, 40.0, 1.0, 0.05, 0.1, 0.07]);
	let a = run(&mut PosSensor::new(spec, 42), 500);
	assert_eq!(a, run(&mut PosSensor::new(spec, 42), 500));
	assert_ne!(a, run(&mut PosSensor::new(spec, 43), 500));
}

/// AttitudeSim: no sensor ⇒ pos_obs IS the truth; a 1-step-delay sensor reads the previous
/// step's truth through real physics; reset / set_disturbance restart its history.
#[test]
fn sim_wiring()
{
	let mut sim = AttitudeSim::new(DT, 0.046, 0.12, 0.006, [1.66e-5, 1.66e-5, 2.93e-5], 9.81);
	sim.reset(Some([0.995, 0.07, -0.05, 0.0]), None);
	sim.set_translation_core(0.039).unwrap();
	sim.set_horizontal_state(0.3, -0.2, 0.1, 0.05);
	let mut prev = sim.pos_truth();
	for _ in 0..50
	{
		assert_eq!(sim.pos_obs(), sim.pos_truth(), "no sensor: the truth");
		sim.step([0.6, 0.62, 0.6, 0.58]);
	}
	sim.arm_pos_sensor(Some(kw(with(&[(4, 1.0)]))), 9);
	sim.set_disturbance([0.0; 3], 0.0, 0.1, [1.0; 4], 0.0, 0.0, 0.0, 9, 0.0, 0, 0, 0.0);
	assert_eq!(sim.pos_obs(), sim.pos_truth(), "step 0 of the restarted history reads now");
	for t in 0..50
	{
		if t > 0
		{
			assert_eq!(sim.pos_obs(), prev, "step {t}: not the previous step's truth");
		}
		prev = sim.pos_truth();
		sim.step([0.6, 0.62, 0.6, 0.58]);
	}
	sim.arm_pos_sensor(None, 0);
	assert_eq!(sim.pos_obs(), sim.pos_truth());
}
