//! CTRL-151 (ABI 98): the HOLD tilt wobble (tilt_wobble.rs), both scorers.
//!
//!   (a) MEASUREMENT ONLY, CPU: rollout_one_sf's row is bit-identical with and without the wobble sink;
//!   (b) EXACT, CPU: each episode's wobble equals an independent recomputation from the same rollout's
//!       HOLD trace (track_trace.rs cols 4/5/7/8 position-velocity, 28/29 roll/pitch, 33 window) through
//!       PositionLoop::tilt_ref and the band;
//!   (c) MEASUREMENT ONLY, Metal: score_with_wobble's aggregate and episode rows are score_with_episodes'
//!       bit for bit (FC_TILT_WOBBLE only adds stores);
//!   (d) CPU vs Metal: the two scorers fly different f32 flights (fast-math, Metal transcendentals), so
//!       the per-controller mean wobble agrees to the flights' own parity (relative 1 %; measured 8e-6);
//!   (e) the wobble refuses a figure dispatch on both scorers.
//! Every check runs on the hold (no reference) AND on the zero table (a tracking-trained run's hold read).

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl147_metal_sf_tests::{fig8, gpu_ok};
use crate::ctrl86_flag_off_pins::LAG;
use crate::ref_table::{RefTable, ScorerRef};
use crate::ref_traj::RefTraj;
use crate::stage1::Stage1Cfg;
use crate::tilt_wobble::{band_rms, WobbleSink};
use crate::track_trace::{TrackTrace, TRACE_ROW};

const STEPS: usize = 1500;

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

fn dist(seed: u64) -> crate::controller::Disturbance
{
	crate::controller::Disturbance {
		tau_bias: [0.0; 3],
		gust_sigma: 0.0,
		gust_tau_c: 0.1,
		motor_asym: ASYM,
		gyro_sigma: 0.0107,
		gyro_bias_walk: 0.0,
		accel_sigma: 0.0,
		dropout_prob: 0.0,
		dropout_len_steps: 0,
		obs_delay_steps: 0,
		torque_scale_jitter: 0.2,
		seed,
	}
}

/// The hold read twice: no reference, and the zero table (TrackConfig.report without an eval figure).
fn holds() -> Vec<Stage1Cfg>
{
	let flat = RefTable::build(&RefTraj::Hold, STEPS, DT as f64, LEAD).flat();
	assert!(flat.iter().all(|v| *v == 0.0), "the hold table is the zero table");
	vec![episodes(None), episodes(Some(ScorerRef::from_kwargs(&flat, false, EPS, STEPS, LEAD, 400, 1.0).unwrap()))]
}

/// The hold-trained cascade control (no tracking rows), two weather seeds.
fn pool() -> Vec<(WnnController, u64)>
{
	let (t0, _) = crate::ctrl86_flag_off_pins::trained_on(&crate::ctrl86_flag_off_pins::l2b_cfg(4, crate::ctrl86_flag_off_pins::Spelling::Legacy));
	vec![(t0.clone(), 777), (t0, 779)]
}

/// One CPU rollout: (row, wobble per episode or empty, hold trace rows or empty).
fn cpu(c: &WnnController, s1: &Stage1Cfg, seed: u64, wob: bool, trace: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = wob.then(WobbleSink::default);
	let all: Vec<usize> = (0..EPS).collect();
	let mut tr = trace.then(|| TrackTrace::new(0, &all));
	let row = crate::cpu_score::rollout_one_sf(
		&mut cc, &q0, &w0, EPS, STEPS, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, seed,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None, None, tr.as_mut(), None, None, sink.as_mut(),
		None,
	);
	(row.to_vec(), sink.map(|s| s.into_values()).unwrap_or_default(), tr.map(|t| t.into_rows()).unwrap_or_default())
}

/// The wobble of every episode recomputed from the trace alone (rad; NaN for a diverged episode, whose
/// rows stop before `steps`). The window is read off col 2 (k = steps flown): k − 1 >= ceil(0.8·steps),
/// so it is the steady window on both trace kinds (col 33 is the metric window on a tracking trace).
fn from_trace(rows: &[f64]) -> Vec<f64>
{
	let pl = crate::position_loop::PositionLoop::from_plant(G as f64, 1.0, 1.0, 0.5236).unwrap();
	let tail_start = ((STEPS as f64) * 0.80).ceil() as usize;
	let mut out = Vec::new();
	for ep in 0..EPS
	{
		let (mut dr, mut dp, mut n) = (Vec::new(), Vec::new(), 0usize);
		for r in rows.chunks(TRACE_ROW).filter(|r| r[1] as usize == ep)
		{
			n += 1;
			if r[2] as usize - 1 >= tail_start
			{
				// CTRL-176: the exact map, on a target at rest at the origin
				let t = pl.tilt_ref_track([-r[4], -r[5]], [-r[7], -r[8]], [0.0; 2], 0.0);
				dr.push(r[28] - t.roll);
				dp.push(r[29] - t.pitch);
			}
		}
		out.push(if n < STEPS { f64::NAN } else { band_rms(&dr, &dp, DT as f64) });
	}
	out
}

#[test]
fn ctrl151_cpu_wobble_measurement_only_and_exact()
{
	let mut seen = 0usize;
	for ((c, seed), s1) in pool().into_iter().flat_map(|p| holds().into_iter().map(move |s| (p.clone(), s)))
	{
		let s1 = &s1;
		let (r0, w0, _) = cpu(&c, s1, seed, false, false);
		let (r1, w1, trc) = cpu(&c, s1, seed, true, true);
		assert!(w0.is_empty());
		assert_eq!(bits(&r0), bits(&r1), "seed {seed}: the wobble sink moved the CPU row");
		assert_eq!(w1.len(), EPS);
		let want = from_trace(&trc);
		for (ep, (g, w)) in w1.iter().zip(&want).enumerate()
		{
			assert_eq!(g.is_nan(), w.is_nan(), "seed {seed} ep {ep}: {g} vs {w}");
			if g.is_finite()
			{
				assert!(*g > 0.0, "seed {seed} ep {ep}: vacuous wobble");
				// CTRL-173 (ABI 114): the scorer accumulates each episode in f32 (the kernel's order, episode_acc.rs); this f64 replica differs at the f32-sum level (f32 euler samples).
				assert!((g - w).abs() <= 1e-5 * w.abs().max(1e-9), "seed {seed} ep {ep}: {g} vs trace {w}");
				seen += 1;
			}
		}
	}
	assert!(seen > 0, "vacuous: no episode reached the window");
}

fn gpu_wob(c: &[&WnnController], s1: &Stage1Cfg, seed: u64) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<[f64; 3]>), String>
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
	let (q0, w0) = ics();
	ev.score_with_wobble(c, &q0, &w0, EPS, STEPS, (DT, ARM, KT, INERTIA, G), KD, LAG, [0.0; 3], Some(dist(seed)), None, None, None, Some(s1))
}

fn gpu_plain(c: &[&WnnController], s1: &Stage1Cfg, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>)
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
	let (q0, w0) = ics();
	ev.score_with_episodes(c, &q0, &w0, EPS, STEPS, (DT, ARM, KT, INERTIA, G), KD, LAG, [0.0; 3], Some(dist(seed)), None, None, None, Some(s1)).expect("gpu score")
}

fn finite_mean(v: impl Iterator<Item = f64>) -> f64
{
	let f: Vec<f64> = v.filter(|x| x.is_finite()).collect();
	f.iter().sum::<f64>() / f.len().max(1) as f64
}

#[test]
fn ctrl151_metal_wobble_measurement_only_and_cpu_parity()
{
	if !gpu_ok()
	{
		return;
	}
	let mut worst = 0.0f64;
	for ((c, seed), s1) in pool().into_iter().flat_map(|p| holds().into_iter().map(move |s| (p.clone(), s)))
	{
		let s1 = &s1;
		// Two genomes in one dispatch: the region indexing and the genome-major order.
		let refs = [&c, &c];
		let (r0, e0) = gpu_plain(&refs, s1, seed);
		let (r1, e1, wob) = gpu_wob(&refs, s1, seed).expect("gpu wobble");
		for (a, b) in r0.iter().zip(&r1)
		{
			assert_eq!(bits(a), bits(b), "FC_TILT_WOBBLE moved an aggregate row");
		}
		for (a, b) in e0.iter().zip(&e1)
		{
			assert_eq!(bits(a), bits(b), "FC_TILT_WOBBLE moved an episode row");
		}
		assert_eq!(wob.len(), 2 * EPS);
		for (row, w) in e1.iter().zip(&wob)
		{
			assert_eq!((row[0], row[1]), (w[0], w[1]), "the wobble rows are not in the episode rows' order");
			assert_eq!(row[3] != 0.0, w[2].is_nan(), "diverged <=> NaN: {row:?} {w:?}");
		}
		// The two genomes are the same controller: identical wobble.
		let (g0, g1): (Vec<&[f64; 3]>, Vec<&[f64; 3]>) = wob.iter().partition(|w| w[0] == 0.0);
		for (a, b) in g0.iter().zip(&g1)
		{
			assert_eq!(a[2].to_bits(), b[2].to_bits());
		}
		let (_, wc, _) = cpu(&c, s1, seed, true, false);
		// CTRL-173 (ABI 114): every episode's wobble bit-identical (det euler, f32 hold reference).
		let canon = |v: f64| if v.is_nan() { f64::NAN.to_bits() } else { v.to_bits() };
		assert_eq!(wc.iter().map(|v| canon(*v)).collect::<Vec<_>>(), g0.iter().map(|w| canon(w[2])).collect::<Vec<_>>(), "seed {seed}: per-episode wobble");
		let (mc, mg) = (finite_mean(wc.iter().copied()), finite_mean(g0.iter().map(|w| w[2])));
		let rel = (mc - mg).abs() / mc.abs().max(1e-9);
		worst = worst.max(rel);
		assert!(mc > 0.0 && rel <= 0.01, "seed {seed}: mean wobble cpu {mc:.6} gpu {mg:.6} (rel {rel:.4})");
	}
	eprintln!("[ctrl151-wobble-parity] worst relative |Δ mean wobble| {worst:.2e}");
}

#[test]
fn ctrl151_wobble_refuses_a_figure()
{
	assert!(crate::tilt_wobble::require_hold(None, "x").is_ok());
	for s1 in holds()
	{
		assert!(crate::tilt_wobble::require_hold(s1.track.as_ref(), "x").is_ok());
	}
	assert!(crate::tilt_wobble::require_hold(fig8(1.0).track.as_ref(), "x").is_err());
	if !gpu_ok()
	{
		return;
	}
	let (c, seed) = pool().remove(0);
	let err = gpu_wob(&[&c], &fig8(1.0), seed).err().expect("a tracking dispatch must be refused");
	assert!(err.contains("HOLD"), "{err}");
}
