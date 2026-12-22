//! CTRL-117 (ABI 85) flag-off pins: `--track-att-ref led` (the default) is the ABI-84 behaviour
//! bit for bit on every host the attitude-error reference touches.
//!
//! The family: the l2b cascade trainer on the figure-8 TRACKING mix with the G5 tilt reference
//! on (the gate, the checkpoint and the L4 priority read it), and the trained tracking student on
//! the CPU and Metal scorers flying a shared fast figure (T = 3.5 s, where the 0.15 s lead moves
//! the reference most) — rows (reward, err, steady, stable, pos, ...) + the 7-float tracking sink.
//!
//! This file's capture part uses ONLY ABI-84 APIs on purpose: it was compiled verbatim against
//! 12588860 (ABI 84) to capture `ABI84_PINS` (`ctrl117_print_flag_off_digests`).

use crate::abi38_pins::{cells_and_stats_digest, ics, Fnv, DT, EPS};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, shared, track_cfg, track_student, SPEC_MIX};
use crate::ctrl86_flag_off_pins::{gpu_rows_lag, rows_digest, LAG};
use crate::dagger_train::{dagger_train_inplace_with, RewardGatedConfigPacked};
use crate::ref_traj::{Fig8, RefTraj};
use crate::stage1::Stage1Cfg;

/// Scorer episode length (physical steps) and the fast figure's period / ramp (s).
pub(crate) const SCORE_STEPS: usize = 1500;
pub(crate) const FAST_T: f64 = 3.5;
pub(crate) const FAST_RAMP: f64 = 0.2;

/// The tracking trainer (short: 2 rounds × 3 episodes × 300 steps, 2 eval episodes), G5 tilt on.
pub(crate) fn pin_cfg() -> RewardGatedConfigPacked
{
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.att_err_tilt_ref = true;
	cfg.num_rounds = 2;
	cfg.episodes_per_round = 3;
	cfg.steps_per_episode = 300;
	cfg.eval_episodes = 2;
	cfg.validate_abi32().expect("G5 tilt needs the horizontal channel: the tracking host has it");
	cfg
}

/// The scorers' episode set: the stage-2 real-life episodes (G5 tilt) on the shared fast figure.
pub(crate) fn pin_episodes() -> Stage1Cfg
{
	let s1 = episodes(Some(shared(RefTraj::Fig8(Fig8::test(FAST_T, FAST_RAMP).unwrap()), SCORE_STEPS)));
	assert!(s1.att_ref.is_tilt(), "the pin fixture must score against the G5 tilt reference");
	s1
}

/// The whole trainer on `cfg` from the tracking student: (trained student, cells + stats digest).
pub(crate) fn pin_train(cfg: &RewardGatedConfigPacked) -> (WnnController, u64)
{
	let mut s = track_student(0x1170, true);
	let st = dagger_train_inplace_with(&mut s, cfg, [0.0; 3], 117, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "ctrl117 trainer wrote nothing");
	let d = cells_and_stats_digest(&s, Some(&st));
	(s, d)
}

/// The CPU rows (every ROW_METRICS value) + the per-episode tracking sink, one digest.
pub(crate) fn cpu_digest(c: &WnnController, s1: &Stage1Cfg) -> u64
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = Vec::new();
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, SCORE_STEPS, DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::KD,
		crate::abi38_pins::INERTIA, crate::abi38_pins::G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, crate::abi38_pins::ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None, Some(&mut sink), None, None,
	);
	let mut h = Fnv::new();
	h.f64s(&row);
	// ABI 94 appended Σe3 as the sink's 8th float: the pin hashes the ABI-84 7 floats of every episode
	// (byte-identical to hashing the 7-float sink whole — Fnv::f64s carries no length).
	for e in sink.chunks(crate::ref_table::TRACK_SINK)
	{
		h.f64s(&e[..7]);
	}
	h.0
}

/// [trainer, CPU scorer rows + sink, Metal scorer rows (0 = no GPU)] on `cfg` / `s1`.
pub(crate) fn digests_on(cfg: &RewardGatedConfigPacked, s1: &Stage1Cfg) -> [u64; 3]
{
	let (trained, d_train) = pin_train(cfg);
	let gpu = gpu_rows_lag(&trained, s1, SCORE_STEPS, LAG).map_or(0, |g| rows_digest(&g));
	[d_train, cpu_digest(&trained, s1), gpu]
}

/// Prints the flag-off digests in the ABI84_PINS layout (the capture used on ABI 84).
#[test]
#[ignore = "capture helper: prints the flag-off digests of the build under test"]
fn ctrl117_print_flag_off_digests()
{
	let d = digests_on(&pin_cfg(), &pin_episodes());
	println!("pub(crate) const ABI84_PINS: [u64; 3] = [{:#018x}, {:#018x}, {:#018x}];", d[0], d[1], d[2]);
}

// ===== ABI 85 (everything below uses the CTRL-117 API) =====================================

use crate::att_err_ref::AttErrRef;
use crate::position_loop::PositionLoop;
use crate::ref_table::RefTable;
use crate::track_att_ref::TrackAttRef;

/// Captured on ABI 84 (12588860) with the capture part of this file verbatim, in the
/// `digests_on` layout: [trainer, CPU scorer rows + sink, Metal scorer rows].
// RE-PINNED 21/12/2026 CTRL-173 (ABI 114), pending Luiz's lineage ruling: the strict-FP rollout, the
// shared det transcendentals (ram_core::det_math) and the f32 firmware PID move every CPU trajectory
// at the ulp level (docs/ctrl173_gpu_strict_fp.md). Pre-ABI-111 value(s): 0x8c5f8ff3c3e24a77, 0x9aa9d0229a048b00, 0x0f541e4b03dd5eee
pub(crate) const ABI84_PINS: [u64; 3] = [0x47075828ae7f6382 /* ABI 116: 0xa4c972b5a271c509 */, 0xe83d311fefe893f4 /* ABI 116: 0x7c92ef042ce2985a */ /* ABI 114: 0xbb2feef083668ecc */ /* main ABI 113: 0x1e4de10a1a9abc91 */, 0xd8ef9ba3780c89a5 /* ABI 116: 0xbb4d198a3e752f46 */];

/// `s1` with the G5 tracking reference's feed-forward row set to `m`, re-validated.
pub(crate) fn with_att(mut s1: Stage1Cfg, m: TrackAttRef) -> Stage1Cfg
{
	s1.att_ref = s1.att_ref.with_track(m).expect("the fixture scores against the tilt reference");
	s1.validate(EPS).expect("ctrl117 scorer fixture");
	s1
}

/// FLAG OFF: the default (and an explicit `led`) is the ABI-84 trainer and scorers bit for bit.
#[test]
fn ctrl117_led_is_abi84_bit_for_bit()
{
	let cfg = pin_cfg();
	assert_eq!(cfg.track_att_ref, TrackAttRef::Led, "the trainer default must be led");
	for s1 in [pin_episodes(), with_att(pin_episodes(), TrackAttRef::Led)]
	{
		let d = digests_on(&cfg, &s1);
		assert_eq!([d[0], d[1]], [ABI84_PINS[0], ABI84_PINS[1]], "led moved the trainer / CPU scorer vs ABI 84");
		if d[2] != 0
		{
			assert_eq!(d[2], ABI84_PINS[2], "led moved the Metal scorer vs ABI 84");
		}
	}
}

/// FLAG ON: `now` moves the trainer (gate / checkpoint read the G5 error) and the scorers' err
/// rows — and NOTHING the controller sees: the tracking sink (positions) of a fixed student is
/// bit-identical, and so is the CPU row's position mean.
#[test]
fn ctrl117_now_moves_the_metric_not_the_flight()
{
	let mut cfg = pin_cfg();
	cfg.track_att_ref = TrackAttRef::Now;
	cfg.validate_track().expect("now with track + the tilt reference");
	let (_, d_now) = pin_train(&cfg);
	assert_ne!(d_now, ABI84_PINS[0], "now must reach the trainer's gate / checkpoint");
	let (student, _) = pin_train(&pin_cfg());
	let rows = |m| {
		let (q0, w0) = ics();
		let mut cc = student.clone();
		let levels = cc.levels_per_motor();
		let mut sink = Vec::new();
		let s1 = with_att(pin_episodes(), m);
		let row = crate::cpu_score::rollout_one_core(
			&mut cc, &q0, &w0, EPS, SCORE_STEPS, DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::KD,
			crate::abi38_pins::INERTIA, crate::abi38_pins::G, LAG, [0.0; 3],
			true, [0.0; 3], 0.0, 0.1, crate::abi38_pins::ASYM, 0.0107, 0.0, 0.0, 777,
			0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(&s1), None, None, Some(&mut sink), None, None,
		);
		(row, sink)
	};
	let ((led, led_sink), (now, now_sink)) = (rows(TrackAttRef::Led), rows(TrackAttRef::Now));
	assert!((led[1] - now[1]).abs() > 1e-4, "now must move the err row: led {} now {}", led[1], now[1]);
	assert_eq!(led[13].to_bits(), now[13].to_bits(), "the position mean moved: the reference leaked into the flight");
	assert_eq!(led_sink.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), now_sink.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
	eprintln!("[ctrl117] T={FAST_T} err led {:.3}° now {:.3}° (same flight: pos {:.4} m)", led[1].to_degrees(), now[1].to_degrees(), led[13]);
}

/// Refusals: `now` needs the tilt reference (LEVEL has no tracking law) and a reference (hold
/// has no feed-forward), at the scorers (Stage1Cfg) and the trainer.
#[test]
fn ctrl117_now_refusals()
{
	assert!(AttErrRef::LEVEL.with_track(TrackAttRef::Now).is_err());
	assert!(AttErrRef::LEVEL.with_track(TrackAttRef::Led).is_ok());
	let mut hold = episodes(None);
	hold.att_ref = hold.att_ref.with_track(TrackAttRef::Now).unwrap();
	assert!(hold.validate(EPS).is_err_and(|e| e.contains("track_att_ref=now")), "now on the hold task must be refused");
	let mut cfg = pin_cfg();
	cfg.track_att_ref = TrackAttRef::Now;
	cfg.att_err_tilt_ref = false;
	assert!(cfg.validate_track().is_err(), "the trainer's now needs att_err_tilt_ref");
	cfg.att_err_tilt_ref = true;
	cfg.track = None;
	assert!(cfg.validate_track().is_err(), "the trainer's now needs track");
}

/// The geodesic angle (deg) between two unit quaternions (w, x, y, z) — AttitudeSim's metric.
fn angle_deg(a: [f32; 4], b: [f32; 4]) -> f64
{
	let dot: f64 = (0..4).map(|i| a[i] as f64 * b[i] as f64).sum();
	(2.0 * dot.abs().min(1.0).acos()).to_degrees()
}

/// (mean, p95) of the G5 error (deg) a PERFECT tracker scores on the TEST figure at period `t`
/// (4 laps after the 1 s ramp, the metric window (ramp, steps]) under the reference `m`. The
/// perfect tracker sits on the reference (e = ev = 0) with the tilt its trajectory needs NOW —
/// a(t) + k_d·v(t) through the exact thrust-vector map (the D5 40° clamp) — i.e. its physical
/// tilt chain has already realised the command it issued ~τ earlier.
fn perfect_tracker_err(t: f64, m: TrackAttRef, k_d: f32) -> (f64, f64)
{
	let dt = 0.001f64;
	let (steps, w0) = crate::track_pyapi::track_test_steps(t, 4.0, 1.0, dt).unwrap();
	let lead = RefTable::lead_steps(0.15, dt).unwrap();
	let tab = RefTable::build(&RefTraj::Fig8(Fig8::test(t, 1.0).unwrap()), steps, dt, lead);
	let pl = PositionLoop::from_plant(9.81, 1.0, 1.0, 40f64.to_radians()).unwrap();
	let att = AttErrRef::tilt(9.81, 1.0, 1.0, 40f64.to_radians()).unwrap();
	let (scored, flown) = (att.with_track(m).unwrap(), att.with_track(TrackAttRef::Now).unwrap());
	let mut errs: Vec<f64> = (w0 + 1..=steps)
		.map(|k| {
			let r = tab.row(k);
			let s = [r[0], r[1], r[2], r[3]];
			angle_deg(scored.track_quat(&pl, &tab, k, s, k_d), flown.track_quat(&pl, &tab, k, s, k_d))
		})
		.collect();
	errs.sort_by(f64::total_cmp);
	let mean = errs.iter().sum::<f64>() / errs.len() as f64;
	(mean, errs[((errs.len() as f64) * 0.95) as usize])
}

/// The defect CTRL-117 fixes, reproduced: under `led` a perfect tracker is charged ~12° mean
/// attitude error at T = 3.5 s (the tilt change over τ = 0.15 s), ~3.6° at 5.5 and ~0.2° at 15;
/// under `now` it scores ~0 at every period.
#[test]
fn ctrl117_perfect_tracker_structural_penalty()
{
	for k_d in [0.0f32, crate::ctrl86_flag_off_pins::ROTOR_DRAG]
	{
		for (t, lo, hi) in [(3.5, 10.0, 14.0), (5.5, 2.5, 4.8), (15.0, 0.05, 0.5)]
		{
			let (led, led95) = perfect_tracker_err(t, TrackAttRef::Led, k_d);
			let (now, now95) = perfect_tracker_err(t, TrackAttRef::Now, k_d);
			eprintln!("[ctrl117] perfect tracker T={t:>4} k_d={k_d}: led mean {led:6.2}° p95 {led95:6.2}° | now mean {now:.4}° p95 {now95:.4}°");
			assert!((lo..hi).contains(&led), "T={t} k_d={k_d}: led mean {led}° outside [{lo}, {hi})");
			// ~0: the residual is the f32 rounding of two equal quaternions (|q| = 1 to ~1e-7 ⇒ acos noise ~0.02°).
			assert!(now < 0.1 && now95 < 0.1, "T={t}: now must score a perfect tracker ~0, got {now}° / {now95}°");
		}
	}
}
