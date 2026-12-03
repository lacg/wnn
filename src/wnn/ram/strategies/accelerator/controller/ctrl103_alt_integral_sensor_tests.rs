//! CTRL-103 (ABI 80, docs/ctrl103_tr_alt_integral_prereg.md "Prerequisite"): the L3 altitude
//! integrator together with the position sensor. Every training host runs TWO integrators per
//! episode (episode_regime::AltitudeSensing): the privileged teacher's label on the TRUE z / vz,
//! the student's `alt_err` observation on its MEASURED z / vz — the expression the CPU / Metal
//! scorers already used.
//!
//!   (a) FLAG-OFF: integrator off (with and without the sensor) and sensor off (with and without
//!       the integrator) are the ABI-79 build bit for bit on the trainer, the calibration
//!       sampler, the MEMORY recorder and both scorers, on the hold and the tracking family
//!       (ctrl103_flag_off_pins::ABI79_PINS, captured on a24a5c91);
//!   (a') sensor = truth (none armed) ⇒ the two integrators coincide bit for bit;
//!   (b) CPU == GPU with sensor + integrator on (mocap and the Flow deck, hold and tracking);
//!   (c) SMOKE: tracking + pole3 + mocap + TR's privileged teacher trains, and in its DAgger
//!       rollout the student's alt_err IS the sensed-z integrator while the label's altitude law
//!       IS the truth integrator — and they differ;
//!   (d) every training host is reached: calibration sampler and recorder move with the
//!       combination (vs integrator-only and sensor-only), and the row-B probe fixture parses
//!       `alt_integral` (rival_probe_tests::row_b_fixture_carries_alt_integral).

use crate::ctrl103_flag_off_pins::{
	calib_digest, cfg_of, digests, episodes_of, recorder_digest, student_of, train, Combo, ABI79_PINS, FLAG_OFF_COMBOS, FLOW,
	MOCAP, SCORE_STEPS,
};
use crate::ctrl86_flag_off_pins::{cpu_rows_lag, gpu_rows_lag, LAG};
use crate::dagger_train::{AirframeRs, RewardGatedConfigPacked, TrajectoryRs};
use crate::episode_regime::{alt_integrator_for, feed_live_obs, AltitudeSensing};
use rand::SeedableRng;

const TRI: Combo = Combo { track: true, alt_integral: 2, sensor: Some(&MOCAP) };

/// (a) The three combos ABI 79 could run are the ABI-79 build on every host.
#[test]
fn ctrl103_flag_off_is_abi79_bit_for_bit()
{
	for (c, pin) in FLAG_OFF_COMBOS.iter().zip(ABI79_PINS.iter())
	{
		let d = digests(*c);
		for (i, host) in ["trainer", "calibration sampler", "recorder", "CPU scorer"].iter().enumerate()
		{
			assert_eq!(d[i], pin[i], "{c:?}: {host} moved off ABI 79");
		}
		if d[4] != 0
		{
			assert_eq!(d[4], pin[4], "{c:?}: Metal scorer moved off ABI 79");
		}
	}
}

/// One DAgger rollout of `cfg` with the altitude-read capture on.
fn captured_rollout(cfg: &RewardGatedConfigPacked, seed: u64) -> (TrajectoryRs, Vec<[f32; 7]>)
{
	let af = AirframeRs::from_cfg(cfg);
	let (mut teacher, mut sim) = (af.teacher(cfg.teacher), af.sim());
	let mut c = student_of(TRI);
	let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
	let mut cap = crate::imitation_probe::ImitCapture::feature_sampler();
	let tr = crate::dagger_train::rollout_and_label_inner(&mut c, &mut teacher, &mut sim, cfg, 0.1, &mut rng, [0.0; 3], Some(&mut cap));
	(tr, cap.alt_reads)
}

/// Replays the captured reads through two independent integrators built from the config:
/// the teacher's law must be the TRUTH integrator, the student's observation the SENSED one
/// (and exactly what the student saw: TrajectoryRs.vert_obs). Returns how many steps the two
/// reads differed on.
fn assert_two_integrators(cfg: &RewardGatedConfigPacked, tr: &TrajectoryRs, reads: &[[f32; 7]]) -> usize
{
	assert!(!reads.is_empty() && reads.len() == tr.vert_obs.len(), "capture {} vs vert_obs {}", reads.len(), tr.vert_obs.len());
	let (mut truth, mut sensed) = (alt_integrator_for(cfg), alt_integrator_for(cfg));
	let t = cfg.target_altitude;
	let mut differ = 0;
	for (k, (r, v)) in reads.iter().zip(&tr.vert_obs).enumerate()
	{
		let law = truth.shape(t - r[3], r[4]);
		assert_eq!((law.0.to_bits(), law.1.to_bits()), (r[0].to_bits(), r[1].to_bits()), "step {k}: the label's law is not the truth integrator");
		let (obs, _) = sensed.shape(t - r[5], r[6]);
		assert_eq!(obs.to_bits(), r[2].to_bits(), "step {k}: the student's alt_err is not the sensed-z integrator");
		assert_eq!(v[1].to_bits(), r[2].to_bits(), "step {k}: the student did not READ the sensed integrator");
		assert_eq!(v[2].to_bits(), r[6].to_bits(), "step {k}: the student's vz is not the measured vz");
		differ += (r[0] != r[2]) as usize;
	}
	differ
}

/// (c) The smoke: tracking + pole3 + mocap + the privileged, drop-infeasible teacher trains
/// (cells written) and moves off both single-flag neighbours; inside its DAgger rollout the
/// student integrates the sensed z and the label the true z, and the two differ.
#[test]
fn ctrl103_smoke_tracking_pole3_mocap_two_integrators()
{
	let cfg = cfg_of(TRI);
	cfg.validate_pos_sensor().expect("ABI 80: the sensor accepts alt_integral");
	cfg.validate_track().expect("tracking host");
	crate::episode_regime::validate_privileged_regime(&student_of(TRI), &cfg).expect("TR's privileged regime");
	let (_, d) = train(&cfg, &student_of(TRI));
	let sensor_only = ABI79_PINS[4][0];
	let integ_only = ABI79_PINS[5][0];
	assert_ne!(d, sensor_only, "pole3 never reached the sensed trainer");
	assert_ne!(d, integ_only, "the sensor never reached the integrating trainer");

	let (tr, reads) = captured_rollout(&cfg, 103);
	let differ = assert_two_integrators(&cfg, &tr, &reads);
	assert!(reads.iter().any(|r| r[5] != r[3]), "vacuous: the mocap z never differed from the truth");
	assert!(differ > reads.len() / 2, "the student's and the teacher's integrators coincided on {}/{} steps", reads.len() - differ, reads.len());
	let mut s = alt_integrator_for(&cfg);
	let mut tr_i = alt_integrator_for(&cfg);
	for r in &reads
	{
		tr_i.shape(cfg.target_altitude - r[3], r[4]);
		s.shape(cfg.target_altitude - r[5], r[6]);
	}
	assert_ne!(s.integral().to_bits(), tr_i.integral().to_bits(), "the two integrals ended equal");
	eprintln!(
		"[ctrl103-smoke] {} steps, alt reads differ on {differ}, final I truth {:.6} sensed {:.6}",
		reads.len(),
		tr_i.integral(),
		s.integral()
	);
}

/// (a') No sensor armed ⇒ pos_obs IS the truth, so the two integrators coincide bit for bit
/// (the ABI-79 single-integrator rollout), on the hold and the tracking task.
#[test]
fn ctrl103_no_sensor_integrators_coincide()
{
	for track in [false, true]
	{
		let cfg = cfg_of(Combo { track, alt_integral: 2, sensor: None });
		let (tr, reads) = captured_rollout(&cfg, 104);
		let differ = assert_two_integrators(&cfg, &tr, &reads);
		assert_eq!(differ, 0, "track {track}: without a sensor the student's integrator left the teacher's");
	}
}

/// AltitudeSensing on a bare sim: with a sensor armed the student's read is its own
/// integrator's shaping of pos_obs, the label's the truth's; feed_live_obs hands the student
/// exactly that read; reset zeroes both integrals.
#[test]
fn ctrl103_altitude_sensing_unit()
{
	let cfg = cfg_of(Combo { track: false, alt_integral: 2, sensor: Some(&FLOW) });
	let af = AirframeRs::from_cfg(&cfg);
	let mut sim = af.sim();
	sim.reset(Some([1.0, 0.0, 0.0, 0.0]), Some([0.0; 3]));
	sim.set_translation_core(cfg.af_mass).unwrap();
	sim.set_vertical_state(-0.2, 0.3);
	sim.arm_pos_sensor(cfg.pos_sensor.clone(), 0x103);
	let mut alt = AltitudeSensing::for_cfg(&cfg);
	assert!(alt.is_on());
	let (mut truth, mut sensed) = (alt_integrator_for(&cfg), alt_integrator_for(&cfg));
	let mut student = student_of(Combo { track: false, alt_integral: 2, sensor: None });
	for k in 0..200
	{
		let a = alt.sense(&sim, cfg.target_altitude);
		let m = sim.pos_obs();
		assert_eq!(a.law, truth.shape(cfg.target_altitude - sim.altitude_rs(), sim.vertical_velocity_rs()), "step {k}: law");
		assert_eq!(a.obs.to_bits(), sensed.shape(cfg.target_altitude - m[2], m[5]).0.to_bits(), "step {k}: obs");
		feed_live_obs(&mut student, &sim, &cfg, 0.69, a.obs);
		let v = student.vert_obs();
		assert_eq!((v[1].to_bits(), v[2].to_bits()), (a.obs.to_bits(), m[5].to_bits()), "step {k}: the student's vertical obs");
		sim.step([0.66; 4]);
	}
	let (it, is) = alt.integrals();
	assert!(it != is, "the Flow deck's altitude offset never separated the integrals");
	alt.reset();
	assert_eq!(alt.integrals(), (0.0, 0.0));
}

/// (d) The calibration sampler and the MEMORY recorder fly the combination: each moves off the
/// integrator-only and the sensor-only configs (the student's thresholds are fitted on the
/// sensed, shaped input; the recorded addresses are the ones scoring visits).
#[test]
fn ctrl103_calibration_and_recorder_fly_the_combination()
{
	for track in [false, true]
	{
		let both = cfg_of(Combo { track, alt_integral: 2, sensor: Some(&MOCAP) });
		let student = student_of(Combo { track, alt_integral: 2, sensor: None });
		let base = if track { 3 } else { 0 };
		let (sensor_only, integ_only) = (ABI79_PINS[base + 1], ABI79_PINS[base + 2]);
		let cal = calib_digest(&both, &student);
		assert_ne!(cal, sensor_only[1], "track {track}: calibration ignored the integrator under the sensor");
		assert_ne!(cal, integ_only[1], "track {track}: calibration ignored the sensor under the integrator");
		let rec = recorder_digest(&both, &student);
		assert_ne!(rec, sensor_only[2], "track {track}: recorder ignored the integrator under the sensor");
		assert_ne!(rec, integ_only[2], "track {track}: recorder ignored the sensor under the integrator");
	}
}

fn close(gpu: f64, cpu: f64, rel: f64, floor: f64, what: &str)
{
	let tol = floor.max(cpu.abs() * rel);
	assert!((gpu - cpu).abs() <= tol, "{what}: gpu={gpu} cpu={cpu} tol={tol}");
}

/// (b) CPU == GPU with sensor + integrator on (the ctrl100 policy: reward, err, pos, alt, dx,
/// dy, mid), and the integrator moves the row under the sensor on both sides.
#[test]
fn cpu_fallback_matches_gpu_ctrl103_alt_integral_sensor()
{
	for track in [false, true]
	{
		// The combination's own student (a tracking student reads rows a hold episode lacks).
		let both = Combo { track, alt_integral: 2, sensor: Some(&MOCAP) };
		let (trained, _) = train(&cfg_of(both), &student_of(both));
		for (name, kw) in [("mocap", &MOCAP), ("flow deck", &FLOW)]
		{
			let on = cfg_of(Combo { track, alt_integral: 2, sensor: Some(kw) });
			let off = cfg_of(Combo { track, alt_integral: 0, sensor: Some(kw) });
			let (s_on, s_off) = (episodes_of(Combo { track, alt_integral: 2, sensor: Some(kw) }, &on), episodes_of(Combo { track, alt_integral: 0, sensor: Some(kw) }, &off));
			let (c_on, c_off) = (cpu_rows_lag(&mut trained.clone(), &s_on, SCORE_STEPS, LAG), cpu_rows_lag(&mut trained.clone(), &s_off, SCORE_STEPS, LAG));
			assert!(c_on.iter().zip(&c_off).any(|(a, b)| (a - b).abs() > 1e-9), "track {track} {name}: pole3 did not move the CPU row");
			let what = format!("track {track} {name} pole3");
			let Some(g_on) = gpu_rows_lag(&trained, &s_on, SCORE_STEPS, LAG) else { continue };
			close(g_on[1], c_on[1], 2e-2, 1e-4, &format!("{what} err"));
			close(g_on[0], c_on[0], 5e-2, 1e-3, &format!("{what} reward"));
			for (i, m) in [(13, "pos"), (14, "alt"), (15, "dx"), (16, "dy")]
			{
				close(g_on[i], c_on[i], 5e-2, 1e-3, &format!("{what} {m}"));
			}
			close(g_on[19], c_on[19], 2e-2, 1e-4, &format!("{what} mid"));
			let g_off = gpu_rows_lag(&trained, &s_off, SCORE_STEPS, LAG).unwrap();
			assert!(g_on.iter().zip(&g_off).any(|(a, b)| (a - b).abs() > 1e-9), "{what}: pole3 did not move the Metal row");
			eprintln!(
				"[ctrl103-parity] {what}: cpu err {:.6} gpu err {:.6} | cpu alt {:.5} gpu alt {:.5} | off alt cpu {:.5}",
				c_on[1], g_on[1], c_on[14], g_on[14], c_off[14]
			);
		}
	}
}
