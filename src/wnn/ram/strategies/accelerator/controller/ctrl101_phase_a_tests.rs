//! CTRL-101 Phase A (ABI 78, docs/ctrl101_trajectory_tracking_design.md §8.2): the tracking
//! machinery on the CPU hosts.
//!
//!   * HOLD PINS: with tracking off nothing is drawn or armed (the existing flag-off pins —
//!     ctrl86 / ctrl83 / ctrl100 — hold unchanged). With a ZERO (hold) table and tracking ON,
//!     the WNN scorer's position / reward rows are the hold path bit for bit when G5 is LEVEL.
//!     The design's §8.2(d) "G5 and the student law bit-identical on a zero table" was
//!     DROPPED by Amendment 2 (over-strict): under tracking both use the EXACT thrust-vector map
//!     (the literature's), which is not the hold law's small-angle form — tracking OFF stays
//!     bit-identical (the flag-off pins + the 35-unit winner read);
//!   * the TRAIN draw sits after the collective jitter and draws exactly six uniforms;
//!   * the student's rows are the layout's tail, refused without the horizontal channel, and
//!     replay == live for ref_obs;
//!   * the Amendment-1 teacher tracks in the TRAINER (expert flies its own label) and the
//!     rival scorer flies the rival law with a per-episode sink;
//!   * the calibration sampler flies the training mix (a hold-only mix calibrates ar constant —
//!     the --drop-constant-features trap the Python guard refuses).

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::abi38_pins::{PID_ATT, PID_ATT_HZ, PID_HOVER_N, PID_LPF_HZ, PID_OUT_LIMIT_N, PID_RATE};
use crate::abi38_tests::ctbr_student;
use crate::controller::{ReplayObs, WnnController};
use crate::ctrl86_flag_off_pins::{cpu_rows_on, l2b_cfg, real_life_plant, stage2_with, Spelling, LAG, ROTOR_DRAG};
use crate::dagger_train::RewardGatedConfigPacked;
use crate::ref_table::{RefTable, ScorerRef, TRACK_SINK};
use crate::ref_traj::{Fig8, RefTraj};
use crate::stage1::Stage1Cfg;
use rand::SeedableRng;

pub(crate) const LEAD: usize = 150;
/// A spec that always flies a figure-8 from a ramp start (no holds, no rotation).
pub(crate) const SPEC_RAMP_FIG8: [f32; 7] = [5.5, 5.5, 0.0, 1.0, 1.0, 0.0, 0.15];
/// The design's TRAIN mix (§1.3 D3): 25 % hold, T log-uniform [3.5, 20], 25 % ramp starts.
pub(crate) const SPEC_MIX: [f32; 7] = [3.5, 20.0, 0.25, 0.25, 1.0, 1.0, 0.15];
/// Thermometer rows for the 4 tracking inputs at bpf 3 (ev ±0.2 m/s, ar ±1 m/s²).
pub(crate) const TRACK_ROWS: [f32; 12] = [-0.2, 0.0, 0.2, -0.2, 0.0, 0.2, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0];

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

/// A shared reference table for the abi38 stage-2 episode set.
pub(crate) fn shared(traj: RefTraj, steps: usize) -> ScorerRef
{
	let flat = RefTable::build(&traj, steps, DT as f64, LEAD).flat();
	ScorerRef::from_kwargs(&flat, false, EPS, steps, LEAD, 0, 1.0).unwrap()
}

/// The stage-2 real-life episodes flying `track`.
pub(crate) fn episodes(track: Option<ScorerRef>) -> Stage1Cfg
{
	let mut s1 = stage2_with(real_life_plant(Spelling::Legacy));
	s1.track = track;
	s1.validate(EPS).expect("fixture");
	s1
}

/// The cascade student with the tracking rows (ev + ar when `acc`).
pub(crate) fn track_student(seed: u64, acc: bool) -> WnnController
{
	let mut c = ctbr_student(0, 10, seed);
	let rows = if acc { TRACK_ROWS.to_vec() } else { TRACK_ROWS[..6].to_vec() };
	c.enable_track_obs(true, acc, rows).expect("track rows on");
	c
}

/// prod_student's layout WITHOUT the horizontal channel (vertical only).
fn vertical_only_student() -> WnnController
{
	let nf = 9 + 2 + 2 + 2 + 3;
	WnnController::new_core(
		4, 8, 3, 2, 0, 0, 10, vec![0.0; nf * 3], Vec::new(), vec![0; 4 * 8 * 10],
		true, 0.1, 0.95, 1.0,
		false, false, true, true, false, false, true, true,
		0.99, 1.0, DT, false, 10,
		ram_core::neuron_memory::BINARY, Some(ram_core::bank_decode::DECODE_ANTAGONIST), None, 0.05, false, 0.30,
		true, true, true, false, false, false, 1,
	)
	.expect("vertical-only student")
}

/// The l2b trainer config with the tracking spec `spec`.
pub(crate) fn track_cfg(spec: &[f32; 7]) -> RewardGatedConfigPacked
{
	let mut c = l2b_cfg(4, Spelling::Legacy);
	c.pos_max_tilt_rad = 40f32.to_radians();
	c.track = crate::track_spec::TrackSpec::from_kwarg(Some(spec)).unwrap();
	c.validate_track().expect("l2b is a tracking host");
	c
}

/// §8.2 (d) as amended: with G5 LEVEL, the WNN scorer on a ZERO table is the hold rollout bit
/// for bit (every row value — reward, err, pos, alt, dx, dy, steady, ...): e = 0 − p,
/// |p − 0| = |p|. (Under the tilt G5 the tracking reference is the exact map — Amendment 2 —
/// which is not the hold reference's small-angle law, so that variant is not pinned.)
#[test]
fn zero_table_wnn_scorer_rows_are_hold_bit_for_bit()
{
	let (c, _) = crate::ctrl86_flag_off_pins::trained_on(&l2b_cfg(4, Spelling::Legacy));
	let level = |t| {
		let mut s = episodes(t);
		s.att_ref = crate::att_err_ref::AttErrRef::LEVEL;
		s
	};
	let hold = cpu_rows_on(&c, &level(None), 600);
	let zero = cpu_rows_on(&c, &level(Some(shared(RefTraj::Hold, 600))), 600);
	assert_eq!(bits(&hold), bits(&zero), "a zero table moved the hold row");
	let fig = cpu_rows_on(&c, &episodes(Some(shared(RefTraj::Fig8(Fig8::test(5.5, 0.3).unwrap()), 600))), 600);
	assert_ne!(bits(&hold)[13], bits(&fig)[13], "a figure-8 table did not move the pos row — dead plumbing");
}

/// Amendment 2: under tracking the G5 reference and the student's tilt law are the EXACT
/// thrust-vector map (the literature's), not the hold law's linearisation. On a zero table at
/// small errors the two agree to the small-angle error (|θ − tan θ| ≈ θ³/3); at a T = 3.5-sized
/// acceleration the exact map is the flatness tilt and the linear form would over-tilt ≈ 5°.
/// The HOLD branch (no reference armed / no tracking rows) is untouched (flag-off pins).
#[test]
fn tracking_g5_and_student_law_are_the_exact_map()
{
	let att = crate::att_err_ref::AttErrRef::tilt(G as f64, 1.0, 1.0, 40f64.to_radians()).unwrap();
	let mut sim = crate::controller::AttitudeSim::new(DT, ARM, KT, KD, INERTIA, G);
	sim.set_translation_core(0.04).unwrap();
	let law = crate::tilt_ref_err::TiltRefErr::new(G, 1.0, 1.0, 0.6).unwrap();
	for (x, y, vx, vy) in [(0.03f32, -0.02f32, 0.01f32, 0.04f32), (-0.12, 0.07, -0.09, 0.005)]
	{
		sim.reset(Some([0.999, 0.03, -0.02, 0.01]), None);
		sim.set_horizontal_state(x, y, vx, vy);
		let hold = att.error(&sim);
		sim.arm_reference(Some(std::sync::Arc::new(RefTable::build(&RefTraj::Hold, 10, 0.001, LEAD))));
		let trk = att.error(&sim);
		// CTRL-173 (ABI 114): the hold law is f32 now, like the exact map, so the two can coincide in f32 near
		// hover; the law-level difference is checked on lin / ex below.
		assert!((trk - hold).abs() < 2e-4, "G5 zero table near hover: hold {hold} vs exact {trk}");
		let h = [-x, -y, vx, vy];
		let lin = law.effective_target([0.0; 3], h, [0.0; 2]);
		let ex = law.effective_target_track([0.0; 3], h, Some(([-vx, -vy], Some([0.0, 0.0]))), [0.0; 2]);
		assert!((lin[0] - ex[0]).abs() < 1e-5 && (lin[1] - ex[1]).abs() < 1e-5, "student law near hover: {lin:?} vs {ex:?}");
	}
	// At the T = 3.5 peak (|a| = 6.85 m/s², along x) the exact pitch is atan(a/g) = 34.9°.
	let law40 = crate::tilt_ref_err::TiltRefErr::new(G, 1.0, 1.0, 40f32.to_radians()).unwrap();
	let (_, p) = law40.tilt_ref_track([0.0; 4], [0.0; 2], Some([6.85, 0.0]));
	assert!((p.to_degrees() - 34.93).abs() < 0.02, "exact map pitch {}°", p.to_degrees());
}

/// The student's tracking law: ar is the feed-forward (+a_x ⇒ +pitch, +a_y ⇒ −roll), ev damps
/// toward the reference velocity, and the TR−a arm's law has no ar term.
#[test]
fn student_tracking_law_signs_and_ablation()
{
	let law = crate::tilt_ref_err::TiltRefErr::new(G, 1.0, 1.0, 0.7).unwrap();
	let z = [0.0f32; 4];
	assert!(law.tilt_ref_track(z, [0.0; 2], Some([1.0, 0.0])).1 > 0.0, "+a_x must pitch +");
	assert!(law.tilt_ref_track(z, [0.0; 2], Some([0.0, 1.0])).0 < 0.0, "+a_y must roll −");
	assert!(law.tilt_ref_track(z, [0.3, 0.0], None).1 > 0.0, "+ev_x (reference ahead in speed) must pitch +");
	assert_eq!(law.tilt_ref_track(z, [0.0; 2], None), (0.0, 0.0), "without ar there is no feed-forward");
	let (r, p) = law.tilt_ref_track([0.2, -0.1, 0.0, 0.0], [0.05, 0.02], Some([1.5, -0.7]));
	let ex = crate::position_loop::PositionLoop::from_plant(G as f64, 1.0, 1.0, 0.7).unwrap()
		.tilt_ref_track([0.2f32 as f64, -0.1f32 as f64], [0.05f32 as f64, 0.02f32 as f64], [1.5, -0.7], 0.0);
	assert!((r as f64 - ex.roll).abs() < 2e-6 && (p as f64 - ex.pitch).abs() < 2e-6, "f32 law is the f64 exact map: {r},{p} vs {ex:?}");
}

/// RNG discipline (§1.3): tracking off draws NOTHING and arms nothing; on, the six draws come
/// AFTER the collective jitter (the collective is unchanged) and the reference is armed.
#[test]
fn track_draw_follows_the_jitter_and_off_draws_nothing()
{
	let off = l2b_cfg(4, Spelling::Legacy);
	let on = track_cfg(&SPEC_MIX);
	let af = crate::dagger_train::AirframeRs::from_cfg(&off);
	let (mut s_off, mut s_on) = (af.sim(), af.sim());
	let (mut r_off, mut r_on) = (rand::rngs::SmallRng::seed_from_u64(5), rand::rngs::SmallRng::seed_from_u64(5));
	for _ in 0..40
	{
		s_off.reset(None, None);
		s_on.reset(None, None);
		let c_off = crate::episode_regime::draw_translation_episode(&mut s_off, &off, &mut r_off);
		let c_on = crate::episode_regime::draw_translation_episode(&mut s_on, &on, &mut r_on);
		assert_eq!(c_off.to_bits(), c_on.to_bits(), "the collective moved");
		assert!(s_off.reference().is_none() && s_on.reference().is_some());
		for _ in 0..6
		{
			let _: f64 = rand::Rng::gen(&mut r_off);
		}
		assert_eq!(rand::Rng::gen::<u64>(&mut r_off.clone()), rand::Rng::gen::<u64>(&mut r_on.clone()), "not exactly six draws");
		let (tab, k) = s_on.reference().unwrap();
		assert_eq!((k, tab.len()), (0, RefTable::rows_for(on.steps_per_episode, LEAD)));
	}
}

/// The rows are the layout's VERY tail, carry ref_obs as handed, and are refused without the
/// horizontal channel / with a wrong ladder.
#[test]
fn track_rows_are_the_tail_and_refusals()
{
	let base = ctbr_student(0, 10, 0x101A);
	let mut on = track_student(0x101A, true);
	let mut ev = track_student(0x101A, false);
	assert_eq!((on.num_features(), ev.num_features()), (base.num_features() + 4, base.num_features() + 2));
	assert!(on.thresholds_ref().ends_with(&TRACK_ROWS) && on.thresholds_ref().starts_with(base.thresholds_ref()));
	let mut base = base;
	let r = [0.11f32, -0.07, 1.9, -3.3];
	for c in [&mut base, &mut on, &mut ev]
	{
		c.reset(0.0);
		c.set_horizontal_obs(0.2, -0.1, 0.3, 0.05);
		c.set_reference_obs(r);
	}
	for t in 0..20
	{
		let g = [0.01 * t as f32, -0.02, 0.003];
		let (fb, fo, fe) = (base.compute_features(g, [0.0, 0.0, 9.81], [0.0; 3]), on.compute_features(g, [0.0, 0.0, 9.81], [0.0; 3]), ev.compute_features(g, [0.0, 0.0, 9.81], [0.0; 3]));
		let n = fb.len();
		assert_eq!(fo[..n].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), fb.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
		assert_eq!(&fo[n..], &r[..]);
		assert_eq!(&fe[n..], &r[..2]);
	}
	let mut bad = ctbr_student(0, 10, 1);
	assert!(bad.enable_track_obs(true, true, TRACK_ROWS[..6].to_vec()).is_err(), "wrong ladder length accepted");
	assert!(bad.enable_track_obs(false, false, vec![0.0]).is_err(), "thresholds with both rows off accepted");
	let mut attitude_only = vertical_only_student();
	assert!(attitude_only.enable_track_obs(true, false, TRACK_ROWS[..6].to_vec()).is_err(), "no horizontal channel accepted");
}

/// TRAIN = DEPLOY: the replay re-applies the recorded ref_obs and rebuilds every frame bit for
/// bit; the reference rows move (non-vacuous: ar varies, ev ≠ −v).
#[test]
fn replay_equals_live_for_ref_obs()
{
	use crate::dagger_train::{rollout_and_label_inner, AirframeRs};
	let mut cfg = track_cfg(&SPEC_RAMP_FIG8);
	cfg.steps_per_episode = 2500;
	let af = AirframeRs::from_cfg(&cfg);
	let (mut teacher, mut sim) = (af.teacher(cfg.teacher), af.sim());
	let mut c = track_student(0x101B, true);
	c.set_observer_motor_lag_core(sim.motor_lag());
	let mut rng = rand::rngs::SmallRng::seed_from_u64(101);
	let mut cap = crate::imitation_probe::ImitCapture::feature_sampler();
	let tr = rollout_and_label_inner(&mut c, &mut teacher, &mut sim, &cfg, 0.05, &mut rng, [0.0; 3], Some(&mut cap));
	let n = tr.steps;
	assert!(n >= 1500 && tr.ref_obs.len() == n && cap.feats.len() == n, "steps {n}, ref {}", tr.ref_obs.len());
	let ro = ReplayObs::slice(&tr.vert_obs, &tr.horiz_obs, &tr.pwm_dev, &tr.att_up, 0, n).unwrap().with_cascade(&tr.cascade_obs, 0, n).with_ref_obs(&tr.ref_obs, 0, n);
	let mut rep = track_student(0x101B, true);
	rep.replay_obs_guard(Some(&ro), n, "test");
	rep.reset(tr.init_yaw);
	for t in 0..n
	{
		rep.apply_replay_obs(Some(&ro), t);
		let f = rep.compute_features(tr.gyros[t], tr.accels[t], tr.targets[t]);
		assert_eq!(f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), cap.feats[t].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "step {t}");
	}
	let ar: Vec<f32> = tr.ref_obs.iter().map(|r| r[2]).collect();
	let spread = ar.iter().cloned().fold(f32::MIN, f32::max) - ar.iter().cloned().fold(f32::MAX, f32::min);
	assert!(spread > 0.5, "ar barely moves ({spread} m/s²) — the reference is not reaching the student");
	assert!(tr.ref_obs.iter().zip(&tr.horiz_obs).any(|(r, h)| (r[0] + h[2]).abs() > 0.05), "ev is just −v");
}

/// The Amendment-1 teacher in the TRAINER: flying its own label (expert_drives) on a ramp-start
/// T = 5.5 figure-8 it stays on the reference (the whole cascade: TrackLaw → MPCOF label →
/// the student's own rate loop → the real-life plant).
#[test]
fn trainer_teacher_tracks_the_figure8()
{
	use crate::dagger_train::{rollout_and_label_rs, AirframeRs};
	let mut cfg = track_cfg(&SPEC_RAMP_FIG8);
	cfg.expert_drives = true;
	cfg.steps_per_episode = 4500; // s = 4.0 s of a 5.5 s lap: far from the start point
	cfg.xy_offset = 1e-4;
	cfg.dist_motor_asym_mag = 0.0;
	cfg.dist_motor_asym = [1.0; 4];
	let af = AirframeRs::from_cfg(&cfg);
	let (mut teacher, mut sim) = (af.teacher(cfg.teacher), af.sim());
	let mut c = ctbr_student(0, 10, 0x101C);
	let mut rng = rand::rngs::SmallRng::seed_from_u64(7);
	let tr = rollout_and_label_rs(&mut c, &mut teacher, &mut sim, &cfg, 0.0, &mut rng, [0.0; 3]);
	assert!(!tr.diverged && tr.steps == 4500, "teacher diverged at {}", tr.steps);
	let [dx, dy] = sim.horiz_offset();
	let e = (dx * dx + dy * dy).sqrt();
	let (tab, k) = sim.reference().unwrap();
	let p = tab.p_ref(k);
	assert!((p[0] * p[0] + p[1] * p[1]).sqrt() > 0.2, "vacuous: the reference is near the origin at the end");
	assert!(e < 0.10, "the trainer's teacher lost the reference: |e_xy| {e:.3} m");
}

/// The rival scorer flies the rival law (row B shape: tuned-off mpcof cascade, est-fed, bias
/// compensation) on a shared T = 5.5 table and fills the per-episode sink.
#[test]
fn rival_scorer_tracks_and_fills_the_sink()
{
	let steps = 5000;
	let s1 = episodes(None);
	let (q0, w0) = ics();
	let table = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 1.0).unwrap()), steps, DT as f64, LEAD).flat();
	let kw = Some((table, LEAD, false, 1000, 1.0).into());
	let mut sink = Vec::new();
	let mut probe = crate::rival_probe::RivalProbe::measure_only().with_bias_comp();
	crate::dagger_train::score_classical_baseline_probed(
		4, q0, w0, steps, 5.0,
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777, 0.0, 0, 0, 0.2,
		ARM, KT, KD, INERTIA, G, DT,
		PID_ATT, PID_RATE, PID_OUT_LIMIT_N, PID_HOVER_N, PID_ATT_HZ, PID_LPF_HZ,
		true, 2.0, 0.1,
		true, 0.0, vec![0.0; EPS], vec![0.0; EPS], s1.mass.clone(), vec![0.0; EPS],
		2.0, 1.0, 0.25,
		vec![0.0; EPS], vec![0.0; EPS], 1.0, 1.0, 40f64.to_radians(),
		LAG, true, ROTOR_DRAG, true, 10,
		0, (0.0, 0.0), crate::stress_opts::StressKwargs::OFF, None, (0.0, None), None,
		Some(&mut probe), &kw, Some(&mut sink), None,
	)
	.expect("rival must score");
	assert_eq!(sink.len(), EPS * TRACK_SINK);
	for e in sink.chunks(TRACK_SINK)
	{
		assert_eq!((e[4], e[6]), (0.0, 4000.0), "rival crashed or the window is wrong: {e:?}");
		let rmse = (e[0] / e[6]).sqrt();
		assert!(rmse < 0.25, "rival row lost the T = 5.5 reference: RMSE3 {rmse:.3} m");
	}
}

/// The calibration sampler flies the TRAINING mix: the ar columns vary. A hold-only mix
/// calibrates them CONSTANT — the --drop-constant-features trap (§2.1 item 8).
#[test]
fn calibration_flies_the_training_mix()
{
	let col_spread = |spec: &[f32; 7]| {
		let mut cal = track_cfg(spec);
		cal.steps_per_episode = 400;
		let mut c = track_student(0x101D, true);
		let s = crate::calib_sampler::sample_calibration_features_rs(&mut c, &cal, 6, 0x101E);
		let nf = c.num_features();
		[nf - 2, nf - 1].map(|i| {
			let col = &s[i];
			col.iter().cloned().fold(f32::MIN, f32::max) - col.iter().cloned().fold(f32::MAX, f32::min)
		})
	};
	let mix = col_spread(&SPEC_MIX);
	assert!(mix.iter().all(|&d| d > 0.1), "calibration on the training mix left ar constant: {mix:?}");
	let hold_only = col_spread(&[5.5, 5.5, 1.0, 1.0, 1.0, 0.0, 0.15]);
	assert_eq!(hold_only, [0.0, 0.0], "a hold-only mix must calibrate ar constant (the guard's case)");
}

/// The Stage-0 promotion: the probe now flies the shared table + law; the ADOPTED law
/// (drag ff + 0.15 s lead) tracks the nominal T = 15 figure to well under a centimetre.
#[test]
fn adopted_law_tracks_t15_nominal()
{
	use crate::ctrl101_track_probe::{fly_episode, TrackCfg, TrackRow};
	let cfg = TrackCfg::ADOPTED;
	let out = fly_episode(TrackRow::Teacher, &Fig8::test(15.0, cfg.ramp_s).unwrap(), &cfg, 0).unwrap();
	assert!(!out.crashed && out.n_w == 60_000);
	assert!(out.rmse3() < 0.01, "adopted law at T = 15: RMSE3 {:.4} m (Amendment 1: 0.0032)", out.rmse3());
}
