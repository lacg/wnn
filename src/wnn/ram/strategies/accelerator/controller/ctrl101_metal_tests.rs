//! CTRL-101 Phase A (ABI 78): the tracking machinery on Metal (FC_TRACK(12)).
//!
//!   * BIT-EXACT: the reference-table reads, the student's tracking rows and the tracking
//!     branch of the tilt law are the CPU's bit for bit (controller_track_probe runs the SAME
//!     inline functions the rollout does: trk_student_obs, tilt_ref_rp_track);
//!   * the aggregate parity sweep with tracking ON (the existing suites' tolerance): a trained
//!     tracking student and the hold-trained T0 control on a shared figure-8 table, a
//!     tracking student on a randomised per-episode fold, with the 7-float sink;
//!   * the Metal train / record replay (the recorded ref_obs stream rides horiz_obs) == the
//!     CPU split, and the GPU DAgger walk == the CPU walk on a tracking config;
//!   * refusals (rows without a reference, the in-kernel PID baselines) and the kernel
//!     capacity check at the widest tracking layout.

use crate::abi38_pins::{ics, DT, EPS};
use crate::ctrl101_phase_a_tests::{episodes, shared, track_cfg, track_student, LEAD, SPEC_MIX, SPEC_RAMP_FIG8, TRACK_ROWS};
use crate::ctrl86_flag_off_pins::{cpu_rows_lag, gpu_score_lag, l2b_cfg, Spelling, LAG};
use crate::controller::WnnController;
use crate::ref_table::{RefTable, ScorerRef, TRACK_SINK};
use crate::ref_traj::{Fig8, RefTraj};
use crate::stage1::Stage1Cfg;
use ram_core::mtl::*;
use rand::{Rng, SeedableRng};

fn gpu_ok() -> bool
{
	std::env::var("WNN_SKIP_GPU_TESTS").is_err() && ram_core::mtl::Device::system_default().is_some()
}

fn shared_buf<T>(dev: &Device, v: &[T]) -> Buffer
{
	dev.new_buffer_with_data(v.as_ptr() as *const _, (std::mem::size_of_val(v).max(4)) as u64, MTLResourceOptions::StorageModeShared)
}

/// The probe kernel over `queries` ([k, x, y, z, vx, vy, vz] each) on `tab`.
fn gpu_probe(tab: &RefTable, queries: &[[f32; 7]], use_ar: bool, law: [f32; 4], g5: [f32; 4]) -> Vec<f32>
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
	let (dev, queue, lib) = ev.test_parts();
	let out = vec![0.0f32; queries.len() * 12];
	let u = [tab.len() as u32, tab.lead() as u32, queries.len() as u32, use_ar as u32];
	let bufs = [shared_buf(dev, &tab.flat()), shared_buf(dev, queries), shared_buf(dev, &u), shared_buf(dev, &law), shared_buf(dev, &out), shared_buf(dev, &g5)];
	let f = lib.get_function("controller_track_probe", Some(FunctionConstantValues::new())).expect("probe kernel");
	let pso = dev.new_compute_pipeline_state_with_function(&f).expect("probe pipeline");
	let cmd = queue.new_command_buffer();
	let enc = cmd.new_compute_command_encoder();
	enc.set_compute_pipeline_state(&pso);
	for (i, b) in bufs.iter().enumerate()
	{
		enc.set_buffer(i as u64, Some(b), 0);
	}
	enc.dispatch_threads(MTLSize::new(queries.len() as u64, 1, 1), MTLSize::new(32, 1, 1));
	enc.end_encoding();
	cmd.commit();
	cmd.wait_until_completed();
	assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
	unsafe { std::slice::from_raw_parts(bufs[4].contents() as *const f32, out.len()) }.to_vec()
}

/// §8.2 parity: the table reads, the student's rows, the tracking tilt law (exact map) and the
/// G5 exact-map reference quaternion (Amendment 2) — CPU == Metal to the bit, inside the table
/// and past its end (clamped rows), with and without ar, clamped and unclamped tilts.
#[test]
fn track_reads_rows_and_law_cpu_equal_gpu_bit_exact()
{
	if !gpu_ok()
	{
		return;
	}
	let tab = RefTable::build(&RefTraj::Fig8(Fig8::new(3.5, 0.9, -1.0, 0.7, 1.0).unwrap()), 3000, DT as f64, LEAD);
	let mut rng = rand::rngs::SmallRng::seed_from_u64(0x101F);
	let queries: Vec<[f32; 7]> = (0..512)
		.map(|i| {
			let k = if i < 500 { rng.gen_range(0..3000u32) } else { 3000 + 37 * i as u32 };
			[k as f32, rng.gen_range(-1.5..1.5), rng.gen_range(-1.0..1.0), rng.gen_range(-0.2..0.2), rng.gen_range(-3.0..3.0), rng.gen_range(-3.0..3.0), 0.1]
		})
		.collect();
	let law = [9.81f32, 1.0, 1.0, 40f32.to_radians()];
	let tre = crate::tilt_ref_err::TiltRefErr::new(law[0], law[1], law[2], law[3]).unwrap();
	let kc = crate::track_g5::g5_consts(law, 0.78);
	let mut clamped = 0usize;
	for use_ar in [true, false]
	{
		let got = gpu_probe(&tab, &queries, use_ar, law, [kc[2], kc[4], kc[5], 0.0]);
		for (i, q) in queries.iter().enumerate()
		{
			let m = [q[1], q[2], q[3], q[4], q[5], q[6]];
			let (h, r) = tab.student_obs(q[0] as usize, m);
			let (roll, pitch) = tre.tilt_ref_track(h, [r[0], r[1]], use_ar.then_some([r[2], r[3]]));
			let k = q[0] as usize;
			let g5 = crate::track_g5::track_g5_quat(&tab.row(k), &tab.row(k + tab.lead()), [q[1], q[2], q[4], q[5]], &kc);
			let want = [h[0], h[1], r[0], r[1], r[2], r[3], roll, pitch, g5[0], g5[1], g5[2], g5[3]];
			let g: [f32; 12] = got[i * 12..i * 12 + 12].try_into().unwrap();
			assert_eq!(want.map(f32::to_bits), g.map(f32::to_bits), "query {i} (k {}, ar {use_ar}): cpu {want:?} gpu {g:?}", q[0]);
			clamped += (roll.abs() == law[3] || pitch.abs() == law[3]) as usize;
		}
	}
	assert!(clamped > 10, "vacuous: only {clamped} queries reached the tilt clamp");
}

fn close(gpu: f64, cpu: f64, rel: f64, floor: f64, what: &str)
{
	let tol = floor.max(cpu.abs() * rel);
	assert!((gpu - cpu).abs() <= tol, "{what}: gpu={gpu} cpu={cpu} tol={tol}");
}

/// CPU rows + per-episode sink (rollout_one_core) for one controller on `s1`.
fn cpu_with_sink(c: &WnnController, s1: &Stage1Cfg, steps: usize) -> (Vec<f64>, Vec<f64>)
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut sink = Vec::new();
	let row = crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, steps, DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::KD,
		crate::abi38_pins::INERTIA, crate::abi38_pins::G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, crate::abi38_pins::ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None, Some(&mut sink), None, None,
	);
	(row.to_vec(), sink)
}

/// The Metal rows + the per-episode tracking sink (score_with_episodes' appended 7 floats).
fn gpu_with_sink(c: &WnnController, s1: &Stage1Cfg, steps: usize) -> (Vec<f64>, Vec<f64>)
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
	let (q0, w0) = ics();
	let d = crate::controller::Disturbance {
		tau_bias: [0.0; 3],
		gust_sigma: 0.0,
		gust_tau_c: 0.1,
		motor_asym: crate::abi38_pins::ASYM,
		gyro_sigma: 0.0107,
		gyro_bias_walk: 0.0,
		accel_sigma: 0.0,
		dropout_prob: 0.0,
		dropout_len_steps: 0,
		obs_delay_steps: 0,
		torque_scale_jitter: 0.2,
		seed: 777,
	};
	let sim = (DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::INERTIA, crate::abi38_pins::G);
	let (mut rows, eps) = ev
		.score_with_episodes(&[c], &q0, &w0, EPS, steps, sim, crate::abi38_pins::KD, LAG, [0.0; 3], Some(d), None, None, None, Some(s1))
		.expect("gpu score");
	let sink = eps.iter().flat_map(|r| r[r.len() - TRACK_SINK..].to_vec()).collect();
	(rows.swap_remove(0), sink)
}

/// CPU == GPU on the aggregate row (the ctrl100 policy) and on the tracking sink (f32 sums on
/// the GPU: relative tolerance; crash flags and window counts equal).
pub(crate) fn assert_track_parity(c: &WnnController, s1: &Stage1Cfg, steps: usize, what: &str) -> (Vec<f64>, Vec<f64>)
{
	let (cr, cs) = cpu_with_sink(c, s1, steps);
	assert_eq!(cs.len(), EPS * TRACK_SINK, "{what}: CPU sink");
	if !gpu_ok()
	{
		return (cr, cs);
	}
	let (gr, gs) = gpu_with_sink(c, s1, steps);
	close(gr[1], cr[1], 2e-2, 1e-4, &format!("{what} err"));
	close(gr[0], cr[0], 5e-2, 1e-3, &format!("{what} reward"));
	for (i, name) in [(13, "pos"), (14, "alt"), (15, "dx"), (16, "dy")]
	{
		close(gr[i], cr[i], 5e-2, 1e-3, &format!("{what} {name}"));
	}
	close(gr[19], cr[19], 2e-2, 1e-4, &format!("{what} mid"));
	for (e, (c7, g7)) in cs.chunks(TRACK_SINK).zip(gs.chunks(TRACK_SINK)).enumerate()
	{
		assert_eq!((c7[4], c7[6]), (g7[4], g7[6]), "{what} ep {e}: crash flag / window count differ: cpu {c7:?} gpu {g7:?}");
		for (j, name) in [(0, "Σe3²"), (1, "Σexy²"), (2, "Σexy"), (3, "max e3"), (7, "Σe3")]
		{
			close(g7[j], c7[j], 5e-2, 1e-4, &format!("{what} ep {e} {name}"));
		}
	}
	eprintln!("[ctrl101-parity] {what}: cpu err {:.6} gpu err {:.6} | cpu pos {:.5} gpu pos {:.5} | cpu Σe3² ep0 {:.5} gpu {:.5}", cr[1], gr[1], cr[13], gr[13], cs[0], gs[0]);
	(cr, cs)
}

/// The aggregate parity sweep, tracking ON: (a) the TR arm (tracking rows, trained on the
/// tracking mix) on the shared TEST-style T = 5.5 table, (b) the T0 control (hold-trained,
/// no rows) re-scored on it, (c) TR on a randomised per-episode fold. Each moves vs hold.
#[test]
fn cpu_fallback_matches_gpu_tracking()
{
	let steps = 1500;
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 400;
	let mut tr = track_student(0x1020, true);
	let st = crate::dagger_train::dagger_train_inplace_with(&mut tr, &cfg, [0.0; 3], 101, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous tracking trainer");
	let (t0, _) = crate::ctrl86_flag_off_pins::trained_on(&l2b_cfg(4, Spelling::Legacy));
	let fig = || Some(shared(RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), steps));
	let (a, _) = assert_track_parity(&tr, &episodes(fig()), steps, "TR on fig-8 T=5.5");
	let (b, _) = assert_track_parity(&t0, &episodes(fig()), steps, "T0 control on fig-8 T=5.5");
	let spec = SPEC_MIX.to_vec();
	let fold = crate::track_pyapi::track_fold_tables(spec, 0x1021, EPS, steps, DT as f64, 0.0).unwrap();
	let per_ep = ScorerRef::from_kwargs(&fold, true, EPS, steps, LEAD, 400, 1.0).unwrap();
	assert_track_parity(&tr, &episodes(Some(per_ep)), steps, "TR on a randomised fold");
	let hold_t0 = cpu_rows_lag(&mut t0.clone(), &episodes(None), steps, LAG);
	assert!((b[13] - hold_t0[13]).abs() > 1e-6, "the reference did not move the T0 pos row");
	assert!(a[13].is_finite() && b[13].is_finite());
}

/// The Metal train / record replay reads the recorded reference stream (horiz_obs tail) —
/// cells and records equal the CPU split's; blanking the stream moves the CPU features.
#[test]
fn gpu_split_matches_cpu_tracking()
{
	let cfg = crate::ctrl40_tests::zero_yaw(track_cfg(&SPEC_RAMP_FIG8), LAG);
	let student = |seed| {
		let mut c = crate::abi38_tests::ctbr_student(4, 1, seed);
		c.enable_track_obs(true, true, TRACK_ROWS.to_vec()).unwrap();
		c
	};
	let mut c = student(0x1022);
	let trs = crate::ctrl40_tests::rollouts(&mut c, &cfg, 3);
	assert!(trs.iter().all(|t| t.ref_obs.len() == t.steps && t.steps > 100));
	crate::ctrl40_tests::check("tracking rows", crate::ctrl40_tests::parity(&student(0x1022), &trs, |o| o.ref_obs.iter_mut().for_each(|v| *v = [0.0; 4])));
}

/// The whole DAgger trainer on a tracking config: GPU walk == CPU walk.
#[test]
fn trainer_cpu_matches_gpu_walk_tracking()
{
	if !gpu_ok()
	{
		return;
	}
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 300;
	let run = |gpu: bool| {
		let mut c = crate::abi38_tests::ctbr_student(4, 1, 0x1023);
		c.enable_track_obs(true, true, TRACK_ROWS.to_vec()).unwrap();
		let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 78, gpu);
		assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer run");
		let ex = c.export_cells();
		(crate::abi38_pins::cells_and_stats_digest(&c, Some(&st)), crate::abi35_tests::cells_order_digest(&ex.0, &ex.1))
	};
	let before = crate::dagger_train::GPU_BPTT_ROUNDS.load(std::sync::atomic::Ordering::Relaxed);
	let gpu = run(true);
	assert!(crate::dagger_train::GPU_BPTT_ROUNDS.load(std::sync::atomic::Ordering::Relaxed) > before, "GPU walk never ran");
	assert_eq!(run(false), gpu, "GPU walk diverged from the CPU walk on the tracking config");
}

/// Refusals: tracking rows without a reference; a reference with the in-kernel residual PID.
/// Capacity: the widest tracking layout fits the kernel's thread-private arrays.
#[test]
fn gpu_track_refusals_and_capacity()
{
	if !gpu_ok()
	{
		return;
	}
	let tr = track_student(0x1024, true);
	let refused = gpu_score_lag(&tr, &episodes(None), 200, LAG).expect("gpu");
	assert!(refused.is_err_and(|e| e.contains("no `track` reference")), "rows without a reference must be refused");
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().unwrap();
	let (q0, w0) = ics();
	let s1 = episodes(Some(shared(RefTraj::Hold, 200)));
	let plain = crate::abi38_pins::prod_student(0, 1, false, 9);
	let residual = crate::metal_controller::ResidualCfg { scale: 1.0, clamp: 0.4, pid: [0.0; 10], cascade: None };
	let r = ev.score(&[&plain], &q0, &w0, EPS, 200, (DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::INERTIA, crate::abi38_pins::G), crate::abi38_pins::KD, LAG, [0.0; 3], None, Some(residual), None, None, Some(&s1));
	assert!(r.is_err_and(|e| e.contains("track refuses")), "the residual PID baseline must refuse tracking");
	assert!(tr.num_features() <= 48 && crate::metal_controller::kernel_feature_dims_ok("t", tr.num_features(), 2).is_ok());
	// ABI 101: MAX_FEATURES 40 -> 48 (tracking base 37 rows + CTRL-157's 4 mid twins = 41 must fit).
	assert!(crate::metal_controller::kernel_feature_dims_ok("t", 41, 1).is_ok(), "41 features must fit since ABI 101");
	assert!(crate::metal_controller::kernel_feature_dims_ok("t", 49, 1).is_err(), "MAX_FEATURES is 48");
}

/// One CTRL-117 parity pool: its label and its (fresh) episode set.
type Pool = (&'static str, Box<dyn Fn() -> Stage1Cfg>);

/// CTRL-117 (ABI 85): the parity sweep with the G5 tracking reference on a(t) (`now`) — the
/// kernel's trk_att_lead = 0 path. TR on the shared T = 3.5 / 5.5 figures and a randomised
/// fold: CPU == GPU (aggregate row + sink), the err row MOVES vs `led` on both devices, and the
/// flight (the tracking sink: positions) is bit-identical to `led`'s on each device.
#[test]
fn cpu_fallback_matches_gpu_tracking_att_now()
{
	use crate::ctrl117_flag_off_pins::with_att;
	use crate::track_att_ref::TrackAttRef::{Led, Now};
	let steps = 1500;
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 400;
	let mut tr = track_student(0x1020, true);
	crate::dagger_train::dagger_train_inplace_with(&mut tr, &cfg, [0.0; 3], 101, false);
	let fold = crate::track_pyapi::track_fold_tables(SPEC_MIX.to_vec(), 0x1021, EPS, steps, DT as f64, 0.0).unwrap();
	let fig = move |t: f64| move || episodes(Some(shared(RefTraj::Fig8(Fig8::test(t, 0.4).unwrap()), steps)));
	let pools: Vec<Pool> = vec![
		("fig-8 T=3.5", Box::new(fig(3.5))),
		("fig-8 T=5.5", Box::new(fig(5.5))),
		("a randomised fold", Box::new(move || episodes(Some(ScorerRef::from_kwargs(&fold, true, EPS, steps, LEAD, 400, 1.0).unwrap())))),
	];
	for (what, pool) in &pools
	{
		let (now, now_sink) = assert_track_parity(&tr, &with_att(pool(), Now), steps, &format!("TR att-now on {what}"));
		let (led, led_sink) = cpu_with_sink(&tr, &with_att(pool(), Led), steps);
		assert!((now[1] - led[1]).abs() > 1e-5, "{what}: now did not move the CPU err row ({} vs {})", now[1], led[1]);
		assert_eq!(now_sink, led_sink, "{what}: the CPU flight moved with the metric reference");
		if gpu_ok()
		{
			let ((gn, gns), (gl, gls)) = (gpu_with_sink(&tr, &with_att(pool(), Now), steps), gpu_with_sink(&tr, &with_att(pool(), Led), steps));
			assert!((gn[1] - gl[1]).abs() > 1e-5, "{what}: now did not move the GPU err row");
			assert_eq!(gns, gls, "{what}: the GPU flight moved with the metric reference");
		}
	}
}
