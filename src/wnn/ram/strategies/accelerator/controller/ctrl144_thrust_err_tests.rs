//! CTRL-144 arm B (ABI 88): the fz_err row (tail_extra.rs, `--obs-thrust-err`) on every host.
//!
//!   * the row itself: LAST in the extra block, = acc_z − TiltRefErr::thrust_ref_track on this
//!     step's [e, v] and tracking rows (ev, ar), with and without the ar row;
//!   * the aggregate CPU == GPU parity sweep (the ctrl101 policy) with the row ON, behind the arm-A
//!     acc_z twin (the arm-B layout: twin then fz_err);
//!   * the Metal train / record replay == the CPU split, and the GPU DAgger walk == the CPU walk;
//!   * flag-off identity: thrust_err = false is the ABI-87 controller (same layout, same digest
//!     after training) — the crate's flag-off pins (ctrl*_flag_off_pins) cover every other host;
//!   * refusals: no tilt law, no ev row, a mixed population on the GPU.

use crate::abi38_pins::{ics, DT};
use crate::ctrl101_metal_tests::assert_track_parity;
use crate::ctrl101_phase_a_tests::{episodes, shared, track_cfg, SPEC_MIX, SPEC_RAMP_FIG8, TRACK_ROWS};
use crate::controller::WnnController;
use crate::ref_traj::{Fig8, RefTraj};
use crate::tail_extra::ACC_Z;
use crate::tilt_ref_err::TiltRefErr;
use rand::{Rng, SeedableRng};

/// bpf 3: the acc_z twin (outer cuts around g), then fz_err (centred, m/s²).
const XT_ROWS: [f32; 6] = [8.0, 9.81, 11.5, -1.0, 0.0, 1.5];
/// An fz_err ladder no sample reaches: the row's code is constant (the vacuity control).
const FZ_DEAD: [f32; 3] = [100.0, 101.0, 102.0];
const BPF: usize = 3;
/// abi38_pins::prod_student's layout (9 base, P + I pairs, yaw pair, 3 vertical, 4 horizontal).
const BASE_NF: usize = 22;

/// The tracking student with the estimator, the bias predictor and the tilt law (every input
/// fz_err needs), its tracking rows (`acc` adds ar), then the extra block: the acc_z twin and,
/// when `fz`, fz_err. Half the output bits read the layout's LAST row (fz_err when on), so every
/// parity sweep below addresses on it.
fn fz_student(seed: u64, acc: bool, fz: bool) -> WnnController
{
	fz_student_with(seed, acc, fz.then_some(&XT_ROWS[BPF..]))
}

/// fz_student with `fz` = fz_err's ladder (None ⇒ the row off).
fn fz_student_with(seed: u64, acc: bool, fz: Option<&[f32]>) -> WnnController
{
	let nf = BASE_NF + 2 + 2 + 2 * acc as usize + 1 + fz.is_some() as usize;
	let mut c = law_student(seed, nf);
	let rows = if acc { TRACK_ROWS.to_vec() } else { TRACK_ROWS[..6].to_vec() };
	c.enable_track_obs(true, acc, rows).expect("track rows on");
	let mut thr = XT_ROWS[..BPF].to_vec();
	thr.extend_from_slice(fz.unwrap_or(&[]));
	c.enable_tail_extra(None, vec![ACC_Z as u32], fz.is_some(), thr).expect("extra tail on");
	assert_eq!(c.num_features(), nf);
	c
}

/// prod_student's controller (CTBR) wired into a `final_nf`-row layout: every even output bit
/// reads the last row, every odd one the base block. Then estimator + bias predictor + tilt law
/// (no tracking rows yet).
fn law_student(seed: u64, final_nf: usize) -> WnnController
{
	let (levels, obpn) = (8usize, 10usize);
	let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
	let thresholds: Vec<f32> = (0..BASE_NF * BPF).map(|_| rng.gen_range(-0.4f32..0.4)).collect();
	let last = (final_nf - 1) * BPF;
	let oconn: Vec<i64> = (0..4 * levels * obpn)
		.map(|k| if k % 2 == 0 { (last + rng.gen_range(0..BPF)) as i64 } else { rng.gen_range(0..BASE_NF * BPF) as i64 })
		.collect();
	let mut c = WnnController::new_core(
		4, levels, BPF, 2, 0, 0, obpn, thresholds, Vec::new(), oconn,
		true, 0.1, 0.95, 1.0,
		false, false, true, true, false, false, true, true,
		0.99, 1.0, DT, false, 10,
		ram_core::neuron_memory::BINARY, Some(ram_core::bank_decode::DECODE_ANTAGONIST), None, 0.05, false, 0.30,
		true, true, true, true, true, false, 1,
	)
	.expect("fz student must construct");
	assert_eq!(c.num_features(), BASE_NF);
	c.enable_ctbr(crate::abi38_tests::spec()).expect("ctbr student");
	c.enable_att_estimator(2.0, 0.1).expect("estimator on");
	let thr: Vec<f32> = (0..2 * BPF).map(|i| [-0.004f32, 0.0, 0.004][i % 3]).collect();
	c.enable_att_bias_pred(thr).expect("abp on");
	let l = law_shape();
	c.enable_tilt_ref_err(l[0], l[1], l[2], l[3]).expect("tilt law on");
	c
}

/// The tracking trainer's position loop (b_xy = g, ω_n, ζ, max tilt): the student's tilt law
/// must be built from the same values (validate_train_regime).
fn law_shape() -> [f32; 4]
{
	let cfg = track_cfg(&SPEC_MIX);
	[cfg.af_gravity, cfg.pos_omega, cfg.pos_zeta, cfg.pos_max_tilt_rad]
}

fn law() -> TiltRefErr
{
	let l = law_shape();
	TiltRefErr::new(l[0], l[1], l[2], l[3]).unwrap()
}

/// One compute_features on a hand-set state: the last row is acc_z − the law's thrust command.
fn row_on(acc: bool) -> (f32, f32)
{
	let mut c = fz_student(0x1440, acc, true);
	c.seed_att_estimator([1.0, 0.0, 0.0, 0.0]);
	let (horiz, r) = ([0.3f32, -0.2, 0.1, 0.4], [0.2f32, -0.1, 2.5, -1.5]);
	c.set_horizontal_obs(horiz[0], horiz[1], horiz[2], horiz[3]);
	c.set_reference_obs(r);
	let accel = [0.4f32, -0.3, 11.2];
	let f = c.compute_features([0.01, -0.02, 0.0], accel, [0.0; 3]);
	assert_eq!(f.len(), c.num_features());
	let ar = acc.then_some([r[2], r[3]]);
	let want = accel[2] - law().thrust_ref_track(horiz, [r[0], r[1]], ar);
	assert_eq!(f[f.len() - 2], accel[2], "the acc_z twin precedes fz_err");
	(f[f.len() - 1], want)
}

#[test]
fn row_is_acc_z_minus_the_law_thrust()
{
	for acc in [true, false]
	{
		let (got, want) = row_on(acc);
		assert_eq!(got.to_bits(), want.to_bits(), "ar row {acc}: {got} vs {want}");
	}
	let (with_ar, _) = row_on(true);
	let (without, _) = row_on(false);
	assert!(with_ar < without, "the feed-forward raises the demand: {with_ar} vs {without}");
}

#[test]
fn cpu_fallback_matches_gpu_thrust_err()
{
	let steps = 1500;
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 400;
	let mut c = fz_student(0x1441, true, true);
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 144, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer");
	let fig = Some(shared(RefTraj::Fig8(Fig8::test(3.5, 0.4).unwrap()), steps));
	assert_track_parity(&c, &episodes(fig), steps, "fz_err on fig-8 T=3.5");
}

#[test]
fn cpu_fallback_matches_gpu_thrust_err_without_ar()
{
	let steps = 1200;
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 300;
	let mut c = fz_student(0x1442, false, true);
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 145, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer");
	let fig = Some(shared(RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), steps));
	assert_track_parity(&c, &episodes(fig), steps, "fz_err (no ar row) on fig-8 T=5.5");
}

#[test]
fn gpu_split_matches_cpu_thrust_err()
{
	let cfg = crate::ctrl40_tests::zero_yaw(track_cfg(&SPEC_RAMP_FIG8), crate::ctrl86_flag_off_pins::LAG);
	let mut c = fz_student(0x1443, true, true);
	let trs = crate::ctrl40_tests::rollouts(&mut c, &cfg, 3);
	let blank = |o: &mut crate::controller::ReplayObs| o.horiz.iter_mut().for_each(|h| h[0] += 0.3);
	crate::ctrl40_tests::check("fz_err row", crate::ctrl40_tests::parity(&fz_student(0x1443, true, true), &trs, blank));
}

#[test]
fn trainer_cpu_matches_gpu_walk_thrust_err()
{
	if ram_core::mtl::Device::system_default().is_none() || std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return;
	}
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 300;
	let run = |gpu: bool| {
		let mut c = fz_student(0x1444, true, true);
		let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 88, gpu);
		assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer run");
		let ex = c.export_cells();
		(crate::abi38_pins::cells_and_stats_digest(&c, Some(&st)), crate::abi35_tests::cells_order_digest(&ex.0, &ex.1))
	};
	assert_eq!(run(false), run(true), "GPU walk diverged from the CPU walk with fz_err");
}

/// thrust_err = false is the ABI-87 block: the arm-A layout (twin only) has the same rows and GPU
/// parameters (fz word 0) as the block the ABI-87 enable built (posi, twins). The ABI-87 digests
/// themselves are pinned by the ctrl*_flag_off_pins constants, which this ABI passes unchanged.
#[test]
fn flag_off_is_the_abi87_block()
{
	let off = fz_student(0x1445, true, false);
	let abi87 = crate::tail_extra::TailExtra::new(None, vec![ACC_Z as u32], off.num_features() - 1).unwrap();
	assert!(off.tail_extra().same_rows(&abi87) && off.tail_extra().gpu() == abi87.gpu(), "flag off moved the block");
	assert_eq!((off.tail_extra().gpu().fz, off.obs_thrust_err()), (0, false));
	let on = fz_student(0x1445, true, true);
	assert_eq!(on.num_features(), off.num_features() + 1, "fz_err adds exactly one row");
	assert!(on.obs_thrust_err());
}

/// The parity sweeps address on fz_err: the same student trained with a dead fz_err ladder (a
/// constant code) ends in different cells.
#[test]
fn parity_students_address_on_the_row()
{
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 200;
	let run = |fz: &[f32]| {
		let mut c = fz_student_with(0x144a, true, Some(fz));
		let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 87, false);
		crate::abi38_pins::cells_and_stats_digest(&c, Some(&st))
	};
	assert_ne!(run(&XT_ROWS[BPF..]), run(&FZ_DEAD), "vacuous: the fz_err row never reached an address");
}

#[test]
fn refusals()
{
	let mut no_law = crate::abi38_tests::ctbr_student(0, 10, 0x1446);
	no_law.enable_track_obs(true, true, TRACK_ROWS.to_vec()).unwrap();
	let e = no_law.enable_tail_extra(None, Vec::new(), true, XT_ROWS[BPF..].to_vec()).unwrap_err();
	assert!(e.contains("obs_tilt_ref_err"), "{e}");
	let mut no_ev = law_student(0x1447, BASE_NF + 3);
	let e = no_ev.enable_tail_extra(None, Vec::new(), true, XT_ROWS[BPF..].to_vec()).unwrap_err();
	assert!(e.contains("obs_vel_err_xy"), "{e}");
	let mut c = law_student(0x1448, BASE_NF + 7);
	c.enable_track_obs(true, true, TRACK_ROWS.to_vec()).unwrap();
	assert!(c.clone().enable_tail_extra(None, Vec::new(), true, XT_ROWS.to_vec()).is_err(), "wrong ladder length accepted");
	assert!(c.enable_tail_extra(None, Vec::new(), true, XT_ROWS[BPF..].to_vec()).is_ok(), "fz_err alone is a valid block");
}

/// A population that mixes fz_err with the same layout minus the row is refused by the GPU scorer.
#[test]
fn gpu_refuses_a_mixed_population()
{
	if ram_core::mtl::Device::system_default().is_none() || std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return;
	}
	let steps = 200;
	let (a, b) = (fz_student(0x1449, true, true), fz_student(0x1449, true, false));
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().unwrap();
	let (q0, w0) = ics();
	let s1 = episodes(Some(shared(RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), steps)));
	let sim = (DT, crate::abi38_pins::ARM, crate::abi38_pins::KT, crate::abi38_pins::INERTIA, crate::abi38_pins::G);
	let r = ev.score_with_episodes(&[&a, &b], &q0, &w0, crate::abi38_pins::EPS, steps, sim, crate::abi38_pins::KD,
		crate::ctrl86_flag_off_pins::LAG, [0.0; 3], None, None, None, None, Some(&s1));
	assert!(r.is_err_and(|e| e.contains("mixes extra tail rows")), "a mixed population must be refused");
}
