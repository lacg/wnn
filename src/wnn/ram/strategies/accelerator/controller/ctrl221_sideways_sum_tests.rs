//! CTRL-221: the rows e_x_i / e_y_i as the plain bounded sum of the measured sideways position error (tail_extra.rs, obs_pos_err_xy_i = −bound).
//!
//!   * the rows after a rollout = that sum recomputed from the MEASURED errors the student was fed (position sensor on), the wait included;
//!   * CPU scorer == Metal scorer, Metal train / record replay == the CPU split, GPU walk == CPU walk, on flights where the sum is free, waits
//!     at the tilt limit, and stands at its bound;
//!   * the same dt, limit rule and bound as the classical rows' sum (sideways_integral.rs);
//!   * the leaky average keeps its own numbers.

use crate::abi38_pins::DT;
use crate::controller::WnnController;
use crate::ctrl101_metal_tests::assert_track_parity;
use crate::ctrl101_phase_a_tests::{episodes, shared, track_cfg, SPEC_MIX, SPEC_RAMP_FIG8, TRACK_ROWS};
use crate::dagger_train::RewardGatedConfigPacked;
use crate::pos_sensor::PosSensorSpec;
use crate::ref_traj::{Fig8, RefTraj};
use crate::sideways_integral::{at_tilt_limit, bounded_add};
use crate::tilt_ref_err::TiltRefErr;
use rand::{Rng, SeedableRng};

const BPF: usize = 3;
/// abi38_pins::prod_student's layout, the bias pair, ev and ar.
const BASE_NF: usize = 22;
const SUM_AT: usize = BASE_NF + 2 + 4;
const NF: usize = SUM_AT + 2;
/// m·s: far out of reach, and so near that a short flight stands at it.
const FREE: f32 = 50.0;
const TIGHT: f32 = 0.02;
/// The outer cuts lie past TIGHT: the bound shows in what the neurons read.
const SUM_CUTS: [f32; BPF] = [-0.03, 0.0, 0.03];
/// The lab mocap (ctrl100_pos_sensor_tests::MOCAP): noise, 10 ms delay, 100 Hz.
const MOCAP: [f32; 11] = [0.001, 0.01, 0.001, 0.01, 10.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.07];

/// The student's tilt law at `max_tilt` rad on the trainer's position loop.
fn law(max_tilt: f32) -> [f32; 4]
{
	let cfg = cfg_with(max_tilt);
	[cfg.af_gravity, cfg.pos_omega, cfg.pos_zeta, cfg.pos_max_tilt_rad]
}

fn cfg_with(max_tilt: f32) -> RewardGatedConfigPacked
{
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.pos_max_tilt_rad = max_tilt;
	cfg.pos_sensor = PosSensorSpec::from_kwarg(Some(&MOCAP), DT).unwrap();
	cfg.validate_pos_sensor().expect("a sensor host");
	cfg
}

/// A CTBR student with the hint's tilt law whose every even output bit reads one of the two sum rows. `posi` as the constructor takes it.
fn student(seed: u64, posi: f32, max_tilt: f32) -> WnnController
{
	let (levels, obpn) = (8usize, 10usize);
	let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
	let thresholds: Vec<f32> = (0..BASE_NF * BPF).map(|_| rng.gen_range(-0.4f32..0.4)).collect();
	let oconn: Vec<i64> = (0..4 * levels * obpn)
		.map(|k| if k % 2 == 0 { (SUM_AT * BPF + rng.gen_range(0..2 * BPF)) as i64 } else { rng.gen_range(0..BASE_NF * BPF) as i64 })
		.collect();
	let mut c = WnnController::new_core(
		4, levels, BPF, 2, 0, 0, obpn, thresholds, Vec::new(), oconn,
		true, 0.1, 0.95, 1.0,
		false, false, true, true, false, false, true, true,
		0.99, 1.0, DT, false, 10,
		ram_core::neuron_memory::BINARY, Some(ram_core::bank_decode::DECODE_ANTAGONIST), None, 0.05, false, 0.30,
		true, true, true, true, true, false, 1,
	)
	.expect("sum student");
	c.enable_ctbr(crate::abi38_tests::spec()).expect("ctbr");
	c.enable_att_estimator(2.0, 0.1).expect("estimator");
	c.enable_att_bias_pred([-0.004f32, 0.0, 0.004].repeat(2)).expect("bias pair");
	let l = law(max_tilt);
	c.enable_tilt_ref_err(l[0], l[1], l[2], l[3]).expect("tilt law");
	c.enable_track_obs(true, true, TRACK_ROWS.to_vec()).expect("track rows");
	c.enable_tail_extra(Some(posi), Vec::new(), false, SUM_CUTS.repeat(2)).expect("the sum");
	assert_eq!(c.num_features(), NF);
	c
}

const WIDE: f32 = 0.7;
/// About 0.6 deg: the law stands at it for a good part of a flight.
const NARROW: f32 = 0.01;

/// The cases every host is compared on: (name, bound, tilt limit).
const CASES: [(&str, f32, f32); 3] = [("free", FREE, WIDE), ("waiting", FREE, NARROW), ("at the bound", TIGHT, WIDE)];

/// The sum, recomputed from the recorded observations: (sum, steps it waited, steps it stood at the bound).
fn by_hand(horiz: &[[f32; 4]], refs: &[[f32; 4]], bound: f32, max_tilt: f32) -> ([f32; 2], usize, usize)
{
	let l = law(max_tilt);
	let hint = TiltRefErr::new(l[0], l[1], l[2], l[3]).unwrap();
	let (mut s, mut waited, mut full) = ([0.0f32; 2], 0, 0);
	for (h, r) in horiz.iter().zip(refs)
	{
		if at_tilt_limit(hint.tilt_ref_track(*h, [r[0], r[1]], Some([r[2], r[3]])), max_tilt)
		{
			waited += 1;
			continue;
		}
		s = [bounded_add(s[0], h[0], DT, bound), bounded_add(s[1], h[1], DT, bound)];
		full += (s[0].abs() == bound || s[1].abs() == bound) as usize;
	}
	(s, waited, full)
}

#[test]
fn rows_are_the_sum_of_the_measured_error()
{
	for (name, bound, max_tilt) in CASES
	{
		let mut c = student(0x2210, -bound, max_tilt);
		let trs = crate::ctrl40_tests::rollouts(&mut c, &cfg_with(max_tilt), 1);
		let (want, waited, full) = by_hand(&trs[0].horiz_obs, &trs[0].ref_obs, bound, max_tilt);
		let got = &c.last_feature_vector_ref()[SUM_AT..];
		assert_eq!([got[0].to_bits(), got[1].to_bits()], want.map(f32::to_bits), "{name}: {got:?} vs {want:?}");
		assert!(want != [0.0; 2], "{name}: vacuous, nothing was summed");
		let n = trs[0].horiz_obs.len();
		match name
		{
			"waiting" => assert!(waited > 0 && waited < n, "vacuous: waited {waited} of {n}"),
			"at the bound" => assert!(full > 0, "vacuous: never at the bound"),
			_ => assert_eq!((waited, full), (0, 0), "{name}"),
		}
	}
}

/// The host feeds pos_obs: with the sensor's noise off the sum is another number.
#[test]
fn the_sum_reads_the_position_sensor()
{
	let run = |sensor: bool| {
		let mut cfg = cfg_with(WIDE);
		cfg.pos_sensor = cfg.pos_sensor.filter(|_| sensor);
		let mut c = student(0x2211, -FREE, WIDE);
		crate::ctrl40_tests::rollouts(&mut c, &cfg, 1);
		c.last_feature_vector_ref()[SUM_AT..].to_vec()
	};
	assert_ne!(run(true), run(false));
}

#[test]
fn a_new_flight_starts_at_zero()
{
	let mut c = student(0x2212, -FREE, WIDE);
	crate::ctrl40_tests::rollouts(&mut c, &cfg_with(WIDE), 1);
	assert_ne!(c.last_feature_vector_ref()[SUM_AT..], [0.0; 2]);
	c.reset(0.0);
	c.seed_att_estimator([1.0, 0.0, 0.0, 0.0]);
	c.set_horizontal_obs(0.0, 0.0, 0.0, 0.0);
	let f = c.compute_features([0.0; 3], [0.0, 0.0, 9.81], [0.0; 3]);
	assert_eq!(f[SUM_AT..], [0.0; 2]);
}

#[test]
fn cpu_scorer_matches_gpu()
{
	let steps = 1500;
	for (i, (name, bound, max_tilt)) in CASES.into_iter().enumerate()
	{
		let mut cfg = cfg_with(max_tilt);
		cfg.steps_per_episode = 400;
		let mut c = student(0x2213 + i as u64, -bound, max_tilt);
		let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 221, false);
		assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer");
		let fig = shared(RefTraj::Fig8(Fig8::test(3.5, 0.4).unwrap()), steps);
		let mut s1 = episodes(Some(fig));
		s1.pos_sensor = PosSensorSpec::from_kwarg(Some(&MOCAP), DT).unwrap();
		let (on, _) = assert_track_parity(&c, &s1, steps, &format!("sum {name}"));
		let mut other = student(0x2213 + i as u64, match name { "free" => -TIGHT, "waiting" => 0.5, _ => -FREE }, max_tilt);
		let wide = |v: Vec<(usize, u64, u8)>| v.into_iter().map(|(n, a, x)| (n, a as i128, x)).collect();
		let (state, output) = c.export_cells();
		other.load_cells(wide(state), wide(output)).expect("the same memory");
		assert_ne!(on, crate::ctrl101_metal_tests::cpu_with_sink(&other, &s1, steps).0, "vacuous: {name}, the flights do not read the sum");
	}
}

#[test]
fn gpu_split_matches_cpu()
{
	for (i, (name, bound, max_tilt)) in CASES.into_iter().enumerate()
	{
		let mut cfg = crate::ctrl40_tests::zero_yaw(track_cfg(&SPEC_RAMP_FIG8), crate::ctrl86_flag_off_pins::LAG);
		cfg.pos_max_tilt_rad = max_tilt;
		let mut c = student(0x2217 + i as u64, -bound, max_tilt);
		let trs = crate::ctrl40_tests::rollouts(&mut c, &cfg, 3);
		let blank = |o: &mut crate::controller::ReplayObs| o.horiz.iter_mut().for_each(|h| h[0] += 0.3);
		crate::ctrl40_tests::check(name, crate::ctrl40_tests::parity(&student(0x2217 + i as u64, -bound, max_tilt), &trs, blank));
	}
}

#[test]
fn trainer_cpu_matches_gpu_walk()
{
	if ram_core::mtl::Device::system_default().is_none() || std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return;
	}
	for (name, bound, max_tilt) in CASES
	{
		let mut cfg = cfg_with(max_tilt);
		cfg.steps_per_episode = 300;
		let run = |gpu: bool| {
			let mut c = student(0x221a, -bound, max_tilt);
			let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 86, gpu);
			assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer run");
			let ex = c.export_cells();
			(crate::abi38_pins::cells_and_stats_digest(&c, Some(&st)), crate::abi35_tests::cells_order_digest(&ex.0, &ex.1))
		};
		assert_eq!(run(false), run(true), "{name}: GPU walk diverged from the CPU walk");
	}
}

#[test]
fn the_getter_gives_the_constructors_number_and_a_leak_stays_a_leak()
{
	assert_eq!(student(1, -2.5, WIDE).obs_pos_err_xy_i(), Some(-2.5));
	let leaky = student(1, 0.75, WIDE);
	assert_eq!((leaky.obs_pos_err_xy_i(), leaky.tail_extra().sums()), (Some(0.75), false));
	let mut c = crate::ctrl101_phase_a_tests::track_student(1, true);
	for bad in [0.0, 1.0, f32::NAN, f32::NEG_INFINITY]
	{
		assert!(c.enable_tail_extra(Some(bad), Vec::new(), false, vec![0.0; 2 * BPF]).is_err(), "{bad} accepted");
	}
}
