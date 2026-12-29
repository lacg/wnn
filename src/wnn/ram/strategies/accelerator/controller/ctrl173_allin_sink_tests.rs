//! CTRL-173 (ABI 114): the ALL-IN record is byte-identical whichever device scored it.
//!
//! The all-in summary (control_bench/scoring/long_score.py `_wnn_row`) reads ONE scorer call: the
//! 20-metric row, the per-episode err tail (episode_errs), the per-axis split (axis_out), the
//! track-fail verdict (fail_out) and the literature record (lit_out). This scores the same student on
//! the same episodes through the CPU scorer (cpu_score::rollout_one_sf, every sink armed) and the Metal
//! scorer (score_with_allin, FC_ALLIN) and asserts every one of those floats is the same bit pattern
//! (NaN = NaN: the fed-yaw columns are NaN for an unanchored student on both devices).

use crate::abi38_pins::{ARM, DT, G, INERTIA, KD, KT};
use crate::allin_sinks::AllinSinks;
use crate::axis_split::{AxisAcc, HoldPolicy};
use crate::controller::WnnController;
use crate::ctrl173_strict_fp_tests::{all_weather, allin_episodes, Fixture};
use crate::ctrl86_flag_off_pins::{l2b_cfg, trained_on, Spelling};
use crate::episode_tail::{per_genome_from_episode_rows, EpisodeErrSink};
use crate::metal_controller::ControllerRolloutEvaluator;
use crate::track_fail::{TrackFailAcc, TRACK_FAIL_M};

const STEPS: usize = 2000;
const CAP_DEG: f64 = 8.0;

/// Everything the all-in summary reads off one scorer call.
#[derive(Debug)]
struct AllinRecord
{
	row: Vec<f64>,
	tail: Vec<f64>,
	axes: [f64; 14],
	fail: [f64; 2],
	lit: [f64; 4],
	tilts: Vec<f64>,
}

impl AllinRecord
{
	/// The record as bit patterns, NaN canonical (its payload is not a measurement).
	fn bits(&self) -> Vec<u64>
	{
		let canon = |v: &f64| if v.is_nan() { f64::NAN.to_bits() } else { v.to_bits() };
		self.row.iter().chain(&self.tail).chain(&self.axes).chain(&self.fail).chain(&self.lit).chain(&self.tilts).map(canon).collect()
	}
}

fn cpu_record(c: &WnnController, f: &Fixture, fail_m: f64) -> AllinRecord
{
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let d = &f.d;
	let mut axes = AxisAcc::default();
	let mut tail = EpisodeErrSink::new(CAP_DEG);
	let mut fail = TrackFailAcc::new(fail_m);
	let row = crate::cpu_score::rollout_one_sf(
		&mut cc, &f.q0, &f.w0, f.eps, f.steps, DT, ARM, KT, KD, INERTIA, G, f.lag, [0.0; 3],
		true, d.tau_bias, d.gust_sigma, d.gust_tau_c, d.motor_asym, d.gyro_sigma, d.gyro_bias_walk, d.accel_sigma, d.seed,
		d.dropout_prob, d.dropout_len_steps, d.obs_delay_steps, d.torque_scale_jitter,
		levels, 4, None, None, None, 1.0, 0.4, None, Some(&f.s1), Some(&mut axes), Some(&mut tail), None, None, Some(&mut fail), None,
		None, None,
	);
	AllinRecord {
		row: row.to_vec(),
		tail: tail.row_tail()[1..].to_vec(),
		axes: axes.split(HoldPolicy::FallbackWhole).flat(),
		fail: fail.flat(),
		lit: fail.lit_flat(),
		tilts: fail.tilts_deg().to_vec(),
	}
}

fn gpu_record(c: &WnnController, f: &Fixture, fail_m: f64) -> Option<AllinRecord>
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return None;
	}
	let ev = ControllerRolloutEvaluator::new().ok()?;
	let mut ain = AllinSinks::new(fail_m);
	let (rows, eps) = ev
		.score_with_allin(&[c], &f.q0, &f.w0, f.eps, f.steps, (DT, ARM, KT, INERTIA, G), KD, f.lag, [0.0; 3], Some(f.d), None, None, None, Some(&f.s1), &mut ain)
		.expect("gpu score");
	Some(AllinRecord {
		row: rows[0].clone(),
		tail: per_genome_from_episode_rows(&eps, 1, CAP_DEG).remove(0),
		axes: ain.axis_flat(0),
		fail: ain.fail_flat(0),
		lit: ain.lit_flat(0),
		tilts: ain.tilts_deg(0).to_vec(),
	})
}

/// At the literature's 1 m (these short fixtures lose most episodes) and at a radius no episode
/// leaves, so the succ sums (n_succ, tilt_succ, pos_succ) are compared non-zero too.
fn assert_allin_identical(name: &str, c: &WnnController, f: &Fixture)
{
	for fail_m in [TRACK_FAIL_M, 1.0e3]
	{
		let cpu = cpu_record(c, f, fail_m);
		let Some(gpu) = gpu_record(c, f, fail_m)
		else
		{
			return;
		};
		assert_eq!(cpu.tail.len(), f.eps, "{name}: CPU episode tail length");
		assert_eq!(cpu.tilts.len(), f.eps, "{name}: one tilt per episode");
		assert!((cpu.tilts.iter().sum::<f64>() - cpu.lit[1].to_degrees()).abs() < 1e-9, "{name}: the tilts are lit_out's own");
		assert_eq!(cpu.bits(), gpu.bits(), "{name} fail_m {fail_m}: the all-in record differs\n CPU {cpu:?}\n GPU {gpu:?}");
		eprintln!("[ctrl173] {name} fail_m {fail_m}: all-in record bit-identical (row {}, tail {}, axes 14, fail 2, lit 4); fail {:?}, lit {:?}",
			cpu.row.len(), cpu.tail.len(), cpu.fail, cpu.lit);
	}
}

/// Hold and tracking, all-in shaped, two weather seeds on hold.
#[test]
fn cpu_fallback_matches_gpu_ctrl173_allin_record_byte_identical()
{
	let c = trained_on(&l2b_cfg(4, Spelling::Legacy)).0;
	for seed in [777u64, 779]
	{
		assert_allin_identical(&format!("allin hold s{seed}"), &c, &Fixture::abi38(allin_episodes(false, STEPS), all_weather(seed), STEPS));
	}
	assert_allin_identical("allin track", &c, &Fixture::abi38(allin_episodes(true, STEPS), all_weather(781), STEPS));
}

/// The CTRL-54 students (the Mahony estimator on / off, action repeat 1 / 10).
#[test]
fn cpu_fallback_matches_gpu_ctrl173_allin_record_ctrl54_students()
{
	use crate::ctrl54_e2e_parity_tests as c54;
	let (q0, w0) = c54::initial_conditions();
	let f = Fixture { q0, w0, eps: c54::N_EPS, steps: STEPS, lag: c54::LAG, s1: c54::stage2_wide(), d: c54::weather() };
	for case in &c54::CASES
	{
		let name = format!("ctrl54 sn{} ar{} est{}", case.sn, case.action_repeat, case.estimator);
		assert_allin_identical(&name, &c54::trained(case), &f);
	}
}

/// The all-in sinks are measurement only: arming them moves no Metal row.
#[test]
fn ctrl173_allin_sinks_are_measurement_only()
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok()
	{
		return;
	}
	let Ok(ev) = ControllerRolloutEvaluator::new()
	else
	{
		return;
	};
	let c = trained_on(&l2b_cfg(4, Spelling::Legacy)).0;
	let f = Fixture::abi38(allin_episodes(false, 600), all_weather(785), 600);
	let sim = (DT, ARM, KT, INERTIA, G);
	let off = ev.score_with_episodes(&[&c], &f.q0, &f.w0, f.eps, 600, sim, KD, f.lag, [0.0; 3], Some(f.d), None, None, None, Some(&f.s1)).expect("gpu");
	let mut ain = AllinSinks::new(TRACK_FAIL_M);
	let on = ev.score_with_allin(&[&c], &f.q0, &f.w0, f.eps, 600, sim, KD, f.lag, [0.0; 3], Some(f.d), None, None, None, Some(&f.s1), &mut ain).expect("gpu");
	let bits = |r: &(Vec<Vec<f64>>, Vec<Vec<f64>>)| -> Vec<u64> { r.0.iter().chain(r.1.iter()).flatten().map(|x| x.to_bits()).collect() };
	assert_eq!(bits(&off), bits(&on), "the all-in sinks moved a Metal row");
}
