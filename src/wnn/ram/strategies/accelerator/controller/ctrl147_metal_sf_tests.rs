//! CTRL-147 (ABI 91): the SimpleFlight return on Metal (FC_SF_REWARD(15)).
//!
//!   (a) MEASUREMENT ONLY: score_with_sf's aggregate rows and episode rows (incl. the 7 tracking
//!       floats) are score_with_episodes' bit for bit, on the figure-8 and on the hold;
//!   (b) EXACT, kernel half: each Metal episode pays exactly the decisions flown before its own D7
//!       loss (the kernel's tracking sink crash step — the same f32 e3 and 1 m rule) or all of them,
//!       and never more than the reward's maximum per decision;
//!   (c) CPU vs Metal: the two scorers fly different f32 flights (fast-math, Metal transcendentals),
//!       so the per-controller returns agree to the flights' own parity (relative 2 %, decisions
//!       within one decision per episode per crash-step drift).

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::ctrl101_phase_a_tests::{episodes, LEAD};
use crate::ctrl101_track_trace_tests::trained_student;
use crate::ctrl147_flag_off_pins::decisions_before;
use crate::ctrl86_flag_off_pins::LAG;
use crate::ref_table::{RefTable, ScorerRef, TRACK_SINK};
use crate::ref_traj::{Fig8, RefTraj};
use crate::sf_reward::{SfSum, SF_RESET_THRES_M};
use crate::stage1::Stage1Cfg;

const STEPS: usize = 1500;

fn bits(v: &[f64]) -> Vec<u64>
{
	v.iter().map(|x| x.to_bits()).collect()
}

pub(crate) fn gpu_ok() -> bool
{
	std::env::var("WNN_SKIP_GPU_TESTS").is_err() && ram_core::mtl::Device::system_default().is_some()
}

pub(crate) fn fig8(crash_m: f64) -> Stage1Cfg
{
	let flat = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 0.4).unwrap()), STEPS, DT as f64, LEAD).flat();
	episodes(Some(ScorerRef::from_kwargs(&flat, false, EPS, STEPS, LEAD, 400, crash_m).unwrap()))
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

/// The pool: the tracking student (loses track late) and the hold-trained T0 control, two seeds.
fn pool() -> Vec<(WnnController, u64)>
{
	let (t0, _) = crate::ctrl86_flag_off_pins::trained_on(&crate::ctrl86_flag_off_pins::l2b_cfg(4, crate::ctrl86_flag_off_pins::Spelling::Legacy));
	let tr = trained_student();
	vec![(tr.clone(), 777), (tr, 778), (t0, 779)]
}

/// The figure-8, and the hold for a controller without tracking rows (Metal refuses a tracking-row
/// controller on the hold: it would read zeros where the CPU reads rows).
fn stages(c: &WnnController) -> Vec<Stage1Cfg>
{
	if c.track_obs().any() { vec![fig8(1.0)] } else { vec![fig8(1.0), episodes(None)] }
}

#[allow(clippy::type_complexity)]
pub(crate) fn gpu(c: &[&WnnController], s1: &Stage1Cfg, seed: u64, sf: bool) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<[f64; 3]>, Vec<[f64; 4]>)
{
	let ev = crate::metal_controller::ControllerRolloutEvaluator::new().expect("evaluator");
	let (q0, w0) = ics();
	let sim = (DT, ARM, KT, INERTIA, G);
	if sf
	{
		return ev.score_with_sf(c, &q0, &w0, EPS, STEPS, sim, KD, LAG, [0.0; 3], Some(dist(seed)), Some(s1)).expect("gpu sf score");
	}
	let (rows, eps) = ev.score_with_episodes(c, &q0, &w0, EPS, STEPS, sim, KD, LAG, [0.0; 3], Some(dist(seed)), None, None, None, Some(s1)).expect("gpu score");
	(rows, eps, Vec::new(), Vec::new())
}

pub(crate) fn cpu_sf(c: &WnnController, s1: &Stage1Cfg, seed: u64) -> [f64; 3]
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	let mut acc = SfSum::new(SF_RESET_THRES_M);
	crate::cpu_score::rollout_one_sf(
		&mut cc, &q0, &w0, EPS, STEPS, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, seed,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None, None, None, None, Some(&mut acc), None,
		None,
	);
	acc.flat()
}

/// (a) + (b) on the Metal scorer.
#[test]
fn ctrl147_metal_sf_measurement_only_and_kernel_half_exact()
{
	if !gpu_ok()
	{
		return;
	}
	let mut crashed = 0usize;
	for (c, seed) in pool()
	{
		let refs = [&c];
		for s1 in stages(&c)
		{
			let (r0, e0, _, _) = gpu(&refs, &s1, seed, false);
			let (r1, e1, sums, per_ep) = gpu(&refs, &s1, seed, true);
			assert_eq!(bits(&r0[0]), bits(&r1[0]), "FC_SF_REWARD moved the aggregate row");
			assert_eq!(e0.len(), e1.len());
			for (a, b) in e0.iter().zip(&e1)
			{
				assert_eq!(bits(a), bits(b), "FC_SF_REWARD moved an episode row");
			}
			assert_eq!(per_ep.len(), EPS);
			let s = sums[0];
			assert_eq!(s[2], EPS as f64);
			assert!(s[0].is_finite() && s[0] > 0.0 && s[1] > 0.0, "seed {seed}: vacuous return {s:?}");
			let ar = c.action_repeat_n();
			for (row, sf) in e1.iter().zip(&per_ep)
			{
				assert_eq!((row[0], row[1]), (sf[0], sf[1]), "the sf rows are not in the episode rows' order");
				assert!(sf[2] <= 12.0 * sf[3] + 1e-3, "an episode paid more than the reward's maximum: {sf:?}");
				if s1.track.is_some()
				{
					let k = &row[row.len() - TRACK_SINK..];
					crashed += (k[4] == 1.0) as usize;
					assert_eq!(sf[3], decisions_before(k[4] == 1.0, k[5], STEPS, ar), "seed {seed} episode {row:?}: decisions paid vs its own D7 crash step");
				}
			}
		}
	}
	assert!(crashed > 0, "vacuous: no Metal episode lost track");
}

/// (c) CPU vs Metal SimpleFlight returns.
#[test]
fn cpu_fallback_matches_gpu_sf_return()
{
	if !gpu_ok()
	{
		return;
	}
	let mut worst = 0.0f64;
	for (c, seed) in pool()
	{
		for s1 in stages(&c)
		{
			let cpu = cpu_sf(&c, &s1, seed);
			let (_, _, sums, _) = gpu(&[&c], &s1, seed, true);
			let g = sums[0];
			assert_eq!(cpu[2], g[2]);
			let rel = (cpu[0] - g[0]).abs() / cpu[0].abs().max(1.0);
			worst = worst.max(rel);
			// CTRL-173 (ABI 113): bit-identical (strict FP + det exp; was rel ≤ 0.02, decisions ± EPS).
			assert_eq!(cpu[0].to_bits(), g[0].to_bits(), "seed {seed}: return cpu {} gpu {} (rel {rel:.4})", cpu[0], g[0]);
			assert_eq!(cpu[1].to_bits(), g[1].to_bits(), "seed {seed}: decisions cpu {} gpu {}", cpu[1], g[1]);
		}
	}
	eprintln!("[ctrl147-sf-parity] worst relative |Δ return| {worst:.2e}");
}
