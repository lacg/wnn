//! CTRL-175 (ABI 116): the cross-simulator plants fly the SAME episodes on the CPU twin (xp_cpu.rs) and on Metal
//! (xp_gpu.rs), BIT FOR BIT: every score, tracking sink, fail / literature sum, terminal truth and altitude
//! sum of every episode, on hold and on the figure-8, for OUR plant (with and without the H2 rescale), arm A
//! and both arm-B loops; several units merged in one dispatch == each unit alone; and the CPU twin on OUR plant
//! == the CTRL-172 step API (which is pinned to the production scorers).

use std::sync::Arc;

use crate::abi38_pins::{ics, ARM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::ctrl173_strict_fp_tests::{all_weather, allin_episodes};
use crate::ctrl86_flag_off_pins::{l2b_cfg, trained_on, Spelling, LAG};
use crate::episode_arm::DistSpec;
use crate::flight_stack_batch::FlightStackBatch;
use crate::flight_stack_shared::StackShared;
use crate::metal_controller::ControllerRolloutEvaluator;
use crate::plant_rescale::PlantRescale;
use crate::xp_cpu::fly_cpu;
use crate::xp_episode::XpEpisode;
use crate::xp_gpu::fly_gpu;
use crate::xp_merge::XpUnit;
use crate::xplant_kind::XPlantKind;

const STEPS: usize = 2500;
/// (mass kg, motor lag s) the draws are relative to.
const NOMINAL: (f64, f64) = (0.0393, LAG as f64);
const H2: PlantRescale =
	PlantRescale { mass: 1.1, inertia: [1.5, 1.6, 1.4], thrust: 0.95, k_drag: 0.97, lag_up: 0.9, lag_down: 1.7, rotor_drag: 1.3 };

pub(crate) fn kinds() -> [XPlantKind; 5]
{
	[XPlantKind::Home(None), XPlantKind::Home(Some(H2)), XPlantKind::Rotor, XPlantKind::Rate, XPlantKind::RateShipped]
}

/// One "TEST unit": the all-in episodes under their own weather seed, wear and torque bias.
pub(crate) fn unit(c: &WnnController, track: bool, seed: u64, steps: usize) -> Arc<StackShared>
{
	let d = all_weather(seed);
	let k = (seed % 7) as f32 * 0.004;
	let spec = DistSpec {
		tau_bias: [d.tau_bias[0] * (1.0 + k), d.tau_bias[1], d.tau_bias[2]],
		gust_sigma: d.gust_sigma,
		gust_tau_c: d.gust_tau_c,
		motor_asym: [1.0 - k, 0.98 + k, 1.0, 0.97],
		gyro_sigma: d.gyro_sigma,
		gyro_bias_walk: d.gyro_bias_walk,
		accel_sigma: d.accel_sigma,
		dropout_prob: d.dropout_prob,
		dropout_len_steps: d.dropout_len_steps,
		obs_delay_steps: d.obs_delay_steps,
		torque_scale_jitter: d.torque_scale_jitter,
	};
	let (q0, w0) = ics();
	let mut s1 = allin_episodes(track, steps);
	s1.mass.iter_mut().for_each(|m| *m *= 1.0 + k);
	// Start altitudes that do not survive the foreign world's lift ((z + 10) - 10) unrounded, so step 0 is tested.
	s1.init_z.iter_mut().enumerate().for_each(|(e, z)| *z += 0.012_345_67 * (e as f32 + 1.3) + k);
	let parts = crate::cpu_score::wnn_stack_parts(c.clone(), 0, &q0, &w0, EPS, steps, DT, [ARM, KT, KD], INERTIA, G, LAG, [0.0; 3], Some(spec), seed, Some(s1));
	Arc::new(StackShared::from_wnn(parts).unwrap())
}

/// Every float of an episode as bits (NaN == NaN).
pub(crate) fn bits(e: &XpEpisode) -> Vec<u64>
{
	let f64s = e.score.iter().chain(&e.sink).chain(&e.fail).chain(&e.lit).chain(std::iter::once(&e.alt_steady)).map(|v| v.to_bits());
	f64s.chain(e.terminal.iter().map(|v| v.to_bits() as u64)).collect()
}

pub(crate) fn assert_same(what: &str, a: &[XpEpisode], b: &[XpEpisode])
{
	assert_eq!(a.len(), b.len(), "{what}: episodes");
	let bad: Vec<usize> = (0..a.len()).filter(|&i| bits(&a[i]) != bits(&b[i])).collect();
	assert!(bad.is_empty(), "{what}: {} of {} episodes differ, first {}:\n{:?}\n{:?}", bad.len(), a.len(), bad[0], a[bad[0]], b[bad[0]]);
}

pub(crate) fn gpu() -> Option<ControllerRolloutEvaluator>
{
	if std::env::var("WNN_SKIP_GPU_TESTS").is_ok() { None } else { ControllerRolloutEvaluator::new().map_err(|e| panic!("{e}")).ok() }
}

/// Three merged units on `kind`: CPU twin == Metal.
pub(crate) fn twin(c: &WnnController, name: &str, track: bool, steps: usize)
{
	let Some(ev) = gpu()
	else
	{
		return;
	};
	let shared: Vec<Arc<StackShared>> = [777u64, 779, 4001].iter().map(|s| unit(c, track, *s, steps)).collect();
	let units: Vec<XpUnit<'_>> = shared.iter().map(|s| XpUnit { shared: s, nominal: NOMINAL }).collect();
	assert_eq!(crate::xp_merge::groups(&units).unwrap(), vec![0..3], "the units share one dispatch");
	for kind in kinds()
	{
		let got = fly_gpu(&ev, &units, kind, 17).expect("gpu");
		for (i, s) in shared.iter().enumerate()
		{
			let want = fly_cpu(s, kind, NOMINAL).expect("cpu");
			let long = want.iter().filter(|e| e.score[6] as usize == steps).count();
			let what = format!("{name} {} {kind:?} unit {i}", if track { "fig-8" } else { "hold" });
			eprintln!("[ctrl175] {what}: {long}/{} full-length", want.len());
			assert_same(&what, &want, &got[i]);
		}
	}
}

pub(crate) fn student() -> WnnController
{
	trained_on(&l2b_cfg(4, Spelling::Legacy)).0
}

#[test]
fn cpu_fallback_matches_gpu_ctrl175_hold_bit_identical()
{
	twin(&student(), "wnn", false, STEPS);
}

#[test]
fn cpu_fallback_matches_gpu_ctrl175_track_bit_identical()
{
	twin(&student(), "wnn", true, STEPS);
}

/// A unit's episodes do not depend on what else is in the dispatch, nor on the chunk.
#[test]
fn ctrl175_merged_units_equal_solo_dispatches()
{
	let Some(ev) = gpu()
	else
	{
		return;
	};
	let c = student();
	let shared: Vec<Arc<StackShared>> = [777u64, 779].iter().map(|s| unit(&c, true, *s, 900)).collect();
	let units: Vec<XpUnit<'_>> = shared.iter().map(|s| XpUnit { shared: s, nominal: NOMINAL }).collect();
	for kind in kinds()
	{
		let both = fly_gpu(&ev, &units, kind, 1000).unwrap();
		for i in 0..2
		{
			assert_same("merged vs solo", &fly_gpu(&ev, &units[i..i + 1], kind, 5).unwrap()[0], &both[i]);
		}
	}
}

/// The CPU twin on OUR plant == the CTRL-172 step API on the same episodes (itself pinned to the scorers).
#[test]
fn ctrl175_cpu_home_equals_the_flight_stack()
{
	let c = student();
	for track in [false, true]
	{
		let s = unit(&c, track, 777, 900);
		let mut fs = FlightStackBatch::from_arc(s.clone());
		fs.reset_core(&(0..EPS).collect::<Vec<_>>(), false).unwrap();
		let mut plant = fs.home_plant_core();
		while !fs.done_core().iter().all(|d| *d)
		{
			let u = fs.act_core(&plant.truth_core()).unwrap();
			plant.step_core(&u).unwrap();
		}
		let want = fs.take_scores();
		let got: Vec<f64> = fly_cpu(&s, XPlantKind::Home(None), NOMINAL).unwrap().iter().enumerate().flat_map(|(i, e)| std::iter::once(i as f64).chain(e.score)).collect();
		assert_eq!(want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), got.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
	}
}
