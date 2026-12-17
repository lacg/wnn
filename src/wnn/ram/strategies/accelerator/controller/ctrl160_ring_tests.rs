//! ABI 102 (CTRL-160): the Metal K-window ring holds every layout MAX_FEATURES admits at the production
//! window 4. TWTMMP (43 rows x 4 = 172 floats) was refused by the 168-float ring at its first score.

use crate::ctrl101_phase_a_tests::{episodes, shared, track_cfg, track_student, SPEC_MIX};
use crate::metal_controller::{kernel_feature_dims_ok, GPU_MAX_FEATURES, GPU_MAX_RING_FLOATS};
use crate::ref_traj::{Fig8, RefTraj};

/// The production --input-window-k.
const WINDOW: usize = 4;

#[test]
fn ring_holds_max_features_at_the_production_window()
{
	assert_eq!(GPU_MAX_RING_FLOATS, GPU_MAX_FEATURES * WINDOW);
	assert!(kernel_feature_dims_ok("t", 43, WINDOW).is_ok(), "TWTMMP's 43 rows");
	assert!(kernel_feature_dims_ok("t", GPU_MAX_FEATURES, WINDOW).is_ok());
	assert!(kernel_feature_dims_ok("t", GPU_MAX_FEATURES, WINDOW + 1).is_err());
}

/// The shader's constants are the host guard's (a guard wider than the kernel is an out-of-bounds write).
#[test]
fn shader_constants_match_the_host_guard()
{
	let src = include_str!("shaders/controller_rollout.metal");
	assert!(src.contains(&format!("constant uint MAX_FEATURES = {GPU_MAX_FEATURES}u;")));
	assert!(src.contains(&format!("constant uint MAX_RING_FLOATS = {GPU_MAX_RING_FLOATS}u;")));
}

/// The tracking student at window 4, widened to `features` rows: the two
/// horizontal-integral rows plus twins of gyro / target sources (16 twins alone stop at 42).
fn wide_student(features: usize) -> crate::controller::WnnController
{
	let mut c = track_student(0x1600, true);
	c.set_input_window_for_test(WINDOW);
	let twins = features - c.num_features() - 2;
	let sources: Vec<u32> = (0..twins).map(|i| [0u32, 1, 3, 4][i % 4]).collect();
	let mut rows = vec![-0.05f32, 0.0, 0.05, -0.05, 0.0, 0.05];
	rows.extend((0..twins).flat_map(|i| { let k = 0.5 + 0.1 * i as f32; [-k, 0.1 * k, k] }));
	c.enable_tail_extra(Some(0.99), sources, false, rows).expect("twins on");
	assert_eq!(c.num_features(), features);
	c
}

/// Past 168 floats: the newest ring slot of a 43-row student lies beyond the
/// old ring's end. CPU == GPU on fig-8 under the ctrl101 parity policy.
#[test]
fn wide_window_four_cpu_matches_gpu()
{
	let steps = 1500;
	let mut cfg = track_cfg(&SPEC_MIX);
	cfg.steps_per_episode = 400;
	let mut c = wide_student(43);
	assert!(c.num_features() * WINDOW > 168, "the old ring would have held this");
	let st = crate::dagger_train::dagger_train_inplace_with(&mut c, &cfg, [0.0; 3], 160, false);
	assert!(st.iter_cells_written.iter().sum::<usize>() > 0, "vacuous trainer");
	let fig = Some(shared(RefTraj::Fig8(Fig8::test(3.5, 0.4).unwrap()), steps));
	crate::ctrl101_metal_tests::assert_track_parity(&c, &episodes(fig), steps, "43 rows x window 4 on fig-8 T=3.5");
}
