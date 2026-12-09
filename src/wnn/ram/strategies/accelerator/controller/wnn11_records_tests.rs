//! ABI 87 (WNN-11 P1b): the student's labelled training records (student_records.rs) on the
//! rf_c200_dres runtime surface (the ctrl49 pins' student and plant).

use crate::abi38_pins::cells_and_stats_digest;
use crate::abi38_tests::l4c_cfg;
use crate::calib_sampler::sample_student_features_rs;
use crate::dagger_train::RewardGatedConfigPacked;
use crate::scorer_chunk_tests::dres_student;
use crate::student_records::sample_student_records_rs;

const EPS: usize = 3;
const STEPS: usize = 300;
const AR: usize = 10;

fn dres_reference_cfg() -> RewardGatedConfigPacked
{
	let mut cfg = l4c_cfg(0.20, 4);
	cfg.imu_specific_force = true;
	cfg.rotor_drag = 0.78;
	cfg.expert_drives = true;
	cfg.steps_per_episode = STEPS;
	cfg
}

#[test]
fn records_are_the_decision_steps_with_a_label_each_and_never_write()
{
	let c = dres_student();
	let cfg = dres_reference_cfg();
	let before = cells_and_stats_digest(&c, None);
	let mut a = c.clone();
	let r = sample_student_records_rs(&mut a, &cfg, EPS, 0x87);
	assert_eq!(cells_and_stats_digest(&a, None), before, "the recorder wrote cells");
	let rows = r.episode.len();
	assert_eq!(r.n_feats, c.num_features());
	assert_eq!(r.features.len(), rows * r.n_feats);
	assert_eq!(r.labels.len(), rows * 4);
	assert!(rows > 0 && rows <= EPS * STEPS.div_ceil(AR), "decision steps only: {rows} rows for {EPS}x{STEPS} at ar {AR}");
	assert!(r.episode.windows(2).all(|w| w[0] <= w[1]) && *r.episode.last().unwrap() < EPS as u32);
	assert!(r.labels.iter().all(|v| v.is_finite()) && r.labels.iter().any(|&v| v != 0.0), "a real teacher label");
	let mut b = c.clone();
	let again = sample_student_records_rs(&mut b, &cfg, EPS, 0x87);
	assert_eq!((again.features, again.labels, again.episode), (r.features, r.labels, r.episode), "deterministic in its seed");
}

/// The same flight as the ABI-49 student sampler: every recorded feature row is one of the
/// sampler's physical-step rows (the decision subset), in order.
#[test]
fn records_are_a_subset_of_the_student_sampler_rows()
{
	let c = dres_student();
	let cfg = dres_reference_cfg();
	let cols = sample_student_features_rs(&mut c.clone(), &cfg, EPS, 0x87);
	let r = sample_student_records_rs(&mut c.clone(), &cfg, EPS, 0x87);
	let nf = r.n_feats;
	let all: Vec<Vec<f32>> = (0..cols[0].len()).map(|i| (0..nf).map(|f| cols[f][i]).collect()).collect();
	let mut at = 0;
	for row in r.features.chunks(nf)
	{
		at += all[at..].iter().position(|x| x.as_slice() == row).expect("a record row the sampler never flew") + 1;
	}
}
