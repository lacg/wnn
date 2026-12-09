//! ABI 87 (WNN-11 P1b): the TRAINED STUDENT's own training records — (feature vector, teacher
//! label) at every DECISION step of the DAgger student rollout — for the feature-dependence
//! tables (ram_core::feature_specialisation::DependenceTables).
//!
//! The same flight as calib_sampler::sample_student_features_rs (ABI 49): the run's training
//! episodes with the student flying (expert_drives off, no exploration), through the trainer's own
//! rollout_and_label_inner, so the features are byte-for-byte what step() thermometer-encodes and
//! the label is the bank-space label the trainer would write (CTBR: [collective dev, p, q, r]).
//! Read-only: memory is read, never written. Rows are the trainer's record set (decision steps),
//! not every physical step.

use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::calib_sampler::student_flies;
use crate::controller::WnnController;
use crate::dagger_train::{rollout_and_label_inner, AirframeRs, RewardGatedConfigPacked, TeacherBank};
use crate::imitation_probe::ImitCapture;

/// Row-major records of `num_episodes` student flights.
pub struct StudentRecords
{
	/// `rows x n_feats` feature values.
	pub features: Vec<f32>,
	/// `rows x 4` bank-space labels.
	pub labels: Vec<f32>,
	/// The episode of each row.
	pub episode: Vec<u32>,
	pub n_feats: usize,
}

pub fn sample_student_records_rs(controller: &mut WnnController, cfg: &RewardGatedConfigPacked, num_episodes: usize, seed: u64) -> StudentRecords
{
	let cfg = student_flies(cfg);
	let mut rng = SmallRng::seed_from_u64(seed);
	let af = AirframeRs::from_cfg(&cfg);
	let mut bank = TeacherBank::new(af);
	let mut sim = af.sim();
	controller.set_observer_actuator_core(sim.actuator());
	let tilt = cfg.full_tilt_deg.to_radians();
	let mut cap = ImitCapture::labelled_sampler();
	let mut episode = Vec::new();
	for ep in 0..num_episodes
	{
		if ram_core::cancel::check_cancel()
		{
			break;
		}
		let teacher = bank.get_mut(cfg.teacher_id_for(0, ep));
		let _ = rollout_and_label_inner(controller, teacher, &mut sim, &cfg, tilt, &mut rng, [0.0; 3], Some(&mut cap));
		episode.resize(cap.feats.len(), ep as u32);
	}
	flatten(cap, episode, controller.num_features())
}

fn flatten(cap: ImitCapture, episode: Vec<u32>, n_feats: usize) -> StudentRecords
{
	StudentRecords {
		features: cap.feats.into_iter().flatten().collect(),
		labels: cap.label.into_iter().flatten().collect(),
		episode,
		n_feats,
	}
}
