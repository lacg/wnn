//! ABI 100 (CTRL-154 P1 + P5): the TRAINED student's imitation records on a published winner —
//! per DECISION step of the DAgger rollout (the run's training plant, the trainer's own
//! rollout_and_label_inner, cells read and never written):
//!   features, the thermometer bits step() encodes, the bank-space label the trainer records, the
//!   student's raw decode, the trainer's decode TARGET for that label (ImitCapture /
//!   WnnController::diag_targets: output_target_at's branch, refuses dagger_label_delta), the
//!   student's COMMAND (diag_command: the held setpoint, delta accumulator included), and the
//!   aliasing floor's decode (per-neuron majority target bit at each visited address over the
//!   record set itself) with its conflict-cell rate / minority fraction / mean visits.
//! `teacher_drives` = true: the teacher flies (expert_drives, the BC states); false: the student
//! flies (its OWN states, the ABI-87 student_records flight — same rows, same labels).
//! Additive and read-only; no existing path calls into it.

use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::calib_sampler::student_flies;
use crate::controller::WnnController;
use crate::dagger_train::{rollout_and_label_inner, AirframeRs, RewardGatedConfigPacked, TeacherBank};
use crate::imitation_probe::{majority_decodes, share_decodes, thermo_rows, ImitCapture};

/// Row-major records (rows x width per field).
pub struct ImitRecords
{
	pub features: Vec<f32>,
	pub thermo: Vec<u8>,
	pub label: Vec<f32>,
	pub decoded: Vec<f32>,
	pub target: Vec<f32>,
	pub command: Vec<f32>,
	pub majority: Vec<f32>,
	pub episode: Vec<u32>,
	pub n_feats: usize,
	pub n_bits: usize,
	/// (conflict-cell rate, minority-sample fraction, mean visits per visited cell).
	pub tallies: (f64, f64, f64),
	/// ABI 101 (CTRL-156): per requested vote share (percent), the one-round tally's decode [rows x 4].
	pub shares: Vec<(u32, Vec<f32>)>,
}

/// The flight config: the student flies (student_flies) or the teacher drives (exploration off).
pub(crate) fn flight_cfg(cfg: &RewardGatedConfigPacked, teacher_drives: bool) -> RewardGatedConfigPacked
{
	let mut c = student_flies(cfg);
	c.expert_drives = teacher_drives;
	c
}

/// Fly `num_episodes` and capture every decision step with addresses + target bits.
fn capture(controller: &mut WnnController, cfg: &RewardGatedConfigPacked, num_episodes: usize, seed: u64) -> (ImitCapture, Vec<u32>)
{
	let mut rng = SmallRng::seed_from_u64(seed);
	let af = AirframeRs::from_cfg(cfg);
	let mut bank = TeacherBank::new(af);
	let mut sim = af.sim();
	controller.set_observer_actuator_core(sim.actuator());
	let tilt = cfg.full_tilt_deg.to_radians();
	let mut cap = ImitCapture::new(false, true);
	let mut episode = Vec::new();
	for ep in 0..num_episodes
	{
		if ram_core::cancel::check_cancel()
		{
			break;
		}
		let teacher = bank.get_mut(cfg.teacher_id_for(0, ep));
		let _ = rollout_and_label_inner(controller, teacher, &mut sim, cfg, tilt, &mut rng, [0.0; 3], Some(&mut cap));
		episode.resize(cap.feats.len(), ep as u32);
	}
	(cap, episode)
}

pub fn sample_imitation_records_rs(
	controller: &mut WnnController,
	cfg: &RewardGatedConfigPacked,
	num_episodes: usize,
	seed: u64,
	teacher_drives: bool,
) -> ImitRecords
{
	sample_imitation_records_shares_rs(controller, cfg, num_episodes, seed, teacher_drives, &[])
}

/// ABI 101 (CTRL-156 pre-check): the records plus, per vote share in `share_pcts` (percent, 0..=100),
/// the decode a one-round vote tally with that share commits on the record set (share_decodes).
pub fn sample_imitation_records_shares_rs(
	controller: &mut WnnController,
	cfg: &RewardGatedConfigPacked,
	num_episodes: usize,
	seed: u64,
	teacher_drives: bool,
	share_pcts: &[u32],
) -> ImitRecords
{
	let cfg = flight_cfg(cfg, teacher_drives);
	let (cap, episode) = capture(controller, &cfg, num_episodes, seed);
	let (n_feats, bpf) = (controller.num_features(), controller.thresholds_ref().len() / controller.num_features().max(1));
	let (majority, tallies) = if cap.addrs.is_empty() { (Vec::new(), (0.0, 0.0, 0.0)) } else { majority_decodes(&cap, controller) };
	let shares: Vec<(u32, Vec<f32>)> = if cap.addrs.is_empty() { Vec::new() } else {
		share_pcts.iter().map(|&p| (p, share_decodes(&cap, controller, p).into_iter().flatten().collect())).collect()
	};
	let thermo: Vec<u8> = thermo_rows(&cap.feats, controller.thresholds_ref(), bpf)
		.into_iter()
		.flat_map(|r| r[..n_feats * bpf].iter().map(|&v| v as u8).collect::<Vec<_>>())
		.collect();
	ImitRecords {
		features: cap.feats.into_iter().flatten().collect(),
		thermo,
		label: cap.label.into_iter().flatten().collect(),
		decoded: cap.decoded.into_iter().flatten().collect(),
		target: cap.target.into_iter().flatten().collect(),
		command: cap.command.into_iter().flatten().collect(),
		majority: majority.into_iter().flatten().collect(),
		episode,
		n_feats,
		n_bits: n_feats * bpf,
		tallies,
		shares,
	}
}
