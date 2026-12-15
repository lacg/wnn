//! ABI 100 (CTRL-154 P1 + P5): the imitation records (imitation_records.rs) on the rf_c200_dres
//! runtime surface (the ctrl49 pins' student and plant, the ABI-87 records' fixture).

use crate::abi38_pins::cells_and_stats_digest;
use crate::abi38_tests::l4c_cfg;
use crate::dagger_train::RewardGatedConfigPacked;
use crate::imitation_records::sample_imitation_records_rs;
use crate::scorer_chunk_tests::dres_student;
use crate::student_records::sample_student_records_rs;

const EPS: usize = 3;
const STEPS: usize = 300;

fn cfg() -> RewardGatedConfigPacked
{
	let mut cfg = l4c_cfg(0.20, 4);
	cfg.imu_specific_force = true;
	cfg.rotor_drag = 0.78;
	cfg.expert_drives = true;
	cfg.steps_per_episode = STEPS;
	cfg
}

/// Own states: the SAME flight as the ABI-87 student records — identical features, labels and
/// episodes — and the records never write a cell.
#[test]
fn own_state_records_are_the_student_records_flight_and_never_write()
{
	let c = dres_student();
	let before = cells_and_stats_digest(&c, None);
	let mut a = c.clone();
	let r = sample_imitation_records_rs(&mut a, &cfg(), EPS, 0x154, false);
	assert_eq!(cells_and_stats_digest(&a, None), before, "the recorder wrote cells");
	let s = sample_student_records_rs(&mut c.clone(), &cfg(), EPS, 0x154);
	assert_eq!((&r.features, &r.label, &r.episode), (&s.features, &s.labels, &s.episode), "not the ABI-87 flight");
	let rows = r.episode.len();
	for (name, v) in [("decoded", &r.decoded), ("target", &r.target), ("command", &r.command), ("majority", &r.majority)]
	{
		assert_eq!(v.len(), rows * 4, "{name} rows");
		assert!(v.iter().all(|x| x.is_finite()), "{name} finite");
	}
	assert_eq!(r.thermo.len(), rows * r.n_bits);
}

/// The thermometer bits are the encode of the recorded features against the controller's cuts.
#[test]
fn thermo_bits_are_the_features_against_the_cuts()
{
	let c = dres_student();
	let r = sample_imitation_records_rs(&mut c.clone(), &cfg(), 1, 7, true);
	let (nf, thr) = (r.n_feats, c.thresholds_ref().to_vec());
	let bpf = r.n_bits / nf;
	for (row, bits) in r.features.chunks(nf).zip(r.thermo.chunks(r.n_bits))
	{
		for f in 0..nf
		{
			for b in 0..bpf
			{
				assert_eq!(bits[f * bpf + b] == 1, row[f] >= thr[f * bpf + b]);
			}
		}
	}
}

/// The aliasing floor: a cell is in conflict only if it saw both targets, so the minority fraction is
/// at most one half, and the majority decode is never further from the target than the worst case.
#[test]
fn majority_floor_is_well_formed_and_deterministic()
{
	let c = dres_student();
	let r = sample_imitation_records_rs(&mut c.clone(), &cfg(), EPS, 0x154, true);
	let (conf, minority, visits) = r.tallies;
	assert!((0.0..=1.0).contains(&conf) && (0.0..=0.5).contains(&minority) && visits >= 1.0, "{:?}", r.tallies);
	assert!(r.majority.iter().all(|&d| (0.0..=1.0).contains(&d)));
	let again = sample_imitation_records_rs(&mut c.clone(), &cfg(), EPS, 0x154, true);
	assert_eq!((again.majority, again.command, again.decoded), (r.majority, r.command, r.decoded), "deterministic in its seed");
}

/// ABI 101 (CTRL-156 pre-check): the vote-share decodes ride on the same flight (every other output
/// identical to the share-less call), share 100 commits no TRUE cell (one constant decode), share 0
/// commits TRUE on every visited cell that saw a TRUE label, and the two differ (non-vacuous).
#[test]
fn vote_share_decodes_ride_on_the_same_flight()
{
	use crate::imitation_records::sample_imitation_records_shares_rs;
	let c = dres_student();
	let plain = sample_imitation_records_rs(&mut c.clone(), &cfg(), EPS, 0x156, true);
	let r = sample_imitation_records_shares_rs(&mut c.clone(), &cfg(), EPS, 0x156, true, &[0, 10, 50, 100]);
	assert_eq!((&r.features, &r.label, &r.decoded, &r.majority), (&plain.features, &plain.label, &plain.decoded, &plain.majority));
	assert_eq!(r.shares.iter().map(|(p, _)| *p).collect::<Vec<_>>(), vec![0, 10, 50, 100]);
	let rows = r.episode.len();
	assert!(r.shares.iter().all(|(_, v)| v.len() == rows * 4 && v.iter().all(|x| x.is_finite())));
	let all_false = &r.shares[3].1;
	assert!(all_false.chunks(4).all(|row| row == &all_false[0..4]), "share 100 must commit one constant decode");
	assert_ne!(&r.shares[0].1, all_false, "share 0 vs 100: vacuous");
}
