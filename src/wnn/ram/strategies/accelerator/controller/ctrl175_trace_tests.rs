//! CTRL-175 (ABI 116): a trace-only call (TrackTrace::fly_only: the traced episodes alone, in parallel) returns the
//! bytes of the call that flies every episode, on the WNN / MLP scorer, hold and figure-8.

use crate::abi38_pins::{ics, ARM, ASYM, DT, EPS, G, INERTIA, KD, KT};
use crate::controller::WnnController;
use crate::ctrl173_strict_fp_tests::allin_episodes;
use crate::ctrl86_flag_off_pins::LAG;
use crate::stage1::Stage1Cfg;
use crate::track_trace::{TrackTrace, TRACE_ROW};

const STEPS: usize = 700;

fn fly(c: &WnnController, s1: &Stage1Cfg, tr: &mut TrackTrace)
{
	let (q0, w0) = ics();
	let mut cc = c.clone();
	let levels = cc.levels_per_motor();
	crate::cpu_score::rollout_one_core(
		&mut cc, &q0, &w0, EPS, STEPS, DT, ARM, KT, KD, INERTIA, G, LAG, [0.0; 3],
		true, [0.0; 3], 0.0, 0.1, ASYM, 0.0107, 0.0, 0.0, 777,
		0.0, 0, 0, 0.2, levels, 4, None, None, None, 1.0, 0.4, None, Some(s1), None, None, None, Some(tr), None,
	);
}

#[test]
fn ctrl175_trace_only_equals_the_full_call()
{
	let heads = [crate::ctrl175_twin_tests::student(), crate::ctrl84_mlp_tests::mlp_student(&[32, 32], 3)];
	for (c, track) in heads.iter().flat_map(|c| [(c, false), (c, true)])
	{
		let s1 = allin_episodes(track, STEPS);
		let eps = [3usize, 0, 2];
		let mut full = TrackTrace::new(1, &eps);
		fly(c, &s1, &mut full);
		let want = full.into_rows();
		let got = TrackTrace::fly_only(1, &eps, |tr| {
			fly(c, &s1, tr);
			Ok(())
		})
		.unwrap();
		assert!(want.len() > 3 * TRACE_ROW, "vacuous trace");
		assert!(want.iter().map(|v| v.to_bits()).eq(got.iter().map(|v| v.to_bits())), "trace-only rows differ (track {track})");
	}
}
