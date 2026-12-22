//! CTRL-175 (ABI 116): one episode's measurement on a cross-simulator flight, the same fields whichever
//! device flew it: the flight stack's own reductions (trace_score.rs, the tracking sink, track_fail.rs) plus
//! home_loop.py's two observations (the terminal truth, the signed altitude error over the hold window).
//! The altitude sum is f32 in the kernel's order here (home_loop.py sums it in f64).

use crate::controller::TRUTH_LEN;
use crate::trace_score::EPISODE_SCORE_LEN;
use crate::track_fail::{FailEp, TrackFailAcc, FAIL_EP_FLOATS, LIT_FLOATS, TRACK_FAIL_M};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct XpEpisode
{
	/// TraceEpisodeScore::flat.
	pub(crate) score: [f64; EPISODE_SCORE_LEN],
	/// The tracking sink (empty on the hold task).
	pub(crate) sink: Vec<f64>,
	/// [lost, episodes].
	pub(crate) fail: [f64; 2],
	pub(crate) lit: [f64; LIT_FLOATS],
	/// The truth at the act that ended the episode (AttitudeSim::export_truth layout).
	pub(crate) terminal: [f32; TRUTH_LEN],
	/// Mean of z − target over the hold window (m); NaN when the episode ended before it.
	pub(crate) alt_steady: f64,
}

/// Σ / n of the window's f32 sum.
pub(crate) fn alt_mean(sum: f32, n: u32) -> f64
{
	if n > 0 { sum as f64 / n as f64 } else { f64::NAN }
}

/// One kernel fail record through the CPU's own host fold: ([lost, 1], literature sums).
pub(crate) fn fail_of(rec: &[f32]) -> ([f64; 2], [f64; LIT_FLOATS])
{
	let mut a = TrackFailAcc::new(TRACK_FAIL_M);
	a.push_episode(&FailEp::from_kernel(&rec[..FAIL_EP_FLOATS]));
	(a.flat(), a.lit_flat())
}

impl XpEpisode
{
	/// From the kernel: the scorer's per-episode row (metal_controller.rs score_impl), the all-in record's fail
	/// part and the cross-plant record [terminal truth, Σ(z − target), n].
	pub(crate) fn from_kernel(row: &[f64], fail: &[f32], xo: &[f32]) -> Self
	{
		let (fail, lit) = fail_of(fail);
		XpEpisode {
			score: [row[4], row[5], row[7], row[13], row[2], row[3], row[10]],
			sink: row[15..].to_vec(),
			fail,
			lit,
			terminal: std::array::from_fn(|i| xo[i]),
			alt_steady: alt_mean(xo[TRUTH_LEN], xo[TRUTH_LEN + 1] as u32),
		}
	}
}
