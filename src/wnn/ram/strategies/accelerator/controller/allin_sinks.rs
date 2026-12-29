//! CTRL-173 (ABI 114): the all-in measurement sinks on the Metal scorer — `axis_out` (axis_split.rs),
//! `fail_out` and `lit_out` (track_fail.rs). The kernel (FC_ALLIN(19)) writes each (genome, episode)'s
//! f32 sums and counts, AIN_FLOATS per episode, after every other out_effort region; this folds them
//! per genome through the SAME AxisAcc / TrackFailAcc host aggregation the CPU scorer runs on its own
//! f32 episode sums, so the all-in record is byte-identical whichever device scored it.

use crate::axis_split::{AxisAcc, AxisEp, HoldPolicy, AXIS_EP_FLOATS};
use crate::track_fail::{FailEp, TrackFailAcc, FAIL_EP_FLOATS, LIT_FLOATS};

/// Floats per (genome, episode) of the kernel's all-in record: the axis sums, then the fail sums.
pub(crate) const AIN_FLOATS: usize = AXIS_EP_FLOATS + FAIL_EP_FLOATS;

#[derive(Clone, Debug)]
pub(crate) struct AllinSinks
{
	fail_m: f64,
	axes: Vec<AxisAcc>,
	fail: Vec<TrackFailAcc>,
}

impl AllinSinks
{
	/// `fail_m` as validated by TrackFailAcc::check_m (the kernel reads its f32 rounding).
	pub(crate) fn new(fail_m: f64) -> Self
	{
		AllinSinks { fail_m, axes: Vec::new(), fail: Vec::new() }
	}

	pub(crate) fn fail_m_f32(&self) -> f32
	{
		self.fail_m as f32
	}

	/// Size for `g` genomes (the scorer calls it once per dispatch; empties any earlier fold).
	pub(crate) fn reset(&mut self, g: usize)
	{
		self.axes = vec![AxisAcc::default(); g];
		self.fail = vec![TrackFailAcc::new(self.fail_m); g];
	}

	/// Fold one episode's kernel record (episode order within the genome, as the CPU folds them).
	pub(crate) fn push(&mut self, gi: usize, rec: &[f32])
	{
		self.axes[gi].push_episode(&AxisEp::from_kernel(&rec[..AXIS_EP_FLOATS]), HoldPolicy::FallbackWhole);
		self.fail[gi].push_episode(&FailEp::from_kernel(&rec[AXIS_EP_FLOATS..AIN_FLOATS]));
	}

	pub(crate) fn axis_flat(&self, gi: usize) -> [f64; 14]
	{
		self.axes[gi].split(HoldPolicy::FallbackWhole).flat()
	}

	pub(crate) fn fail_flat(&self, gi: usize) -> [f64; 2]
	{
		self.fail[gi].flat()
	}

	pub(crate) fn lit_flat(&self, gi: usize) -> [f64; LIT_FLOATS]
	{
		self.fail[gi].lit_flat()
	}

	pub(crate) fn tilts_deg(&self, gi: usize) -> &[f64]
	{
		self.fail[gi].tilts_deg()
	}

	pub(crate) fn genomes(&self) -> usize
	{
		self.axes.len()
	}
}
