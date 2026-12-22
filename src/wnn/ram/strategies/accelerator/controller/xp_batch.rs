//! CTRL-175 (ABI 116): what the Metal scorer needs beyond a normal call to fly a cross-simulator plant
//! (FC_XPLANT, controller_rollout.metal): `[CfNominal | one XP_STRIDE record per episode]`, appended to buffer
//! 30, and the per-episode records it hands back. A record carries the episode's OWN noise seed, torque bias
//! and motor wear, so the episodes of many TEST units (each its own call, its own seed) share one dispatch.

use crate::allin_sinks::AIN_FLOATS;
use crate::axis_split::AXIS_EP_FLOATS;
use crate::cf_nominal::CF_NOMINAL_LEN;
use crate::controller::TRUTH_LEN;
use crate::stage1::Stage1Cfg;
use crate::track_fail::FAIL_EP_FLOATS;

/// Floats per episode: [seed bits, tau bias x3, wear x4 | plant record].
pub(crate) const XP_STRIDE: usize = 44;
/// The plant record's floats inside XP_STRIDE (CfEpisode::flat; the home record is shorter, zero-padded).
pub(crate) const XP_PLANT: usize = XP_STRIDE - 8;
/// Floats per episode the kernel writes back: the terminal truth, Σ(z − target), its count.
pub(crate) const XP_OUT: usize = TRUTH_LEN + 2;

pub(crate) struct XpBatch
{
	/// XPlantKind::code.
	pub(crate) kind: u32,
	pub(crate) blob: Vec<f32>,
	/// Episodes per command buffer (the GPU watchdog and SIGTERM granularity).
	pub(crate) chunk: usize,
	/// Per episode, dispatch order: (fail record, cross-plant record).
	pub(crate) out: Vec<([f32; FAIL_EP_FLOATS], [f32; XP_OUT])>,
}

impl XpBatch
{
	/// Refuse a dispatch the specialization does not carry (score_impl, before anything is allocated).
	pub(crate) fn check(&self, episodes: usize, s1: Option<&Stage1Cfg>, other_plant: bool, ctbr: bool) -> Result<(), String>
	{
		let want = CF_NOMINAL_LEN + episodes * XP_STRIDE;
		if self.blob.len() != want || self.chunk == 0
		{
			return Err(format!("cross-plant batch: {} floats for {episodes} episodes (expected {want}), chunk {}", self.blob.len(), self.chunk));
		}
		if s1.is_none() || other_plant
		{
			return Err("cross-plant batch: needs the quad translation pipeline (no geometry, no residual baseline)".into());
		}
		if self.kind >= 3 && !ctbr
		{
			return Err("cross-plant batch: a body-rate plant needs a CTBR (cascade) controller: there is no rate setpoint".into());
		}
		Ok(())
	}

	/// One episode's kernel output: its XP_OUT floats and its all-in record.
	pub(crate) fn push(&mut self, xo: &[f32], ain: &[f32])
	{
		debug_assert_eq!((xo.len(), ain.len()), (XP_OUT, AIN_FLOATS));
		self.out.push((std::array::from_fn(|i| ain[AXIS_EP_FLOATS + i]), std::array::from_fn(|i| xo[i])));
	}
}
