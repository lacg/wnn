//! WNN-11 (FSM12 response sweep): a READ-ONLY decision probe — "what do your output banks
//! decide for THIS feature vector", without stepping the plant.
//!
//! The probe CLONES the controller and runs the in-flight decision half (`step_decide`) on the
//! clone, so the real thermometer encode (outer twins included), the ring buffer, the FSN
//! wiring, the state + output lookups, the decode and the inner loop all run exactly as in
//! flight, and the live controller (ring, recurrent state, integrals, accumulators, coin
//! counter) is untouched. Nothing here is reimplemented: the probe only sequences existing
//! steps and reads their results.
//!
//! A child module of `controller` so it can reach WnnController's private fields and helpers
//! without widening them. Additive only — no existing path calls into it.

use super::*;

/// One probed decision (all per bank / per motor in the controller's own order).
pub(crate) struct DecideProbe
{
	/// Each bank's raw decode ∈ [0,1] (pre action scaling): CTBR [T, p, q, r], decoupled
	/// [T, τx, τy, τz], else one per motor. An MLP head's outputs when one is installed.
	pub(crate) raw_decode: Vec<f32>,
	/// What step() would return at this decision: motor PWMs (after mixing, the d̂ trim
	/// and, under CTBR, the inner rate loop flown on `gyro`).
	pub(crate) action: Vec<f32>,
	/// CTBR only: the setpoint the decision holds ([collective deviation, p, q, r]).
	pub(crate) setpoint: Option<[f64; crate::ctbr::CTBR_BANKS]>,
	/// The output layer's cells read at this decision (num_motors · levels_per_motor).
	pub(crate) output_cells: Vec<u8>,
}

/// The physical observation of the step being probed: (gyro, accel, target_attitude).
pub(crate) type ProbeObs = ([f32; 3], [f32; 3], [f32; 3]);

impl WnnController
{
	/// The decision for `feats` (length num_features), on a clone.
	///
	/// `obs = None`: decide in the CURRENT context (the stateful observation context the last
	/// step left: integrals, anchors, d̂, the MLP head's extras). `obs = Some(..)`: first
	/// advance the clone's context exactly as the next step() would (step_begin's decision
	/// prefix), then decide on `feats` instead of the features that step computes — with
	/// `feats` = those features this IS that step's decision, bit for bit. Under action
	/// repeat the probe always decides (a hold step would fly the held decision instead).
	pub(crate) fn decide_probe(&self, feats: &[f32], gyro: [f32; 3], obs: Option<ProbeObs>) -> Result<DecideProbe, String>
	{
		self.check_probe_features(feats)?;
		let mut c = self.clone();
		if let Some((g, a, t)) = obs
		{
			c.probe_begin(g, a, t);
		}
		let action = c.step_decide(gyro, feats.to_vec());
		Ok(c.probe_readout(action))
	}

	fn check_probe_features(&self, feats: &[f32]) -> Result<(), String>
	{
		if feats.len() != self.num_features
		{
			return Err(format!(
				"decide_from_features: feats has {} values, the controller has {} features",
				feats.len(),
				self.num_features
			));
		}
		Ok(())
	}

	/// step_begin's prefix at a DECISION step (features, MLP extras, the repeat counter),
	/// without its hold branch: the probe always decides.
	fn probe_begin(&mut self, gyro: [f32; 3], accel: [f32; 3], target_attitude: [f32; 3])
	{
		let _ = self.compute_features(gyro, accel, target_attitude);
		self.mlp_obs_step();
		if self.action_repeat > 1
		{
			self.step_counter += 1;
		}
	}

	/// Read the decision off the clone that just ran step_decide. The decode consumed the
	/// coin index step_decide advanced past, so it is stepped back first (QSR/PLN read the
	/// same per-level coins as the decision; deterministic modes ignore it).
	fn probe_readout(&mut self, action: Vec<f32>) -> DecideProbe
	{
		self.decode_step = self.decode_step.wrapping_sub(1);
		DecideProbe {
			raw_decode: (0..self.num_motors).map(|m| self.raw_bank_decode(m)).collect(),
			action,
			setpoint: self.ctbr.as_ref().map(|c| c.held()),
			output_cells: self.last_output_cells.clone(),
		}
	}
}
