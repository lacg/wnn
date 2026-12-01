//! CTRL-101 Phase A §2 (docs/ctrl101_trajectory_tracking_design.md): the student's
//! tracking-reference rows, appended at the layout's VERY tail (after the att-bias block,
//! so every pre-existing layout is byte-identical with both flags off):
//!   `--obs-vel-err-xy`  ev_x, ev_y = v_ref − v_meas            (the tracking damping term)
//!   `--obs-acc-ref-xy`  ar_x, ar_y = a_ref(t + τ)               (the feed-forward, Amendment 1)
//! Values are raw WORLD SI, never hand-scaled (the thermometer thresholds are fit on the flown
//! distribution). The host computes them from the reference table (ref_table::RefTable::
//! student_obs) and hands them over with WnnController::set_reference_obs.

/// Which tracking rows a controller reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TrackObs
{
	vel_err: bool,
	acc_ref: bool,
}

impl TrackObs
{
	pub(crate) const OFF: TrackObs = TrackObs { vel_err: false, acc_ref: false };

	pub(crate) fn new(vel_err: bool, acc_ref: bool) -> TrackObs
	{
		TrackObs { vel_err, acc_ref }
	}

	pub(crate) fn vel_err(&self) -> bool
	{
		self.vel_err
	}

	pub(crate) fn acc_ref(&self) -> bool
	{
		self.acc_ref
	}

	pub(crate) fn any(&self) -> bool
	{
		self.vel_err || self.acc_ref
	}

	/// Rows appended (0, 2 or 4).
	pub(crate) fn count(&self) -> usize
	{
		2 * (self.vel_err as usize + self.acc_ref as usize)
	}

	/// Push this step's rows: [ev_x, ev_y] then [ar_x, ar_y], each when on.
	#[inline]
	pub(crate) fn append(&self, feats: &mut Vec<f32>, r: [f32; 4])
	{
		if self.vel_err
		{
			feats.extend_from_slice(&r[0..2]);
		}
		if self.acc_ref
		{
			feats.extend_from_slice(&r[2..4]);
		}
	}

	/// What the student's tilt-reference law (tilt_ref_err.rs) reads of the reference:
	/// None ⇒ the hold law (no ev row); Some((ev, ar)) ⇒ the tracking law, ar = None when
	/// the feed-forward row is off (the law may use only what the student observes).
	#[inline]
	pub(crate) fn law_ref(&self, r: [f32; 4]) -> Option<([f32; 2], Option<[f32; 2]>)>
	{
		if !self.vel_err
		{
			return None;
		}
		Some(([r[0], r[1]], self.acc_ref.then_some([r[2], r[3]])))
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn rows_and_law_inputs()
	{
		let r = [1.0, 2.0, 3.0, 4.0];
		let mut f = vec![9.0];
		TrackObs::OFF.append(&mut f, r);
		assert_eq!(f, [9.0]);
		TrackObs::new(true, true).append(&mut f, r);
		assert_eq!(f, [9.0, 1.0, 2.0, 3.0, 4.0]);
		let mut g = vec![];
		TrackObs::new(false, true).append(&mut g, r);
		assert_eq!(g, [3.0, 4.0]);
		assert_eq!(TrackObs::new(true, true).count(), 4);
		assert_eq!(TrackObs::new(false, true).law_ref(r), None);
		assert_eq!(TrackObs::new(true, false).law_ref(r), Some(([1.0, 2.0], None)));
		assert_eq!(TrackObs::new(true, true).law_ref(r), Some(([1.0, 2.0], Some([3.0, 4.0]))));
	}
}
