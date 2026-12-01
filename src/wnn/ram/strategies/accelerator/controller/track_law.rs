//! CTRL-101 Phase A: THE tracking outer law of the teacher and the model-based rivals
//! (docs/ctrl101_trajectory_tracking_design.md §3 TT-0 as amended by Amendment 1, Luiz
//! 01/12/2026 option 2). One definition for every site: the DAgger teacher (motor path and
//! CTBR label), the per-round eval / calibration / recorder teachers, the rival scorers
//! (row A / row B / LQI), the Stage-0 probe — and the G5 metric reference (tilt only).
//!
//!   a_des = a_ff + ωn²·e + 2ζωn·ev,    a_ff = a_ref(t+τ) + k_d·v_ref(t+τ),   e, ev at t
//!   (roll, pitch, n) = PositionLoop::tilt_ref_track(e, ev, a_ff, 0)      exact flatness map
//!   collective ff    = PositionLoop::collective_ff(anchor, n)            the 1/cos term
//!
//! k_d: the privileged / training teacher uses the TRUE plant's rotor drag; the rivals the
//! nominal airframe constant (eq-info). The altitude PD stays additive (a_z = 0 in n, so its
//! correction is not counted twice).

use crate::position_loop::{PositionLoop, TrackTilt};
use crate::ref_table::RefTable;

/// THE tracking tilt: `pl`'s exact flatness map on (e, ev) at row k and the Amendment-1
/// feed-forward a(k + lead) + k_d·v(k + lead). The law's tilt.
#[inline]
pub(crate) fn track_tilt(pl: &PositionLoop, tab: &RefTable, k: usize, s: [f32; 6], k_d: f64) -> TrackTilt
{
	let (e, ev) = tab.errors(k, s);
	pl.tilt_ref_track(e, ev, tab.feed_forward(k, k_d), 0.0)
}

/// The G5 metric reference under tracking (design §6.1 + §8.2 d): the LINEARISATION of
/// track_tilt — (roll, pitch) = clamp(∓((a_ff + ωn²·e) + 2ζωn·ev)/g) — the same small-angle
/// form the hold reference (PositionLoop::tilt_ref) uses. Pure arithmetic, so the Metal twin
/// is bit-exact, and on a ZERO (hold) table it is tilt_ref bit for bit (0 + x = x, c·(0 − v)
/// = −c·v). At the T = 3.5 peak (|a|/g ≈ 0.7) it over-tilts the exact map by ≈ 5°.
#[inline]
pub(crate) fn track_tilt_lin(pl: &PositionLoop, tab: &RefTable, k: usize, s: [f32; 6], k_d: f64) -> (f64, f64)
{
	let (e, ev) = tab.errors(k, s);
	pl.tilt_ref_track_lin(e, ev, tab.feed_forward(k, k_d))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TrackLaw
{
	pl: PositionLoop,
	k_d: f64,
	anchor_pwm: f64,
}

/// One step of the tracking law: the attitude target [roll, pitch, yaw] and the collective
/// feed-forward (pwm) the altitude PD's correction is added to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TrackCmd
{
	pub(crate) target: [f32; 3],
	pub(crate) coll_ff: f64,
}

impl TrackLaw
{
	/// `anchor_pwm` = the pwm that delivers g (the nominal hover).
	pub(crate) fn new(pl: PositionLoop, k_d: f64, anchor_pwm: f64) -> Result<TrackLaw, String>
	{
		if !(k_d.is_finite() && k_d >= 0.0 && anchor_pwm.is_finite() && anchor_pwm > 0.0)
		{
			return Err(format!("TrackLaw: k_d must be >= 0 and the anchor > 0 (got {k_d} / {anchor_pwm})"));
		}
		Ok(TrackLaw { pl, k_d, anchor_pwm })
	}

	/// The tilt at row k against a state [x, y, z, vx, vy, vz].
	#[inline]
	pub(crate) fn tilt(&self, tab: &RefTable, k: usize, s: [f32; 6]) -> TrackTilt
	{
		track_tilt(&self.pl, tab, k, s, self.k_d)
	}

	/// The command at row k against `s`, yaw target `yaw_ref`.
	#[inline]
	pub(crate) fn command(&self, tab: &RefTable, k: usize, s: [f32; 6], yaw_ref: f32) -> TrackCmd
	{
		let tt = self.tilt(tab, k, s);
		TrackCmd { target: [tt.roll as f32, tt.pitch as f32, yaw_ref], coll_ff: self.pl.collective_ff(self.anchor_pwm, tt.n) }
	}
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::ref_traj::{Fig8, RefTraj};

	fn law(k_d: f64) -> TrackLaw
	{
		TrackLaw::new(PositionLoop::from_plant(9.81, 1.0, 1.0, 40f64.to_radians()).unwrap(), k_d, 0.69).unwrap()
	}

	/// On a zero (hold) table at rest on the origin: level, no feed-forward.
	#[test]
	fn hold_table_at_rest_is_level()
	{
		let t = RefTable::build(&RefTraj::Hold, 10, 0.001, 150);
		let c = law(0.78).command(&t, 3, [0.0; 6], 0.2);
		assert_eq!(c, TrackCmd { target: [0.0, 0.0, 0.2], coll_ff: 0.0 });
	}

	/// The feed-forward is read at t + τ and carries k_d·v_ref; on the reference (e = ev = 0)
	/// the tilt is the flatness map of exactly that acceleration.
	#[test]
	fn on_the_reference_the_tilt_is_the_led_feed_forward()
	{
		let t = RefTable::build(&RefTraj::Fig8(Fig8::test(5.5, 1.0).unwrap()), 4000, 0.001, 150);
		let k = 2300;
		let r = t.row(k);
		let s = [r[0], r[1], 0.0, r[2], r[3], 0.0];
		let ff = t.feed_forward(k, 0.78);
		let want = PositionLoop::from_plant(9.81, 1.0, 1.0, 40f64.to_radians()).unwrap().tilt_ref_track([0.0; 2], [0.0; 2], ff, 0.0);
		assert_eq!(law(0.78).tilt(&t, k, s), want);
		assert_ne!(law(0.0).tilt(&t, k, s), want, "k_d is in the law");
	}
}
