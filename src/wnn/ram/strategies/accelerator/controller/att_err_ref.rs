// AttErrRef — what the scorers' per-step ATTITUDE ERROR is measured against
// (CTRL-17 G5, ABI 32, 31/10/2026).
//
// LEVEL (the default, every ABI ≤ 31 result) = the geodesic angle to the
// identity quaternion. That is right for attitude-only and stage-1 episodes,
// but WRONG for a displaced stage-2 start: flying back to the target REQUIRES
// tilting toward it, so a level reference charges the correct manoeuvre as
// attitude error and the err/stable/steady triple punishes position control.
//
// TILT = the geodesic angle to the reference attitude the classical position
// loop would command at this state: PositionLoop::tilt_ref(e, v) — the SAME
// derived law (omega, zeta, max_tilt, b_xy = g) the DAgger teacher's cascade
// uses — as roll/pitch with yaw target 0 (xyz Tait-Bryan, the teachers'
// convention). On target and at rest the reference IS level, so a converged
// episode is scored exactly as before.
//
// Every scorer that reports err (CPU rollout_one, the Metal twin, the classical
// rivals, the position-teacher scorer, the DAgger step_reward / checkpoint)
// reads the reference through `error`, so WNN and rivals stay comparable.

use crate::controller::AttitudeSim;
use crate::position_loop::PositionLoop;
use crate::ref_table::RefTable;
use crate::track_att_ref::TrackAttRef;

#[derive(Clone, Copy, Debug)]
pub struct AttErrRef
{
	/// None ⇒ LEVEL (identity). Some ⇒ the position loop's tilt reference.
	pos: Option<PositionLoop>,
	/// CTRL-117 (ABI 85): the TRACKING reference's feed-forward row (track_att_ref.rs). Led ⇒
	/// the ABI-84 reference bit for bit; Now only with the tilt reference (with_track).
	track: TrackAttRef,
}

impl AttErrRef
{
	pub const LEVEL: AttErrRef = AttErrRef { pos: None, track: TrackAttRef::Led };

	/// The TILT reference, derived from the plant exactly like the teacher's loop.
	pub fn tilt(gravity: f64, omega_n: f64, zeta: f64, max_tilt_rad: f64) -> Result<Self, String>
	{
		Ok(AttErrRef {
			pos: Some(PositionLoop::from_plant(gravity, omega_n, zeta, max_tilt_rad)?),
			track: TrackAttRef::Led,
		})
	}

	/// CTRL-117: the tracking reference's feed-forward row. `Now` needs the tilt reference
	/// (LEVEL has no tracking law to evaluate); `Led` is accepted everywhere (a no-op).
	pub fn with_track(self, track: TrackAttRef) -> Result<Self, String>
	{
		if track != TrackAttRef::Led && !self.is_tilt()
		{
			return Err(format!(
				"track_att_ref={}: needs att_err_tilt_ref (the LEVEL reference has no tracking tilt to evaluate)",
				track.as_str()
			));
		}
		Ok(AttErrRef { track, ..self })
	}

	/// CTRL-117: `Now` reads the reference table, so a host scoring without one (the hold task)
	/// refuses it rather than silently scoring the hold law.
	pub fn require_track(&self, track_armed: bool, site: &str) -> Result<(), String>
	{
		if self.track != TrackAttRef::Led && !track_armed
		{
			return Err(format!(
				"{site}: track_att_ref={} needs a tracking reference (track): the hold reference has no feed-forward",
				self.track.as_str()
			));
		}
		Ok(())
	}

	/// CTRL-117: the rows past row k the G5 feed-forward reads on a table with `lead` rows of
	/// lead (the Metal Params' trk_att_lead).
	#[inline]
	pub fn track_ff_rows(&self, lead: usize) -> usize
	{
		self.track.ff_rows(lead)
	}

	/// Build from the host's kwargs: `on` false ⇒ LEVEL (nothing derived).
	pub fn from_flag(
		on: bool,
		gravity: f64,
		omega_n: f64,
		zeta: f64,
		max_tilt_rad: f64,
	) -> Result<Self, String>
	{
		if on
		{
			Self::tilt(gravity, omega_n, zeta, max_tilt_rad)
		}
		else
		{
			Ok(Self::LEVEL)
		}
	}

	pub fn is_tilt(&self) -> bool
	{
		self.pos.is_some()
	}

	/// The tilt reference is only defined for a horizontally-displaced episode
	/// (the position loop needs a position error). Refuse it elsewhere.
	pub fn require_horizontal(&self, horizontal: bool, site: &str) -> Result<(), String>
	{
		if self.is_tilt() && !horizontal
		{
			return Err(format!(
				"{site}: att_err_tilt_ref needs the stage-2 horizontal channel \
				 (translation with xy_offset > 0) — without a position error the \
				 reference is level by construction"
			));
		}
		Ok(())
	}

	/// (b_xy, omega_n, zeta, max_tilt) as f32 for the Metal kernel; None = LEVEL.
	pub fn gpu_shape(&self) -> Option<[f32; 4]>
	{
		self.pos.map(|pl| {
			let (b, w, z, m) = pl.shape();
			[b as f32, w as f32, z as f32, m as f32]
		})
	}

	/// The reference quaternion (w, x, y, z) at the sim's CURRENT state, or None
	/// for LEVEL. Hold: target is the origin, so e = −position. CTRL-101 (ABI 78, Amendment 2):
	/// with a reference armed it is the TRACKING tilt by the EXACT thrust-vector map with the
	/// Amendment-1 feed-forward (k_d = the sim's rotor drag) — track_g5::track_g5_quat, the
	/// f32 quaternion the Metal kernel builds bit for bit. The hold reference is untouched.
	/// CTRL-117 (ABI 85): the feed-forward row is k + lead (Led) or k (Now): track_quat.
	pub fn ref_quat(&self, sim: &AttitudeSim) -> Option<[f32; 4]>
	{
		let pl = self.pos.as_ref()?;
		if let Some((tab, k)) = sim.reference()
		{
			let [x, y, _, vx, vy, _] = sim.pos_truth();
			return Some(self.track_quat(pl, tab, k, [x, y, vx, vy], sim.rotor_drag_rs()));
		}
		let (roll, pitch) = self.hold_rp(sim);
		Some(rp_to_quat(roll, pitch))
	}

	/// CTRL-173 (ABI 112): the HOLD tilt reference (roll, pitch) in f32 on the GPU's own uniforms
	/// (gpu_shape) — the kernel's tilt_ref_rp, same expressions, same order (TiltRefErr::tilt_ref is
	/// the student-side twin). Before ABI 112 this ran the f64 PositionLoop law with f64 cos/sin, so the
	/// error the metrics read was ~1 ulp off the kernel's on identical trajectories.
	fn hold_rp(&self, sim: &AttitudeSim) -> (f32, f32)
	{
		let Some([bxy, omega, zeta, max_tilt]) = self.gpu_shape()
		else
		{
			return (0.0, 0.0);
		};
		let [x, y] = sim.position_xy_rs();
		let [vx, vy] = sim.velocity_xy_rs();
		let (ex, ey) = (-x, -y);
		let w2 = omega * omega;
		let c2 = 2.0 * zeta * omega;
		let pitch = ((w2 * ex - c2 * vx) / bxy).clamp(-max_tilt, max_tilt);
		let roll = (-(w2 * ey - c2 * vy) / bxy).clamp(-max_tilt, max_tilt);
		(roll, pitch)
	}

	/// CTRL-151 (ABI 98): the HOLD reference as (roll, pitch) rad — the angles `ref_quat` builds its
	/// quaternion from on the hold task; (0, 0) for LEVEL. The tilt wobble (tilt_wobble.rs) reads it;
	/// the caller has refused a tracking dispatch (tilt_wobble::require_hold).
	pub fn ref_tilt_hold(&self, sim: &AttitudeSim) -> (f64, f64)
	{
		let Some(pl) = self.pos.as_ref()
		else
		{
			return (0.0, 0.0);
		};
		let _ = pl;
		let (r, p) = self.hold_rp(sim);
		(r as f64, p as f64)
	}

	/// The TRACKING reference quaternion at row k of `tab` against the TRUE state
	/// s = [x, y, vx, vy], k_d = the plant's rotor drag (the f32 the Metal kernel builds).
	#[inline]
	pub(crate) fn track_quat(&self, pl: &PositionLoop, tab: &RefTable, k: usize, s: [f32; 4], k_d: f32) -> [f32; 4]
	{
		let (b, w, z, m) = pl.shape();
		let kc = crate::track_g5::g5_consts([b as f32, w as f32, z as f32, m as f32], k_d);
		crate::track_g5::track_g5_quat(&tab.row(k), &tab.row(k + self.track_ff_rows(tab.lead())), s, &kc)
	}

	/// The per-step attitude error (rad) at the sim's current state. LEVEL is
	/// the exact legacy call `sim.attitude_error(None)`.
	#[inline]
	pub fn error(&self, sim: &AttitudeSim) -> f32
	{
		sim.attitude_error(self.ref_quat(sim))
	}
}

/// xyz Tait-Bryan (roll, pitch, yaw = 0) → quaternion (w, x, y, z). The yaw = 0
/// specialization of dagger_train::euler_to_quat_xyz; the Metal twin
/// (controller_rollout.metal tilt_ref_quat) computes the same four products.
///
/// CTRL-173 (ABI 112): f32 through the deterministic sin/cos (ram_core::det_math ↔ common.metal
/// wnn_det_sin/cos) — libm is not correctly rounded, so neither side may call it.
fn rp_to_quat(roll: f32, pitch: f32) -> [f32; 4]
{
	use ram_core::det_math::{cos_det, sin_det};
	let (cr, sr) = (cos_det(roll * 0.5), sin_det(roll * 0.5));
	let (cp, sp) = (cos_det(pitch * 0.5), sin_det(pitch * 0.5));
	[cr * cp, sr * cp, cr * sp, -sr * sp]
}

#[cfg(test)]
mod tests
{
	use super::*;

	fn sim_at(x: f32, y: f32) -> AttitudeSim
	{
		let mut s = AttitudeSim::new(0.001, 0.0707, 1.0, 0.0057, [1.66e-5, 1.66e-5, 2.93e-5], 9.81);
		s.set_translation_core(0.035).unwrap();
		s.set_horizontal_state(x, y, 0.0, 0.0);
		s
	}

	/// LEVEL is the legacy call, bit-for-bit; TILT at the origin at rest is level.
	#[test]
	fn level_is_legacy_and_tilt_is_level_on_target()
	{
		let s = sim_at(0.4, -0.3);
		assert_eq!(AttErrRef::LEVEL.error(&s).to_bits(), s.attitude_error(None).to_bits());
		let t = AttErrRef::tilt(9.81, 1.0, 1.0, 0.5236).unwrap();
		let o = sim_at(0.0, 0.0);
		assert!((t.error(&o) - o.attitude_error(None)).abs() < 1e-6);
	}

	/// Displaced at level: the tilt reference says "tilt toward the target", so
	/// a level vehicle carries a NON-zero error equal to the commanded tilt.
	#[test]
	fn displaced_level_vehicle_carries_the_commanded_tilt()
	{
		let t = AttErrRef::tilt(9.81, 1.0, 1.0, 0.5236).unwrap();
		let s = sim_at(0.5, 0.0); // target at −x ⇒ pitch −ω²·0.5/g
		let want = (1.0f64 * 0.5 / 9.81) as f32;
		assert!((t.error(&s) - want).abs() < 1e-4, "got {} want {}", t.error(&s), want);
		assert!(t.require_horizontal(false, "t").is_err());
		assert!(AttErrRef::LEVEL.require_horizontal(false, "t").is_ok());
	}
}
