//! L1 (CTRL-48 block 10, ABI 51, `--obs-tilt-ref-err`): the student's roll / pitch
//! error measured against the position loop's TILT REFERENCE, bias-corrected
//! (docs/ctrl48_block10_levers_spec.md §L1).
//!
//! WHAT IT CHANGES. Only the VALUE of the two existing inputs `roll_err`, `pitch_err`
//! (and so of their integrals). With the option on
//!     roll_err  = (target_r + roll_ref  + abp_r) − roll_est
//!     pitch_err = (target_p + pitch_ref + abp_p) − pitch_est
//! where (roll_ref, pitch_ref) is the position law `PositionLoop::tilt_ref` on the
//! horizontal observation the student already reads ([e_x, e_y, v_x, v_y], world
//! frame) and (abp_r, abp_p) is this step's Mahony-bias prediction. No input is
//! added, removed or moved.
//!
//! WHY f32. The student's signals are f32 and the Metal kernels evaluate the SAME
//! expressions in the same order (controller_rollout.metal `tilt_ref_rp`), so the
//! live rollout, the replay kernels and this type agree. `PositionLoop::tilt_ref`
//! (f64) is the definition; `matches_the_position_loop` pins the two together.

use crate::position_loop::PositionLoop;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TiltRefErr
{
	/// The position loop's shape: b_xy = g, bandwidth, damping, tilt clamp (rad).
	b_xy: f32,
	omega_n: f32,
	zeta: f32,
	max_tilt: f32,
}

impl TiltRefErr
{
	/// From the position loop's plant and shape — validated by PositionLoop itself,
	/// so the feature can never carry a law the teacher's loop would refuse.
	pub(crate) fn new(gravity: f32, omega_n: f32, zeta: f32, max_tilt_rad: f32) -> Result<Self, String>
	{
		let pl = PositionLoop::from_plant(gravity as f64, omega_n as f64, zeta as f64, max_tilt_rad as f64)?;
		let (b, w, z, m) = pl.shape();
		Ok(TiltRefErr { b_xy: b as f32, omega_n: w as f32, zeta: z as f32, max_tilt: m as f32 })
	}

	/// [b_xy, omega_n, zeta, max_tilt] — the Metal uniforms and the Python getter.
	pub(crate) fn shape(&self) -> [f32; 4]
	{
		[self.b_xy, self.omega_n, self.zeta, self.max_tilt]
	}

	/// (roll_ref, pitch_ref) in rad from the student's horizontal observation
	/// [e_x, e_y, v_x, v_y]. f32 twin of PositionLoop::tilt_ref and of the kernel's
	/// tilt_ref_rp (same expressions, same order).
	#[inline]
	pub(crate) fn tilt_ref(&self, horiz: [f32; 4]) -> (f32, f32)
	{
		let w2 = self.omega_n * self.omega_n;
		let c2 = 2.0 * self.zeta * self.omega_n;
		let pitch = ((w2 * horiz[0] - c2 * horiz[2]) / self.b_xy).clamp(-self.max_tilt, self.max_tilt);
		let roll = (-(w2 * horiz[1] - c2 * horiz[3]) / self.b_xy).clamp(-self.max_tilt, self.max_tilt);
		(roll, pitch)
	}

	/// The (roll, pitch) targets the error is measured against this step:
	/// (target + tilt reference) + predicted bias.
	#[inline]
	pub(crate) fn effective_target(&self, target: [f32; 3], horiz: [f32; 4], abp: [f32; 2]) -> [f32; 2]
	{
		let (roll_ref, pitch_ref) = self.tilt_ref(horiz);
		[(target[0] + roll_ref) + abp[0], (target[1] + pitch_ref) + abp[1]]
	}

	/// CTRL-101 (ABI 78, design §2 D2 + Amendments 1-2): the TRACKING branch of the law, on the
	/// student's tracking rows — ev = v_ref − v and, when the student reads it, ar =
	/// a_ref(t + τ) (no drag term: an airframe constant is a model; the WNN learns drag):
	///   a_x = (ar_x + ωn²·e_x) + 2ζωn·ev_x,  a_y likewise  (without ar: ωn²·e + 2ζωn·ev)
	///   pitch = clamp(atan2(a_x, g)),  roll = clamp(atan2(−a_y, √(a_x² + g²))) = asin(−a_y/‖a + g ẑ‖)
	/// — the EXACT thrust-vector map (Amendment 2: what every tracking controller in the
	/// literature uses), g the only constant. atan2 is mahony_f32::atan2_det (IEEE basic ops), so
	/// the kernel's tilt_ref_rp_track (strict FP) is BIT-IDENTICAL. A separate branch: the hold
	/// law (tilt_ref) is untouched.
	#[inline]
	pub(crate) fn tilt_ref_track(&self, horiz: [f32; 4], ev: [f32; 2], ar: Option<[f32; 2]>) -> (f32, f32)
	{
		let (ax, ay) = self.track_command(horiz, ev, ar);
		let atan2 = crate::mahony_f32::atan2_det;
		let h = (ax * ax + self.b_xy * self.b_xy).sqrt();
		let pitch = atan2(ax, self.b_xy).clamp(-self.max_tilt, self.max_tilt);
		let roll = atan2(-ay, h).clamp(-self.max_tilt, self.max_tilt);
		(roll, pitch)
	}

	/// The tracking law's horizontal acceleration command a_cmd (WORLD xy, m/s²) on the student's
	/// rows: (ar + ωn²·e) + 2ζωn·ev, or ωn²·e + 2ζωn·ev without the ar row. The one definition
	/// tilt_ref_track and thrust_ref_track share (the kernels' tilt_ref_rp_track / xt_fz_ref).
	#[inline]
	fn track_command(&self, horiz: [f32; 4], ev: [f32; 2], ar: Option<[f32; 2]>) -> (f32, f32)
	{
		let w2 = self.omega_n * self.omega_n;
		let c2 = 2.0 * self.zeta * self.omega_n;
		let ax = match ar
		{
			Some(a) => (a[0] + w2 * horiz[0]) + c2 * ev[0],
			None => w2 * horiz[0] + c2 * ev[0],
		};
		let ay = match ar
		{
			Some(a) => (a[1] + w2 * horiz[1]) + c2 * ev[1],
			None => w2 * horiz[1] + c2 * ev[1],
		};
		(ax, ay)
	}

	/// CTRL-144 arm B (ABI 88, `--obs-thrust-err`): the commanded specific-thrust magnitude
	/// f_ref/m = √(a_cmd,x² + a_cmd,y² + g²) of the tracking law (a_cmd = track_command, g = b_xy),
	/// in m/s². Unclamped: the thrust vector the law asks for, not the tilt the attitude loop may
	/// fly. Strict order ((ax² + ay²) + g²), then the correctly rounded sqrt — the kernel's
	/// xt_fz_ref is BIT-IDENTICAL.
	#[inline]
	pub(crate) fn thrust_ref_track(&self, horiz: [f32; 4], ev: [f32; 2], ar: Option<[f32; 2]>) -> f32
	{
		let (ax, ay) = self.track_command(horiz, ev, ar);
		let s = ax * ax + ay * ay;
		(s + self.b_xy * self.b_xy).sqrt()
	}

	/// effective_target with the tracking branch when the student reads a velocity error
	/// (`track` = TrackObs::law_ref); None ⇒ effective_target, bit for bit.
	#[inline]
	pub(crate) fn effective_target_track(
		&self,
		target: [f32; 3],
		horiz: [f32; 4],
		track: Option<([f32; 2], Option<[f32; 2]>)>,
		abp: [f32; 2],
	) -> [f32; 2]
	{
		let Some((ev, ar)) = track
		else
		{
			return self.effective_target(target, horiz, abp);
		};
		let (roll_ref, pitch_ref) = self.tilt_ref_track(horiz, ev, ar);
		[(target[0] + roll_ref) + abp[0], (target[1] + pitch_ref) + abp[1]]
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	/// The f32 law is PositionLoop::tilt_ref (the definition), clamp included.
	#[test]
	fn matches_the_position_loop()
	{
		let t = TiltRefErr::new(9.81, 1.0, 1.0, 0.5236).unwrap();
		let pl = PositionLoop::from_plant(9.81, 1.0, 1.0, 0.5236f32 as f64).unwrap();
		for h in [[0.3f32, -0.2, 0.05, 0.4], [0.0, 0.0, 0.0, 0.0], [-1.1, 0.7, -0.3, 0.2], [40.0, -40.0, 0.0, 0.0]]
		{
			let (r, p) = t.tilt_ref(h);
			let (rd, pd) = pl.tilt_ref(h[0] as f64, h[2] as f64, h[1] as f64, h[3] as f64);
			assert!((r as f64 - rd).abs() < 1e-6 && (p as f64 - pd).abs() < 1e-6, "{h:?}: ({r}, {p}) vs ({rd}, {pd})");
		}
		let (r, p) = t.tilt_ref([40.0, -40.0, 0.0, 0.0]);
		assert_eq!((r, p), (0.5236, 0.5236), "a large error saturates at the tilt clamp");
	}

	/// CTRL-144 B: the thrust reference is |a_cmd + g ẑ| of the same command the tilt law maps.
	#[test]
	fn thrust_ref_is_the_command_magnitude()
	{
		let t = TiltRefErr::new(9.81, 1.2, 0.9, 0.5236).unwrap();
		let (h, ev, ar) = ([0.3f32, -0.2, 0.05, 0.4], [0.1f32, -0.3], [2.0f32, -1.5]);
		let (w2, c2) = (1.2f64 * 1.2, 2.0 * 0.9 * 1.2);
		for a in [Some(ar), None]
		{
			let (fx, fy) = a.map_or((0.0, 0.0), |v| (v[0] as f64, v[1] as f64));
			let ax = fx + w2 * h[0] as f64 + c2 * ev[0] as f64;
			let ay = fy + w2 * h[1] as f64 + c2 * ev[1] as f64;
			let want = (ax * ax + ay * ay + 9.81f64 * 9.81).sqrt();
			let got = t.thrust_ref_track(h, ev, a) as f64;
			assert!((got - want).abs() < 1e-5, "{a:?}: {got} vs {want}");
		}
		assert_eq!(t.thrust_ref_track([0.0; 4], [0.0; 2], Some([0.0; 2])), 9.81f32, "at rest the reference is g");
	}

	#[test]
	fn refuses_a_degenerate_loop()
	{
		assert!(TiltRefErr::new(0.0, 1.0, 1.0, 0.5).is_err());
		assert!(TiltRefErr::new(9.81, 0.0, 1.0, 0.5).is_err());
		assert!(TiltRefErr::new(9.81, 1.0, 1.0, 2.0).is_err());
	}
}
