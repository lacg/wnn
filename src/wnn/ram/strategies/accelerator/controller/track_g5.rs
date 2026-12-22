//! CTRL-101 Amendment 2 (Luiz 01/12/2026, docs/papers/tracking_attitude_ref_and_tilt_limit.md):
//! the G5 attitude-error reference under TRACKING is the EXACT thrust-vector map — every
//! tracking controller in the literature builds z_B,des = a_des/‖a_des‖ (Mellinger-Kumar 2011,
//! Lee 2010, Faessler 2018, Sun 2022, Crazyswarm, the CF firmware Mellinger / Lee /
//! Brescianini). Attitude error stays OUR secondary metric (no paper reports one during
//! tracking); position RMSE is the headline.
//!
//! THE REFERENCE QUATERNION, f32, built from the thrust vector without trigonometry:
//!   a = (a_ff + ωn²·e) + 2ζωn·ev     (a_ff = a(k+lead) + k_d·v(k+lead), e / ev at row k)
//!   pitch: (cos, sin) = (g, a_x)/√(a_x² + g²)          = atan2(a_x, g)
//!   roll:  (cos, sin) = (√(a_x² + g²), −a_y)/‖(a, g)‖   = asin(−a_y/‖a + g ẑ‖)
//! each clamped to ±max_tilt (cos below cos(max) ⇒ (cos max, ±sin max)), then the half angles
//! (√((1 + cos)/2), sin / (2·cos½)) and the ZYX yaw-0 product. Only + − × ÷ √ and
//! copysign: the Metal twin (controller_rollout.metal tilt_ref_quat_track, strict FP) is
//! BIT-IDENTICAL (ctrl101_metal_tests). The tilt it encodes is PositionLoop::tilt_ref_track's.
//!
//! CTRL-117 (ABI 85): which row `l` is — k + lead (`led`, the teacher's feed-forward, ABI ≤ 84)
//! or k itself (`now`) — is the caller's (AttErrRef::track_quat / the kernel's trk_att_lead;
//! track_att_ref.rs). This function is unchanged.

/// [ωn², 2ζωn, k_d, g, cos max_tilt, sin max_tilt] — every value the kernel holds as f32.
pub(crate) type G5Consts = [f32; 6];

/// The constants from the position loop's f32 shape [b_xy = g, ωn, ζ, max_tilt] and the drag
/// constant — the SAME f32 expressions the kernel evaluates (w2 = ω·ω, c2 = 2·ζ·ω), and the
/// clamp's cos / sin computed once host-side in f64 (the Metal host passes these two floats).
pub(crate) fn g5_consts(shape: [f32; 4], k_d: f32) -> G5Consts
{
	let [g, w, z, m] = shape;
	[w * w, 2.0 * z * w, k_d, g, (m as f64).cos() as f32, (m as f64).sin() as f32]
}

/// (cos, sin) of a clamped angle given its unclamped (cos, sin) — `sin_src` carries the sign.
#[inline]
fn clamp_cs(c: f32, s: f32, cos_m: f32, sin_m: f32) -> (f32, f32)
{
	if c < cos_m { (cos_m, sin_m.copysign(s)) } else { (c, s) }
}

/// (cos, sin) of HALF the angle whose (cos, sin) is given, for |angle| < π/2 (the clamp keeps it there).
/// CTRL-176 (ABI 117): sin(a/2) = sin a / (2·cos(a/2)); √((1 − c)/2) lost every digit near zero, where c rounds to 1.
#[inline]
fn half(c: f32, s: f32) -> (f32, f32)
{
	let ch = ((1.0 + c) / 2.0).sqrt();
	(ch, s / (2.0 * ch))
}

/// The G5 reference quaternion (w, x, y, z) at row `r` / lead row `l` of the table against the
/// TRUE state s = [x, y, vx, vy].
pub(crate) fn track_g5_quat(r: &[f32; 6], l: &[f32; 6], s: [f32; 4], k: &G5Consts) -> [f32; 4]
{
	let [w2, c2, kd, g, cm, sm] = *k;
	let ax = ((l[4] + kd * l[2]) + w2 * (r[0] - s[0])) + c2 * (r[2] - s[2]);
	let ay = ((l[5] + kd * l[3]) + w2 * (r[1] - s[1])) + c2 * (r[3] - s[3]);
	thrust_quat(ax, ay, g, cm, sm)
}

/// CTRL-176 (ABI 117, Luiz 22/12/2026): the HOLD reference is the same exact map with the target at
/// the origin at rest, so every controller's hover error is read against ONE formula (before, a
/// scorer without a reference table used the linearised tilt = a/g).
pub(crate) fn hold_g5_quat(s: [f32; 4], k: &G5Consts) -> [f32; 4]
{
	track_g5_quat(&[0.0; 6], &[0.0; 6], s, k)
}

/// The yaw-0 quaternion whose thrust axis points along (a_x, a_y, g), each tilt clamped.
#[inline]
fn thrust_quat(ax: f32, ay: f32, g: f32, cm: f32, sm: f32) -> [f32; 4]
{
	let hp = (ax * ax + g * g).sqrt();
	let (cp, sp) = clamp_cs(g / hp, ax / hp, cm, sm);
	let n = (ax * ax + ay * ay + g * g).sqrt();
	let (cr, sr) = clamp_cs(hp / n, -ay / n, cm, sm);
	let ((chr, shr), (chp, shp)) = (half(cr, sr), half(cp, sp));
	[chr * chp, shr * chp, chr * shp, -shr * shp]
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::position_loop::PositionLoop;

	/// CTRL-176: the hold reference IS the tracking reference on an all-zero table, bit for bit, so a
	/// rival scored without a table and a learned controller scored on the zero table read one formula.
	#[test]
	fn hold_is_the_zero_table()
	{
		let k = g5_consts([9.81, 1.0, 1.0, 40f32.to_radians()], 0.78);
		for s in [[0.0f32; 4], [0.4, -0.3, 0.1, 0.9], [-3.0, 9.0, 2.0, -7.0]]
		{
			let (a, b) = (hold_g5_quat(s, &k), track_g5_quat(&[0.0; 6], &[0.0; 6], s, &g5_consts([9.81, 1.0, 1.0, 40f32.to_radians()], 0.0)));
			assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "{s:?}");
		}
	}

	/// CTRL-176: a tilt of 1e-4° to 1° keeps its digits (√((1 − cos)/2) read it as 0 or 0.0198°).
	#[test]
	fn small_tilts_are_encoded()
	{
		let k = g5_consts([9.81, 1.0, 1.0, 0.7], 0.0);
		for deg in [1e-4f64, 1e-3, 1e-2, 0.1, 1.0]
		{
			let ax = 9.81 * deg.to_radians().tan();
			let q = track_g5_quat(&[0.0; 6], &[0.0, 0.0, 0.0, 0.0, ax as f32, 0.0], [0.0; 4], &k);
			let got = (2.0 * (q[2] as f64).asin()).to_degrees();
			assert!((got - deg).abs() < 1e-6 * deg.max(1e-3), "{deg} deg encoded as {got}");
		}
	}

	/// The quaternion encodes PositionLoop::tilt_ref_track's (roll, pitch) — the exact map — to
	/// f32 rounding, clamped and unclamped; at rest on the reference it is the flatness tilt.
	#[test]
	fn encodes_the_exact_map()
	{
		let m = 40f64.to_radians();
		let pl = PositionLoop::from_plant(9.81, 1.0, 1.0, m).unwrap();
		let k = g5_consts([9.81, 1.0, 1.0, m as f32], 0.0);
		for (ax, ay) in [(0.0f32, 0.0f32), (3.1, -4.4), (-6.0, 2.5), (0.4, 6.45), (20.0, -15.0)]
		{
			let l = [0.0, 0.0, 0.0, 0.0, ax, ay];
			let q = track_g5_quat(&[0.0; 6], &l, [0.0; 4], &k);
			let t = pl.tilt_ref_track([0.0; 2], [0.0; 2], [ax as f64, ay as f64], 0.0);
			let (sr, cr) = (0.5 * t.roll).sin_cos();
			let (sp, cp) = (0.5 * t.pitch).sin_cos();
			let want = [cr * cp, sr * cp, cr * sp, -sr * sp];
			for i in 0..4
			{
				assert!((q[i] as f64 - want[i]).abs() < 2e-6, "a ({ax}, {ay}): {q:?} vs {want:?}");
			}
		}
	}
}
