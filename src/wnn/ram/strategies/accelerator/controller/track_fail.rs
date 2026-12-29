//! CTRL-110 (experiment-design ruling 04/12/2026, docs/ctrl110_ppo_selection_ruling.md §3.4): the
//! TRACK-FAIL verdict, ONE definition for every TEST row (WNN, MLP, PPO, rivals; hold and tracking).
//!
//! An episode is LOST when the sim diverges, or when the 3-D distance of the TRUE position from its
//! reference (the tracking reference row, or the hold setpoint: origin at the target altitude) is
//! non-finite or exceeds `fail_m` at any post-step sample. With `fail_m` = the track's crash_m this
//! is exactly ref_table::TrackEpisode::sample's D7 crash rule (pinned by a test), so on the figure-8
//! read the count equals the sink's `crashed` flags; on HOLD it is the same rule against the setpoint.
//! Without a position (translation off) only divergence can count.
//!
//! MEASUREMENT ONLY: it reads what the scorer already computed and never feeds back, and it is
//! never built unless the caller passes `fail_out` (score_controllers_cpu, score_classical_baseline).
//! Separate from `stable` / `fails` (the teacher-referenced attitude criterion): a policy can be
//! attitude-"unstable" and still on track, and vice versa.
//!
//! CTRL-114 (ABI 84, Luiz 04/12/2026, docs/ctrl114_failure_definitions_vs_literature.md §3.1): the
//! same accumulator carries the LITERATURE block of the standard tables (opt-in `lit_out`):
//!   * tilt err — the roll/pitch-only attitude error: the angle between the reference's and the true
//!     THRUST axes (body z in world = R(q)·e_z, the third column of R; controller.rs
//!     step_translation). Heading-invariant. Sampled on exactly the steps err° is (after the step,
//!     against the same `AttErrRef::ref_quat`, LEVEL = identity), averaged per episode, a 0-step
//!     episode adds 0 — the err° episodes and window. tilt ≤ the geodesic err always, with
//!     equality when the relative rotation has no heading part.
//!   * pos (succ) / tilt (succ) — the per-episode means summed over the episodes that did NOT
//!     track-fail (SimpleFlight / Eschmann: error over the successful trials only). The per-step
//!     pos is the scorer's own pos3d value, so with no track-fail pos (succ) == pos bit for bit.

/// The literature's loss-of-track distance (SimpleFlight `reset_thres: 1.`, Track.yaml line 20; our
/// D7 rule).
pub(crate) const TRACK_FAIL_M: f64 = 1.0;

/// CTRL-114: floats per controller of the `lit_out` record (`TrackFailAcc::lit_flat`).
pub(crate) const LIT_FLOATS: usize = 4;

/// The roll/pitch-only attitude error (rad): the angle between the thrust axes (body z in world) of
/// `q_ref` (None = level) and `q`, both (w, x, y, z). atan2(|a×b|, a·b) — exact near 0, unlike acos.
///
/// CTRL-173 (ABI 114): STRICT f32 through atan2_det — the kernel's `ain_tilt` twin, op for op.
pub(crate) fn tilt_angle(q_ref: Option<[f32; 4]>, q: [f32; 4]) -> f32
{
	let a = thrust_axis(q_ref.unwrap_or([1.0, 0.0, 0.0, 0.0]));
	let b = thrust_axis(q);
	let cx = a[1] * b[2] - a[2] * b[1];
	let cy = a[2] * b[0] - a[0] * b[2];
	let cz = a[0] * b[1] - a[1] * b[0];
	let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
	ram_core::det_math::atan2_det((cx * cx + cy * cy + cz * cz).sqrt(), dot)
}

/// Body z in world of an (unnormalised) (w, x, y, z) quaternion: R(q)·ẑ with the 2/|q|² scale.
fn thrust_axis(q: [f32; 4]) -> [f32; 3]
{
	let [w, x, y, z] = q;
	let n2 = w * w + x * x + y * y + z * z;
	let s = if n2 > 0.0 { 2.0 / n2 } else { 0.0 };
	[s * (x * z + w * y), s * (y * z - w * x), 1.0 - s * (x * x + y * y)]
}

/// Floats per (genome, episode) of the kernel's fail/lit record (`FailEp::from_kernel`).
pub(crate) const FAIL_EP_FLOATS: usize = 5;

/// ONE episode's track-fail / literature sums, f32 in the kernel's order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FailEp
{
	pub(crate) lost: bool,
	pub(crate) tilt: f32,
	pub(crate) tilt_n: u32,
	pub(crate) pos: f32,
	pub(crate) pos_n: u32,
}

impl FailEp
{
	/// [lost, Σtilt, n_tilt, Σpos, n_pos] (counts exact in f32: steps < 2^24).
	pub(crate) fn from_kernel(v: &[f32]) -> Self
	{
		FailEp { lost: v[0] != 0.0, tilt: v[1], tilt_n: v[2] as u32, pos: v[3], pos_n: v[4] as u32 }
	}
}

/// The run accumulator: per-episode f32 sums (FailEp), folded in f64 by `push_episode` (the ONE host
/// aggregation the CPU scorers and the Metal readback share).
#[derive(Clone, Debug)]
pub(crate) struct TrackFailAcc
{
	fail_m: f32,
	ep: FailEp,
	lost: usize,
	episodes: usize,
	tilt_all: f64,
	n_succ: usize,
	tilt_succ: f64,
	pos_succ: f64,
	/// CTRL-219: every episode's own mean tilt err, degrees (`tilt_episodes_out`).
	tilts: Vec<f64>,
}

impl TrackFailAcc
{
	pub(crate) fn new(fail_m: f64) -> Self
	{
		TrackFailAcc { fail_m: fail_m as f32, ep: FailEp::default(), lost: 0, episodes: 0, tilt_all: 0.0, n_succ: 0, tilt_succ: 0.0, pos_succ: 0.0, tilts: Vec::new() }
	}

	pub(crate) fn check_m(fail_m: f64, who: &str) -> Result<(), String>
	{
		if fail_m.is_finite() && fail_m > 0.0
		{
			Ok(())
		}
		else
		{
			Err(format!("{who}: fail_m must be finite and > 0 (got {fail_m})"))
		}
	}

	pub(crate) fn begin_episode(&mut self)
	{
		self.ep = FailEp::default();
	}

	#[inline]
	pub(crate) fn tilt(&mut self, q_ref: Option<[f32; 4]>, q: [f32; 4])
	{
		self.ep.tilt += tilt_angle(q_ref, q);
		self.ep.tilt_n += 1;
	}

	#[inline]
	pub(crate) fn pos(&mut self, pos3d: f32)
	{
		self.ep.pos += pos3d;
		self.ep.pos_n += 1;
	}

	/// The step's offset from the reference (m); lost once it is non-finite or beyond fail_m.
	#[inline]
	pub(crate) fn sample(&mut self, d: [f32; 3])
	{
		let e3 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
		if !e3.is_finite() || e3 > self.fail_m
		{
			self.ep.lost = true;
		}
	}

	pub(crate) fn diverged(&mut self)
	{
		self.ep.lost = true;
	}

	pub(crate) fn end_episode(&mut self)
	{
		let ep = self.ep;
		self.push_episode(&ep);
		self.ep = FailEp::default();
	}

	/// Fold one episode (CPU: its own FailEp; Metal: the kernel's record).
	pub(crate) fn push_episode(&mut self, ep: &FailEp)
	{
		// The per-episode means in f32, the scorer row's own division (EpisodeAcc::finish), so pos (succ)
		// IS the row's pos when no episode is lost.
		let tilt = if ep.tilt_n > 0 { (ep.tilt / ep.tilt_n as f32) as f64 } else { 0.0 };
		let pos = if ep.pos_n > 0 { (ep.pos / ep.pos_n as f32) as f64 } else { 0.0 };
		self.tilt_all += tilt;
		self.tilts.push(tilt.to_degrees());
		if !ep.lost
		{
			self.n_succ += 1;
			self.tilt_succ += tilt;
			self.pos_succ += pos;
		}
		self.lost += ep.lost as usize;
		self.episodes += 1;
	}

	pub(crate) fn lit_flat(&self) -> [f64; LIT_FLOATS]
	{
		[self.n_succ as f64, self.tilt_all, self.tilt_succ, self.pos_succ]
	}

	/// One value per episode, in episode order: the mean tilt err over the steps it flew, degrees.
	pub(crate) fn tilts_deg(&self) -> &[f64]
	{
		&self.tilts
	}

	pub(crate) fn flat(&self) -> [f64; 2]
	{
		[self.lost as f64, self.episodes as f64]
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn track_fail_rule_matches_the_d7_crash_rule()
	{
		let cases: [[f64; 3]; 6] = [[0.0; 3], [0.6, 0.6, 0.5], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0 + 1e-6], [f64::NAN, 0.0, 0.0], [3.0, 4.0, 0.0]];
		for d in cases
		{
			let mut a = TrackFailAcc::new(TRACK_FAIL_M);
			a.begin_episode();
			a.sample(d.map(|v| v as f32));
			a.end_episode();
			let mut te = crate::ref_table::TrackEpisode::default();
			te.sample(1, d, true, TRACK_FAIL_M);
			assert_eq!(a.flat()[0] == 1.0, te.crashed, "d {d:?}");
		}
		let mut a = TrackFailAcc::new(1.0);
		for k in 0..4
		{
			a.begin_episode();
			if k == 1
			{
				a.diverged();
			}
			if k == 2
			{
				a.sample([2.0, 0.0, 0.0]);
				a.sample([0.0, 0.0, 0.0]); // recovering does not un-lose the episode
			}
			a.end_episode();
		}
		assert_eq!(a.flat(), [2.0, 4.0]);
		assert!(TrackFailAcc::check_m(0.0, "t").is_err() && TrackFailAcc::check_m(f64::NAN, "t").is_err());
	}

	fn quat(axis: [f64; 3], angle: f64) -> [f32; 4]
	{
		let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
		let s = (angle * 0.5).sin() / n;
		[(angle * 0.5).cos() as f32, (axis[0] * s) as f32, (axis[1] * s) as f32, (axis[2] * s) as f32]
	}

	fn mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4]
	{
		let [aw, ax, ay, az] = a;
		let [bw, bx, by, bz] = b;
		[
			aw * bw - ax * bx - ay * by - az * bz,
			aw * bx + ax * bw + ay * bz - az * by,
			aw * by - ax * bz + ay * bw + az * bx,
			aw * bz + ax * by - ay * bx + az * bw,
		]
	}

	/// The scorer's geodesic angle (controller.rs attitude_error: 2·acos|q·t|), evaluated in f64 as
	/// 2·atan2(|v|, |w|) of t⁻¹ ⊗ q so that small angles are exact (acos loses ~sqrt(eps) near 0).
	fn geodesic(t: [f32; 4], q: [f32; 4]) -> f64
	{
		let n = |v: [f32; 4]| -> [f64; 4] {
			let v = v.map(|x| x as f64);
			let m = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
			v.map(|x| x / m)
		};
		let ([tw, tx, ty, tz], [qw, qx, qy, qz]) = (n(t), n(q));
		let (tx, ty, tz) = (-tx, -ty, -tz);
		let w = tw * qw - tx * qx - ty * qy - tz * qz;
		let x = tw * qx + tx * qw + ty * qz - tz * qy;
		let y = tw * qy - tx * qz + ty * qw + tz * qx;
		let z = tw * qz + tx * qy - ty * qx + tz * qw;
		2.0 * (x * x + y * y + z * z).sqrt().atan2(w.abs())
	}

	#[test]
	fn ctrl114_tilt_hand_computed()
	{
		let (r10, p30) = (10f64.to_radians(), 0.3f64);
		// level reference: a pure roll / pitch tilts by exactly its angle (f32 quaternion rounding only)
		assert!((tilt_angle(None, quat([1.0, 0.0, 0.0], r10)) as f64 - r10).abs() < 1e-6);
		assert!((tilt_angle(None, quat([0.0, 1.0, 0.0], p30)) as f64 - p30).abs() < 1e-6);
		// a pure heading change does not tilt the thrust axis at all
		assert!(tilt_angle(None, quat([0.0, 0.0, 1.0], 30f64.to_radians())).abs() < 1e-6);
		// roll 0.4 rad reference vs pitch 0.3 rad: body z = [0, -sin 0.4, cos 0.4] and [sin 0.3, 0, cos 0.3],
		// so the angle is acos(cos 0.4 · cos 0.3) = acos(0.921061 · 0.955336) = acos(0.879923) = 0.49510 rad
		let want = (0.4f64.cos() * 0.3f64.cos()).acos();
		assert!((want - 0.495_10).abs() < 1e-5, "hand value {want}");
		assert!((tilt_angle(Some(quat([1.0, 0.0, 0.0], 0.4)), quat([0.0, 1.0, 0.0], 0.3)) as f64 - want).abs() < 1e-6);
		// roll 10 deg then yaw 30 deg about the body z: the thrust axis is the rolled one, tilt = 10 deg,
		// while the geodesic grows to 2·acos(cos 5° · cos 15°) = 31.55 deg
		let q = mul(quat([1.0, 0.0, 0.0], r10), quat([0.0, 0.0, 1.0], 30f64.to_radians()));
		assert!((tilt_angle(None, q) as f64 - r10).abs() < 1e-6);
		let g = geodesic([1.0, 0.0, 0.0, 0.0], q);
		assert!((g - 2.0 * (5f64.to_radians().cos() * 15f64.to_radians().cos()).acos()).abs() < 1e-6);
	}

	#[test]
	fn ctrl114_tilt_le_geodesic_equal_without_heading()
	{
		let mut s = 0x9e37_79b9_7f4a_7c15u64;
		let mut u = || {
			s ^= s << 13;
			s ^= s >> 7;
			s ^= s << 17;
			(s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
		};
		for _ in 0..2000
		{
			let r = quat([u(), u(), u()], 3.0 * u());
			let q = quat([u(), u(), u()], 3.0 * u());
			assert!(tilt_angle(Some(r), q) as f64 <= geodesic(r, q) + 1e-6, "tilt > geodesic for {r:?} {q:?}");
			// no heading error: q = r ⊗ (a rotation about a horizontal axis of r's body) — equality
			let h = quat([u(), u(), 0.0], 3.0 * u());
			let q0 = mul(r, h);
			assert!((tilt_angle(Some(r), q0) as f64 - geodesic(r, q0)).abs() < 2e-5, "no-yaw case differs: {r:?} {h:?}");
		}
	}

	#[test]
	fn ctrl114_lit_sums_hand_computed()
	{
		let mut a = TrackFailAcc::new(1.0);
		// ep 0: success, tilt samples 0.1 / 0.3, pos 0.2 / 0.4
		a.begin_episode();
		a.tilt(None, quat([1.0, 0.0, 0.0], 0.1));
		a.tilt(None, quat([1.0, 0.0, 0.0], 0.3));
		a.pos(0.2);
		a.pos(0.4);
		a.end_episode();
		// ep 1: lost (> 1 m), tilt 0.5, pos 2.0
		a.begin_episode();
		a.tilt(None, quat([0.0, 1.0, 0.0], 0.5));
		a.sample([2.0, 0.0, 0.0]);
		a.pos(2.0);
		a.end_episode();
		// ep 2: diverged at once — no samples, adds 0 to the all-episode tilt
		a.begin_episode();
		a.diverged();
		a.end_episode();
		assert_eq!(a.flat(), [2.0, 3.0]);
		let [n, ta, ts, ps] = a.lit_flat();
		assert_eq!(n, 1.0);
		assert!((ta - (0.2 + 0.5)).abs() < 1e-6, "{ta}");
		assert!((ts - 0.2).abs() < 1e-6, "{ts}");
		assert!((ps - 0.3).abs() < 1e-7, "{ps}"); // f32 per-episode sums (CTRL-173)
	}
}
