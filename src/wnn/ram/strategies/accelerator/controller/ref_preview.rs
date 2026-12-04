//! CTRL-110 (ABI 84): the REFERENCE-PREVIEW block — N future reference offsets
//! Δp_j = p_ref(t + j·Δτ) − p_meas, j = 1..N, as SimpleFlight's actor reads them (Chen et al.
//! 2025, RA-L, §IV-B: "the relative positions of the quadrotor to the next N reference
//! trajectory points in the world frame e_W ... N = 10, with each point spaced by 0.05 s").
//!
//! ONE shared component (docs/ctrl108_literature_mlp_and_trl2_improvement_plan.md §3.2 (b) and
//! lever 3): the SimpleFlight MLP rival reads it now; the WNN's preview rows (lever 3) are the
//! same block appended to the feature layout later. The host computes it from the SAME f32
//! reference table every consumer reads (ref_table.rs: row k = the reference at the start of
//! physical step k) and hands it to the controller (WnnController::set_preview_obs), exactly as
//! the CTRL-101 rows are fed (episode_regime::feed_horizontal_obs is the one CPU definition).
//!
//! VALUES: 3 per point, [Δx, Δy, Δz]. x/y from the table row k + j·stride (clamped to the
//! table's last row — a table built with `RefTable::build_tail` carries the rows the preview
//! reaches, so the clamp only bites on a table built without that tail); z = z_ref − z_meas (the
//! tracking reference is planar: its altitude is the run's constant target, so every point
//! carries the same Δz). No reference armed (the hold task) ⇒ the target is the origin at
//! z_ref, i.e. Δp_j = (−x, −y, z_ref − z) for every j — the zero table's value, bit for bit.
//!
//! FRAMES: `World` = SimpleFlight (e_W; the paper's choice, the default). `Body` = DATT's
//! (Huang et al. 2023, App. A: the world-frame variant "failed" there) — R^T·Δp with R the
//! student's SENSED attitude (its Mahony estimate, body→world). The host always feeds the
//! WORLD offsets (`compute_into`); the consumer applies the frame (`apply_frame`) with THIS
//! step's estimate — the host feed runs before compute_features steps the estimator, so
//! rotating there would read the previous step's attitude. Body without an estimate is refused
//! (never silently the world frame).
//!
//! ARITHMETIC (the parity contract for a future Metal twin): f32; one subtraction per
//! component; the body rotation is the explicit row-major R^T product of `rot_matrix`
//! (mul then two fused adds, `f32::mul_add`, in ascending column order).

use crate::ref_table::RefTable;

/// The largest preview the block accepts (points and horizon). DATT's ablation went to 20
/// points / 1.2 s; anything past a few seconds is a units mistake.
pub(crate) const MAX_PREVIEW_POINTS: usize = 64;
pub(crate) const MAX_PREVIEW_HORIZON_S: f64 = 2.0;

/// The frame the offsets are expressed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreviewFrame
{
	World,
	Body,
}

impl PreviewFrame
{
	pub(crate) fn parse(s: &str) -> Result<Self, String>
	{
		match s
		{
			"world" => Ok(Self::World),
			"body" => Ok(Self::Body),
			_ => Err(format!("preview frame {s:?}: need world | body")),
		}
	}

	pub(crate) fn name(self) -> &'static str
	{
		match self
		{
			Self::World => "world",
			Self::Body => "body",
		}
	}
}

/// N points spaced `stride_s` apart, in `frame`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RefPreview
{
	points: usize,
	stride_s: f64,
	frame: PreviewFrame,
}

impl RefPreview
{
	/// SimpleFlight's block: 10 points, 0.05 s apart (0.5 s), world frame.
	pub(crate) const SIMPLEFLIGHT: RefPreview = RefPreview { points: 10, stride_s: 0.05, frame: PreviewFrame::World };

	pub(crate) fn new(points: usize, stride_s: f64, frame: PreviewFrame) -> Result<Self, String>
	{
		if points == 0 || points > MAX_PREVIEW_POINTS
		{
			return Err(format!("preview points {points}: need 1..={MAX_PREVIEW_POINTS}"));
		}
		if !(stride_s.is_finite() && stride_s > 0.0 && stride_s * points as f64 <= MAX_PREVIEW_HORIZON_S + 1e-12)
		{
			return Err(format!(
				"preview stride {stride_s} s x {points} points: need a finite stride > 0 and a horizon <= {MAX_PREVIEW_HORIZON_S} s"
			));
		}
		Ok(Self { points, stride_s, frame })
	}

	pub(crate) fn points(&self) -> usize
	{
		self.points
	}

	pub(crate) fn stride_s(&self) -> f64
	{
		self.stride_s
	}

	pub(crate) fn frame(&self) -> PreviewFrame
	{
		self.frame
	}

	/// Floats in the block (3 per point).
	pub(crate) fn dim(&self) -> usize
	{
		3 * self.points
	}

	/// The point spacing in physical steps — THE rounding is the reference table's (half away
	/// from zero, RefTable::step_count), at least one step.
	pub(crate) fn stride_steps(&self, dt: f64) -> Result<usize, String>
	{
		Ok(RefTable::step_count(self.stride_s, dt)?.max(1))
	}

	/// The rows past step k the block reads (points · stride) — the tail a table needs so the
	/// furthest point is never clamped.
	#[cfg(test)]
	pub(crate) fn horizon_steps(&self, dt: f64) -> Result<usize, String>
	{
		Ok(self.points * self.stride_steps(dt)?)
	}

	/// The block's canonical spelling (round-trips through `parse_args`).
	pub(crate) fn spelling(&self) -> String
	{
		format!("preview:{}:{}:{}", self.points, self.stride_s, self.frame.name())
	}

	/// From the `N:STRIDE_S:FRAME` arguments of `preview:...` (all optional: defaults are
	/// SimpleFlight's 10 : 0.05 : world).
	pub(crate) fn parse_args(args: &[&str]) -> Result<Self, String>
	{
		let d = Self::SIMPLEFLIGHT;
		let points = match args.first()
		{
			Some(s) => s.parse::<usize>().map_err(|e| format!("preview points {s:?}: {e}"))?,
			None => d.points,
		};
		let stride_s = match args.get(1)
		{
			Some(s) => s.parse::<f64>().map_err(|e| format!("preview stride {s:?}: {e}"))?,
			None => d.stride_s,
		};
		let frame = match args.get(2)
		{
			Some(s) => PreviewFrame::parse(s)?,
			None => d.frame,
		};
		if args.len() > 3
		{
			return Err(format!("preview: at most N:STRIDE_S:FRAME, got {args:?}"));
		}
		Self::new(points, stride_s, frame)
	}

	/// THE block at physical step k, in the WORLD frame. `reference` = the armed table and step
	/// k (None ⇒ hold: the origin), `m` = the MEASURED state [x, y, z, vx, vy, vz] the student
	/// reads, `z_ref` the constant altitude target. `out` is cleared and refilled (3·N floats).
	pub(crate) fn compute_into(&self, reference: Option<(&RefTable, usize)>, m: [f32; 6], z_ref: f32, stride_steps: usize, out: &mut Vec<f32>)
	{
		out.clear();
		let dz = z_ref - m[2];
		for j in 1..=self.points
		{
			let (dx, dy) = match reference
			{
				Some((tab, k)) =>
				{
					let p = tab.p_ref(k + j * stride_steps);
					(p[0] - m[0], p[1] - m[1])
				}
				None => (-m[0], -m[1]),
			};
			out.extend_from_slice(&[dx, dy, dz]);
		}
	}

	/// The block in its frame: `world` (compute_into's output) copied as-is, or rotated into
	/// the body frame by the student's estimate `q_est` (body→world [w, x, y, z]) — refused
	/// without one. `out` is cleared and refilled.
	pub(crate) fn apply_frame(&self, world: &[f32], q_est: Option<[f32; 4]>, out: &mut Vec<f32>) -> Result<(), String>
	{
		out.clear();
		match self.frame
		{
			PreviewFrame::World => out.extend_from_slice(world),
			PreviewFrame::Body =>
			{
				let r = rot_matrix(q_est.ok_or("preview (body frame): no attitude estimate this step")?);
				for d in world.chunks_exact(3)
				{
					out.extend_from_slice(&mul_rt(&r, [d[0], d[1], d[2]]));
				}
			}
		}
		Ok(())
	}
}

/// R (row-major, body→world) of a unit quaternion [w, x, y, z] — the rotation
/// `controller::rotate_body_to_world` applies. f32, the textbook expansion.
pub(crate) fn rot_matrix(q: [f32; 4]) -> [f32; 9]
{
	let [w, x, y, z] = q;
	let (xx, yy, zz) = (x * x, y * y, z * z);
	let (xy, xz, yz) = (x * y, x * z, y * z);
	let (wx, wy, wz) = (w * x, w * y, w * z);
	[
		1.0 - 2.0 * (yy + zz),
		2.0 * (xy - wz),
		2.0 * (xz + wy),
		2.0 * (xy + wz),
		1.0 - 2.0 * (xx + zz),
		2.0 * (yz - wx),
		2.0 * (xz - wy),
		2.0 * (yz + wx),
		1.0 - 2.0 * (xx + yy),
	]
}

/// R^T·v for a row-major R (world → body).
#[inline]
fn mul_rt(r: &[f32; 9], v: [f32; 3]) -> [f32; 3]
{
	let col = |c: usize| r[c].mul_add(v[0], r[3 + c].mul_add(v[1], r[6 + c] * v[2]));
	[col(0), col(1), col(2)]
}

#[cfg(test)]
mod tests
{
	use super::*;
	use crate::ref_traj::{Fig8, RefTraj};

	fn fig8_table(tail: usize) -> RefTable
	{
		RefTable::build_tail(&RefTraj::Fig8(Fig8::test(3.5, 1.0).unwrap()), 2000, 0.001, 150, tail)
	}

	/// World frame: Δp_j = row(k + j·stride) − p, Δz = z_ref − z, 3 floats per point, j from 1.
	#[test]
	fn world_offsets_are_table_rows_minus_measurement()
	{
		let t = fig8_table(500);
		let p = RefPreview::SIMPLEFLIGHT;
		let s = p.stride_steps(0.001).unwrap();
		assert_eq!((s, p.horizon_steps(0.001).unwrap(), p.dim()), (50, 500, 30));
		let m = [0.1f32, -0.2, 0.9, 0.0, 0.0, 0.0];
		let mut out = Vec::new();
		p.compute_into(Some((&t, 1200)), m, 1.0, s, &mut out);
		assert_eq!(out.len(), 30);
		for j in 1..=10
		{
			let r = t.p_ref(1200 + 50 * j);
			assert_eq!(out[3 * (j - 1)..3 * j], [r[0] - 0.1, r[1] + 0.2, 1.0 - 0.9f32]);
		}
	}

	/// Hold (no reference) is the zero table's value bit for bit.
	#[test]
	fn hold_equals_the_zero_table()
	{
		let zero = RefTable::build_tail(&RefTraj::Hold, 100, 0.001, 150, 500);
		let p = RefPreview::new(4, 0.02, PreviewFrame::World).unwrap();
		let m = [0.3f32, 0.4, 1.1, 0.0, 0.0, 0.0];
		let (mut a, mut b) = (Vec::new(), Vec::new());
		p.compute_into(None, m, 1.0, 20, &mut a);
		p.compute_into(Some((&zero, 37)), m, 1.0, 20, &mut b);
		assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
	}

	/// Body frame = R^T Δp with R the estimate's rotation; a yaw of 90° maps world +x to body −y.
	#[test]
	fn body_frame_rotates_by_the_sensed_attitude()
	{
		let p = RefPreview::new(1, 0.05, PreviewFrame::Body).unwrap();
		let h = std::f32::consts::FRAC_1_SQRT_2;
		let q = [h, 0.0, 0.0, h]; // yaw +90°
		let (mut w, mut out) = (Vec::new(), Vec::new());
		p.compute_into(None, [-1.0, 0.0, 1.0, 0.0, 0.0, 0.0], 1.0, 50, &mut w);
		assert_eq!(w, [1.0, 0.0, 0.0]);
		p.apply_frame(&w, Some(q), &mut out).unwrap();
		assert!((out[0] - 0.0).abs() < 1e-6 && (out[1] + 1.0).abs() < 1e-6 && out[2].abs() < 1e-6, "{out:?}");
		assert!(p.apply_frame(&w, None, &mut out).is_err(), "body frame without an estimate is refused");
		let world = RefPreview::new(1, 0.05, PreviewFrame::World).unwrap();
		world.apply_frame(&w, None, &mut out).unwrap();
		assert_eq!(out, w, "the world frame is the host's block verbatim");
	}

	/// rot_matrix applies the same rotation as the sim's q·v·q*.
	#[test]
	fn rot_matrix_matches_quaternion_rotation()
	{
		let n = (0.3f32 * 0.3 + 0.2 * 0.2 + 0.5 * 0.5 + 0.7 * 0.7).sqrt();
		let q = [0.7 / n, 0.3 / n, -0.2 / n, 0.5 / n];
		let r = rot_matrix(q);
		let v = [0.4f32, -1.3, 0.25];
		let want = crate::controller::rotate_body_to_world_pub(q, v);
		for i in 0..3
		{
			let got = r[3 * i] * v[0] + r[3 * i + 1] * v[1] + r[3 * i + 2] * v[2];
			assert!((got - want[i]).abs() < 1e-5, "row {i}: {got} vs {}", want[i]);
		}
		let back = mul_rt(&r, want);
		for i in 0..3
		{
			assert!((back[i] - v[i]).abs() < 1e-5);
		}
	}

	#[test]
	fn parse_and_refusals()
	{
		assert_eq!(RefPreview::parse_args(&[]).unwrap(), RefPreview::SIMPLEFLIGHT);
		let p = RefPreview::parse_args(&["5", "0.12", "body"]).unwrap();
		assert_eq!(RefPreview::parse_args(&p.spelling().split(':').skip(1).collect::<Vec<_>>()).unwrap(), p);
		assert!(RefPreview::parse_args(&["0"]).is_err());
		assert!(RefPreview::parse_args(&["10", "0.5"]).is_err(), "5 s horizon");
		assert!(RefPreview::parse_args(&["10", "-0.05"]).is_err());
		assert!(RefPreview::parse_args(&["10", "0.05", "up"]).is_err());
		assert!(RefPreview::parse_args(&["10", "0.05", "world", "x"]).is_err());
	}

	/// Without a tail the furthest points clamp to the last row; with it they read the future.
	#[test]
	fn tail_rows_serve_the_horizon()
	{
		let (short, long) = (fig8_table(0), fig8_table(500));
		let p = RefPreview::SIMPLEFLIGHT;
		let m = [0.0f32; 6];
		let (mut a, mut b) = (Vec::new(), Vec::new());
		p.compute_into(Some((&short, 2000)), m, 1.0, 50, &mut a);
		p.compute_into(Some((&long, 2000)), m, 1.0, 50, &mut b);
		assert_eq!(a[..9], b[..9], "points inside the lead rows agree");
		assert_ne!(a[27..], b[27..], "the 10th point (k + 500) is past the untailed table");
		let last = long.p_ref(2500);
		assert_eq!(b[27..29], last);
	}
}
